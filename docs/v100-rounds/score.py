"""Recompute all time and ordering metrics without a GPU.

From the repository root, run PYTHONPATH=. python docs/v100-rounds/score.py
"""
import json
import math
from pathlib import Path
from statistics import fmean, median, pstdev

from tools.rank_inplace import metrics

ROOT = Path(__file__).resolve().parent
MODELS = ('links', 'single', 'repeated', 'bracketed')


def check(condition, message):
    if not condition:
        raise ValueError(message)


def evaluate(data, mode, subset='all', prior=None):
    check(mode in MODELS and subset in ('all', 'prior', 'transferred', 'reversed'), 'unknown comparison')
    check((subset == 'prior') == (prior is not None), 'missing or unexpected historical batch')
    repeats = 3 if subset == 'reversed' else 5
    rows = []
    improved = same = under = 0
    for row in data['candidates']:
        sha = row['sha256']
        samples = (row['reversed_samples'] if subset == 'reversed' else
                   row['target_samples'] if prior is None else prior[sha])
        check(len(samples) == repeats and all(0 < t < math.inf and 0 < g < math.inf for t, g in samples),
              'incomplete target')
        actual = median(t for t, g in samples)
        bandwidth = median(g for t, g in samples)
        base = row['links']
        estimate = base
        observations = []
        sources = ('single', 'repeated') if mode == 'bracketed' else (() if mode == 'links' else (mode,))
        for source in sources:
            p = data['probes'][source][row['key']]
            counts = 1 if source == 'single' else 3
            check(p['bytes'] * 2 == data['target_bytes'] * counts and p['bytes'] != data['target_bytes'],
                  'probe size mismatch')
            x = p['samples']
            check(len(x) == 6 and all(0 < t < math.inf for t in x)
                  and math.isclose(pstdev(x) / fmean(x), p['cv'], abs_tol=1e-12)
                  and p['cv'] <= .05, 'probe samples not qualified')
            observations.append((median(x), p['reference']))
        if observations:
            measured, expected = zip(*observations)
            estimate = base * max(1., sum(measured) / sum(expected))
            check(math.isclose(estimate, row[mode], rel_tol=1e-12), 'replay mismatch')
            estimate = row[mode]
        representative = data['probes']['repeated'][row['key']]['xml']
        check(representative == data['probes']['single'][row['key']]['xml'], 'different references')
        if subset == 'transferred' and representative == sha:
            continue
        improved += abs(estimate - actual) < abs(base - actual)
        same += estimate == base
        under += estimate < actual
        rows.append(dict(sha256=sha, predicted_us=estimate, time_us=actual, algbw=bandwidth,
                         samples=samples))
    check(len({r['sha256'] for r in rows}) == len(rows), 'duplicate XML')
    scores = metrics(rows)
    if mode == 'links':
        # Diagnostic only. The absolute loss is piecewise linear, so an
        # optimum of a common positive multiplier occurs at a breakpoint.
        ratios = [r['predicted_us'] / r['time_us'] for r in rows]
        scores['oracle_mape_pct'], scores['oracle_multiplier'] = min(
            (100 * fmean(abs(y / x - 1) for y in ratios), 1 / x) for x in ratios)
    errors = [(r['predicted_us'] / r['time_us'] - 1) * 100 for r in rows]
    by_time = metrics([dict(r, algbw=data['target_bytes'] / r['time_us'] / 1000) for r in rows])
    by_repeat = [metrics([dict(r, algbw=r['samples'][i][1]) for r in rows])['tau_b'] for i in range(repeats)]
    scores.update(bias=fmean(errors), median_ape=median(map(abs, errors)), max_ape=max(map(abs, errors)),
                  better=improved, same=same, worse=len(rows)-improved-same, under=under,
                  tau_by_time=by_time['tau_b'], tau_by_repeat=by_repeat)
    return scores


def validate(data, old):
    rows = {r['sha256']: r for r in data['candidates']}
    check(len(rows) == len(data['candidates']) == len(data['order']) and set(data['order']) == rows.keys(),
          'missing or duplicate XML')
    check(data['target_bytes'] == old['size_bytes'] and data['operator'] == old['operator']
          and old['model'] == data['model_versions']['links'] and old['benchmark'] == data['benchmark']
          and old['runtime'] == data['runtime'] and old['buffsize'] == data['buffsize']
          and old['algorithm'] == data['algorithm'], 'unmatched run')
    check(len(old['rows']) == len(rows) and {x['sha256'] for x in old['rows']} == rows.keys()
          and all(math.isclose(rows[x['sha256']]['links'], x['predicted_us'], rel_tol=1e-12)
                  for x in old['rows']), 'different baseline')
    for table in data['probes'].values():
        check(table.keys() == {r['key'] for r in rows.values()}, 'reference cohort differs')
        check(all(rows[p['xml']]['key'] == key for key, p in table.items()), 'wrong representative')
    check(set(data['checks'].values()) == {'valid'}, 'unsuccessful workflow')
    check(all(data['target_bytes'] == r['chunks'] * data['buffsize'] and r['channels'] in (2, 4, 8)
              for r in rows.values()), 'expected exactly two full Simple rounds')


if __name__ == '__main__':
    for op in ('ag', 'ar'):
        data = json.loads((ROOT / (op + '.json')).read_text())
        old = json.loads((ROOT.parent / 'v100-per-link' / ('2x8-' + op + '-rechecked.json')).read_text())
        validate(data, old)
        previous = {r['sha256']: r['samples'] for r in old['rows']}
        for subset in ('all', 'transferred', 'prior', 'reversed'):
            for name in MODELS:
                results = evaluate(data, name, subset, previous if subset == 'prior' else None)
                if subset == 'all' and name != 'links':
                    check(results['first'] == data['selected'][name], 'unexpected selection')
                print(op, subset, name, json.dumps(results, allow_nan=False))
