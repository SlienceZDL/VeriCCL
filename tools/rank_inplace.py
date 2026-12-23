"""Audit a VeriCCL initial ranking against complete in-place nccl-tests logs.

Read-only. A log must begin with "sha256sum /path/to/schedule.xml" OUTPUT
and include NCCL_DEBUG=INFO, NCCL_DEBUG_SUBSYS=INIT,ENV. One size per log.
"""
import argparse
import hashlib
import json
import math
from itertools import combinations
from pathlib import Path
import re
from statistics import median


def _check_rank_evidence(lines, config, required, xml, buffer, path):
    """Join INFO lines by host and PID, not by counts or per-node device IDs."""
    mapping = {r['rank']: (r['host'], r['device']) for r in config['runtime']['rank_map']}
    ranks = len(mapping)
    records = {}
    initialized = {}
    hosts = {}
    for line in lines:
        match = re.fullmatch(r'(\S+):([0-9]+):[0-9]+ \[[0-9]+\] NCCL INFO (.+)', line)
        if not match:
            continue
        host, pid, message = match.groups()
        records.setdefault((host, pid), []).append(message)
        init = re.fullmatch(r'comm \S+ rank ([0-9]+) nranks ([0-9]+) cudaDev ([0-9]+) .* - Init COMPLETE', message)
        if init:
            rank, total, device = map(int, init.groups())
            if (total != ranks or rank not in mapping or rank in initialized
                    or device != mapping[rank][1] or (host, pid) in initialized.values()
                    or hosts.setdefault(mapping[rank][0], host) != host):
                raise ValueError(f'{path}: inconsistent communicator or device placement')
            initialized[rank] = host, pid
    if set(initialized) != set(mapping) or len(hosts) != len(set(hosts.values())):
        raise ValueError(f'{path}: missing initialization or ambiguous host placement')
    for rank, key in initialized.items():
        messages = records[key]
        evidence = required + ['Connected 1 MSCCL algorithms',
                               f'NCCL_BUFFSIZE set by environment to {buffer}.']
        name = 'MSCCL_XML_FILES set by environment to ' + xml
        if (any(messages.count(item) != 1 for item in evidence)
                or messages.count(name) + messages.count(name + '.') != 1):
            raise ValueError(f'{path}: missing or duplicate evidence for rank {rank}')


def read_log(path, ranks, size, buffer, repeats, *, config=None, settings=None):
    lines = path.read_text().splitlines()
    if not lines or not re.fullmatch(r'[0-9a-f]{64}  .+', lines[0]):
        raise ValueError(f'{path}: expected sha256sum output on the first line')
    sha, xml = lines[0].split('  ', 1)
    if (sum('Connected 1 MSCCL algorithms' in line for line in lines) != ranks
            or sum(line.endswith('MSCCL_XML_FILES set by environment to ' + xml) or
                   line.endswith('MSCCL_XML_FILES set by environment to ' + xml + '.') for line in lines) != ranks
            or sum(line.endswith(f'NCCL_BUFFSIZE set by environment to {buffer}.') for line in lines) != ranks):
        raise ValueError(f'{path}: inconsistent rank count, XML selection or buffer')
    if not any(re.fullmatch(r'# Out of bounds values\s*:\s*0 OK\s*', line) for line in lines):
        raise ValueError(f'{path}: missing successful numerical check')
    if config is not None:
        coll = config['sketch']['collective']
        dtype = coll['datatype']
        names = {'float32': 'float', 'float16': 'half', 'float64': 'double', 'int32': 'int',
                 'uint32': 'uint', 'int64': 'long', 'uint64': 'ulong', 'int8': 'char', 'uint8': 'uchar'}
        op = coll.get('reduction_op') or 'none'
        width = int(re.search(r'[0-9]+$', dtype).group()) // 8
        count = size // width // (ranks if coll['operator'] == 'allgather' else 1)
        required = ['Parsed MSCCL Algorithm ' + xml + ' successfully.',
                    'NCCL_PROTO set by environment to ' + config['runtime']['protocol']]
        hca = config['runtime']['environment'].get('NCCL_IB_HCA')
        if hca and len({r['host'] for r in config['runtime']['rank_map']}) > 1:
            required.append('NCCL_IB_HCA set to ' + hca)
        for suffix in required:
            if sum(line.endswith(suffix) for line in lines) != ranks:
                raise ValueError(f'{path}: missing or inconsistent runtime evidence for {suffix}')
        if ranks > 1:
            _check_rank_evidence(lines, config, required, xml, buffer, path)
        headers = [s for s in lines if s.startswith('# nThread ')]
        versions = {s for s in lines if s.startswith('NCCL version ')}
        if len(headers) != 1 or not re.search(r'validation:\s*[1-9]', headers[0]) or len(versions) != 1:
            raise ValueError(f'{path}: require one validated nccl-tests configuration and NCCL version')
        if settings is not None:
            algorithms = {s.split('NCCL_ALGO set by environment to ', 1)[1] for s in lines
                          if 'NCCL_ALGO set by environment to ' in s}
            if len(algorithms) > 1:
                raise ValueError(f'{path}: inconsistent NCCL_ALGO')
            settings.add((headers[0], next(iter(versions)), next(iter(algorithms), None)))
    samples = []
    for line in lines:
        cols = line.split()
        if not cols or not cols[0].isdigit():
            continue
        if len(cols) != 13 or int(cols[0]) != size or cols[8] != '0' or cols[12] != '0':
            raise ValueError(f'{path}: unexpected size, counters or format')
        if config is not None and (int(cols[1]) != count or cols[2] not in {dtype, names.get(dtype)}
                                   or cols[3] != op or cols[4] != '-1'):
            raise ValueError(f'{path}: datatype, per-rank count or operation differs from the request')
        time, algbw = float(cols[9]), float(cols[10])
        if (not all(math.isfinite(x) and x > 0 for x in (time, algbw))
                or not math.isclose(size / time / 1000, algbw, rel_tol=.002, abs_tol=.006)):
            raise ValueError(f'{path}: invalid in-place algbw or time')
        samples.append((time, algbw))
    if len(samples) != repeats:
        raise ValueError(f'{path}: expected {repeats} results, received {len(samples)}')
    return sha, samples


def metrics(rows):
    """Kendall tau-b with separate tie counts. Use the printed in-place algbw."""
    if not rows:
        raise ValueError('empty comparison')
    concordant = discordant = predicted_ties = measured_ties = joint_ties = 0
    for a, b in combinations(rows, 2):
        x = a['predicted_us'] - b['predicted_us']
        y = b['algbw'] - a['algbw']
        if x == y == 0:
            joint_ties += 1
        elif x == 0:
            predicted_ties += 1
        elif y == 0:
            measured_ties += 1
        elif x * y > 0:
            concordant += 1
        else:
            discordant += 1
    n = concordant + discordant
    divisor = math.sqrt((n + predicted_ties) * (n + measured_ties))
    winner = max(rows, key=lambda row: row['algbw'])
    first = min(rows, key=lambda row: row['predicted_us'])
    return dict(n=len(rows), concordant=concordant, discordant=discordant,
                predicted_only_ties=predicted_ties, measured_only_ties=measured_ties,
                joint_ties=joint_ties, tau_b=(concordant - discordant) / divisor if divisor else None,
                time_mape_pct=100 * sum(abs(r['predicted_us'] / r['time_us'] - 1) for r in rows) / len(rows),
                first=first['sha256'], winner=winner['sha256'],
                regret_pct=100 * (1 - first['algbw'] / winner['algbw']))


def audit(run, logs, repeats):
    def load(name):
        return json.loads((run / name).read_text())
    config = load('effective-request.json')
    sketch = config['sketch']
    operator = sketch['collective']['operator']
    if operator not in ('allgather', 'allreduce') or not sketch['collective']['inplace']:
        raise ValueError('expected in-place AG or AR')
    ranks = config['topology']['ranks']
    size = sketch['hyperparameters']['total_size_bytes'] * (ranks if operator == 'allgather' else 1)
    buffer = int(config['runtime']['environment']['NCCL_BUFFSIZE'])
    with (run / 'events.jsonl').open() as stream:
        rankings = [e['data'] for e in map(json.loads, stream) if e['kind'] == 'initial_ranking']
    if len(rankings) != 1:
        raise ValueError('expected one initial_ranking event')
    ranked = {}
    for entry in rankings[0]['entries']:
        ranked.setdefault(entry['xml'], entry)
    programs = {}
    for path in (run / 'candidates').glob('*/schedule.xml'):
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        candidate = json.loads(path.with_name('candidate.json').read_text())
        if sha in ranked and candidate['can_execute'] and candidate['xml_sha256'] == sha:
            programs[sha] = json.loads(path.with_name('sidecar.json').read_text())['program']
    records = {}
    settings = set()
    for log in logs:
        sha, samples = read_log(log, ranks, size, buffer, repeats, config=config, settings=settings)
        if sha in records:
            raise ValueError('duplicate benchmark for ' + sha)
        records[sha] = samples
    if not ranked or set(records) != set(ranked) or set(programs) != set(ranked):
        raise ValueError('expected one complete benchmark per distinct validated XML')
    if len(settings) != 1:
        raise ValueError('mixed nccl-tests configurations or NCCL versions')
    header, version, algorithm = next(iter(settings))
    rows = []
    for sha, e in ranked.items():
        times, rates = zip(*records[sha])
        rows.append(dict(sha256=sha, channels=programs[sha]['channels'], chunks=programs[sha]['chunks_per_loop'],
                         predicted_us=e['time_us'], unmeasured_modes=e['unmeasured_modes'],
                         time_us=median(times), algbw=median(rates), samples=records[sha]))
    return dict(operator=operator, ranks=ranks, size_bytes=size, buffsize=buffer,
                model=rankings[0]['model_version'], benchmark=header, runtime=version, algorithm=algorithm,
                summary=metrics(rows), rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('logs', nargs='+', type=Path)
    parser.add_argument('--repeats', default=5, type=int)
    args = parser.parse_args()
    print(json.dumps(audit(args.run, args.logs, args.repeats), indent=2, allow_nan=False))
