"""End-to-end v5 gates on small equal-host fixtures, without a GPU."""
import json
from dataclasses import replace

import pytest

from tests.unit.input.v5_support import request_documents, write_request
from vericcl.execution.context import RunContext
from vericcl.input.loader import load_request
from vericcl.performance.initial import initial_cost_model
from vericcl.verification.online.directed import binding, sealed_version
from vericcl.workflow_v5 import PrimaryRequest, run_primary


# A two-rank local tree has only one edge. Two different sketches
# produce the exact same XML and must not consume two shortlist slots.
@pytest.mark.parametrize('operator,plans', [('allgather', 1), ('allreduce', 2)])
def test_portfolio_and_post_synthesis_import(tmp_path, operator, plans):
    docs = request_documents(operator, 4)
    docs['topology']['nodes'] = [dict(id=i, ranks=[2*i, 2*i+1], gateways=[2*i, 2*i+1]) for i in range(2)]
    docs['topology']['local_costs'] = [dict(rank=i, copy=dict(alpha_us=.1, beta_us_per_byte=.001),
                                            reduce=dict(alpha_us=.2, beta_us_per_byte=.001)) for i in range(4)]
    for item in docs['runtime']['rank_map'][2:]:
        item['host'] = 'worker-b'
    docs['runtime']['environment']['NCCL_BUFFSIZE'] = '1536'
    docs['runtime']['output_homes'] = 'causal'
    docs['atom']['strategies'] = dict(symmetric_sketch='portfolio')
    sketch = docs['sketch']
    sketch['calibration'].update(granularity='per_link')
    sketch['collective']['inplace'] = True
    sketch['solver'].update(max_channels=8, channel_candidates=[2, 5, 6, 7])
    sketch['budgets'].update(max_tuning_rounds=0)
    sketch['symbolic'] = {'enabled': True, 'max_hotspot_candidates': 1}
    files = write_request(tmp_path, docs)
    before = {k: p.read_bytes() for k, p in files.items()}
    inputs = load_request(files)
    model = initial_cost_model(inputs)
    updated = replace(model, metadata={**model.metadata, 'per_link_binding': binding(inputs)})
    updated = replace(updated, version=sealed_version(updated))
    context = RunContext.create(tmp_path, 'test', 'portfolio')
    result = run_primary(PrimaryRequest(inputs, cost_model=updated), context)
    assert result.contract_met, result
    events = [json.loads(line) for line in (context.root/'events.jsonl').read_text().splitlines()]
    ranking = next(e['data'] for e in events if e['kind'] == 'initial_ranking')
    assert len(ranking['entries']) == plans
    assert {e['channel_limit'] for e in ranking['entries']} == {2}
    for e in ranking['entries']:
        assert e['physical_replay']
        assert e['channels'] <= e['channel_limit']
        assert e['last_bytes'] + (e['rounds'] - 1) * e['step_bytes'] == e['slice_bytes']
    assert ranking['model_version'] == updated.version
    assert (context.root / ('models/' + model.version + '.json')).is_file()
    assert any(e['data'].get('model_version') == model.version and e['data'].get('can_execute')
               for e in events)
    assert all(p.read_bytes() == before[k] for k, p in files.items())


@pytest.mark.parametrize('reduce', [True, False])
def test_minimize_crossings_on_two_nvlink_cliques(reduce):
    from vericcl.planner.symmetric import _LocalTrees
    edges = {(i, j): dict(alpha_us=1., beta_us_per_byte=1. if i//4 == j//4 else 5.)
             for i in range(8) for j in range(8) if i != j}
    trees = _LocalTrees(edges, 8, 4096, locality=True)
    # Repeated construction exercises accumulated edge loads as well.
    for owner in list(range(8)) * 5:
        ops = trees.build(0, owner, reduce=reduce)
        absolute = [((a+owner) % 8, (b+owner) % 8) for a, b, _ in ops]
        assert sum(a//4 != b//4 for a, b in absolute) == 1
        reached = {owner}
        for a, b in (reversed(absolute) if reduce else absolute):
            parent, child = (b, a) if reduce else (a, b)
            assert parent in reached and child not in reached
            reached.add(child)
        assert len(reached) == 8


def test_verify_with_saved_link_model_keeps_original_input_without_reprobing(tmp_path, monkeypatch):
    from vericcl.workflow_v5 import PrimaryWorkflow
    docs = request_documents('allgather', 2)
    docs['topology']['local_costs'] = [dict(rank=i, copy=dict(alpha_us=1., beta_us_per_byte=.01))
                                      for i in range(2)]
    docs['atom']['strategies'] = dict(symmetric_sketch='rail')
    docs['sketch']['collective']['inplace'] = True
    docs['sketch']['calibration'].update(enabled=True, granularity='per_link',
                                          max_relative_fit_error=.1, job_timeout_s=30)
    docs['sketch']['budgets'].update(max_tuning_rounds=0, max_online_validation_per_round_s=120,
                                     max_online_validation_total_s=240)
    files = write_request(tmp_path, docs)
    inputs = load_request(files)
    raw = initial_cost_model(inputs)
    model = replace(raw, metadata=dict(raw.metadata, per_link_binding=binding(inputs)))
    model = replace(model, version=sealed_version(model))
    calls = []
    monkeypatch.setattr(PrimaryWorkflow, '_initial_calibration', lambda w: calls.append(w.request.purpose))
    first = RunContext.create(tmp_path, 'test', 'create')
    assert run_primary(PrimaryRequest(inputs, cost_model=model), first).contract_met
    artifact = json.loads((first.root / 'best/accepted.json').read_text())['candidate']
    request = PrimaryRequest(load_request(files, purpose='verify'), purpose='verify', cost_model=model,
                             xml_text=(first.root / artifact['xml']).read_text(),
                             sidecar=json.loads((first.root / artifact['sidecar']).read_text()))
    replay = RunContext.create(tmp_path, 'test', 'check')
    assert run_primary(request, replay).contract_met
    assert calls == ['solve']
    assert json.loads((replay.root / 'best/accepted.json').read_text())['model_version'] == model.version
