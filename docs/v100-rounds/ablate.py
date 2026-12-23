"""Counterfactual cost-model replay on the validated 16-rank candidates.

Run from the project root with PYTHONPATH=. No XML is edited or executed.
This diagnostic only supports the V100 two-quartets-per-host mapping.
"""
import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import tempfile

from vericcl.execution.budget import StandaloneLease
from vericcl.input.loader import load_request
from vericcl.performance.rounds import expand
from vericcl.performance.serialization import load_model
from vericcl.performance.simulation import predict
from vericcl.planner.parameters import bind_artifact_partition
from vericcl.topology import load_topology
from vericcl.verification.online.directed import check_binding
from vericcl.xml.v5_lower import check_xml_bundle
from vericcl.xml.v5_model import LoweringContext


def omit(operation, category):
    if not operation.flow_id:
        return operation
    _, i, j, _ = operation.flow_id.split(':')
    a, b = int(i), int(j)
    family = ('without_inter' if a // 8 != b // 8 else
              'without_slow' if a // 4 != b // 4 else 'without_fast')
    if category not in ('only_local', family):
        return operation
    # Preserve every dependency, TB wrap, producer and destination.
    # rrc includes its reduction, so this removes the whole fused operation.
    return replace(operation, kind='nop', resources=(), payload_bytes=0, flow_id=None, cost_key=None)


def run_inputs(run):
    cfg = json.loads((run / 'effective-request.json').read_text())
    with tempfile.TemporaryDirectory() as tmp:
        files = {k: Path(tmp) / (k + '.json') for k in ('topology', 'atom', 'runtime', 'sketch')}
        for name, path in files.items():
            path.write_text(json.dumps(cfg[name]))
        return load_request(files)


def audit(run, model_path, prefix):
    inputs = run_inputs(run)
    model = load_model(model_path)
    check_binding(model, inputs)
    if 'round_contention_v1' in model.metadata or inputs.rank_count != 16:
        raise ValueError('need a 2x8 case and its link-only parent model')
    with (run / 'events.jsonl').open() as stream:
        ranking, = [e['data'] for e in map(json.loads, stream) if e['kind'] == 'initial_ranking']
    expected = {e['xml']: e.get('link_replay_us', e['time_us']) for e in ranking['entries']
                if e['xml'].startswith(prefix)}
    if not expected:
        raise ValueError('no matching ranked XML')
    lease = StandaloneLease.after(3600)
    out = {}
    for path in sorted(run.glob('candidates/*/candidate.json')):
        record = json.loads(path.read_text())
        key = record.get('xml_sha256')
        if not record['can_execute'] or key not in expected or key in out:
            continue
        sidecar = json.loads(path.with_name('sidecar.json').read_text())
        bound = bind_artifact_partition(inputs, sidecar)
        ctx = LoweringContext(bound, load_topology(bound), model, lease)
        bundle = check_xml_bundle(path.with_name('schedule.xml').read_text(), sidecar, ctx)
        if (not bundle.can_execute or bundle.xml_sha256 != key
                or not math.isclose(bundle.prediction.t_pred_us, expected[key], rel_tol=1e-12)):
            raise ValueError('replay or identity mismatch ' + str(key))
        dag, _ = expand(bundle.executable, lease)
        row = {}
        for category in ('without_inter', 'without_slow', 'without_fast', 'only_local'):
            alt = replace(dag, operations=tuple(omit(x, category) for x in dag.operations))
            cost = predict(alt, model, exact=True, detail=False, lease=lease)
            row[category] = round(cost.t_pred_us, 2)
        out[key] = row
    if set(out) != set(expected):
        raise ValueError('incomplete candidate set')
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('parent_model', type=Path)
    parser.add_argument('--prefix', default='')
    args = parser.parse_args()
    print(json.dumps(audit(args.run, args.parent_model, args.prefix), indent=2))
