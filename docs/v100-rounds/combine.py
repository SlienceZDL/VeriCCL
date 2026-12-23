"""Reconstruct a bracketed model from two completed reference campaigns.

Run with PYTHONPATH=. from the repository root. Only load trusted models.
"""
import argparse
import json
from pathlib import Path

from ablate import run_inputs
from vericcl.performance.serialization import load_model
from vericcl.verification.online.model_publication import model_json
from vericcl.verification.online.round_calibration import combine_bracketed


def reference(run):
    with (run / 'events.jsonl').open() as stream:
        record, = [e['data'] for e in map(json.loads, stream) if e['kind'] == 'round_calibration']
    return load_model(run / 'models' / (record['model'] + '.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('single_run', type=Path)
    parser.add_argument('repeated_run', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    model = combine_bracketed(reference(args.single_run), reference(args.repeated_run), run_inputs(args.single_run))
    with args.output.open('x') as out:
        json.dump(model_json(model), out, indent=2, allow_nan=False)
        out.write('\n')
    print(model.version)
