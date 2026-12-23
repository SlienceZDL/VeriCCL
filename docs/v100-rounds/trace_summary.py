"""Read raw physical steps for the 2 x 8 V100 experiment. Run with PYTHONPATH=.

Usage: python docs/v100-rounds/trace_summary.py RUN/jobs/schedule-* [...]
The grouping assumes ranks 0..7 and 8..15 on two hosts with NV2 quartets.
This is descriptive. Intervals on different TBs overlap and cannot be added.
"""
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

from vericcl.verification.online.trace_format import (
    RAW_HEADER_STRUCT, RAW_RECORD_STRUCT, RawStepTraceRecord, TRACE_MAGIC, TRACE_VERSION,
)
from vericcl.xml.trace_sidecar import _RUNTIME_ENDPOINT_TYPES


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def quantiles(seq):
    values = sorted(seq)
    return dict(p50_us=round(statistics.median(values) / 1000, 3),
                p95_us=round(values[math.ceil(.95 * len(values)) - 1] / 1000, 3))


def classify(rank, peer):
    if peer < 0:
        return 'local'
    if rank // 8 != peer // 8:
        return 'inter'
    return 'cross' if rank // 4 != peer // 4 else 'nv2'


def summary(path):
    manifest = json.loads((path / 'manifest.json').read_text())
    sha = hashlib.sha256((path / 'schedule.xml').read_bytes()).hexdigest()
    launch = json.loads((path / 'launch-result.json').read_text())
    require(sha == manifest['version_id'] == manifest['xml_sha256'], 'XML differs')
    require(launch['cleanup_confirmed'] and launch['gpu_released'] and not launch['error'], 'failed launch')
    require(manifest['rank_count'] == 16 and manifest['inplace'], 'requires in-place 2 x 8')
    step = {'allgather': 2 ** 21, 'allreduce': 2 ** 23}[manifest['collective']]
    require(manifest['slice_bytes'] == step * 2, 'expected two full rounds')
    receipts = launch['rank_results']
    require(len(receipts) == 16 and {r['rank'] for r in receipts} == set(range(16)) and all(
        r['version_id'] == sha and r['trace_enabled'] and r['correct'] and r['gpu_completed']
        and r['timed_iterations'] == 1 and r['clock_domain'] == 'globaltimer_ns' for r in receipts),
        'invalid trace receipts')
    runtime_kind = {v: k.value for k, v in _RUNTIME_ENDPOINT_TYPES.items()}
    records = defaultdict(list)
    spans = {}
    counts = Counter()
    ranks = set()
    for trace in (path / 'collected').glob('*/native/trace.rank-*.bin'):
        data = trace.read_bytes()
        magic, version, h, size, rank, n, capacity, overflow, reserved = RAW_HEADER_STRUCT.unpack_from(data)
        require((magic, version, h, size) == (TRACE_MAGIC, TRACE_VERSION, RAW_HEADER_STRUCT.size,
                                           RAW_RECORD_STRUCT.size), 'wrong trace ABI')
        require(n <= capacity and not overflow and not reserved and len(data) == h + n * size, 'incomplete trace')
        require(rank not in ranks and rank in range(16), 'duplicate or invalid rank')
        ranks.add(rank)
        meta = manifest['ranks'][rank]
        steps = {(s['tb_id'], s['step_index']): s for s in meta['steps']}
        require(meta['rank'] == rank and n == 2 * len(steps) == 2 * meta['expected_steps'], 'step count differs')
        hits, iterations, windows = Counter(), set(), []
        for row in RAW_RECORD_STRUCT.iter_unpack(data[h:]):
            raw = RawStepTraceRecord(*row)
            key = (raw.tb_id, raw.step_index)
            hits[key] += 1
            iterations.add(raw.iteration)
            s = steps[key]
            kind = runtime_kind[raw.endpoint_type]
            peer = -1 if kind == 'cpy' else s['send_peer'] if kind == 's' else s['recv_peer']
            require((raw.rank, kind, raw.channel, raw.peer) == (rank, s['kind'], s['channel'], peer),
                    'trace endpoint differs')
            tag = classify(rank, peer) + '_' + kind
            counts[tag] += 1
            windows.append((raw.tb_reach, raw.dependency_done, raw.transfer_start, raw.transfer_end))
            records[tag].append((raw.dependency_done - raw.tb_reach, raw.transfer_start - raw.dependency_done,
                                 raw.transfer_end - raw.transfer_start))
        require(len(iterations) == 1 and hits == Counter({k: 2 for k in steps}), 'missing or duplicate pass')
        elapsed = max(w[3] for w in windows) - min(w[0] for w in windows)
        require(elapsed > 0, 'nonpositive local trace span')
        # Integral of TB occupancy in each state divided by local trace span.
        # These are mean numbers of outstanding steps, not GPU hardware occupancy.
        spans[rank] = [sum(w[i + 1] - w[i] for w in windows) / elapsed for i in range(3)]
    require(ranks == set(range(16)), 'incomplete rank set')
    out = {}
    for tag, rows in sorted(records.items()):
        dep, ready, data = zip(*rows)
        out[tag] = dict(steps=counts[tag], dependency=quantiles(dep), readiness=quantiles(ready),
                        after_first_ready=quantiles(data))
    mean = {name: round(statistics.fmean(w[i] for w in spans.values()), 3)
            for i, name in enumerate(('dependency', 'readiness', 'after_first_ready'))}
    return dict(sha256=sha, step_bytes=step, ranks=16, passes=2, endpoints=out, mean_steps_per_rank=mean,
                traced_max_us=max(r['device_times_us'][0] for r in receipts))


if __name__ == '__main__':
    if not sys.argv[1:]:
        raise SystemExit('provide native schedule job directories')
    print(json.dumps([summary(Path(p)) for p in sorted(sys.argv[1:])], indent=2, allow_nan=False))
