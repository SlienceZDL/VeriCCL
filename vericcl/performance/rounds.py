"""Replay the Simple interpreter's gridOffset loop without changing the XML."""
from dataclasses import replace
from collections import defaultdict

from vericcl.errors import SemanticError
from .events import Executable


def attach_rounds(executable, program, inputs, model):
    from vericcl.input.schema import DATATYPE_BYTES
    from vericcl.xml.capacity import simple_payload_capacity
    cfg = inputs.request_config
    if (cfg['sketch']['calibration'].get('granularity') != 'per_link'
            and 'per_link_binding' not in model.metadata):
        return executable
    cap = simple_payload_capacity(int(cfg['runtime']['environment']['NCCL_BUFFSIZE']),
                                  DATATYPE_BYTES[inputs.collective.datatype])
    if not cap or inputs.hyperparameters.slice_size_bytes <= cap:
        return executable
    edges = set()
    for block in program.blocks:
        keys = [step.operation_id for step in block.steps if step.kind != 'nop']
        if keys:
            # Each TB wraps independently. Both endpoints constrain a send.
            edges.add((keys[-1], keys[0]))
    from .contention import round_keys
    return replace(executable, round_bytes=cap, round_edges=tuple(sorted(edges)),
                   round_count=(inputs.hyperparameters.slice_size_bytes + cap - 1) // cap,
                   round_keys=round_keys(program, inputs, cap))


def expand(executable, lease=None):
    """Return a physical DAG and last-round physical -> logical mapping."""
    cap = executable.round_bytes
    if cap is None:
        return executable, None
    repeated = [op for op in executable.operations if not op.operation_id.startswith('native-postscale:')]
    if not repeated or len({op.payload_bytes for op in repeated}) != 1 or cap <= 0:
        raise SemanticError('inconsistent Simple count-one operation sizes')
    ids = {op.operation_id for op in repeated}
    if any(last not in ids or first not in ids for last, first in executable.round_edges):
        raise SemanticError('unknown Simple TB wrap endpoint')
    size = repeated[0].payload_bytes
    count = (size + cap - 1) // cap
    if count * len(repeated) > 1000000:
        raise SemanticError('Simple replay exceeds one million physical operations; use a larger buffer or smaller slices')
    wrap = defaultdict(set)
    for last, first in executable.round_edges:
        wrap[first].add(last)

    def key(i, name):
        return '%d@%s' % (i, name)

    physical = []
    for i in range(count):
        payload = min(cap, size - i * cap)
        for j, op in enumerate(repeated):
            if lease and j % 256 == 0:
                lease.check()
            deps = [key(i, p) for p in op.dependencies]
            if i:
                deps.extend(key(i - 1, p) for p in sorted(wrap[op.operation_id]))
            physical.append(replace(op, operation_id=key(i, op.operation_id),
                                    payload_bytes=payload, dependencies=tuple(deps)))
    final = {op.operation_id: key(count - 1, op.operation_id) for op in repeated}
    for op in executable.operations:
        if op.operation_id not in final:
            # The native average post-pass runs just once on the whole buffer.
            physical.append(replace(op, dependencies=tuple(final[p] for p in op.dependencies)))
            final[op.operation_id] = op.operation_id
    return (Executable(tuple(physical), tuple(final[p] for p in executable.output_operations),
                       executable.context, round_keys=executable.round_keys, round_count=count),
            {p: name for name, p in final.items()})


def project(prediction, final):
    """One causal version per logical slot. Totals and coverage include ALL rounds.

    The final piece commits each slot. The version checker and hotspot
    consumers expect a single DAG with one start and finish per logical ID.
    SCIP event columns instead use the full physical DAG and event history.
    """
    def times(values):
        return {final[p]: t for p, t in values.items() if p in final}

    def mapped(items):
        return tuple(replace(e, operation_id=final[e.operation_id]) for e in items if e.operation_id in final)

    unavailable = {final.get(name, name.partition('@')[2]) for name in prediction.unavailable_operations}
    return replace(prediction, start_times=times(prediction.start_times), end_times=times(prediction.end_times),
                   events=mapped(prediction.events), segments=mapped(prediction.segments),
                   unavailable_operations=tuple(sorted(unavailable)))
