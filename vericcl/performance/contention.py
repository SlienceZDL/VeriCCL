"""A measured time dilation of a repeated Simple round, separate from link fits."""
from dataclasses import replace
from fractions import Fraction
from types import MappingProxyType
import math
import re
import statistics

from vericcl.errors import SemanticError
from vericcl.verification.search_coverage import digest


def validate_table(table, settings, step_bytes):
    """Check evidence again at import, even for a correctly sealed envelope."""
    if not isinstance(table, dict) or not table:
        raise SemanticError('invalid round evidence table')
    used = set()
    _validate_rows(table, settings, used, step_bytes)
    high = {k: row['upper'] for k, row in table.items() if 'upper' in row}
    if not high:
        return
    if high.keys() != table.keys():
        raise SemanticError('partial bracketed evidence')
    _validate_rows(high, settings, used, step_bytes)
    for key, lo in table.items():
        hi = high[key]
        if ('upper' in hi or lo.get('reference_rounds', 1) != 1 or hi.get('reference_rounds') != 3
                or hi['probe_bytes'] != 3 * lo['probe_bytes']
                or any(lo[k] != hi[k] for k in ('representative', 'runtime_identity', 'step_bytes',
                                                 'channels', 'mode'))):
            raise SemanticError('incompatible one- and three-round evidence')


def _validate_rows(table, settings, used, step_bytes):
    mode = None
    runtime = None

    def positive(x):
        return type(x) in (int, float) and 0 < x < math.inf

    for key, row in table.items():
        if not isinstance(row, dict) or row.get('key') != key or row.get('qualified') is not True:
            raise SemanticError('unqualified round evidence')
        if any(not isinstance(v, str) or not re.fullmatch('[a-f0-9]{64}', v)
               for v in (key, row.get('representative'), row.get('runtime_identity'))):
            raise SemanticError('invalid round evidence identity')
        values = row.get('samples_us')
        ids = row.get('launch_ids')
        passes = row.get('reference_rounds', 1)
        timed = row.get('timed_iterations', settings['timed_iterations'])
        if mode is None:
            mode = row.get('mode')
            runtime = row['runtime_identity']
        if row['runtime_identity'] != runtime:
            raise SemanticError('round references span different runtime identities')
        if (row.get('mode') not in ('individual', 'grouped')
                or row.get('mode') != mode
                or type(passes) is not int or passes not in (1, 2, 3)
                or type(timed) is not int
                or timed not in (settings['timed_iterations'], (settings['timed_iterations'] + passes - 1) // passes)
                or type(row.get('cv')) not in (int, float) or not 0 <= row['cv'] <= settings['max_cv']
                or not isinstance(values, list) or not isinstance(ids, list)
                or len(ids) != len(values) or len(ids) != settings['launches'] or len(ids) < 3
                or any(not isinstance(i, str) or not i for i in ids)
                or len(set(ids)) != len(ids) or used.intersection(ids)
                or not all(positive(v) for v in values)
                or not all(positive(row.get(v)) for v in ('reference_us', 'median_us'))
                or not all(type(row.get(v)) is int and row[v] > 0 for v in ('probe_bytes', 'step_bytes', 'channels'))
                or row['step_bytes'] != step_bytes
                or row['probe_bytes'] % (passes * row['step_bytes'])):
            raise SemanticError('invalid round evidence samples')
        used.update(ids)
        cv = statistics.pstdev(values) / statistics.fmean(values)
        if (cv > settings['max_cv'] or not math.isclose(cv, row.get('cv', -1), abs_tol=1e-12)
                or row['median_us'] != statistics.median(values)):
            raise SemanticError('inconsistent round timing statistics')


def round_keys(program, inputs, cap):
    """Keep peer-local lane cardinality, FIFO order, addressing and dependencies.

    The second key allows only per-directed-peer lane renaming. This is a
    transfer assumption for the residual. Exact flow profiles in the event
    engine always use the original channels, including non-contiguous IDs.
    """
    spec = inputs.collective
    size = inputs.hyperparameters.slice_size_bytes
    if (not spec.inplace or spec.kind.value not in ('allgather', 'allreduce')
            or spec.reduction_op == 'avg' or size < 2 * cap or size % cap):
        return ()
    shape = [spec.kind.value, spec.datatype, spec.reduction_op, program.rank_count,
             program.chunks_per_loop, cap]
    blocks, channels, lanes = [], [], {}
    for b in program.blocks:
        if b.send_peer >= 0 and b.recv_peer >= 0:
            return ()
        pair = (b.rank, b.send_peer) if b.send_peer >= 0 else (b.recv_peer, b.rank)
        ids = lanes.setdefault(pair, {})
        lane = ids.setdefault(b.channel, len(ids))
        channels.append(b.channel)
        blocks.append((b.rank, b.tb_id, b.send_peer, b.recv_peer, lane,
                       [(s.kind, s.count, s.dependency_tb, s.dependency_step, s.has_dependence,
                         None if s.src is None else (s.src.buffer, s.src.offset),
                         None if s.dst is None else (s.dst.buffer, s.dst.offset)) for s in b.steps]))
    shared = digest([shape, blocks])
    return (digest([shared, program.channels, channels]), shared)


def lookup(executable, model):
    table = model.metadata.get('round_contention_v1', {})
    for key, mode in zip(executable.round_keys, ('individual', 'grouped')):
        if key in table and table[key]['mode'] == mode:
            row = table[key]
            if 'upper' in row and executable.round_count != 2:
                continue
            # Do not report a directly timed reference as a fresh prediction.
            if executable.round_count != row.get('reference_rounds', 1):
                return key, row
    return None, None


def slowdown(executable, model):
    _, entry = lookup(executable, model)
    if entry is None:
        return Fraction(1)
    # A slowdown can only weaken service. Existing capacity lower bounds
    # on completion time stay sound. Never speed up a hard release.
    if any(o.not_before_us for o in executable.operations):
        raise SemanticError('round calibration requires zero external release times')
    # For a two-round target both affine interpolants have weight 1/2
    # at each reference. Divide the two interpolants, not the two ratios.
    rows = (entry, entry['upper']) if 'upper' in entry else (entry,)
    def total(field):
        values = [row[field] for row in rows]
        if not all(type(v) in (int, float) and v > 0 and math.isfinite(v) for v in values):
            raise SemanticError('invalid round timing evidence')
        return sum(Fraction(str(v)) for v in values)
    return max(Fraction(1), total('median_us') / total('reference_us'))


def apply_contention(result, executable, model):
    """Uniform time change of a homogeneous replay. Keep exact comparisons.

    All event clocks, including startups, change together. Dividing the
    corresponding rates by the same factor preserves byte conservation.
    """
    key, _ = lookup(executable, model)
    if key is None or result.t_pred_us is None:
        return result
    factor = slowdown(executable, model)
    scale = float(factor)
    ratio, total = result.exact_completion_ratio, result.t_pred_us * scale
    if ratio is not None:
        exact = Fraction(*ratio) * factor
        ratio, total = (exact.numerator, exact.denominator), float(exact)

    def at(t):
        if t is None:
            return None
        return total if t == result.t_pred_us else t * scale

    def times(mapping):
        return MappingProxyType({k: at(t) for k, t in mapping.items()})

    return replace(result, t_pred_us=total, output_ready_us=at(result.output_ready_us),
                   exact_completion_ratio=ratio, start_times=times(result.start_times),
                   end_times=times(result.end_times), model_coverage='partial',
                   used_components=result.used_components | {'round_contention:' + key},
                   events=tuple(replace(e, time_us=at(e.time_us)) for e in result.events),
                   segments=tuple(replace(s, start_us=at(s.start_us), end_us=at(s.end_us),
                                          rate_bytes_per_us=s.rate_bytes_per_us / scale,
                                          source='round_estimate') for s in result.segments))


def link_only_time(bundle, model):
    """Recover the exact pre-correction comparison, including tie handling."""
    return Fraction(*bundle.prediction.exact_completion_ratio) / slowdown(bundle.executable, model)
