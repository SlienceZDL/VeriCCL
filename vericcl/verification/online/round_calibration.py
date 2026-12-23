"""Measure a different in-place workload retaining full Simple rounds.

This is conditional calibration. No observation at the requested message
size enters the cost model. It is separate from the target-size tournament.
"""
from collections import defaultdict
from dataclasses import replace
from itertools import islice
import math
import statistics
import uuid

from vericcl.errors import ResourceCleanupError, SemanticError
from vericcl.execution.events import emit_event
from vericcl.input.json_codec import sha256_json
from vericcl.input.schema import _freeze
from vericcl.topology import load_topology
from vericcl.workflow_state import plain
from vericcl.xml.v5_lower import evaluate_program
from vericcl.xml.v5_model import LoweringContext
from .acceptance import LaunchRequest
from .directed import check_binding, sealed_version
from .model_publication import model_json, persist_model


def probe_inputs(inputs, step, *, passes=1):
    """Derive a private request. Keep N and all logical addresses fixed."""
    h = inputs.hyperparameters
    size = h.slice_size_bytes
    if (not step or size % step or size < step * 2 or not inputs.collective.inplace
            or inputs.collective.kind.value not in ('allgather', 'allreduce')
            or inputs.collective.reduction_op == 'avg'):
        raise SemanticError('round probe requires repeated whole in-place Simple rounds')
    if type(passes) is not int or passes not in (1, 2, 3) or passes * step == size:
        raise SemanticError('round probe must use a different message size')
    step *= passes
    total = h.slice_count * step
    ref = h.reference_slice_size_bytes
    if ref is not None:
        if ref * step % size:
            raise SemanticError('round probe cannot preserve the reference partition')
        ref = ref * step // size
        if ref % inputs.size_accounting['element_bytes']:
            raise SemanticError('round probe has a misaligned reference partition')
    cfg = plain(inputs.request_config)
    cfg['sketch']['hyperparameters'].update(total_size_bytes=total, slice_size_bytes=step,
                                            reference_slice_size_bytes=ref)
    out = total * inputs.rank_count if inputs.collective.kind.value == 'allgather' else total
    accounting = dict(inputs.size_accounting, input_bytes_per_rank=total, slice_size_bytes=step,
                      valid_output_bytes=out, nccl_tests_size_bytes=out)
    return replace(inputs, request_config=_freeze(cfg), input_sha256=sha256_json(cfg),
                   resolved_sketch=_freeze(cfg['sketch']), size_accounting=_freeze(accounting),
                   hyperparameters=replace(h, total_size_bytes=total, slice_size_bytes=step,
                                           reference_slice_size_bytes=ref))


def prepare(bundle, inputs, model, lease, *, passes=1):
    if not bundle.can_execute or not bundle.executable.round_keys:
        raise SemanticError('only eligible validated schedules may be probed')
    cap = bundle.executable.round_bytes
    probe = probe_inputs(inputs, cap, passes=passes)
    runtime = probe.request_config['runtime']
    size = probe.size_accounting['nccl_tests_size_bytes']
    bounds = runtime['xml_size_range']
    if not bounds['min_bytes'] <= size <= bounds['max_bytes']:
        raise SemanticError('reference message outside XML range')
    # Recheck the complete program, including the BDD and capacity, at the
    # reference geometry. Never edit the application sidecar or XML.
    # Never feed a previous residual back into the reference denominator.
    if 'round_contention_v1' in model.metadata:
        clean = replace(model, metadata={k: v for k, v in model.metadata.items() if k != 'round_contention_v1'})
        model = replace(clean, version=sealed_version(clean))
    ctx = LoweringContext(probe, load_topology(probe), model, lease)
    small = evaluate_program(None, bundle.storage_plan, bundle.program, bundle.xml_text, ctx)
    if (not small.can_execute or small.xml_sha256 != bundle.xml_sha256
            or small.executable.round_bytes != (None if passes == 1 else cap)):
        raise SemanticError('reference program failed revalidation')
    return small, probe


def qualify(requests, samples, max_cv):
    if len(samples) != len(requests) or len(samples) < 3:
        raise SemanticError('round probes require at least three complete episodes')
    if len({r.launch_id for r in requests}) != len(requests):
        raise SemanticError('duplicate round probe identity')
    if (any(not isinstance(s.runtime_identity, str) for s in samples)
            or len({s.runtime_identity for s in samples}) != 1):
        raise SemanticError('round probe runtime changed')
    for req, s in zip(requests, samples):
        if not s.gpu_released:
            raise ResourceCleanupError('round probe GPU release is unconfirmed')
        if (s.launch_id != req.launch_id or s.driver_kind != 'native_msccl'
                or not s.correct or s.trace_enabled or not s.evidence_paths
                or s.runtime_identity in ('', 'unspecified', None)
                or type(s.time_us) not in (float, int) or not (s.time_us > 0 and math.isfinite(s.time_us))):
            raise SemanticError('invalid native round calibration receipt')
    values = [sample.time_us for sample in samples]
    cv = statistics.pstdev(values) / statistics.fmean(values)
    return dict(samples_us=values, median_us=statistics.median(values), cv=cv,
                qualified=cv <= max_cv, runtime_identity=samples[0].runtime_identity,
                launch_ids=[r.launch_id for r in requests])


def _with_table(model, table):
    if table == model.metadata.get('round_contention_v1'):
        return model
    candidate = replace(model, metadata=dict(model.metadata, round_contention_v1=table))
    return replace(candidate, version=sealed_version(candidate))


def combine_bracketed(lower, upper, inputs):
    """Combine two qualified reference campaigns without target observations."""
    for parent in (lower, upper):
        check_binding(parent, inputs)
    lo = lower.metadata.get('round_contention_v1', {})
    hi = upper.metadata.get('round_contention_v1', {})
    if (not lo or lo.keys() != hi.keys() or any('upper' in item for item in lo.values())
            or _with_table(upper, lo) != lower):
        raise SemanticError('reference cohorts or underlying cost models differ')
    result = _with_table(lower, {k: dict(v, upper=hi[k]) for k, v in lo.items()})
    check_binding(result, inputs)
    return result


def calibrate_rounds(usable, model, driver, run, lease, policy):
    """Only publish a complete cohort. Never penalize a measured subset."""
    usable = [item for item in usable if item[0].can_execute]
    if not usable:
        return model
    inputs = usable[0][1]
    check_binding(model, inputs)
    records = []
    if policy.get('round_reference') == 'bracketed':
        if any(b.executable.round_count != 2 for b, _, _ in usable):
            raise SemanticError('bracketed calibration requires two whole rounds')
        lo, hi = (_acquire(usable, model, driver, run, lease, dict(policy, round_reference=ref), records)
                  for ref in ('single', 'repeated'))
        candidate = combine_bracketed(lo, hi, inputs)
    else:
        candidate = _acquire(usable, model, driver, run, lease, policy, records)
    if candidate == model:
        return model
    check_binding(candidate, inputs)
    persist_model(run, candidate, model_json(model), previous_version=model.version, records=records)
    emit_event(run, 'round_calibration', dict(groups=len(candidate.metadata['round_contention_v1']),
                                               attempts=len(records), parent=model.version, model=candidate.version))
    return candidate


def _acquire(usable, model, driver, run, lease, policy, records):
    mode = policy['round_calibration']
    if mode not in ('individual', 'grouped'):
        raise SemanticError('unknown round calibration mode')
    repeated = policy.get('round_reference', 'single') == 'repeated'
    old = model.metadata.get('round_contention_v1', {})
    groups, table = {}, {}
    for bundle, inputs, _ in sorted(usable, key=lambda item: (item[0].program.channels, item[0].xml_sha256)):
        if not bundle.executable.round_keys:
            raise SemanticError('round calibration needs a uniformly eligible candidate set')
        key = bundle.executable.round_keys[int(mode == 'grouped')]
        count = inputs.hyperparameters.slice_size_bytes // bundle.executable.round_bytes
        passes = (3 if count == 2 else 2) if repeated else 1
        cached = old.get(key, {})
        if repeated and 'upper' in cached:
            cached = cached['upper']
        if cached.get('mode') == mode and cached.get('reference_rounds', 1) == passes:
            table[key] = {k: v for k, v in cached.items() if k != 'upper'}
        else:
            groups.setdefault(key, (bundle, inputs, passes))
    if 'per_link_binding' not in model.metadata:
        raise SemanticError('round calibration needs a bound model')
    if not groups:
        return _with_table(model, table)
    cohorts = defaultdict(list)
    for key, (bundle, inputs, passes) in groups.items():
        lease.check()
        for op in bundle.executable.operations:
            if op.kind == 'nop':
                continue
            service = model.service_for(op.cost_key, bundle.executable.round_bytes)
            if service is None or not service.qualified or service.source not in ('measured', 'history'):
                raise SemanticError('round probe needs qualified piece costs for ' + str(op.cost_key))
        small, probe = prepare(bundle, inputs, model, lease, passes=passes)
        cohorts[probe.hyperparameters.total_size_bytes, passes].append((key, small, probe))
    if not hasattr(driver, 'measure_sequence') or policy['launches'] < 3:
        raise SemanticError('round calibration needs native sequence measurement and launches >= 3')
    for (_, passes), cohort in cohorts.items():
        todo = cohort
        for attempt in range(policy['max_rounds']):
            retry = []
            remaining = iter(todo)
            # Target the same physical data volume per episode. Restore
            # the full iteration count on retries if variance is high.
            timed = policy['timed_iterations']
            if not attempt:
                timed = (timed + passes - 1) // passes
            # Bound the number of resident communicators and their GPU buffers.
            while batch := list(islice(remaining, 2)):
                lease.check()
                items = []
                for n in range(policy['launches']):
                    for i in (range(len(batch)) if n % 2 == 0 else reversed(range(len(batch)))):
                        _, small, probe = batch[i]
                        req = LaunchRequest('round-' + uuid.uuid4().hex, attempt, n, i, 'probe',
                                            policy['warmup_iterations'] if n == 0 else 0,
                                            timed, lease=lease)
                        items.append((small, probe, req))
                try:
                    samples = driver.measure_sequence(items, lease=lease)
                except (OSError, ValueError) as exc:
                    evidence = getattr(driver, 'last_evidence', None) or {}
                    if run.active_jobs or not evidence.get('cleanup_confirmed') or not evidence.get('gpu_released'):
                        raise ResourceCleanupError('round calibration cleanup unconfirmed') from exc
                    raise SemanticError('round measurement failed: ' + str(exc)[:300]) from exc
                if run.active_jobs or any(not s.gpu_released for s in samples):
                    raise ResourceCleanupError('round calibration left active GPU work')
                if len(samples) != len(items):
                    raise SemanticError('incomplete native round sequence')
                for i, (key, small, probe) in enumerate(batch):
                    selected = [(r, sample) for (_, _, r), sample in zip(items, samples) if r.pair_index == i]
                    qs, ss = zip(*selected)
                    evidence = qualify(qs, ss, policy['max_cv'])
                    record = dict(key=key, mode=mode, representative=small.xml_sha256,
                                  reference_us=small.prediction.t_pred_us,
                                  probe_bytes=probe.size_accounting['nccl_tests_size_bytes'],
                                  step_bytes=probe.hyperparameters.slice_size_bytes // passes,
                                  reference_rounds=passes, timed_iterations=timed,
                                  channels=small.program.channels, **evidence)
                    records.append(record)
                    emit_event(run, 'round_probe', record)
                    if evidence['qualified']:
                        table[key] = record
                    else:
                        retry.append((key, small, probe))
            if not retry:
                break
            todo = retry
    if set(groups) - table.keys():
        raise SemanticError('unstable round measurements, retaining previous cost model')
    return _with_table(model, table)
