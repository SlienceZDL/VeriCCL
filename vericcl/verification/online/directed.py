"""Independent service curves per directed link, plus bounded exact modes."""
from dataclasses import replace
from collections import defaultdict
from itertools import groupby, islice
from fractions import Fraction
import math

from vericcl.execution.budget import BudgetExhausted
from vericcl.errors import SemanticError
from vericcl.verification.search_coverage import digest
from .component_fitting import FitPolicy, fit_components, _service_key
from .model_publication import model_json, persist_model, profile_key, publish_model, resource_envelopes
from .probe_jobs import ProbeFlow, execute_jobs, fixed_step_grid, mode_jobs, payload_sizes, _mode


def acquisition_settings(inputs):
    from vericcl.workflow_state import plain
    cfg = inputs.request_config
    runtime = cfg['runtime']
    policy = cfg['sketch']['calibration']
    # Reusing a curve for a different payload domain is allowed. Its
    # acquisition settings, tolerances and chain depth must remain the same.
    acquisition = {k: policy.get(k) for k in (
        'chain_steps', 'chain_max_bytes', 'warmup_iterations', 'timed_iterations',
        'launches', 'max_relative_fit_error', 'max_cv')}
    return plain(dict(acquisition=acquisition, environment=runtime['environment'], paths=runtime.get('paths', {}),
                      protocol=runtime['protocol'], datatype=inputs.collective.datatype,
                      reduction=inputs.collective.reduction_op))


def binding(inputs):
    """Bind explicitly imported evidence to the declared hardware and software."""
    from vericcl.workflow_state import plain
    cfg = inputs.request_config
    return digest(dict(acquisition_settings(inputs), topology=plain(cfg['topology']),
                       rank_map=plain(cfg['runtime']['rank_map'])))


def qualified_component(model, key, value):
    """Only freshly revalidated, explicitly projected history may skip a probe."""
    if value is None or not getattr(value, 'qualified', True):
        return False
    if value.source == 'measured':
        return True
    if value.source != 'history':
        return False
    signature = model.metadata.get('subtopology_v1', {}).get('components', {}).get(key)
    return bool(signature and signature == model.metadata.get('calibration_signatures', {}).get(key))


def qualified_profile(model, profile):
    return qualified_component(model, profile_key(profile), profile)


def sealed_version(model):
    raw = model_json(model)
    del raw['version']
    return 'cost-' + digest(raw)[:24]


def check_binding(model, inputs):
    signature = model.metadata.get('per_link_binding')
    settings = inputs.request_config['sketch']['calibration']
    hosts = model.metadata.get('rdma_hosts', {})
    declared = {entry['host'] for entry in inputs.request_config['runtime']['rank_map']}
    if 'round_contention_v1' in model.metadata:
        from vericcl.input.schema import DATATYPE_BYTES
        from vericcl.performance.contention import validate_table
        from vericcl.xml.capacity import simple_payload_capacity
        if signature is None:
            raise SemanticError('unbound round calibration')
        env = inputs.request_config['runtime']['environment']
        step = simple_payload_capacity(int(env['NCCL_BUFFSIZE']), DATATYPE_BYTES[inputs.collective.datatype])
        validate_table(model.metadata['round_contention_v1'], settings, step)
    if not isinstance(hosts, dict) or not set(hosts) <= declared or (hosts and signature is None):
        raise SemanticError('RDMA evidence must belong to the bound rank map')
    if signature is not None:
        if settings['enabled'] and settings.get('granularity') != 'per_link':
            raise SemanticError('enable per_link for further calibration of a bound model')
        if signature != binding(inputs) or model.version != sealed_version(model):
            raise SemanticError('per-link model contents or deployment differ from calibration')
    elif settings.get('granularity') == 'per_link':
        from vericcl.performance.initial import initial_cost_model
        if model != initial_cost_model(inputs):
            raise SemanticError('per-link mode requires a bound per-link cost model')


def _record_hardware(hosts, result):
    if result.status != 'completed':
        return
    identity = result.provenance.get('runtime_identity') or {}
    for rank in identity.get('ranks') or ():
        network = rank.get('network')
        if network is None:
            continue
        devices = {name: facts for name, facts in network.items() if name.startswith('rdma:')}
        if hosts.setdefault(rank['host'], devices) != devices:
            raise SemanticError('RDMA identity or negotiated link changed during component calibration')


def measured_envelopes(model, hosts):
    """An empirical peak over qualified simultaneous vectors per resource.

    This is a lower bound on achievable capacity, not a saturation claim.
    Exact profiles remain authoritative. A single-flow observation cannot
    determine an unprobed many-channel rate. Mark fallback sharing as partial.
    """
    peaks = resource_envelopes(model.profiles, {})
    resources = dict(model.resources)
    for name, rate in peaks.items():
        cap = float(rate)
        resources[name] = math.nextafter(cap, math.inf) if Fraction(str(cap)) < rate else cap
    concurrency = defaultdict(int)
    for p in model.profiles:
        if p.source in {'measured', 'history'} and p.flow_resources:
            for name in p.resources:
                count = sum(name in p.flow_resources[flow] for flow in p.mode)
                concurrency[name] = max(concurrency[name], count)
    metadata = dict(model.metadata, rdma_hosts=hosts,
                    resource_max_measured_flows=dict(concurrency),
                    resource_capacity_rule='peak_over_qualified_flow_vectors',
                    nominal_only_resources=sorted(set(resources) - peaks.keys()))
    if resources != model.resources or hosts != model.metadata.get('rdma_hosts', {}):
        metadata.pop('round_contention_v1', None)
    return replace(model, resources=resources, metadata=metadata)


def _order_modes(extras, context, limit):
    """Give each shared bottleneck an early simultaneous measurement.

    For a bounded run, prefer the observed two-link x two-channel case
    (or the nearest one) over a single enormous all-to-all burst. A burst
    can fail the joint stability test when even one flow is noisy. Never
    truncate a mode, drop sizes or manufacture a profile for another set.
    """
    from vericcl.topology.model import LinkKey
    if limit == 0:
        return
    representatives = {}
    buckets = defaultdict(list)
    links = context.topology.links
    for mode in sorted(extras, key=lambda m: (abs(len(m) - 4), len(m), m)):
        context.lease.check()
        edges = tuple(sorted({(f.src_rank, f.dst_rank, f.kind) for f in mode}))
        buckets[edges].append(mode)
        if limit is None or len(extras) <= limit:
            continue
        members = defaultdict(set)
        for src, dst, _ in edges:
            edge = LinkKey(src, dst)
            for resource in links[edge].resource_ids:
                members[resource].add(edge)
        for resource, distinct in members.items():
            if len(distinct) < 2:
                continue
            priority = (abs(len(mode) - 4), abs(len(distinct) - 2),
                        abs(len({f.channel for f in mode}) - 2), len(mode), mode)
            if resource not in representatives or priority < representatives[resource]:
                representatives[resource] = priority
    emitted = set()
    for resource in sorted(representatives):
        mode = representatives[resource][-1]
        if mode not in emitted:
            emitted.add(mode)
            yield mode
    groups = list(buckets.values())
    i = 0
    while groups:
        remaining = []
        for group in groups:
            if group[i] not in emitted:
                yield group[i]
            if len(group) > i + 1:
                remaining.append(group)
        groups = remaining
        i += 1


def directed_jobs(context, modes=None, *, existing=None, ensure_base=False):
    """Singles are mandatory. A cap applies only to extra concurrency modes.

    During repair only missing physical components are needed. Standalone
    calibration has no XML and retains the complete legacy mode domain.
    """
    if context.classes is not None:
        raise SemanticError('directed measurement cannot expand equivalence classes')
    inputs = context.inputs
    sketch = inputs.request_config['sketch']
    from .probe_jobs import planned_modes
    policy = sketch['calibration']
    limit = policy.get('mode_limit')
    full = policy.get('mode_policy') == 'full' or modes is None
    if full and limit is not None and policy.get('mode_policy') == 'full':
        raise SemanticError('full calibration cannot have a mode limit')
    kinds = ('send', 'rrc') if inputs.collective.reduction_op is not None else ('send',)
    singles = [(ProbeFlow(k, e.src_rank, e.dst_rank),)
               for e in sorted(context.topology.links) for k in kinds]
    singles += [(ProbeFlow(k, r, r),) for r in range(inputs.rank_count)
                for k in (('copy', 'reduce') if len(kinds) == 2 else ('copy',))]
    probes = list(singles) if existing is None or ensure_base else []
    extras = set()
    for mode in modes or ():
        if len(mode) > 1:
            extras.add(tuple(sorted(mode)))
        elif mode and existing is not None:
            probes.append(tuple(mode))
    sizes = payload_sizes(context)
    known = set()
    if existing is not None:
        # A deployment-bound curve only covers its measured payload domain.
        coverage = defaultdict(set)
        for p in existing.profiles:
            if qualified_profile(existing, p):
                coverage[p.mode].update(s for s in sizes if p.min_bytes <= s
                                        and (p.max_bytes is None or s <= p.max_bytes))
        known = {mode for mode, points in coverage.items() if len(points) == len(sizes)}
        extras = {m for m in extras if tuple(sorted(f.flow_id for f in m)) not in known}
        def covered(key):
            return all(qualified_component(existing, 'service:' + key, existing.service_for(key, s))
                       for s in sizes)
        probes = [m for m in probes if not covered(_service_key(m[0]))]
    # Keep only modes, never all (mode, size, path evidence) products in
    # memory. Emit all base services first, even for an interrupted full scan.
    if full and (existing is None or ensure_base):
        for mode in planned_modes(context):
            context.lease.check()
            if len(mode) > 1 and (not known or tuple(sorted(f.flow_id for f in mode)) not in known):
                extras.add(tuple(sorted(mode)))
    probes = list(dict.fromkeys(probes))
    selected = list(islice(_order_modes(extras, context, limit), limit))
    if context.run_context is not None:
        from vericcl.execution.events import emit_event
        emit_event(context.run_context, 'per_link_plan', {
            'policy': 'full' if full and limit is None else ('bounded' if limit is not None else 'observed'),
            'payload_bytes': list(sizes), 'singles': len(probes), 'eligible_modes': len(extras),
            'selected_modes': len(selected), 'omitted_modes': len(extras) - len(selected)})
    return (job for mode in (*probes, *selected)
            for job in mode_jobs(context, (mode,)))


def _followup_jobs(context, primary, updates, *, confirmation):
    """Resolve a weak fit at fixed B, then independently confirm each segment.

    A full-size probe at B/2 leaves no larger valid payload. Bisect the
    widest intervals inside the observed range instead. Never publish a
    proposed breakpoint without a second set of native measurement IDs.
    """
    from vericcl.input.schema import DATATYPE_BYTES
    from .component_fitting import _identity
    sizes = defaultdict(set)
    for record in updates.records:
        if 'summary' in record and not record['confirmation']:
            sizes[record['identity']].add(record['payload_bytes'])
    lookup = {_identity(j, r): j for j, r in primary if r.status == 'completed'
              and r.provenance.get('runtime_identity')}
    requested = defaultdict(set)
    fixed = fixed_step_grid(context.inputs)
    for issue in updates.issues:
        key = issue.get('identity')
        if key not in lookup or key not in sizes:
            continue
        if confirmation:
            requested[key].update(issue.get('confirmation_payloads', ()))
            continue
        if fixed:
            # No bisection or below-floor measurements for the fixed grid.
            # Only retry missing anchors. Confirmation uses fresh native IDs.
            requested[key].update(set(fixed) - sizes[key])
            continue
        if issue.get('reason') in {'poor_fit', 'unidentifiable'}:
            # Three points per segment plus room to place a split.
            unit = DATATYPE_BYTES[lookup[key].datatype]
            grid = set(sizes[key])
            # A nearby tail may be much smaller than the other gaps.
            # Put at least one extra point on each side of the middle.
            if len(grid) == 3:
                a, b, c = sorted(grid)
                grid.update((a + (b - a) // (2 * unit) * unit, b + (c - b) // (2 * unit) * unit))
            while len(grid) < 7:
                ordered = sorted(grid)
                gap, left = max(((b-a, a) for a, b in zip(ordered, ordered[1:])), default=(0, 0))
                if gap < 2 * unit:
                    break
                grid.add(left + gap // (2 * unit) * unit)
            requested[key].update(grid - sizes[key])
        elif issue.get('reason') == 'insufficient_sizes':
            requested[key].update(issue.get('additional_payloads', ()))
    jobs = {}
    for key, points in requested.items():
        proto = lookup[key]
        for size in sorted(points):
            j = _mode(context, proto.category, proto.flows, size)
            jobs[j.job_id] = j
    return list(jobs.values())


def run_directed(context, model, *, initial=None, driver=None, jobs=None):
    """Batch measurements AND publication. Never infer a sibling's service.

    Commit one model per batch of complete groups instead of copying the
    entire model for every edge. Keep completed batches across timeouts.
    """
    from .campaign import CampaignResult
    if context.classes is not None:
        raise SemanticError('per-link calibration must not use representative measurements')
    run = context.run_context
    policy = FitPolicy(context.inputs.request_config['sketch']['calibration']['max_relative_fit_error'],
                       lease=context.lease, confirm_local_points=True)
    original = initial or model
    hosts = dict(model.metadata.get('rdma_hosts', {}))
    observations, confirmations, issues, records = [], [], [], []
    status = 'completed'
    current = model
    expected = defaultdict(set)
    seen = set()
    requested_modes = defaultdict(set)

    safe_state = [True]

    def clean():
        return not (run and run.active_jobs) and safe_state[0]

    def measure(batch, target):
        calls = ([j] for j in batch) if driver is not None and not hasattr(driver, 'execute_batch') else [batch]
        for call in calls:
            pairs = execute_jobs(call, context, driver)
            target.extend(pairs)
            safe_state[0] = all(r.cleanup_confirmed and r.gpu_released for _, r in pairs)
            if not clean():
                break
        return clean()

    try:
        # mode_jobs emits contiguous complete size ladders. A batch never
        # splits the ladder used for one fitted curve.
        source = directed_jobs(context) if jobs is None else jobs
        if isinstance(source, (list, tuple)):
            source = sorted(source, key=lambda job: job.flows)
        groups = (list(group) for _, group in groupby(source, key=lambda job: job.flows))
        while clean():
            batch = [job for group in islice(groups, 64) for job in group]
            if not batch:
                break
            for job in batch:
                if len(job.flows) == 1:
                    expected[_service_key(job.flows[0])].add(job.payload_bytes)
                else:
                    mode = tuple(sorted(f.flow_id for f in job.flows))
                    requested_modes[mode].add(job.payload_bytes)
            offset = len(observations)
            safe = measure(batch, observations)
            primary = observations[offset:]
            # A repeated measurement UUID cannot qualify two different modes.
            def unique(pairs):
                for job, result in pairs:
                    ident = result.provenance.get('measurement_id')
                    if ident and ident in seen:
                        issues.append(dict(reason='duplicate measurement identity', job_id=job.job_id))
                        continue
                    if ident:
                        seen.add(ident)
                    _record_hardware(hosts, result)
                    yield job, result
            primary = list(unique(primary))
            updates = fit_components(primary, policy)
            # Additional sizes can themselves expose a breakpoint. Run
            # confirmation *after* updating the fit, not in the same batch.
            for confirm in (False, True):
                if not safe or not updates.issues:
                    break
                follow = _followup_jobs(context, primary, updates, confirmation=confirm)
                if not follow:
                    continue
                results = []
                safe = measure(follow, results)
                fresh = list(unique(results))
                if confirm:
                    confirmations.extend(fresh)
                    updates = fit_components(primary, policy, confirmations=fresh)
                else:
                    observations.extend(fresh)
                    primary.extend(fresh)
                    updates = fit_components(primary, policy)
            issues.extend(updates.issues)
            records.extend(updates.records)
            if updates.services or updates.profiles:
                current = publish_model(current, updates, initial=original,
                                        current_signatures=updates.signatures)
    except BudgetExhausted as error:
        status = 'budget_exhausted'
        issues.append(dict(reason=str(error)))
    if not clean():
        status = 'cleanup_unconfirmed'
        issues.append(dict(reason=status))
    # One valid subrange must never qualify an entire ladder.
    gaps = {k: sorted(s for s in sizes if not
        qualified_component(current, 'service:' + k, current.service_for(k, s)))
        for k, sizes in expected.items()}
    covered = sorted(k for k, v in gaps.items() if not v)
    missing = sorted(set(expected) - set(covered))
    if missing:
        issues.append(dict(reason='missing_direct_service', keys=missing,
                           missing_bytes={k: gaps[k] for k in missing}))
    profiles = defaultdict(list)
    for p in current.profiles:
        if qualified_profile(current, p):
            profiles[p.mode].append(p)
    incomplete = sorted(m for m, sizes in requested_modes.items() if any(
        not any(p.min_bytes <= s and (p.max_bytes is None or s <= p.max_bytes)
                for p in profiles[m]) for s in sizes))
    if incomplete:
        issues.append(dict(reason='missing_concurrency_profile', count=len(incomplete)))
    if current is not model:
        current = measured_envelopes(current, hosts)
        metadata = dict(current.metadata, per_link_binding=binding(context.inputs))
        current = replace(current, metadata=metadata)
        current = replace(current, version=sealed_version(current))
        if run:
            persist_model(run, current, model_json(model), previous_version=model.version,
                          issues=issues, records=records)
            run.write_json('models/' + current.version + '-components.json', records)
    if run:
        results = [r for _, r in observations + confirmations]
        run.write_json('reports/calibration-resource-state.json', dict(
            campaign_status=status, cleanup_confirmed=all(r.cleanup_confirmed for r in results),
            gpu_released=all(r.gpu_released for r in results), active_jobs=sorted(run.active_jobs),
            safe_to_continue=clean(), observations=len(results)), replace=True)
        report = 'reports/per-link-' + current.version
        suffix = ''
        n = 1
        while (run.root / (report + suffix + '.json')).exists():
            n += 1
            suffix = '-%d' % n
        run.write_json(report + suffix + '.json', dict(
            requested=sorted(expected), measured=covered, missing=missing, status=status,
            payload_bytes=list(payload_sizes(context)), requested_modes=len(requested_modes),
            qualified_modes=len(requested_modes) - len(incomplete), missing_modes=incomplete,
            coverage='partial' if missing or incomplete or status != 'completed' else 'requested',
            observations=len(observations), confirmations=len(confirmations), issues=issues), replace=True)
    return CampaignResult(current, tuple(observations), tuple(confirmations), tuple(issues), status)
