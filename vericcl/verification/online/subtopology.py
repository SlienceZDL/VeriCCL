"""Reuse independently measured physical components on the same or fewer devices.

A rank number identifies an operation only within one request. Match endpoints
first, then the induced directed resource graph, then each original native
signature against fresh observations. Never subset a concurrent rate vector.
"""
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import math

from vericcl.errors import ResourceCleanupError, SemanticError
from vericcl.performance.initial import initial_cost_model
from vericcl.topology import load_topology

from .component_fitting import _qualification, _service_key, component_signature
from .directed import (acquisition_settings, binding, check_binding, measured_envelopes,
                       qualified_component, sealed_version)
from .model_publication import ComponentUpdates, model_json, persist_model, profile_key, publish_model
from .probe_jobs import ProbeContext, ProbeFlow, _category, _mode, execute_jobs, payload_sizes, probe_environment


@dataclass(frozen=True)
class SubtopologySource:
    inputs: object
    model: object
    max_age_s: int = 86400
    label: str = ''


class _Miss(Exception):
    """No safe reuse. Continue with ordinary directed calibration."""


def _require(ok, reason):
    if not ok:
        raise _Miss(reason)


def _placements(inputs):
    rows = inputs.request_config['runtime']['rank_map']
    result = {(row['host'], row['device']): row['rank'] for row in rows}
    _require(len(result) == len(rows) == inputs.rank_count, 'ambiguous placement')
    return result


def _projection(parent, target):
    old, new = _placements(parent), _placements(target)
    _require(new.keys() <= old.keys(), 'not a subset of host/device pairs')
    ranks = {old[dev]: rank for dev, rank in new.items()}
    a, b = (i.request_config['topology'] for i in (parent, target))
    def fields(entry, *excluded):
        return {k: v for k, v in entry.items() if k not in excluded}
    def resources(topology):
        return {r['id']: fields(r, 'id') for r in topology['shared_resources']}
    def local(topology, mapping):
        return {mapping[item['rank']]: fields(item, 'rank') for item in topology['local_costs']
                if item['rank'] in mapping}
    _require(local(a, ranks) == local(b, {v: v for v in ranks.values()}), 'changed local cost declarations')
    a_res, b_res = resources(a), resources(b)
    induced = {(ranks[e['src']], ranks[e['dst']]): e for e in a['directed_links']
               if e['src'] in ranks and e['dst'] in ranks}
    links = {(e['src'], e['dst']): e for e in b['directed_links']}
    _require(induced.keys() == links.keys(), 'different induced directed graph')
    shared = {}
    for edge, src in induced.items():
        dst = links[edge]
        _require(fields(src, 'src', 'dst', 'resources') == fields(dst, 'src', 'dst', 'resources'),
                 'changed physical path or link parameters')
        # Preserve declaration order even when tx and rx have identical
        # incidence after removing the other hosts. Do not derive ranks from names.
        x, y = src.get('resources', ()), dst.get('resources', ())
        _require(len(x) == len(y), 'changed membership')
        for p, q in zip(x, y, strict=True):
            for role in ('-tx', '-rx'):
                _require(p.endswith(role) == q.endswith(role), 'changed resource direction')
            _require(a_res[p] == b_res[q] and shared.setdefault(p, q) == q,
                     'inconsistent shared resource')
    _require(len(set(shared.values())) == len(shared), 'merged shared resources')
    return ranks, shared


def _service_flow(key):
    kind, *parts = key.split(':')
    src, *dst = map(int, parts)
    return ProbeFlow('send' if kind == 'link' else kind, src, dst[0] if dst else src)


def _flow(name):
    kind, src, dst, channel = name.split(':')
    result = ProbeFlow(kind, int(src), int(dst), int(channel.removeprefix('c')))
    _require(result.flow_id == name, 'invalid flow name')
    return result


def _covered(model, key, pieces, sizes, now, ttl):
    def fresh(p):
        if not qualified_component(model, key, p) or p.max_bytes is None:
            return False
        stamp = datetime.fromisoformat(p.measured_at.replace('Z', '+00:00'))
        return 0 <= (now - stamp).total_seconds() <= ttl
    eligible = tuple(p for p in pieces if fresh(p) and any(p.min_bytes <= s <= p.max_bytes for s in sizes))
    # Exact-point fits and gaps are not intervals. If one point is missing,
    # remeasure that component's ladder together, with the ordinary fitter.
    if all(any(p.min_bytes <= s <= p.max_bytes for p in eligible) for s in sizes):
        return eligible
    return ()


def _prepare(probes, source, sizes):
    original, parent, target = source.inputs, source.model, probes.inputs
    check_binding(parent, original)
    _require(parent.metadata.get('per_link_binding'), 'unbound source')
    _require(type(source.max_age_s) is int and source.max_age_s > 0, 'invalid lifetime')
    a, b = (i.request_config['sketch'] for i in (original, target))
    _require(all(s['calibration'].get('granularity') == 'per_link' for s in (a, b))
             and a['collective'] == b['collective'] and acquisition_settings(original) == acquisition_settings(target),
             'different collective, probe environment, acquisition or fitting policy')
    ranks, shared = _projection(original, target)
    now = datetime.now(timezone.utc)
    services = {}
    for key, values in parent.services.items():
        pieces = _covered(parent, 'service:' + key, values, sizes, now, source.max_age_s)
        if not pieces:
            continue
        flow = _service_flow(key)
        if flow.src_rank in ranks and flow.dst_rank in ranks:
            services[flow] = pieces
    _require(services, 'no complete fresh service ladders')
    grouped = defaultdict(list)
    for profile in parent.profiles:
        grouped[profile_key(profile)].append(profile)
    profiles = {}
    for key, values in grouped.items():
        pieces = _covered(parent, key, values, sizes, now, source.max_age_s)
        if not pieces:
            continue
        mode = tuple(sorted(_flow(name) for name in pieces[0].mode))
        if all(f.src_rank in ranks and f.dst_rank in ranks for f in mode):
            profiles[mode] = pieces
    return ranks, shared, services, profiles


def _mapped(flow, ranks):
    return replace(flow, src_rank=ranks[flow.src_rank], dst_rank=ranks[flow.dst_rank])


def _checks(probes, ranks, services, sizes):
    """Cover every device, both inter-host directions and local primitive kinds."""
    by_rank = {r['rank']: r['host'] for r in probes.inputs.request_config['runtime']['rank_map']}
    examples = {}
    for f in sorted(services):
        t = _mapped(f, ranks)
        a, b = by_rank[t.src_rank], by_rank[t.dst_rank]
        # Every inter-host send tests its actual endpoint/rail. A representative
        # of each other primitive per ordered host pair checks the kernel.
        group = (t.kind, a, b, t.flow_id if a != b and t.kind == 'send' else '')
        examples.setdefault(group, (t, f))
    covered = {r for t, _ in examples.values() for r in (t.src_rank, t.dst_rank)}
    for f in sorted(services):
        t = _mapped(f, ranks)
        if t.src_rank not in covered or t.dst_rank not in covered:
            examples[t.flow_id] = (t, f)
            covered.update((t.src_rank, t.dst_rank))
    jobs, short = [], set()
    for t, f in examples.values():
        # A bandwidth check alone may hide a latency change. Also sample
        # a small send for each ordered host pair, including the local fabric.
        pair = by_rank[t.src_rank], by_rank[t.dst_rank]
        anchors = [sizes[-1]]
        if t.kind == 'send' and pair not in short:
            short.add(pair)
            anchors.append(sizes[0])
        for size in anchors:
            job = _mode(probes, _category((t,)), (t,), size)
            cost = next(p for p in services[f] if p.covers(size))
            jobs.append((job, cost.alpha_us + size * cost.beta_us_per_byte))
    return jobs


def _live(probes, checks, driver, audit):
    """Fresh native launches are independent checks, never fit evidence."""
    expected = {j.job_id: value for j, value in checks}
    devices, networks, seen = {}, {}, set()
    cfg = probes.inputs.request_config['sketch']['calibration']
    tolerance = cfg['max_relative_fit_error']
    pending = [j for j, _ in checks]
    for attempt in range(2):
        repeat = []
        pairs = execute_jobs(pending, probes, driver)
        run = probes.run_context
        if (run and (run.active_jobs or (run.root / 'live/native-resource-ownership.json').exists())
                or any(not (r.cleanup_confirmed and r.gpu_released) for _, r in pairs)):
            raise ResourceCleanupError('subtopology check left unconfirmed native ownership')
        for job, result in pairs:
            stats = _qualification(job, result)
            identity = result.provenance['measurement_id']
            _require(identity not in seen, 'duplicate check measurement')
            seen.add(identity)
            runtime = result.provenance['runtime_identity']
            _require(runtime['task_scope'] is None and runtime['protocol'] == 'Simple'
                     and runtime['environment'] == probe_environment(probes.inputs)
                     and len(runtime['ranks']) == len(job.rank_map), 'incomplete native identity')
            for placement, row in zip(job.rank_map, runtime['ranks'], strict=True):
                host = placement['host']
                endpoint = (host, placement['device'])
                facts = dict(row, network=None)
                _require((row['host'], row['device']) == endpoint and row['gpu']['uuid']
                         and row['runtime_library']['sha256'] and row['binary_sha256']
                         and devices.setdefault(endpoint, facts) == facts, 'inconsistent native identity')
                if job.host_scope == 'inter':
                    net = row['network']
                    _require(net and any(k.startswith('rdma:') and v for k, v in net.items())
                             and networks.setdefault(host, net) == net, 'missing or inconsistent RDMA identity')
            measured = stats[job.flows[0].flow_id]['median_us']
            estimate = expected[job.job_id]
            error = abs(estimate - measured) / measured
            audit['checks'].append(dict(flow=job.flows[0].flow_id, payload=job.payload_bytes,
                                        estimate_us=estimate, measured_us=measured, relative_error=error,
                                        execution_id=job.execution_id, measurement_id=identity, attempt=attempt + 1))
            if not math.isfinite(error) or error > tolerance:
                repeat.append(replace(job, execution_id=None))
        if not repeat:
            break
        pending = repeat
    _require(not repeat, 'persistent time drift on target')
    _require(len({r['gpu']['uuid'] for r in devices.values()}) == len(devices), 'duplicated GPU identity')
    return devices, networks


def _rebind(probes, source, prepared, sizes, live, audit):
    ranks, shared, services, profiles = prepared
    devices, networks = live
    parent = source.model
    old = ProbeContext(source.inputs, load_topology(source.inputs), probes.lease)
    signatures = parent.metadata['calibration_signatures']
    updates, vectors, new_signatures = {}, [], {}
    hosts = {h: {k: v for k, v in net.items() if k.startswith('rdma:')} for h, net in networks.items()}
    _require(all(parent.metadata.get('rdma_hosts', {}).get(h) == net for h, net in hosts.items()),
             'changed RDMA deployment')

    def signature(job):
        rows = []
        for item in job.rank_map:
            h = item['host']
            net = networks[h] if job.host_scope == 'inter' else None
            rows.append(dict(devices[h, item['device']], network=net))
        return component_signature(job, dict(ranks=rows, environment=probe_environment(probes.inputs),
                                             protocol='Simple', task_scope=None))

    # Reconstruct both jobs. Topology facts include the entire membership of
    # each shared resource, so just renaming keys could never rebind a digest.
    for mode in sorted(set(profiles) | {(f,) for f in services}):
        probes.lease.check()
        converted = tuple(_mapped(f, ranks) for f in mode)
        try:
            before = _mode(old, _category(mode), mode, sizes[-1])
            after = _mode(probes, _category(converted), converted, sizes[-1])
        except SemanticError:
            # E.g. the small job allows four channels and this vector uses c7.
            continue
        if (before.chain_steps != after.chain_steps or
                tuple(ranks[i['original_rank']] for i in before.rank_map)
                != tuple(i['original_rank'] for i in after.rank_map)):
            continue
        try:
            original, current = signature(before), signature(after)
        except KeyError:
            # A direction without a fresh endpoint/network check must be probed.
            continue
        if len(mode) == 1 and mode[0] in services:
            key = _service_key(converted[0])
            _require(signatures.get('service:' + _service_key(mode[0])) == original,
                     'original service identity differs from live hardware or software')
            updates[key] = tuple(replace(v, source='history') for v in services[mode[0]])
            new_signatures['service:' + key] = current
        if mode not in profiles:
            continue
        names = {f.flow_id: t.flow_id for f, t in zip(mode, converted, strict=True)}
        for p in profiles[mode]:
            _require(signatures.get(profile_key(p)) == original
                     and p.resources == before.resources and dict(p.flow_resources) == dict(before.flow_resources),
                     'original profile identity or membership differs')
            v = replace(p, mode=tuple(names.values()), source='history',
                        resources=after.resources, flow_resources=dict(after.flow_resources),
                        rates={names[k]: v for k, v in p.rates.items()},
                        startup_us={names[k]: v for k, v in p.startup_us.items()})
            new_signatures[profile_key(v)] = current
            vectors.append(v)
    _require(updates, 'no applicable services after remapping')
    nominal = initial_cost_model(probes.inputs)
    projected = ComponentUpdates(updates, tuple(vectors), new_signatures)
    result = publish_model(nominal, ComponentUpdates(), history=projected, current_signatures=new_signatures)
    result = measured_envelopes(result, hosts)
    summary = dict(parent=parent.version, source_binding=parent.metadata['per_link_binding'],
                   max_age_s=source.max_age_s, ranks={str(k): v for k, v in sorted(ranks.items())},
                   shared_resources=shared, services=len(updates),
                   concurrent_modes=len({v.mode for v in vectors if len(v.mode) > 1}),
                   payload_bytes=list(sizes), components=new_signatures)
    audit.update({k: v for k, v in summary.items() if k != 'components'})
    result = replace(result, metadata=dict(result.metadata, per_link_binding=binding(probes.inputs),
                                           subtopology_v1=summary))
    result = replace(result, version=sealed_version(result))
    check_binding(result, probes.inputs)
    return result


def seed_subtopology(probes, sources, driver=None):
    """Choose one compatible source. If unavailable, return None for a normal run.

    sources is an iterable of SubtopologySource, in preference order. Stop after
    the first complete candidate. No merging of measurements across parents.
    """
    from vericcl.execution.events import emit_event
    run = probes.run_context
    sizes = payload_sizes(probes)
    audit = dict(status='miss', payload_bytes=list(sizes), skipped=[], checks=[])
    result = None
    best = None
    total = len(probes.topology.links) + probes.inputs.rank_count
    if probes.inputs.collective.reduction_op is not None:
        total *= 2
    audit['required_services'] = total
    for source in sources:
        probes.lease.check()
        try:
            prepared = _prepare(probes, source, sizes)
        except (_Miss, SemanticError, ValueError, KeyError, TypeError, AttributeError) as error:
            audit['skipped'].append(dict(source=source.label, reason=str(error)))
            continue
        if best is None or len(prepared[2]) > len(best[1][2]):
            best = source, prepared
        if len(prepared[2]) == total:
            break
    if best:
        source, prepared = best
        audit.update(source=source.label, parent=source.model.version)
        ranks, _, services, _ = prepared
        checks = _checks(probes, ranks, services, sizes)
        try:
            live = _live(probes, checks, driver, audit)
            result = _rebind(probes, source, prepared, sizes, live, audit)
        except (_Miss, ValueError, KeyError, TypeError, AttributeError) as error:
            audit['reason'] = str(error)
        if result is not None:
            audit.update(status='projected', version=result.version)
            if run:
                nominal = initial_cost_model(probes.inputs)
                persist_model(run, result, model_json(nominal), previous_version=nominal.version)
    if run:
        run.write_json('reports/subtopology.json', audit, replace=True)
        emit_event(run, 'subtopology_calibration', {k: audit.get(k) for k in
                   ('status', 'parent', 'source', 'version', 'required_services', 'services', 'concurrent_modes', 'reason')})
    return result
