"""Use mathematical fixtures only. Real launch results are not checked into tests."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.unit.input.v5_support import request_documents, write_request
from tests.unit.online.test_component_measurements import mathematical_native_contract
from vericcl.errors import InputValidationError, SemanticError
from vericcl.execution.budget import StandaloneLease
from vericcl.input.loader import load_request
from vericcl.performance.initial import initial_cost_model
from vericcl.performance.serialization import model_from_json
from vericcl.topology import load_topology
from vericcl.verification.online.directed import directed_jobs, check_binding, run_directed
from vericcl.verification.online.model_publication import model_json
from vericcl.verification.online.probe_jobs import (ProbeContext, ProbeFlow, payload_sizes,
                                                    planned_modes, probe_buffsize)
from vericcl.workflow_v5 import accept_candidate


def context(tmp_path, **settings):
    docs = request_documents('allreduce', 3)
    for e in docs['topology']['directed_links']:
        if e['src'] == 0:
            e['resources'] = ['nic']
    docs['topology']['shared_resources'] = [dict(id='nic', kind='nic', capacity_bytes_per_us=100.)]
    docs['sketch']['solver'].update(max_channels=4)
    docs['sketch']['calibration'].update(enabled=True, granularity='per_link', max_relative_fit_error=.01,
                                          job_timeout_s=100, **settings)
    docs['sketch']['budgets'].update(max_online_validation_per_round_s=300, max_online_validation_total_s=600)
    docs['sketch']['repair'] = dict(refinement_factors=[])
    docs['runtime']['environment']['NCCL_BUFFSIZE'] = '1536'
    inputs = load_request(write_request(tmp_path, docs))
    return ProbeContext(inputs, load_topology(inputs), StandaloneLease.after(30))


def test_full_covers_original_link_widths_and_every_shared_pair_at_each_size(tmp_path):
    ctx = context(tmp_path, mode_policy='full')
    jobs = list(directed_jobs(ctx))
    assert set((j.flows, j.payload_bytes) for j in jobs) == {
        (tuple(sorted(mode)), payload) for mode in planned_modes(ctx) for payload in payload_sizes(ctx)}
    assert len({j.job_id for j in jobs}) == len(jobs)
    for kind in ('send', 'rrc'):
        for width in (1, 2, 3, 4):
            group = tuple(ProbeFlow(kind, 0, dst, ch) for dst in (1, 2) for ch in range(width))
            assert {j.payload_bytes for j in jobs if j.flows == group} == set(payload_sizes(ctx))


def test_real_buffer_tails_other_partition_sizes_and_nonprefix_channel_ids(tmp_path):
    ctx = context(tmp_path, payload_sizes=[32, 512])
    ctx.slice_sizes = (1536, 1600)
    assert probe_buffsize(ctx.inputs) == 1536
    assert {32, 64, 256, 512, 768} <= set(payload_sizes(ctx))
    mode = (ProbeFlow('send', 0, 1, 3), ProbeFlow('rrc', 0, 2, 2))
    jobs = list(directed_jobs(ctx, [mode, tuple(reversed(mode))]))
    assert {j.payload_bytes for j in jobs if len(j.flows) == 2} == set(payload_sizes(ctx))
    assert max(j.payload_bytes for j in jobs) <= 768
    assert len({j.chain_steps for j in jobs}) == 1
    assert all(set(j.flows) == set(mode) for j in jobs if len(j.flows) == 2)


def test_mode_limit_does_not_remove_direction_local_or_size_coverage(tmp_path):
    ctx = context(tmp_path, mode_limit=0)
    jobs = list(directed_jobs(ctx))
    assert all(len(j.flows) == 1 for j in jobs)
    assert len(jobs) == (6 * 2 + 3 * 2) * len(payload_sizes(ctx))
    with pytest.raises(InputValidationError):
        context(tmp_path, mode_limit=1, mode_policy='full')


class Fixture:
    driver_kind = 'native_msccl'

    def execute(self, job, context):
        return mathematical_native_contract(job, factor=job.flows[0].src_rank + 1)


def test_orientation_reuse_and_binding(tmp_path):
    ctx = context(tmp_path, mode_limit=0)
    model = initial_cost_model(ctx.inputs)
    result = run_directed(ctx, model, driver=Fixture())
    assert not result.issues
    updated = model_from_json(model_json(result.model))
    check_binding(updated, ctx.inputs)
    with pytest.raises(SemanticError, match='differ from calibration'):
        check_binding(updated, context(tmp_path, mode_limit=0, chain_steps=2).inputs)
    from vericcl.verification.online.directed import sealed_version
    unknown = replace(updated, metadata=dict(updated.metadata, rdma_hosts={'not-a-worker': {}}))
    with pytest.raises(SemanticError, match='bound rank map'):
        check_binding(replace(unknown, version=sealed_version(unknown)), ctx.inputs)
    for kind in ('link', 'rrc'):
        a, b = (updated.service_for(kind + ':' + pair, 768) for pair in ('0:1', '1:0'))
        assert a.source == b.source == 'measured'
        assert b.beta_us_per_byte == pytest.approx(2 * a.beta_us_per_byte)
        outside = updated.service_for(kind + ':0:1', 1024)
        assert outside is None or outside.source != 'measured'
    assert not list(directed_jobs(ctx, [(ProbeFlow('send', 0, 1),)], existing=updated))
    assert not list(directed_jobs(ctx, [], existing=updated, ensure_base=True))
    # Re-use for a new band must check all directions, not just the best XML.
    key = 'link:1:0'
    partial = replace(updated, services={**updated.services, key: model.services[key]})
    repair = list(directed_jobs(ctx, [], existing=partial, ensure_base=True))
    assert {job.flows for job in repair} == {(ProbeFlow('send', 1, 0),)}
    assert {job.payload_bytes for job in repair} == set(payload_sizes(ctx))
    with pytest.raises(SemanticError):
        check_binding(replace(updated, version='initial-forged', metadata={}), ctx.inputs)
    with pytest.raises(SemanticError):
        check_binding(replace(updated, resources={**updated.resources, 'nic': 55.}), ctx.inputs)
    docs = request_documents('allreduce', 3)
    with pytest.raises(SemanticError):
        check_binding(updated, load_request(write_request(tmp_path, docs)))


def test_loss_of_release_stops_further_calls(tmp_path):
    class Broken(Fixture):
        def execute(self, job, context):
            return replace(super().execute(job, context), gpu_released=False)
    ctx = context(tmp_path, mode_limit=0)
    result = run_directed(ctx, initial_cost_model(ctx.inputs), driver=Broken())
    assert result.status == 'cleanup_unconfirmed' and len(result.observations) == 1
    assert not any(c.source == 'measured' for parts in result.model.services.values() for c in parts)


def test_shortlist_can_overturn_prior_only_after_all_gates():
    def candidate(t):
        return SimpleNamespace(can_execute=True, sidecar={'request_contract': {'inplace': True}},
                               prediction=SimpleNamespace(exact_completion_ratio=(t, 1), model_version='a'))
    good = dict(measured_required=True, trace_complete=True, trace_evidence_kind='native_msccl',
                measured_accepted=True)
    a, b = candidate(1), candidate(2)
    assert not accept_candidate(a, b, good).accepted
    assert accept_candidate(a, b, good, shortlist=True).accepted
    for missing in good:
        assert not accept_candidate(a, b, {**good, missing: False}, shortlist=True).accepted
    b.can_execute = False
    assert not accept_candidate(a, b, good, shortlist=True).accepted


def test_pcie_negotiation_is_distinct_from_port_rate_and_bound_to_reuse(tmp_path, monkeypatch):
    from vericcl.verification.online.remote import rdma_inventory, NativeProbeDriver
    from vericcl.verification.online.directed import _record_hardware

    root = tmp_path / 'sysfs'
    for name, value in [('ports/1/rate', '100 Gb/sec (4X EDR)'),
                        ('device/current_link_speed', '2.5 GT/s PCIe'), ('device/current_link_width', '4')]:
        f = root / 'ib_2' / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(value + '\n')
    data = rdma_inventory(root)
    assert data['rdma:ib_2']['ports/1/rate'].startswith('100')
    hosts = {}
    rank = {'host': 'worker', 'network': data}
    result = SimpleNamespace(status='completed', provenance={'runtime_identity': {'ranks': [rank]}})
    _record_hardware(hosts, result)
    driver = NativeProbeDriver()
    monkeypatch.setattr(driver, '_helper', lambda *args: rdma_inventory(root))
    ctx = context(tmp_path, mode_limit=0)
    driver.check_rdma(ctx, hosts)
    (root / 'ib_2/device/current_link_width').write_text('16')
    with pytest.raises(SemanticError, match='recalibration'):
        driver.check_rdma(ctx, hosts)
    rank['network'] = rdma_inventory(root)
    with pytest.raises(SemanticError, match='changed during'):
        _record_hardware(hosts, result)


def test_resource_rates_are_fit_from_simultaneous_vectors_not_advertised_peak(tmp_path):
    from vericcl.verification.online.directed import measured_envelopes
    from vericcl.performance.profiles import RateProfile
    model = initial_cost_model(context(tmp_path).inputs)
    flows = ('send:0:1:c0', 'send:0:2:c0')
    profile = RateProfile('same-nic', flows, dict(zip(flows, (14., 19.))), ('nic',),
                          measured_at='2026-01-01T00:00:00Z', flow_resources={f: ('nic',) for f in flows})
    updated = measured_envelopes(replace(model, profiles=(profile,)), {})
    assert model.resources['nic'] == 100
    assert updated.metadata['resource_max_measured_flows']['nic'] == 2
    assert updated.resources['nic'] == 33
    assert 'nic' not in updated.metadata['nominal_only_resources']
    assert 'link:0:1' in updated.metadata['nominal_only_resources']


def test_poor_fit_at_cap_splits_inside_range_and_requires_new_confirmation(tmp_path):
    ctx = context(tmp_path, mode_limit=0)
    original = initial_cost_model(ctx.inputs)
    jobs = [job for job in directed_jobs(ctx) if job.flows == (ProbeFlow('send', 0, 1),)]
    maximum = max(j.payload_bytes for j in jobs)
    breakpoint = sorted(j.payload_bytes for j in jobs)[1]

    class Piecewise(Fixture):
        def execute(self, job, context):
            result = mathematical_native_contract(job, factor=1 if job.payload_bytes <= breakpoint else 3)
            result.provenance['measurement_id'] = job.execution_id
            return result

    result = run_directed(ctx, original, driver=Piecewise(), jobs=jobs)
    assert not result.issues
    assert len(result.observations) == len(result.confirmations) == 7
    assert max(j.payload_bytes for j, _ in result.observations) == maximum
    assert len({j.execution_id for j, _ in result.observations + result.confirmations}) == 14
    assert result.model.service_for('link:0:1', maximum).beta_us_per_byte == pytest.approx(.03)

    class Duplicate(Piecewise):
        def execute(self, job, context):
            result = super().execute(job, context)
            result.provenance['measurement_id'] = job.job_id
            return result

    rejected = run_directed(ctx, original, driver=Duplicate(), jobs=jobs)
    assert rejected.issues
    assert rejected.model.service_for('link:0:1', maximum).source != 'measured'


def test_bounded_prioritizes_shared_resource_without_projecting_or_dropping_sizes(tmp_path):
    ctx = context(tmp_path, mode_limit=1)
    modes = [tuple(ProbeFlow('send', 0, dst, ch) for dst in destinations for ch in range(width))
             for destinations, width in [((1, 2), 4), ((1,), 4), ((1, 2), 2)]]
    jobs = [j for j in directed_jobs(ctx, modes) if len(j.flows) > 1]
    assert {j.flows for j in jobs} == {modes[-1]}
    assert {j.payload_bytes for j in jobs} == set(payload_sizes(ctx))
    all_jobs = directed_jobs(context(tmp_path), modes)
    assert {j.flows for j in all_jobs if len(j.flows) > 1} == set(modes)


@pytest.mark.parametrize('kind', ['copy', 'reduce'])
def test_nonlinear_local_cost_only_applies_to_independently_confirmed_sizes(tmp_path, kind):
    ctx = context(tmp_path, mode_limit=0)
    original = initial_cost_model(ctx.inputs)
    jobs = [job for job in directed_jobs(ctx) if job.flows[0].flow_id == kind + ':0']
    sizes = sorted(j.payload_bytes for j in jobs)
    assert len(sizes) == 3

    class Nonlinear(Fixture):
        def __init__(self, drift=False):
            self.seen = set()
            self.drift = drift

        def execute(self, job, context):
            factor = 4 if job.payload_bytes == sizes[1] else 1
            if self.drift and job.payload_bytes in self.seen:
                factor *= 1.1
            self.seen.add(job.payload_bytes)
            result = mathematical_native_contract(job, factor=factor)
            result.provenance['measurement_id'] = job.execution_id
            return result

    key = kind + ':0'
    good = run_directed(ctx, original, driver=Nonlinear(), jobs=jobs)
    assert len(good.confirmations) == 3 and not good.issues
    for s in sizes:
        piece = good.model.service_for(key, s)
        assert piece.source == 'measured' and piece.min_bytes == piece.max_bytes == s
        assert piece.alpha_us + s * piece.beta_us_per_byte == pytest.approx(
            (4 if s == sizes[1] else 1) * (2 + .01 * s))
    assert good.model.service_for(key, sizes[0] + 1) == original.service_for(key, sizes[0] + 1)
    bad = run_directed(ctx, original, driver=Nonlinear(drift=True), jobs=jobs)
    assert bad.issues and bad.model.service_for(key, sizes[1]) == original.service_for(key, sizes[1])
