"""Mathematical driver contracts. No saved or real native measurements."""
from dataclasses import replace
from datetime import datetime, timezone

import pytest

from tests.unit.input.v5_support import request_documents, write_request
from tests.unit.online.test_component_measurements import mathematical_native_contract
from vericcl.errors import ResourceCleanupError, SemanticError
from vericcl.execution.budget import StandaloneLease
from vericcl.input.loader import load_request
from vericcl.performance.initial import initial_cost_model
from vericcl.performance.serialization import model_from_json
from vericcl.topology import load_topology
from vericcl.verification.online.component_fitting import _identity
from vericcl.verification.online.directed import check_binding, directed_jobs, run_directed, sealed_version
from vericcl.verification.online.model_publication import model_json, profile_key
from vericcl.verification.online.probe_jobs import ProbeContext, ProbeFlow, probe_environment
from vericcl.verification.online.subtopology import SubtopologySource, seed_subtopology


def make(tmp_path, ids, *, op='allreduce', change=None):
    docs = request_documents(op, len(ids))
    docs['runtime']['rank_map'] = [dict(rank=i, host='worker-' + str(h), device=0) for i, h in enumerate(ids)]
    cfg = docs['sketch']
    cfg['hyperparameters'].update(total_size_bytes=4 << 20, slice_size_bytes=512 << 10)
    cfg['solver'].update(max_channels=4)
    cfg['calibration'].update(enabled=True, granularity='per_link', mode_limit=8,
                              job_timeout_s=60, max_relative_fit_error=.15, chain_steps=4)
    cfg['budgets'].update(max_online_validation_per_round_s=100, max_online_validation_total_s=300)
    topo = docs['topology']
    topo['nodes'] = [dict(id=i, ranks=[i]) for i in range(len(ids))]
    topo['shared_resources'] = [dict(id=f'{i}-{direction}', kind='nic', capacity_bytes_per_us=100.)
                                for i in range(len(ids)) for direction in ('tx', 'rx')]
    for link in topo['directed_links']:
        link['resources'] = [f"{link['src']}-tx", f"{link['dst']}-rx"]
    if change:
        change(docs)
    inputs = load_request(write_request(tmp_path, docs))
    return ProbeContext(inputs, load_topology(inputs), StandaloneLease.after(60))


class Fixture:
    driver_kind = 'native_msccl'
    drift = 1
    swap = False
    unsafe = False

    def execute(self, job, context):
        rows = []
        for r in job.rank_map:
            host = r['host']
            uid = host if not self.swap else 'new-' + host
            rows.append(dict(host=host, gpu={'uuid': uid}, device=0, binary_sha256='fixture',
                             runtime_library={'sha256': 'fixture'},
                             network={'rdma:0': {'node_guid': host}} if job.host_scope == 'inter' else None))
        factor = (int(rows[0]['host'][-1]) + 1) * self.drift
        if job.flows[0].src_rank > job.flows[0].dst_rank:
            factor *= 2
        r = mathematical_native_contract(job, factor=factor)
        runtime = dict(environment=probe_environment(context.inputs), ranks=rows, protocol='Simple', task_scope=None)
        return replace(r, gpu_released=not self.unsafe, provenance=dict(r.provenance,
                       measurement_id=job.execution_id, measured_at=datetime.now(timezone.utc).isoformat(),
                       runtime_identity=runtime))


def vector(u, v):
    return (ProbeFlow('send', u, v, 1), ProbeFlow('rrc', u, v, 3))


def source(tmp_path):
    a = make(tmp_path, (0, 1, 2, 3))
    extra = (*vector(1, 3), ProbeFlow('send', 1, 2, 0))
    jobs = directed_jobs(a, [vector(1, 3), extra])
    fitted = run_directed(a, initial_cost_model(a.inputs), driver=Fixture(), jobs=jobs)
    assert not fitted.issues
    return SubtopologySource(a.inputs, fitted.model)


def test_noncontiguous_induced_graph_and_full_signatures(tmp_path):
    big = source(tmp_path)
    ctx = make(tmp_path, (1, 3))
    before = model_json(big.model)
    with pytest.raises(SemanticError):
        check_binding(big.model, ctx.inputs)
    result = seed_subtopology(ctx, [big], Fixture())
    assert model_json(big.model) == before
    assert result is not None
    small = model_from_json(model_json(result))
    check_binding(small, ctx.inputs)
    assert small.metadata['subtopology_v1']['ranks'] == {'1': 0, '3': 1}
    assert set(small.metadata['rdma_hosts']) == {'worker-1', 'worker-3'}
    assert 'round_contention_v1' not in small.metadata
    assert small.service_for('rrc:0:1', 131072).source == 'history'
    assert small.service_for('reduce:1', 131072).alpha_us == pytest.approx(8)
    assert small.service_for('link:1:0', 131072).alpha_us == pytest.approx(8)
    assert small.service_for('link:0:1', 131072).alpha_us == pytest.approx(4)
    assert small.service_for('copy:0', 131072).measured_at == big.model.service_for('copy:1', 131072).measured_at
    assert not list(directed_jobs(ctx, [vector(0, 1)], ensure_base=True, existing=small))
    vectors = [p for p in small.profiles if len(p.mode) > 1]
    assert len(vectors) == 1
    p = vectors[0]
    assert set(p.mode) == {'send:0:1:c1', 'rrc:0:1:c3'}
    assert p.resources == ('0-tx', '1-rx', 'link:0:1')
    assert set(p.flow_resources) == set(p.rates) == set(p.startup_us) == set(p.mode)
    assert small.metadata['resource_max_measured_flows']['0-tx'] == 2
    assert big.model.metadata['resource_max_measured_flows']['1-tx'] == 3
    for j in directed_jobs(ctx, [vector(0, 1)]):
        key = profile_key(p) if len(j.flows) == 2 else 'service:' + (
            j.flows[0].flow_id.replace('send:', 'link:').removesuffix(':c0'))
        assert small.metadata['calibration_signatures'][key] == _identity(j, Fixture().execute(j, ctx))
    assert list(directed_jobs(ctx, [vector(1, 0)], existing=small))
    assert list(directed_jobs(ctx, [vector(0, 1)[:1] + (ProbeFlow('rrc', 0, 1, 2),)], existing=small))
    assert seed_subtopology(ctx, [replace(big, model=replace(big.model, version='altered'))], Fixture()) is None
    with pytest.raises(SemanticError):
        check_binding(replace(small, resources={}), ctx.inputs)


def test_missing_or_expired_component_remeasured_without_sibling(tmp_path):
    big = source(tmp_path)
    ctx = make(tmp_path, (1, 3))
    data = model_json(big.model)
    for piece in data['services']['link:1:3']:
        if piece['source'] == 'measured':
            piece['measured_at'] = '2000-01-01T00:00:00Z'
    altered = model_from_json(data)
    donor = replace(big, model=replace(altered, version=sealed_version(altered)))
    model = seed_subtopology(ctx, [donor], Fixture())
    jobs = list(directed_jobs(ctx, [], existing=model, ensure_base=True))
    assert {j.flows for j in jobs} == {(ProbeFlow('send', 0, 1),)}
    measured = run_directed(ctx, model, initial=initial_cost_model(ctx.inputs), driver=Fixture(), jobs=jobs)
    check_binding(measured.model, ctx.inputs)
    assert measured.model.service_for('link:0:1', 131072).source == 'measured'
    assert measured.model.service_for('link:1:0', 131072).source == 'history'
    assert not list(directed_jobs(ctx, [], existing=measured.model, ensure_base=True))
    assert seed_subtopology(ctx, [donor, big], Fixture()).metadata['subtopology_v1']['parent'] == big.model.version


def test_do_not_infer_or_inherit_missing_coverage_or_changed_deployment(tmp_path):
    big = source(tmp_path)
    for ctx in (
        make(tmp_path, (0, 4)), make(tmp_path, (1, 3), op='allgather'),
        make(tmp_path, (1, 3), change=lambda d: d['runtime']['environment'].update(NCCL_BUFFSIZE='8192')),
        make(tmp_path, (1, 3), change=lambda d: d['topology']['directed_links'][0].update(alpha_us=2)),
        make(tmp_path, (1, 3), change=lambda d: d['topology']['shared_resources'][0].update(capacity_bytes_per_us=50.)),
        make(tmp_path, (1, 3), change=lambda d: d['sketch']['calibration'].update(payload_sizes=[65536])),
    ):
        assert seed_subtopology(ctx, [big], Fixture()) is None
    ctx = make(tmp_path, (1, 3))
    driver = Fixture()
    driver.swap = True
    assert seed_subtopology(ctx, [big], driver) is None
    driver.swap, driver.drift = False, 2
    assert seed_subtopology(ctx, [big], driver) is None
    driver.unsafe = True
    with pytest.raises(ResourceCleanupError):
        seed_subtopology(ctx, [big], driver)


def test_solve_cli_snapshots_parent_but_keeps_nominal_request(tmp_path, monkeypatch):
    import json
    from vericcl.cli import lifecycle
    from vericcl.cli.main import main

    src, dst = tmp_path / 'parent', tmp_path / 'target'
    src.mkdir()
    dst.mkdir()
    big = source(src)
    path = src / 'model.json'
    path.write_text(json.dumps(model_json(big.model)))
    make(dst, (1, 3))
    called = []
    def inspect(request, context, services):
        assert request.cost_model is None
        assert services.subtopology_sources[0].model.version == big.model.version
        assert (context.root / 'input_snapshot/source-model.json').read_bytes() == path.read_bytes()
        assert (context.root / 'input_snapshot/source-runtime.json').read_bytes() == (src / 'runtime.json').read_bytes()
        called.append(request.purpose)
        return 0
    monkeypatch.setattr(lifecycle, '_execute', inspect)
    args = ['solve', '--case', 'reuse', '--project-root', str(tmp_path), '--reuse-per-link', str(src), str(path)]
    for key in ('topology', 'sketch', 'runtime', 'atom'):
        args.extend(['--' + key, str(dst / (key + '.json'))])
    assert main(args) == 0
    assert called == ['solve']


def test_fixed_grid_never_tracks_off_grid_tails_or_changes_the_buffer(tmp_path):
    from vericcl.verification.online.probe_jobs import payload_sizes
    for buffer in (1048576, 2097152, 4194304, 16777216):
        def edit(d, buffer=buffer):
            d['runtime']['environment']['NCCL_BUFFSIZE'] = str(buffer)
        ctx = make(tmp_path, (1, 3), change=edit)
        sizes = payload_sizes(replace(ctx, slice_sizes=(buffer // 2 + 1236,)))
        assert sizes == tuple(1 << i for i in range(17, (buffer // 2).bit_length()))
        assert min(2097152, buffer // 2) in sizes
        assert int(probe_environment(ctx.inputs)['NCCL_BUFFSIZE']) == buffer
        assert max(sizes) <= buffer // 2


def test_valid_parent_round_table_and_too_wide_modes_do_not_survive(tmp_path):
    big = source(tmp_path)
    n = big.inputs.request_config['sketch']['calibration']['launches']
    step = 8 * 1024 * 1024
    key = 'a' * 64
    table = {key: dict(key=key, qualified=True, representative='1'*64, runtime_identity='2'*64,
                       samples_us=[10.]*n, launch_ids=[str(i) for i in range(n)], cv=0.,
                       mode='grouped', probe_bytes=step, step_bytes=step, channels=4,
                       reference_us=8., median_us=10.)}
    with_rounds = replace(big.model, metadata=dict(big.model.metadata, round_contention_v1=table))
    parent = replace(big, model=replace(with_rounds, version=sealed_version(with_rounds)))
    check_binding(parent.model, parent.inputs)
    ctx = make(tmp_path, (1, 3), change=lambda d: d['sketch']['solver'].update(max_channels=2))
    small = seed_subtopology(ctx, [parent], Fixture())
    check_binding(small, ctx.inputs)
    assert 'round_contention_v1' not in small.metadata
    assert not any(len(p.mode) > 1 for p in small.profiles)
    assert not list(directed_jobs(ctx, [], ensure_base=True, existing=small))


def test_small_payload_drift_repeats_only_the_failed_anchors(tmp_path):
    big = source(tmp_path)
    ctx = make(tmp_path, (1, 3))
    class LatencyChange(Fixture):
        failures = 0
        def execute(self, job, context):
            self.drift = 1
            if job.flows == (ProbeFlow('send', 0, 1),) and job.payload_bytes == 131072:
                self.drift = 1.4
                self.failures += 1
            return super().execute(job, context)
    driver = LatencyChange()
    assert seed_subtopology(ctx, [big], driver) is None
    assert driver.failures == 2


@pytest.mark.parametrize('op,buf', [('allgather', 4), ('allreduce', 16)])
def test_physical_ladder_does_not_follow_application_size(tmp_path, op, buf):
    from vericcl.verification.online.probe_jobs import payload_sizes
    expected = tuple(1 << i for i in range(17, (buf << 19).bit_length()))
    for mib in (4, 16, 64, 256, 1024, 2048):
        def configure(d, mib=mib):
            d['runtime']['environment']['NCCL_BUFFSIZE'] = str(buf << 20)
            d['sketch']['hyperparameters'].update(total_size_bytes=mib << 20, slice_size_bytes=mib << 14)
        ctx = make(tmp_path, (1, 3), op=op, change=configure)
        assert payload_sizes(ctx) == expected


def test_repeated_refinement_and_partition_search_stay_above_floor(tmp_path):
    from types import SimpleNamespace
    from vericcl.workflow_v5 import PrimaryWorkflow
    for current in (131072, 262144, 524288):
        inputs = make(tmp_path, (1, 3), change=lambda d: d['sketch']['hyperparameters'].update(
            slice_size_bytes=current)).inputs
        flow = SimpleNamespace(original=inputs, best_inputs=inputs)
        requests = list(PrimaryWorkflow._expansion_requests(flow))
        assert any(r.kind == 'structure' for r in requests)
        assert all(r.slice_bytes >= 131072 for r in requests if r.kind != 'structure')
        assert {r.slice_bytes for r in requests if r.kind == 'refinement'} == {
            n for n in (131072, 262144) if n < current}


@pytest.mark.parametrize("op", ["allgather", "allreduce"])
def test_auto_partition_favors_fewer_chunks_for_small_inputs(tmp_path, op):
    from vericcl.planner.parameters import initial_parameter_domain
    for kib in (128, 256, 512):
        def edit(d, kib=kib):
            d["sketch"]["hyperparameters"].update(total_size_bytes=kib << 10, slice_size_bytes=None)
        ctx = make(tmp_path, (1, 3), op=op, change=edit)
        choices = initial_parameter_domain(ctx.inputs).candidates
        assert choices and max(c.slice_count for c in choices) == kib // 128
        assert all(c.slice_bytes >= 131072 for c in choices)
