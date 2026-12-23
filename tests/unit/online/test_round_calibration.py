"""Small mathematical fixtures, no reliance on recorded GPU timings."""
from dataclasses import replace
from fractions import Fraction

import pytest

from tests.integration.test_lowering_v5 import candidate_fixture
from tests.unit.input.v5_support import request_documents, write_request
from vericcl.errors import InputValidationError, ResourceCleanupError, SemanticError
from vericcl.input.loader import load_request
from vericcl.input.schema import _freeze
from vericcl.performance.contention import link_only_time, round_keys, slowdown
from vericcl.performance.rounds import expand
from vericcl.performance.serialization import model_from_json
from vericcl.performance.simulation import predict
from vericcl.verification.online.acceptance import LaunchRequest, LaunchSample
from vericcl.verification.online.directed import binding, check_binding, sealed_version
from vericcl.verification.online.model_publication import model_json
from vericcl.verification.online.round_calibration import prepare, probe_inputs, qualify
from vericcl.workflow_state import plain
from vericcl.xml.v5_lower import check_xml_bundle, lower_and_check


def schedule(tmp_path, op='allgather'):
    candidate, context = candidate_fixture(tmp_path, op, inplace=True)
    cfg = plain(context.inputs.request_config)
    cfg['runtime']['environment']['NCCL_BUFFSIZE'] = '1024'
    cfg['sketch']['calibration']['granularity'] = 'per_link'
    cfg['sketch']['calibration']['launches'] = 3
    inputs = replace(context.inputs, request_config=_freeze(cfg))
    services = {k: tuple(replace(value, source='measured', measured_at='2025-01-01T00:00:00Z')
                         for value in curve) for k, curve in context.model.services.items()}
    model = replace(context.model, services=services, metadata={'per_link_binding': binding(inputs)})
    context = replace(context, inputs=inputs, model=replace(model, version=sealed_version(model)))
    bundle = lower_and_check(candidate, context)
    assert bundle.can_execute and bundle.executable.round_bytes == 512
    return bundle, context


def adjusted(context, bundle, numerator=7, denominator=3):
    key = bundle.executable.round_keys[1]
    table = {key: dict(key=key, median_us=numerator, reference_us=denominator, mode='grouped',
                       representative=bundle.xml_sha256, runtime_identity='0' * 64, qualified=True,
                       cv=0., samples_us=[numerator] * 3, launch_ids=['1', '2', '3'],
                       probe_bytes=1024, step_bytes=512, channels=1)}
    model = replace(context.model, metadata=dict(context.model.metadata, round_contention_v1=table))
    new = model_from_json(model_json(replace(model, version=sealed_version(model))))
    check_binding(new, context.inputs)
    return replace(context, model=new)


@pytest.mark.parametrize('op', ['allgather', 'allreduce'])
def test_rebinding_never_uses_target_and_rechecks_xml(tmp_path, op):
    b, c = schedule(tmp_path, op)
    xml, sidecar, original = b.xml_text, plain(b.sidecar), plain(c.inputs)
    small, probe = prepare(b, c.inputs, c.model, c.lease)
    assert plain(c.inputs) == original and plain(b.sidecar) == sidecar
    assert small.xml_text == xml and small.executable.round_bytes is None
    assert small.sidecar['input_sha256'] != b.sidecar['input_sha256']
    assert small.checks['semantic'].evidence['symbolic_bdd']
    assert probe.size_accounting['nccl_tests_size_bytes'] * 2 == c.inputs.size_accounting['nccl_tests_size_bytes']
    assert probe.hyperparameters.slice_count == c.inputs.hyperparameters.slice_count
    for step in (0, 511, 1024):
        with pytest.raises(SemanticError):
            probe_inputs(c.inputs, step)
    with pytest.raises(SemanticError):
        prepare(replace(b, xml_text=b.xml_text.replace('cnt="1"', 'cnt="2"', 1)), c.inputs, c.model, c.lease)


def test_lane_renaming_preserves_only_grouped_identity(tmp_path):
    b, c = schedule(tmp_path)
    p = b.program
    other = replace(p, channels=2, blocks=tuple(replace(t, channel=1-t.channel) for t in p.blocks))
    strict, grouped = b.executable.round_keys
    alternate = round_keys(other, c.inputs, 512)
    assert strict != alternate[0] and grouped == alternate[1]
    assert round_keys(replace(p, blocks=p.blocks[1:]), c.inputs, 512)[1] != grouped
    assert not round_keys(p, c.inputs, 768)
    assert not round_keys(p, c.inputs, 1024)
    assert not round_keys(p, replace(c.inputs, collective=replace(c.inputs.collective, inplace=False)), 512)


def test_exact_dilation_keeps_bytes_and_logical_physical_totals(tmp_path):
    b, c = schedule(tmp_path)
    calibrated = adjusted(c, b)
    updated = check_xml_bundle(b.xml_text, b.sidecar, calibrated)
    assert updated.can_execute
    assert link_only_time(updated, calibrated.model) == Fraction(*b.prediction.exact_completion_ratio)
    expected = Fraction(*b.prediction.exact_completion_ratio) * Fraction(7, 3)
    ph, _ = expand(b.executable)
    for dag in (ph, b.executable):
        for detail in (True, False):
            pred = predict(dag, calibrated.model, exact=True, detail=detail)
            assert Fraction(*pred.exact_completion_ratio) == expected
            assert pred.t_pred_us == float(expected)
            assert pred.model_coverage == 'partial'
            assert bool(pred.events) == detail
    p = predict(ph, calibrated.model, exact=True)
    assert max(p.end_times.values()) == p.t_pred_us
    for op in ph.operations:
        delivered = sum(s.rate_bytes_per_us * (s.end_us - s.start_us)
                        for s in p.segments if s.operation_id == op.operation_id)
        assert delivered == pytest.approx(op.payload_bytes)
    assert predict(replace(b.executable, round_keys=()), calibrated.model, exact=True).t_pred_us == b.prediction.t_pred_us
    assert slowdown(b.executable, adjusted(c, b, 1, 4).model) == 1
    with pytest.raises(SemanticError):
        check_binding(replace(calibrated.model, metadata=c.model.metadata), c.inputs)
    changed, _ = calibrated.model.with_updates('new', resources={'new': 1})
    assert 'round_contention_v1' not in changed.metadata


def test_scip_columns_share_the_same_round_scale(tmp_path):
    from vericcl.tuning.strategies import RepairContext
    from vericcl.tuning.event_columns import solve_event_columns
    b, c = schedule(tmp_path)
    ctx = adjusted(c, b)
    new = check_xml_bundle(b.xml_text, b.sidecar, ctx)
    selected, result = solve_event_columns([new], RepairContext(ctx))
    assert selected == 0 and result.primal == pytest.approx(new.prediction.t_pred_us)


def test_failed_unstable_duplicate_and_unreleased_episodes():
    req = [LaunchRequest(str(i), 0, i, 0, 'probe') for i in range(3)]
    samples = [LaunchSample(1., True, True, False, r.launch_id, 'native_msccl', 'fixture', ('receipt',))
               for r in req]
    assert qualify(req, samples, .05)['qualified']
    def changed(**kwargs):
        return [replace(samples[0], **kwargs)] + samples[1:]
    assert not qualify(req, changed(time_us=2), .05)['qualified']
    for change in (dict(trace_enabled=True), dict(correct=False), dict(time_us=float('nan')),
                   dict(driver_kind='test_simulation'), dict(launch_id='1'), dict(runtime_identity='other')):
        with pytest.raises(SemanticError):
            qualify(req, changed(**change), .05)
    with pytest.raises(ResourceCleanupError):
        qualify(req, changed(gpu_released=False), .05)
    with pytest.raises(SemanticError):
        qualify(req[:2], samples[:2], .05)


def test_no_legacy_round_calibration(tmp_path):
    docs = request_documents()
    docs['sketch']['calibration']['round_calibration'] = 'grouped'
    with pytest.raises(InputValidationError, match='requires per_link'):
        load_request(write_request(tmp_path, docs))


def test_references_require_one_runtime_and_current_physical_step(tmp_path):
    from vericcl.verification.online.directed import measured_envelopes
    b, c = schedule(tmp_path)
    model = adjusted(c, b).model
    table = model.metadata['round_contention_v1']
    key, = table
    new_key = 'f' * 64
    mismatch = dict(table[key], key=new_key, launch_ids=['4', '5', '6'], runtime_identity='1' * 64)
    for invalid, message in (({**table, new_key: mismatch}, 'different runtime'),
                             ({key: dict(table[key], step_bytes=256)}, 'invalid round evidence')):
        altered = replace(model, metadata=dict(model.metadata, round_contention_v1=invalid))
        with pytest.raises(SemanticError, match=message):
            check_binding(replace(altered, version=sealed_version(altered)), c.inputs)
    new_inventory = measured_envelopes(model, {'host': {'rdma:0': 'changed'}})
    assert 'round_contention_v1' not in new_inventory.metadata
    assert 'round_contention_v1' in model.metadata


@pytest.mark.parametrize('mode', ['grouped', 'individual'])
def test_batch_calibration_publication_and_reuse(tmp_path, mode):
    from vericcl.execution.context import RunContext
    from vericcl.verification.online.round_calibration import calibrate_rounds
    bundle, c = schedule(tmp_path)
    run = RunContext.create(tmp_path, 'rounds', 'publish')
    policy = dict(c.inputs.request_config['sketch']['calibration'], round_calibration=mode, max_rounds=2)
    items = [(bundle, c.inputs, None)] * 2
    calls = []

    class Driver:
        def measure_sequence(self, requests, *, lease):
            calls.append(len(requests))
            assert all(x.xml_sha256 == bundle.xml_sha256 and i.hyperparameters.slice_size_bytes == 512
                       for x, i, r in requests)
            return [LaunchSample(100. if n or len(calls) > 1 else 500., True, True, False,
                                 r.launch_id, 'native_msccl', '1' * 64, ('test',))
                    for n, (_, _, r) in enumerate(requests)]

    driver = Driver()
    model = calibrate_rounds(items, c.model, driver, run, c.lease, policy)
    assert calls == [3, 3]
    assert list(model.metadata['round_contention_v1']) == [bundle.executable.round_keys[int(mode == 'grouped')]]
    assert (run.root / 'models' / (model.version + '.json')).exists()
    assert calibrate_rounds(items, model, driver, run, c.lease, policy) is model
    assert calls == [3, 3]
    assert 'round_contention_v1' not in c.model.metadata
    key = next(iter(model.metadata['round_contention_v1']))
    bad = dict(model.metadata['round_contention_v1'][key], median_us=15)
    invalid = replace(model, metadata=dict(model.metadata, round_contention_v1={key: bad}))
    with pytest.raises(SemanticError, match='inconsistent round'):
        check_binding(replace(invalid, version=sealed_version(invalid)), c.inputs)
    calls.clear()
    with pytest.raises(SemanticError, match='unstable'):
        calibrate_rounds(items, c.model, driver, run, c.lease, dict(policy, max_rounds=1))
    assert len(list((run.root / 'models').glob('cost-*-diff.json'))) == 1
    unknown = replace(bundle, executable=replace(bundle.executable, round_keys=()))
    with pytest.raises(SemanticError, match='uniformly eligible'):
        calibrate_rounds(items + [(unknown, c.inputs, None)], c.model, driver, run, c.lease, policy)


@pytest.mark.parametrize('op', ['allgather', 'allreduce'])
def test_repeated_probe_different_from_target_and_no_residual_feedback(tmp_path, op):
    b, c = schedule(tmp_path, op)
    ref, probe = prepare(b, c.inputs, c.model, c.lease, passes=3)
    assert probe.hyperparameters.slice_size_bytes == 3 * 512
    assert ref.executable.round_bytes == 512 and ref.xml_sha256 == b.xml_sha256
    assert ref.checks['semantic'].evidence['symbolic_bdd']
    prior = adjusted(c, b)
    clean, _ = prepare(b, c.inputs, prior.model, c.lease, passes=3)
    assert ref.prediction.exact_completion_ratio == clean.prediction.exact_completion_ratio
    with pytest.raises(SemanticError, match='different message'):
        prepare(b, c.inputs, c.model, c.lease, passes=2)


def test_safe_anchor_when_replay_order_changes(tmp_path):
    from contextlib import nullcontext
    from vericcl.execution.context import RunContext
    from vericcl.execution.events import read_events
    from vericcl.workflow_v5 import PrimaryWorkflow

    b, c = schedule(tmp_path)
    ctx = adjusted(c, b)
    reference = check_xml_bundle(b.xml_text, b.sidecar, ctx)
    # Construct two scores only to exercise the decision gate. The second
    # layout has no reference and would win if missing meant zero penalty.
    raw = Fraction(*b.prediction.exact_completion_ratio) * Fraction(3, 2)
    other = replace(reference, xml_sha256='d' * 64,
                    executable=replace(b.executable, round_keys=()),
                    prediction=replace(reference.prediction, t_pred_us=float(raw),
                                       exact_completion_ratio=(raw.numerator, raw.denominator)))
    run = RunContext.create(tmp_path, 'rounds', 'guard')
    wf = PrimaryWorkflow(c.inputs, run)
    wf.model = ctx.model
    wf.candidates = [(other, c.inputs, {}), (reference, c.inputs, {})]
    wf.stage = lambda _: nullcontext(c.lease)
    wf.checkpoint = lambda: None
    assert wf.baseline() and wf.best is reference
    assert not wf.adopt(other, c.inputs, {})
    events = read_events(run.root / 'events.jsonl').events
    assert any(e['kind'] == 'round_performance_guard' for e in events)
    assert events[-1]['data']['status'] == 'round_gain_needs_paired_evidence'


def test_unmeasured_piece_cannot_be_hidden_by_round_calibration(tmp_path):
    from vericcl.execution.context import RunContext
    from vericcl.verification.online.round_calibration import calibrate_rounds
    b, c = schedule(tmp_path)
    empty = replace(c.model, services={})
    empty = replace(empty, version=sealed_version(empty))
    with pytest.raises(SemanticError, match='qualified piece costs'):
        calibrate_rounds([(b, c.inputs, None)], empty, None, RunContext.create(tmp_path, 'rounds', 'empty'),
                         c.lease, dict(round_calibration='grouped'))


def test_bracketed_uses_two_disjoint_geometries_and_exact_interpolation(tmp_path):
    from vericcl.execution.context import RunContext
    from vericcl.verification.online.round_calibration import calibrate_rounds
    b, c = schedule(tmp_path)
    run = RunContext.create(tmp_path, 'rounds', 'bracket')
    policy = dict(c.inputs.request_config['sketch']['calibration'], round_calibration='grouped',
                  round_reference='bracketed')
    items = [(b, c.inputs, None)]
    calls = []

    class Driver:
        def measure_sequence(self, tasks, *, lease):
            width = tasks[0][1].hyperparameters.slice_size_bytes
            calls.append(width)
            return [LaunchSample(float(width), True, True, False,
                                 r.launch_id, 'native_msccl', '1' * 64, ('test',))
                    for _, _, r in tasks]

    model = calibrate_rounds(items, c.model, Driver(), run, c.lease, policy)
    assert calls == [512, 1536]
    row = model.metadata['round_contention_v1'][b.executable.round_keys[1]]
    expected = Fraction(2048) / (Fraction(str(row['reference_us'])) + Fraction(str(row['upper']['reference_us'])))
    assert slowdown(b.executable, model) == expected
    assert slowdown(replace(b.executable, round_count=3), model) == 1
    assert calibrate_rounds(items, model, Driver(), run, c.lease, policy) is model
    assert calls == [512, 1536]
    physical, _ = expand(b.executable)
    p = predict(physical, model, exact=True, detail=False)
    assert Fraction(*p.exact_completion_ratio) == Fraction(*b.prediction.exact_completion_ratio) * expected
    invalid = model_from_json(model_json(model))
    invalid.metadata['round_contention_v1'][b.executable.round_keys[1]]['upper']['runtime_identity'] = '2' * 64
    with pytest.raises(SemanticError, match='incompatible'):
        check_binding(replace(invalid, version=sealed_version(invalid)), c.inputs)


def test_reference_retries_and_nontransfer_to_directly_measured_size(tmp_path):
    from vericcl.execution.context import RunContext
    from vericcl.verification.online.round_calibration import calibrate_rounds
    b, c = schedule(tmp_path)
    run = RunContext.create(tmp_path, 'rounds', 'retry')
    policy = dict(c.inputs.request_config['sketch']['calibration'], round_calibration='individual',
                  round_reference='repeated', max_rounds=2)
    calls = []

    class Driver:
        def measure_sequence(self, tasks, *, lease):
            calls.append(tasks[0][2].timed)
            return [LaunchSample(200. if len(calls) == 1 and not n else 100., True, True, False,
                                 r.launch_id, 'native_msccl', '1' * 64, ('test',))
                    for n, (_, _, r) in enumerate(tasks)]

    model = calibrate_rounds([(b, c.inputs, None)], c.model, Driver(), run, c.lease, policy)
    assert calls == [(policy['timed_iterations'] + 2) // 3, policy['timed_iterations']]
    assert slowdown(b.executable, model) > 1
    assert slowdown(replace(b.executable, round_count=3), model) == 1
    longer = replace(b, executable=replace(b.executable, round_count=3))
    with pytest.raises(SemanticError, match='two whole rounds'):
        calibrate_rounds([(longer, c.inputs, None)], c.model, Driver(), run, c.lease,
                         dict(policy, round_reference='bracketed'))
