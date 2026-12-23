"""Durable lifecycle snapshots; identities, evidence and consumed budgets survive resume."""
from collections.abc import Mapping
from dataclasses import fields, is_dataclass, replace
from enum import Enum
import hashlib
import json
from pathlib import Path
import time
import uuid

from vericcl.execution.budget import BudgetManager, effective_cpu_budget
from vericcl.execution.context import RunContext, StorageFailure
from vericcl.execution.events import emit_event, read_events
from vericcl.execution.security import Redactor
from vericcl.input.loader import load_request
from vericcl.performance.ratios import ratio_to_json
from vericcl.performance.simulation import Prediction
from vericcl.verification.online.model_publication import model_json


def plain(value):
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return {field.name: (ratio_to_json(value.exact_completion_ratio)
                            if isinstance(value, Prediction) and field.name == 'exact_completion_ratio'
                            else plain(getattr(value, field.name))) for field in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        # Sets have no order; sort them so records do not depend on the hash seed.
        items = [plain(item) for item in value]
        try:
            return sorted(items)
        except TypeError:
            return sorted(items, key=repr)
    if isinstance(value, (tuple, list)):
        return [plain(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def build_budgets(inputs, *, purpose='solve'):
    config = inputs.request_config['sketch']['budgets']
    stages = {}
    if 'max_initial_synthesis_s' in config:
        stages['initial'] = (config['max_initial_synthesis_s'],) * 2
    for stage, name in (('online', 'online_validation'), ('offline', 'offline_validation'), ('repair', 'repair')):
        if stage == 'online' and purpose != 'calibrate' and not (inputs.request_config['sketch']['calibration']['enabled'] or inputs.request_config['sketch']['trace_and_measure']['enabled']):
            continue
        per, total = 'max_' + name + '_per_round_s', 'max_' + name + '_total_s'
        if per in config and total in config:
            stages[stage] = (config[per], config[total])
    return BudgetManager(stage_limits=stages, cpu_budget=effective_cpu_budget(inputs),
        per_model_timeout_s=inputs.solver.per_model_timeout_s, max_threads_per_model=inputs.solver.max_threads_per_model,
        max_parallel_models=inputs.solver.max_parallel_models, cleanup_reserve_s=config['cleanup_reserve_s'],
        max_tuning_rounds=config.get('max_tuning_rounds', 0), max_run_wall_s=config.get('max_run_wall_s'))


_PREDICTION_SUMMARY = ('model_version', 't_pred_us', 'output_ready_us', 'model_coverage', 'exact_completion_ratio',
                       'missing_components', 'unmeasured_modes', 'unavailable_operations')


def persist_candidate(context, bundle, inputs, *, origin, ordinal=None):
    name = 'candidates/' + (ordinal or uuid.uuid4().hex)
    prediction = None
    if bundle.prediction is not None:
        # The per-operation timeline (start/end times, events, segments) is
        # megabytes for a 16-GPU schedule. It is written once, next to the
        # candidate; the record that checkpoints and the accepted result
        # embed carries the summary and the reference.
        detail = plain(bundle.prediction)
        context.write_json(name + '/prediction.json', detail)
        prediction = {key: detail.get(key) for key in _PREDICTION_SUMMARY if key in detail}
        prediction['detail'] = name + '/prediction.json'
    record = {'record': name + '/candidate.json', 'origin': origin, 'xml_sha256': bundle.xml_sha256, 'can_execute': bundle.can_execute,
        'checks': {key: plain(value) for key, value in bundle.checks.items()},
        'prediction': prediction,
        'input_sha256': inputs.input_sha256, 'effective_config': plain(inputs.request_config)}
    if bundle.xml_text is not None:
        context.write_bytes(name + '/schedule.xml', bundle.xml_text.encode())
        context.write_json(name + '/sidecar.json', bundle.sidecar)
        record.update(xml=name + '/schedule.xml', sidecar=name + '/sidecar.json')
    context.write_json(name + '/candidate.json', record)
    return record


def _shared_document(context, key, owner, relative, build):
    """An immutable checkpoint document written once per run.

    Checkpoints are frequent; the request documents and a model version do
    not change between them. Each is written (and redacted, serialized and
    hashed) once and later checkpoints reference the same file. ``owner`` is
    the object the document was derived from; a different object under the
    same key gets its own file.
    """
    cache = context.__dict__.setdefault('_shared_checkpoint_documents', {})
    entry = cache.get(key)
    if entry is None or entry[0] is not owner:
        path = context.write_json(relative, build())
        entry = (owner, relative, hashlib.sha256(path.read_bytes()).hexdigest())
        cache[key] = entry
    return entry[1], entry[2]


def shared_input_documents(context, inputs):
    files, checksums = {}, {}
    for name, document in inputs.request_config.items():
        if name in {'topology', 'sketch', 'atom', 'runtime'}:
            relative, checksum = _shared_document(context, ('input', name, id(document)), document,
                'checkpoints/documents/%s/%s.json' % (uuid.uuid4().hex, name), lambda document=document: plain(document))
            files[name] = relative
            checksums[relative] = checksum
    return files, checksums


def save_checkpoint(context, inputs, budgets, model, bundle, *, phase, search=None, bundle_record=None, extra=None,
                    original_inputs=None):
    prefix = 'checkpoints/' + uuid.uuid4().hex
    files, checksums = shared_input_documents(context, inputs)
    if original_inputs is not None:
        original_files, original_checksums = shared_input_documents(context, original_inputs)
        checksums.update(original_checksums)
        extra = dict(extra or {}, original_files=original_files)
    model_relative, model_checksum = _shared_document(context, ('model', model.version), model,
        'checkpoints/models/%s-%s.json' % (model.version, uuid.uuid4().hex[:8]), lambda: model_json(model))
    checksums[model_relative] = model_checksum
    if bundle is not None:
        bundle_record = bundle_record or persist_candidate(context, bundle, inputs, origin='checkpoint')
        for name in ('xml', 'sidecar'):
            if name in bundle_record:
                checksums[bundle_record[name]] = hashlib.sha256(context.artifact(bundle_record[name]).read_bytes()).hexdigest()
    pending_model = (extra or {}).get('pending_model')
    if pending_model:
        checksums[pending_model] = hashlib.sha256(context.artifact(pending_model).read_bytes()).hexdigest()
    initial_version = (extra or {}).get('initial_model_version')
    if initial_version:
        initial_relative = 'models/' + initial_version + '.json'
        checksums[initial_relative] = hashlib.sha256(context.artifact(initial_relative).read_bytes()).hexdigest()
    trace_reference = (extra or {}).get('best_trace')
    if trace_reference is not None:
        relative = trace_reference['path']
        checksum = hashlib.sha256(context.artifact(relative).read_bytes()).hexdigest()
        if checksum != trace_reference['sha256']:
            raise ValueError('trace causal report checksum differs before checkpoint')
        checksums[relative] = checksum
    state = {'schema_version': 5, 'task_id': context.task_id, 'run_id': context.run_id,
        'phase': phase, 'files': files, 'input_sha256': inputs.input_sha256,
        'value_sources': plain(inputs.value_sources), 'model': model_relative, 'bundle': bundle_record,
        'budgets': budgets.snapshot(), 'search': search or {}, 'extra': extra or {}, 'checksums': checksums,
        'saved_monotonic': time.monotonic(), 'saved_wall': time.time(),
        'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}
    context.write_json(prefix + '/state.json', state)
    context.write_json('checkpoints/latest.json', {'state': prefix + '/state.json',
        'sha256': hashlib.sha256(context.artifact(prefix + '/state.json').read_bytes()).hexdigest()}, replace=True)
    emit_event(context, 'checkpoint_saved', {'phase': phase, 'state': prefix + '/state.json'})
    return state


def checkpoint_inputs(context, state):
    inputs = load_request({key: context.artifact(value) for key, value in state['files'].items()},
                          purpose=state.get('extra', {}).get('purpose', 'solve'))
    from vericcl.input.schema import _freeze
    return replace(inputs, input_sha256=state['input_sha256'], value_sources=_freeze(state['value_sources']))


def _resume_ownership(context):
    from vericcl.execution.processes import ProcessIdentity, _active_group_members
    for path in context.artifact('jobs').glob('*/identity.json'):
        identity = ProcessIdentity(**json.loads(path.read_text()))
        receipt = path.with_name('result.json')
        if receipt.is_file() and json.loads(receipt.read_text()).get('cleanup_complete') is True:
            continue
        if identity.matches() or _active_group_members(identity):
            raise ValueError('resume requires confirmed termination of owned job: ' + path.parent.name)
        # Absence can discharge a local CPU process, never remote/GPU ownership.
        if not path.parent.name.startswith('scip-'):
            raise ValueError('resume lacks a cleanup receipt for non-solver job: ' + path.parent.name)
    ownership = context.artifact('live/native-resource-ownership.json')
    if ownership.is_file():
        data = json.loads(ownership.read_text())
        if data.get('quarantined') or data.get('unresolved'):
            raise ValueError('resume has unresolved native GPU ownership')


def _boot_id():
    return Path('/proc/sys/kernel/random/boot_id').read_text().strip()


def _verified_state(context, relative, expected_sha256=None):
    raw = context.artifact(relative).read_bytes()
    if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError('checkpoint state checksum differs')
    state = json.loads(raw)
    if state['task_id'] != context.task_id or state['run_id'] != context.run_id:
        raise ValueError('checkpoint task identity differs')
    for artifact, checksum in state['checksums'].items():
        if hashlib.sha256(context.artifact(artifact).read_bytes()).hexdigest() != checksum:
            raise ValueError('checkpoint artifact checksum differs: ' + artifact)
    return state


def _select_checkpoint(context):
    """The latest checkpoint, or after a reboot the newest one that still verifies.

    Checkpoint files are not fsynced one by one.  Within one boot the page
    cache holds every completed write, so any mismatch is damage and resume
    refuses.  Only when every checkpoint predates the current boot can a power
    loss have dropped unflushed writes; then the newest checkpoint whose own
    files all verify is used and the fallback is reported in ``run_resumed``.
    """
    try:
        latest = json.loads(context.artifact('checkpoints/latest.json').read_text())
        return _verified_state(context, latest['state'], latest['sha256']), None
    except (OSError, ValueError, KeyError, TypeError) as error:
        failure = error
    readable = []
    for path in context.artifact('checkpoints').glob('*/state.json'):
        try:
            state = json.loads(path.read_bytes())
            readable.append((float(state['saved_wall']), str(path.relative_to(context.root)), state))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    boot = _boot_id()
    if not readable or any(state.get('boot_id') == boot for _, _, state in readable):
        raise failure
    for _, relative, _ in sorted(readable, key=lambda item: item[0], reverse=True):
        try:
            state = _verified_state(context, relative)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        context.write_json('checkpoints/latest.json', {'state': relative,
            'sha256': hashlib.sha256(context.artifact(relative).read_bytes()).hexdigest()}, replace=True)
        return state, {'state': relative, 'reason': str(failure)}
    raise failure


def restore_checkpoint(root):
    root = Path(root).resolve()
    metadata = json.loads((root / 'run.json').read_text())
    # Reuse the original case boundary checks, including existing symlinks.
    from vericcl.artifacts.layout import resolve_case_paths
    project = root.parents[3]
    expected = resolve_case_paths(project, metadata['case_id'], metadata['run_id']).run
    if expected != root or metadata['root'] != str(root):
        raise ValueError('resume path differs from the original case run boundary')
    context = RunContext(root, task_id=metadata['task_id'], run_id=metadata['run_id'], redactor=Redactor())
    state, fallback = _select_checkpoint(context)
    _resume_ownership(context)
    scan = read_events(context.artifact('events.jsonl'))
    if any(event['task_id'] != context.task_id or event['run_id'] != context.run_id for event in scan.events):
        raise ValueError('event log task identity differs')
    sequences = [event['sequence'] for event in scan.events]
    if sequences != sorted(set(sequences)):
        raise ValueError('event log sequence is not strictly increasing')
    context.sequence = max(sequences, default=0)
    if scan.truncated_tail:
        original = context.artifact('events.jsonl').read_bytes()
        context.write_bytes('reports/truncated-events-' + uuid.uuid4().hex + '.jsonl', original)
        context.write_bytes('events.jsonl', original[:original.rfind(b'\n') + 1], replace=True)
    budgets = build_budgets(checkpoint_inputs(context, state), purpose=state.get('extra', {}).get('purpose', 'solve'))
    same_boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip() == state['boot_id']
    downtime = time.monotonic() - state['saved_monotonic'] if same_boot else time.time() - state['saved_wall']
    if downtime < 0:
        raise ValueError('resume clock regressed; elapsed budget cannot be established')
    usage = state['budgets']
    consumed, model_work = dict(usage['consumed']), dict(usage['model_work_s'])
    round_consumed = dict(usage.get('round_consumed', {}))
    for item in usage['active_leases']:
        elapsed = item['elapsed_s'] + min(downtime, max(0., item['deadline'] - state['saved_monotonic']))
        target = model_work if item['model'] else consumed
        target[item['stage']] += elapsed
        if not item['model']:
            round_consumed[item['stage']] = round_consumed.get(item['stage'], 0) + elapsed
    budgets.restore_usage(consumed, started_rounds=usage['started_rounds'],
        elapsed_wall_s=usage['elapsed_wall_s'] + downtime, model_work_s=model_work, round_consumed=round_consumed)
    resumed = {'phase': state['phase'], 'downtime_s': downtime, 'budgets': budgets.snapshot()}
    if fallback is not None:
        resumed['checkpoint_fallback'] = fallback
    emit_event(context, 'run_resumed', resumed)
    return context, state, budgets
