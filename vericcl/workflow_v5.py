"""The v5 synthesis/calibration/analysis/repair lifecycle and adoption contract."""
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, replace
from fractions import Fraction
import json
import hashlib
from pathlib import Path
import time
import uuid

from vericcl.errors import ConstructionInfeasibleError, ResourceCleanupError, SemanticError, SolverUnavailableError
from vericcl.execution.budget import BudgetExhausted, StandaloneLease
from vericcl.execution.context import StorageFailure
from vericcl.execution.events import emit_event
from vericcl.execution.status import RunResult
from vericcl.performance.initial import initial_cost_model
from vericcl.performance.serialization import load_model
from vericcl.planner.parameters import bind_artifact_partition, initial_parameter_domain, resolve_parameters
from vericcl.planner.group_search import HierarchyContext, plan_hierarchy
from vericcl.solver.constructive import construct_routes, optimize_fixed_routes
from vericcl.solver.trees.operators import RouteContext
from vericcl.solver.worker_scope import isolated_solver_scope
from vericcl.topology import load_topology
from vericcl.tuning.resynthesis import ResynthesisRequest, resynthesize_branch
from vericcl.tuning.strategies import RepairContext, build_domain, solve_repair
from vericcl.verification.bottlenecks import AnalysisContext, SearchScope, analyze
from vericcl.performance.contention import link_only_time, lookup
from vericcl.verification.global_bound import certify_global_cut, check_global_cut
from vericcl.verification.online.campaign import run_calibration
from vericcl.verification.online.probe_jobs import ProbeContext, ProbeFlow, mode_jobs
from vericcl.verification.online.model_publication import model_json
from vericcl.workflow_state import build_budgets, save_checkpoint, persist_candidate, checkpoint_inputs, plain
from vericcl.xml.lower import lower_and_check, LoweringContext
from vericcl.xml.parser import check_xml_bundle
from vericcl.xml.v5_lower import rejected_xml_bundle


@dataclass(frozen=True)
class PrimaryRequest:
    inputs: object
    purpose: str = 'solve'
    xml_text: str | None = None
    sidecar: dict | None = None
    tune: bool = False
    cost_model: object = None


@dataclass
class WorkflowServices:
    probe_driver: object = None
    native_driver: object = None
    # Optional iterable of SubtopologySource. Consumed only after nominal synthesis.
    subtopology_sources: object = None


@dataclass(frozen=True)
class CandidateDecision:
    accepted: bool
    status: str
    evidence: dict


def accept_candidate(old, new, evidence, *, shortlist=False):
    if not new.can_execute or new.prediction is None or new.prediction.exact_completion_ratio is None:
        return CandidateDecision(False, 'required_checks_failed', evidence)
    if old is not None:
        if not old.can_execute or old.prediction.model_version != new.prediction.model_version:
            return CandidateDecision(False, 'model_mismatch', evidence)
        old_contract, new_contract = old.sidecar['request_contract'], new.sidecar['request_contract']
        if any(old_contract[key] != new_contract[key] for key in old_contract if key != 'slice_bytes'):
            return CandidateDecision(False, 'external_contract_changed', evidence)
        if (not (shortlist and evidence.get('measured_required'))
                and Fraction(*new.prediction.exact_completion_ratio) >= Fraction(*old.prediction.exact_completion_ratio)):
            return CandidateDecision(False, 'no_model_gain', evidence)
    if evidence.get('measured_required'):
        if not evidence.get('trace_complete') or evidence.get('trace_evidence_kind') != 'native_msccl':
            return CandidateDecision(False, 'required_trace_incomplete', evidence)
        if old is not None and not evidence.get('measured_accepted'):
            return CandidateDecision(False, 'required_measured_gain_absent', evidence)
    return CandidateDecision(True, 'baseline' if old is None else 'improved', evidence)


def _channel_cap(inputs, channels):
    from vericcl.input.schema import _freeze
    config = plain(inputs.request_config)
    config['sketch']['solver']['max_channels'] = channels
    return replace(inputs, solver=replace(inputs.solver, max_channels=channels), request_config=_freeze(config))


class PrimaryWorkflow:
    def __init__(self, request, context, services=None, *, restored=None, budgets=None):
        self.request = request if isinstance(request, PrimaryRequest) else PrimaryRequest(request)
        self.original = self.request.inputs
        self.context = context
        self.services = services or WorkflowServices()
        self.budgets = budgets or build_budgets(self.original, purpose=self.request.purpose)
        supplied = self.request.cost_model
        self.pending_model = supplied if self.request.purpose == 'solve' else None
        self.initial_model = initial_cost_model(self.original) if self.pending_model else (
            supplied or initial_cost_model(self.original))
        if supplied is not None:
            from vericcl.verification.online.directed import check_binding
            check_binding(supplied, self.original)
        self.model = self.initial_model
        self.best = self.best_inputs = self.best_record = None
        self.best_trace = None
        self.candidates = []
        self.analysis = None
        self.processed = set()
        self.expanded = set()
        self.failures = []
        self.proof = None
        self.phase = 'start'
        self.restored = restored
        self.calibrated = bool(supplied and self.request.purpose == 'verify')
        self.calibration_status = 'not_run'
        self.probe_classes = None
        self.deployment_checked = False
        if restored:
            self.model = load_model(context.artifact(restored['model']))
            if 'per_link_binding' in self.model.metadata:
                from vericcl.verification.online.directed import check_binding
                check_binding(self.model, self.original)
            self.best_inputs = checkpoint_inputs(context, restored)
            self.best_record = restored['bundle']
            self.best_trace = restored.get('extra', {}).get('best_trace')
            self.processed = set(restored['search'].get('processed', ()))
            self.expanded = set(restored['search'].get('expanded', ()))
            self.calibrated = restored.get('extra', {}).get('calibrated', False)
            initial_version = restored.get('extra', {}).get('initial_model_version')
            if initial_version:
                self.initial_model = load_model(context.artifact('models/' + initial_version + '.json'))

    def checkpoint(self):
        return save_checkpoint(self.context, self.best_inputs or self.original, self.budgets, self.model,
            self.best, phase=self.phase, search={'processed': sorted(self.processed), 'expanded': sorted(self.expanded)},
            bundle_record=self.best_record, original_inputs=self.original, extra={'purpose': self.request.purpose, 'tune': self.request.tune, 'calibrated': self.calibrated,
                'candidates': [record['record'] for _, _, record in self.candidates],
                'pending_model': 'models/pending.json' if self.pending_model else None,
                'initial_model_version': self.initial_model.version, 'best_trace': self.best_trace})

    @contextmanager
    def stage(self, name):
        self.phase = name
        lease = self.budgets.acquire(name)
        self.checkpoint()
        emit_event(self.context, 'stage_started', {'stage': name, 'round': self.budgets.started_rounds,
                                                  'deadline': lease.deadline})
        try:
            with isolated_solver_scope(self.context, cleanup_deadline=lease.deadline):
                yield lease
        finally:
            lease.close(cleanup_confirmed=not self.context.active_jobs)
            emit_event(self.context, 'stage_finished', {'stage': name, 'round': self.budgets.started_rounds,
                                                       'budgets': self.budgets.snapshot()})
            self.checkpoint()

    def lowering(self, inputs, lease):
        return LoweringContext(inputs, load_topology(inputs), self.model, lease, run_context=self.context)

    def store(self, bundle, inputs, origin):
        record = persist_candidate(self.context, bundle, inputs, origin=origin)
        self.candidates.append((bundle, inputs, record))
        emit_event(self.context, 'candidate_checked', {'origin': origin, 'xml_sha256': bundle.xml_sha256,
            'can_execute': bundle.can_execute, 'model_version': self.model.version,
            't_pred_us': None if bundle.prediction is None else bundle.prediction.t_pred_us,
            'record': record.get('xml')})
        self.checkpoint()
        return record

    def reassess(self, bundle, inputs, lease):
        refreshed = check_xml_bundle(bundle.xml_text, bundle.sidecar, self.lowering(inputs, lease))
        emit_event(self.context, 'candidate_reassessed', {'xml_sha256': bundle.xml_sha256,
            'xml_unchanged': refreshed.xml_sha256 == bundle.xml_sha256,
            'old_model_version': None if bundle.prediction is None else bundle.prediction.model_version,
            'model_version': self.model.version, 't_pred_us': None if refreshed.prediction is None else refreshed.prediction.t_pred_us})
        return refreshed

    def _admit_initial(self, bundle, lowering):
        """Repair type 1: fix a hard correctness violation before dropping a candidate."""
        from vericcl.xml.v5_model import CandidateBundle
        if not isinstance(bundle, CandidateBundle) or bundle.can_execute:
            return bundle, 'initial'
        from vericcl.tuning.correctness import repair_correctness
        steps = (self.original.request_config['sketch']['repair'].get('correctness') or {}).get('max_steps', 8)
        repaired, report = repair_correctness(bundle, lowering, max_steps=steps)
        if report.status != 'not_correctness':
            emit_event(self.context, 'correctness_repair', {'xml_sha256': bundle.xml_sha256, **report.as_json()})
        return (repaired, 'initial_correctness_repair') if repaired is not None else (bundle, 'initial')

    def _initial_parameter_candidates(self, inputs, lowering, lease, variants=()):
        """Yield (bundle, origin, bound inputs) for one synthesis binding.

        ``variants`` are bindings with the same slice partition and another
        channel count; hierarchy synthesis evaluates them only for its best
        plans instead of running a full synthesis per channel count.
        """
        history = inputs.request_config['sketch']['history']
        if history['schedule_reuse']:
            from vericcl.solver.history_index import find_schedules, adapt_schedule
            path = Path(history['schedule_index']).expanduser()
            if not path.is_absolute():
                path = self.context.root.parent.parent / path
            for hit in find_schedules(path, inputs, tolerance=history['relative_bandwidth_tolerance'],
                                      maximum=history['max_schedule_candidates'], lease=lease):
                lease.check()
                try:
                    bundle = lower_and_check(adapt_schedule(hit, inputs), lowering)
                except SemanticError:
                    continue
                yield bundle, 'history', inputs
        bindings = {inputs.solver.max_channels: (inputs, lowering)}
        for variant in variants:
            bindings.setdefault(variant.solver.max_channels, (variant, self.lowering(variant, lease)))
        def binding(item):
            bound = getattr(item, 'inputs', None)
            return bindings[bound.solver.max_channels] if bound is not None else (inputs, lowering)
        from vericcl.planner.symmetric import sketch_setting, symmetric_candidates
        if sketch_setting(inputs):
            for candidate in symmetric_candidates(inputs, lease):
                lease.check()
                yield (*self._admit_initial(lower_and_check(candidate, lowering), lowering), inputs)
            return
        if inputs.selected_synthesis_method == 'hierarchy':
            # Plans are ranked by the same lowering + cost model that scores
            # the final candidate, not by the composer's coarse makespan.
            from vericcl.xml.v5_lower import predict_only
            stream = iter(plan_hierarchy(inputs, lowering.topology, self.model, HierarchyContext(
                lease, rank=lambda item: predict_only(item, binding(item)[1]),
                variants=tuple(bound for bound, _ in bindings.values() if bound is not inputs))))
        else:
            route_context = RouteContext(lease)
            stream = iter(optimize_fixed_routes(construct_routes(inputs, lowering.topology, self.model, route_context), route_context))
        try:
            for candidate in stream:
                lease.check()
                bound, bound_lowering = binding(candidate)
                yield (*self._admit_initial(lower_and_check(candidate, bound_lowering), bound_lowering), bound)
        finally:
            if hasattr(stream, 'close'):
                stream.close()

    def initial_candidates(self):
        with self.stage('initial') as lease:
            domain = initial_parameter_domain(self.original, lease=lease)
            from vericcl.planner.symmetric import portfolio_domain, sketch_setting
            if sketch_setting(self.original):
                domain = portfolio_domain(self.original, domain, lease)
            self.context.write_json('reports/initial-parameter-domain.json', plain(domain))
            pending, active = deque(), {}
            bindings = [(choice, ()) for choice in domain.candidates]
            if sketch_setting(self.original):
                bindings.reverse()
            elif self.original.selected_synthesis_method == 'hierarchy' and len(domain.candidates) > 1:
                # One synthesis at the largest channel count (its slice
                # partition gives every channel a chunk per rank); the other
                # counts are bindings of the same partition, evaluated for the
                # best plans only (plan.md step 3.5: no full synthesis per C).
                primary = max(domain.candidates, key=lambda choice: (choice.channels, -choice.slice_bytes))
                same_partition = initial_parameter_domain(self.original, fixed_slice_bytes=primary.slice_bytes,
                                                          lease=lease).candidates
                bindings = [(primary, tuple(resolve_parameters(self.original, choice) for choice in same_partition
                                            if choice.channels != primary.channels))]
            try:
                for ordinal, (choice, variants) in enumerate(bindings):
                    lease.check()
                    inputs = resolve_parameters(self.original, choice)
                    stream = iter(self._initial_parameter_candidates(inputs, self.lowering(inputs, lease), lease,
                                                                     variants))
                    active[ordinal] = stream, inputs
                    pending.append(ordinal)
                while pending:
                    lease.check()
                    ordinal = pending.popleft()
                    stream, inputs = active[ordinal]
                    try:
                        bundle, origin, inputs = next(stream)
                        lease.check()
                    except StopIteration:
                        lease.check()
                    except BudgetExhausted as error:
                        if lease.expired():
                            raise
                        self.failures.append('initial parameter budget: ' + str(error))
                    except (SemanticError, ConstructionInfeasibleError) as error:
                        self.failures.append('initial candidate: ' + str(error))
                    else:
                        self.store(bundle, inputs, origin)
                        pending.append(ordinal)
                        continue
                    stream.close()
                    del active[ordinal]
            finally:
                # Closing while the phase lease is still active lets suspended
                # solver streams release their owned work before phase cleanup.
                for stream, _ in active.values():
                    stream.close()

    def _check_deployment(self, inputs, lease):
        if self.deployment_checked:
            return
        hosts = self.model.metadata.get('rdma_hosts')
        if hosts:
            from vericcl.verification.online.probe_jobs import _driver
            probes = ProbeContext(inputs, load_topology(inputs), lease, run_context=self.context)
            driver = _driver(probes, self.services.probe_driver)
            if not hasattr(driver, 'check_rdma'):
                raise SemanticError('online reuse requires negotiated-link inspection')
            driver.check_rdma(probes, hosts)
            emit_event(self.context, 'deployment_rechecked', {'hosts': len(hosts), 'model': self.model.version})
            self.deployment_checked = True

    def calibration(self, inputs, *, only_modes=None, slice_sizes=(), ensure_base=False):
        with self.stage('online') as lease:
            self._check_deployment(inputs, lease)
            probe_inputs = _channel_cap(inputs, self.original.solver.max_channels)
            topology = load_topology(probe_inputs)
            settings = self.original.request_config['sketch']['calibration']
            directed = settings.get('granularity') == 'per_link'
            if not directed and settings['equivalence_classes']:
                if self.probe_classes is None:
                    from vericcl.verification.online.equivalence import ProbeClasses
                    self.probe_classes = ProbeClasses(probe_inputs, topology)
            probes = ProbeContext(probe_inputs, topology, lease, run_context=self.context,
                                  native_driver=self.services.probe_driver, classes=self.probe_classes, slice_sizes=slice_sizes)
            jobs = None
            if directed:
                from vericcl.verification.online.directed import directed_jobs
                sources = getattr(self.services, 'subtopology_sources', None)
                if ensure_base and not self.calibrated and sources is not None:
                    from vericcl.verification.online.subtopology import seed_subtopology
                    projected = seed_subtopology(probes, sources, self.services.probe_driver)
                    if projected is not None:
                        self.model = projected
                        self.calibrated = True
                        self.deployment_checked = False
                        self._check_deployment(probe_inputs, lease)
                jobs = directed_jobs(probes, only_modes, existing=self.model if self.calibrated else None,
                                     ensure_base=ensure_base)
            elif only_modes is not None:
                jobs = mode_jobs(probes, only_modes)
            result = run_calibration(probes, self.model, initial=self.initial_model, driver=self.services.probe_driver, jobs=jobs)
            self.model = result.model
            self.calibrated = True
            self.calibration_status = result.status
            self.failures.extend('calibration: ' + str(item.get('reason', 'unqualified component')) for item in result.issues)
            emit_event(self.context, 'calibration_finished', {'status': result.status, 'model_version': self.model.version,
                'issues': result.issues, 'observations': len(result.observations), 'confirmations': len(result.confirmations)})
            if result.status == 'cleanup_unconfirmed':
                raise ResourceCleanupError('calibration cleanup or GPU release is unconfirmed')

    def _native(self):
        if self.services.native_driver is None:
            try:
                from vericcl.live.native import NativeScheduleDriver
            except ImportError as error:
                raise SemanticError('native full-schedule execution driver is unavailable') from error
            self.services.native_driver = NativeScheduleDriver(self.context, self.original)
        return self.services.native_driver

    def measured_evidence(self, old, new, inputs):
        settings = self.original.request_config['sketch']['trace_and_measure']
        evidence = {'measured_required': settings['enabled']}
        if not settings['enabled']:
            return evidence
        from vericcl.xml.trace_sidecar import build_v5_trace_sidecar
        from vericcl.verification.online.trace_once import TraceContext, capture_once
        from vericcl.verification.online.trace_causality import analyze_trace_causality
        from vericcl.verification.online.trace_format import RAW_HEADER_STRUCT, RAW_RECORD_STRUCT
        from vericcl.verification.online.acceptance import AcceptanceContext, compare_measured
        from vericcl.verification.online.statistical_ledger import StatisticalLedger
        try:
            with self.stage('online') as lease:
                self._check_deployment(inputs, lease)
                driver = self._native()
                trace_context = TraceContext(True, tuple(range(inputs.rank_count)),
                    driver.trace_driver(new, inputs, lease),
                    {rank: max(0, (settings['trace_capacity_bytes'] - RAW_HEADER_STRUCT.size) // RAW_RECORD_STRUCT.size)
                     for rank in range(inputs.rank_count)},
                    lease, self.context, warmup_iterations=settings['warmup_iterations'])
                trace = capture_once(build_v5_trace_sidecar(new), trace_context)
                evidence.update(trace_complete=trace.global_complete, trace_evidence_kind=trace.evidence_kind,
                                trace_status=trace.status, trace_issues=list(trace.issues))
                self.context.write_json('reports/trace-' + uuid.uuid4().hex + '.json', plain(trace))
                causal = analyze_trace_causality(new, trace, lease=lease)
                relative = 'reports/trace-causality-' + (trace.capture_id or uuid.uuid4().hex) + '.json'
                path = self.context.write_json(relative, causal)
                evidence['trace_causality'] = {'path': relative, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                    'xml_sha256': new.xml_sha256, 'capture_id': trace.capture_id}
                if old is not None and trace.global_complete:
                    ledger = StatisticalLedger(self.context.artifact('statistics/attempts.jsonl'), task_id=self.context.task_id,
                        task_alpha=settings['task_alpha'], single_attempt_cap=settings['single_attempt_alpha_cap'], run_context=self.context)
                    def side(identity):
                        return (new, inputs) if identity == new.xml_sha256 else (old, self.best_inputs)
                    # One native process group measures each round's planned
                    # launch order (startup and communicator setup paid once).
                    batch = None if not hasattr(driver, 'measure_sequence') else (
                        lambda items: driver.measure_sequence([(*side(identity), launch) for identity, launch in items],
                                                              lease=lease))
                    acceptance = AcceptanceContext(True,
                        driver=lambda identity, launch: driver.measure(*side(identity), launch),
                        batch_driver=batch,
                        seed=settings['seed'], minimum_gain=settings['min_relative_gain'], pair_count=settings['pairs'],
                        lease=lease, warmup=settings['warmup_iterations'], timed=settings['timed_iterations'],
                        max_rounds=settings['max_rounds'], max_cv=settings['max_cv'])
                    measured = compare_measured(old.xml_sha256, new.xml_sha256, ledger, acceptance)
                    evidence.update(measured_accepted=measured.accepted, measured=plain(measured))
        except (BudgetExhausted, SemanticError) as error:
            evidence.update(measured_accepted=False, failure=str(error))
            if 'trace_causality' not in evidence:
                evidence['trace_complete'] = False
            self.failures.append('trace/measurement: ' + str(error))
        return evidence

    def _read_trace(self, reference, bundle):
        from vericcl.verification.online.trace_causality import validate_trace_causality
        try:
            raw = self.context.artifact(reference['path']).read_bytes()
            if hashlib.sha256(raw).hexdigest() != reference['sha256']:
                raise SemanticError('trace causal report checksum differs')
            report = json.loads(raw)
            validate_trace_causality(report, bundle)
            if reference['xml_sha256'] != report['xml_sha256'] or reference['capture_id'] != report['capture_id']:
                raise SemanticError('trace causal report reference identity differs')
            return report
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise SemanticError('trace causal report cannot be restored: ' + str(error)) from error

    def adopt(self, bundle, inputs, record, *, evidence=None, shortlist=False):
        decision = accept_candidate(self.best, bundle, evidence or {'measured_required': False}, shortlist=shortlist)
        if (decision.accepted and self.best is not None and self.model.metadata.get('round_contention_v1')
                and not (evidence or {}).get('measured_accepted')
                and (lookup(self.best.executable, self.model)[0] is not None
                     or lookup(bundle.executable, self.model)[0] is not None)
                and (lookup(bundle.executable, self.model)[0] is None
                     or link_only_time(bundle, self.model) >= link_only_time(self.best, self.model))):
            decision = CandidateDecision(False, 'round_gain_needs_paired_evidence', evidence or {})
        if decision.accepted:
            reference = (evidence or {}).get('trace_causality')
            if reference is not None:
                self._read_trace(reference, bundle)
            elif (evidence or {}).get('measured_required'):
                raise SemanticError('accepted measured candidate lacks bound trace causal report')
        emit_event(self.context, 'candidate_decision', {'xml_sha256': bundle.xml_sha256, **plain(decision)})
        if decision.accepted:
            self.best, self.best_inputs, self.best_record = bundle, inputs, record
            self.best_trace = reference
            self.processed.clear(); self.expanded.clear(); self.analysis = None
            self.publish_best(decision.status)
            self.checkpoint()
        return decision.accepted

    def publish_best(self, reason):
        self.context.write_json('best/accepted.json', {'task_id': self.context.task_id,
            'xml_sha256': self.best.xml_sha256, 'model_version': self.best.prediction.model_version,
            't_pred_us': self.best.prediction.t_pred_us, 'reason': reason, 'candidate': self.best_record,
            'trace_causality': self.best_trace}, replace=True)

    def _eligible_channels(self, bundle):
        # Channel limits and nchannels can differ after lowering. This also
        # covers history hits, correctness repairs and refinement proposals.
        from vericcl.planner.symmetric import sketch_setting
        if not sketch_setting(self.original) or bundle.program is None:
            return True
        if bundle.program.channels in {1, 2, 4, 8}:
            return True
        emit_event(self.context, 'channel_excluded', {'xml': bundle.xml_sha256,
                                                     'channels': bundle.program.channels})
        return False

    def baseline(self):
        with self.stage('offline') as lease:
            viable = []
            for bundle, inputs, record in tuple(self.candidates):
                lease.check()
                if bundle.xml_text is None or bundle.checks['xml'].status.value == 'invalid':
                    continue
                if bundle.prediction is None or bundle.prediction.model_version != self.model.version:
                    bundle = self.reassess(bundle, inputs, lease)
                    record = self.store(bundle, inputs, 'model_reassessment')
                if bundle.can_execute and self._eligible_channels(bundle):
                    viable.append((bundle, inputs, record))
            # Keep the unmodified link-model winner as a safety baseline.
            # A smaller-message probe cannot authorize replacing it.
            anchor = None
            if viable and self.model.metadata.get('round_contention_v1'):
                anchor = min(viable, key=lambda item: link_only_time(item[0], self.model))
            viable.sort(key=lambda item: Fraction(*item[0].prediction.exact_completion_ratio))
        settings = self.original.request_config['sketch']['trace_and_measure']
        limit = settings.get('initial_shortlist', 1) if settings['enabled'] else 1
        seen = set()
        entries = {}
        for bundle, inputs, _ in viable:
            size = inputs.hyperparameters.slice_size_bytes
            from vericcl.input.schema import DATATYPE_BYTES
            from vericcl.xml.capacity import simple_payload_capacity
            capacity = simple_payload_capacity(int(inputs.request_config['runtime']['environment']['NCCL_BUFFSIZE']),
                                               DATATYPE_BYTES[inputs.collective.datatype])
            step = min(size, capacity)
            entries.setdefault(bundle.xml_sha256, dict(
                xml=bundle.xml_sha256, time_us=bundle.prediction.t_pred_us,
                channels=bundle.program.channels, channel_limit=inputs.solver.max_channels,
                chunks_per_loop=bundle.program.chunks_per_loop, slice_bytes=size,
                physical_replay=(size <= capacity or bundle.executable.round_bytes == capacity),
                step_bytes=step, rounds=(size + step - 1) // step, last_bytes=size % step or step,
                coverage=bundle.prediction.model_coverage, unmeasured_modes=len(bundle.prediction.unmeasured_modes)))
            if anchor is not None:
                key, profile = lookup(bundle.executable, self.model)
                entries[bundle.xml_sha256].update(link_replay_us=float(link_only_time(bundle, self.model)),
                    round_key=key, round_representative=profile and profile['representative'])
        emit_event(self.context, 'initial_ranking', {'model_version': self.model.version,
                                                     'entries': list(entries.values())})
        if anchor is not None and anchor[0].xml_sha256 != viable[0][0].xml_sha256:
            emit_event(self.context, 'round_performance_guard', dict(
                incumbent=anchor[0].xml_sha256, challenger=viable[0][0].xml_sha256,
                paired=settings['enabled']))
            viable.insert(0, anchor)
            if settings['enabled']:
                limit = max(2, limit)
        for bundle, inputs, record in viable:
            if bundle.xml_sha256 in seen:
                continue
            seen.add(bundle.xml_sha256)
            # Only the initial tournament may overturn the prior. All
            # eligibility, causal trace and paired statistical gates remain.
            evidence = self.measured_evidence(self.best, bundle, inputs)
            self.adopt(bundle, inputs, record, evidence=evidence, shortlist=self.best is not None)
            if self.best is not None and len(seen) >= limit:
                break
        return self.best is not None

    def _capacity_recovery_requests(self, inputs, lease):
        size = inputs.hyperparameters.slice_size_bytes
        for choice in initial_parameter_domain(self.original, fixed_slice_bytes=size, lease=lease).candidates:
            yield ResynthesisRequest('structure', 'recover runtime capacity with a new legal schedule',
                                     channels=choice.channels)
        total = self.original.hyperparameters.total_size_bytes
        element = self.original.size_accounting['element_bytes']
        divided = self.original.collective.kind.value in {'alltoall', 'reduce_scatter'}
        # Larger complete slices are recovery proposals, not an assertion that
        # every capacity limit scales with S. Each proposal is lowered afresh.
        for count in range(inputs.hyperparameters.slice_count - 1, 0, -1):
            lease.check()
            if total % count or (divided and count % self.original.rank_count):
                continue
            proposed = total // count
            if proposed % element:
                continue
            for choice in initial_parameter_domain(self.original, fixed_slice_bytes=proposed, lease=lease).candidates:
                yield ResynthesisRequest('partition', 'recover an observed runtime capacity failure',
                                         proposed, choice.channels)

    def recover_capacity_baseline(self):
        if ((self.request.purpose == 'verify' and not self.request.tune)
                or self.budgets.started_rounds >= self.budgets.max_tuning_rounds
                or any(bundle.can_execute for bundle, _, _ in self.candidates)):
            return False
        required = {'semantic', 'storage', 'endpoint', 'deadlock', 'xml', 'prediction'}
        recoverable = [(bundle, inputs, record) for bundle, inputs, record in self.candidates
            if bundle.capacity_report is not None and bundle.capacity_report.violations
            and required <= bundle.checks.keys()
            and all(bundle.checks[key].status.value == 'valid' for key in required)]
        if not recoverable:
            return False
        self.budgets.start_tuning_round()
        emit_event(self.context, 'capacity_recovery_started', {'round': self.budgets.started_rounds,
            'candidate_count': len(recoverable), 'incumbent_present': False})
        with self.stage('repair') as lease:
            pending, active, started = deque(), {}, set()

            def advance(key):
                stream, record = active[key]
                lease.check()
                try:
                    proposal = next(stream, None)
                    # A solver can end its iterator after catching a budget
                    # exception. That does not complete the search branch.
                    lease.check()
                    if proposal is None:
                        self.expanded.add(key)
                    else:
                        self.store(proposal.candidate, proposal.context.inputs, 'capacity_recovery')
                        if proposal.candidate.can_execute:
                            emit_event(self.context, 'capacity_recovery_finished', {'recovered': True,
                                'source_record': record['record'], 'slice_bytes': proposal.context.inputs.hyperparameters.slice_size_bytes,
                                'channels': proposal.context.inputs.solver.max_channels,
                                'xml_sha256': proposal.candidate.xml_sha256})
                            return True
                        pending.append(key)
                        return False
                except BudgetExhausted:
                    if lease.expired():
                        raise
                except SemanticError as error:
                    if isinstance(error, SolverUnavailableError):
                        raise
                    self.failures.append('capacity recovery: ' + str(error))
                stream.close()
                del active[key]
                return False

            try:
                for invalid, inputs, record in recoverable:
                    repair = RepairContext(self.lowering(inputs, lease), request_inputs=self.original)
                    for branch in self._capacity_recovery_requests(inputs, lease):
                        key = 'capacity:%s:%s:%s:%s' % (inputs.hyperparameters.slice_size_bytes,
                            branch.kind, branch.slice_bytes, branch.channels)
                        if key in self.expanded or key in started:
                            continue
                        lease.check()
                        started.add(key)
                        active[key] = resynthesize_branch(invalid, branch, repair), record
                        # Try one complete seed per proposal first, then return
                        # to unfinished streams within this same repair lease.
                        if advance(key):
                            return True
                while pending:
                    if advance(pending.popleft()):
                        return True
            finally:
                for stream, _ in active.values():
                    stream.close()
        emit_event(self.context, 'capacity_recovery_finished', {'recovered': False,
            'scope': 'finite structural/partition branches; no infeasibility proof'})
        return False

    def _refine_candidate_model(self, bundle, inputs):
        if not self.original.request_config['sketch']['calibration']['enabled'] or bundle.executable is None:
            return
        if (self.original.request_config['sketch']['calibration'].get('granularity') != 'per_link'
                and inputs.hyperparameters.slice_size_bytes != self.best_inputs.hyperparameters.slice_size_bytes
                and not self.original.request_config['sketch']['calibration']['equivalence_classes']):
            self.calibration(inputs)
            return
        modes = self._candidate_modes(bundle)
        if modes:
            self.calibration(inputs, only_modes=tuple(sorted(modes)))

    def _initial_calibration(self):
        """Calibrate the components the best-predicted candidates need (plan.md 9.2).

        Candidates are ranked by their initial-model prediction; the modes of
        the top ``candidate_limit`` per slice size are measured, one job per
        equivalence class. Without equivalence classes the full planned
        campaign of the first usable candidate's parameters is run.
        """
        settings = self.original.request_config['sketch']['calibration']
        usable = [item for item in self.candidates
                  if item[0].xml_text is not None and self._eligible_channels(item[0])]
        if not usable:
            return
        if settings.get('granularity') == 'per_link':
            # Every declared direction is covered once, even those absent from
            # the nominal winner. Add modes of the actual candidate set.
            modes = set()
            for bundle, _, _ in usable:
                if bundle.executable is not None:
                    modes.update(self._candidate_modes(bundle))
            inputs = max((i for _, i, _ in usable), key=lambda i: i.hyperparameters.slice_size_bytes)
            sizes = tuple(sorted({i.hyperparameters.slice_size_bytes for _, i, _ in usable}))
            self.calibration(inputs, only_modes=modes, slice_sizes=sizes, ensure_base=True)
            # Measured asymmetry can expose concurrency that was hidden
            # behind equal nominal finish times. Replay before spending more.
            for _ in range(1, settings.get('mode_passes', 2)):
                if self.calibration_status != 'completed':
                    break
                uncovered = set()
                with self.stage('offline') as lease:
                    for bundle, bound, _ in usable:
                        if bundle.executable is None:
                            continue
                        from vericcl.performance.simulation import predict
                        replay = predict(bundle.executable, self.model, exact=True, lease=lease, detail=False)
                        uncovered.update(self._candidate_modes(replace(bundle, prediction=replay)))
                additional = {m for m in uncovered - modes if len(m) > 1}
                if not additional:
                    break
                modes.update(additional)
                self.calibration(inputs, only_modes=additional, slice_sizes=sizes)
            if (settings.get('round_calibration', 'off') != 'off'
                    and self.calibration_status == 'completed'):
                from vericcl.verification.online.round_calibration import calibrate_rounds
                try:
                    with self.stage('online') as lease:
                        self._check_deployment(inputs, lease)
                        self.model = calibrate_rounds(usable, self.model, self._native(),
                                                      self.context, lease, settings)
                except (SemanticError, BudgetExhausted) as exc:
                    if self.context.active_jobs:
                        raise ResourceCleanupError('round calibration cleanup incomplete') from exc
                    self.failures.append('round calibration: ' + str(exc))
                    emit_event(self.context, 'round_calibration_skipped', {'reason': str(exc)})
            return
        if not settings['equivalence_classes']:
            self.calibration(usable[0][1])
            return
        ranked = sorted(usable, key=lambda item: (item[0].prediction is None or item[0].prediction.t_pred_us is None,
            Fraction(*item[0].prediction.exact_completion_ratio) if item[0].prediction is not None
            and item[0].prediction.exact_completion_ratio is not None else Fraction(0)))
        by_size = {}
        for bundle, inputs, _ in ranked:
            if bundle.executable is None:
                continue
            chosen = by_size.setdefault(inputs.hyperparameters.slice_size_bytes, [inputs, []])
            if len(chosen[1]) < settings['candidate_limit']:
                chosen[1].append(bundle)
        for inputs, bundles in by_size.values():
            modes = set()
            for bundle in bundles:
                modes.update(self._candidate_modes(bundle))
            if modes:
                self.calibration(inputs, only_modes=tuple(sorted(modes)))
        if not by_size:
            self.calibration(usable[0][1])

    def _candidate_modes(self, bundle):
        modes = set()
        for mode in (() if bundle.prediction is None else bundle.prediction.unmeasured_modes):
            flows = []
            for item in mode:
                kind, src, dst, channel = item.split(':')
                flows.append(ProbeFlow(kind, int(src), int(dst), int(channel[1:])))
            modes.add(tuple(sorted(flows)))
        for operation in bundle.executable.operations:
            if operation.kind == 'nop':
                continue
            sizes = {operation.payload_bytes}
            cap = getattr(bundle.executable, 'round_bytes', None)
            if cap and not operation.operation_id.startswith('native-postscale:'):
                sizes = {cap, operation.payload_bytes % cap or cap}
            if all((cost := self.model.service_for(operation.cost_key, s))
                   and cost.source in {'measured', 'history'} for s in sizes):
                continue
            parts = operation.cost_key.split(':')
            kind = 'send' if parts[0] == 'link' else parts[0]
            src = int(parts[1]); dst = int(parts[2]) if len(parts) == 3 else src
            modes.add((ProbeFlow(kind, src, dst),))
        return modes

    def compare(self, bundle, inputs, record, *, calibrate=True):
        """Model gate, candidate-mode calibration, then the paired measurement.

        ``calibrate=False`` keeps the current model for the gate: a refinement
        has the incumbent's flows, whose pieces the first campaign measured
        (its payload ladder includes S/f); finer pieces only create new
        concurrency combinations, and measuring all of them would cost far
        more than the paired measurement that decides acceptance anyway.
        """
        if not self._eligible_channels(bundle):
            return False
        preliminary = accept_candidate(self.best, bundle, {})
        can_calibrate_missing = (self.original.request_config['sketch']['calibration']['enabled'] and
            all(bundle.checks[key].status.value == 'valid' for key in ('semantic', 'storage', 'endpoint', 'deadlock', 'xml', 'launch')) and
            (bundle.prediction is None or bundle.prediction.t_pred_us is None))
        if not preliminary.accepted and not can_calibrate_missing:
            emit_event(self.context, 'candidate_decision', {'xml_sha256': bundle.xml_sha256, **plain(preliminary)})
            return False
        if calibrate:
            self._refine_candidate_model(bundle, inputs)
        if (self.best.prediction.model_version != self.model.version or bundle.prediction is None
                or bundle.prediction.model_version != self.model.version):
            with self.stage('offline') as lease:
                self.best = self.reassess(self.best, self.best_inputs, lease)
                self.best_record = self.store(self.best, self.best_inputs, 'incumbent_model_reassessment')
                bundle = self.reassess(bundle, inputs, lease)
                record = self.store(bundle, inputs, 'candidate_model_reassessment')
                if self.best.can_execute:
                    self.publish_best('model_reassessment')
        if not accept_candidate(self.best, bundle, {}).accepted:
            return False
        return self.adopt(bundle, inputs, record, evidence=self.measured_evidence(self.best, bundle, inputs))

    def partition_benefit(self, branch, lease):
        from vericcl.solver.history_index import ScheduleHit, adapt_schedule
        from vericcl.tuning.strategies import _network
        choices = initial_parameter_domain(self.original, fixed_slice_bytes=branch.slice_bytes, lease=lease).candidates
        payload = {'slice_count': self.best_inputs.hyperparameters.slice_count,
                   'operations': plain(_network(self.best))}
        hit = ScheduleHit(payload, {rank: rank for rank in range(self.original.rank_count)}, 0.)
        for choice in choices:
            if choice.channels < self.best.program.channels:
                continue
            lease.check()
            inputs = resolve_parameters(self.original, choice)
            candidate = lower_and_check(adapt_schedule(hit, inputs), self.lowering(inputs, lease))
            record = self.store(candidate, inputs, 'partition_benefit_check')
            if accept_candidate(self.best, candidate, {}).accepted:
                emit_event(self.context, 'partition_benefit', {'slice_bytes': branch.slice_bytes,
                    'old_t_pred_us': self.best.prediction.t_pred_us, 'new_t_pred_us': candidate.prediction.t_pred_us,
                    'record': record['record'], 'action': 'full_initial_resynthesis_before_adoption'})
                return True
        return False

    def _expansion_requests(self):
        # Cheapest first: the incumbent's own routes in finer slices (no
        # synthesis), then new structures, then complete resyntheses at other S.
        size = self.best_inputs.hyperparameters.slice_size_bytes
        element = self.original.size_accounting['element_bytes']
        from vericcl.verification.online.probe_jobs import fixed_step_grid
        cfg = self.original.request_config['sketch']['calibration']
        grid = fixed_step_grid(self.original) if cfg['enabled'] else ()
        floor = max(element, grid[0]) if grid else element
        for factor in self.original.request_config['sketch']['repair'].get('refinement_factors', (2, 4, 8)):
            if size and size // factor >= floor and size % (factor * element) == 0:
                yield ResynthesisRequest('refinement', 'pipeline the incumbent routes in finer slices', size // factor)
        yield ResynthesisRequest('structure', reason='finite strategy generation exhausted; expand initial structures')
        size = self.original.hyperparameters.total_size_bytes
        maximum = min(size // floor, 32768)
        for count in range(maximum, 0, -1):
            if size % count == 0:
                candidate = size // count
                if candidate != self.best_inputs.hyperparameters.slice_size_bytes:
                    yield ResynthesisRequest('partition', 'compare a complete resynthesis before changing S', candidate)

    def tuning(self):
        while True:
            if self.budgets.started_rounds >= self.budgets.max_tuning_rounds:
                return 'maximum_rounds'
            self.budgets.start_tuning_round()
            try:
                stop = self.tuning_round()
                if stop is not None:
                    return stop
            except BudgetExhausted as error:
                self.failures.append('round budget: ' + str(error))
                emit_event(self.context, 'round_budget_exhausted', {'round': self.budgets.started_rounds, 'message': str(error)})
                self.checkpoint()
                # The next start checks all cumulative and wall limits before
                # resetting only the next round's phase allowances.

    def tuning_round(self):
        with self.stage('offline') as lease:
            inputs = _channel_cap(self.best_inputs, self.original.solver.max_channels)
            lowering = self.lowering(inputs, lease)
            # A small proof attempt is prioritization, not an incomplete proof.
            proof_lease = StandaloneLease.after(min(1., max(.001, lease.remaining_seconds() / 10)))
            try:
                certificate = (None if getattr(self.best.executable, 'round_bytes', None) else
                               certify_global_cut(self.best, replace(lowering, lease=proof_lease)))
            except BudgetExhausted:
                certificate = None
            if certificate and check_global_cut(certificate, self.best, lowering):
                self.proof = certificate
                self.context.write_json('reports/no-improvement-proof.json', certificate)
                return 'proven_no_improvement'
            if self.analysis is None:
                self.analysis = AnalysisContext(lowering, backend=self.original.request_config['sketch']['solver']['bdd_backend'],
                    trace_analysis=None if self.best_trace is None else self._read_trace(self.best_trace, self.best))
            self.analysis.lowering = lowering
            policy = self.original.request_config['sketch']['repair']
            batch = analyze(self.best, self.model, SearchScope('full-repair', batch_size=policy['analysis_batch_size']), self.analysis)
            emit_event(self.context, 'analysis_batch', plain(batch))
            if batch.status in {'analysis_error', 'model_unavailable'}:
                self.failures.append('analysis: ' + str(batch.evidence))
                return 'analysis_error'
            if batch.status == 'budget_exhausted':
                raise BudgetExhausted('offline analysis round budget exhausted')
            actions = tuple(action for action in batch.strategies if action.strategy_id not in self.processed)
        improved = False
        for action in actions:
            try:
                with self.stage('repair') as lease:
                    lowering = self.lowering(self.best_inputs, lease)
                    repair = RepairContext(lowering, mode=policy['mode'], candidate_batch_size=policy['candidate_batch_size'],
                                           request_inputs=self.original)
                    proposals = []
                    if action.family == 'structure':
                        stream = resynthesize_branch(self.best, ResynthesisRequest('structure', 'analyzed structure repair'), repair)
                        try:
                            for item in stream:
                                proposals.append((item.candidate, item.context.inputs,
                                                  self.store(item.candidate, item.context.inputs, 'structure_repair')))
                        except BudgetExhausted:
                            # Checked candidates found before the repair
                            # allowance ended still go to their (separately
                            # budgeted) comparison.
                            if not proposals:
                                raise
                            self.failures.append('structure repair stopped at its budget with %d candidates' % len(proposals))
                        finally:
                            stream.close()
                    else:
                        if action.family == 'reallocation':
                            from vericcl.tuning.allocation import solve_reallocation
                            result = solve_reallocation(self.best, action, repair)
                        elif action.family == 'bottleneck':
                            from vericcl.tuning.bottleneck import solve_bottleneck
                            result = solve_bottleneck(self.best, action, self.analysis._hotspot_report, repair)
                        else:
                            result = solve_repair(self.best, build_domain(None, action), action, repair)
                        emit_event(self.context, 'repair_finished', {'status': result.status, 'domain': plain(result.domain),
                            'attempts': result.attempts, 'solver_evidence': result.solver_evidence})
                        if result.candidate is not None:
                            candidate_inputs = result.context.inputs if result.context else self.best_inputs
                            proposals.append((result.candidate, candidate_inputs,
                                              self.store(result.candidate, candidate_inputs, 'local_repair')))
                    self.processed.add(action.strategy_id)
                for proposal in proposals:
                    if self.compare(*proposal):
                        improved = True
                        break
                if improved:
                    break
            except BudgetExhausted:
                raise
            except SemanticError as error:
                if isinstance(error, SolverUnavailableError):
                    raise
                self.processed.add(action.strategy_id)
                self.failures.append('local repair: ' + str(error))
                emit_event(self.context, 'repair_failed', {'strategy_id': action.strategy_id, 'message': str(error)})
        if not improved and batch.status == 'candidates_exhausted':
            emit_event(self.context, 'search_expanded', {'reason': 'finite candidates exhausted without a full-space proof'})
            # An accepted refinement makes its own pieces the next incumbent;
            # its further refinements (no synthesis) follow in this round.
            restart, refined = True, False
            while restart:
                restart = False
                for branch in self._expansion_requests():
                    key = branch.kind + ':' + str(branch.slice_bytes)
                    if key in self.expanded:
                        continue
                    with self.stage('repair') as lease:
                        if branch.kind == 'partition' and not self.partition_benefit(branch, lease):
                            self.expanded.add(key)
                            continue
                        repair = RepairContext(self.lowering(self.best_inputs, lease), request_inputs=self.original)
                        stream = resynthesize_branch(self.best, branch, repair)
                        proposals = []
                        try:
                            for item in stream:
                                proposals.append((item.candidate, item.context.inputs,
                                                  self.store(item.candidate, item.context.inputs, 'expanded_resynthesis')))
                        except BudgetExhausted:
                            # Keep the checked candidates already produced: their
                            # measured comparison has its own online budget.
                            if not proposals:
                                raise
                            self.failures.append('resynthesis stopped at its budget with %d candidates' % len(proposals))
                        except SemanticError as error:
                            if isinstance(error, (BudgetExhausted, SolverUnavailableError)):
                                raise
                            self.failures.append('resynthesis: ' + str(error))
                        finally:
                            stream.close()
                        self.expanded.add(key)
                    for proposal in proposals:
                        if self.compare(*proposal, calibrate=branch.kind != 'refinement'):
                            improved = True
                            break
                    # One structural/S branch per outer round (the cursor
                    # persists); refinements need no synthesis, so all of them
                    # may run in one round, and an accepted one restarts the
                    # refinements from the new incumbent.
                    if improved and branch.kind == 'refinement':
                        refined, restart, improved = True, True, False
                        break
                    if improved or branch.kind != 'refinement':
                        break
            improved = improved or refined
        self.phase = 'tuning'
        self.checkpoint()

    def timing_report(self):
        """Budget accounting plus the plan's distinct phase totals (plan.md 13.1)."""
        snapshot = self.budgets.snapshot()
        consumed = snapshot['consumed']
        return snapshot | {'phases': {
            'initial_synthesis_s': consumed.get('initial', 0.), 'online_measurement_s': consumed.get('online', 0.),
            'verification_s': consumed.get('offline', 0.), 'repair_s': consumed.get('repair', 0.),
            'total_wall_s': snapshot['elapsed_wall_s'], 'tuning_rounds': snapshot['started_rounds']}}

    def run(self):
        self._timing_extra = {}
        try:
            return self._run()
        finally:
            self.context.write_json('reports/timing.json', self.timing_report() | self._timing_extra, replace=True)

    def _run(self):
        if not self.restored:
            if self.pending_model:
                self.context.write_json('models/pending.json', model_json(self.pending_model))
            self.context.write_json('effective-request.json', plain(self.original.request_config))
            self.context.write_json('value-sources.json', plain(self.original.value_sources))
            self.context.write_json('size-accounting.json', plain(self.original.size_accounting))
            self.context.write_json('models/' + self.model.version + '.json', model_json(self.model))
        stop = 'unspecified'
        try:
            if self.restored and self.best_record is not None:
                with self.stage('offline') as lease:
                    self.best = check_xml_bundle(self.context.artifact(self.best_record['xml']).read_text(),
                        json.loads(self.context.artifact(self.best_record['sidecar']).read_text()), self.lowering(self.best_inputs, lease))
                    if not self.best.can_execute:
                        raise SemanticError('restored best fails current complete validation')
                    if self.best_trace is not None:
                        self._read_trace(self.best_trace, self.best)
                    elif self.original.request_config['sketch']['trace_and_measure']['enabled']:
                        raise SemanticError('restored measured best lacks bound trace causal report; reverify its XML in a new run')
                    self.publish_best('resume_revalidation')
            elif self.restored and self.restored.get('extra', {}).get('candidates'):
                with self.stage('offline') as lease:
                    for relative in self.restored['extra']['candidates']:
                        lease.check()
                        record = json.loads(self.context.artifact(relative).read_text())
                        config = record['effective_config']['sketch']
                        size = config['hyperparameters']['slice_size_bytes']
                        channels = config['solver']['max_channels']
                        choices = initial_parameter_domain(self.original, fixed_slice_bytes=size, lease=lease).candidates
                        choice = next((item for item in choices if item.channels == channels), None)
                        if choice is None or record['input_sha256'] != self.original.input_sha256 or 'xml' not in record:
                            continue
                        inputs = resolve_parameters(self.original, choice)
                        bundle = check_xml_bundle(self.context.artifact(record['xml']).read_text(),
                            json.loads(self.context.artifact(record['sidecar']).read_text()), self.lowering(inputs, lease))
                        self.candidates.append((bundle, inputs, record))
            elif self.request.purpose == 'verify':
                with self.stage('offline') as lease:
                    try:
                        inputs = bind_artifact_partition(self.original, self.request.sidecar)
                    except SemanticError as error:
                        inputs = self.original
                        bundle = rejected_xml_bundle(self.request.xml_text, self.request.sidecar, error)
                    else:
                        bundle = check_xml_bundle(self.request.xml_text, self.request.sidecar, self.lowering(inputs, lease))
                    self.store(bundle, inputs, 'verify_input')
            elif self.request.purpose == 'solve':
                try:
                    self.initial_candidates()
                except BudgetExhausted as error:
                    self.failures.append('initial synthesis: ' + str(error))
            if self.request.purpose == 'calibrate':
                choices = initial_parameter_domain(self.original).candidates
                if not choices:
                    raise SemanticError('calibration has no feasible integer partition')
                if self.original.request_config['sketch']['calibration'].get('granularity') == 'per_link':
                    self.calibration(resolve_parameters(self.original, max(choices, key=lambda c: c.slice_bytes)),
                                     slice_sizes=tuple(sorted({c.slice_bytes for c in choices})), ensure_base=True)
                else:
                    self.calibration(resolve_parameters(self.original, choices[0]))
                self.phase = 'finished'; self.checkpoint()
                qualified = any(piece.source in {'measured', 'history'} for pieces in self.model.services.values() for piece in pieces)
                complete = qualified and self.calibration_status == 'completed' and not self.failures
                return RunResult(complete, 'completed' if complete else 'incomplete',
                    model_coverage='qualified_components' if qualified else 'unqualified', acceptance='not_required',
                    stop_reason='calibration_finished', optional_failures=tuple(self.failures),
                    failure_category=None if complete else 'online')
            if self.best is None:
                if not self.candidates:
                    return RunResult(False, 'incomplete', stop_reason='no_initial_candidate',
                        failure_category='offline', optional_failures=tuple(self.failures))
                if self.pending_model is not None:
                    imported, self.pending_model = self.pending_model, None
                    if imported.version == self.initial_model.version and imported != self.initial_model:
                        raise SemanticError('a different model has the nominal version')
                    self.model = imported
                    if imported.version != self.initial_model.version:
                        self.context.write_json('models/' + imported.version + '.json', model_json(imported))
                    self.calibrated = imported.version != self.initial_model.version
                    emit_event(self.context, 'model_loaded_after_synthesis', {'model_version': imported.version})
                calibration = self.original.request_config['sketch']['calibration']
                # The sidecar binds the original calibration settings. A
                # read-only verification must be able to use that exact input
                # and its saved per-link model without launching new probes.
                readback = (self.request.purpose == 'verify' and not self.request.tune
                            and self.calibrated and 'per_link_binding' in self.model.metadata)
                refresh = (not self.calibrated or calibration.get('granularity') == 'per_link'
                           or self.original.request_config['sketch'].get('size_bands'))
                if calibration['enabled'] and refresh and not readback:
                    self._initial_calibration()
                qualified = self.baseline()
                if not qualified and self.recover_capacity_baseline():
                    qualified = self.baseline()
                if not qualified:
                    return RunResult(False, 'incomplete', stop_reason='no_qualified_baseline',
                        failure_category='online' if self.original.request_config['sketch']['trace_and_measure']['enabled'] else 'invalid',
                        optional_failures=tuple(self.failures))
            if self.request.purpose == 'verify' and not self.request.tune:
                stop = 'verification_complete'
            else:
                stop = self.tuning()
        except BudgetExhausted as error:
            stop = 'time_limit'
            self.failures.append(str(error))
        except SolverUnavailableError:
            raise
        except ResourceCleanupError as error:
            self.failures.append(str(error))
            self.phase = 'finished'
            self.checkpoint()
            return RunResult(False, 'incomplete', stop_reason='cleanup_unconfirmed',
                optional_failures=tuple(self.failures), failure_category='online',
                acceptance='best_retained' if self.best is not None else 'not_evaluated')
        except StorageFailure:
            raise
        except SemanticError as error:
            self.failures.append(str(error))
            stop = 'execution_error'
        self.phase = 'finished'
        self.checkpoint()
        if self.best is None or not self.best.can_execute or self.best.prediction.model_version != self.model.version:
            return RunResult(False, 'incomplete', stop_reason=stop, optional_failures=tuple(self.failures), failure_category='offline')
        if stop in {'execution_error', 'analysis_error'}:
            return RunResult(False, 'failed', model_coverage=self.best.prediction.model_coverage, acceptance='best_retained',
                stop_reason=stop, optional_failures=tuple(self.failures), failure_category='offline' if stop == 'analysis_error' else 'internal')
        history = self.original.request_config['sketch']['history']
        if history['schedule_reuse']:
            from vericcl.solver.history_index import save_schedule
            path = Path(history['schedule_index']).expanduser()
            if not path.is_absolute():
                path = self.context.root.parent.parent / path
            save_schedule(path, self.best, self.best_inputs)
        self._timing_extra = {
            't_pred_us': self.best.prediction.t_pred_us, 'model_version': self.model.version,
            'measurement_ledger': 'statistics/attempts.jsonl' if self.original.request_config['sketch']['trace_and_measure']['enabled'] else None}
        return RunResult(True, 'completed', checks={key: value.status.value for key, value in self.best.checks.items()
                        if key != 'compatibility' or value.status.value != 'not_run'},
            model_coverage=self.best.prediction.model_coverage, acceptance='accepted', stop_reason=stop,
            proof_scope=self.proof, optional_failures=tuple(self.failures))


def run_primary(request, context, *, services=None, restored=None, budgets=None):
    return PrimaryWorkflow(request, context, services, restored=restored, budgets=budgets).run()
