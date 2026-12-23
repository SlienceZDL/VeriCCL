"""Build explicit state versions and allocate storage with read-completion edges."""
from collections import defaultdict
from dataclasses import replace
import heapq
from types import MappingProxyType

from vericcl.errors import SemanticError
from vericcl.semantics.collective import CollectiveKind, required_outputs
from vericcl.semantics.ranges import DataRange, bind_constraints
from vericcl.semantics.versions import BufferRegion
from vericcl.topology.model import LinkKey
from .v5_model import Address, NetworkOperation, NetworkCandidate, Value, Instruction, StoragePlan


def canonical_region(address, inputs):
    """Resolve actual in-place pointer aliases in byte coordinates."""
    rank, buffer, offset = address.rank, address.buffer, address.offset
    n, size = inputs.hyperparameters.slice_count, inputs.hyperparameters.slice_size_bytes
    if buffer == 's':
        return BufferRegion(rank, 'scratch', offset * size, size, 'scratch')
    if not inputs.collective.inplace:
        return BufferRegion(rank, 'input' if buffer == 'i' else 'output', offset * size, size,
                            'input' if buffer == 'i' else 'output')
    kind = inputs.collective.kind
    if kind is CollectiveKind.ALL_GATHER:
        base = rank * n if buffer == 'i' else 0
    elif kind is CollectiveKind.REDUCE_SCATTER:
        base = rank * (n // inputs.rank_count) if buffer == 'o' else 0
    else:
        base = 0
    return BufferRegion(rank, 'inplace', (base + offset) * size, size, 'data')


def _all_contributors(inputs, members):
    n = inputs.hyperparameters.slice_count
    logical = next(iter(members)) % n
    return frozenset(rank * n + logical for rank in range(inputs.rank_count))


def normalize_network(candidate, context):
    from vericcl.solver.trees.timing import RoutedCandidate
    from vericcl.planner.group_search import HierarchyCandidate
    from vericcl.semantics.atom import Schedule
    inputs = context.inputs
    if isinstance(candidate, NetworkCandidate):
        if (candidate.rank_count, candidate.slice_count, candidate.slice_size_bytes) != (inputs.rank_count, inputs.hyperparameters.slice_count, inputs.hyperparameters.slice_size_bytes):
            raise SemanticError("network repair dimensions differ from the resolved request")
        return candidate.operations
    if isinstance(candidate, RoutedCandidate):
        from vericcl.solver.trees.operators import check_routed_semantics
        check_routed_semantics(candidate.bundle, context.lease)
        targets = {d.demand_id: d.contributors for d in candidate.bundle.demands}
        return tuple(NetworkOperation(op.operation_id, op.kind, *op.edge, candidate.schedule.channels[op.operation_id],
            op.stage_id, op.contributors, targets[op.demand_id], tuple(range(inputs.rank_count)), op.dependencies,
            frozenset(candidate.schedule.dependencies[op.operation_id]), candidate.schedule.start_us[op.operation_id])
            for op in candidate.bundle.operations)
    schedule = candidate.schedule if isinstance(candidate, HierarchyCandidate) else candidate
    if not isinstance(schedule, Schedule):
        raise SemanticError('v5 lowering needs a hierarchy or fixed-route schedule')
    if (schedule.rank_count, schedule.slice_count, schedule.slice_size_bytes) != (
            inputs.rank_count, inputs.hyperparameters.slice_count, inputs.hyperparameters.slice_size_bytes):
        raise SemanticError('candidate dimensions differ from the resolved request')
    semantics = schedule.metadata.get('semantic_predecessors', {})
    roles = schedule.metadata.get('transfer_participants', {})
    targets = schedule.metadata.get('transfer_target_contributors', {})
    return tuple(NetworkOperation(t.transfer_id, 'rrc' if t.kind == 'REDUCE' else 'send', t.src_rank, t.dst_rank,
        t.channel, t.stage_id, t.member_slice_ids,
        frozenset(targets.get(t.transfer_id, _all_contributors(inputs, t.member_slice_ids))),
        tuple(roles.get(t.transfer_id, range(inputs.rank_count))), frozenset(semantics.get(t.transfer_id, t.predecessor_ids)),
        t.predecessor_ids, t.st_time) for t in schedule.transfers)


def _fixed_priority_order(by_id, precedence, lease, priority, cycle_message):
    remaining = {key: len(precedence[key]) for key in by_id}
    successors = defaultdict(list)
    for key, dependencies in precedence.items():
        lease.check()
        for dependency in dependencies:
            if dependency not in by_id:
                raise SemanticError(cycle_message)
            successors[dependency].append(key)
    ready = [(priority(by_id[key]), key) for key, count in remaining.items() if not count]
    heapq.heapify(ready)
    ordered = []
    while ready:
        lease.check()
        _, key = heapq.heappop(ready)
        ordered.append(by_id[key])
        for follower in successors[key]:
            remaining[follower] -= 1
            if not remaining[follower]:
                heapq.heappush(ready, (priority(by_id[follower]), follower))
    if len(ordered) != len(by_id):
        raise SemanticError(cycle_message)
    return tuple(ordered)


def _network_order(operations, lease):
    by_id = {op.operation_id: op for op in operations}
    if len(by_id) != len(operations) or any(key not in by_id for op in operations for key in op.dependencies):
        raise SemanticError('network dependencies or operation identities are invalid')
    precedence = {}
    for op in operations:
        references = set()
        for key in op.reference_dependencies:
            if key not in by_id:
                raise SemanticError('unknown network reference dependency')
            other = by_id[key]
            if {op.src_rank, op.dst_rank} & {other.src_rank, other.dst_rank}:
                references.add(key)
        precedence[op.operation_id] = op.dependencies | references
    return _fixed_priority_order(by_id, precedence, lease,
        lambda item: (item.priority_time, item.stage_id, item.operation_id),
        'network semantic dependencies contain a cycle')


def build_storage_plan(candidate, context):
    inputs, lease = context.inputs, context.lease
    n, size, ranks = inputs.hyperparameters.slice_count, inputs.hyperparameters.slice_size_bytes, inputs.rank_count
    operations = _network_order(normalize_network(candidate, context), lease)
    expected = required_outputs(inputs.collective, ranks, n)
    source_ranks = (inputs.collective.root,) if inputs.collective.kind is CollectiveKind.BROADCAST else range(ranks)
    states, by_position, initial, addresses, instructions = {}, defaultdict(list), [], {}, []
    # Latest value per (rank, exact contributor set): the same value as the
    # last equal-contributor entry of by_position, found without scanning
    # every value a rank holds at that position (AllGather keeps all of a
    # rank's slices at one position).
    latest = {}
    for rank in source_ranks:
        for logical in range(n):
            identifier = 'input-r%d-s%d' % (rank, logical)
            value = Value(identifier, rank, logical, frozenset({rank * n + logical}), None)
            states[identifier] = value; by_position[rank, logical].append(value); latest[rank, value.contributors] = value
            initial.append(identifier); addresses[identifier] = Address(rank, 'i', logical)
    constraints = bind_constraints(inputs)
    operation_by_id = {op.operation_id: op for op in operations}
    omitted = []
    for op in operations:
        lease.check()
        if not op.contributors or len({s % n for s in op.contributors}) != 1:
            raise SemanticError('a physical transfer must carry one logical slice position')
        logical = min(op.contributors) % n
        edge = context.topology.link(LinkKey(op.src_rank, op.dst_rank))
        if not 0 <= op.channel < min(inputs.solver.max_channels, edge.max_channels):
            raise SemanticError('candidate channel is outside the selected topology limit')
        if op.src_rank not in op.participants or op.dst_rank not in op.participants:
            raise SemanticError('candidate uses a GPU outside its declared role group')
        ranges = tuple(DataRange(s // n, logical * size, (logical + 1) * size) for s in op.contributors)
        if not constraints.allows(ranges, op.src_rank, op.dst_rank, op.stage_id):
            raise SemanticError('candidate violates a source-byte directed-edge constraint')
        source = latest.get((op.src_rank, op.contributors))
        if source is None:
            raise SemanticError('network source state is unavailable: ' + op.operation_id)
        read_ids = [source.state_id]
        combined = op.contributors
        if op.kind == 'rrc':
            possible = [value for value in by_position[op.dst_rank, logical]
                        if not value.contributors & op.contributors and value.contributors <= op.target_contributors]
            if not possible:
                raise SemanticError('network reduction has no disjoint destination state')
            accumulator = max(enumerate(possible), key=lambda pair: (len(pair[1].contributors), pair[0]))[1]
            read_ids.append(accumulator.state_id)
            combined |= accumulator.contributors
        elif op.kind != 'send':
            raise SemanticError('network operation must be send or rrc')
        dependencies = set(op.dependencies)
        dependencies.update(states[key].producer for key in read_ids if states[key].producer is not None)
        for predecessor in op.reference_dependencies - dependencies:
            prior = operation_by_id.get(predecessor)
            if prior is None:
                raise SemanticError('candidate has an unknown reference dependency')
            if {prior.src_rank, prior.dst_rank} & {op.src_rank, op.dst_rank}:
                dependencies.add(predecessor)
            else:
                omitted.append((predecessor, op.operation_id))
        identifier = 'state-' + op.operation_id
        value = Value(identifier, op.dst_rank, logical, combined, op.operation_id)
        states[identifier] = value; by_position[op.dst_rank, logical].append(value); latest[op.dst_rank, combined] = value
        instructions.append(Instruction(op.operation_id, op.kind, tuple(read_ids), identifier, op.dst_rank,
            op.src_rank, op.channel, op.stage_id, op.participants, frozenset(dependencies), op.priority_time))
    final_stage = max((op.stage_id for op in operations), default=0)
    final_priority = max((op.priority_time for op in operations), default=0.) + 1.
    # Each produced value has at most one "home": the output slot of its rank
    # that it either completes (exact final contributors) or, for reductions,
    # accumulates towards (same logical position, subset of contributors).
    # Values are written to their home directly whenever every earlier reader
    # of that region is already ordered before the writer. This removes the
    # scratch -> output copies that in-place schedules previously required.
    reducing = inputs.collective.kind in {CollectiveKind.ALL_REDUCE, CollectiveKind.REDUCE_SCATTER, CollectiveKind.REDUCE}
    exact_slot, position_slot = {}, {}
    for slot, contributors in expected.items():
        exact_slot[slot.rank, contributors] = slot
        if reducing:
            position_slot[slot.rank, min(contributors) % n] = (slot, contributors)
    outputs, pending_outputs = {}, {}
    for slot, contributors in sorted(expected.items()):
        value = latest.get((slot.rank, contributors))
        if value is None:
            raise SemanticError('candidate leaves a required collective output unavailable')
        target = Address(slot.rank, 'o', slot.offset)
        initial_address = addresses.get(value.state_id)
        outputs[slot] = value.state_id
        if initial_address is not None and canonical_region(initial_address, inputs) == canonical_region(target, inputs):
            continue
        pending_outputs[slot] = (value, target)
    final_values = set(outputs.values())
    # Only the value that completes an output owns that slot; a redundant
    # earlier value with the same contributors stays in scratch. Partial
    # reductions (strict contributor subsets) may accumulate in the slot.
    homes = {}
    for value in states.values():
        if value.producer is None:
            continue
        slot = exact_slot.get((value.rank, value.contributors))
        if slot is not None and outputs.get(slot) != value.state_id:
            slot = None
        elif slot is None and reducing:
            candidate = position_slot.get((value.rank, value.logical_position))
            if candidate is not None and value.contributors < candidate[1]:
                slot = candidate[0]
        if slot is not None:
            homes[value.state_id] = Address(slot.rank, 'o', slot.offset)
    readers = defaultdict(set)
    for op in instructions:
        for state_id in op.inputs:
            readers[state_id].add(op.operation_id)
    ordered, done, pending = [], set(), {op.operation_id: op for op in instructions}
    remaining_reads = {key: len(value) for key, value in readers.items()}
    scratch_states = {key for key, value in states.items() if value.producer is not None and key not in homes and key not in addresses}
    scratch_capacity = inputs.request_config['runtime']['scratch_bytes_per_rank'] // size
    # With a tight budget, consume existing intermediates before opening more.
    tight = scratch_capacity < max(1, len(scratch_states))
    if not tight:
        ordered = _fixed_priority_order(pending, {key: op.dependencies for key, op in pending.items()},
            lease, lambda op: (op.priority_time, op.operation_id),
            'storage and reference orders contain a dependency cycle')
        pending = {}
    while pending:
        lease.check()
        ready = [op for op in pending.values() if op.dependencies <= done]
        if not ready:
            raise SemanticError('storage and reference orders contain a dependency cycle')
        def priority(op):
            releases = sum(key in scratch_states and remaining_reads.get(key, 0) == 1 for key in op.inputs)
            return (-releases if tight else 0, op.priority_time, op.operation_id)
        op = min(ready, key=priority)
        ordered.append(op); done.add(op.operation_id); pending.pop(op.operation_id)
        for key in op.inputs:
            remaining_reads[key] -= 1
    position = {op.operation_id: i for i, op in enumerate(ordered)}
    ancestors, slots, reuse, final_instructions = {}, defaultdict(dict), [], []
    # Values that have occupied each canonical data region, oldest first.
    occupants = defaultdict(list)
    for state_id in initial:
        region = canonical_region(addresses[state_id], inputs)
        occupants[region.rank, region.buffer_id, region.offset].append(state_id)

    # runtime.output_homes = "causal": a value is written to its output home
    # only when every earlier reader of that region already precedes the
    # writer causally; otherwise it goes to a free scratch slot. The default
    # ("eager") orders the writer after those readers, which can serialize
    # independent transfers: when two gateways exchange partial sums, the
    # receiver that writes over its own outgoing partial waits for its send.
    causal_homes = inputs.request_config['runtime'].get('output_homes') == 'causal'

    def ordered_before(targets, dependencies):
        """Whether every target transitively precedes ``dependencies`` under
        the final dependencies chosen so far. No operation placed before a
        target in the topological order can depend on it, which bounds the
        backward search."""
        missing = set(targets) - set(dependencies)
        if not missing:
            return True
        floor = min(position[key] for key in missing)
        seen, stack = set(), [key for key in dependencies if position.get(key, -1) >= floor]
        while stack and missing:
            key = stack.pop()
            if key in seen:
                continue
            seen.add(key)
            missing.discard(key)
            stack.extend(dep for dep in final_dependencies.get(key, ())
                         if dep not in seen and position.get(dep, -1) >= floor)
        return not missing

    def place_home(op, dependencies):
        home = homes.get(op.output)
        if home is None:
            return False
        region = canonical_region(home, inputs)
        history = occupants[region.rank, region.buffer_id, region.offset]
        if history and history[-1] in final_values:
            return False  # never overwrite a completed output
        earlier = set()
        for prior in history:
            earlier.update(readers[prior])
            if states[prior].producer is not None:
                earlier.add(states[prior].producer)
        earlier.discard(op.operation_id)
        if any(position[key] > position[op.operation_id] for key in earlier):
            return False
        if causal_homes and len(slots[op.rank]) < scratch_capacity and not ordered_before(earlier, dependencies):
            return False
        dependencies.update(earlier)  # all earlier in a topological order: no cycle
        addresses[op.output] = home
        history.append(op.output)
        return True

    final_dependencies = {}

    def ancestors_of(key):
        # Transitive predecessors under the final dependencies, computed (and
        # memoized) only when a scratch slot choice needs them: keeping every
        # ancestor set is quadratic in memory on large schedules.
        if key in ancestors:
            return ancestors[key]
        pending = [key]
        while pending:
            top = pending[-1]
            missing = [dep for dep in final_dependencies[top] if dep not in ancestors]
            if missing:
                pending.extend(missing)
                continue
            pending.pop()
            if top in ancestors:
                continue
            result = set(final_dependencies[top])
            for dep in final_dependencies[top]:
                result.update(ancestors[dep])
            ancestors[top] = result
        return ancestors[key]

    for op in ordered:
        lease.check()
        dependencies = set(op.dependencies)
        initial_dependencies = frozenset(dependencies)
        if op.output not in addresses and place_home(op, dependencies):
            pass
        elif op.output not in addresses:
            upstream = set(initial_dependencies)
            for dep in initial_dependencies:
                upstream.update(ancestors_of(dep))
            pool = slots[op.rank]
            available = []
            for index, prior in pool.items():
                consumers = readers[prior]
                overwrite_input = prior in op.inputs and op.kind == 'rrc'
                previous_readers = consumers - ({op.operation_id} if overwrite_input else set())
                if all(position[reader] < position[op.operation_id] for reader in previous_readers):
                    available.append((not previous_readers <= upstream, index, prior, previous_readers))
            causal = [choice for choice in available if not choice[0]]
            if causal or (len(pool) >= scratch_capacity and available):
                _, index, prior, consumers = min(causal or available, key=lambda choice: (choice[0], choice[1]))
                dependencies.update(consumers)
                reuse.append({'writer': op.operation_id, 'old_state': prior, 'new_state': op.output,
                              'previous_readers': sorted(consumers), 'rank': op.rank, 'offset': index})
            elif len(pool) < scratch_capacity:
                index = len(pool)
            else:
                raise SemanticError('scratch storage budget cannot fit this execution order')
            addresses[op.output] = Address(op.rank, 's', index)
            pool[index] = op.output
        final_dependencies[op.operation_id] = frozenset(dependencies)
        final_instructions.append(replace(op, dependencies=final_dependencies[op.operation_id]))
    # Fallback: a final value that could not be written to its output slot
    # (or an initial value in a different region) is copied there last.
    for slot, (value, target) in sorted(pending_outputs.items()):
        lease.check()
        target_region = canonical_region(target, inputs)
        if canonical_region(addresses[value.state_id], inputs) == target_region:
            continue
        identifier = 'output-copy-r%d-o%d' % (slot.rank, slot.offset)
        final_id = 'state-' + identifier
        states[final_id] = Value(final_id, value.rank, value.logical_position, value.contributors, identifier)
        addresses[final_id] = target
        deps = {value.producer} if value.producer else set()
        for prior in occupants[target_region.rank, target_region.buffer_id, target_region.offset]:
            deps.update(readers[prior])
            if states[prior].producer is not None:
                deps.add(states[prior].producer)
        final_instructions.append(Instruction(identifier, 'copy', (value.state_id,), final_id, slot.rank, -1, -1,
                                              final_stage, (slot.rank,), frozenset(deps), final_priority))
        readers[value.state_id].add(identifier)
        outputs[slot] = final_id
    output_slots = {rank: max((slot.offset + 1 for slot in expected if slot.rank == rank), default=0) for rank in range(ranks)}
    stage_count = inputs.atom_constraints.stage_num or max((op.stage_id for op in operations), default=0) + 1
    return StoragePlan(MappingProxyType(states), tuple(initial), tuple(final_instructions), MappingProxyType(addresses),
        MappingProxyType(outputs), MappingProxyType({rank: n for rank in range(ranks)}), MappingProxyType(output_slots),
        MappingProxyType({rank: len(slots[rank]) for rank in range(ranks)}), tuple(reuse), stage_count, tuple(omitted))
