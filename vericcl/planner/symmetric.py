"""Representative SCIP trees with deterministic rail and channel expansion.

Each sketch generates network operations, never XML. Storage, endpoint order,
capacity, symbolic correctness and replay are checked by the standard gate.
Heterogeneous links are allowed: the representative tree minimizes logical
depth only. Physical times are evaluated on the actual directed paths.
"""
from dataclasses import replace
from collections import defaultdict
from vericcl.errors import SemanticError
from vericcl.semantics.collective import CollectiveKind
from vericcl.xml.v5_model import NetworkCandidate, NetworkOperation

try:   # imported with the module (process start), not inside the timed stage
    import pyscipopt as _scip
except ImportError:  # pragma: no cover - SCIP is a hard dependency of the solver
    _scip = None

_SMALL = ('compact', 'split', 'paired', 'duplex')
_DIRECT = ('direct', 'striped', 'balanced', 'pipeline', 'interleaved') + _SMALL
SKETCHES = ('rail', 'tree', 'weighted', 'locality', 'portfolio') + _DIRECT
_TREES = {}


def sketch_setting(inputs):
    config = inputs.request_config
    if not config:
        return None
    return config['atom'].get('strategies', {}).get('symmetric_sketch')


def portfolio_domain(inputs, domain, lease):
    """Add legal channel/slice combinations only for an unspecified partition."""
    from vericcl.planner.parameters import initial_parameter_domain
    allowed = {1, 2, 4, 8}
    requested = inputs.request_config['sketch']['solver'].get('channel_candidates')
    if requested:
        allowed.intersection_update(requested)
    selected = [c for c in domain.candidates if c.channels in allowed]
    if sketch_setting(inputs) == 'portfolio' and inputs.hyperparameters.slice_size_bytes is None:
        _, width = _shape(inputs.request_config['topology'])
        ar = inputs.collective.kind is CollectiveKind.ALL_REDUCE
        unit = width if ar else 1
        total = inputs.hyperparameters.total_size_bytes
        from vericcl.input.schema import DATATYPE_BYTES
        element = DATATYPE_BYTES[inputs.collective.datatype]
        for tiles in (4, 8, 16):
            count = unit * tiles
            if total % (count * element):
                continue
            choices = initial_parameter_domain(inputs, fixed_slice_bytes=total // count, lease=lease)
            selected.extend(c for c in choices.candidates if c.channels in allowed and c.channels <= tiles)
        selected = [c for c in selected if c.slice_count % unit == 0]
    unique = {(c.channels, c.slice_bytes): c for c in selected}
    return replace(domain, candidates=tuple(unique[k] for k in sorted(unique)))


def _shape(topology):
    nodes = sorted(topology['nodes'], key=lambda node: node['id'])
    size = len(nodes[0]['ranks'])
    for index, node in enumerate(nodes):
        if list(node['ranks']) != list(range(index * size, (index + 1) * size)):
            raise SemanticError('symmetric sketch needs equal nodes with consecutive ranks')
    if size * len(nodes) != topology['ranks']:
        raise SemanticError('symmetric sketch nodes do not cover the topology')
    return len(nodes), size


def _links(topology):
    return {(edge['src'], edge['dst']): edge for edge in topology['directed_links']}


def _tree_model(size, mode, lease):
    """Representative MILP: (parent, child, step) edges of the intra-node
    broadcast ("bcast") or reduce ("reduce") tree rooted at GPU 0, minimizing
    the number of time steps. For "reduce" an edge is child -> parent."""
    key = (size, mode)
    if key in _TREES:
        return _TREES[key]
    if size == 1:
        _TREES[key] = ()
        return ()
    if _scip is None:
        raise SemanticError('symmetric sketch needs PySCIPOpt')
    # Horizon pruning: ceil(log2 G) steps. A binomial tree needs exactly that
    # many steps, so the pruned space still holds a solution, and no reduce
    # tree can be shorter (one incoming partial per accumulator and step at
    # most halves the number of open partials), so the reduce optimum is kept.
    horizon = max(1, (size - 1).bit_length())
    steps = range(1, horizon + 1)
    others = range(1, size)
    model = _scip.Model('symmetric-%s-%d' % (mode, size))
    model.hideOutput()
    lease.check()
    model.setParam('limits/time', max(.001, min(10., lease.remaining_seconds())))
    model.setParam('parallel/maxnthreads', 1)
    span = model.addVar('span', lb=0, ub=horizon, vtype='I')
    x = {}
    if mode == 'bcast':
        # x[u, v, s]: v receives the slice from u at step s
        for u in range(size):
            for v in others:
                if u != v:
                    for s in steps:
                        x[u, v, s] = model.addVar('x_%d_%d_%d' % (u, v, s), vtype='B')
        for v in others:
            model.addCons(_scip.quicksum(x[u, v, s] for u in range(size) if u != v for s in steps) == 1)
        for u in others:
            for v in others:
                if u == v:
                    continue
                for s in steps:
                    held = _scip.quicksum(x[w, u, t] for w in range(size) if w != u for t in steps if t < s)
                    model.addCons(x[u, v, s] <= held)
        for key_, var in x.items():
            model.addCons(span >= key_[2] * var)
    elif mode == 'reduce':
        # x[v, u, s]: v sends its partial to u (receive-reduce) at step s
        for v in others:
            for u in range(size):
                if u != v:
                    for s in steps:
                        x[v, u, s] = model.addVar('x_%d_%d_%d' % (v, u, s), vtype='B')
        send = {v: _scip.quicksum(s * x[v, u, s] for u in range(size) if u != v for s in steps) for v in others}
        for v in others:
            model.addCons(_scip.quicksum(x[v, u, s] for u in range(size) if u != v for s in steps) == 1)
        for u in range(size):
            for s in steps:
                # one incoming partial per step and accumulator
                model.addCons(_scip.quicksum(x[v, u, s] for v in others if v != u) <= 1)
        for v in others:
            for w in others:
                if w == v:
                    continue
                for s in steps:
                    # v sends after every partial it receives
                    model.addCons(send[v] >= (s + 1) * x[w, v, s])
        for key_, var in x.items():
            model.addCons(span >= key_[2] * var)
    else:
        raise SemanticError('unknown tree mode %r' % mode)
    model.setObjective(span, 'minimize')
    model.optimize()
    lease.check()
    if model.getNSols() == 0:
        model.freeProb()
        raise SemanticError('symmetric %s tree MILP has no solution' % mode)
    solution = model.getBestSol()
    edges = []
    for (a, b, s), var in x.items():
        if model.getSolVal(solution, var) > 0.5:
            if mode == 'bcast':
                edges.append((a, b, s))     # parent a -> child b
            else:
                edges.append((a, b, s))     # child a -> parent b
    edges.sort(key=lambda item: (item[2], item[0], item[1]))
    _TREES[key] = tuple(edges)
    model.freeProb()
    return _TREES[key]


class _Emitter:
    def __init__(self, n, lease):
        self.n = n
        self.lease = lease
        self.operations = []
        self.pairs = {}

    def emit(self, identifier, kind, src, dst, contributors, target, dependencies, stage, priority):
        if self.lease is not None and not len(self.operations) & 4095:
            self.lease.check()
        key = (src, dst) if src < dst else (dst, src)
        participants = self.pairs.get(key)
        if participants is None:
            participants = self.pairs[key] = key
        self.operations.append(NetworkOperation(identifier, kind, src, dst, 0, stage, contributors, target,
                                                participants, dependencies, frozenset(), priority))


class _LocalTrees:
    """Build directional intra-host trees with nominal service times.

    Grow a connected tree from the owner. Prefer edges with low accumulated
    work, breaking ties by shortest arrival. For reductions grow on the
    transpose and emit in reverse order, after all descendants are ready.
    """
    def __init__(self, links, size, payload, *, locality=False):
        self.locality = locality
        self.links, self.size, self.payload = links, size, payload
        self.load = defaultdict(float)

    def build(self, node, owner, reduce=False):
        def rank(i):
            return node * self.size + (i + owner) % self.size
        ready, edges = {0: 0.}, []
        while len(ready) < self.size:
            options = []
            for parent in ready:
                for child in range(1, self.size):
                    if child in ready:
                        continue
                    src, dst = (child, parent) if reduce else (parent, child)
                    key = rank(src), rank(dst)
                    link = self.links.get(key)
                    if link is None:
                        continue
                    cost = link['alpha_us'] + self.payload * link['beta_us_per_byte']
                    finish = max(ready[parent], self.load[key]) + cost
                    # Load balancing alone may send the same contribution
                    # across an expensive boundary several times. Grow the
                    # low-cost connected component first, then cross once
                    # and fan out there. Break ties by the parent's readiness
                    # and existing load; use the transposed graph for reduce.
                    priority = ((cost, ready[parent], self.load[key]) if self.locality
                                else (finish, cost))
                    options.append((priority, parent, child, key, src, dst, finish, cost))
            if not options:
                raise SemanticError('no directed spanning tree for this local owner')
            _, parent, child, key, src, dst, finish, cost = min(options)
            ready[child] = finish
            self.load[key] += cost
            edges.append((src, dst))
        if reduce:
            edges.reverse()
        return [(src, dst, step) for step, (src, dst) in enumerate(edges, 1)]


class _DirectTrees:
    """Relative, owner-rotated trees for a fully connected local fabric."""

    def __init__(self, size, balanced):
        # A flat tree minimizes hops. A binomial tree bounds the number of
        # serial reductions on the owner's accumulator by ceil(log2(size)).
        edges = []
        for child in range(1, size):
            level = child.bit_length()
            parent = child - (1 << (level - 1)) if balanced else 0
            edges.append((parent, child, level if balanced else 1))
        self.outward = tuple(edges)
        self.inward = tuple((b, a, (size - 1).bit_length() - level + 1)
                            for a, b, level in reversed(edges))

    def build(self, node, owner, reduce=False):
        return self.inward if reduce else self.outward


class _XorTrees(_DirectTrees):
    """Translate binomial trees by XOR, rotating dimensions across tiles.

    build() returns relative vertices, like _DirectTrees. In a power-of-two
    group every edge now uses one of log2(size) local peers. Rotate the
    long (first reduction) wave away from the long (last broadcast) wave.
    """
    def __init__(self, size):
        if size < 2 or size & (size - 1):
            raise SemanticError('XOR trees require a power-of-two local group of size >= 2')
        super().__init__(size, balanced=True)
        self.size = size
        self.cache = {}

    def tile(self, owner, tile, reduce=False):
        bits = self.size.bit_length() - 1
        shift = (tile + int(reduce)) % bits
        key = owner, shift, reduce
        if key not in self.cache:
            def relative(v):
                rotated = ((v << shift) | (v >> (bits - shift))) & (self.size - 1)
                return ((owner ^ rotated) - owner) % self.size

            edges = self.inward if reduce else self.outward
            self.cache[key] = tuple((relative(a), relative(b), level) for a, b, level in edges)
        return self.cache[key]


def _small_lane(op, kind, size, n, width, plan):
    """Separate producer and consumer waves without multiplying all peer queues."""
    tag = min(op.target_contributors)
    local = op.src_rank // size == op.dst_rank // size
    if kind is CollectiveKind.ALL_GATHER:
        tile = tag % n
        if not local:
            return tile % width
        # Distinguish own-host and forwarded chunks on *every* host.
        wave = int(op.src_rank // size != tag // n // size)
        if plan == 'split':
            # At most four local lanes (56 local blocks on 8 GPUs).
            half = min(width, 4) // 2
            return wave * half + tile % max(1, half)
        dimension = ((op.src_rank % size) ^ (op.dst_rank % size)).bit_length() - 1
        return (dimension + tile + wave * max(1, width // 2)) % width
    position = tag % n
    span = size // 2 if plan == 'paired' else size
    tile, index = divmod(position, span)
    if local:
        # A dedicated return queue avoids a head-of-line wait on later
        # local reductions. Compact reuses queues at very small widths.
        if plan == 'compact':
            return tile % width
        return (2 * tile + int(op.kind == 'send')) % width
    # A given slice uses one network lane for the outgoing and return waves.
    # Paired rotates the active owner of each adjacent GPU pair every tile.
    return (tile + index) % width


def _direct_lane(op, kind, nodes, size, n, width, plan):
    """Assign a lane once per operation, shared by both endpoints.

    Compact mode groups one complete rotation of roots on a lane. Striped
    mode exposes more independent small transfers. Bound local fanout when
    expanding eight channels to leave TB slots for network peers.
    """
    if plan in _SMALL:
        return _small_lane(op, kind, size, n, width, plan)
    tag = min(op.target_contributors)
    local = op.src_rank // size == op.dst_rank // size
    lanes = min(4, width) if local else width
    if kind is CollectiveKind.ALL_GATHER:
        tile, origin = tag % n, (tag // n) // size
        if plan == 'pipeline':
            # On two eight-GPU hosts, splitting every local transfer
            # across eight lanes would require 120 TBs. Split only half
            # of the forwarded wave (6 local lanes, 4 per remote peer).
            if nodes == 2 and size == 8 and n == 4 and width == 8:
                if local:
                    return tile + (n if origin and tile < n // 2 else 0)
                return tile + (op.src_rank % 2) * n
            return tile % lanes if local else tile % width
        if local:
            return (tile + (0 if plan == 'direct' else origin * n)) % lanes
        peer = (op.dst_rank // size - origin - 1) % nodes
        return (tile + ((op.src_rank % size) * (nodes - 1) + peer) * n) % width
    if plan == 'interleaved':
        # Adjacent offsets are independent instances. Keep one network
        # FIFO per instance and use an extra local FIFO for one reduce
        # peer to overlap the return wave without doubling all TBs.
        lane = 2 * ((tag % n) % max(1, width // 2))
        separate = (local and width > 1 and op.kind == 'rrc' and
                    (op.src_rank - op.dst_rank) % size == 1)
        return lane + int(separate)
    tile = (tag % n) // size
    owner = (tag % n) % size
    if plan == 'pipeline':
        # Keep partial and result transfers on one peer FIFO. A full
        # rotation puts one root on every host before reusing a lane.
        return (tile // nodes + owner) % lanes if not local else (tile // nodes) % lanes
    if plan == 'striped':
        # Partial sums and final values can use independent queues.
        return (tile + owner) % lanes
    # Use the same lane on each local peer pair for reductions and
    # broadcasts. For rail transfers allocate one queue per root rotation.
    if local:
        base = min(op.src_rank, op.dst_rank) % size
        return (tile // nodes + base) % lanes
    return (tile // nodes + owner + (width // 2 if op.kind == 'send' else 0)) % width


def _allgather(links, nodes, size, n, lease, local_trees, *, direct=False):
    for node in range(nodes):
        for local in range(size):
            rank = node * size + local
            if (rank, ((node + 1) % nodes) * size + local) not in links and nodes > 1:
                raise SemanticError('AllGather rail sketch needs rail links node k -> node k+1')
    bcast = _tree_model(size, 'bcast', lease) if not local_trees else ()
    depth = max((s for _, _, s in bcast), default=size - 1)
    out = _Emitter(n, lease)
    for origin in range(nodes):
        for local in range(size):
            origin_rank = origin * size + local
            for position in range(n):
                contributor = origin_rank * n + position
                contributors = frozenset((contributor,))
                prefix = 'g%d.' % contributor

                def spread(node, holder_op, level, tag):
                    # broadcast tree rooted at the rail GPU `local` of `node`
                    producer = {0: holder_op}
                    base = node * size
                    tree = (local_trees.tile(local, position) if isinstance(local_trees, _XorTrees)
                            else local_trees.build(node, local) if local_trees else bcast)
                    for parent, child, step in tree:
                        src = base + (parent + local) % size
                        dst = base + (child + local) % size
                        identifier = '%s%s%d.%d' % (prefix, tag, parent, child)
                        dep = producer[parent]
                        out.emit(identifier, 'send', src, dst, contributors, contributors,
                                 frozenset((dep,)) if dep else frozenset(), level[0], level[1] + step)
                        producer[child] = identifier

                spread(origin, None, (0, 0.), 'o')
                previous = None
                for hop in range(1, nodes):
                    src = origin_rank if direct else ((origin + hop - 1) % nodes) * size + local
                    dst = ((origin + hop) % nodes) * size + local
                    identifier = '%sh%d' % (prefix, hop)
                    stage = 1 if direct else hop
                    priority = float(stage * (depth + 1))
                    out.emit(identifier, 'send', src, dst, contributors, contributors,
                             frozenset((previous,)) if previous else frozenset(), stage, priority)
                    if not direct:
                        previous = identifier
                    spread((origin + hop) % nodes, identifier, (stage, priority), 'r%d.' % hop)
    return out.operations


def _allreduce(links, nodes, size, n, lease, local_trees, *, tree, direct=False, pipeline=False, interleaved=False,
               paired=False):
    dims = nodes.bit_length() - 1
    if nodes < 1 or 1 << dims != nodes:
        raise SemanticError('AllReduce rail sketch needs a power-of-two node count')
    span = size // 2 if paired else size
    if paired and (size < 2 or size % 2 or not direct or interleaved):
        raise SemanticError('paired AR requires even local groups and direct rails')
    if n < span or n % span:
        raise SemanticError('AllReduce rail sketch needs a multiple of %d slices per rank' % span)
    for node in range(nodes):
        for local in range(size):
            for d in range(dims):
                peer = (node ^ (1 << d)) * size + local
                if (node * size + local, peer) not in links:
                    raise SemanticError('AllReduce rail sketch needs hypercube rail links')
    reduce_tree = _tree_model(size, 'reduce', lease) if not local_trees else ()
    bcast = _tree_model(size, 'bcast', lease) if not local_trees else ()
    rdepth = max((s for _, _, s in reduce_tree), default=size - 1)
    out = _Emitter(n, lease)
    ranks = nodes * size
    replicas = n // ranks if interleaved else 1
    if interleaved and (n % ranks or n < ranks):
        raise SemanticError('interleaved AR needs complete rotations of the global root')
    for position in range(n):
        tile, index = divmod(position, span)
        owner = 2 * index + tile % 2 if paired else position // replicas % size
        target = frozenset(rank * n + position for rank in range(ranks))
        state = {}
        for rank in range(ranks):
            state[rank] = (frozenset((rank * n + position,)), None)
        prefix = 'a%d.' % position

        def rrc(identifier, src, dst, stage, priority):
            held, producer = state[src]
            acc, acc_producer = state[dst]
            if held & acc:
                raise SemanticError('symmetric AllReduce sketch reduces a contribution twice')
            dependencies = frozenset(item for item in (producer, acc_producer) if item)
            out.emit(identifier, 'rrc', src, dst, held, target, dependencies, stage, priority)
            return held | acc, identifier

        # Rotate across owners as well as tiles so partial rotations do
        # not concentrate the inter-node reduction on one host.
        if direct:
            root = position // (replicas * size) if interleaved else (tile + index) % nodes
        # 1. intra-node reduce to the owner
        for node in range(nodes):
            base = node * size
            inward = local_trees.build(node, owner, reduce=True) if local_trees else reduce_tree
            if isinstance(local_trees, _XorTrees):
                inward = local_trees.tile(owner, tile, reduce=True)
            if (pipeline or interleaved) and inward:
                # A cyclic permutation is legal only for the flat tree.
                # Start different slices on different incoming NVLinks.
                first = ((root if interleaved else position // size) + node) % len(inward)
                inward = inward[first:] + inward[:first]
            for child, parent, step in inward:
                src = base + (child + owner) % size
                dst = base + (parent + owner) % size
                priority = float(step) + (0.5 if direct and node == root else 0)
                state[dst] = rrc('%sp%d.%d.%d' % (prefix, node, child, parent), src, dst, 0, priority)
        # XOR translation preserves every edge of the rail hypercube.
        depth = dims
        if direct:
            # The accumulator is serialized by rrc(). All return sends
            # read the completed sum and may proceed independently.
            depth = 2
            hub = root * size + owner
            leaves = [((root + i) % nodes) * size + owner for i in range(1, nodes)]
            for src in leaves:
                state[hub] = rrc('%sq%d' % (prefix, src), src, hub, 1, float(rdepth + 1))
            for dst in leaves:
                key = '%sv%d' % (prefix, dst)
                out.emit(key, 'send', hub, dst, target, target, frozenset([state[hub][1]]),
                         2, float(rdepth + 2))
                state[dst] = (target, key)
        elif tree:
            root = (position // size) % nodes
            for d in range(dims):
                for base in range(0, nodes, 2 << d):
                    src = ((base + (1 << d)) ^ root) * size + owner
                    dst = (base ^ root) * size + owner
                    state[dst] = rrc('%sq%d.%d' % (prefix, d, base), src, dst, 1+d, float(rdepth+1+d))
            depth = 2 * dims
            for d in reversed(range(dims)):
                for base in range(0, nodes, 2 << d):
                    src = (base ^ root) * size + owner
                    dst = ((base + (1 << d)) ^ root) * size + owner
                    key = '%sv%d.%d' % (prefix, d, base)
                    stage = depth - d
                    out.emit(key, 'send', src, dst, target, target, frozenset([state[src][1]]),
                             stage, float(rdepth + stage))
                    state[dst] = (target, key)
        else:
            # 2. recursive doubling of the owners' partial sums on rail `owner`
            for d in range(dims):
                updates = {}
                for node in range(nodes):
                    src = node * size + owner
                    dst = (node ^ (1 << d)) * size + owner
                    updates[dst] = rrc('%sx%d.%d' % (prefix, d, node), src, dst, 1 + d, float(rdepth + 1 + d))
                state.update(updates)
        # 3. intra-node broadcast of the full sum
        for node in range(nodes):
            base = node * size
            producer = {0: state[base + owner][1]}
            outward = local_trees.build(node, owner) if local_trees else bcast
            if isinstance(local_trees, _XorTrees):
                outward = local_trees.tile(owner, tile)
            for parent, child, step in outward:
                src = base + (parent + owner) % size
                dst = base + (child + owner) % size
                identifier = '%sb%d.%d.%d' % (prefix, node, parent, child)
                dep = producer[parent]
                out.emit(identifier, 'send', src, dst, target, target,
                         frozenset((dep,)) if dep else frozenset(), 1 + depth, float(rdepth + depth + step))
                producer[child] = identifier
    return out.operations


def _lane(op, kind, nodes, size, n, width):
    tag = min(op.target_contributors)
    tile = (tag % n) // (size if kind is CollectiveKind.ALL_REDUCE else 1)
    if width <= 4 or op.src_rank // size == op.dst_rank // size:
        return tile % min(4, width)
    if kind is CollectiveKind.ALL_GATHER:
        origin = (tag // n) // size
        hop = (op.src_rank // size - origin) % nodes
        return ((op.src_rank * (nodes - 1) + hop) * n + tile) % width
    # Rotate the second wave so a lane can carry both a partial and a result.
    tiles = n // size
    rotation = tile // width - (tiles - 1) // width
    return (tile + rotation + (op.src_rank % size) * (tiles % width or 1)) % width


def symmetric_candidates(inputs, lease):
    sketch = sketch_setting(inputs)
    config = inputs.request_config
    atom = config['atom']
    if (sketch not in SKETCHES or atom['manual']['enabled'] or atom.get('stage_num') is not None
            or atom.get('forbidden_transfers')
            or inputs.selected_synthesis_method != 'hierarchy'):
        raise SemanticError('rail plans require automatic hierarchy without fixed manual stages')
    topology = config['topology']
    nodes, size = _shape(topology)
    if nodes > 1 and any(set(node['ranks']) != set(node['gateways']) for node in topology['nodes']):
        raise SemanticError('each rail owner must be an allowed gateway')
    links = _links(topology)
    n = inputs.hyperparameters.slice_count
    width = inputs.solver.max_channels
    kind = inputs.collective.kind
    if width not in {1, 2, 4, 8}:
        raise SemanticError('rail search uses 1, 2, 4 or 8 channels')
    if kind is CollectiveKind.ALL_GATHER and sketch != 'tree':
        plans = ('weighted', 'rail') if sketch == 'portfolio' else (sketch,)
    elif kind is CollectiveKind.ALL_REDUCE:
        plans = (('weighted', 'tree', 'rail') if nodes > 1 else ('weighted', 'rail')) if (
            sketch == 'portfolio') else (sketch,)
    else:
        raise SemanticError('rail plans support AG or AR; rotating trees require AR')
    if sketch == 'portfolio' and any(len({(e['alpha_us'], e['beta_us_per_byte'])
                                         for (a, b), e in links.items() if a // size == b // size == node}) > 1
                                     for node in range(nodes)):
        plans = ('locality',) + plans
    for plan in plans:
        local_trees = (_LocalTrees(links, size, inputs.hyperparameters.slice_size_bytes,
                                   locality=plan == 'locality')
                       if plan in {'weighted', 'locality'} else None)
        direct = plan in _DIRECT
        if direct:
            local_trees = _DirectTrees(size, balanced=plan == 'balanced')
        if plan in _SMALL and (kind is CollectiveKind.ALL_REDUCE or plan == 'compact'):
            local_trees = _XorTrees(size)
        if kind is CollectiveKind.ALL_GATHER:
            if plan in ('paired', 'duplex'):
                raise SemanticError('paired and duplex are AllReduce plans')
            ops = _allgather(links, nodes, size, n, lease, local_trees, direct=direct)
        else:
            ops = _allreduce(links, nodes, size, n, lease, local_trees,
                             tree=plan not in ('rail', 'duplex'), direct=direct and plan != 'duplex',
                             paired=plan == 'paired', pipeline=plan == 'pipeline',
                             interleaved=plan == 'interleaved')
        operations = []
        for op in ops:
            if (op.src_rank, op.dst_rank) not in links:
                raise SemanticError('rail plan requires a missing directed topology edge')
            if direct:
                lane = _direct_lane(op, kind, nodes, size, n, width, plan)
            elif local_trees and op.src_rank // size == op.dst_rank // size:
                part = min(op.target_contributors) % n
                lane = (part if kind is CollectiveKind.ALL_GATHER else part // size) % width
            else:
                lane = _lane(op, kind, nodes, size, n, width)
            if plan == 'interleaved' or plan in _SMALL:
                # Numeric offset order prevents lexical ties such as
                # g100 before g36 on otherwise equal priority queues.
                tag = min(op.target_contributors)
                offset = tag / (4 * nodes * size * n)
                op = replace(op, priority_time=op.priority_time + offset)
            operations.append(replace(op, channel=lane))
        yield NetworkCandidate(inputs.rank_count, n, inputs.hyperparameters.slice_size_bytes,
                               tuple(operations), 'symmetric_' + plan)
