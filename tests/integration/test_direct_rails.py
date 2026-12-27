"""Structural invariants of direct allgather/allreduce, independent of XML emission."""
from collections import Counter

import pytest
from vericcl.planner.symmetric import _DirectTrees, _allgather, _allreduce, _direct_lane
from vericcl.semantics.collective import CollectiveKind


@pytest.mark.parametrize('plan', ['direct', 'striped', 'balanced', 'pipeline', 'interleaved'])
@pytest.mark.parametrize('nodes', [2, 4])
@pytest.mark.parametrize('ar', [True, False])
def test_rails(plan, nodes, ar):
    size = 8
    ranks = nodes * size
    links = {(i, j) for i in range(ranks) for j in range(ranks) if i != j and
             (i // size == j // size or i % size == j % size)}
    trees = _DirectTrees(size, balanced=plan == 'balanced')
    tiles = nodes
    n = tiles * size if ar else tiles
    kind = CollectiveKind.ALL_REDUCE if ar else CollectiveKind.ALL_GATHER
    if ar:
        ops = _allreduce(links, nodes, size, n, None, trees, tree=True, direct=True,
                         pipeline=plan == 'pipeline', interleaved=plan == 'interleaved')
    else:
        ops = _allgather(links, nodes, size, n, None, trees, direct=True)
    remote = Counter()
    done = set()
    # Execute the logical operations and independently check every
    # dependency, reduction input and final contributor set.
    state = {(r, r*n+i if not ar else i): {r*n+i} for r in range(ranks) for i in range(n)}
    for op in ops:
        src, dst = op.src_rank, op.dst_rank
        assert (src, dst) in links and op.dependencies <= done
        assert op.operation_id not in done
        done.add(op.operation_id)
        index = min(op.target_contributors)
        payload = state[src, index]
        assert payload == op.contributors
        if op.kind == 'rrc':
            assert payload.isdisjoint(state[dst, index])
            state[dst, index] = state[dst, index] | payload
        else:
            assert payload == op.target_contributors
            state[dst, index] = payload
        if src // size != dst // size:
            remote[src, dst] += 1
            if not ar:
                assert src == index // n and not op.dependencies
        for width in (1, 2, 4, 8):
            assert 0 <= _direct_lane(op, kind, nodes, size, n, width, plan) < width
    assert len(remote) == ranks * (nodes - 1)
    assert set(remote.values()) == ({2} if ar else {tiles})
    for rank in range(ranks):
        for index in range(n if ar else n*ranks):
            assert state[rank, index] == (set(range(index, n*ranks, n)) if ar else {index})


@pytest.mark.parametrize('nodes', [2, 4])
@pytest.mark.parametrize('tiles', [1, 2, 4, 8, 16])
def test_separate_tb_budget_for_ag(nodes, tiles):
    size = 8
    links = {(i, j) for i in range(nodes*size) for j in range(nodes*size) if i != j}
    for plan in ('direct', 'striped', 'balanced', 'pipeline', 'interleaved'):
        trees = _DirectTrees(size, balanced=plan == 'balanced')
        ops = _allgather(links, nodes, size, tiles, None, trees, direct=True)
        owners = [set() for _ in range(nodes*size)]
        for op in ops:
            ch = _direct_lane(op, CollectiveKind.ALL_GATHER, nodes, size, tiles, 8, plan)
            owners[op.src_rank].add(('send', op.dst_rank, ch))
            owners[op.dst_rank].add(('recv', op.src_rank, ch))
        assert max(map(len, owners)) <= 108


@pytest.mark.parametrize('nodes,lanes,replicas', [(4, 2, 1), (4, 4, 2), (2, 8, 8), (4, 8, 4)])
def test_interleaved_owners(nodes, lanes, replicas):
    size = 8
    n = size * nodes * replicas
    links = {(i, j) for i in range(nodes*size) for j in range(nodes*size) if i != j}
    ops = _allreduce(links, nodes, size, n, None, _DirectTrees(size, False),
                     tree=True, direct=True, interleaved=True)
    owners = [set() for _ in range(size*nodes)]
    for op in ops:
        ch = _direct_lane(op, CollectiveKind.ALL_REDUCE, nodes, size, n, lanes, 'interleaved')
        owners[op.src_rank].add((op.dst_rank, ch, 'send'))
        owners[op.dst_rank].add((op.src_rank, ch, 'recv'))
        if op.src_rank // size != op.dst_rank // size:
            offset = min(op.target_contributors)
            assert (op.dst_rank if op.kind == 'rrc' else op.src_rank) == offset // replicas
            assert ch == 2 * (offset % (lanes // 2))
    assert max(map(len, owners)) <= 108
    assert all({ch for _, ch, _ in peers} == set(range(lanes)) for peers in owners)
