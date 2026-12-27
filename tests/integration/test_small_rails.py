"""Replay the contribution sets independently of the optimizer and the BDD gate."""
from collections import defaultdict

import pytest
from vericcl.errors import SemanticError
from vericcl.planner.symmetric import _XorTrees, _DirectTrees, _allgather, _allreduce, _small_lane
from vericcl.semantics.collective import CollectiveKind


@pytest.mark.parametrize('nodes', [2, 4])
@pytest.mark.parametrize('tiles', [1, 2, 4])
@pytest.mark.parametrize('plan', ['compact', 'split', 'paired', 'duplex'])
def test_reductions(nodes, tiles, plan):
    size, ranks = 8, 8 * nodes
    n = (4 if plan == 'paired' else 8) * tiles
    links = {(src, dst) for src in range(ranks) for dst in range(ranks)
             if src != dst and (src // size == dst // size or src % size == dst % size)}
    ops = _allreduce(links, nodes, size, n, None, _XorTrees(size),
                     tree=False, direct=plan != 'duplex', paired=plan == 'paired')
    # Recursive doubling reads both old partials in the same round.
    # Track immutable versions by producer, not by a mutable in-place array.
    versions = {(r, frozenset([r*n+i])): None for r in range(ranks) for i in range(n)}
    last = {(r, i): frozenset([r*n+i]) for r in range(ranks) for i in range(n)}
    seen, local, external = set(), defaultdict(set), set()
    for op in ops:
        src, dst = op.src_rank, op.dst_rank
        i = min(op.target_contributors)
        assert (src, dst) in links and op.dependencies <= seen and op.operation_id not in seen
        seen.add(op.operation_id)
        source = versions[src, op.contributors]
        assert source is None or source in op.dependencies
        payload = op.contributors
        if op.kind == 'rrc':
            prev = last[dst, i]
            producer = versions[dst, prev]
            assert producer is None or producer in op.dependencies
            assert payload.isdisjoint(prev)
            payload |= prev
        else:
            assert payload == op.target_contributors
        versions[dst, payload] = op.operation_id
        last[dst, i] = payload
        if src // size == dst // size:
            local[src].add(dst)
        else:
            external.add(src % 8)
        for width in (1, 2, 4, 8):
            lane = _small_lane(op, CollectiveKind.ALL_REDUCE, size, n, width, plan)
            assert 0 <= lane < width
    assert all(v == set(range(i, ranks*n, n)) for (_, i), v in last.items())
    assert max(map(len, local.values())) <= 3
    assert external == (set(range(0, 8, 2)) if plan == 'paired' and tiles == 1 else set(range(8)))
    remote = [op for op in ops if op.src_rank // size != op.dst_rank // size]
    assert len(remote) == n * (nodes * (nodes.bit_length()-1) if plan == 'duplex' else 2*(nodes-1))


@pytest.mark.parametrize('nodes', [2, 4])
@pytest.mark.parametrize('plan', ['compact', 'split'])
def test_gather(nodes, plan):
    size, n = 8, 2
    ranks = nodes * size
    links = {(a, b) for a in range(ranks) for b in range(ranks) if a != b}
    tree = _XorTrees(size) if plan == 'compact' else _DirectTrees(size, False)
    ops = _allgather(links, nodes, size, n, None, tree, direct=True)
    state = {(r, r*n+i): None for r in range(ranks) for i in range(n)}
    for op in ops:
        v, = op.contributors
        producer = state[op.src_rank, v]
        assert producer is None or producer in op.dependencies
        assert (op.dst_rank, v) not in state
        state[op.dst_rank, v] = op.operation_id
        for width in (1, 2, 4, 8):
            lane = _small_lane(op, CollectiveKind.ALL_GATHER, size, n, width, plan)
            assert 0 <= lane < width
            if plan == 'split' and op.src_rank // size == op.dst_rank // size and width > 1:
                assert (lane >= min(width, 4)//2) == (v//n//size != op.src_rank//size)
    assert len(state) == ranks*ranks*n


def test_invalid_shape():
    with pytest.raises(SemanticError):
        _XorTrees(6)
    with pytest.raises(SemanticError):
        _allreduce({}, 2, 8, 2, None, _XorTrees(8), tree=False, paired=True, direct=True)
