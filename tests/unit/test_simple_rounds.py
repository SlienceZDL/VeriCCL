from dataclasses import replace

import pytest

from vericcl.errors import SemanticError
from vericcl.performance.events import Executable, WorkOperation
from vericcl.performance.model import CostModel, ServiceCost
from vericcl.performance.rounds import expand
from vericcl.performance.simulation import predict


def test_two_tbs_pipeline_short_tail_and_average_postprocess():
    a = WorkOperation('a', 'copy', 'copy:0', 10)
    b = WorkOperation('b', 'copy', 'copy:1', 10, ('a',))
    post = WorkOperation('native-postscale:1', 'copy', 'copy:1', 20, ('b',), source_override='estimated')
    dag = Executable((a, b, post), (post.operation_id,), round_bytes=4, round_edges=(('a', 'a'), ('b', 'b')))
    full, final = expand(dag)
    assert [w.payload_bytes for w in full.operations] == [4, 4, 4, 4, 2, 2, 20]
    assert full.operations[-1].dependencies == ('2@b',)
    assert final['2@a'] == 'a'
    model = CostModel('unit', {'copy:0': (ServiceCost(1, 1),), 'copy:1': (ServiceCost(1, 1),)})
    # a ends at 5, 10, 13. b ends at 10, 15, 18. postscale runs once for 21.
    for exact in (False, True):
        p = predict(dag, model, exact=exact)
        assert p.t_pred_us == 39 and p.output_ready_us == 39
        assert p.start_times['a'] == 10 and p.end_times['b'] == 18
        assert predict(dag, model, exact=exact, detail=False).t_pred_us == 39
    serial = replace(dag, round_edges=(('b', 'a'),))
    assert predict(serial, model, exact=True).t_pred_us == 47


def test_two_endpoint_wraps_and_missing_piece_coverage():
    ops = tuple(WorkOperation(k, 'copy', 'copy', 9) for k in ('a', 'b', 'c'))
    dag = Executable(ops, round_bytes=8, round_edges=(('b', 'a'), ('c', 'a')))
    physical, _ = expand(dag)
    assert physical.operations[3].dependencies == ('0@b', '0@c')
    model = CostModel('limited', {'copy': (ServiceCost(1, 1, min_bytes=2),)})
    result = predict(dag, model, exact=True)
    assert result.t_pred_us is None and set(result.unavailable_operations) == {'a', 'b', 'c'}
    for cap in (-1, 0):
        with pytest.raises(SemanticError):
            expand(replace(dag, round_bytes=cap))
    with pytest.raises(SemanticError):
        expand(replace(dag, round_edges=(('absent', 'a'),)))


def test_startup_only_mode_is_not_hidden_by_two_measured_active_intervals():
    # Both launch at 0. Service A ends before B finishes its startup.
    # The steady-state resource never has two active senders.
    def send(i):
        return WorkOperation('s%d' % i, 'send', 'link%d' % i, 5, resources=('nic',),
                             flow_id='send:0:%d:c0' % (i + 1))

    dag = Executable((send(0), send(1)))
    model = CostModel('startup', {
        'link%d' % i: (ServiceCost(a, 1, source='measured', measured_at='2026-01-01T00:00:00Z'),)
        for i, a in enumerate((1, 20))}, resources={'nic': 100})
    for exact in (False, True):
        for detail in (False, True):
            p = predict(dag, model, exact=exact, detail=detail)
            assert p.unmeasured_modes == (('send:0:1:c0', 'send:0:2:c0'),)
            assert p.model_coverage == 'partial'
            assert p.t_pred_us == 25
