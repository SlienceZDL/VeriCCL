import pytest

from tools.rank_inplace import metrics, read_log


def test_reads_only_inplace_and_rejects_incomplete_or_failed_logs(tmp_path):
    path = tmp_path / 'bench'
    content = ('a' * 64 + '  run.xml\n' +
               'NCCL INFO Connected 1 MSCCL algorithms\n'
               'NCCL INFO MSCCL_XML_FILES set by environment to run.xml\n'
               'NCCL INFO NCCL_BUFFSIZE set by environment to 4096.\n')
    content += '80000 20000 float sum -1 10 8 8 0 20 4 4 0\n# Out of bounds values : 0 OK\n'
    path.write_text(content)
    assert read_log(path, 1, 80000, 4096, 1) == ('a' * 64, [(20., 4.)])
    for args in [(2, 80000, 4096, 1), (1, 40000, 4096, 1), (1, 80000, 8192, 1), (1, 80000, 4096, 2)]:
        with pytest.raises(ValueError):
            read_log(path, *args)
    path.write_text(content.replace('4 4 0', '4 4 1'))
    with pytest.raises(ValueError):
        read_log(path, 1, 80000, 4096, 1)


def test_tau_uses_reverse_order_for_predicted_time_and_bandwidth():
    def row(name, pred, us):
        return dict(sha256=name, predicted_us=pred, time_us=us, algbw=100 / us)
    a, b, c = row('a', 1, 2), row('b', 2, 1), row('c', 2, 3)
    result = metrics([a, b])
    assert result['tau_b'] == -1 and result['regret_pct'] == 50
    result = metrics([a, b, c])
    assert result['tau_b'] == 0 and result['predicted_only_ties'] == 1
    assert metrics([a])['tau_b'] is None


def test_runtime_and_collective_evidence_are_bound_to_ranked_request(tmp_path):
    log = tmp_path / 'measurement.log'
    content = ('a' * 64 + '  schedule.xml\n' +
               'NCCL version 2.12.12\n# nThread 1 validation: 1\n'
               'Connected 1 MSCCL algorithms\nMSCCL_XML_FILES set by environment to schedule.xml\n'
               'NCCL_BUFFSIZE set by environment to 4096.\nNCCL_PROTO set by environment to Simple\n'
               'Parsed MSCCL Algorithm schedule.xml successfully.\n'
               '80000 20000 float none -1 10 8 8 0 20 4 4 0\n# Out of bounds values : 0 OK\n')
    request = dict(sketch=dict(collective=dict(operator='allgather', datatype='float32')),
                   runtime=dict(protocol='Simple', environment={}))
    log.write_text(content)
    assert read_log(log, 1, 80000, 4096, 1, config=request)[1] == [(20., 4.)]
    for a, b in [('validation: 1', 'validation: 0'), ('float', 'half'), ('20000', '10000'),
                 ('none', 'sum'), ('Simple', 'LL'), ('successfully', 'failed')]:
        log.write_text(content.replace(a, b))
        with pytest.raises(ValueError):
            read_log(log, 1, 80000, 4096, 1, config=request)
