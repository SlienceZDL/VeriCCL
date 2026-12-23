import hashlib
import json

import pytest

from tools.rank_inplace import audit, metrics, read_log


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


def test_rank_specific_evidence_cannot_be_replaced_by_a_duplicate(tmp_path):
    log = tmp_path / 'measurement.log'
    content = 'a' * 64 + '  test.xml\nNCCL version 2.12.12\n# nThread 1 validation: 1\n'
    for rank in range(2):
        for record in ('Connected 1 MSCCL algorithms', 'MSCCL_XML_FILES set by environment to test.xml',
                       'NCCL_BUFFSIZE set by environment to 4096.', 'NCCL_PROTO set by environment to Simple',
                       'Parsed MSCCL Algorithm test.xml successfully.',
                       f'comm 0x123 rank {rank} nranks 2 cudaDev {rank} busId 9000 - Init COMPLETE'):
            content += f'node:{rank}:42 [{rank}] NCCL INFO {record}\n'
    content += '80000 10000 float none -1 10 8 8 0 20 4 4 0\n# Out of bounds values : 0 OK\n'
    request = dict(sketch=dict(collective=dict(operator='allgather', datatype='float32')),
                   runtime=dict(protocol='Simple', environment={},
                                rank_map=[dict(rank=i, host='node', device=i) for i in range(2)]))
    log.write_text(content)
    assert read_log(log, 2, 80000, 4096, 1, config=request)[1] == [(20., 4.)]
    for a, b in [('node:0:42 [0] NCCL INFO Parsed', 'node:1:42 [1] NCCL INFO Parsed'),
                 ('cudaDev 1', 'cudaDev 0'), ('rank 1', 'rank 0')]:
        log.write_text(content.replace(a, b))
        with pytest.raises(ValueError):
            read_log(log, 2, 80000, 4096, 1, config=request)


def test_complete_audit_matches_the_validated_schedule_and_reports_settings(tmp_path):
    def store(path, value):
        path.write_text(json.dumps(value))

    case = tmp_path / 'candidates' / 'first'
    case.mkdir(parents=True)
    (case / 'schedule.xml').write_bytes(b'test')
    sha = hashlib.sha256(b'test').hexdigest()
    store(case / 'candidate.json', dict(xml_sha256=sha, can_execute=True))
    store(case / 'sidecar.json', dict(program=dict(channels=2, chunks_per_loop=4)))
    store(tmp_path / 'effective-request.json', dict(
        topology=dict(ranks=1),
        sketch=dict(collective=dict(inplace=True, operator='allgather', datatype='float32'),
                    hyperparameters=dict(total_size_bytes=80000)),
        runtime=dict(protocol='Simple', environment=dict(NCCL_BUFFSIZE='4096'))))
    store(tmp_path / 'events.jsonl', dict(kind='initial_ranking', data=dict(
        model_version='test', entries=[dict(xml=sha, time_us=21, unmeasured_modes=0)])))
    log = tmp_path / 'measurement.log'
    log.write_text(sha + '  test.xml\nNCCL version 2.12.12\n# nThread 1 validation: 1\n'
                   'Connected 1 MSCCL algorithms\nMSCCL_XML_FILES set by environment to test.xml\n'
                   'NCCL_BUFFSIZE set by environment to 4096.\nNCCL_PROTO set by environment to Simple\n'
                   'NCCL_ALGO set by environment to MSCCL,RING\nParsed MSCCL Algorithm test.xml successfully.\n'
                   '80000 20000 float none -1 10 8 8 0 20 4 4 0\n# Out of bounds values : 0 OK\n')
    report = audit(tmp_path, [log], 1)
    assert report['algorithm'] == 'MSCCL,RING' and report['summary']['winner'] == sha
    (case / 'schedule.xml').write_bytes(b'changed')
    with pytest.raises(ValueError):
        audit(tmp_path, [log], 1)
