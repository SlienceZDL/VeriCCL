from types import SimpleNamespace

import pytest

from runtime.compare_msccl import cases, parse, recommend


XML = "/tmp/schedule.xml"
LOG = f"""NCCL INFO Parsed MSCCL Algorithm {XML} successfully.
NCCL INFO Connected 1 MSCCL algorithms
 4194304 1048576 float sum -1 1234 3.40 6.37 0 432.1 9.71 18.20 0
# Out of bounds values : 0 OK
"""


def test_distinguish_alg_bw_from_bus_and_out_of_place():
    assert parse(LOG, XML, [4194304], 1)[4194304] == [1234.0, 3.4, 432.1, 9.71]
    unchecked = LOG.replace("18.20 0", "18.20 N/A")
    assert parse(unchecked, XML, [4194304], 0)[4194304][-1] == 9.71
    with pytest.raises(ValueError):
        parse(unchecked, XML, [4194304], 1)


@pytest.mark.parametrize("text", [
    LOG + LOG, LOG + "NCCL WARN failure", LOG.replace(XML, "/other"),
    LOG.replace("Connected 1", "Connected 0"), LOG.replace("9.71", "NaN"),
    LOG.replace("6.37 0", "6.37 1"), LOG.replace("18.20 0", "18.20 2"),
    LOG.replace("0 OK", "0 FAILED"), LOG.replace("4194304", "123"),
])
def test_fail_closed_on_invalid_comparison(text):
    with pytest.raises(ValueError):
        parse(text, XML, [4194304], 1)


def test_select_per_size_only_after_consistent_gain():
    cases = {"reference/inherit": [10, 12, 14], "candidate/inherit": [9, 16, 13]}
    # A higher median, but only one win across three paired rounds.
    assert recommend(cases, 3)[0] == "reference/inherit"
    cases["reference/NVL"] = [10.1, 12.1, 14.1]
    assert recommend(cases, 3)[0] == "reference/inherit"
    cases["candidate/NVL"] = [14, 13.5, 10]
    assert recommend(cases, 3)[0] == "candidate/NVL"
    cases["candidate/NVL"].pop()
    with pytest.raises(ValueError):
        recommend(cases, 3)


def test_header_and_scan_must_match(tmp_path):
    xml = tmp_path / "schedule.xml"
    xml.write_text('<algo ngpus="16" nchunksperloop="64" proto="Simple" '
                   'coll="allgather" inplace="1" minBytes="4194304" maxBytes="33554432"/>')
    opts = SimpleNamespace(xml=xml, binary="all_gather_perf", min_mib=4, max_mib=16, factor=4)
    assert cases(opts) == (16, [4 << 20, 16 << 20])
    opts.max_mib = 32
    opts.factor = 2
    with pytest.raises(ValueError, match="outside"):
        cases(opts)
    opts.max_mib = 16
    opts.binary = "all_reduce_perf"
    with pytest.raises(ValueError, match="matching"):
        cases(opts)


def test_p2p_path_improvement_is_not_a_library_win():
    modes = {"reference/inherit": [5, 6, 7], "candidate/inherit": [5, 5, 5],
             "reference/NVL": [10, 11, 12], "candidate/NVL": [10, 11.1, 12.1]}
    assert recommend(modes, 3)[0] == "reference/NVL"
    modes["candidate/NVL"] = [11, 12, 13]
    assert recommend(modes, 3)[0] == "candidate/NVL"


def test_omitted_upper_bound_matches_runtime(tmp_path):
    xml = tmp_path / "schedule.xml"
    xml.write_text('<algo ngpus="16" nchunksperloop="64" proto="Simple" '
                   'coll="allreduce" inplace="1"/>')
    opts = SimpleNamespace(xml=xml, binary="all_reduce_perf", min_mib=64, max_mib=128, factor=2)
    with pytest.raises(ValueError, match="outside"):
        cases(opts)


def test_launcher_keeps_output_and_times_out():
    import subprocess
    import sys
    from runtime.compare_msccl import launch

    proc = launch([sys.executable, "-c", "print(78)"], 5)
    assert proc.returncode == 0 and proc.stdout.strip() == "78"
    with pytest.raises(subprocess.TimeoutExpired):
        launch([sys.executable, "-c", "import time; time.sleep(20)"], 0.1)
