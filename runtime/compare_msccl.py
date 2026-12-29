"""Paired, per-size nccl-tests comparison for two VeriCCL MSCCL builds.

The same script must be visible at the same absolute path on all MPI hosts.
Uses only the Python standard library. No global settings or deployment changes.
"""
import argparse
import csv
import hashlib
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import xml.etree.ElementTree as ET


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def worker(args):
    """Verify every rank before replacing the wrapper with nccl-tests."""
    lib, xml, binary, buff, route, expected, *bench = args
    env = os.environ.copy()
    paths = [lib, env.get("LD_LIBRARY_PATH", "")]
    env["LD_LIBRARY_PATH"] = ":".join(p for p in paths if p)
    env.update(MSCCL_XML_FILES=xml, NCCL_BUFFSIZE=buff, NCCL_PROTO="Simple",
               NCCL_ALGO="MSCCL,RING", NCCL_DEBUG="INFO", NCCL_DEBUG_SUBSYS="INIT,ENV,NET",
               VERICCL_TRACE_ENABLE="0", VERICCL_EXPECTED_MSCCL_CHUNKSTEPS="4",
               VERICCL_EXPECTED_MSCCL_SLICESTEPS="4")
    env.pop("NCCL_DEBUG_FILE", None)
    env.pop("MSCCL_CONFIG", None)
    if "libnccl" in env.get("LD_PRELOAD", ""):
        raise RuntimeError("remove preloaded NCCL before comparing libraries")
    if route == "NVL":
        env["NCCL_P2P_LEVEL"] = route
    files = (Path(lib) / "libnccl.so.2", xml, binary)
    if ",".join(map(sha, files)) != expected:
        raise RuntimeError("rank has different library, XML or nccl-tests binary")
    links = subprocess.check_output(["ldd", binary], env=env, text=True)
    found = re.findall(r"^\s*libnccl\.so\.2 => (\S+)", links, re.M)
    if len(found) != 1 or not files[0].samefile(found[0]) or "not found" in links:
        raise RuntimeError("unexpected dynamic link selection or missing dependency")
    os.execve(binary, [binary, *bench], env)


def parse(text, xml, sizes, check):
    if ("NCCL WARN" in text or "Connected 1 MSCCL algorithms" not in text
            or f"Parsed MSCCL Algorithm {xml} successfully." not in text
            or not re.search(r"Out of bounds values\s*:\s*0 OK", text)):
        raise ValueError("missing XML/connection/completion evidence or NCCL warning")
    rows = {}
    for line in text.splitlines():
        if not re.match(r"^\s*\d+\s+\d+\s+float\s+", line):
            continue
        fields = line.split()
        if len(fields) != 13 or int(fields[0]) in rows:
            raise ValueError("malformed or duplicated nccl-tests result")
        if check and (fields[8] != "0" or fields[12] != "0"):
            raise ValueError("element mismatch")
        # time, algbw and busbw occupy distinct columns for each placement.
        values = [float(fields[i]) for i in (5, 6, 9, 10)]
        if not all(math.isfinite(x) and x > 0 for x in values):
            raise ValueError("nonpositive or nonfinite performance")
        rows[int(fields[0])] = values
    if set(rows) != set(sizes):
        raise ValueError("unexpected or missing message size")
    return rows


def recommend(samples, margin):
    """Guard both the original control and the same-route reference."""
    med = {key: statistics.median(values) for key, values in samples.items()}
    control = samples["reference/inherit"]
    def beats(values, key, baseline):
        wins = sum(x > y for x, y in zip(values, samples[baseline]))
        return wins * 2 > len(values) and med[key] > med[baseline] * (1 + margin/100)

    eligible = ["reference/inherit"]
    for key, values in samples.items():
        if len(values) != len(control) or len(values) < 3:
            raise ValueError("incomplete comparison")
        same_route = key.replace("candidate/", "reference/")
        if beats(values, key, "reference/inherit") and (
                same_route == key or beats(values, key, same_route)):
            eligible.append(key)
    return max(eligible, key=med.get), med


def launch(command, timeout):
    """Give the MPI launcher a chance to clean up its ranks on failure."""
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace", start_new_session=True) as proc:
        try:
            output, _ = proc.communicate(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(proc.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    proc.communicate(timeout=10)
                    break
                except subprocess.TimeoutExpired:
                    continue
            raise
        return subprocess.CompletedProcess(command, proc.returncode, output)


def cases(opts):
    root = ET.parse(opts.xml).getroot()
    op = {"allgather": "all_gather_perf", "allreduce": "all_reduce_perf"}[root.attrib["coll"]]
    ranks = int(root.attrib["ngpus"])
    chunks = int(root.attrib["nchunksperloop"])
    if (root.get("inplace") != "1" or root.get("proto", "").lower() != "simple"
            or ranks < 2 or chunks <= 0 or Path(opts.binary).name != op):
        raise ValueError("need an in-place Simple AG/AR plan and matching benchmark")
    if opts.min_mib < 1 or opts.factor < 2 or opts.max_mib < opts.min_mib:
        raise ValueError("invalid size range")
    sizes = []
    size = opts.min_mib << 20
    while size <= opts.max_mib << 20:
        # graph/topo.cc defaults to an exclusive 128 MiB upper bound.
        if not int(root.get("minBytes", 0)) <= size < int(root.get("maxBytes", 1 << 27)):
            raise ValueError(f"{size} outside XML bounds")
        if size % (4*chunks) or (op == "all_gather_perf" and size % (4*ranks)):
            raise ValueError("float elements must divide evenly into ranks/chunks")
        sizes.append(size)
        size *= opts.factor
    if sizes[-1] != opts.max_mib << 20:
        raise ValueError("requested end size is not reached by the factor")
    return ranks, sizes


def main(argv):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "candidate", "xml", "binary", "output"):
        p.add_argument("--" + key, required=True, type=os.path.abspath)
    for key, default in (("min-mib", 4), ("max-mib", 2048), ("factor", 2),
                         ("warmup", 10), ("timed", 20), ("repeats", 3), ("timeout", 1800)):
        p.add_argument("--" + key, type=int, default=default)
    p.add_argument("--buffer-mib", required=True, type=int)
    p.add_argument("--margin-pct", type=float, default=3)
    p.add_argument("--add-nvl", action="store_true",
                   help="also test NVLink-only P2P for both libraries")
    p.add_argument("--report-timing", action="store_true",
                   help="add separate -c 0 timing after mandatory -c 1 validation")
    p.add_argument("--launcher", nargs=argparse.REMAINDER, required=True,
                   help="last option, e.g. mpirun -H hostA:8,hostB:8 (rank count added here)")
    o = p.parse_args(argv)
    if (not o.launcher or o.repeats < 3 or min(o.timed, o.timeout, o.buffer_mib) < 1
            or o.warmup < 0 or not 0 <= o.margin_pct < 100):
        p.error("invalid comparison settings")
    if any(":" in x for x in (o.xml, o.candidate, o.reference)):
        p.error("ambiguous library path or multi-XML list")
    ranks, sizes = cases(o)
    xml_sha, test_sha = sha(o.xml), sha(o.binary)
    libs = {"reference": o.reference, "candidate": o.candidate}
    hashes = {label: sha(Path(lib) / "libnccl.so.2") for label, lib in libs.items()}
    if hashes["reference"] == hashes["candidate"]:
        p.error("reference and candidate are identical")
    routes = ["inherit", "NVL"] if o.add_nvl else ["inherit"]
    modes = [name + "/" + r for r in routes for name in libs]
    data = {size: {m: [] for m in modes} for size in sizes}
    out = Path(o.output)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "runs.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["round", "order", "mode", "lib_sha256", "xml_sha256", "test_sha256",
                         "ranks", "buffer_bytes", "size_bytes", "check", "warmup", "timed",
                         "oop_us", "oop_algbw", "ip_us", "ip_algbw"])
        # An independent correctness pass precedes timing with checking disabled.
        passes = ([0] if o.report_timing else []) + list(range(1, o.repeats+1))
        for rep in passes:
            check = int(not o.report_timing or rep == 0)
            w, n = (1, 1) if rep == 0 else (o.warmup, o.timed)
            for order, mode in enumerate(modes if rep % 2 else reversed(modes), 1):
                label, route = mode.split("/")
                digest = ",".join([hashes[label], xml_sha, test_sha])
                command = [*o.launcher, "-np", str(ranks), "python3", str(Path(__file__).resolve()),
                           "--worker", libs[label], o.xml, o.binary, str(o.buffer_mib << 20),
                           route, digest, "-g", "1", "-d", "float", "-b", str(sizes[0]),
                           "-e", str(sizes[-1]), "-f", str(o.factor), "-w", str(w),
                           "-n", str(n), "-c", str(check)]
                if Path(o.binary).name == "all_reduce_perf":
                    command.extend(["-o", "sum"])
                print(f"Round {rep}   {mode}   -c {check}", flush=True)
                proc = launch(command, o.timeout)
                try:
                    if proc.returncode:
                        raise RuntimeError(f"MPI exit {proc.returncode}")
                    rows = parse(proc.stdout, o.xml, sizes, check)
                except (RuntimeError, ValueError):
                    print(proc.stdout[-3000:], file=sys.stderr)
                    raise
                for size in sizes:
                    writer.writerow([rep, order, mode, hashes[label], xml_sha, test_sha, ranks,
                                     o.buffer_mib << 20, size, check, w, n, *rows[size]])
                    if rep:
                        data[size][mode].append(rows[size][-1])
                f.flush()
    summary = [f"# {Path(o.xml).name}", "",
               f"{ranks} ranks, {o.buffer_mib} MiB buffer, {o.repeats} paired rounds. "
               f"Timing uses -c {int(not o.report_timing)}. All modes require -c 1 validation. "
               f"Switch only above {o.margin_pct:g}% median gain with a majority of paired wins "
               "over reference/inherit. The candidate must also beat the same-route reference "
               "by both criteria.", "", "## Median in-place algbw (GB/s)", "",
               "| MiB | " + " | ".join(modes) + " | Recommended |",
               "|---:" + "|---:" * len(modes) + "|---|"]
    for size in sizes:
        best, med = recommend(data[size], o.margin_pct)
        summary.append(f"| {size >> 20} | " + " | ".join(f"{med[m]:.2f}" for m in modes)
                       + f" | {best} |")
    summary += ["", "## Peak in-place algbw (GB/s)", "",
                "| MiB | " + " | ".join(modes) + " |", "|---:" + "|---:" * len(modes) + "|"]
    for size in sizes:
        summary.append(f"| {size >> 20} | " + " | ".join(
            f"{max(data[size][m]):.2f}" for m in modes) + " |")
    report = "\n".join(summary) + "\n"
    (out / "comparison.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(sys.argv[2:])
    else:
        main(sys.argv[1:])
