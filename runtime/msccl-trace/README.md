# MSCCL measurement and trace runtime

The runtime uses the repository's pinned source and twelve patches. In order, the patches provide step-level tracing, host/device step consistency, lightweight measurement, single-invocation trace control, explicit versions, preparation-time admission, dispatch for six collectives, bounded abort, repeated trace cycles, cached occupancy checks, device-first polling and bounded interpreter polling. For regular builds, use `runtime/build_runtime.py` as described in the root README. Source files, patches, and final files are all checked by hash.

To reproduce the build from upstream source, run the following commands from the project root, using the CUDA path and GPU architecture for your environment:

<!-- vericcl-msccl-strategy: strategy-a -->
```bash
export VERICCL_ROOT="$(pwd -P)"
export MSCCL_SRC="${TMPDIR:-$VERICCL_ROOT/examples/runtime-build/output}/vericcl-msccl-base"
git clone https://github.com/microsoft/msccl.git "$MSCCL_SRC"
git -C "$MSCCL_SRC" checkout --detach b23e9cd5dd63f82ee1c5aae7e0a2042079be903a
python3 "$VERICCL_ROOT/runtime/msccl-trace/tools/verify_patch.py" --source-root "$MSCCL_SRC" --base-tree
cp "$VERICCL_ROOT/runtime/msccl-trace/include/vericcl_trace_format.h" "$MSCCL_SRC/src/include/"
cp "$VERICCL_ROOT/runtime/include/vericcl_probe.h" "$MSCCL_SRC/src/include/"
cp "$VERICCL_ROOT/runtime/include/vericcl_plan.h" "$MSCCL_SRC/src/include/"
for VERICCL_PATCH in "$VERICCL_ROOT"/runtime/msccl-trace/patches/*.patch; do
  patch --directory="$MSCCL_SRC" --strip=1 --input="$VERICCL_PATCH"
done
make -C "$MSCCL_SRC" -j8 CUDA_HOME=/usr/local/cuda-12.8 \
  NVCC_GENCODE="-gencode=arch=compute_70,code=sm_70" src.build
```

## Capture one complete invocation

Lightweight cost measurement and detailed tracing use different modes. Detailed tracing is disabled by default and remains disabled for formal paired performance measurements.

Set the following before creating the communicator:

- `VERICCL_TRACE_ENABLE=1`: allocate trace buffers. Tracing is disabled when omitted or set to `0`.
- `VERICCL_TRACE_RECORDS`: record capacity per rank. Each record is 64 bytes, and the file header is 40 bytes. Estimate capacity from the XML steps that the rank executes; NOPs do not produce records.
- `VERICCL_TRACE_FILE_PREFIX`: full output path prefix. Rank `r` writes to `<prefix>.rank-<r>.bin`.
- `VERICCL_EXPECTED_MSCCL_CHUNKSTEPS=4` and `VERICCL_EXPECTED_MSCCL_SLICESTEPS=4`: check the fixed step configuration when creating the communicator.

The caller includes `runtime/include/vericcl_trace_control.h`, keeps the communicator's CUDA device current, and avoids concurrent work submission. Use this sequence:

1. After creating the communicator, call `vericclTracePause(comm)`, then run warmup.
2. Collect clock reference samples before the target invocation, then call `vericclTraceReset(comm, expected_records)`. This waits for GPU completion, checks capacity, and clears the count and overflow flag.
3. Execute the target collective once and wait for completion.
4. Call `vericclTraceFinish(comm)` to save records and disable further recording, then collect clock reference samples after the target invocation.
5. Check data correctness, GPU completion, and cleanup receipts for every rank before parsing the files. The raw `iteration` field stores MSCCL's `workIndex` to identify the captured invocation.

`runtime/probes/main.cu --capture-trace 1 --timed 1` implements this sequence for development checks of the standalone link measurement program. It also saves the device's full invocation time measured by CUDA events. This time includes tracing overhead; performance acceptance checks use a separate run with tracing disabled. Repeated diagnostic capture in the legacy `runner.py` remains for compatibility. The v5 single-invocation interface is `capture_once`.

Overflow or missing steps fail the completeness check. The parser retains other individually verifiable records and marks missing locations, so these fragments can support local analysis. Bottleneck conclusions for a complete schedule use records with full coverage and determinable causal relationships.

## Clocks and total completion time

The v5 single-invocation capture uses the nanosecond `globaltimer` on SM 7.0 and newer devices. The capture program reads GPU time before and after the target invocation, then maps it to rank 0's monotonic clock using host time intervals and MPI round-trip measurements. This measures clock relationships while leaving system clocks unchanged.

The parser requires reference samples to bracket the target invocation and retains mapping errors. Step durations within a device are computed directly from that device's time differences. Cross-device order is determined when error intervals do not overlap; otherwise, it is marked uncertain. The first and last steps of a complete trace define a global time interval with error bounds. Each rank's CUDA event time is recorded separately to preserve the meaning of both measurements.

`runtime/msccl-trace/tools/vericcl_clock_sync.cu` is an earlier standalone reference tool. v5 uses the before-and-after reference measurements in `runtime/probes/clock_reference.cuh`, avoiding direct extrapolation from an older sample set outside the target interval.

## Interpreter progress and abort

Patch 0011 made the device progress word the first read of a dependency wait.
Patch 0012 removes the unconditional mapped-host read after a dependency
and amortizes the transfer-entry check. The final interpreter has these rules.

- Check the mapped host flag on the first transfer and every 32 transfers
  thereafter, across chunk passes. The count is per thread block.
- Each dependent lane requires both a sufficient progress value and the
  current work index. It polls for abort every 256 failed device reads.
- Every participating thread joins one block reduction at the end of the
  wait, even when its dependency was ready immediately. If any waiting
  lane saw abort the entire block exits. The reduction also synchronizes
  the successful path. The transfer primitives keep their own abort polls.
- These limits count transfers and failed reads. They give no wall-time
  bound. A signal may race with additional operations. Discard all output
  of an aborted invocation. Signal with `vericclNcclAbortSignal`, confirm
  stream completion, then call `ncclCommAbort`. Keep the external timeout
  and worker cleanup policy for transport or GPU failure.

The XML, dependency publication and fences, Simple step constants (4/4),
resident-block admission, probe ABI and trace format are unchanged. Keep
both libraries in separate directories. Calibrate and verify under the same
runtime and transport settings that will execute the schedule.

### GPU regression

Use one idle device and the output directory of `runtime/build_runtime.py`.
Set `OUT` and `CUDA_HOME` to absolute paths and run from the repository root.
The test creates disposable XMLs and a trace. It deliberately blocks one
dependency lane on a cycle. Always run it in a fresh directory with a timeout.

```bash
set -eu
: "${OUT:?set OUT}" "${CUDA_HOME:?set CUDA_HOME}"
ROOT="$(pwd -P)"
(
  cd "$(mktemp -d)"
  g++ -std=c++17 -O2 -I"$CUDA_HOME/include" -I"$OUT/build/include" \
    -I"$ROOT/runtime/include" -I"$ROOT/runtime/msccl-trace/include" \
    "$ROOT/tests/native/test_msccl_wait.cc" -L"$OUT/build/lib" -L"$CUDA_HOME/lib64" \
    -Wl,-rpath,"$OUT/build/lib:$CUDA_HOME/lib64" -lnccl -lcudart -o wait-test
  LD_LIBRARY_PATH="$OUT/build/lib:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    NCCL_ALGO=MSCCL,RING NCCL_PROTO=Simple timeout -k 4s 25s ./wait-test
)
```

Expect 68 valid counters and 68 unique, ordered trace records, correct
outputs across repeated work indices, a blocked stream that finishes after
signaling, and rejection of an oversize plan before launch. The last check
is skipped when the hardware limit covers every representable plan.

### Compare in-place throughput

Use a quiescent allocation and a validated Simple in-place AllGather or
AllReduce XML. Set `OLD` and `NEW` to directories containing `libnccl.so.2`,
`XML` to the schedule, `PERF` to the corresponding MPI nccl-tests executable
and `HOSTS` to an Open MPI host list with one slot per visible GPU. Use
identical absolute paths on all ranks including this Python script. Set
fabric and GPU visibility options for the allocation with the launcher's
environment export flags. The launcher is the last argument. The tool
supplies the rank count from the XML.

```bash
python3 runtime/compare_msccl.py \
  --reference "$OLD" --candidate "$NEW" --xml "$XML" --binary "$PERF" \
  --output "$PWD/paired-run" --buffer-mib 16 --min-mib 4 --max-mib 2048 \
  --factor 2 --warmup 10 --timed 20 --repeats 3 \
  --launcher mpirun --bind-to none -H "$HOSTS"
```

- The default checks both placements with `-c 1` throughout. Add
  `--report-timing` **before** `--launcher` for a separate `-c 1` validation
  of every size and mode followed by independent `-c 0` timing. Round zero
  is excluded from summaries. Use a size range covered by the XML,
  including its exclusive upper bound rule.
- Each rank verifies the SHA-256 digests of the library, executable and
  XML, then checks dynamic linkage. Runs require successful parsing and
  connection, complete rows, no NCCL warnings and zero reported errors.
  Parsing and connection alone cannot prove dispatch on every call.
  Use a separate detailed trace run to audit the actual steps.
- For mixed NVLink and PCIe systems, optionally add `--add-nvl`. This
  tests `NCCL_P2P_LEVEL=NVL` for **both** builds alongside the inherited
  route. Confirm the resulting paths in a diagnostic run. Do not assume
  a transport policy benefits every topology.
- A fresh output directory contains `runs.csv` and `comparison.md`. Peak
  and median in-place algbw use independent, alternating MPI launches.
  A switch needs a median gain greater than `--margin-pct` (default 3)
  and wins in more than half the paired rounds. The candidate must clear
  both tests against the original control and its same-route control.
  This is a conservative deployment rule, not a confidence interval.
  An incomplete run has no recommendation. Confirm cleanup across hosts
  after any interrupted launch. No library, XML or machine setting is
  replaced by this tool.
