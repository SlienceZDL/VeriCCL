// Standalone GPU regression for the patched runtime. Run under an external
// timeout in an empty working directory. The second test deliberately stalls
// two blocks on a cycle and must never be run as an ordinary benchmark.
#include <cuda_runtime.h>
#include <nccl.h>
#include "vericcl_plan.h"
#include "vericcl_probe.h"
#include "vericcl_trace_control.h"
#include "vericcl_trace_format.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <thread>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)
#define CUDA(x) CHECK((x) == cudaSuccess)
#define NCCL(x) CHECK((x) == ncclSuccess)

namespace {
constexpr int steps = 66;
constexpr int count = 4 * 1024;
constexpr int bytes = count * sizeof(int);
constexpr int records = steps + 2;

// Two publishers feed one consumer. A nop and the next copy represent a
// single transfer with two dependencies. Only the second lane can stall.
void writePlan(bool cycle) {
  std::ofstream xml("wait.xml");
  xml << "<algo name=\"wait\" proto=\"Simple\" nchannels=\"1\" nchunksperloop=\"4\" "
         "ngpus=\"1\" coll=\"custom\" inplace=\"0\" minBytes=\"0\" maxBytes=\"4194304\">\n"
         "<gpu id=\"0\" i_chunks=\"4\" o_chunks=\"4\" s_chunks=\"0\">\n";
  auto step = [&](int i, const char* kind, char from, int src, int dst,
                  int dep, int goal, int publish) {
    xml << "<step s=\"" << i << "\" type=\"" << kind << "\" srcbuf=\"" << from
        << "\" srcoff=\"" << src << "\" dstbuf=\"o\" dstoff=\"" << dst
        << "\" cnt=\"1\" depid=\"" << dep << "\" deps=\"" << goal
        << "\" hasdep=\"" << publish << "\"/>\n";
  };
  for (int tb = 0; tb < 3; ++tb) {
    xml << "<tb id=\"" << tb << "\" send=\"-1\" recv=\"-1\" chan=\"0\">\n";
    if (tb < 2) {
      bool block = cycle && tb == 1;
      step(0, "cpy", 'i', tb, tb, block ? 2 : -1, block ? 1 : -1, 1);
    } else {
      step(0, "nop", 'o', 0, 2, 0, 0, 0);
      step(1, "cpy", 'o', 0, 2, 1, 0, cycle);
      for (int i = 2; i <= steps; ++i) step(i, "cpy", 'o', 1, 3, -1, -1, 0);
    }
    xml << "</tb>\n";
  }
  xml << "</gpu>\n</algo>\n";
  xml.close();
  CHECK(xml.good());
}

int run(bool cycle) {
  writePlan(cycle);
  ncclUniqueId uid;
  NCCL(ncclGetUniqueId(&uid));
  ncclComm_t comm;
  VericclNcclPlanOptions options{sizeof(options), VERICCL_NCCL_PLAN_ABI, "wait.xml",
                                 cycle ? 0u : unsigned(records), "wait"};
  NCCL(vericclNcclCommInitRank(&comm, 1, uid, 0, &options));
  int limit = 0;
  NCCL(vericclNcclPlanAdmission(comm, bytes, ncclInt32, ncclSum, &limit));
  CHECK(limit >= 3);
  cudaStream_t stream;
  CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  int *in, *out;
  CUDA(cudaMalloc(&in, bytes));
  CUDA(cudaMalloc(&out, bytes));
  std::vector<int> input(count), result(count);
  for (int i = 0; i < count; ++i) input[i] = i + 1;
  CUDA(cudaMemcpy(in, input.data(), bytes, cudaMemcpyHostToDevice));
  auto launch = [&]() {
    CUDA(cudaMemsetAsync(out, 0, bytes, stream));
    NCCL(ncclCustomCollective(in, out, count, ncclInt32, ncclSum, 0, comm, stream));
  };
  auto verify = [&]() {
    CUDA(cudaStreamSynchronize(stream));
    CUDA(cudaMemcpy(result.data(), out, bytes, cudaMemcpyDeviceToHost));
    for (int i = 0; i < count; ++i) CHECK(result[i] == input[i % (count/2)]);
  };
  if (cycle) {
    launch();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    CHECK(cudaStreamQuery(stream) == cudaErrorNotReady);
    auto start = std::chrono::steady_clock::now();
    NCCL(vericclNcclAbortSignal(comm));
    CUDA(cudaStreamSynchronize(stream));
    auto us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - start).count();
    CUDA(cudaMemcpy(result.data(), out, bytes, cudaMemcpyDeviceToHost));
    for (int i = 0; i < count; ++i) CHECK(result[i] == (i < count/4 ? input[i] : 0));
    NCCL(ncclCommAbort(comm));
    std::printf("PASS cycle, only publisher 0 completed, signal to sync %lld us\n", (long long)us);
  } else {
    NCCL(vericclTracePause(comm));
    for (int i = 0; i < 8; ++i) { launch(); verify(); }
    VericclProbeCounter* table;
    std::vector<VericclProbeCounter> counters(3 * 256);
    const size_t length = counters.size() * sizeof(*table);
    CUDA(cudaMalloc(&table, length));
    CUDA(cudaMemset(table, 0, length));
    NCCL(vericclProbeAttach(comm, table, counters.size()));
    launch(); verify();
    NCCL(vericclProbeAttach(comm, nullptr, 0));
    CUDA(cudaMemcpy(counters.data(), table, length, cudaMemcpyDeviceToHost));
    CUDA(cudaFree(table));
    for (size_t i = 0; i < counters.size(); ++i) {
      const bool used = i == 0 || i == 256 || (i >= 512 && i < 512 + steps);
      CHECK(counters[i].samples == unsigned(used) && counters[i].invalid_samples == 0);
    }
    NCCL(vericclTraceReset(comm, records));
    launch(); verify();
    NCCL(vericclTraceFinish(comm));
    launch(); verify();
    NCCL(ncclCommDestroy(comm));
    std::ifstream trace("wait.rank-0.bin", std::ios::binary);
    VericclRawTraceHeader h{};
    CHECK(trace.read(reinterpret_cast<char*>(&h), sizeof(h)));
    CHECK(h.magic == VERICCL_TRACE_MAGIC && h.version == VERICCL_TRACE_VERSION);
    CHECK(h.record_size == sizeof(VericclRawStepTraceRecord) && h.count == records && !h.overflow);
    std::set<unsigned> seen;
    for (int i = 0; i < records; ++i) {
      VericclRawStepTraceRecord r{};
      CHECK(trace.read(reinterpret_cast<char*>(&r), sizeof(r)));
      CHECK(r.rank == 0 && r.tb_id < 3 && r.step_index < (r.tb_id == 2 ? steps : 1));
      CHECK(seen.insert(r.tb_id*256u + r.step_index).second);
      CHECK(r.tb_reach && r.tb_reach <= r.dependency_done &&
            r.dependency_done <= r.transfer_start && r.transfer_start <= r.transfer_end);
    }
    CHECK(trace.peek() == EOF);
    std::printf("PASS copy, multiple work indices, %d counters and %d trace records, resident limit %d\n",
                records, records, limit);
  }
  CUDA(cudaFree(in));
  CUDA(cudaFree(out));
  CUDA(cudaStreamDestroy(stream));
  return limit;
}

// Use the limit reported for this device/kernel, without launching the
// inadmissible grid. The vendored parser can represent at most 216 TBs.
void testAdmission(int limit) {
  if (limit >= 216) {
    std::puts("SKIP oversize test: resident capacity covers the parser range");
    return;
  }
  int blocks = limit + 1;
  std::ofstream xml("capacity.xml");
  xml << "<algo name=\"capacity\" proto=\"Simple\" nchannels=\"1\" nchunksperloop=\""
      << blocks << "\" ngpus=\"1\" coll=\"custom\" inplace=\"0\" minBytes=\"0\" maxBytes=\"4194304\">\n"
      << "<gpu id=\"0\" i_chunks=\"" << blocks << "\" o_chunks=\"" << blocks << "\" s_chunks=\"0\">\n";
  for (int i = 0; i < blocks; ++i) {
    xml << "<tb id=\"" << i << "\" send=\"-1\" recv=\"-1\" chan=\"0\">\n"
        << "<step s=\"0\" type=\"cpy\" srcbuf=\"i\" srcoff=\"" << i
        << "\" dstbuf=\"o\" dstoff=\"" << i << "\" cnt=\"1\" depid=\"-1\" deps=\"-1\" hasdep=\"0\"/>\n"
        << "</tb>\n";
  }
  xml << "</gpu>\n</algo>\n";
  xml.close();
  CHECK(xml.good());
  VericclNcclPlanOptions options{sizeof(options), VERICCL_NCCL_PLAN_ABI, "capacity.xml", 0, nullptr};
  ncclUniqueId uid;
  NCCL(ncclGetUniqueId(&uid));
  ncclComm_t comm;
  NCCL(vericclNcclCommInitRank(&comm, 1, uid, 0, &options));
  int observed = 0;
  CHECK(vericclNcclPlanAdmission(comm, blocks*4096, ncclInt32, ncclSum, &observed) == ncclInvalidUsage);
  CHECK(observed == limit);
  NCCL(ncclCommDestroy(comm));
  std::printf("PASS %d TBs rejected before launch (limit %d)\n", blocks, limit);
}
}  // namespace

int main() {
  CUDA(cudaSetDevice(0));
  int limit = run(false);
  CHECK(run(true) == limit);
  testAdmission(limit);
}
