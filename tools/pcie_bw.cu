// PCIe host<->device bandwidth on this box: the ceiling that decides whether experts can be
// streamed from DRAM. Pinned memory, 512 MiB, 10 reps, both directions.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1);} } while (0)

int main() {
  const size_t bytes = 512ull << 20;  // 512 MiB
  void *h = nullptr;
  CK(cudaMallocHost(&h, bytes));
  void *d = nullptr;
  CK(cudaMalloc(&d, bytes));
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));

  for (int rep = 0; rep < 3; ++rep) CK(cudaMemset(d, 0, bytes));

  struct { const char* name; bool h2d; } dirs[] = {{"H2D (host->device, PCIe write)", true},
                                                   {"D2H (device->host, PCIe read)", false}};
  for (auto& dir : dirs) {
    float best_ms = 1e30f, sum_ms = 0.f;
    const int reps = 10;
    for (int i = 0; i < reps; ++i) {
      CK(cudaEventRecord(a));
      if (dir.h2d) CK(cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice));
      else         CK(cudaMemcpy(h, d, bytes, cudaMemcpyDeviceToHost));
      CK(cudaEventRecord(b));
      CK(cudaEventSynchronize(b));
      float ms = 0.f;
      CK(cudaEventElapsedTime(&ms, a, b));
      if (ms < best_ms) best_ms = ms;
      sum_ms += ms;
    }
    double gb = bytes / 1e9;
    printf("%-34s best %6.1f GB/s   mean %6.1f GB/s\n",
           dir.name, gb / (best_ms / 1000.0), gb / ((sum_ms / reps) / 1000.0));
  }

  // Latency of a small pinned transfer: what a per-layer expert fetch pays.
  const size_t small = 16 << 10;  // 16 KiB
  float tot = 0.f;
  const int n = 2000;
  CK(cudaEventRecord(a));
  for (int i = 0; i < n; ++i) CK(cudaMemcpy(d, h, small, cudaMemcpyHostToDevice));
  CK(cudaEventRecord(b));
  CK(cudaEventSynchronize(b));
  CK(cudaEventElapsedTime(&tot, a, b));
  printf("16 KiB H2D round trip: %.2f us/transfer\n", (tot / n) * 1000.0);

  cudaFreeHost(h);
  CK(cudaFree(d));
  return 0;
}