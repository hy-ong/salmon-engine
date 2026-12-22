// Device properties and memory accounting as the driver reports them.
#include "common.cuh"

int main() {
  int d = 0, drv = 0, rt = 0;
  CK(cudaGetDevice(&d));
  CK(cudaDriverGetVersion(&drv));
  CK(cudaRuntimeGetVersion(&rt));
  cudaDeviceProp p;
  CK(cudaGetDeviceProperties(&p, d));
  printf("name %s\ncc %d.%d\ndriver_api %d\nruntime %d\n", p.name, p.major, p.minor, drv, rt);
  printf("sms %d\nl2_bytes %d\npersisting_l2_max %d\n", p.multiProcessorCount,
         p.l2CacheSize, p.persistingL2CacheMaxSize);
  printf("smem_per_sm %zu\nsmem_per_block_optin %zu\nregs_per_sm %d\n",
         p.sharedMemPerMultiprocessor, p.sharedMemPerBlockOptin, p.regsPerMultiprocessor);
  printf("max_threads_per_sm %d\nmax_blocks_per_sm %d\nwarp %d\n",
         p.maxThreadsPerMultiProcessor, p.maxBlocksPerMultiProcessor, p.warpSize);
  printf("mem_bus_width %d\ntotal_global %zu\n", p.memoryBusWidth, p.totalGlobalMem);
  printf("integrated %d\nconcurrent_managed %d\npageable_access %d\n", p.integrated,
         p.concurrentManagedAccess, p.pageableMemoryAccess);
  printf("pageable_uses_host_pt %d\nhost_register %d\ncan_use_host_ptr_for_registered %d\n",
         p.pageableMemoryAccessUsesHostPageTables, p.hostRegisterSupported,
         p.canUseHostPointerForRegisteredMem);
  printf("direct_managed_from_host %d\ncooperative %d\nasync_engines %d\n",
         p.directManagedMemAccessFromHost, p.cooperativeLaunch, p.asyncEngineCount);
  int v = 0;
  cudaDeviceGetAttribute(&v, cudaDevAttrClockRate, d);
  printf("clock_khz_attr %d\n", v);
  cudaDeviceGetAttribute(&v, cudaDevAttrMemoryClockRate, d);
  printf("mem_clock_khz_attr %d\n", v);
  cudaDeviceGetAttribute(&v, cudaDevAttrHostRegisterReadOnlySupported, d);
  printf("host_register_readonly %d\n", v);
  cudaDeviceGetAttribute(&v, cudaDevAttrGPUDirectRDMASupported, d);
  printf("gpudirect_rdma %d\n", v);
  size_t fr = 0, tot = 0;
  CK(cudaMemGetInfo(&fr, &tot));
  printf("cudaMemGetInfo_free %zu\ncudaMemGetInfo_total %zu\n", fr, tot);
  printf("proc_MemAvailable %.0f\n", mem_available_bytes());
  FILE* f = fopen("/proc/meminfo", "r");
  char line[256];
  while (f && fgets(line, sizeof line, f))
    if (!strncmp(line, "MemFree", 7) || !strncmp(line, "Cached", 6)) printf("proc_%s", line);
  if (f) fclose(f);
  return 0;
}
