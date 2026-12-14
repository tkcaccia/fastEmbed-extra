#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

int main() {
  int count = 0;
  cudaError_t status = cudaGetDeviceCount(&count);
  if (status != cudaSuccess || count < 1) {
    std::fprintf(stderr, "CUDA device count failed: %s\n",
                 cudaGetErrorString(status));
    return 1;
  }
  std::puts("ordinal,uuid,pci_bus_id,name,total_bytes");
  for (int ordinal = 0; ordinal < count; ++ordinal) {
    cudaDeviceProp props{};
    char bus[32]{};
    status = cudaGetDeviceProperties(&props, ordinal);
    if (status != cudaSuccess) return 2;
    status = cudaDeviceGetPCIBusId(bus, sizeof(bus), ordinal);
    if (status != cudaSuccess) return 3;
    const unsigned char* u =
        reinterpret_cast<const unsigned char*>(props.uuid.bytes);
    std::printf(
        "%d,GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-"
        "%02x%02x%02x%02x%02x%02x,%s,%s,%zu\n",
        ordinal, u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7],
        u[8], u[9], u[10], u[11], u[12], u[13], u[14], u[15],
        bus, props.name, props.totalGlobalMem);
  }
  return 0;
}
