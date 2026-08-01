#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <dlfcn.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <unistd.h>

namespace {

using CuCtxGetCurrent = CUresult (*)(CUcontext*);

void set_error(char* error, size_t error_len, const char* message) {
  if (error == nullptr || error_len == 0) {
    return;
  }
  std::snprintf(error, error_len, "%s", message == nullptr ? "unknown error" : message);
}

void clear_outputs(unsigned long long* context_handle, int* actual_sm, int* device,
                   int* pid, int* tid, char* error, size_t error_len) {
  if (context_handle != nullptr) {
    *context_handle = 0;
  }
  if (actual_sm != nullptr) {
    *actual_sm = -1;
  }
  if (device != nullptr) {
    *device = -1;
  }
  if (pid != nullptr) {
    *pid = static_cast<int>(::getpid());
  }
  if (tid != nullptr) {
    *tid = static_cast<int>(::syscall(SYS_gettid));
  }
  if (error != nullptr && error_len > 0) {
    error[0] = '\0';
  }
}

}  // namespace

extern "C" int costm_context_checkpoint(
    unsigned long long* context_handle, int* actual_sm, int* device, int* pid,
    int* tid, char* error, size_t error_len) {
  clear_outputs(context_handle, actual_sm, device, pid, tid, error, error_len);
  if (context_handle == nullptr || actual_sm == nullptr || device == nullptr ||
      pid == nullptr || tid == nullptr) {
    set_error(error, error_len, "context checkpoint output pointer is null");
    return 1;
  }

  void* driver = ::dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  if (driver == nullptr) {
    set_error(error, error_len, ::dlerror());
    return 2;
  }

  ::dlerror();
  auto get_current = reinterpret_cast<CuCtxGetCurrent>(
      ::dlsym(driver, "cuCtxGetCurrent"));
  const char* symbol_error = ::dlerror();
  if (symbol_error != nullptr || get_current == nullptr) {
    set_error(error, error_len,
              symbol_error == nullptr ? "cuCtxGetCurrent is unavailable" : symbol_error);
    ::dlclose(driver);
    return 3;
  }

  CUcontext current = nullptr;
  const CUresult driver_status = get_current(&current);
  if (driver_status != CUDA_SUCCESS) {
    char message[128];
    std::snprintf(message, sizeof(message), "cuCtxGetCurrent failed: %d",
                  static_cast<int>(driver_status));
    set_error(error, error_len, message);
    ::dlclose(driver);
    return 4;
  }
  if (current == nullptr) {
    set_error(error, error_len, "no current CUDA context");
    ::dlclose(driver);
    return 5;
  }

  int current_device = -1;
  cudaError_t runtime_status = ::cudaGetDevice(&current_device);
  if (runtime_status != cudaSuccess) {
    set_error(error, error_len, ::cudaGetErrorString(runtime_status));
    ::dlclose(driver);
    return 6;
  }

  int multiprocessors = -1;
  runtime_status = ::cudaDeviceGetAttribute(
      &multiprocessors, cudaDevAttrMultiProcessorCount, current_device);
  if (runtime_status != cudaSuccess) {
    set_error(error, error_len, ::cudaGetErrorString(runtime_status));
    ::dlclose(driver);
    return 7;
  }

  *context_handle =
      static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(current));
  *actual_sm = multiprocessors;
  *device = current_device;
  ::dlclose(driver);
  return 0;
}
