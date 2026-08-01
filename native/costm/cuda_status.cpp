#include "cuda_status.h"

namespace costm::native {
namespace {

std::string Message(CUresult status, const std::string& operation) {
  const char* name = nullptr;
  const char* detail = nullptr;
  cuGetErrorName(status, &name);
  cuGetErrorString(status, &detail);
  return operation + " failed: " + (name == nullptr ? "CUDA_ERROR_UNKNOWN" : name) +
         " (" + (detail == nullptr ? "no detail" : detail) + ")";
}

}  // namespace

CudaError::CudaError(CUresult status, const std::string& operation)
    : std::runtime_error(Message(status, operation)), status_(status) {}

void CheckCuda(CUresult status, const char* operation) {
  if (status != CUDA_SUCCESS) throw CudaError(status, operation);
}

}  // namespace costm::native
