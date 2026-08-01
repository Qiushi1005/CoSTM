#pragma once

#include <cuda.h>

#include <stdexcept>
#include <string>

namespace costm::native {

class CudaError : public std::runtime_error {
 public:
  CudaError(CUresult status, const std::string& operation);
  CUresult status() const { return status_; }

 private:
  CUresult status_;
};

void CheckCuda(CUresult status, const char* operation);

}  // namespace costm::native
