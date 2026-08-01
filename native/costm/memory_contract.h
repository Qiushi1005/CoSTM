#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "native_executor.h"

namespace costm::native {

struct ModelMemoryContract {
  std::string model_id;
  std::string manifest_sha256;
  std::string plan_sha256;
  std::uint64_t constant_declared_bytes = 0;
  std::uint64_t constant_mapped_bytes = 0;
  std::uint64_t total_declared_bytes = 0;
  std::uint64_t total_mapped_bytes = 0;
  std::uint64_t context_count = 0;
  std::uint64_t artifact_module_count = 0;
  std::uint64_t module_instance_count = 0;
  std::vector<std::uint64_t> physical_allocation_identities;
  std::vector<std::uint64_t> context_handles;
};

struct MemoryContractReport {
  bool passed = false;
  std::vector<std::string> errors;
  std::vector<ModelMemoryContract> models;
  std::uint64_t executor_count = 0;
  std::uint64_t unique_model_count = 0;
  std::uint64_t unique_artifact_count = 0;
  std::uint64_t physical_allocation_count = 0;
  std::uint64_t total_constant_declared_bytes = 0;
  std::uint64_t total_constant_mapped_bytes = 0;
  std::uint64_t total_arena_declared_bytes = 0;
  std::uint64_t total_arena_mapped_bytes = 0;
};

MemoryContractReport BuildMemoryContract(
    const std::vector<const ExecutorAudit*>& audits);
std::string MemoryContractJson(const MemoryContractReport& report);

}  // namespace costm::native
