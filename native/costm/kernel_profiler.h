#pragma once

#include <cuda.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "context_pool.h"
#include "native_executor.h"

namespace costm::native {

struct KernelSmDemand {
  std::uint64_t grid_blocks = 0;
  std::uint64_t block_threads = 0;
  std::uint32_t max_active_blocks_per_sm = 0;
  std::uint32_t demand_sm = 0;
  double demand_fraction = 0.0;
  std::string source;
};

struct KernelProfileSummary {
  std::uint32_t ordinal = 0;
  std::uint32_t kernel_id = 0;
  std::string symbol;
  double duration_p50_us = 0.0;
  double duration_p95_us = 0.0;
  double tau_p50_us = 0.0;
  double tau_p95_us = 0.0;
  KernelSmDemand sm_demand;
};

struct ContextProfileSummary {
  std::uint32_t slot_id = 0;
  bool restricted = false;
  std::uint32_t requested_sm = 0;
  std::uint32_t actual_sm = 0;
  std::uint32_t repeats = 0;
  bool correctness = false;
  double full_request_p50_us = 0.0;
  double full_request_p95_us = 0.0;
  std::vector<double> full_request_samples_us;
  std::vector<KernelProfileSummary> kernels;
};

struct KernelProfileReport {
  std::uint32_t schema_version = 2;
  std::string model_id;
  std::string manifest_sha256;
  std::string plan_sha256;
  int device_ordinal = 0;
  std::uint32_t physical_sm = 0;
  std::uint32_t warmups = 0;
  std::uint32_t repeats = 0;
  bool correctness = false;
  ResourceCreationCounters deployment_creations{};
  ResourceCreationCounters measurement_creations{};
  std::vector<ContextProfileSummary> contexts;
};

struct ConcurrentPairProfileSummary {
  std::array<std::uint32_t, 2> actual_sm{};
  std::array<std::vector<double>, 2> full_request_samples_us;
  std::vector<double> host_launch_skew_us;
};

KernelSmDemand ComputeMaximumActiveSmDemand(
    const std::array<std::uint32_t, 3>& grid,
    const std::array<std::uint32_t, 3>& block,
    int max_active_blocks_per_sm, std::uint32_t physical_sm);
double ProfilePercentile(std::vector<double> samples, double quantile);
std::string KernelProfileJson(const KernelProfileReport& report);
std::string KernelProfileCsv(const KernelProfileReport& report);

class NativeKernelProfiler {
 public:
  explicit NativeKernelProfiler(NativeExecutor& executor);
  NativeKernelProfiler(const NativeKernelProfiler&) = delete;
  NativeKernelProfiler& operator=(const NativeKernelProfiler&) = delete;
  ~NativeKernelProfiler();

  KernelProfileReport Run(std::uint32_t warmups, std::uint32_t repeats);
  static ConcurrentPairProfileSummary RunConcurrentPair(
      NativeKernelProfiler& first, std::uint32_t first_sm,
      NativeKernelProfiler& second, std::uint32_t second_sm,
      std::uint32_t warmups, std::uint32_t repeats);

 private:
  struct EventBank {
    ContextSlot* slot = nullptr;
    std::vector<CUevent> boundaries;
  };

  void CreateEventBanks();
  void QueryKernelSmDemands();
  void DestroyEventBanksNoexcept() noexcept;
  void RunIteration(EventBank& bank, double* durations_us,
                    double* full_request_us);
  ContextProfileSummary ProfileContext(EventBank& bank, std::uint32_t warmups,
                                       std::uint32_t repeats);
  ResourceCreationCounters CreationSnapshot() const;

  NativeExecutor& executor_;
  std::vector<EventBank> banks_;
  std::vector<KernelSmDemand> kernel_sm_demands_;
  std::uint64_t profiler_event_creations_ = 0;
  bool ran_ = false;
};

}  // namespace costm::native
