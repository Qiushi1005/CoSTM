#pragma once

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace costm::native {

struct ProfileCreationCounters {
  std::uint64_t contexts = 0;
  std::uint64_t events = 0;
  std::uint64_t function_registrations = 0;
  std::uint64_t modules = 0;
  std::uint64_t streams = 0;
  std::uint64_t vmm_arenas = 0;
};

struct ProfileKernelIdentity {
  std::uint32_t ordinal = 0;
  std::uint32_t kernel_id = 0;
  std::string symbol;
};

struct ProfileKernel {
  std::uint32_t ordinal = 0;
  std::uint32_t kernel_id = 0;
  std::string symbol;
  std::uint64_t grid_blocks = 0;
  std::uint64_t block_threads = 0;
  std::uint32_t max_active_blocks_per_sm = 0;
  std::uint32_t demand_sm = 0;
  double demand_fraction = 0.0;
  std::string source;
  double duration_p50_us = 0.0;
  double duration_p95_us = 0.0;
  double tau_p50_us = 0.0;
  double tau_p95_us = 0.0;
};

struct ProfileContext {
  std::uint32_t slot_id = 0;
  bool restricted = false;
  std::uint32_t requested_sm = 0;
  std::uint32_t actual_sm = 0;
  std::uint32_t repeats = 0;
  bool correctness = false;
  double full_request_p50_us = 0.0;
  double full_request_p95_us = 0.0;
  std::vector<double> full_request_samples_us;
  std::vector<ProfileKernel> kernels;
};

struct StaticKernelProfile {
  std::uint32_t schema_version = 0;
  std::string model_id;
  std::string manifest_sha256;
  std::string plan_sha256;
  int device_ordinal = 0;
  std::uint32_t physical_sm = 0;
  std::uint32_t warmups = 0;
  std::uint32_t repeats = 0;
  bool correctness = false;
  ProfileCreationCounters deployment_creations{};
  ProfileCreationCounters measurement_creations{};
  std::vector<ProfileContext> contexts;
};

struct ProfileIdentity {
  std::string model_id;
  std::string manifest_sha256;
  std::string plan_sha256;
  std::uint32_t physical_sm = 0;
  std::vector<ProfileKernelIdentity> kernels;
};

class ProfileError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

StaticKernelProfile LoadStaticKernelProfile(
    const std::filesystem::path& path, const ProfileIdentity& expected);

}  // namespace costm::native
