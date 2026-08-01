#pragma once

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "plan_format.h"

namespace costm::native {

class VerifiedArtifact;

class ArtifactError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct LoadedKernel {
  KernelRecord record{};
  std::string symbol;
};

class ArtifactPlan {
 public:
  const std::vector<ArenaRecord>& arenas() const { return arenas_; }
  const std::vector<TensorRecord>& tensors() const { return tensors_; }
  const std::vector<LoadedKernel>& kernels() const { return kernels_; }
  const std::vector<ArgumentRecord>& arguments() const { return arguments_; }
  const std::string& sha256() const { return sha256_; }

 private:
  friend VerifiedArtifact LoadVerifiedArtifact(const std::filesystem::path&);
  static ArtifactPlan DecodeVerified(const std::vector<std::uint8_t>& bytes,
                                     const std::string& expected_sha256);
  std::vector<ArenaRecord> arenas_;
  std::vector<TensorRecord> tensors_;
  std::vector<LoadedKernel> kernels_;
  std::vector<ArgumentRecord> arguments_;
  std::string sha256_;
};

struct VerifiedPayload {
  std::string path;
  std::string sha256;
  std::vector<std::uint8_t> bytes;
};

struct VerifiedModule {
  std::uint32_t id = 0;
  VerifiedPayload image;
};

struct VerifiedOutputSlice {
  std::uint32_t tensor_id = 0;
  std::uint64_t file_offset = 0;
  std::uint64_t bytes = 0;
  std::string sha256;
};

class VerifiedArtifact {
 public:
  const std::string& model_id() const { return model_id_; }
  const std::string& manifest_sha256() const { return manifest_sha256_; }
  const ArtifactPlan& plan() const { return plan_; }
  const std::vector<VerifiedModule>& modules() const { return modules_; }
  const VerifiedPayload& constants() const { return constants_; }
  const VerifiedPayload& input() const { return input_; }
  const VerifiedPayload& reference_output() const { return reference_output_; }
  const std::vector<VerifiedOutputSlice>& output_slices() const {
    return output_slices_;
  }
  double rtol() const { return rtol_; }
  double atol() const { return atol_; }

  ArtifactPlan TakePlan() { return std::move(plan_); }
  std::vector<VerifiedModule> TakeModules() { return std::move(modules_); }
  VerifiedPayload TakeConstants() { return std::move(constants_); }
  VerifiedPayload TakeInput() { return std::move(input_); }
  VerifiedPayload TakeReferenceOutput() { return std::move(reference_output_); }
  std::vector<VerifiedOutputSlice> TakeOutputSlices() {
    return std::move(output_slices_);
  }

 private:
  friend VerifiedArtifact LoadVerifiedArtifact(const std::filesystem::path&);
  std::string model_id_;
  std::string manifest_sha256_;
  ArtifactPlan plan_;
  std::vector<VerifiedModule> modules_;
  VerifiedPayload constants_;
  VerifiedPayload input_;
  VerifiedPayload reference_output_;
  std::vector<VerifiedOutputSlice> output_slices_;
  double rtol_ = 0.0;
  double atol_ = 0.0;
};

VerifiedArtifact LoadVerifiedArtifact(const std::filesystem::path& root);

}  // namespace costm::native
