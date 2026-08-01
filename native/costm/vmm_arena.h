#pragma once

#include <cuda.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace costm::native {

enum class VmmArenaPhase : std::uint8_t {
  kEmpty,
  kRegistering,
  kOpen,
  kQuiescing,
  kQuiescent,
  kUnmapped,
  kAllocationReleased,
  kReleased,
  kTerminalFault,
};

enum class VmmCleanupStage : std::uint8_t {
  kNone,
  kPushContext,
  kSynchronizeStream,
  kPopContext,
  kContextStack,
  kUnmap,
  kReleaseAllocation,
  kFreeAddress,
};

struct VmmCleanupFailure {
  VmmCleanupStage stage = VmmCleanupStage::kNone;
  CUresult status = CUDA_SUCCESS;
  std::size_t consumer_index = 0;
};

struct VmmCleanupReport {
  VmmArenaPhase phase = VmmArenaPhase::kEmpty;
  std::size_t consumer_count = 0;
  std::size_t quiescent_consumer_count = 0;
  bool submissions_closed = false;
  bool mapped = false;
  bool allocation_live = false;
  bool address_reserved = false;
  bool has_failure = false;
  VmmCleanupFailure first_failure{};

  bool complete() const {
    return !has_failure && !mapped && !allocation_live && !address_reserved;
  }
};

class VmmArena {
 public:
  static VmmArena Create(CUdevice device, std::size_t requested_bytes);

  VmmArena() = default;
  VmmArena(const VmmArena&) = delete;
  VmmArena& operator=(const VmmArena&) = delete;
  VmmArena(VmmArena&& other) noexcept;
  VmmArena& operator=(VmmArena&& other) = delete;
  ~VmmArena();

  CUdeviceptr address() const { return address_; }
  std::uint64_t allocation_identity() const {
    return static_cast<std::uint64_t>(allocation_);
  }
  std::size_t bytes() const { return bytes_; }
  std::size_t granularity() const { return granularity_; }

  void RegisterConsumer(CUcontext context, CUstream stream);
  void OpenSubmissions();
  void AssertConsumerCanLaunch(CUcontext context, CUstream stream) const;
  VmmCleanupReport TerminalCleanup() noexcept;
  void CloseSubmissionsAndRelease();
  VmmArenaPhase phase() const { return phase_; }

 private:
  struct Consumer {
    CUcontext context;
    CUstream stream;
    bool quiescent = false;
  };

  bool HasLiveResources() const noexcept;
  VmmCleanupReport SnapshotReport() const noexcept;
  static void RecordFailure(VmmCleanupStage stage, CUresult status,
                            std::size_t consumer_index,
                            VmmCleanupReport* report) noexcept;

  CUdeviceptr address_ = 0;
  CUmemGenericAllocationHandle allocation_ = 0;
  std::size_t bytes_ = 0;
  std::size_t granularity_ = 0;
  bool address_reserved_ = false;
  bool allocation_live_ = false;
  bool mapped_ = false;
  bool registration_closed_ = false;
  bool submissions_open_ = false;
  bool submissions_ever_opened_ = false;
  VmmArenaPhase phase_ = VmmArenaPhase::kEmpty;
  std::vector<Consumer> consumers_;
};

}  // namespace costm::native
