#include "vmm_arena.h"

#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "cuda_status.h"

namespace costm::native {

VmmArena VmmArena::Create(CUdevice device, std::size_t requested_bytes) {
  if (requested_bytes == 0) throw std::invalid_argument("VMM arena bytes must be positive");
  int vmm_supported = 0;
  int uva_supported = 0;
  CheckCuda(cuDeviceGetAttribute(
                &vmm_supported,
                CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED, device),
            "cuDeviceGetAttribute(VMM)");
  CheckCuda(cuDeviceGetAttribute(&uva_supported, CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING,
                                 device),
            "cuDeviceGetAttribute(UVA)");
  if (vmm_supported == 0 || uva_supported == 0) {
    throw std::runtime_error("CUDA device lacks required VMM/UVA support");
  }

  CUmemAllocationProp properties{};
  properties.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  properties.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  properties.location.id = device;
  properties.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;
  std::size_t granularity = 0;
  CheckCuda(cuMemGetAllocationGranularity(
                &granularity, &properties, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
            "cuMemGetAllocationGranularity");
  if (granularity == 0 ||
      requested_bytes > std::numeric_limits<std::size_t>::max() - (granularity - 1)) {
    throw std::overflow_error("VMM arena granularity rounding overflow");
  }
  const std::size_t bytes =
      ((requested_bytes + granularity - 1) / granularity) * granularity;

  VmmArena arena;
  arena.bytes_ = bytes;
  arena.granularity_ = granularity;
  arena.phase_ = VmmArenaPhase::kRegistering;
  try {
    CheckCuda(cuMemAddressReserve(&arena.address_, bytes, granularity, 0, 0),
              "cuMemAddressReserve");
    arena.address_reserved_ = true;
    CheckCuda(cuMemCreate(&arena.allocation_, bytes, &properties, 0), "cuMemCreate");
    arena.allocation_live_ = true;
    CheckCuda(cuMemMap(arena.address_, bytes, 0, arena.allocation_, 0), "cuMemMap");
    arena.mapped_ = true;
    CUmemAccessDesc access{};
    access.location = properties.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CheckCuda(cuMemSetAccess(arena.address_, bytes, &access, 1), "cuMemSetAccess");
  } catch (...) {
    arena.TerminalCleanup();
    throw;
  }
  return arena;
}

VmmArena::VmmArena(VmmArena&& other) noexcept
    : address_(std::exchange(other.address_, 0)),
      allocation_(std::exchange(other.allocation_, 0)),
      bytes_(std::exchange(other.bytes_, 0)),
      granularity_(std::exchange(other.granularity_, 0)),
      address_reserved_(std::exchange(other.address_reserved_, false)),
      allocation_live_(std::exchange(other.allocation_live_, false)),
      mapped_(std::exchange(other.mapped_, false)),
      registration_closed_(std::exchange(other.registration_closed_, false)),
      submissions_open_(std::exchange(other.submissions_open_, false)),
      submissions_ever_opened_(std::exchange(other.submissions_ever_opened_, false)),
      phase_(std::exchange(other.phase_, VmmArenaPhase::kEmpty)),
      consumers_(std::move(other.consumers_)) {
  other.consumers_.clear();
}

VmmArena::~VmmArena() { TerminalCleanup(); }

void VmmArena::RegisterConsumer(CUcontext context, CUstream stream) {
  if (!HasLiveResources()) throw std::logic_error("cannot register a released VMM arena");
  if (registration_closed_) throw std::logic_error("VMM consumer registration is closed");
  if (context == nullptr || stream == nullptr) {
    throw std::invalid_argument("VMM consumer requires an explicit context and stream");
  }
  for (const Consumer& consumer : consumers_) {
    if (consumer.context == context && consumer.stream == stream) {
      throw std::invalid_argument("duplicate VMM consumer");
    }
  }
  consumers_.push_back({context, stream, false});
}

void VmmArena::OpenSubmissions() {
  if (!HasLiveResources()) throw std::logic_error("cannot open a released VMM arena");
  if (registration_closed_) throw std::logic_error("VMM submissions already opened");
  if (consumers_.empty()) throw std::logic_error("VMM arena has no registered consumers");
  registration_closed_ = true;
  submissions_open_ = true;
  submissions_ever_opened_ = true;
  phase_ = VmmArenaPhase::kOpen;
}

void VmmArena::AssertConsumerCanLaunch(CUcontext context, CUstream stream) const {
  if (!submissions_open_) throw std::logic_error("VMM arena is closed to submissions");
  for (const Consumer& consumer : consumers_) {
    if (consumer.context == context && consumer.stream == stream) return;
  }
  throw std::logic_error("CUDA launch uses an unregistered VMM consumer");
}

bool VmmArena::HasLiveResources() const noexcept {
  return address_reserved_ || allocation_live_ || mapped_;
}

VmmCleanupReport VmmArena::SnapshotReport() const noexcept {
  VmmCleanupReport report;
  report.phase = phase_;
  report.consumer_count = consumers_.size();
  for (const Consumer& consumer : consumers_) {
    if (consumer.quiescent) ++report.quiescent_consumer_count;
  }
  report.submissions_closed = !submissions_open_;
  report.mapped = mapped_;
  report.allocation_live = allocation_live_;
  report.address_reserved = address_reserved_;
  return report;
}

void VmmArena::RecordFailure(VmmCleanupStage stage, CUresult status,
                             std::size_t consumer_index,
                             VmmCleanupReport* report) noexcept {
  if (report->has_failure) return;
  report->has_failure = true;
  report->first_failure = {stage, status, consumer_index};
}

VmmCleanupReport VmmArena::TerminalCleanup() noexcept {
  VmmCleanupReport report = SnapshotReport();
  if (!HasLiveResources()) {
    phase_ = VmmArenaPhase::kReleased;
    report.has_failure = false;
    report.first_failure = {};
    report.phase = phase_;
    return report;
  }

  submissions_open_ = false;
  registration_closed_ = true;
  phase_ = VmmArenaPhase::kQuiescing;
  if (submissions_ever_opened_) {
    for (std::size_t index = 0; index < consumers_.size(); ++index) {
      Consumer& consumer = consumers_[index];
      if (consumer.quiescent) continue;
      const CUresult push_status = cuCtxPushCurrent(consumer.context);
      if (push_status != CUDA_SUCCESS) {
        RecordFailure(VmmCleanupStage::kPushContext, push_status, index, &report);
        continue;
      }
      const CUresult sync_status = cuStreamSynchronize(consumer.stream);
      CUcontext popped = nullptr;
      const CUresult pop_status = cuCtxPopCurrent(&popped);
      if (sync_status != CUDA_SUCCESS) {
        RecordFailure(VmmCleanupStage::kSynchronizeStream, sync_status, index,
                      &report);
      }
      if (pop_status != CUDA_SUCCESS) {
        RecordFailure(VmmCleanupStage::kPopContext, pop_status, index, &report);
      } else if (popped != consumer.context) {
        RecordFailure(VmmCleanupStage::kContextStack, CUDA_ERROR_INVALID_CONTEXT,
                      index, &report);
      }
      if (sync_status == CUDA_SUCCESS && pop_status == CUDA_SUCCESS &&
          popped == consumer.context) {
        consumer.quiescent = true;
      }
    }
  } else {
    for (Consumer& consumer : consumers_) consumer.quiescent = true;
  }

  bool all_quiescent = true;
  for (const Consumer& consumer : consumers_) all_quiescent &= consumer.quiescent;
  if (all_quiescent) phase_ = VmmArenaPhase::kQuiescent;
  if (all_quiescent && mapped_) {
    const CUresult status = cuMemUnmap(address_, bytes_);
    if (status == CUDA_SUCCESS) {
      mapped_ = false;
      phase_ = VmmArenaPhase::kUnmapped;
    } else {
      RecordFailure(VmmCleanupStage::kUnmap, status, 0, &report);
    }
  }
  if (all_quiescent && !mapped_ && allocation_live_) {
    const CUresult status = cuMemRelease(allocation_);
    if (status == CUDA_SUCCESS) {
      allocation_live_ = false;
      allocation_ = 0;
      phase_ = VmmArenaPhase::kAllocationReleased;
    } else {
      RecordFailure(VmmCleanupStage::kReleaseAllocation, status, 0, &report);
    }
  }
  if (all_quiescent && !mapped_ && !allocation_live_ && address_reserved_) {
    const CUresult status = cuMemAddressFree(address_, bytes_);
    if (status == CUDA_SUCCESS) {
      address_reserved_ = false;
      address_ = 0;
    } else {
      RecordFailure(VmmCleanupStage::kFreeAddress, status, 0, &report);
    }
  }
  if (!HasLiveResources()) {
    bytes_ = 0;
    granularity_ = 0;
    consumers_.clear();
    phase_ = VmmArenaPhase::kReleased;
  } else if (report.has_failure || !all_quiescent) {
    phase_ = VmmArenaPhase::kTerminalFault;
  }

  const VmmCleanupReport terminal = SnapshotReport();
  report.phase = terminal.phase;
  report.consumer_count = terminal.consumer_count;
  report.quiescent_consumer_count = terminal.quiescent_consumer_count;
  report.submissions_closed = terminal.submissions_closed;
  report.mapped = terminal.mapped;
  report.allocation_live = terminal.allocation_live;
  report.address_reserved = terminal.address_reserved;
  return report;
}

void VmmArena::CloseSubmissionsAndRelease() {
  if (!HasLiveResources()) return;
  if (!submissions_ever_opened_) {
    throw std::logic_error("VMM submissions were never opened");
  }
  const VmmCleanupReport report = TerminalCleanup();
  if (report.has_failure) {
    throw CudaError(report.first_failure.status, "VMM terminal cleanup");
  }
  if (!report.complete()) {
    throw std::runtime_error("VMM terminal cleanup did not release every resource");
  }
}

}  // namespace costm::native
