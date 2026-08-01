#pragma once

#include <cuda.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "artifact_loader.h"

namespace costm::native {

struct ModuleSpec {
  std::uint32_t id = 0;
  std::string sha256;
  std::vector<std::uint8_t> image;
};

struct ResourceCreationCounters {
  std::uint64_t contexts = 0;
  std::uint64_t streams = 0;
  std::uint64_t events = 0;
  std::uint64_t modules = 0;
  std::uint64_t function_registrations = 0;
  std::uint64_t vmm_arenas = 0;

  bool operator==(const ResourceCreationCounters& other) const {
    return contexts == other.contexts && streams == other.streams &&
           events == other.events && modules == other.modules &&
           function_registrations == other.function_registrations &&
           vmm_arenas == other.vmm_arenas;
  }
};

class ScopedCurrentContext {
 public:
  explicit ScopedCurrentContext(CUcontext context);
  ScopedCurrentContext(const ScopedCurrentContext&) = delete;
  ScopedCurrentContext& operator=(const ScopedCurrentContext&) = delete;
  ~ScopedCurrentContext();

 private:
  CUcontext context_ = nullptr;
};

class ContextSlot {
 public:
  ContextSlot(const ContextSlot&) = delete;
  ContextSlot& operator=(const ContextSlot&) = delete;

  std::uint32_t id() const { return id_; }
  bool is_restricted() const { return restricted_; }
  std::uint32_t requested_sm() const { return requested_sm_; }
  std::uint32_t actual_sm() const { return actual_sm_; }
  CUcontext context() const { return context_; }
  CUstream stream() const { return stream_; }
  int stream_priority() const { return stream_priority_; }
  CUevent boundary_event() const { return boundary_event_; }
  CUevent completion_event() const { return completion_event_; }
  CUevent segment_start_event() const { return segment_start_event_; }
  CUevent segment_end_event() const { return segment_end_event_; }
  CUfunction function(std::size_t kernel_id) const;
  std::size_t module_count() const { return modules_.size(); }

 private:
  friend class ModelContextPool;
  ContextSlot() = default;

  std::uint32_t id_ = 0;
  bool restricted_ = false;
  std::uint32_t requested_sm_ = 0;
  std::uint32_t actual_sm_ = 0;
  CUcontext context_ = nullptr;
  CUstream stream_ = nullptr;
  int stream_priority_ = 0;
  CUevent boundary_event_ = nullptr;
  CUevent completion_event_ = nullptr;
  CUevent segment_start_event_ = nullptr;
  CUevent segment_end_event_ = nullptr;
  std::vector<CUmodule> modules_;
  std::vector<CUfunction> functions_;
};

class ModelContextPool {
 public:
  static std::unique_ptr<ModelContextPool> Create(
      std::string model_id, int device_ordinal, const ArtifactPlan& plan,
      std::vector<ModuleSpec> modules,
      const std::vector<std::uint32_t>& restricted_sm_counts,
      bool high_priority = false);

  ModelContextPool(const ModelContextPool&) = delete;
  ModelContextPool& operator=(const ModelContextPool&) = delete;
  ~ModelContextPool();

  const std::string& model_id() const { return model_id_; }
  CUdevice device() const { return device_; }
  std::uint32_t physical_sm() const { return physical_sm_; }
  ContextSlot& unrestricted() { return *slots_.front(); }
  const ContextSlot& unrestricted() const { return *slots_.front(); }
  ContextSlot& restricted(std::size_t index);
  const ContextSlot& restricted(std::size_t index) const;
  std::size_t restricted_count() const { return slots_.size() - 1; }
  std::vector<ContextSlot*> slots();
  std::vector<const ContextSlot*> slots() const;
  const ResourceCreationCounters& creation_counters() const {
    return creation_counters_;
  }
  bool sm_canary_required() const { return sm_canary_required_; }
  void RunSmCanaries();
  void RequireSmCanariesPassed() const;

  void Close();

 private:
  ModelContextPool() = default;
  static std::unique_ptr<ContextSlot> CreateContextHandle(
      std::uint32_t slot_id, CUdevice device, bool restricted,
      std::uint32_t requested_sm, std::uint32_t physical_sm);
  static void PopulateContextResources(
      ContextSlot* slot, const ArtifactPlan& plan,
      const std::vector<ModuleSpec>& module_specs,
      ResourceCreationCounters* counters, bool high_priority);
  static void DestroySlotNoexcept(ContextSlot* slot) noexcept;
  void AttestSmCanary(std::uint32_t slot_id, std::uint32_t observed_unique_sm,
                      bool bitmap_within_physical_range);
  void CloseNoexcept() noexcept;

  std::string model_id_;
  CUdevice device_ = 0;
  std::uint32_t physical_sm_ = 0;
  bool closed_ = false;
  bool sm_canary_required_ = true;
  std::vector<std::unique_ptr<ContextSlot>> slots_;
  std::vector<bool> sm_canary_passed_;
  ResourceCreationCounters creation_counters_{};
};

}  // namespace costm::native
