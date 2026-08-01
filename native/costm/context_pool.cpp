#include "context_pool.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <stdexcept>
#include <utility>

#include "cuda_status.h"

namespace costm::native {
namespace {

constexpr const char kSmCanaryPtx[] = R"ptx(
.version 7.5
.target sm_70
.address_size 64
.visible .entry costm_sm_affinity_canary(
  .param .u64 bitmap,
  .param .u32 iterations
)
{
  .reg .pred %p<3>;
  .reg .b32 %r<12>;
  .reg .b64 %rd<4>;
  ld.param.u64 %rd1, [bitmap];
  ld.param.u32 %r1, [iterations];
  cvta.to.global.u64 %rd2, %rd1;
  mov.u32 %r2, %smid;
  mov.u32 %r3, %tid.x;
  setp.ne.u32 %p1, %r3, 0;
  @%p1 bra DONE_ATOMIC;
  shr.u32 %r4, %r2, 5;
  mul.wide.u32 %rd3, %r4, 4;
  add.s64 %rd3, %rd2, %rd3;
  and.b32 %r5, %r2, 31;
  mov.u32 %r6, 1;
  shl.b32 %r7, %r6, %r5;
  atom.global.or.b32 %r8, [%rd3], %r7;
DONE_ATOMIC:
  add.u32 %r9, %r3, %r2;
LOOP:
  mad.lo.u32 %r9, %r9, 1664525, 1013904223;
  sub.u32 %r1, %r1, 1;
  setp.ne.u32 %p2, %r1, 0;
  @%p2 bra LOOP;
  ret;
}
)ptx";

void RequireCleanMpsProvisioningEnvironment() {
  for (const char* variable : {
           "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE",
           "CUDA_MPS_ENABLE_PER_CTX_DEVICE_MULTIPROCESSOR_PARTITIONING",
       }) {
    const char* value = std::getenv(variable);
    if (value != nullptr && value[0] != '\0') {
      throw std::runtime_error(
          std::string("inherited MPS provisioning variable is forbidden: ") + variable);
    }
  }
}

void RequireNoCurrentContext(const char* operation) {
  CUcontext current = nullptr;
  CheckCuda(cuCtxGetCurrent(&current), "cuCtxGetCurrent");
  if (current != nullptr) {
    throw std::logic_error(std::string(operation) +
                           " requires the CUDA owner thread to have no current context");
  }
}

}  // namespace

void ModelContextPool::DestroySlotNoexcept(ContextSlot* slot) noexcept {
  if (slot == nullptr || slot->context_ == nullptr) return;
  const CUcontext context = slot->context_;
  if (cuCtxPushCurrent(context) == CUDA_SUCCESS) {
    if (slot->stream_ != nullptr) cuStreamSynchronize(slot->stream_);
    if (slot->segment_end_event_ != nullptr) cuEventDestroy(slot->segment_end_event_);
    if (slot->segment_start_event_ != nullptr) cuEventDestroy(slot->segment_start_event_);
    if (slot->completion_event_ != nullptr) cuEventDestroy(slot->completion_event_);
    if (slot->boundary_event_ != nullptr) cuEventDestroy(slot->boundary_event_);
    for (auto module = slot->modules_.rbegin(); module != slot->modules_.rend(); ++module) {
      cuModuleUnload(*module);
    }
    if (slot->stream_ != nullptr) cuStreamDestroy(slot->stream_);
    CUcontext popped = nullptr;
    cuCtxPopCurrent(&popped);
  }
  cuCtxDestroy(context);
}

std::unique_ptr<ContextSlot> ModelContextPool::CreateContextHandle(
    std::uint32_t slot_id, CUdevice device, bool restricted,
    std::uint32_t requested_sm, std::uint32_t physical_sm) {
  RequireNoCurrentContext("context creation");
  CUexecAffinityParam requested{};
  requested.type = CU_EXEC_AFFINITY_TYPE_SM_COUNT;
  requested.param.smCount.val = requested_sm;

  CUcontext context = nullptr;
  CheckCuda(cuCtxCreate_v3(&context, restricted ? &requested : nullptr,
                           restricted ? 1 : 0, CU_CTX_SCHED_AUTO, device),
            "cuCtxCreate_v3");
  try {
    CUexecAffinityParam actual{};
    actual.type = CU_EXEC_AFFINITY_TYPE_SM_COUNT;
    CheckCuda(cuCtxGetExecAffinity(&actual, CU_EXEC_AFFINITY_TYPE_SM_COUNT),
              "cuCtxGetExecAffinity");
    if (actual.param.smCount.val == 0 || actual.param.smCount.val > physical_sm) {
      throw std::runtime_error("CUDA returned an invalid actual SM affinity");
    }
    if (!restricted && actual.param.smCount.val != physical_sm) {
      throw std::runtime_error("unrestricted actual SM count does not equal physical SM count");
    }
    CUcontext popped = nullptr;
    CheckCuda(cuCtxPopCurrent(&popped), "cuCtxPopCurrent(context creation)");
    if (popped != context) {
      throw std::runtime_error("CUDA context stack changed during context creation");
    }
    RequireNoCurrentContext("context creation normalization");

    auto slot = std::unique_ptr<ContextSlot>(new ContextSlot());
    slot->id_ = slot_id;
    slot->restricted_ = restricted;
    slot->requested_sm_ = requested_sm;
    slot->actual_sm_ = actual.param.smCount.val;
    slot->context_ = context;
    return slot;
  } catch (...) {
    CUcontext current = nullptr;
    if (cuCtxGetCurrent(&current) == CUDA_SUCCESS && current == context) {
      CUcontext popped = nullptr;
      cuCtxPopCurrent(&popped);
    }
    cuCtxDestroy(context);
    throw;
  }
}

namespace {

void ValidateModules(const ArtifactPlan& plan,
                     const std::vector<ModuleSpec>& modules) {
  if (modules.empty()) throw std::invalid_argument("at least one cubin module is required");
  for (std::size_t index = 0; index < modules.size(); ++index) {
    if (modules[index].id != index || modules[index].image.empty() ||
        modules[index].sha256.size() != 64) {
      throw std::invalid_argument(
          "module IDs must be contiguous with verified nonempty images and SHA-256");
    }
  }
  for (const LoadedKernel& kernel : plan.kernels()) {
    if (kernel.record.module_id >= modules.size()) {
      throw std::invalid_argument("kernel refers to a missing cubin module");
    }
  }
}

}  // namespace

void ModelContextPool::PopulateContextResources(
    ContextSlot* slot, const ArtifactPlan& plan,
    const std::vector<ModuleSpec>& module_specs,
    ResourceCreationCounters* counters, bool high_priority) {
  ScopedCurrentContext current(slot->context());
  if (high_priority) {
    int least_priority = 0;
    int greatest_priority = 0;
    CheckCuda(cuCtxGetStreamPriorityRange(&least_priority, &greatest_priority),
              "cuCtxGetStreamPriorityRange");
    CheckCuda(cuStreamCreateWithPriority(&slot->stream_, CU_STREAM_NON_BLOCKING,
                                         greatest_priority),
              "cuStreamCreateWithPriority");
  } else {
    CheckCuda(cuStreamCreate(&slot->stream_, CU_STREAM_NON_BLOCKING),
              "cuStreamCreate");
  }
  CheckCuda(cuStreamGetPriority(slot->stream_, &slot->stream_priority_),
            "cuStreamGetPriority");
  ++counters->streams;

  slot->modules_.reserve(module_specs.size());
  for (const ModuleSpec& module_spec : module_specs) {
    CUmodule module = nullptr;
    CheckCuda(cuModuleLoadData(&module, module_spec.image.data()), "cuModuleLoadData");
    slot->modules_.push_back(module);
    ++counters->modules;
  }

  slot->functions_.resize(plan.kernels().size(), nullptr);
  std::map<std::pair<std::uint32_t, std::string>, CUfunction> registry;
  for (const LoadedKernel& kernel : plan.kernels()) {
    const auto key = std::pair{kernel.record.module_id, kernel.symbol};
    auto found = registry.find(key);
    if (found == registry.end()) {
      CUfunction function = nullptr;
      CheckCuda(cuModuleGetFunction(&function, slot->modules_[kernel.record.module_id],
                                    kernel.symbol.c_str()),
                "cuModuleGetFunction");
      found = registry.emplace(key, function).first;
      ++counters->function_registrations;
    }
    slot->functions_[kernel.record.id] = found->second;
  }

  CheckCuda(cuEventCreate(&slot->boundary_event_, CU_EVENT_DISABLE_TIMING),
            "cuEventCreate(boundary)");
  ++counters->events;
  CheckCuda(cuEventCreate(&slot->completion_event_, CU_EVENT_DISABLE_TIMING),
            "cuEventCreate(completion)");
  ++counters->events;
  CheckCuda(cuEventCreate(&slot->segment_start_event_, CU_EVENT_DEFAULT),
            "cuEventCreate(segment start)");
  ++counters->events;
  CheckCuda(cuEventCreate(&slot->segment_end_event_, CU_EVENT_DEFAULT),
            "cuEventCreate(segment end)");
  ++counters->events;
}

ScopedCurrentContext::ScopedCurrentContext(CUcontext context) : context_(context) {
  if (context_ == nullptr) throw std::invalid_argument("cannot push a null CUDA context");
  CheckCuda(cuCtxPushCurrent(context_), "cuCtxPushCurrent");
  CUcontext current = nullptr;
  const CUresult query_status = cuCtxGetCurrent(&current);
  if (query_status != CUDA_SUCCESS || current != context_) {
    CUcontext popped = nullptr;
    cuCtxPopCurrent(&popped);
    if (query_status != CUDA_SUCCESS) {
      throw CudaError(query_status, "cuCtxGetCurrent(after push)");
    }
    throw std::runtime_error("CUDA did not make the requested context current");
  }
}

ScopedCurrentContext::~ScopedCurrentContext() {
  CUcontext popped = nullptr;
  if (cuCtxPopCurrent(&popped) != CUDA_SUCCESS || popped != context_) std::terminate();
}

CUfunction ContextSlot::function(std::size_t kernel_id) const {
  if (kernel_id >= functions_.size() || functions_[kernel_id] == nullptr) {
    throw std::out_of_range("kernel function is not registered in this context");
  }
  return functions_[kernel_id];
}

std::unique_ptr<ModelContextPool> ModelContextPool::Create(
    std::string model_id, int device_ordinal, const ArtifactPlan& plan,
    std::vector<ModuleSpec> modules,
    const std::vector<std::uint32_t>& restricted_sm_counts,
    bool high_priority) {
  if (model_id.empty()) throw std::invalid_argument("model ID must not be empty");
  RequireCleanMpsProvisioningEnvironment();
  if (plan.kernels().empty()) throw std::invalid_argument("artifact plan has no kernels");
  ValidateModules(plan, modules);
  CheckCuda(cuInit(0), "cuInit");
  RequireNoCurrentContext("model context pool creation");

  auto pool = std::unique_ptr<ModelContextPool>(new ModelContextPool());
  pool->model_id_ = std::move(model_id);
  CheckCuda(cuDeviceGet(&pool->device_, device_ordinal), "cuDeviceGet");
  int physical_sm = 0;
  CheckCuda(cuDeviceGetAttribute(&physical_sm, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                                 pool->device_),
            "cuDeviceGetAttribute(SM count)");
  if (physical_sm <= 0) throw std::runtime_error("CUDA device reports no SMs");
  pool->physical_sm_ = static_cast<std::uint32_t>(physical_sm);

  if (!restricted_sm_counts.empty()) {
    int affinity_supported = 0;
    CheckCuda(cuDeviceGetExecAffinitySupport(
                  &affinity_supported, CU_EXEC_AFFINITY_TYPE_SM_COUNT,
                  pool->device_),
              "cuDeviceGetExecAffinitySupport");
    if (affinity_supported == 0) {
      throw std::runtime_error(
          "SM-count execution affinity is unavailable; start an isolated MPS daemon "
          "with CUDA_MPS_PIPE_DIRECTORY before creating restricted contexts");
    }
  }

  std::vector<std::uint32_t> requested_values;
  requested_values.reserve(restricted_sm_counts.size() + 1);
  requested_values.push_back(0);
  for (std::uint32_t requested_sm : restricted_sm_counts) {
    if (requested_sm == 0 || requested_sm >= pool->physical_sm_) {
      throw std::invalid_argument(
          "restricted SM count must be positive and below physical SM count");
    }
    if (std::find(requested_values.begin(), requested_values.end(), requested_sm) !=
        requested_values.end()) {
      throw std::invalid_argument("restricted SM counts must be unique");
    }
    requested_values.push_back(requested_sm);
  }

  try {
    pool->slots_.reserve(requested_values.size());
    std::vector<std::uint32_t> restricted_actual;
    restricted_actual.reserve(restricted_sm_counts.size());
    for (std::size_t index = 0; index < requested_values.size(); ++index) {
      const bool restricted = index != 0;
      pool->slots_.push_back(CreateContextHandle(
          static_cast<std::uint32_t>(index), pool->device_, restricted,
          requested_values[index], pool->physical_sm_));
      ++pool->creation_counters_.contexts;
      if (restricted) {
        const std::uint32_t actual_sm = pool->slots_.back()->actual_sm();
        if (std::find(restricted_actual.begin(), restricted_actual.end(), actual_sm) !=
            restricted_actual.end()) {
          throw std::runtime_error(
              "restricted contexts resolved to duplicate actual SM counts");
        }
        restricted_actual.push_back(actual_sm);
      }
      PopulateContextResources(pool->slots_.back().get(), plan, modules,
                               &pool->creation_counters_, high_priority);
    }
    pool->sm_canary_passed_.assign(pool->slots_.size(), false);
  } catch (...) {
    pool->CloseNoexcept();
    throw;
  }
  return pool;
}

ModelContextPool::~ModelContextPool() { CloseNoexcept(); }

ContextSlot& ModelContextPool::restricted(std::size_t index) {
  if (index >= restricted_count()) throw std::out_of_range("restricted context index");
  return *slots_[index + 1];
}

const ContextSlot& ModelContextPool::restricted(std::size_t index) const {
  if (index >= restricted_count()) throw std::out_of_range("restricted context index");
  return *slots_[index + 1];
}

std::vector<ContextSlot*> ModelContextPool::slots() {
  std::vector<ContextSlot*> result;
  result.reserve(slots_.size());
  for (const auto& slot : slots_) result.push_back(slot.get());
  return result;
}

std::vector<const ContextSlot*> ModelContextPool::slots() const {
  std::vector<const ContextSlot*> result;
  result.reserve(slots_.size());
  for (const auto& slot : slots_) result.push_back(slot.get());
  return result;
}

void ModelContextPool::AttestSmCanary(std::uint32_t slot_id,
                                      std::uint32_t observed_unique_sm,
                                      bool bitmap_within_physical_range) {
  if (closed_ || slot_id >= slots_.size()) throw std::out_of_range("SM canary slot ID");
  const ContextSlot& slot = *slots_[slot_id];
  if (!bitmap_within_physical_range || observed_unique_sm == 0 ||
      observed_unique_sm > slot.actual_sm()) {
    throw std::runtime_error("kernel SM canary contradicts context affinity attestation");
  }
  if (!slot.is_restricted() && observed_unique_sm != physical_sm_) {
    throw std::runtime_error(
        "unrestricted kernel SM canary did not observe every physical SM");
  }
  sm_canary_passed_[slot_id] = true;
}

void ModelContextPool::RunSmCanaries() {
  if (closed_) throw std::logic_error("cannot run SM canary on a closed pool");
  const std::size_t bitmap_words = (physical_sm_ + 31U) / 32U;
  const std::size_t bitmap_bytes = bitmap_words * sizeof(std::uint32_t);
  for (ContextSlot* slot : slots()) {
    ScopedCurrentContext current(slot->context());
    CUmodule module = nullptr;
    CUfunction function = nullptr;
    CUdeviceptr bitmap = 0;
    try {
      CheckCuda(cuModuleLoadData(&module, kSmCanaryPtx),
                "cuModuleLoadData(SM canary)");
      CheckCuda(cuModuleGetFunction(&function, module,
                                    "costm_sm_affinity_canary"),
                "cuModuleGetFunction(SM canary)");
      CheckCuda(cuMemAlloc(&bitmap, bitmap_bytes), "cuMemAlloc(SM canary)");
      CheckCuda(cuMemsetD8Async(bitmap, 0, bitmap_bytes, slot->stream()),
                "cuMemsetD8Async(SM canary)");
      std::uint32_t iterations = 200000U;
      void* parameters[] = {&bitmap, &iterations};
      const std::uint32_t blocks = std::max<std::uint32_t>(physical_sm_ * 32U, 256U);
      CheckCuda(cuLaunchKernel(function, blocks, 1, 1, 128, 1, 1, 0,
                               slot->stream(), parameters, nullptr),
                "cuLaunchKernel(SM canary)");
      std::vector<std::uint32_t> host(bitmap_words, 0);
      CheckCuda(cuMemcpyDtoHAsync(host.data(), bitmap, bitmap_bytes,
                                 slot->stream()),
                "cuMemcpyDtoHAsync(SM canary)");
      CheckCuda(cuStreamSynchronize(slot->stream()),
                "cuStreamSynchronize(SM canary)");
      std::uint32_t observed = 0;
      bool in_range = true;
      for (std::size_t word = 0; word < host.size(); ++word) {
        observed += static_cast<std::uint32_t>(__builtin_popcount(host[word]));
        if (word + 1 == host.size() && physical_sm_ % 32U != 0) {
          const std::uint32_t valid = (1U << (physical_sm_ % 32U)) - 1U;
          in_range &= (host[word] & ~valid) == 0;
        }
      }
      CheckCuda(cuMemFree(bitmap), "cuMemFree(SM canary)");
      bitmap = 0;
      CheckCuda(cuModuleUnload(module), "cuModuleUnload(SM canary)");
      module = nullptr;
      AttestSmCanary(slot->id(), observed, in_range);
    } catch (...) {
      if (bitmap != 0) cuMemFree(bitmap);
      if (module != nullptr) cuModuleUnload(module);
      throw;
    }
  }
}

void ModelContextPool::RequireSmCanariesPassed() const {
  if (!sm_canary_required_) return;
  if (sm_canary_passed_.size() != slots_.size() ||
      std::find(sm_canary_passed_.begin(), sm_canary_passed_.end(), false) !=
          sm_canary_passed_.end()) {
    throw std::logic_error("kernel SM canary is incomplete for the model context pool");
  }
}

void ModelContextPool::Close() {
  if (closed_) return;
  RequireNoCurrentContext("model context pool close");
  for (auto iterator = slots_.rbegin(); iterator != slots_.rend(); ++iterator) {
    ContextSlot& slot = **iterator;
    if (slot.context_ == nullptr) continue;
    {
      ScopedCurrentContext current(slot.context_);
      if (slot.stream_ != nullptr) {
        CheckCuda(cuStreamSynchronize(slot.stream_), "cuStreamSynchronize(context close)");
      }
      if (slot.segment_end_event_ != nullptr) {
        CheckCuda(cuEventDestroy(slot.segment_end_event_), "cuEventDestroy(segment end)");
        slot.segment_end_event_ = nullptr;
      }
      if (slot.segment_start_event_ != nullptr) {
        CheckCuda(cuEventDestroy(slot.segment_start_event_), "cuEventDestroy(segment start)");
        slot.segment_start_event_ = nullptr;
      }
      if (slot.completion_event_ != nullptr) {
        CheckCuda(cuEventDestroy(slot.completion_event_), "cuEventDestroy(completion)");
        slot.completion_event_ = nullptr;
      }
      if (slot.boundary_event_ != nullptr) {
        CheckCuda(cuEventDestroy(slot.boundary_event_), "cuEventDestroy(boundary)");
        slot.boundary_event_ = nullptr;
      }
      for (auto module = slot.modules_.rbegin(); module != slot.modules_.rend(); ++module) {
        CheckCuda(cuModuleUnload(*module), "cuModuleUnload");
      }
      slot.modules_.clear();
      slot.functions_.clear();
      if (slot.stream_ != nullptr) {
        CheckCuda(cuStreamDestroy(slot.stream_), "cuStreamDestroy");
        slot.stream_ = nullptr;
      }
    }
    CheckCuda(cuCtxDestroy(slot.context_), "cuCtxDestroy");
    slot.context_ = nullptr;
  }
  slots_.clear();
  closed_ = true;
}

void ModelContextPool::CloseNoexcept() noexcept {
  if (closed_) return;
  for (auto iterator = slots_.rbegin(); iterator != slots_.rend(); ++iterator) {
    DestroySlotNoexcept(iterator->get());
    (*iterator)->context_ = nullptr;
  }
  slots_.clear();
  closed_ = true;
}

}  // namespace costm::native
