#include "native_executor.h"

#include <algorithm>
#include <cmath>
#include <cerrno>
#include <cstring>
#include <exception>
#include <iomanip>
#include <limits>
#include <new>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <time.h>
#include <type_traits>
#include <utility>

#include "cuda_status.h"

namespace costm::native {
namespace {

constexpr std::uint64_t kWarmupRequestBit = 1ULL << 63U;
constexpr const char* kLaunchCanarySource =
    "native_high_bit_warmup_cuLaunchKernel_host_api_wall_median";

static_assert(sizeof(RunRequestEvidence) == 72);
static_assert(sizeof(RunSquadEvidence) == 48);
static_assert(std::is_trivially_copyable_v<SquadAuditRecord>);
static_assert(std::is_trivially_copyable_v<RunRequestEvidence>);
static_assert(std::is_trivially_copyable_v<RunSquadEvidence>);

std::uint64_t RawNanoseconds() {
  timespec timestamp{};
  if (clock_gettime(CLOCK_MONOTONIC_RAW, &timestamp) != 0) {
    throw std::system_error(errno, std::generic_category(),
                            "clock_gettime(CLOCK_MONOTONIC_RAW)");
  }
  return static_cast<std::uint64_t>(timestamp.tv_sec) * 1000000000ULL +
         static_cast<std::uint64_t>(timestamp.tv_nsec);
}

double Microseconds(std::uint64_t begin, std::uint64_t end) {
  if (end < begin) throw std::logic_error("CLOCK_MONOTONIC_RAW regressed");
  return static_cast<double>(end - begin) / 1000.0;
}

double SampleMedian(std::vector<double> samples) {
  if (samples.empty()) {
    throw std::logic_error("launch-overhead canary has no warmup samples");
  }
  std::sort(samples.begin(), samples.end());
  const std::size_t middle = samples.size() / 2U;
  if (samples.size() % 2U != 0U) return samples[middle];
  return (samples[middle - 1U] + samples[middle]) / 2.0;
}

std::string JsonString(const std::string& value) {
  std::ostringstream output;
  output << '"';
  for (unsigned char character : value) {
    switch (character) {
      case '"': output << "\\\""; break;
      case '\\': output << "\\\\"; break;
      case '\b': output << "\\b"; break;
      case '\f': output << "\\f"; break;
      case '\n': output << "\\n"; break;
      case '\r': output << "\\r"; break;
      case '\t': output << "\\t"; break;
      default:
        if (character < 0x20) {
          output << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                 << static_cast<unsigned int>(character) << std::dec;
        } else {
          output << static_cast<char>(character);
        }
    }
  }
  output << '"';
  return output.str();
}

std::uint64_t PointerValue(const void* pointer) {
  return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(pointer));
}

std::uint64_t StreamValue(CUstream stream) {
  return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(stream));
}

const char* SquadExecutionKindName(SquadExecutionKind kind) {
  switch (kind) {
    case SquadExecutionKind::kUnrestricted:
      return "unrestricted";
    case SquadExecutionKind::kNsp:
      return "nsp";
    case SquadExecutionKind::kSemiSp:
      return "semi_sp";
    case SquadExecutionKind::kRestricted:
      return "restricted";
  }
  throw std::logic_error("run squad evidence kind is invalid");
}

ResourceCreationCounters Difference(const ResourceCreationCounters& after,
                                    const ResourceCreationCounters& before) {
  const auto subtract = [](std::uint64_t lhs, std::uint64_t rhs) {
    if (lhs < rhs) throw std::logic_error("resource creation counter regressed");
    return lhs - rhs;
  };
  return {
      subtract(after.contexts, before.contexts),
      subtract(after.streams, before.streams),
      subtract(after.events, before.events),
      subtract(after.modules, before.modules),
      subtract(after.function_registrations, before.function_registrations),
      subtract(after.vmm_arenas, before.vmm_arenas),
  };
}

void WriteCounters(std::ostringstream& output,
                   const ResourceCreationCounters& counters) {
  output << "{\"contexts\":" << counters.contexts
         << ",\"events\":" << counters.events
         << ",\"function_registrations\":" << counters.function_registrations
         << ",\"modules\":" << counters.modules
         << ",\"streams\":" << counters.streams
         << ",\"vmm_arenas\":" << counters.vmm_arenas << '}';
}

bool AnyCreations(const ResourceCreationCounters& counters) {
  return counters.contexts != 0 || counters.streams != 0 ||
         counters.events != 0 || counters.modules != 0 ||
         counters.function_registrations != 0 || counters.vmm_arenas != 0;
}

bool UsesUnrestrictedOnlyPolicy(NativeExecutionMode mode) {
  return mode == NativeExecutionMode::kUnrestricted ||
         mode == NativeExecutionMode::kPoolPreservingUnrestricted;
}

bool IsAdaptivePolicy(NativeExecutionMode mode) {
  return mode == NativeExecutionMode::kAdaptive ||
         mode == NativeExecutionMode::kAdaptiveNoSwitch;
}

const char* RequestLaunchPolicy(NativeExecutionMode mode) {
  switch (mode) {
    case NativeExecutionMode::kUnrestricted:
    case NativeExecutionMode::kPoolPreservingUnrestricted:
      return "unrestricted_only";
    case NativeExecutionMode::kAdaptive:
      return "adaptive_nsp_or_restricted_to_unrestricted";
    case NativeExecutionMode::kAdaptiveNoSwitch:
      return "adaptive_nsp_or_unrestricted_prefix_to_suffix";
    case NativeExecutionMode::kRestrictedOnly:
      return "restricted_only";
    case NativeExecutionMode::kSwitch:
      return "restricted_to_unrestricted_switch";
  }
  throw std::logic_error("native execution mode is invalid");
}

const char* ExecutionModeName(NativeExecutionMode mode) {
  switch (mode) {
    case NativeExecutionMode::kSwitch:
      return "switch";
    case NativeExecutionMode::kAdaptive:
      return "adaptive";
    case NativeExecutionMode::kAdaptiveNoSwitch:
      return "adaptive_no_switch";
    case NativeExecutionMode::kRestrictedOnly:
      return "restricted_only";
    case NativeExecutionMode::kUnrestricted:
      return "unrestricted";
    case NativeExecutionMode::kPoolPreservingUnrestricted:
      return "pool_preserving_unrestricted";
  }
  throw std::logic_error("native execution mode is invalid");
}

}  // namespace

std::unique_ptr<NativeExecutor> NativeExecutor::Create(
    ArtifactPlan plan, NativeExecutorConfig config) {
  auto executor = std::unique_ptr<NativeExecutor>(
      new NativeExecutor(std::move(plan), std::move(config)));
  try {
    executor->Initialize();
  } catch (...) {
    executor->CloseNoexcept();
    throw;
  }
  return executor;
}

std::unique_ptr<NativeExecutor> NativeExecutor::CreateVerified(
    VerifiedArtifact artifact, int device_ordinal,
    std::vector<std::uint32_t> restricted_sm_counts, bool high_priority,
    NativeExecutionMode execution_mode) {
  if (execution_mode == NativeExecutionMode::kUnrestricted &&
      !restricted_sm_counts.empty()) {
    throw std::invalid_argument(
        "unrestricted mode must not deploy restricted contexts");
  }
  if (execution_mode != NativeExecutionMode::kUnrestricted &&
      restricted_sm_counts.empty()) {
    throw std::invalid_argument(
        "selected execution mode requires restricted contexts");
  }
  std::vector<ModuleSpec> module_specs;
  for (VerifiedModule& module : artifact.TakeModules()) {
    module_specs.push_back(
        {module.id, module.image.sha256, std::move(module.image.bytes)});
  }
  const std::string model_id = artifact.model_id();
  const std::string manifest_sha256 = artifact.manifest_sha256();
  VerifiedPayload constants = artifact.TakeConstants();
  VerifiedPayload input = artifact.TakeInput();
  VerifiedPayload reference = artifact.TakeReferenceOutput();
  std::vector<VerifiedOutputSlice> output_slices = artifact.TakeOutputSlices();
  const double output_rtol = artifact.rtol();
  const double output_atol = artifact.atol();
  auto executor = Create(
      artifact.TakePlan(),
      {model_id, device_ordinal, std::move(module_specs),
       std::move(restricted_sm_counts), high_priority, execution_mode});
  const auto find_unique = [&](ArenaKind kind, const char* label) {
    const ArenaRecord* found = nullptr;
    for (const ArenaRecord& arena : executor->plan_.arenas()) {
      if (arena.kind != static_cast<std::uint32_t>(kind)) continue;
      if (found != nullptr) throw std::runtime_error(std::string("multiple ") + label);
      found = &arena;
    }
    if (found == nullptr) throw std::runtime_error(std::string("missing ") + label);
    return found->id;
  };
  executor->InitializeArena(find_unique(ArenaKind::kConstant, "constant arena"),
                            constants.bytes.data(), constants.bytes.size());
  executor->InitializeArena(find_unique(ArenaKind::kInput, "input arena"),
                            input.bytes.data(), input.bytes.size());
  executor->reference_output_ = std::move(reference);
  executor->output_slices_ = std::move(output_slices);
  executor->output_rtol_ = output_rtol;
  executor->output_atol_ = output_atol;
  executor->audit_.manifest_sha256 = manifest_sha256;
  return executor;
}

NativeExecutor::NativeExecutor(ArtifactPlan plan, NativeExecutorConfig config)
    : plan_(std::move(plan)),
      config_(std::move(config)),
      owner_thread_id_(std::this_thread::get_id()) {
  if (config_.execution_mode == NativeExecutionMode::kUnrestricted &&
      !config_.restricted_sm_counts.empty()) {
    throw std::invalid_argument(
        "unrestricted mode must not deploy restricted contexts");
  }
  if (config_.execution_mode != NativeExecutionMode::kUnrestricted &&
      config_.restricted_sm_counts.empty()) {
    throw std::invalid_argument(
        "selected execution mode requires restricted contexts");
  }
  execution_mode_ = config_.execution_mode;
}

NativeExecutor::~NativeExecutor() { CloseNoexcept(); }

void NativeExecutor::Initialize() {
  RequireOwnerThread("executor initialization");
  if (config_.model_id.empty()) throw std::invalid_argument("model ID must not be empty");
  if (plan_.arenas().empty()) throw std::invalid_argument("artifact plan has no arenas");
  if (plan_.kernels().empty()) throw std::invalid_argument("artifact plan has no kernels");

  context_pool_ = ModelContextPool::Create(
      config_.model_id, config_.device_ordinal, plan_, config_.modules,
      config_.restricted_sm_counts, config_.high_priority);
  context_pool_->RunSmCanaries();
  arenas_.reserve(plan_.arenas().size());
  initialized_arenas_.assign(plan_.arenas().size(), false);
  for (const ArenaRecord& record : plan_.arenas()) {
    VmmArena arena = VmmArena::Create(context_pool_->device(), record.bytes);
    for (ContextSlot* slot : context_pool_->slots()) {
      arena.RegisterConsumer(slot->context(), slot->stream());
    }
    arena.OpenSubmissions();
    arenas_.push_back(std::move(arena));
  }

  ZeroDeploymentArenas();
  BindLaunches();

  audit_.model_id = config_.model_id;
  audit_.plan_sha256 = plan_.sha256();
  audit_.physical_sm = context_pool_->physical_sm();
  for (const ContextSlot* slot : context_pool_->slots()) {
    audit_.contexts.push_back(
        {slot->id(), slot->is_restricted(), slot->requested_sm(), slot->actual_sm(),
         static_cast<std::uintptr_t>(PointerValue(slot->context())),
         static_cast<std::uintptr_t>(StreamValue(slot->stream())),
         static_cast<std::uint64_t>(slot->module_count()),
         slot->stream_priority()});
  }
  for (const ArenaRecord& record : plan_.arenas()) {
    const VmmArena& arena = arenas_[record.id];
    audit_.arenas.push_back(
        {record.id, record.kind, record.bytes, arena.bytes(), arena.granularity(),
         static_cast<std::uint64_t>(arena.address()),
         arena.allocation_identity()});
  }
  audit_.launch_sequence.reserve(
      std::min(plan_.kernels().size(), kLaunchWitnessPerRequest));
  audit_.squads.reserve(
      std::min(plan_.kernels().size(), kSquadWitnessPerRequest));
  audit_.run.switched_request_witness.reserve(
      2U * kSwitchedRequestWitnessCapacity);
  audit_.run.execution_mode = ExecutionModeName(execution_mode_);
  audit_.launch_overhead_canary.source = kLaunchCanarySource;
  audit_.run.per_context_launch_totals.assign(audit_.contexts.size(), 0);
  audit_.deployment_creations = TotalCreationCounters();
  ready_ = true;
}

void NativeExecutor::ZeroDeploymentArenas() {
  ContextSlot& slot = context_pool_->unrestricted();
  ScopedCurrentContext current(slot.context());
  for (const ArenaRecord& record : plan_.arenas()) {
    const ArenaKind kind = static_cast<ArenaKind>(record.kind);
    if (kind == ArenaKind::kConstant || kind == ArenaKind::kInput) continue;
    arenas_[record.id].AssertConsumerCanLaunch(slot.context(), slot.stream());
    CheckCuda(cuMemsetD8Async(arenas_[record.id].address(), 0, record.bytes,
                             slot.stream()),
              "cuMemsetD8Async(deployment arena)");
    initialized_arenas_[record.id] = true;
  }
  CheckCuda(cuStreamSynchronize(slot.stream()),
            "cuStreamSynchronize(deployment zero)");
}

void NativeExecutor::BindLaunches() {
  static_assert(sizeof(CUdeviceptr) == 8);
  launches_.reserve(plan_.kernels().size());
  for (const LoadedKernel& kernel : plan_.kernels()) {
    BoundLaunch launch;
    launch.kernel_id = kernel.record.id;
    std::copy(std::begin(kernel.record.grid), std::end(kernel.record.grid),
              launch.grid.begin());
    std::copy(std::begin(kernel.record.block), std::end(kernel.record.block),
              launch.block.begin());
    launch.shared_bytes = kernel.record.shared_bytes;
    launch.values.resize(kernel.record.argument_count);
    launch.kernel_params.resize(kernel.record.argument_count, nullptr);
    for (std::uint32_t local = 0; local < kernel.record.argument_count; ++local) {
      const ArgumentRecord& argument =
          plan_.arguments()[kernel.record.argument_first + local];
      auto& storage = launch.values[local];
      storage.fill(0);
      if (argument.kind == static_cast<std::uint8_t>(ArgumentKind::kPointer)) {
        const TensorRecord& tensor = plan_.tensors()[argument.tensor_id];
        const CUdeviceptr pointer = arenas_[tensor.arena_id].address() + tensor.offset +
                                    argument.tensor_offset;
        std::memcpy(storage.data(), &pointer, sizeof(pointer));
      } else {
        std::memcpy(storage.data(), argument.immediate, argument.value_bytes);
      }
    }
    for (std::size_t index = 0; index < launch.values.size(); ++index) {
      launch.kernel_params[index] = launch.values[index].data();
    }
    launches_.push_back(std::move(launch));
  }
}

void NativeExecutor::InitializeArena(std::uint32_t arena_id, const void* source,
                                     std::size_t bytes) {
  RequireOperational();
  if (request_active_) throw std::logic_error("cannot initialize during a request");
  if (arena_id >= plan_.arenas().size()) throw std::out_of_range("arena ID");
  if (source == nullptr || bytes != plan_.arenas()[arena_id].bytes) {
    throw std::invalid_argument("arena initialization requires its exact declared bytes");
  }
  ContextSlot& slot = context_pool_->unrestricted();
  ScopedCurrentContext current(slot.context());
  arenas_[arena_id].AssertConsumerCanLaunch(slot.context(), slot.stream());
  CheckCuda(cuMemcpyHtoDAsync(arenas_[arena_id].address(), source, bytes, slot.stream()),
            "cuMemcpyHtoDAsync(arena initialization)");
  CheckCuda(cuStreamSynchronize(slot.stream()),
            "cuStreamSynchronize(arena initialization)");
  initialized_arenas_[arena_id] = true;
}

std::vector<std::uint8_t> NativeExecutor::ReadArena(std::uint32_t arena_id) {
  RequireOperational();
  if (request_active_) throw std::logic_error("cannot read during a request");
  if (arena_id >= plan_.arenas().size()) throw std::out_of_range("arena ID");
  const std::size_t bytes = plan_.arenas()[arena_id].bytes;
  std::vector<std::uint8_t> result(bytes);
  ContextSlot& slot = context_pool_->unrestricted();
  ScopedCurrentContext current(slot.context());
  arenas_[arena_id].AssertConsumerCanLaunch(slot.context(), slot.stream());
  CheckCuda(cuMemcpyDtoHAsync(result.data(), arenas_[arena_id].address(), bytes,
                             slot.stream()),
            "cuMemcpyDtoHAsync(arena read)");
  CheckCuda(cuStreamSynchronize(slot.stream()), "cuStreamSynchronize(arena read)");
  return result;
}

bool NativeExecutor::OutputMatchesReference() {
  RequireOwnerThread("output validation");
  if (reference_output_.bytes.empty() || output_slices_.empty()) {
    throw std::logic_error("executor has no verified reference output");
  }
  for (const VerifiedOutputSlice& slice : output_slices_) {
    const TensorRecord& tensor = plan_.tensors().at(slice.tensor_id);
    const std::vector<std::uint8_t> arena = ReadArena(tensor.arena_id);
    if (tensor.offset > arena.size() || slice.bytes > arena.size() - tensor.offset ||
        slice.file_offset > reference_output_.bytes.size() ||
        slice.bytes > reference_output_.bytes.size() - slice.file_offset) {
      return false;
    }
    if (slice.bytes % sizeof(float) != 0) return false;
    const auto* observed = reinterpret_cast<const float*>(arena.data() + tensor.offset);
    const auto* expected = reinterpret_cast<const float*>(
        reference_output_.bytes.data() + slice.file_offset);
    for (std::size_t index = 0; index < slice.bytes / sizeof(float); ++index) {
      const float left = observed[index];
      const float right = expected[index];
      if (!std::isfinite(left) || !std::isfinite(right) ||
          std::abs(static_cast<double>(left) - static_cast<double>(right)) >
              output_atol_ + output_rtol_ * std::abs(static_cast<double>(right))) {
        return false;
      }
    }
  }
  return true;
}

void NativeExecutor::AssertRequiredArenasInitialized() const {
  for (const ArenaRecord& record : plan_.arenas()) {
    if (!initialized_arenas_[record.id]) {
      throw std::logic_error("required arena " + std::to_string(record.id) +
                             " has not been initialized");
    }
  }
}

void NativeExecutor::AssertSlotCanLaunch(const ContextSlot& slot) const {
  for (const VmmArena& arena : arenas_) {
    arena.AssertConsumerCanLaunch(slot.context(), slot.stream());
  }
}

ContextSlot& NativeExecutor::SemiSpPrefixSlot(std::size_t restricted_index) {
  return execution_mode_ == NativeExecutionMode::kAdaptiveNoSwitch
             ? context_pool_->unrestricted()
             : context_pool_->restricted(restricted_index);
}

void NativeExecutor::LaunchRange(ContextSlot& slot, std::uint64_t request_id,
                                 std::uint32_t begin, std::uint32_t end,
                                 std::uint64_t* first_launch_api_return_ns) {
  if (begin > end || end > launches_.size()) throw std::out_of_range("kernel range");
  if (begin != active_.launched_kernels ||
      slot.id() >= audit_.run.per_context_launch_totals.size()) {
    ++audit_.run.sequence_violations;
    Poison();
    throw std::logic_error("launch sequence is not contiguous or has an invalid context");
  }
  AssertSlotCanLaunch(slot);
  for (std::uint32_t index = begin; index < end; ++index) {
    if (active_.launched_kernels >= launches_.size()) {
      ++audit_.run.sequence_violations;
      Poison();
      throw std::logic_error("launch sequence exceeds the artifact kernel count");
    }
    BoundLaunch& launch = launches_[index];
    const bool warmup_canary = (request_id & kWarmupRequestBit) != 0U;
    const std::uint64_t launch_begin_ns =
        warmup_canary ? RawNanoseconds() : 0U;
    const CUresult launch_result = cuLaunchKernel(
        slot.function(launch.kernel_id), launch.grid[0], launch.grid[1],
        launch.grid[2], launch.block[0], launch.block[1], launch.block[2],
        launch.shared_bytes, slot.stream(), launch.kernel_params.data(), nullptr);
    const std::uint64_t launch_end_ns =
        warmup_canary ? RawNanoseconds() : 0U;
    CheckCuda(launch_result, "cuLaunchKernel");
    if (first_launch_api_return_ns != nullptr &&
        *first_launch_api_return_ns == 0) {
      *first_launch_api_return_ns = RawNanoseconds();
    }
    if (warmup_canary) {
      const double sample_us = Microseconds(launch_begin_ns, launch_end_ns);
      if (!std::isfinite(sample_us) || sample_us < 0.0) {
        throw std::logic_error("launch-overhead canary produced an invalid sample");
      }
      warmup_launch_api_wall_us_.push_back(sample_us);
      audit_.launch_overhead_canary.warmup_sample_count =
          warmup_launch_api_wall_us_.size();
    } else {
      ++audit_.launch_overhead_canary.measurement_launch_count;
    }
    const LaunchAuditRecord witness =
        {request_id, index, launch.kernel_id, slot.id(), slot.is_restricted()};
    // Keep only a fixed per-request sample.  The complete order is checked
    // below through active_.launched_kernels and direct artifact indexing.
    if (audit_.launch_sequence.size() < kLaunchWitnessPerRequest) {
      audit_.launch_sequence.push_back(witness);
    }
    if (!active_.transition_witness_captured &&
        active_.has_previous_launch &&
        active_.previous_launch.request_id == witness.request_id &&
        active_.previous_launch.restricted && !witness.restricted &&
        active_.previous_launch.ordinal + 1U == witness.ordinal) {
      active_.transition_witness = {active_.previous_launch, witness};
      active_.transition_witness_captured = true;
    }
    active_.previous_launch = witness;
    active_.has_previous_launch = true;
    ++active_.launched_kernels;
    ++audit_.run.per_context_launch_totals[slot.id()];
    if (slot.is_restricted()) {
      ++active_.restricted_launches;
      ++audit_.run.restricted_launches;
    } else {
      ++active_.unrestricted_launches;
      ++audit_.run.unrestricted_launches;
    }
  }
}

void NativeExecutor::RequireOwnerThread(const char* operation) const {
  if (std::this_thread::get_id() != owner_thread_id_) {
    throw std::logic_error(std::string(operation) +
                           " must run on the CUDA owner thread");
  }
}

void NativeExecutor::RequireOperational() const {
  RequireOwnerThread("native executor operation");
  if (poisoned_) throw std::logic_error("executor is terminally poisoned");
  if (!ready_ || closed_) throw std::logic_error("executor is not ready");
}

void NativeExecutor::RequireGeneration(std::uint64_t generation) const {
  RequireOperational();
  if (!request_active_) throw std::logic_error("executor has no active request");
  if (generation == 0 || generation != active_.generation) {
    throw std::invalid_argument("request generation is stale or does not match executor state");
  }
}

void NativeExecutor::RequireRequestToken(RequestToken request) const {
  RequireOperational();
  if (!request_active_) throw std::logic_error("executor has no active request");
  if (request.generation == 0 || request.generation != active_.generation ||
      request.request_id != active_.request_id) {
    throw std::invalid_argument(
        "request token is stale or does not match executor state");
  }
}

void NativeExecutor::RequireSquadToken(SquadToken squad) const {
  RequireRequestToken(squad.request);
  const SemiSpSquad& expected = active_squad_.plan;
  if (squad.generation == 0 || squad.generation != active_squad_.generation ||
      squad.plan.begin_kernel != expected.begin_kernel ||
      squad.plan.split_kernel != expected.split_kernel ||
      squad.plan.end_kernel != expected.end_kernel ||
      squad.plan.restricted_index != expected.restricted_index) {
    throw std::invalid_argument(
        "squad token is stale or does not match executor state");
  }
}

void NativeExecutor::RequireNspSquadToken(NspSquadToken squad) const {
  RequireRequestToken(squad.request);
  const NspSquad& expected = active_nsp_squad_.plan;
  if (squad.generation == 0 ||
      squad.generation != active_nsp_squad_.generation ||
      squad.plan.begin_kernel != expected.begin_kernel ||
      squad.plan.end_kernel != expected.end_kernel) {
    throw std::invalid_argument(
        "NSP squad token is stale or does not match executor state");
  }
}

void NativeExecutor::RequirePhase(RequestPhase phase, const char* operation) const {
  if (request_phase_ != phase) {
    throw std::logic_error(std::string(operation) + " is invalid in the current request phase");
  }
}

bool NativeExecutor::QueryEvent(CUevent event, const char* operation) {
  const CUresult status = cuEventQuery(event);
  if (status == CUDA_ERROR_NOT_READY) return false;
  CheckCuda(status, operation);
  return true;
}

void NativeExecutor::Poison() noexcept {
  poisoned_ = true;
  request_phase_ = RequestPhase::kPoisoned;
  audit_.timing.complete = false;
}

RequestToken NativeExecutor::CurrentRequestToken() const {
  return {active_.generation, active_.request_id};
}

SquadToken NativeExecutor::CurrentSquadToken() const {
  return {CurrentRequestToken(), active_squad_.generation, active_squad_.plan};
}

NspSquadToken NativeExecutor::CurrentNspSquadToken() const {
  return {CurrentRequestToken(), active_nsp_squad_.generation,
          active_nsp_squad_.plan};
}

RequestToken NativeExecutor::BeginRequest(std::uint64_t request_id) {
  RequireOperational();
  if (request_active_ || request_phase_ != RequestPhase::kIdle) {
    throw std::logic_error("executor permits one active request per model");
  }
  if (profiler_active_) {
    throw std::logic_error("cannot begin a request while the profiler is active");
  }
  if (generation_counter_ == std::numeric_limits<std::uint64_t>::max()) {
    throw std::overflow_error("request generation counter exhausted");
  }
  context_pool_->RequireSmCanariesPassed();
  AssertRequiredArenasInitialized();
  if (run_evidence_reserved_ && (request_id & kWarmupRequestBit) == 0U) {
    const RunAuditRecord& run = audit_.run;
    if (run.request_evidence_used >= run.request_evidence_capacity ||
        run.squad_evidence_used > run.squad_evidence_capacity ||
        launches_.size() >
            run.squad_evidence_capacity - run.squad_evidence_used) {
      ++audit_.run.sequence_violations;
      Poison();
      throw std::length_error("run evidence capacity is exhausted");
    }
  }

  ActiveRequest request;
  request.generation = ++generation_counter_;
  request.request_id = request_id;
  request.service_start_ns = RawNanoseconds();
  request.creation_baseline = TotalCreationCounters();
  if (run_evidence_reserved_ && (request_id & kWarmupRequestBit) == 0U) {
    request.run_squad_first =
        static_cast<std::uint32_t>(audit_.run.squad_evidence_used);
  }
  active_ = request;
  active_squad_ = {};
  active_nsp_squad_ = {};
  request_active_ = true;
  request_phase_ = RequestPhase::kSquadReady;
  audit_.launch_sequence.clear();
  audit_.squads.clear();
  audit_.timing = {};
  audit_.measurement_creations = {};
  audit_.timing.generation = active_.generation;
  audit_.timing.request_id = request_id;
  ++audit_.run.requests_started;
  return CurrentRequestToken();
}

void NativeExecutor::SubmitUnrestrictedRange(RequestToken request,
                                              std::uint32_t begin_kernel,
                                              std::uint32_t end_kernel) {
  RequireRequestToken(request);
  RequirePhase(RequestPhase::kSquadReady, "unrestricted-range submit");
  if (!UsesUnrestrictedOnlyPolicy(execution_mode_)) {
    throw std::logic_error(
        "unrestricted-range API requires an unrestricted-only execution policy");
  }
  if (begin_kernel != active_.cursor || begin_kernel >= end_kernel ||
      end_kernel > launches_.size()) {
    throw std::invalid_argument(
        "unrestricted range must be nonempty and begin at the request cursor");
  }
  try {
    ContextSlot& unrestricted_slot = context_pool_->unrestricted();
    ScopedCurrentContext current(unrestricted_slot.context());
    CheckCuda(cuEventRecord(unrestricted_slot.segment_start_event(),
                            unrestricted_slot.stream()),
              "cuEventRecord(unrestricted range start)");
    LaunchRange(unrestricted_slot, active_.request_id, begin_kernel, end_kernel,
                &active_.unrestricted_range_first_launch_api_return_ns);
    CheckCuda(cuEventRecord(unrestricted_slot.segment_end_event(),
                            unrestricted_slot.stream()),
              "cuEventRecord(unrestricted range end)");
    CheckCuda(cuEventRecord(unrestricted_slot.completion_event(),
                            unrestricted_slot.stream()),
              "cuEventRecord(unrestricted range completion)");
    active_.last_suffix_submit_ns = RawNanoseconds();
    active_.unrestricted_range_end = end_kernel;
    request_phase_ = RequestPhase::kUnrestrictedOnlyRunning;
  } catch (...) {
    Poison();
    throw;
  }
}

bool NativeExecutor::PollUnrestrictedRange(RequestToken request) {
  RequireRequestToken(request);
  RequirePhase(RequestPhase::kUnrestrictedOnlyRunning,
               "unrestricted-range poll");
  try {
    ContextSlot& unrestricted_slot = context_pool_->unrestricted();
    ScopedCurrentContext current(unrestricted_slot.context());
    if (!QueryEvent(unrestricted_slot.completion_event(),
                    "cuEventQuery(unrestricted range completion)")) {
      return false;
    }
    if (active_.unrestricted_range_end == launches_.size() &&
        active_.completion_ns == 0) {
      active_.completion_ns = RawNanoseconds();
    }
    float elapsed_ms = 0.0F;
    CheckCuda(cuEventElapsedTime(&elapsed_ms,
                                 unrestricted_slot.segment_start_event(),
                                 unrestricted_slot.segment_end_event()),
              "cuEventElapsedTime(unrestricted range)");
    active_.unrestricted_gpu_us += static_cast<double>(elapsed_ms) * 1000.0;
    if (active_.unrestricted_range_end == launches_.size()) {
      SquadAuditRecord evidence;
      evidence.request_id = active_.request_id;
      evidence.request_generation = active_.generation;
      evidence.execution_kind = SquadExecutionKind::kUnrestricted;
      evidence.end_kernel = static_cast<std::uint32_t>(launches_.size());
      evidence.restricted_context_slot = unrestricted_slot.id();
      evidence.unrestricted_context_slot = unrestricted_slot.id();
      evidence.first_unrestricted_launch_api_return_ns =
          active_.unrestricted_range_first_launch_api_return_ns;
      evidence.unrestricted_gpu_us = active_.unrestricted_gpu_us;
      evidence.complete = true;
      AppendCurrentSquadEvidence(evidence);
    }
    active_.cursor = active_.unrestricted_range_end;
    request_phase_ = active_.cursor == launches_.size()
                         ? RequestPhase::kRequestComplete
                         : RequestPhase::kSquadReady;
    return true;
  } catch (...) {
    Poison();
    throw;
  }
}

void NativeExecutor::SubmitRestrictedRange(RequestToken request,
                                           std::uint32_t begin_kernel,
                                           std::uint32_t end_kernel,
                                           std::size_t restricted_index) {
  RequireRequestToken(request);
  RequirePhase(RequestPhase::kSquadReady, "restricted-range submit");
  if (execution_mode_ != NativeExecutionMode::kRestrictedOnly) {
    throw std::logic_error(
        "restricted-range API requires restricted-only execution mode");
  }
  if (begin_kernel != active_.cursor || begin_kernel >= end_kernel ||
      end_kernel > launches_.size()) {
    throw std::invalid_argument(
        "restricted range must be nonempty and begin at the request cursor");
  }
  try {
    ContextSlot& restricted_slot =
        context_pool_->restricted(restricted_index);
    ScopedCurrentContext current(restricted_slot.context());
    CheckCuda(cuEventRecord(restricted_slot.segment_start_event(),
                            restricted_slot.stream()),
              "cuEventRecord(restricted range start)");
    LaunchRange(restricted_slot, active_.request_id, begin_kernel, end_kernel,
                &active_.restricted_range_first_launch_api_return_ns);
    CheckCuda(cuEventRecord(restricted_slot.segment_end_event(),
                            restricted_slot.stream()),
              "cuEventRecord(restricted range end)");
    CheckCuda(cuEventRecord(restricted_slot.completion_event(),
                            restricted_slot.stream()),
              "cuEventRecord(restricted range completion)");
    active_.last_suffix_submit_ns = RawNanoseconds();
    active_.restricted_range_end = end_kernel;
    active_.restricted_range_index = restricted_index;
    request_phase_ = RequestPhase::kRestrictedOnlyRunning;
  } catch (...) {
    Poison();
    throw;
  }
}

bool NativeExecutor::PollRestrictedRange(RequestToken request) {
  RequireRequestToken(request);
  RequirePhase(RequestPhase::kRestrictedOnlyRunning,
               "restricted-range poll");
  try {
    ContextSlot& restricted_slot =
        context_pool_->restricted(active_.restricted_range_index);
    ScopedCurrentContext current(restricted_slot.context());
    if (!QueryEvent(restricted_slot.completion_event(),
                    "cuEventQuery(restricted range completion)")) {
      return false;
    }
    if (active_.restricted_range_end == launches_.size() &&
        active_.completion_ns == 0) {
      active_.completion_ns = RawNanoseconds();
    }
    float elapsed_ms = 0.0F;
    CheckCuda(cuEventElapsedTime(&elapsed_ms,
                                 restricted_slot.segment_start_event(),
                                 restricted_slot.segment_end_event()),
              "cuEventElapsedTime(restricted range)");
    const double elapsed_us = static_cast<double>(elapsed_ms) * 1000.0;
    active_.restricted_gpu_us += elapsed_us;

    SquadAuditRecord evidence;
    evidence.request_id = active_.request_id;
    evidence.request_generation = active_.generation;
    evidence.execution_kind = SquadExecutionKind::kRestricted;
    evidence.begin_kernel = active_.cursor;
    evidence.end_kernel = active_.restricted_range_end;
    evidence.restricted_context_slot = restricted_slot.id();
    evidence.unrestricted_context_slot = restricted_slot.id();
    evidence.first_unrestricted_launch_api_return_ns =
        active_.restricted_range_first_launch_api_return_ns;
    evidence.restricted_gpu_us = elapsed_us;
    evidence.complete = true;
    AppendCurrentSquadEvidence(evidence);

    active_.cursor = active_.restricted_range_end;
    ++active_.squad_count;
    ++audit_.run.squads_completed;
    request_phase_ = active_.cursor == launches_.size()
                         ? RequestPhase::kRequestComplete
                         : RequestPhase::kSquadReady;
    return true;
  } catch (...) {
    Poison();
    throw;
  }
}

NspSquadToken NativeExecutor::SubmitNspSquad(RequestToken request,
                                             NspSquad squad) {
  RequireRequestToken(request);
  RequirePhase(RequestPhase::kSquadReady, "NSP squad submit");
  if (!IsAdaptivePolicy(execution_mode_)) {
    throw std::logic_error("NSP squad API requires adaptive execution mode");
  }
  if (squad.begin_kernel != active_.cursor ||
      squad.begin_kernel >= squad.end_kernel ||
      squad.end_kernel > launches_.size()) {
    throw std::invalid_argument(
        "NSP squad must be nonempty and begin at the request cursor");
  }
  if (squad_generation_counter_ == std::numeric_limits<std::uint64_t>::max()) {
    throw std::overflow_error("squad generation counter exhausted");
  }
  active_nsp_squad_ = {++squad_generation_counter_, squad, 0.0, 0};
  try {
    ContextSlot& slot = context_pool_->unrestricted();
    ScopedCurrentContext current(slot.context());
    CheckCuda(cuEventRecord(slot.segment_start_event(), slot.stream()),
              "cuEventRecord(NSP squad start)");
    LaunchRange(slot, active_.request_id, squad.begin_kernel, squad.end_kernel,
                &active_nsp_squad_.first_unrestricted_launch_api_return_ns);
    CheckCuda(cuEventRecord(slot.segment_end_event(), slot.stream()),
              "cuEventRecord(NSP squad end)");
    CheckCuda(cuEventRecord(slot.completion_event(), slot.stream()),
              "cuEventRecord(NSP squad completion)");
    active_.last_suffix_submit_ns = RawNanoseconds();
    request_phase_ = RequestPhase::kNspRunning;
    return CurrentNspSquadToken();
  } catch (...) {
    Poison();
    throw;
  }
}

bool NativeExecutor::PollNspSquad(NspSquadToken squad) {
  RequireNspSquadToken(squad);
  RequirePhase(RequestPhase::kNspRunning, "NSP squad poll");
  try {
    ContextSlot& slot = context_pool_->unrestricted();
    ScopedCurrentContext current(slot.context());
    if (!QueryEvent(slot.completion_event(),
                    "cuEventQuery(NSP squad completion)")) {
      return false;
    }
    float elapsed_ms = 0.0F;
    CheckCuda(cuEventElapsedTime(&elapsed_ms, slot.segment_start_event(),
                                 slot.segment_end_event()),
              "cuEventElapsedTime(NSP squad)");
    active_nsp_squad_.unrestricted_gpu_us =
        static_cast<double>(elapsed_ms) * 1000.0;
    active_.unrestricted_gpu_us += active_nsp_squad_.unrestricted_gpu_us;
    const NspSquad plan = active_nsp_squad_.plan;
    SquadAuditRecord evidence;
    evidence.request_id = active_.request_id;
    evidence.request_generation = active_.generation;
    evidence.squad_generation = active_nsp_squad_.generation;
    evidence.execution_kind = SquadExecutionKind::kNsp;
    evidence.begin_kernel = plan.begin_kernel;
    evidence.split_kernel = plan.begin_kernel;
    evidence.end_kernel = plan.end_kernel;
    evidence.restricted_context_slot = slot.id();
    evidence.unrestricted_context_slot = slot.id();
    evidence.first_unrestricted_launch_api_return_ns =
        active_nsp_squad_.first_unrestricted_launch_api_return_ns;
    evidence.unrestricted_gpu_us = active_nsp_squad_.unrestricted_gpu_us;
    evidence.complete = true;
    AppendCurrentSquadEvidence(std::move(evidence));
    active_.cursor = plan.end_kernel;
    ++active_.squad_count;
    ++active_.nsp_squad_count;
    ++audit_.run.squads_completed;
    ++audit_.run.nsp_squads_completed;
    active_nsp_squad_ = {};
    if (active_.cursor == launches_.size()) {
      active_.completion_ns = RawNanoseconds();
      request_phase_ = RequestPhase::kRequestComplete;
    } else {
      request_phase_ = RequestPhase::kSquadReady;
    }
    return true;
  } catch (...) {
    Poison();
    throw;
  }
}

SquadToken NativeExecutor::SubmitRestrictedSegment(RequestToken request,
                                                   SemiSpSquad squad) {
  RequireRequestToken(request);
  RequirePhase(RequestPhase::kSquadReady, "restricted-segment submit");
  if (execution_mode_ != NativeExecutionMode::kSwitch &&
      !IsAdaptivePolicy(execution_mode_)) {
    throw std::logic_error(
        "restricted-segment API requires switch or adaptive execution mode");
  }
  if (squad.begin_kernel != active_.cursor) {
    throw std::invalid_argument("squad begin kernel must equal the request cursor");
  }
  if (squad.begin_kernel >= squad.split_kernel ||
      squad.split_kernel >= squad.end_kernel ||
      squad.end_kernel > launches_.size()) {
    throw std::invalid_argument(
        "Semi-SP squad must contain nonempty restricted and unrestricted segments");
  }
  if (execution_mode_ == NativeExecutionMode::kSwitch &&
      squad.end_kernel < launches_.size() &&
      launches_.size() - squad.end_kernel == 1) {
    throw std::invalid_argument(
        "nonterminal squad must not strand a one-kernel request suffix");
  }
  if (squad_generation_counter_ == std::numeric_limits<std::uint64_t>::max()) {
    throw std::overflow_error("squad generation counter exhausted");
  }
  ContextSlot& prefix_slot = SemiSpPrefixSlot(squad.restricted_index);

  ActiveSquad active_squad;
  active_squad.generation = ++squad_generation_counter_;
  active_squad.plan = squad;
  active_squad.next_unrestricted_kernel = squad.split_kernel;
  active_squad.submitted_end_kernel = squad.split_kernel;
  active_squad_ = active_squad;
  request_phase_ = RequestPhase::kRestrictedRunning;
  if (execution_mode_ != NativeExecutionMode::kAdaptiveNoSwitch &&
      active_.semi_sp_squad_count == 0) {
    ++audit_.run.forced_switch_started;
  }
  if (active_.semi_sp_squad_count == 0) {
    audit_.timing.split_kernel = squad.split_kernel;
    audit_.timing.restricted_context_slot = prefix_slot.id();
  }

  try {
    ScopedCurrentContext current(prefix_slot.context());
    if (squad.begin_kernel != 0 &&
        execution_mode_ != NativeExecutionMode::kAdaptiveNoSwitch) {
      ContextSlot& unrestricted_slot = context_pool_->unrestricted();
      CheckCuda(cuStreamWaitEvent(prefix_slot.stream(),
                                  unrestricted_slot.completion_event(), 0),
                "cuStreamWaitEvent(previous unrestricted segment)");
      active_squad_.prior_unrestricted_wait_enqueued = true;
      ++active_.cross_context_wait_count;
      ++active_.prior_unrestricted_wait_count;
      ++audit_.run.cross_context_waits;
      audit_.timing.cross_context_wait_enqueued = true;
    }
    CheckCuda(cuEventRecord(prefix_slot.segment_start_event(),
                            prefix_slot.stream()),
              "cuEventRecord(Semi-SP prefix start)");
    LaunchRange(prefix_slot, active_.request_id, squad.begin_kernel,
                squad.split_kernel);
    CheckCuda(cuEventRecord(prefix_slot.segment_end_event(),
                            prefix_slot.stream()),
              "cuEventRecord(Semi-SP prefix end)");
    CheckCuda(cuEventRecord(prefix_slot.boundary_event(),
                            prefix_slot.stream()),
              "cuEventRecord(Semi-SP prefix boundary)");
    active_squad_.boundary_submitted_ns = RawNanoseconds();
    return CurrentSquadToken();
  } catch (...) {
    Poison();
    throw;
  }
}

bool NativeExecutor::PollRestricted(SquadToken squad) {
  RequireSquadToken(squad);
  if (request_phase_ != RequestPhase::kRestrictedRunning &&
      request_phase_ != RequestPhase::kUnrestrictedRunning) {
    throw std::logic_error(
        "restricted-segment poll is invalid in the current request phase");
  }
  try {
    ContextSlot& prefix_slot =
        SemiSpPrefixSlot(active_squad_.plan.restricted_index);
    ScopedCurrentContext current(prefix_slot.context());
    if (!QueryEvent(prefix_slot.boundary_event(),
                    "cuEventQuery(Semi-SP prefix boundary)")) {
      return false;
    }
    float elapsed_ms = 0.0F;
    CheckCuda(cuEventElapsedTime(&elapsed_ms,
                                 prefix_slot.segment_start_event(),
                                 prefix_slot.segment_end_event()),
              "cuEventElapsedTime(Semi-SP prefix)");
    active_squad_.restricted_gpu_us = static_cast<double>(elapsed_ms) * 1000.0;
    if (active_squad_.prefix_complete_ns == 0) {
      active_squad_.prefix_complete_ns = RawNanoseconds();
    }
    if (execution_mode_ == NativeExecutionMode::kAdaptiveNoSwitch) {
      active_.unrestricted_gpu_us += active_squad_.restricted_gpu_us;
    } else {
      active_.restricted_gpu_us += active_squad_.restricted_gpu_us;
    }
    active_squad_.restricted_complete = true;
    // The first U chunk may already be queued behind boundary_event.  In that
    // case leave the executor in U-in-flight and only publish the R completion
    // bit; the manager will release the lease without inserting a host gap.
    if (request_phase_ == RequestPhase::kRestrictedRunning) {
      request_phase_ = RequestPhase::kRestrictedComplete;
    }
    return true;
  } catch (...) {
    Poison();
    throw;
  }
}

bool NativeExecutor::SubmitUnrestrictedChunk(SquadToken squad,
                                              std::uint32_t max_kernels) {
  RequireSquadToken(squad);
  const bool queued_behind_restricted =
      request_phase_ == RequestPhase::kRestrictedRunning;
  if (!queued_behind_restricted &&
      request_phase_ != RequestPhase::kRestrictedComplete) {
    throw std::logic_error(
        "unrestricted-segment submit is invalid in the current request phase");
  }
  if (max_kernels == 0) {
    throw std::invalid_argument("unrestricted segment must contain at least one kernel");
  }
  if (active_squad_.next_unrestricted_kernel >= active_squad_.plan.end_kernel) {
    throw std::logic_error("unrestricted segment has no kernels remaining");
  }

  const std::uint32_t remaining =
      active_squad_.plan.end_kernel - active_squad_.next_unrestricted_kernel;
  const std::uint32_t count = std::min(max_kernels, remaining);
  const std::uint32_t end = active_squad_.next_unrestricted_kernel + count;
  try {
    const bool first_suffix =
        active_squad_.first_unrestricted_launch_api_return_ns == 0;
    const bool first_handoff = first_suffix &&
                               execution_mode_ !=
                                   NativeExecutionMode::kAdaptiveNoSwitch;
    ContextSlot& unrestricted_slot = context_pool_->unrestricted();
    const std::uint64_t enter_context_begin_ns = RawNanoseconds();
    ScopedCurrentContext current(unrestricted_slot.context());
    if (first_handoff) {
      ContextSlot& restricted_slot =
          context_pool_->restricted(active_squad_.plan.restricted_index);
      CheckCuda(cuStreamWaitEvent(unrestricted_slot.stream(),
                                  restricted_slot.boundary_event(), 0),
                "cuStreamWaitEvent(cross-context boundary)");
      active_squad_.cross_context_wait_enqueued = true;
      ++active_.cross_context_wait_count;
      ++audit_.run.cross_context_waits;
      audit_.timing.cross_context_wait_enqueued = true;
    }
    CheckCuda(cuEventRecord(unrestricted_slot.segment_start_event(),
                            unrestricted_slot.stream()),
              "cuEventRecord(unrestricted segment start)");
    if (first_suffix) {
      active_squad_.host_handoff_api_wall_us =
          Microseconds(enter_context_begin_ns, RawNanoseconds());
    }
    LaunchRange(unrestricted_slot, active_.request_id,
        active_squad_.next_unrestricted_kernel, end,
        first_suffix
            ? &active_squad_.first_unrestricted_launch_api_return_ns
            : nullptr);
    CheckCuda(cuEventRecord(unrestricted_slot.segment_end_event(),
                            unrestricted_slot.stream()),
              "cuEventRecord(unrestricted segment end)");
    CheckCuda(cuEventRecord(unrestricted_slot.completion_event(),
                            unrestricted_slot.stream()),
              "cuEventRecord(unrestricted segment completion)");
    active_.last_suffix_submit_ns = RawNanoseconds();
    active_squad_.submitted_end_kernel = end;
    request_phase_ = RequestPhase::kUnrestrictedRunning;
    return end == active_squad_.plan.end_kernel;
  } catch (...) {
    Poison();
    throw;
  }
}

void NativeExecutor::SubmitUnrestrictedSegment(SquadToken squad) {
  (void)SubmitUnrestrictedChunk(
      squad, std::numeric_limits<std::uint32_t>::max());
}

void NativeExecutor::CompleteActiveSquad() {
  const SemiSpSquad plan = active_squad_.plan;
  const double boundary_gap_us =
      Microseconds(active_squad_.boundary_submitted_ns,
                   active_squad_.first_unrestricted_launch_api_return_ns);
  ContextSlot& prefix_slot = SemiSpPrefixSlot(plan.restricted_index);
  SquadAuditRecord evidence;
  evidence.request_id = active_.request_id;
  evidence.request_generation = active_.generation;
  evidence.squad_generation = active_squad_.generation;
  evidence.execution_kind = SquadExecutionKind::kSemiSp;
  evidence.begin_kernel = plan.begin_kernel;
  evidence.split_kernel = plan.split_kernel;
  evidence.end_kernel = plan.end_kernel;
  evidence.restricted_context_slot = prefix_slot.id();
  evidence.unrestricted_context_slot = context_pool_->unrestricted().id();
  evidence.boundary_submitted_ns = active_squad_.boundary_submitted_ns;
  evidence.prefix_complete_ns = active_squad_.prefix_complete_ns;
  evidence.first_unrestricted_launch_api_return_ns =
      active_squad_.first_unrestricted_launch_api_return_ns;
  evidence.restricted_gpu_us =
      execution_mode_ == NativeExecutionMode::kAdaptiveNoSwitch
          ? 0.0
          : active_squad_.restricted_gpu_us;
  evidence.unrestricted_gpu_us =
      execution_mode_ == NativeExecutionMode::kAdaptiveNoSwitch
          ? active_squad_.restricted_gpu_us + active_squad_.unrestricted_gpu_us
          : active_squad_.unrestricted_gpu_us;
  evidence.restricted_boundary_to_unrestricted_submit_gap_us = boundary_gap_us;
  evidence.host_handoff_api_wall_us = active_squad_.host_handoff_api_wall_us;
  evidence.prior_unrestricted_wait_enqueued =
      active_squad_.prior_unrestricted_wait_enqueued;
  evidence.cross_context_wait_enqueued =
      active_squad_.cross_context_wait_enqueued;
  evidence.complete = true;
  AppendCurrentSquadEvidence(std::move(evidence));
  active_.restricted_boundary_to_unrestricted_submit_gap_us += boundary_gap_us;
  active_.host_handoff_api_wall_us += active_squad_.host_handoff_api_wall_us;
  active_.cursor = plan.end_kernel;
  ++active_.squad_count;
  ++active_.semi_sp_squad_count;
  ++audit_.run.squads_completed;
  ++audit_.run.semi_sp_squads_completed;
  active_squad_ = {};
  if (active_.cursor == launches_.size()) {
    if (active_.completion_ns == 0) {
      ++audit_.run.sequence_violations;
      Poison();
      throw std::logic_error("final completion event was not timestamped");
    }
    request_phase_ = RequestPhase::kRequestComplete;
  } else {
    request_phase_ = RequestPhase::kSquadReady;
  }
}

void NativeExecutor::AppendCurrentSquadEvidence(SquadAuditRecord record) {
  RunAuditRecord& run = audit_.run;
  if (!record.complete || record.request_id != active_.request_id ||
      record.request_generation != active_.generation ||
      record.begin_kernel != active_.evidence_kernel_cursor ||
      record.begin_kernel >= record.end_kernel ||
      record.end_kernel > launches_.size() ||
      record.first_unrestricted_launch_api_return_ns <
          active_.service_start_ns) {
    ++run.sequence_violations;
    Poison();
    throw std::logic_error("current squad evidence identity or range is invalid");
  }
  RunSquadEvidence target;
  target.boundary_submitted_ns = record.boundary_submitted_ns;
  target.prefix_complete_ns = record.prefix_complete_ns;
  target.first_unrestricted_launch_api_return_ns =
      record.first_unrestricted_launch_api_return_ns;
  target.begin_kernel = record.begin_kernel;
  target.split_kernel = record.split_kernel;
  target.end_kernel = record.end_kernel;
  target.first_context_slot = record.restricted_context_slot;
  target.second_context_slot = record.unrestricted_context_slot;
  target.kind = record.execution_kind;
  target.prior_unrestricted_wait_enqueued =
      record.prior_unrestricted_wait_enqueued;
  target.cross_context_wait_enqueued = record.cross_context_wait_enqueued;

  if (record.execution_kind == SquadExecutionKind::kUnrestricted) {
    if (!UsesUnrestrictedOnlyPolicy(execution_mode_) ||
        record.begin_kernel != 0 || record.end_kernel != launches_.size() ||
        record.split_kernel != 0 || record.restricted_context_slot != 0 ||
        record.unrestricted_context_slot != 0 ||
        record.boundary_submitted_ns != 0 || record.prefix_complete_ns != 0 ||
        record.first_unrestricted_launch_api_return_ns == 0 ||
        record.cross_context_wait_enqueued ||
        record.prior_unrestricted_wait_enqueued) {
      ++run.sequence_violations;
      Poison();
      throw std::logic_error("unrestricted run evidence is invalid");
    }
    target.context_count = 1;
  } else if (record.execution_kind == SquadExecutionKind::kNsp) {
    if (!IsAdaptivePolicy(execution_mode_) ||
        record.restricted_context_slot != 0 ||
        record.unrestricted_context_slot != 0 ||
        record.split_kernel != record.begin_kernel ||
        record.boundary_submitted_ns != 0 || record.prefix_complete_ns != 0 ||
        record.first_unrestricted_launch_api_return_ns == 0 ||
        record.cross_context_wait_enqueued ||
        record.prior_unrestricted_wait_enqueued) {
      ++run.sequence_violations;
      Poison();
      throw std::logic_error("NSP run evidence is invalid");
    }
    target.context_count = 1;
  } else if (record.execution_kind == SquadExecutionKind::kSemiSp) {
    const bool no_switch =
        execution_mode_ == NativeExecutionMode::kAdaptiveNoSwitch;
    if (UsesUnrestrictedOnlyPolicy(execution_mode_) ||
        record.begin_kernel >= record.split_kernel ||
        record.split_kernel >= record.end_kernel ||
        record.unrestricted_context_slot != 0 ||
        record.boundary_submitted_ns == 0 ||
        record.prefix_complete_ns < record.boundary_submitted_ns ||
        record.first_unrestricted_launch_api_return_ns <
            record.boundary_submitted_ns ||
        record.prior_unrestricted_wait_enqueued !=
            (!no_switch && record.begin_kernel != 0) ||
        (no_switch ? record.restricted_context_slot != 0 ||
                         record.cross_context_wait_enqueued
                   : record.restricted_context_slot == 0 ||
                         !record.cross_context_wait_enqueued)) {
      ++run.sequence_violations;
      Poison();
      throw std::logic_error("Semi-SP run evidence is invalid");
    }
    target.context_count = no_switch ? 1 : 2;
  } else if (record.execution_kind == SquadExecutionKind::kRestricted) {
    if (execution_mode_ != NativeExecutionMode::kRestrictedOnly ||
        record.split_kernel != 0 || record.restricted_context_slot == 0 ||
        record.unrestricted_context_slot != record.restricted_context_slot ||
        record.boundary_submitted_ns != 0 || record.prefix_complete_ns != 0 ||
        record.first_unrestricted_launch_api_return_ns == 0 ||
        record.cross_context_wait_enqueued ||
        record.prior_unrestricted_wait_enqueued ||
        record.unrestricted_gpu_us != 0.0 || record.restricted_gpu_us <= 0.0) {
      ++run.sequence_violations;
      Poison();
      throw std::logic_error("restricted run evidence is invalid");
    }
    target.context_count = 1;
  } else {
    ++run.sequence_violations;
    Poison();
    throw std::logic_error("run squad evidence kind is invalid");
  }

  if (run_evidence_reserved_ &&
      (active_.request_id & kWarmupRequestBit) == 0U) {
    if (run.squad_evidence_used >= run.squad_evidence.size()) {
      ++run.sequence_violations;
      Poison();
      throw std::length_error("run squad evidence capacity is exhausted");
    }
    run.squad_evidence[static_cast<std::size_t>(run.squad_evidence_used)] =
        target;
    ++run.squad_evidence_used;
  }
  active_.evidence_kernel_cursor = record.end_kernel;
  ++active_.run_squad_count;

  // The full record is already in the fixed run array. Keep only a bounded
  // last-request witness for the legacy top-level audit view.
  if (audit_.squads.size() < kSquadWitnessPerRequest) {
    if (audit_.squads.size() >= audit_.squads.capacity()) {
      ++run.sequence_violations;
      Poison();
      throw std::length_error("squad witness capacity is exhausted");
    }
    audit_.squads.push_back(record);
  }
}

void NativeExecutor::AppendRunEvidence(std::uint64_t restricted_launches,
                                       std::uint64_t unrestricted_launches) {
  if (!run_evidence_reserved_ ||
      (active_.request_id & kWarmupRequestBit) != 0U) {
    return;
  }
  RunAuditRecord& run = audit_.run;
  const std::uint32_t squad_count = active_.run_squad_count;
  if (run.request_evidence_used >= run.request_evidence.size() ||
      run.squad_evidence_used !=
          static_cast<std::uint64_t>(active_.run_squad_first) + squad_count) {
    ++run.sequence_violations;
    Poison();
    throw std::length_error("run evidence capacity is exhausted");
  }
  if (active_.service_start_ns == 0 || active_.completion_ns == 0 ||
      active_.completion_ns < active_.service_start_ns) {
    ++run.sequence_violations;
    Poison();
    throw std::logic_error("run request evidence timestamps are invalid");
  }

  if (active_.evidence_kernel_cursor != launches_.size() || squad_count == 0) {
    ++run.sequence_violations;
    Poison();
    throw std::logic_error("run squad evidence does not cover the request");
  }

  RunRequestEvidence& request =
      run.request_evidence[static_cast<std::size_t>(run.request_evidence_used)];
  request = {};
  request.request_id = active_.request_id;
  request.request_generation = active_.generation;
  request.request_start_ns = active_.service_start_ns;
  request.request_complete_ns = active_.completion_ns;
  request.restricted_launches = restricted_launches;
  request.unrestricted_launches = unrestricted_launches;
  request.squad_first = active_.run_squad_first;
  request.squad_count = squad_count;
  request.nsp_squad_count = active_.nsp_squad_count;
  request.semi_sp_squad_count = active_.semi_sp_squad_count;
  request.cross_context_wait_count = active_.cross_context_wait_count;
  request.switched = restricted_launches != 0 && unrestricted_launches != 0;
  request.complete = true;
  ++run.request_evidence_used;
}

bool NativeExecutor::PollUnrestrictedChunk(SquadToken squad) {
  RequireSquadToken(squad);
  RequirePhase(RequestPhase::kUnrestrictedRunning,
               "unrestricted-segment poll");
  try {
    ContextSlot& unrestricted_slot = context_pool_->unrestricted();
    ScopedCurrentContext current(unrestricted_slot.context());
    if (!QueryEvent(unrestricted_slot.completion_event(),
                    "cuEventQuery(unrestricted segment completion)")) {
      return false;
    }
    if (active_squad_.submitted_end_kernel == active_squad_.plan.end_kernel &&
        active_squad_.plan.end_kernel == launches_.size() &&
        active_.completion_ns == 0) {
      active_.completion_ns = RawNanoseconds();
    }
    float elapsed_ms = 0.0F;
    CheckCuda(cuEventElapsedTime(&elapsed_ms,
                                 unrestricted_slot.segment_start_event(),
                                 unrestricted_slot.segment_end_event()),
              "cuEventElapsedTime(unrestricted segment)");
    const double elapsed_us = static_cast<double>(elapsed_ms) * 1000.0;
    active_squad_.unrestricted_gpu_us += elapsed_us;
    active_.unrestricted_gpu_us += elapsed_us;
    active_squad_.next_unrestricted_kernel =
        active_squad_.submitted_end_kernel;
    if (active_squad_.next_unrestricted_kernel ==
        active_squad_.plan.end_kernel) {
      CompleteActiveSquad();
    } else {
      request_phase_ = RequestPhase::kRestrictedComplete;
    }
    return true;
  } catch (...) {
    Poison();
    throw;
  }
}

bool NativeExecutor::PollUnrestricted(SquadToken squad) {
  return PollUnrestrictedChunk(squad);
}

bool NativeExecutor::RequestHasMore(RequestToken request) const {
  RequireRequestToken(request);
  return active_.cursor < launches_.size();
}

std::uint32_t NativeExecutor::KernelCursor(RequestToken request) const {
  RequireRequestToken(request);
  return active_.cursor;
}

RequestTimingRecord NativeExecutor::FinishRequest(RequestToken request) {
  RequireRequestToken(request);
  RequirePhase(RequestPhase::kRequestComplete, "request finish");
  try {
    audit_.timing.host_schedule_submit_span_us =
        Microseconds(active_.service_start_ns, active_.last_suffix_submit_ns);
    audit_.timing.service_wall_us =
        Microseconds(active_.service_start_ns, active_.completion_ns);
    audit_.timing.restricted_gpu_us = active_.restricted_gpu_us;
    audit_.timing.unrestricted_gpu_us = active_.unrestricted_gpu_us;
    audit_.timing.restricted_boundary_to_unrestricted_submit_gap_us =
        active_.restricted_boundary_to_unrestricted_submit_gap_us;
    audit_.timing.host_handoff_api_wall_us = active_.host_handoff_api_wall_us;
    audit_.timing.squad_count = active_.squad_count;
    audit_.timing.cross_context_wait_count = active_.cross_context_wait_count;

    const std::uint64_t restricted_launches = active_.restricted_launches;
    const std::uint64_t unrestricted_launches = active_.unrestricted_launches;
    // LaunchRange and direct flat-evidence append validate every ordinal and
    // squad as it completes. Finish only seals counters for this request.
    bool valid_sequence = active_.launched_kernels == launches_.size() &&
                          active_.evidence_kernel_cursor == launches_.size();
    if (UsesUnrestrictedOnlyPolicy(execution_mode_)) {
      valid_sequence = valid_sequence && restricted_launches == 0 &&
                       unrestricted_launches == launches_.size() &&
                       active_.cross_context_wait_count == 0 &&
                       active_.squad_count == 0 &&
                       active_.run_squad_count == 1;
    } else if (execution_mode_ == NativeExecutionMode::kRestrictedOnly) {
      valid_sequence = valid_sequence &&
                       restricted_launches == launches_.size() &&
                       unrestricted_launches == 0 &&
                       active_.cross_context_wait_count == 0 &&
                       active_.squad_count == 1 &&
                       active_.run_squad_count == 1;
    } else if (execution_mode_ == NativeExecutionMode::kSwitch) {
      valid_sequence = valid_sequence && active_.squad_count > 0 &&
                       active_.run_squad_count == active_.squad_count &&
                       active_.nsp_squad_count == 0 &&
                       active_.semi_sp_squad_count == active_.squad_count &&
                       restricted_launches > 0 &&
                       unrestricted_launches > 0 &&
                       active_.cross_context_wait_count ==
                           active_.semi_sp_squad_count +
                               active_.prior_unrestricted_wait_count;
    } else if (execution_mode_ == NativeExecutionMode::kAdaptiveNoSwitch) {
      valid_sequence = valid_sequence && active_.squad_count > 0 &&
                       active_.run_squad_count == active_.squad_count &&
                       active_.nsp_squad_count + active_.semi_sp_squad_count ==
                           active_.squad_count &&
                       restricted_launches == 0 &&
                       unrestricted_launches == launches_.size() &&
                       active_.cross_context_wait_count == 0;
    } else {
      valid_sequence = valid_sequence && active_.squad_count > 0 &&
                       active_.run_squad_count == active_.squad_count &&
                       active_.nsp_squad_count + active_.semi_sp_squad_count ==
                           active_.squad_count &&
                       active_.cross_context_wait_count ==
                           active_.semi_sp_squad_count +
                               active_.prior_unrestricted_wait_count;
    }
    if (!valid_sequence) {
      ++audit_.run.sequence_violations;
      throw std::logic_error(
          UsesUnrestrictedOnlyPolicy(execution_mode_)
              ? "completed request failed unrestricted-only sequence audit"
              : execution_mode_ == NativeExecutionMode::kRestrictedOnly
                    ? "completed request failed restricted-only sequence audit"
                    : "completed request failed forced-switch sequence audit");
    }

    if (restricted_launches != 0 && unrestricted_launches != 0) {
      if (!active_.transition_witness_captured ||
          !active_.transition_witness[0].restricted ||
          active_.transition_witness[1].restricted ||
          active_.transition_witness[0].request_id != active_.request_id ||
          active_.transition_witness[1].request_id != active_.request_id ||
          active_.transition_witness[0].ordinal + 1U !=
              active_.transition_witness[1].ordinal) {
        ++audit_.run.sequence_violations;
        throw std::logic_error(
            "switched request lacks an adjacent R-to-U launch witness");
      }
      ++audit_.run.switched_requests;
      if (audit_.run.switched_request_witness_requests <
              kSwitchedRequestWitnessCapacity &&
          audit_.run.switched_request_witness.size() + 2U <=
              audit_.run.switched_request_witness.capacity()) {
        audit_.run.switched_request_witness.push_back(
            active_.transition_witness[0]);
        audit_.run.switched_request_witness.push_back(
            active_.transition_witness[1]);
        ++audit_.run.switched_request_witness_requests;
      }
    }

    try {
      audit_.measurement_creations =
          Difference(TotalCreationCounters(), active_.creation_baseline);
    } catch (...) {
      ++audit_.run.measurement_creation_violations;
      throw;
    }
    if (AnyCreations(audit_.measurement_creations)) {
      ++audit_.run.measurement_creation_violations;
      throw std::logic_error("measurement path created CUDA or VMM resources");
    }
    audit_.timing.complete = true;
    AppendRunEvidence(restricted_launches, unrestricted_launches);
    ++audit_.run.requests_completed;
    if (execution_mode_ == NativeExecutionMode::kSwitch ||
        (execution_mode_ == NativeExecutionMode::kAdaptive &&
         active_.semi_sp_squad_count != 0)) {
      ++audit_.run.forced_switch_completed;
    }
    const RequestTimingRecord result = audit_.timing;
    active_ = {};
    active_squad_ = {};
    active_nsp_squad_ = {};
    request_active_ = false;
    request_phase_ = RequestPhase::kIdle;
    return result;
  } catch (...) {
    Poison();
    throw;
  }
}

RequestTimingRecord NativeExecutor::RunSquadSwitch(
    std::uint64_t request_id, std::size_t restricted_index,
    std::uint32_t split_kernel) {
  return CompleteUnrestrictedSuffix(
      SubmitRestrictedPrefix(request_id, restricted_index, split_kernel));
}

RequestTimingRecord NativeExecutor::RunRestrictedRequest(
    std::uint64_t request_id, std::size_t restricted_index) {
  const RequestToken request = BeginRequest(request_id);
  SubmitRestrictedRange(request, 0,
                        static_cast<std::uint32_t>(launches_.size()),
                        restricted_index);
  while (!PollRestrictedRange(request)) std::this_thread::yield();
  return FinishRequest(request);
}

std::uint64_t NativeExecutor::BeginRestrictedPrefix(
    std::uint64_t request_id, std::size_t restricted_index,
    std::uint32_t split_kernel) {
  RequireOwnerThread("restricted-prefix submit");
  if (split_kernel == 0 || split_kernel >= launches_.size()) {
    throw std::invalid_argument(
        "split kernel must leave nonempty restricted and unrestricted segments");
  }
  const RequestToken request = BeginRequest(request_id);
  SubmitRestrictedSegment(
      request,
      {0, split_kernel, static_cast<std::uint32_t>(launches_.size()),
       restricted_index});
  return request.generation;
}

bool NativeExecutor::PollRestrictedPrefix(std::uint64_t generation) {
  RequireGeneration(generation);
  return PollRestricted(CurrentSquadToken());
}

bool NativeExecutor::HasMore(std::uint64_t generation) const {
  RequireGeneration(generation);
  return RequestHasMore(CurrentRequestToken());
}

void NativeExecutor::SubmitUnrestrictedSquad(std::uint64_t generation,
                                              std::uint32_t max_kernels) {
  RequireGeneration(generation);
  (void)SubmitUnrestrictedChunk(CurrentSquadToken(), max_kernels);
}

bool NativeExecutor::PollUnrestrictedSquad(std::uint64_t generation) {
  RequireGeneration(generation);
  return PollUnrestrictedChunk(CurrentSquadToken());
}

RequestTimingRecord NativeExecutor::Finish(std::uint64_t generation) {
  RequireGeneration(generation);
  return FinishRequest(CurrentRequestToken());
}

PendingSquadSwitch NativeExecutor::SubmitRestrictedPrefix(
    std::uint64_t request_id, std::size_t restricted_index,
    std::uint32_t split_kernel) {
  const std::uint64_t generation =
      BeginRestrictedPrefix(request_id, restricted_index, split_kernel);
  return {request_id, restricted_index, split_kernel, active_.service_start_ns,
          active_squad_.boundary_submitted_ns, generation};
}

RequestTimingRecord NativeExecutor::CompleteUnrestrictedSuffix(
    PendingSquadSwitch pending) {
  RequireGeneration(pending.generation);
  const SemiSpSquad& squad = active_squad_.plan;
  if (pending.request_id != active_.request_id ||
      pending.split_kernel != squad.split_kernel ||
      pending.restricted_index != squad.restricted_index ||
      pending.service_start_ns != active_.service_start_ns ||
      pending.boundary_submitted_ns != active_squad_.boundary_submitted_ns) {
    throw std::invalid_argument("pending squad switch does not match executor state");
  }

  while (!PollRestrictedPrefix(pending.generation)) std::this_thread::yield();
  while (HasMore(pending.generation)) {
    SubmitUnrestrictedSquad(pending.generation,
                            std::numeric_limits<std::uint32_t>::max());
    while (!PollUnrestrictedSquad(pending.generation)) std::this_thread::yield();
  }
  return Finish(pending.generation);
}

ResourceCreationCounters NativeExecutor::TotalCreationCounters() const {
  ResourceCreationCounters result = context_pool_->creation_counters();
  result.vmm_arenas = arenas_.size();
  return result;
}

NativeLaunchOverheadCanary NativeExecutor::ReadLaunchOverheadCanary() {
  RequireOperational();
  if (request_active_ || request_phase_ != RequestPhase::kIdle) {
    throw std::logic_error(
        "cannot read launch-overhead canary during a request");
  }
  audit_.launch_overhead_canary.launch_overhead_us =
      SampleMedian(warmup_launch_api_wall_us_);
  audit_.launch_overhead_canary.warmup_sample_count =
      warmup_launch_api_wall_us_.size();
  if (!std::isfinite(audit_.launch_overhead_canary.launch_overhead_us) ||
      audit_.launch_overhead_canary.launch_overhead_us <= 0.0 ||
      audit_.launch_overhead_canary.measurement_sample_count != 0) {
    throw std::logic_error("launch-overhead canary contract is invalid");
  }
  return audit_.launch_overhead_canary;
}

void NativeExecutor::ReserveRunEvidence(std::size_t request_capacity,
                                        std::size_t squad_capacity) {
  RequireOperational();
  if (request_active_ || request_phase_ != RequestPhase::kIdle) {
    throw std::logic_error("cannot reserve run evidence during a request");
  }
  if (profiler_active_) {
    throw std::logic_error("cannot reserve run evidence while the profiler is active");
  }
  if (run_evidence_reserved_) {
    throw std::logic_error("run evidence was already reserved");
  }
  if (request_capacity == 0 || squad_capacity < request_capacity ||
      request_capacity > std::numeric_limits<std::uint32_t>::max() ||
      squad_capacity > std::numeric_limits<std::uint32_t>::max()) {
    throw std::length_error("run evidence capacity is invalid");
  }
  if (request_capacity >
      kMaxRunEvidenceBytes / sizeof(RunRequestEvidence)) {
    throw std::length_error("run request evidence exceeds the byte cap");
  }
  const std::uint64_t request_bytes =
      static_cast<std::uint64_t>(request_capacity) *
      sizeof(RunRequestEvidence);
  if (squad_capacity >
      (kMaxRunEvidenceBytes - request_bytes) / sizeof(RunSquadEvidence)) {
    throw std::length_error("run squad evidence exceeds the byte cap");
  }
  const std::uint64_t squad_bytes =
      static_cast<std::uint64_t>(squad_capacity) * sizeof(RunSquadEvidence);
  try {
    std::vector<RunRequestEvidence> requests(request_capacity);
    std::vector<RunSquadEvidence> squads(squad_capacity);
    audit_.run.request_evidence = std::move(requests);
    audit_.run.squad_evidence = std::move(squads);
  } catch (const std::bad_alloc&) {
    throw std::runtime_error("run evidence allocation failed before measurement");
  }
  audit_.run.request_evidence_capacity = request_capacity;
  audit_.run.request_evidence_used = 0;
  audit_.run.squad_evidence_capacity = squad_capacity;
  audit_.run.squad_evidence_used = 0;
  audit_.run.evidence_reserved_bytes = request_bytes + squad_bytes;
  run_evidence_reserved_ = true;
}

void NativeExecutor::ResetRunAuditCounters() {
  audit_.run.requests_started = 0;
  audit_.run.requests_completed = 0;
  audit_.run.forced_switch_started = 0;
  audit_.run.forced_switch_completed = 0;
  audit_.run.squads_completed = 0;
  audit_.run.nsp_squads_completed = 0;
  audit_.run.semi_sp_squads_completed = 0;
  audit_.run.cross_context_waits = 0;
  audit_.run.restricted_launches = 0;
  audit_.run.unrestricted_launches = 0;
  audit_.run.measurement_creation_violations = 0;
  audit_.run.sequence_violations = 0;
  audit_.run.switched_requests = 0;
  audit_.run.switched_request_witness_requests = 0;
  audit_.run.switched_request_witness.clear();
  audit_.run.request_evidence_used = 0;
  audit_.run.squad_evidence_used = 0;
  std::fill(audit_.run.per_context_launch_totals.begin(),
            audit_.run.per_context_launch_totals.end(), 0);
}

void NativeExecutor::ResetRunAudit() {
  RequireOperational();
  if (request_active_ || request_phase_ != RequestPhase::kIdle) {
    throw std::logic_error("cannot reset run audit during a request");
  }
  if (profiler_active_) {
    throw std::logic_error("cannot reset run audit while the profiler is active");
  }
  if (!run_evidence_reserved_) {
    throw std::logic_error("run evidence must be reserved before reset");
  }
  audit_.run.requests_started = 0;
  audit_.run.requests_completed = 0;
  audit_.run.forced_switch_started = 0;
  audit_.run.forced_switch_completed = 0;
  audit_.run.squads_completed = 0;
  audit_.run.nsp_squads_completed = 0;
  audit_.run.semi_sp_squads_completed = 0;
  audit_.run.cross_context_waits = 0;
  audit_.run.restricted_launches = 0;
  audit_.run.unrestricted_launches = 0;
  audit_.run.measurement_creation_violations = 0;
  audit_.run.sequence_violations = 0;
  audit_.run.switched_requests = 0;
  audit_.run.switched_request_witness_requests = 0;
  audit_.run.switched_request_witness.clear();
  audit_.run.request_evidence_used = 0;
  audit_.run.squad_evidence_used = 0;
  std::fill(audit_.run.per_context_launch_totals.begin(),
            audit_.run.per_context_launch_totals.end(), 0);
}

void NativeExecutor::ResetOnlineRunAudit() {
  RequireOperational();
  if (request_active_ || request_phase_ != RequestPhase::kIdle) {
    throw std::logic_error("cannot reset online audit during a request");
  }
  if (profiler_active_ || run_evidence_reserved_) {
    throw std::logic_error(
        "online audit reset requires an unreserved idle executor");
  }
  ResetRunAuditCounters();
}

std::string NativeExecutor::AuditJson() const {
  std::ostringstream output;
  output << std::fixed << std::setprecision(3);
  output << "{\"arenas\":[";
  for (std::size_t index = 0; index < audit_.arenas.size(); ++index) {
    if (index != 0) output << ',';
    const ArenaAuditRecord& arena = audit_.arenas[index];
    output << "{\"arena_id\":" << arena.arena_id << ",\"declared_bytes\":"
           << arena.declared_bytes << ",\"granularity\":" << arena.granularity
           << ",\"kind\":" << arena.kind << ",\"mapped_bytes\":"
           << arena.mapped_bytes << ",\"physical_allocation_identity\":"
           << arena.physical_allocation_identity << ",\"virtual_address\":"
           << arena.virtual_address << '}';
  }
  output << "],\"contexts\":[";
  for (std::size_t index = 0; index < audit_.contexts.size(); ++index) {
    if (index != 0) output << ',';
    const ContextAuditRecord& context = audit_.contexts[index];
    output << "{\"actual_sm\":" << context.actual_sm << ",\"context_handle\":"
           << context.context_handle << ",\"module_count\":" << context.module_count
           << ",\"requested_sm\":" << context.requested_sm << ",\"restricted\":"
           << (context.restricted ? "true" : "false") << ",\"slot_id\":"
           << context.slot_id << ",\"stream_handle\":" << context.stream_handle
           << ",\"stream_priority\":" << context.stream_priority << '}';
  }
  output << "],\"creation_counters\":{\"deployment\":";
  WriteCounters(output, audit_.deployment_creations);
  output << ",\"measurement\":";
  WriteCounters(output, audit_.measurement_creations);
  output << "},\"execution_policy\":{\"context_pool_layout\":"
         << JsonString(execution_mode_ == NativeExecutionMode::kUnrestricted
                           ? "unrestricted_only"
                           : "unrestricted_plus_all_restricted")
         << ",\"pool_preserving_ablation\":"
         << (execution_mode_ ==
                     NativeExecutionMode::kPoolPreservingUnrestricted
                 ? "true"
                 : "false")
         << ",\"request_launch_policy\":"
         << JsonString(RequestLaunchPolicy(execution_mode_))
         << "},\"launch_sequence\":[";
  for (std::size_t index = 0; index < audit_.launch_sequence.size(); ++index) {
    if (index != 0) output << ',';
    const LaunchAuditRecord& launch = audit_.launch_sequence[index];
    output << "{\"context_slot\":" << launch.context_slot << ",\"kernel_id\":"
           << launch.kernel_id << ",\"ordinal\":" << launch.ordinal
           << ",\"request_id\":" << launch.request_id << ",\"restricted\":"
           << (launch.restricted ? "true" : "false") << '}';
  }
  output << "],\"squads\":[";
  for (std::size_t index = 0; index < audit_.squads.size(); ++index) {
    if (index != 0) output << ',';
    const SquadAuditRecord& squad = audit_.squads[index];
    output << "{\"begin_kernel\":" << squad.begin_kernel
           << ",\"boundary_submitted_ns\":"
           << squad.boundary_submitted_ns
           << ",\"complete\":" << (squad.complete ? "true" : "false")
           << ",\"cpu_boundary_submit_gap_us\":"
           << squad.restricted_boundary_to_unrestricted_submit_gap_us
           << ",\"restricted_boundary_to_unrestricted_submit_gap_us\":"
           << squad.restricted_boundary_to_unrestricted_submit_gap_us
           << ",\"host_handoff_api_wall_us\":"
           << squad.host_handoff_api_wall_us
           << ",\"first_unrestricted_launch_api_return_ns\":"
           << squad.first_unrestricted_launch_api_return_ns
           << ",\"cross_context_wait_enqueued\":"
           << (squad.cross_context_wait_enqueued ? "true" : "false")
           << ",\"end_kernel\":" << squad.end_kernel
           << ",\"execution_kind\":"
           << JsonString(SquadExecutionKindName(squad.execution_kind))
           << ",\"prior_unrestricted_wait_enqueued\":"
           << (squad.prior_unrestricted_wait_enqueued ? "true" : "false")
           << ",\"request_id\":" << squad.request_id
           << ",\"request_generation\":" << squad.request_generation
           << ",\"prefix_complete_ns\":" << squad.prefix_complete_ns
           << ",\"restricted_context_slot\":"
           << squad.restricted_context_slot
           << ",\"restricted_gpu_us\":" << squad.restricted_gpu_us
           << ",\"split_kernel\":" << squad.split_kernel
           << ",\"squad_generation\":" << squad.squad_generation
           << ",\"unrestricted_gpu_us\":" << squad.unrestricted_gpu_us
           << ",\"unrestricted_context_slot\":"
           << squad.unrestricted_context_slot
           << '}';
  }
  const RequestTimingRecord& timing = audit_.timing;
  output << "],\"launch_overhead_canary\":{\"launch_overhead_us\":"
         << audit_.launch_overhead_canary.launch_overhead_us
         << ",\"measurement_launch_count\":"
         << audit_.launch_overhead_canary.measurement_launch_count
         << ",\"measurement_sample_count\":"
         << audit_.launch_overhead_canary.measurement_sample_count
         << ",\"source\":"
         << JsonString(audit_.launch_overhead_canary.source)
         << ",\"warmup_sample_count\":"
         << audit_.launch_overhead_canary.warmup_sample_count
         << "},\"model_id\":" << JsonString(audit_.model_id)
         << ",\"manifest_sha256\":" << JsonString(audit_.manifest_sha256)
         << ",\"physical_sm\":" << audit_.physical_sm
         << ",\"plan_sha256\":" << JsonString(audit_.plan_sha256)
         << ",\"run\":{\"cross_context_waits\":"
         << audit_.run.cross_context_waits
         << ",\"execution_mode\":" << JsonString(audit_.run.execution_mode)
         << ",\"forced_switch_started\":"
         << audit_.run.forced_switch_started
         << ",\"forced_switch_completed\":"
         << audit_.run.forced_switch_completed
         << ",\"forced_switch_success_rate\":"
         << (audit_.run.forced_switch_started == 0
                 ? 0.0
                 : static_cast<double>(audit_.run.forced_switch_completed) /
                       static_cast<double>(audit_.run.forced_switch_started))
         << ",\"measurement_creation_violations\":"
         << audit_.run.measurement_creation_violations
         << ",\"switched_requests\":" << audit_.run.switched_requests
         << ",\"switched_request_witness_requests\":"
         << audit_.run.switched_request_witness_requests
         << ",\"switched_request_witness\":[";
  for (std::size_t index = 0;
       index < audit_.run.switched_request_witness.size(); ++index) {
    if (index != 0) output << ',';
    const LaunchAuditRecord& launch = audit_.run.switched_request_witness[index];
    output << "{\"context_slot\":" << launch.context_slot
           << ",\"kernel_id\":" << launch.kernel_id
           << ",\"ordinal\":" << launch.ordinal
           << ",\"request_id\":" << launch.request_id
           << ",\"restricted\":"
           << (launch.restricted ? "true" : "false") << '}';
  }
  output << "],\"request_evidence\":{\"clock\":\"CLOCK_MONOTONIC_RAW\""
         << ",\"evidence_reserved_bytes\":"
         << audit_.run.evidence_reserved_bytes
         << ",\"max_evidence_bytes\":" << kMaxRunEvidenceBytes
         << ",\"prefix_complete_semantics\":\"host_observed_event_query\""
         << ",\"first_unrestricted_timestamp_semantics\":"
            "\"first_successful_cuLaunchKernel_api_return\""
         << ",\"request_capacity\":"
         << audit_.run.request_evidence_capacity
         << ",\"request_record_bytes\":" << sizeof(RunRequestEvidence)
         << ",\"request_used\":" << audit_.run.request_evidence_used
         << ",\"schema_version\":1,\"squad_capacity\":"
         << audit_.run.squad_evidence_capacity
         << ",\"squad_record_bytes\":" << sizeof(RunSquadEvidence)
         << ",\"squad_used\":" << audit_.run.squad_evidence_used
         << ",\"requests\":[";
  for (std::size_t index = 0;
       index < static_cast<std::size_t>(audit_.run.request_evidence_used);
       ++index) {
    if (index != 0) output << ',';
    const RunRequestEvidence& request = audit_.run.request_evidence[index];
    output << "{\"complete\":" << (request.complete ? "true" : "false")
           << ",\"cross_context_wait_count\":"
           << request.cross_context_wait_count
           << ",\"model_id\":" << JsonString(audit_.model_id)
           << ",\"nsp_squad_count\":" << request.nsp_squad_count
           << ",\"request_complete_ns\":" << request.request_complete_ns
           << ",\"request_generation\":" << request.request_generation
           << ",\"request_id\":" << request.request_id
           << ",\"request_start_ns\":" << request.request_start_ns
           << ",\"restricted_launches\":" << request.restricted_launches
           << ",\"semi_sp_squad_count\":" << request.semi_sp_squad_count
           << ",\"squad_count\":" << request.squad_count
           << ",\"squad_first\":" << request.squad_first
           << ",\"switched\":" << (request.switched ? "true" : "false")
           << ",\"unrestricted_launches\":"
           << request.unrestricted_launches << '}';
  }
  output << "],\"squads\":[";
  for (std::size_t index = 0;
       index < static_cast<std::size_t>(audit_.run.squad_evidence_used);
       ++index) {
    if (index != 0) output << ',';
    const RunSquadEvidence& squad = audit_.run.squad_evidence[index];
    output << "{\"begin_kernel\":" << squad.begin_kernel
           << ",\"boundary_submitted_ns\":"
           << squad.boundary_submitted_ns << ",\"context_sequence\":["
           << squad.first_context_slot;
    if (squad.context_count == 2) output << ',' << squad.second_context_slot;
    output << "],\"cross_context_wait_enqueued\":"
           << (squad.cross_context_wait_enqueued ? "true" : "false")
           << ",\"end_kernel\":" << squad.end_kernel
           << ",\"execution_kind\":"
           << JsonString(SquadExecutionKindName(squad.kind))
           << ",\"first_unrestricted_launch_api_return_ns\":"
           << squad.first_unrestricted_launch_api_return_ns
           << ",\"flat_index\":" << index
           << ",\"prefix_complete_ns\":" << squad.prefix_complete_ns
           << ",\"prior_unrestricted_wait_enqueued\":"
           << (squad.prior_unrestricted_wait_enqueued ? "true" : "false")
           << ",\"split_kernel\":" << squad.split_kernel << '}';
  }
  output << "]},\"per_context_launch_totals\":[";
  for (std::size_t index = 0;
       index < audit_.run.per_context_launch_totals.size(); ++index) {
    if (index != 0) output << ',';
    output << audit_.run.per_context_launch_totals[index];
  }
  output << "],\"requests_completed\":" << audit_.run.requests_completed
         << ",\"requests_started\":" << audit_.run.requests_started
         << ",\"restricted_launches\":" << audit_.run.restricted_launches
         << ",\"sequence_violations\":" << audit_.run.sequence_violations
         << ",\"squads_completed\":" << audit_.run.squads_completed
         << ",\"nsp_squads_completed\":"
         << audit_.run.nsp_squads_completed
         << ",\"semi_sp_squads_completed\":"
         << audit_.run.semi_sp_squads_completed
         << ",\"unrestricted_launches\":"
         << audit_.run.unrestricted_launches << '}'
         << ",\"status\":"
         << JsonString(poisoned_ ? "poisoned"
                                 : timing.complete ? "complete"
                                                   : request_active_ ? "active" : "ready")
         << ",\"timing_semantics\":{"
            "\"cpu_boundary_submit_gap_us\":{\"deprecated\":true,"
            "\"source\":\"restricted_boundary_to_unrestricted_submit_gap_us\"},"
            "\"restricted_boundary_to_unrestricted_submit_gap_us\":{"
            "\"includes_restricted_execution_wait\":true,"
            "\"is_switch_overhead\":false},"
            "\"host_handoff_api_wall_us\":{"
            "\"excludes_restricted_execution_wait\":true,"
            "\"scope\":\"enter_U_context_through_first_U_kernel_submit\"}}"
         << ",\"timing\":{\"complete\":"
         << (timing.complete ? "true" : "false")
         << ",\"cpu_boundary_submit_gap_us\":"
         << timing.restricted_boundary_to_unrestricted_submit_gap_us
         << ",\"restricted_boundary_to_unrestricted_submit_gap_us\":"
         << timing.restricted_boundary_to_unrestricted_submit_gap_us
         << ",\"host_handoff_api_wall_us\":"
         << timing.host_handoff_api_wall_us
         << ",\"host_schedule_submit_span_us\":"
         << timing.host_schedule_submit_span_us
         << ",\"cross_context_wait_enqueued\":"
         << (timing.cross_context_wait_enqueued ? "true" : "false")
         << ",\"cross_context_wait_count\":"
         << timing.cross_context_wait_count
         << ",\"generation\":" << timing.generation
         << ",\"request_id\":" << timing.request_id
         << ",\"restricted_context_slot\":" << timing.restricted_context_slot
         << ",\"restricted_gpu_us\":" << timing.restricted_gpu_us
         << ",\"service_wall_us\":" << timing.service_wall_us
         << ",\"split_kernel\":" << timing.split_kernel
         << ",\"squad_count\":" << timing.squad_count
         << ",\"unrestricted_gpu_us\":" << timing.unrestricted_gpu_us << "}}";
  return output.str();
}

void NativeExecutor::Close() {
  RequireOwnerThread("executor close");
  if (closed_) return;
  if (poisoned_) {
    CloseNoexcept();
    return;
  }
  if (request_active_) throw std::logic_error("cannot close an active request");
  if (profiler_active_) throw std::logic_error("cannot close while profiler is active");
  for (VmmArena& arena : arenas_) arena.CloseSubmissionsAndRelease();
  arenas_.clear();
  context_pool_->Close();
  context_pool_.reset();
  ready_ = false;
  closed_ = true;
}

void NativeExecutor::CloseNoexcept() noexcept {
  if (std::this_thread::get_id() != owner_thread_id_) std::terminate();
  if (closed_) return;
  for (VmmArena& arena : arenas_) arena.TerminalCleanup();
  arenas_.clear();
  context_pool_.reset();
  ready_ = false;
  closed_ = true;
}

}  // namespace costm::native
