#pragma once

#include <cuda.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "artifact_loader.h"
#include "context_pool.h"
#include "vmm_arena.h"

namespace costm::native {

// Measurement auditing must remain bounded.  The full kernel order is
// checked by counters and direct launch-index validation; these records are
// only an evidence witness retained for the first few switched requests.
inline constexpr std::size_t kLaunchWitnessPerRequest = 8;
inline constexpr std::size_t kSquadWitnessPerRequest = 8;
inline constexpr std::size_t kSwitchedRequestWitnessCapacity = 8;
inline constexpr std::uint64_t kMaxRunEvidenceBytes =
    256ULL * 1024ULL * 1024ULL;

class NativeKernelProfiler;

enum class NativeExecutionMode {
  kSwitch,
  kAdaptive,
  kAdaptiveNoSwitch,
  kRestrictedOnly,
  kUnrestricted,
  kPoolPreservingUnrestricted,
};

struct NativeExecutorConfig {
  std::string model_id;
  int device_ordinal = 0;
  std::vector<ModuleSpec> modules;
  std::vector<std::uint32_t> restricted_sm_counts;
  bool high_priority = false;
  NativeExecutionMode execution_mode = NativeExecutionMode::kSwitch;
};

struct ContextAuditRecord {
  std::uint32_t slot_id = 0;
  bool restricted = false;
  std::uint32_t requested_sm = 0;
  std::uint32_t actual_sm = 0;
  std::uintptr_t context_handle = 0;
  std::uintptr_t stream_handle = 0;
  std::uint64_t module_count = 0;
  int stream_priority = 0;
};

struct ArenaAuditRecord {
  std::uint32_t arena_id = 0;
  std::uint32_t kind = 0;
  std::uint64_t declared_bytes = 0;
  std::uint64_t mapped_bytes = 0;
  std::uint64_t granularity = 0;
  std::uint64_t virtual_address = 0;
  std::uint64_t physical_allocation_identity = 0;
};

struct LaunchAuditRecord {
  std::uint64_t request_id = 0;
  std::uint32_t ordinal = 0;
  std::uint32_t kernel_id = 0;
  std::uint32_t context_slot = 0;
  bool restricted = false;
};

struct NativeLaunchOverheadCanary {
  double launch_overhead_us = 0.0;
  std::string source;
  std::uint64_t warmup_sample_count = 0;
  std::uint64_t measurement_sample_count = 0;
  std::uint64_t measurement_launch_count = 0;
};

struct RequestTimingRecord {
  std::uint64_t request_id = 0;
  std::uint32_t split_kernel = 0;
  std::uint32_t restricted_context_slot = 0;
  double host_schedule_submit_span_us = 0.0;
  double service_wall_us = 0.0;
  double restricted_gpu_us = 0.0;
  double unrestricted_gpu_us = 0.0;
  // This queue-inclusive gap starts when the R boundary event is submitted and
  // therefore includes R execution and scheduler delay. It is not switch cost.
  double restricted_boundary_to_unrestricted_submit_gap_us = 0.0;
  // Host wall time measured only after R completion, from entering U through
  // enqueueing the cross-Context wait and submitting the first U kernel.
  double host_handoff_api_wall_us = 0.0;
  bool cross_context_wait_enqueued = false;
  bool complete = false;
  std::uint64_t generation = 0;
  std::uint32_t squad_count = 0;
  std::uint32_t cross_context_wait_count = 0;
};

struct RequestToken {
  std::uint64_t generation = 0;
  std::uint64_t request_id = 0;
};

struct SemiSpSquad {
  std::uint32_t begin_kernel = 0;
  std::uint32_t split_kernel = 0;
  std::uint32_t end_kernel = 0;
  std::size_t restricted_index = 0;
};

struct SquadToken {
  RequestToken request{};
  std::uint64_t generation = 0;
  SemiSpSquad plan{};
};

struct NspSquad {
  std::uint32_t begin_kernel = 0;
  std::uint32_t end_kernel = 0;
};

struct NspSquadToken {
  RequestToken request{};
  std::uint64_t generation = 0;
  NspSquad plan{};
};

enum class SquadExecutionKind : std::uint8_t {
  kUnrestricted = 0,
  kNsp = 1,
  kSemiSp = 2,
  kRestricted = 3,
};

struct SquadAuditRecord {
  std::uint64_t request_id = 0;
  std::uint64_t request_generation = 0;
  std::uint64_t squad_generation = 0;
  SquadExecutionKind execution_kind = SquadExecutionKind::kUnrestricted;
  std::uint32_t begin_kernel = 0;
  std::uint32_t split_kernel = 0;
  std::uint32_t end_kernel = 0;
  std::uint32_t restricted_context_slot = 0;
  std::uint32_t unrestricted_context_slot = 0;
  std::uint64_t boundary_submitted_ns = 0;
  std::uint64_t prefix_complete_ns = 0;
  std::uint64_t first_unrestricted_launch_api_return_ns = 0;
  double restricted_gpu_us = 0.0;
  double unrestricted_gpu_us = 0.0;
  double restricted_boundary_to_unrestricted_submit_gap_us = 0.0;
  double host_handoff_api_wall_us = 0.0;
  bool prior_unrestricted_wait_enqueued = false;
  bool cross_context_wait_enqueued = false;
  bool complete = false;
};

struct RunSquadEvidence {
  std::uint64_t boundary_submitted_ns = 0;
  std::uint64_t prefix_complete_ns = 0;
  std::uint64_t first_unrestricted_launch_api_return_ns = 0;
  std::uint32_t begin_kernel = 0;
  std::uint32_t split_kernel = 0;
  std::uint32_t end_kernel = 0;
  std::uint32_t first_context_slot = 0;
  std::uint32_t second_context_slot = 0;
  SquadExecutionKind kind = SquadExecutionKind::kUnrestricted;
  std::uint8_t context_count = 0;
  bool prior_unrestricted_wait_enqueued = false;
  bool cross_context_wait_enqueued = false;
};

struct RunRequestEvidence {
  std::uint64_t request_id = 0;
  std::uint64_t request_generation = 0;
  std::uint64_t request_start_ns = 0;
  std::uint64_t request_complete_ns = 0;
  std::uint64_t restricted_launches = 0;
  std::uint64_t unrestricted_launches = 0;
  std::uint32_t squad_first = 0;
  std::uint32_t squad_count = 0;
  std::uint32_t nsp_squad_count = 0;
  std::uint32_t semi_sp_squad_count = 0;
  std::uint32_t cross_context_wait_count = 0;
  bool switched = false;
  bool complete = false;
};

struct PendingSquadSwitch {
  std::uint64_t request_id = 0;
  std::size_t restricted_index = 0;
  std::uint32_t split_kernel = 0;
  std::uint64_t service_start_ns = 0;
  std::uint64_t boundary_submitted_ns = 0;
  std::uint64_t generation = 0;
};

struct RunAuditRecord {
  std::string execution_mode = "switch";
  std::uint64_t requests_started = 0;
  std::uint64_t requests_completed = 0;
  std::uint64_t forced_switch_started = 0;
  std::uint64_t forced_switch_completed = 0;
  std::uint64_t squads_completed = 0;
  std::uint64_t nsp_squads_completed = 0;
  std::uint64_t semi_sp_squads_completed = 0;
  std::uint64_t cross_context_waits = 0;
  std::uint64_t restricted_launches = 0;
  std::uint64_t unrestricted_launches = 0;
  std::uint64_t measurement_creation_violations = 0;
  std::uint64_t sequence_violations = 0;
  std::uint64_t switched_requests = 0;
  std::uint64_t switched_request_witness_requests = 0;
  std::vector<std::uint64_t> per_context_launch_totals;
  std::vector<LaunchAuditRecord> switched_request_witness;
  std::uint64_t request_evidence_capacity = 0;
  std::uint64_t request_evidence_used = 0;
  std::uint64_t squad_evidence_capacity = 0;
  std::uint64_t squad_evidence_used = 0;
  std::uint64_t evidence_reserved_bytes = 0;
  std::vector<RunRequestEvidence> request_evidence;
  std::vector<RunSquadEvidence> squad_evidence;
};

struct ExecutorAudit {
  std::string model_id;
  std::string manifest_sha256;
  std::string plan_sha256;
  std::uint32_t physical_sm = 0;
  std::vector<ContextAuditRecord> contexts;
  std::vector<ArenaAuditRecord> arenas;
  std::vector<LaunchAuditRecord> launch_sequence;
  std::vector<SquadAuditRecord> squads;
  RequestTimingRecord timing;
  ResourceCreationCounters deployment_creations{};
  ResourceCreationCounters measurement_creations{};
  NativeLaunchOverheadCanary launch_overhead_canary{};
  RunAuditRecord run;
};

class NativeExecutor {
 public:
  static std::unique_ptr<NativeExecutor> Create(ArtifactPlan plan,
                                                 NativeExecutorConfig config);
  static std::unique_ptr<NativeExecutor> CreateVerified(
      VerifiedArtifact artifact, int device_ordinal,
      std::vector<std::uint32_t> restricted_sm_counts,
      bool high_priority = false,
      NativeExecutionMode execution_mode = NativeExecutionMode::kSwitch);

  NativeExecutor(const NativeExecutor&) = delete;
  NativeExecutor& operator=(const NativeExecutor&) = delete;
  ~NativeExecutor();

  void InitializeArena(std::uint32_t arena_id, const void* source,
                       std::size_t bytes);
  std::vector<std::uint8_t> ReadArena(std::uint32_t arena_id);
  bool OutputMatchesReference();

  // A single CUDA owner thread drives these nonblocking state transitions.
  RequestToken BeginRequest(std::uint64_t request_id);
  void SubmitUnrestrictedRange(RequestToken request,
                               std::uint32_t begin_kernel,
                               std::uint32_t end_kernel);
  bool PollUnrestrictedRange(RequestToken request);
  void SubmitRestrictedRange(RequestToken request,
                             std::uint32_t begin_kernel,
                             std::uint32_t end_kernel,
                             std::size_t restricted_index);
  bool PollRestrictedRange(RequestToken request);
  NspSquadToken SubmitNspSquad(RequestToken request, NspSquad squad);
  bool PollNspSquad(NspSquadToken squad);
  SquadToken SubmitRestrictedSegment(RequestToken request,
                                     SemiSpSquad squad);
  bool PollRestricted(SquadToken squad);
  bool SubmitUnrestrictedChunk(SquadToken squad,
                               std::uint32_t max_kernels);
  bool PollUnrestrictedChunk(SquadToken squad);
  void SubmitUnrestrictedSegment(SquadToken squad);
  bool PollUnrestricted(SquadToken squad);
  bool RequestHasMore(RequestToken request) const;
  std::uint32_t KernelCursor(RequestToken request) const;
  RequestTimingRecord FinishRequest(RequestToken request);

  RequestTimingRecord RunSquadSwitch(std::uint64_t request_id,
                                     std::size_t restricted_index,
                                     std::uint32_t split_kernel);
  RequestTimingRecord RunRestrictedRequest(std::uint64_t request_id,
                                           std::size_t restricted_index);
  std::uint64_t BeginRestrictedPrefix(std::uint64_t request_id,
                                      std::size_t restricted_index,
                                      std::uint32_t split_kernel);
  bool PollRestrictedPrefix(std::uint64_t generation);
  void SubmitUnrestrictedSquad(std::uint64_t generation,
                               std::uint32_t max_kernels);
  bool PollUnrestrictedSquad(std::uint64_t generation);
  bool HasMore(std::uint64_t generation) const;
  RequestTimingRecord Finish(std::uint64_t generation);
  void Poison() noexcept;
  bool poisoned() const { return poisoned_; }

  // Blocking compatibility wrappers for single-request callers only. Concurrent
  // schedulers must drive the generation-bound asynchronous API above.
  PendingSquadSwitch SubmitRestrictedPrefix(std::uint64_t request_id,
                                            std::size_t restricted_index,
                                            std::uint32_t split_kernel);
  RequestTimingRecord CompleteUnrestrictedSuffix(PendingSquadSwitch pending);
  void ReserveRunEvidence(std::size_t request_capacity,
                          std::size_t squad_capacity);
  void ResetRunAudit();
  void ResetOnlineRunAudit();
  NativeLaunchOverheadCanary ReadLaunchOverheadCanary();
  std::string AuditJson() const;
  const ExecutorAudit& audit() const { return audit_; }
  const ArtifactPlan& plan() const { return plan_; }
  const ModelContextPool& context_pool() const { return *context_pool_; }

  void Close();

 private:
  friend class NativeKernelProfiler;

  struct BoundLaunch {
    std::uint32_t kernel_id = 0;
    std::array<std::uint32_t, 3> grid{};
    std::array<std::uint32_t, 3> block{};
    std::uint32_t shared_bytes = 0;
    std::vector<std::array<std::uint8_t, 8>> values;
    std::vector<void*> kernel_params;
  };

  enum class RequestPhase {
    kIdle,
    kSquadReady,
    kUnrestrictedOnlyRunning,
    kRestrictedOnlyRunning,
    kNspRunning,
    kRestrictedRunning,
    kRestrictedComplete,
    kUnrestrictedRunning,
    kRequestComplete,
    kPoisoned,
  };

  struct ActiveRequest {
    std::uint64_t generation = 0;
    std::uint64_t request_id = 0;
    std::uint32_t cursor = 0;
    std::uint64_t service_start_ns = 0;
    std::uint64_t last_suffix_submit_ns = 0;
    std::uint64_t unrestricted_range_first_launch_api_return_ns = 0;
    std::uint64_t completion_ns = 0;
    double restricted_gpu_us = 0.0;
    double unrestricted_gpu_us = 0.0;
    double restricted_boundary_to_unrestricted_submit_gap_us = 0.0;
    double host_handoff_api_wall_us = 0.0;
    std::uint32_t squad_count = 0;
    std::uint32_t cross_context_wait_count = 0;
    std::uint32_t prior_unrestricted_wait_count = 0;
    std::uint32_t unrestricted_range_end = 0;
    std::uint32_t restricted_range_end = 0;
    std::size_t restricted_range_index = 0;
    std::uint64_t restricted_range_first_launch_api_return_ns = 0;
    std::uint32_t nsp_squad_count = 0;
    std::uint32_t semi_sp_squad_count = 0;
    std::uint32_t launched_kernels = 0;
    std::uint32_t evidence_kernel_cursor = 0;
    std::uint32_t run_squad_first = 0;
    std::uint32_t run_squad_count = 0;
    std::uint64_t restricted_launches = 0;
    std::uint64_t unrestricted_launches = 0;
    LaunchAuditRecord previous_launch{};
    bool has_previous_launch = false;
    std::array<LaunchAuditRecord, 2> transition_witness{};
    bool transition_witness_captured = false;
    ResourceCreationCounters creation_baseline{};
  };

  struct ActiveSquad {
    std::uint64_t generation = 0;
    SemiSpSquad plan{};
    std::uint32_t next_unrestricted_kernel = 0;
    std::uint32_t submitted_end_kernel = 0;
    std::uint64_t boundary_submitted_ns = 0;
    std::uint64_t first_unrestricted_launch_api_return_ns = 0;
    std::uint64_t prefix_complete_ns = 0;
    double restricted_gpu_us = 0.0;
    double unrestricted_gpu_us = 0.0;
    double host_handoff_api_wall_us = 0.0;
    bool prior_unrestricted_wait_enqueued = false;
    bool cross_context_wait_enqueued = false;
    bool restricted_complete = false;
  };

  struct ActiveNspSquad {
    std::uint64_t generation = 0;
    NspSquad plan{};
    double unrestricted_gpu_us = 0.0;
    std::uint64_t first_unrestricted_launch_api_return_ns = 0;
  };

  NativeExecutor(ArtifactPlan plan, NativeExecutorConfig config);
  void Initialize();
  void BindLaunches();
  void ZeroDeploymentArenas();
  void AssertRequiredArenasInitialized() const;
  void AssertSlotCanLaunch(const ContextSlot& slot) const;
  ContextSlot& SemiSpPrefixSlot(std::size_t restricted_index);
  void LaunchRange(ContextSlot& slot, std::uint64_t request_id,
                   std::uint32_t begin, std::uint32_t end,
                   std::uint64_t* first_launch_api_return_ns = nullptr);
  void RequireOwnerThread(const char* operation) const;
  void RequireOperational() const;
  void RequireGeneration(std::uint64_t generation) const;
  void RequireRequestToken(RequestToken request) const;
  void RequireSquadToken(SquadToken squad) const;
  void RequireNspSquadToken(NspSquadToken squad) const;
  void RequirePhase(RequestPhase phase, const char* operation) const;
  RequestToken CurrentRequestToken() const;
  SquadToken CurrentSquadToken() const;
  NspSquadToken CurrentNspSquadToken() const;
  void CompleteActiveSquad();
  void AppendCurrentSquadEvidence(SquadAuditRecord record);
  void AppendRunEvidence(std::uint64_t restricted_launches,
                         std::uint64_t unrestricted_launches);
  void ResetRunAuditCounters();
  static bool QueryEvent(CUevent event, const char* operation);
  ResourceCreationCounters TotalCreationCounters() const;
  void CloseNoexcept() noexcept;

  ArtifactPlan plan_;
  NativeExecutorConfig config_;
  std::thread::id owner_thread_id_;
  NativeExecutionMode execution_mode_ = NativeExecutionMode::kSwitch;
  std::unique_ptr<ModelContextPool> context_pool_;
  std::vector<VmmArena> arenas_;
  std::vector<bool> initialized_arenas_;
  std::vector<BoundLaunch> launches_;
  VerifiedPayload reference_output_;
  std::vector<VerifiedOutputSlice> output_slices_;
  double output_rtol_ = 0.0;
  double output_atol_ = 0.0;
  ExecutorAudit audit_;
  ActiveRequest active_{};
  ActiveSquad active_squad_{};
  ActiveNspSquad active_nsp_squad_{};
  RequestPhase request_phase_ = RequestPhase::kIdle;
  std::uint64_t generation_counter_ = 0;
  std::uint64_t squad_generation_counter_ = 0;
  std::vector<double> warmup_launch_api_wall_us_;
  bool run_evidence_reserved_ = false;
  bool ready_ = false;
  bool request_active_ = false;
  bool profiler_active_ = false;
  bool poisoned_ = false;
  bool closed_ = false;
};

}  // namespace costm::native
