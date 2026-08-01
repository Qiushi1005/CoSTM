#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "execution_config.h"
#include "profile_loader.h"
#include "sm_lease_table.h"

namespace costm::native {

struct Arrival {
  std::string request_id;
  std::uint32_t client_id = 0;
  std::uint64_t sequence = 0;
  double offset_seconds = 0.0;
};

struct ArrivalManifest {
  std::filesystem::path path;
  std::string csv_sha256;
  std::uint32_t client_count = 0;
  double measurement_seconds = 0.0;
  double drain_seconds = 0.0;
  std::vector<Arrival> requests;
};

ArrivalManifest LoadArrivalManifest(const std::filesystem::path& path);
std::string FileSha256(const std::filesystem::path& path);

struct ExecutionSample {
  bool complete = false;
  double native_service_us = 0.0;
  double restricted_gpu_us = 0.0;
  double unrestricted_gpu_us = 0.0;
  double restricted_boundary_to_unrestricted_submit_gap_us = 0.0;
  double host_handoff_api_wall_us = 0.0;
};

struct BenchmarkRequestToken {
  std::uint64_t generation = 0;
  std::uint64_t request_id = 0;
};

struct BenchmarkSquad {
  std::uint32_t begin_kernel = 0;
  std::uint32_t split_kernel = 0;
  std::uint32_t end_kernel = 0;
  std::size_t restricted_index = 0;
};

struct BenchmarkSquadToken {
  BenchmarkRequestToken request{};
  std::uint64_t generation = 0;
  BenchmarkSquad plan{};
};

struct BenchmarkNspSquad {
  std::uint32_t begin_kernel = 0;
  std::uint32_t end_kernel = 0;
};

struct BenchmarkNspSquadToken {
  BenchmarkRequestToken request{};
  std::uint64_t generation = 0;
  BenchmarkNspSquad plan{};
};

enum class BenchmarkExecutionMode {
  kSwitch,
  kAdaptive,
  kAdaptiveNoSwitch,
  kUnrestricted,
  kPoolPreservingUnrestricted,
};

enum class HpPolicyMode {
  kBinding,
  kNone,
  kConfigured,
  kAuto,
};

struct LaunchOverheadCanary {
  double launch_overhead_us = 0.0;
  std::string source;
  std::uint64_t warmup_sample_count = 0;
  std::uint64_t measurement_sample_count = 0;
  std::uint64_t measurement_launch_count = 0;
};

class BenchmarkExecutor {
 public:
  virtual ~BenchmarkExecutor() = default;

  virtual ExecutionSample ExecuteWarmup(std::uint64_t request_id) = 0;
  virtual BenchmarkRequestToken BeginRequest(std::uint64_t request_id) = 0;
  virtual void SubmitUnrestrictedRange(BenchmarkRequestToken request,
                                       std::uint32_t begin_kernel,
                                       std::uint32_t end_kernel) = 0;
  virtual bool PollUnrestrictedRange(BenchmarkRequestToken request) = 0;
  virtual BenchmarkNspSquadToken SubmitNspSquad(
      BenchmarkRequestToken request, BenchmarkNspSquad squad) = 0;
  virtual bool PollNspSquad(BenchmarkNspSquadToken squad) = 0;
  virtual BenchmarkSquadToken SubmitRestrictedSegment(
      BenchmarkRequestToken request, BenchmarkSquad squad) = 0;
  virtual bool PollRestricted(BenchmarkSquadToken squad) = 0;
  virtual bool SubmitUnrestrictedChunk(BenchmarkSquadToken squad,
                                       std::uint32_t max_kernels) = 0;
  virtual bool PollUnrestrictedChunk(BenchmarkSquadToken squad) = 0;
  virtual bool RequestHasMore(BenchmarkRequestToken request) const = 0;
  virtual std::uint32_t KernelCursor(BenchmarkRequestToken request) const = 0;
  virtual ExecutionSample FinishRequest(BenchmarkRequestToken request) = 0;
  virtual bool ValidateOutput() = 0;
  virtual LaunchOverheadCanary ReadLaunchOverheadCanary() = 0;
  virtual void ReserveRunEvidence(std::size_t request_capacity,
                                  std::size_t squad_capacity) = 0;
  virtual void ResetRunAudit() = 0;
  virtual void Poison() noexcept = 0;
};

struct RestrictedContextBinding {
  std::uint32_t actual_sm = 0;
  std::size_t restricted_index = 0;
};

struct BenchmarkModel {
  std::uint32_t client_id = 0;
  std::string model_id;
  std::string role;
  const StaticKernelProfile* profile = nullptr;
  std::string profile_sha256;
  std::vector<RestrictedContextBinding> restricted_contexts;
  BenchmarkExecutor* executor = nullptr;
  std::uint32_t kernel_count = 0;
  bool isolated_nsp = false;
  ContextPolicy context_policy = ContextPolicy::kAny;
  double solo_p99_us = 0.0;
  double ddl_us = 0.0;
};

struct BenchmarkOptions {
  std::uint32_t warmup_requests = 10;
  double measurement_seconds = 0.0;
  double drain_seconds = 30.0;
  std::uint32_t squad_kernels = 4;
  std::uint32_t restricted_sm_budget = 80;
  std::uint32_t max_consecutive_hp_squads = 4;
  std::uint32_t be_only_squad_kernels = 12;
  std::uint32_t hp_unrestricted_quantum_us = 2000;
  std::uint32_t be_unrestricted_quantum_us = 500;
  double context_handoff_overhead_us = 0.0;
  std::string context_handoff_overhead_source = "explicit_option";
  bool auto_calibrate_context_handoff = false;
  double launch_overhead_us = 0.0;
  bool auto_calibrate_launch_overhead = true;
  bool prefer_be_completion = false;
  HpPolicyMode hp_policy = HpPolicyMode::kBinding;
  std::string configured_hp_model_id = {};
  BenchmarkExecutionMode execution_mode = BenchmarkExecutionMode::kSwitch;
  bool reconfiguration_trace = false;
  bool whole_request_boundary = false;
  bool ddl_aware = false;
  double ddl_multiplier = 3.0;
  bool enforce_per_model_nsp_guard = true;
  double max_per_model_nsp_slowdown = 1.0;
  bool prequeue_adaptive_suffix = true;
};

struct ReconfigurationTraceRecord {
  std::uint64_t global_squad_id = 0;
  std::uint64_t decision_begin_ns = 0;
  std::uint64_t decision_end_ns = 0;
  std::uint64_t first_submit_ns = 0;
  std::uint64_t last_submit_ns = 0;
  bool changed = false;
  std::string prior_signature;
  std::string selected_signature;
};

struct RequestRecord {
  std::string request_id;
  std::uint32_t client_id = 0;
  std::uint64_t sequence = 0;
  std::string model_id;
  std::string role;
  std::uint64_t scheduled_ns = 0;
  std::uint64_t submit_ns = 0;
  std::uint64_t start_ns = 0;
  std::uint64_t complete_ns = 0;
  double native_service_us = 0.0;
  double restricted_gpu_us = 0.0;
  double unrestricted_gpu_us = 0.0;
  double restricted_boundary_to_unrestricted_submit_gap_us = 0.0;
  double host_handoff_api_wall_us = 0.0;
  double unrestricted_schedule_wait_us = 0.0;
  std::uint64_t unrestricted_chunks = 0;
  std::uint64_t forced_switch_squads = 0;
  std::uint64_t nsp_squads = 0;
  std::uint64_t semi_sp_squads = 0;
  double ddl_us = 0.0;
  double completion_slack_us = 0.0;
  bool within_ddl = false;
  std::string status;
  std::string error;
};

struct ModelRunRecord {
  std::uint32_t client_id = 0;
  std::string model_id;
  std::string role;
  std::string profile_sha256;
  std::string manifest_sha256;
  std::string plan_sha256;
  std::vector<RestrictedContextBinding> restricted_pool;
  std::vector<std::uint32_t> restricted_pool_actual_sms;
  std::vector<std::uint64_t> restricted_sm_selection_counts;
  std::uint64_t forced_switch_squads = 0;
  std::uint64_t nsp_squads = 0;
  std::uint64_t semi_sp_squads = 0;
  std::uint64_t be_completion_reservation_batches = 0;
  std::uint64_t auto_hp_squads = 0;
  std::uint64_t forced_switch_requests = 0;
  bool isolated_nsp = false;
  std::uint64_t isolated_nsp_batches = 0;
  std::uint64_t isolated_nsp_ranges = 0;
  std::uint64_t isolated_nsp_requests = 0;
  std::uint64_t adaptive_prediction_decisions = 0;
  double adaptive_predicted_selected_total_us = 0.0;
  double adaptive_predicted_concurrent_nsp_total_us = 0.0;
  double adaptive_predicted_isolated_nsp_total_us = 0.0;
  double adaptive_max_selected_to_concurrent_nsp_ratio = 0.0;
  double adaptive_max_selected_to_isolated_nsp_ratio = 0.0;
  bool output_valid_before = false;
  bool output_valid_after = false;
  std::string output_validation_error;
  LaunchOverheadCanary launch_overhead_canary{};
  double context_handoff_warmup_median_us = 0.0;
  std::uint64_t context_handoff_warmup_sample_count = 0;
  ContextPolicy context_policy = ContextPolicy::kAny;
  double solo_p99_us = 0.0;
  double ddl_us = 0.0;
};

struct LaunchOverheadCalibration {
  double launch_overhead_us = 0.0;
  double observed_warmup_median_us = 0.0;
  std::string source;
  std::string sample_contract;
  std::uint64_t warmup_sample_count = 0;
  std::uint64_t measurement_sample_count = 0;
  std::uint64_t measurement_launch_count = 0;
  std::uint32_t model_count = 0;
  bool runtime_calibrated = false;
};

struct ContextHandoffCalibration {
  double overhead_us = 0.0;
  std::string source;
  std::string sample_contract;
  std::uint64_t warmup_sample_count = 0;
  std::uint32_t model_count = 0;
  bool runtime_calibrated = false;
};

struct AdaptiveCandidateRunAudit {
  std::uint32_t schema_version = 1;
  std::uint64_t cache_hits = 0;
  std::uint64_t cache_misses = 0;
  std::uint64_t budget_valid_restricted_attempts = 0;
  std::uint64_t lower_bound_pruned_restricted_candidates = 0;
  std::uint64_t successful_restricted_predictions = 0;
  std::uint64_t pareto_rejected_restricted_candidates = 0;
  std::uint64_t admitted_restricted_candidates = 0;
  double best_admitted_restricted_to_nsp_ratio = 0.0;
  std::uint64_t restricted_selected = 0;
  std::uint64_t nsp_no_switchable_range = 0;
  std::uint64_t nsp_no_valid_restricted_candidate = 0;
  std::uint64_t nsp_all_restricted_pareto_rejected = 0;
  std::uint64_t nsp_predicted_not_slower = 0;
  std::map<std::uint32_t, std::uint64_t> batch_width_histogram;
  std::vector<double> decision_time_us;
};

struct SchedulerRunAudit {
  SmLeaseAudit leases{};
  std::uint64_t global_squad_count = 0;
  std::uint64_t forced_switch_squads = 0;
  std::uint64_t nsp_squads = 0;
  std::uint64_t semi_sp_squads = 0;
  std::uint64_t adaptive_batches_started = 0;
  std::uint64_t adaptive_batches_completed = 0;
  std::uint64_t adaptive_nsp_batches = 0;
  std::uint64_t adaptive_semi_sp_batches = 0;
  std::uint64_t adaptive_mixed_batches = 0;
  std::uint64_t adaptive_nsp_only_model_plans = 0;
  std::uint64_t adaptive_semi_only_model_plans = 0;
  std::uint64_t adaptive_mixed_nsp_model_plans = 0;
  std::uint64_t adaptive_mixed_semi_sp_model_plans = 0;
  std::uint64_t adaptive_nsp_model_plans = 0;
  std::uint64_t adaptive_semi_sp_model_plans = 0;
  std::uint64_t adaptive_pareto_guard_violations = 0;
  std::uint64_t be_completion_reservation_batches = 0;
  std::uint64_t auto_hp_decisions = 0;
  std::uint64_t auto_hp_switches = 0;
  std::uint64_t ddl_aware_decisions = 0;
  std::uint64_t ddl_negative_slack_decisions = 0;
  std::uint64_t ddl_time_sliced_batches = 0;
  std::uint64_t ddl_context_objective_decisions = 0;
  std::uint64_t ddl_context_switch_model_plans = 0;
  std::uint64_t ddl_deadline_preserving_slowdown_plans = 0;
  std::uint64_t ddl_predicted_miss_avoiding_decisions = 0;
  std::uint64_t ddl_interference_isolation_batches = 0;
  std::uint64_t isolated_nsp_batches = 0;
  std::uint64_t isolated_nsp_ranges = 0;
  std::uint64_t isolated_nsp_requests = 0;
  std::uint32_t max_adaptive_batch_ranges = 0;
  std::uint64_t configuration_decisions = 0;
  std::uint64_t scheduled_ranges = 0;
  std::uint64_t scheduled_kernels = 0;
  double configuration_decision_total_us = 0.0;
  double configuration_decision_max_us = 0.0;
  double predicted_completion_total_us = 0.0;
  double predicted_completion_max_us = 0.0;
  double adaptive_max_selected_to_concurrent_nsp_ratio = 0.0;
  double adaptive_max_selected_to_isolated_nsp_ratio = 0.0;
  AdaptiveCandidateRunAudit adaptive_candidate_audit{};
  double max_profiled_unrestricted_chunk_us = 0.0;
  std::uint64_t unrestricted_chunks = 0;
  std::uint64_t hp_unrestricted_chunks = 0;
  std::uint64_t be_unrestricted_chunks = 0;
  std::uint64_t forced_be_progress_chunks = 0;
  std::uint64_t forced_be_progress_while_hp_active = 0;
  std::uint64_t restricted_batches_while_unrestricted_active = 0;
  std::uint64_t unrestricted_chunks_while_restricted_active = 0;
  std::uint64_t event_queued_suffix_chunks = 0;
  std::uint32_t max_restricted_sm_during_unrestricted = 0;
  std::uint32_t protected_be_sm_budget = 0;
  std::uint32_t protected_be_peak_active_sm = 0;
  std::uint32_t max_consecutive_hp_unrestricted_chunks = 0;
  bool require_forced_switch = true;
};

struct BenchmarkResult {
  std::filesystem::path arrival_manifest;
  std::string arrival_manifest_sha256;
  BenchmarkOptions options;
  std::uint64_t epoch_ns = 0;
  std::uint64_t measurement_end_ns = 0;
  std::uint64_t drain_deadline_ns = 0;
  bool run_failed = false;
  std::string failure;
  LaunchOverheadCalibration launch_overhead_calibration{};
  ContextHandoffCalibration context_handoff_calibration{};
  SchedulerRunAudit scheduler_audit{};
  std::vector<RequestRecord> requests;
  std::vector<ModelRunRecord> models;
  std::vector<ReconfigurationTraceRecord> reconfiguration_trace;
};

BenchmarkResult RunBenchmark(std::vector<BenchmarkModel> models,
                             const std::vector<Arrival>& arrivals,
                             BenchmarkOptions options);

std::string RequestCsv(const BenchmarkResult& result);
std::string ReconfigurationTraceCsv(const BenchmarkResult& result);
std::string SummaryJson(const BenchmarkResult& result);
void WriteBenchmarkOutputs(const std::filesystem::path& result_directory,
                           const BenchmarkResult& result);

}  // namespace costm::native
