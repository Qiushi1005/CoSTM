#pragma once

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "profile_loader.h"

namespace costm::native {

enum class ContextPolicy { kAny, kUnrestrictedOnly, kRestrictedOnly };

struct ActiveSquadRange {
  std::string model_id;
  const StaticKernelProfile* profile = nullptr;
  std::uint32_t begin_kernel = 0;
  std::uint32_t end_kernel = 0;
  std::vector<std::uint32_t> restricted_actual_sms;
  ContextPolicy context_policy = ContextPolicy::kAny;
  // Negative values use DeterminerOptions only for standalone diagnostics.
  // The benchmark manager always supplies the current model's warmup median.
  double context_handoff_overhead_us = -1.0;
  // Time available for this squad to finish after subtracting the request's
  // profiled tail. Negative values represent an already infeasible request.
  double deadline_budget_us = std::numeric_limits<double>::infinity();
  double ddl_us = 0.0;
};

enum class ExecutionKind { kNsp, kSemiSp, kMixed };
enum class TimingQuantile { kP50, kP95 };

struct DeterminerOptions {
  std::uint32_t restricted_sm_budget = 80;
  double context_switch_overhead_us = 0.0;
  double launch_overhead_us = 0.0;
  TimingQuantile quantile = TimingQuantile::kP50;
  bool require_forced_switch = false;
  bool require_full_restricted_budget = true;
  bool allow_forced_context_fallback = false;
  bool ddl_aware = false;
  bool enforce_per_model_nsp_guard = true;
  double max_per_model_nsp_slowdown = 1.0;
};

struct ModelExecutionPlan {
  std::string model_id;
  std::uint32_t begin_kernel = 0;
  std::uint32_t split_kernel = 0;
  std::uint32_t end_kernel = 0;
  // This is the slot in the profile report, not a runtime pool index. The
  // caller must resolve the stable actual-SM value against its own pool.
  std::uint32_t profile_context_slot_id = 0;
  std::uint32_t restricted_actual_sm = 0;
  bool uses_restricted_context = false;
};

struct ModelPredictionBreakdown {
  std::string model_id;
  double restricted_prefix_us = 0.0;
  double unrestricted_suffix_us = 0.0;
  double context_overhead_us = 0.0;
  double launch_overhead_us = 0.0;
  double predicted_completion_us = 0.0;
  double concurrent_nsp_baseline_us = 0.0;
  double isolated_nsp_us = 0.0;
  double selected_to_concurrent_nsp_ratio = 0.0;
  double selected_to_isolated_nsp_ratio = 0.0;
};

struct PredictionBreakdown {
  double restricted_prefix_us = 0.0;
  double unrestricted_suffix_us = 0.0;
  double context_overhead_us = 0.0;
  double launch_overhead_us = 0.0;
  double predicted_completion_us = 0.0;
  std::vector<ModelPredictionBreakdown> per_model;
};

struct ExecutionCandidate {
  ExecutionKind kind = ExecutionKind::kNsp;
  std::vector<ModelExecutionPlan> models;
  PredictionBreakdown prediction{};
  std::uint32_t switch_count = 0;
  std::uint32_t nsp_model_count = 0;
  std::uint32_t semi_sp_model_count = 0;
  double max_selected_to_concurrent_nsp_ratio = 0.0;
  double max_selected_to_isolated_nsp_ratio = 0.0;
  std::uint32_t predicted_feasible_deadline_misses = 0;
  double max_feasible_deadline_ratio = 0.0;
  double deadline_weighted_completion_score = 0.0;
};

enum class ExecutionDecisionReason {
  kRestrictedSelected,
  kNspNoSwitchableRange,
  kNspNoValidRestrictedCandidate,
  kNspAllRestrictedParetoRejected,
  kNspPredictedNotSlower,
};

const char* ExecutionDecisionReasonName(ExecutionDecisionReason reason) noexcept;

struct ExecutionCandidateAudit {
  // Structurally legal restricted leaves under the SM budget.
  std::uint64_t budget_valid_restricted_attempts = 0;
  // Leaves classified by an exact prediction or a sound Pareto lower bound.
  std::uint64_t successful_restricted_predictions = 0;
  // Leaves skipped only because a lower bound cannot beat the incumbent.
  std::uint64_t lower_bound_pruned_restricted_candidates = 0;
  // Successfully classified leaves that cannot preserve every NSP completion.
  std::uint64_t pareto_rejected_restricted_candidates = 0;
  // Successfully classified leaves that pass the per-model Pareto constraint.
  std::uint64_t admitted_restricted_candidates = 0;
  std::uint64_t cache_hits = 0;
  double best_admitted_restricted_to_nsp_ratio = 0.0;
};

struct ExecutionDecision {
  ExecutionCandidate selected;
  ExecutionCandidateAudit audit;
  ExecutionDecisionReason reason =
      ExecutionDecisionReason::kNspNoSwitchableRange;
};

class ExecutionConfigurationDeterminer {
 public:
  explicit ExecutionConfigurationDeterminer(DeterminerOptions options = {});

  std::vector<ExecutionCandidate> Enumerate(
      const std::vector<ActiveSquadRange>& active) const;
  ExecutionDecision Decide(const std::vector<ActiveSquadRange>& active) const;
  ExecutionCandidate Choose(const std::vector<ActiveSquadRange>& active) const;

 private:
  DeterminerOptions options_;
};

}  // namespace costm::native
