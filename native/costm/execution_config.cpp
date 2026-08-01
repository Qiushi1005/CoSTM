#include "execution_config.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>

namespace costm::native {
namespace {

struct CanonicalRange {
  std::string model_id;
  const StaticKernelProfile* profile = nullptr;
  std::uint32_t begin = 0;
  std::uint32_t end = 0;
  std::vector<std::uint32_t> sms;
  ContextPolicy context_policy = ContextPolicy::kAny;
  double context_handoff_overhead_us = 0.0;
  double deadline_budget_us = std::numeric_limits<double>::infinity();
  double ddl_us = 0.0;
};

struct DeadlineObjective {
  std::uint32_t feasible_misses = 0;
  double max_feasible_ratio = 0.0;
  double weighted_completion_score = 0.0;
};

DeadlineObjective CalculateDeadlineObjective(
    const std::vector<CanonicalRange>& ranges,
    const std::vector<double>& completion_us,
    const DeterminerOptions& options) {
  DeadlineObjective objective;
  if (!options.ddl_aware) return objective;
  if (ranges.size() != completion_us.size()) {
    throw ProfileError("DDL objective has inconsistent model predictions");
  }
  for (std::size_t index = 0; index < ranges.size(); ++index) {
    const CanonicalRange& range = ranges[index];
    const double predicted_us = completion_us[index];
    if (range.deadline_budget_us > 0.0) {
      const double ratio = predicted_us / range.deadline_budget_us;
      objective.max_feasible_ratio =
          std::max(objective.max_feasible_ratio, ratio);
      objective.weighted_completion_score +=
          predicted_us /
          std::max(range.deadline_budget_us, range.ddl_us * 0.05);
      if (predicted_us > range.deadline_budget_us) {
        ++objective.feasible_misses;
      }
    } else {
      // A request which is already infeasible must not monopolize the spatial
      // search, but faster completion still receives a bounded recovery credit.
      objective.weighted_completion_score +=
          0.1 * predicted_us / range.ddl_us;
    }
  }
  return objective;
}

void ApplyDeadlineObjective(const std::vector<CanonicalRange>& ranges,
                            const std::vector<double>& completion_us,
                            const DeterminerOptions& options,
                            ExecutionCandidate* candidate) {
  const DeadlineObjective objective =
      CalculateDeadlineObjective(ranges, completion_us, options);
  candidate->predicted_feasible_deadline_misses = objective.feasible_misses;
  candidate->max_feasible_deadline_ratio = objective.max_feasible_ratio;
  candidate->deadline_weighted_completion_score =
      objective.weighted_completion_score;
}

bool BetterDeadlineObjective(std::uint32_t left_misses,
                             double left_max_ratio, double left_score,
                             std::uint32_t right_misses,
                             double right_max_ratio, double right_score) {
  if (left_misses != right_misses) return left_misses < right_misses;
  if (left_max_ratio != right_max_ratio) {
    return left_max_ratio < right_max_ratio;
  }
  return left_score < right_score;
}

bool PreservesNspOrDeadline(const CanonicalRange& range,
                            double selected_completion_us,
                            double nsp_completion_us,
                            const DeterminerOptions& options) {
  constexpr double kEpsilon = 1e-9;
  if (!options.enforce_per_model_nsp_guard && !options.ddl_aware) {
    return true;
  }
  if (selected_completion_us <=
      nsp_completion_us * options.max_per_model_nsp_slowdown *
          (1.0 + kEpsilon)) {
    return true;
  }
  return options.ddl_aware && range.deadline_budget_us > 0.0 &&
         selected_completion_us <=
             range.deadline_budget_us * (1.0 + kEpsilon);
}

double Duration(const ProfileKernel& kernel, TimingQuantile quantile) {
  return quantile == TimingQuantile::kP50 ? kernel.duration_p50_us
                                         : kernel.duration_p95_us;
}

const ProfileContext& ContextAt(const StaticKernelProfile& profile,
                                std::uint32_t actual_sm) {
  for (const ProfileContext& context : profile.contexts) {
    if (context.actual_sm == actual_sm) return context;
  }
  throw ProfileError("requested restricted SM is not profiled for model " +
                     profile.model_id);
}

double InterpolateDuration(const StaticKernelProfile& profile,
                           std::size_t kernel_index, std::uint32_t sm,
                           TimingQuantile quantile) {
  if (sm == 0 || sm > profile.physical_sm) {
    throw ProfileError("SM target is outside physical device range");
  }
  const ProfileContext* lower = nullptr;
  const ProfileContext* upper = nullptr;
  for (const ProfileContext& context : profile.contexts) {
    if (context.actual_sm == sm) {
      return Duration(context.kernels.at(kernel_index), quantile);
    }
    if (context.actual_sm < sm &&
        (lower == nullptr || context.actual_sm > lower->actual_sm)) {
      lower = &context;
    }
    if (context.actual_sm > sm &&
        (upper == nullptr || context.actual_sm < upper->actual_sm)) {
      upper = &context;
    }
  }
  if (lower == nullptr || upper == nullptr) {
    throw ProfileError("SM demand cannot be interpolated without extrapolation");
  }
  const double lower_duration =
      Duration(lower->kernels.at(kernel_index), quantile);
  const double upper_duration =
      Duration(upper->kernels.at(kernel_index), quantile);
  const double fraction =
      static_cast<double>(sm - lower->actual_sm) /
      static_cast<double>(upper->actual_sm - lower->actual_sm);
  return lower_duration + fraction * (upper_duration - lower_duration);
}

double SumRange(const ProfileContext& context, std::uint32_t begin,
                std::uint32_t end, TimingQuantile quantile) {
  double total = 0.0;
  for (std::uint32_t index = begin; index < end; ++index) {
    total += Duration(context.kernels.at(index), quantile);
  }
  return total;
}

std::optional<double> WorkloadEquivalentDuration(
    const StaticKernelProfile& profile, std::size_t kernel_index,
    std::uint32_t available_sm, TimingQuantile quantile) {
  const ProfileKernel& kernel =
      profile.contexts.front().kernels.at(kernel_index);
  if (available_sm >= kernel.demand_sm) {
    return Duration(kernel, quantile);
  }
  const auto minimum = std::min_element(
      profile.contexts.begin(), profile.contexts.end(),
      [](const ProfileContext& left, const ProfileContext& right) {
        return left.actual_sm < right.actual_sm;
      });
  if (minimum == profile.contexts.end() || available_sm < minimum->actual_sm) {
    return std::nullopt;
  }
  return InterpolateDuration(profile, kernel_index, available_sm, quantile);
}

std::vector<CanonicalRange> Canonicalize(
    const std::vector<ActiveSquadRange>& active,
    const DeterminerOptions& options) {
  if (active.empty()) throw ProfileError("cannot determine an empty squad");
  std::vector<CanonicalRange> result;
  result.reserve(active.size());
  std::set<std::string> model_ids;
  std::uint32_t physical_sm = 0;
  for (const ActiveSquadRange& input : active) {
    if (input.profile == nullptr || input.model_id.empty() ||
        input.model_id != input.profile->model_id) {
      throw ProfileError("active squad profile identity is invalid");
    }
    if (physical_sm == 0) {
      physical_sm = input.profile->physical_sm;
    } else if (physical_sm != input.profile->physical_sm) {
      throw ProfileError("active profiles disagree on physical SM count");
    }
    const std::size_t kernel_count = input.profile->contexts.front().kernels.size();
    if (input.begin_kernel >= input.end_kernel ||
        input.end_kernel > kernel_count) {
      throw ProfileError("active squad kernel range is invalid");
    }
    if (!model_ids.insert(input.model_id).second) {
      throw ProfileError("active squad contains duplicate model ID");
    }
    switch (input.context_policy) {
      case ContextPolicy::kAny:
      case ContextPolicy::kUnrestrictedOnly:
      case ContextPolicy::kRestrictedOnly:
        break;
      default:
        throw ProfileError("active squad context policy is invalid");
    }
    const double context_handoff_overhead_us =
        input.context_handoff_overhead_us < 0.0
            ? options.context_switch_overhead_us
            : input.context_handoff_overhead_us;
    if (!std::isfinite(context_handoff_overhead_us) ||
        context_handoff_overhead_us < 0.0) {
      throw ProfileError("active squad context handoff overhead is invalid");
    }
    if (options.ddl_aware &&
        (!std::isfinite(input.deadline_budget_us) ||
         !std::isfinite(input.ddl_us) || input.ddl_us <= 0.0)) {
      throw ProfileError("active squad DDL budget is invalid");
    }
    std::vector<std::uint32_t> sms = input.restricted_actual_sms;
    if (input.context_policy == ContextPolicy::kUnrestrictedOnly) {
      sms.clear();
    } else if (sms.empty()) {
      throw ProfileError("model has no restricted SM choices");
    }
    std::sort(sms.begin(), sms.end());
    sms.erase(std::unique(sms.begin(), sms.end()), sms.end());
    for (std::uint32_t sm : sms) {
      const ProfileContext& context = ContextAt(*input.profile, sm);
      if (!context.restricted || sm == input.profile->physical_sm ||
          sm > options.restricted_sm_budget) {
        throw ProfileError("restricted SM choice is not a valid restricted context");
      }
    }
    result.push_back({input.model_id, input.profile, input.begin_kernel,
                      input.end_kernel, std::move(sms),
                      input.context_policy, context_handoff_overhead_us,
                      input.deadline_budget_us, input.ddl_us});
  }
  if (options.restricted_sm_budget > physical_sm) {
    throw ProfileError("restricted SM budget exceeds physical SM count");
  }
  std::sort(result.begin(), result.end(),
            [](const CanonicalRange& left, const CanonicalRange& right) {
              return left.model_id < right.model_id;
            });
  return result;
}

std::uint32_t SlotFor(const StaticKernelProfile& profile,
                      std::uint32_t actual_sm) {
  for (const ProfileContext& context : profile.contexts) {
    if (context.actual_sm == actual_sm && context.restricted) return context.slot_id;
  }
  throw ProfileError("restricted context slot is unavailable");
}

ModelExecutionPlan MakePlan(const CanonicalRange& range, std::uint32_t split,
                            std::uint32_t actual_sm, bool restricted) {
  ModelExecutionPlan plan;
  plan.model_id = range.model_id;
  plan.begin_kernel = range.begin;
  plan.split_kernel = split;
  plan.end_kernel = range.end;
  plan.uses_restricted_context = restricted;
  if (restricted) {
    plan.restricted_actual_sm = actual_sm;
    plan.profile_context_slot_id = SlotFor(*range.profile, actual_sm);
  } else {
    plan.restricted_actual_sm = range.profile->physical_sm;
    plan.profile_context_slot_id = range.profile->contexts.front().slot_id;
  }
  return plan;
}

double PredictBreadthFirst(const std::vector<CanonicalRange>& ranges,
                           const std::vector<ModelExecutionPlan>& plans,
                           TimingQuantile quantile) {
  std::uint32_t max_depth = 0;
  for (std::size_t model = 0; model < ranges.size(); ++model) {
    const CanonicalRange& range = ranges[model];
    const ModelExecutionPlan& plan = plans[model];
    max_depth = std::max(max_depth, range.end - plan.split_kernel);
  }
  double result = 0.0;
  for (std::uint32_t depth = 0; depth < max_depth; ++depth) {
    std::uint64_t combined_demand_sm = 0;
    std::uint32_t physical_sm = 0;
    std::size_t active_kernels = 0;
    for (std::size_t model = 0; model < ranges.size(); ++model) {
      const CanonicalRange& range = ranges[model];
      const ModelExecutionPlan& plan = plans[model];
      const std::uint32_t index = plan.split_kernel + depth;
      if (index >= range.end) continue;
      if (physical_sm == 0) {
        physical_sm = range.profile->physical_sm;
      } else if (physical_sm != range.profile->physical_sm) {
        throw ProfileError("active profiles disagree on physical SM count");
      }
      combined_demand_sm +=
          range.profile->contexts.front().kernels.at(index).demand_sm;
      ++active_kernels;
    }
    const std::uint32_t available_sm =
        active_kernels == 1
            ? physical_sm
            : static_cast<std::uint32_t>(
                  std::min<std::uint64_t>(combined_demand_sm, physical_sm));
    for (std::size_t model = 0; model < ranges.size(); ++model) {
      const CanonicalRange& range = ranges[model];
      const ModelExecutionPlan& plan = plans[model];
      const std::uint32_t index = plan.split_kernel + depth;
      if (index >= range.end) continue;
      const std::optional<double> duration = WorkloadEquivalentDuration(
          *range.profile, index, available_sm, quantile);
      if (!duration.has_value()) {
        throw ProfileError(
            "SM demand cannot be interpolated without extrapolation");
      }
      result += *duration;
    }
  }
  return result;
}

struct ReleasedUnrestrictedPrediction {
  double completion_us = 0.0;
  double unrestricted_service_us = 0.0;
  std::vector<double> per_model_completion_us;
};

// Phase-aware workload-equivalence timeline. Each wave is one configuration
// breadth-first layer over the suffixes ready at the wave boundary. Restricted
// prefixes and later releases affect only the next wave, keeping per-model
// completion independent of lexical model order.
std::optional<ReleasedUnrestrictedPrediction>
PredictBlessWorkloadEquivalentTimeline(
    const std::vector<CanonicalRange>& ranges,
    const std::vector<ModelExecutionPlan>& plans,
    const std::vector<double>& prefix_done_us,
    const std::vector<double>& suffix_release_us, TimingQuantile quantile,
    double launch_overhead_us) {
  if (ranges.size() != plans.size() ||
      ranges.size() != prefix_done_us.size() ||
      ranges.size() != suffix_release_us.size()) {
    throw ProfileError("released unrestricted prediction has invalid inputs");
  }
  ReleasedUnrestrictedPrediction prediction;
  prediction.per_model_completion_us.resize(ranges.size(), 0.0);
  if (ranges.empty()) return prediction;

  std::vector<std::uint32_t> cursors(ranges.size());
  std::uint32_t physical_sm = 0;
  for (std::size_t index = 0; index < ranges.size(); ++index) {
    cursors[index] = plans[index].split_kernel;
    if (physical_sm == 0) {
      physical_sm = ranges[index].profile->physical_sm;
    } else if (physical_sm != ranges[index].profile->physical_sm) {
      throw ProfileError("active profiles disagree on physical SM count");
    }
  }
  double now = 0.0;
  std::size_t remaining = ranges.size();
  std::vector<std::size_t> ready;
  ready.reserve(ranges.size());
  while (remaining != 0) {
    ready.clear();
    for (std::size_t index = 0; index < ranges.size(); ++index) {
      if (cursors[index] < ranges[index].end &&
          suffix_release_us[index] <= now) {
        ready.push_back(index);
      }
    }
    if (ready.empty()) {
      double next_release = std::numeric_limits<double>::infinity();
      for (std::size_t index = 0; index < ranges.size(); ++index) {
        if (cursors[index] < ranges[index].end) {
          next_release =
              std::min(next_release, suffix_release_us[index]);
        }
      }
      if (!std::isfinite(next_release) || next_release < now) {
        throw ProfileError("released predictor cannot advance to a suffix");
      }
      now = next_release;
      continue;
    }

    std::uint64_t restricted_sm = 0;
    double next_prefix_done = std::numeric_limits<double>::infinity();
    for (std::size_t index = 0; index < ranges.size(); ++index) {
      if (plans[index].uses_restricted_context &&
          prefix_done_us[index] > now) {
        restricted_sm += plans[index].restricted_actual_sm;
        next_prefix_done =
            std::min(next_prefix_done, prefix_done_us[index]);
      }
    }
    if (restricted_sm >= physical_sm) {
      if (!std::isfinite(next_prefix_done)) {
        throw ProfileError(
            "restricted prefixes leave no unrestricted SM capacity");
      }
      now = next_prefix_done;
      continue;
    }
    const std::uint32_t available_sm = static_cast<std::uint32_t>(
        static_cast<std::uint64_t>(physical_sm) - restricted_sm);
    double wave_service_us = 0.0;
    for (std::size_t index : ready) {
      const std::optional<double> duration = WorkloadEquivalentDuration(
          *ranges[index].profile, cursors[index], available_sm, quantile);
      if (!duration.has_value()) return std::nullopt;
      wave_service_us += *duration;
    }
    prediction.unrestricted_service_us += wave_service_us;
    now += wave_service_us +
           launch_overhead_us * static_cast<double>(ready.size());
    for (std::size_t index : ready) {
      ++cursors[index];
      if (cursors[index] == ranges[index].end) {
        prediction.per_model_completion_us[index] = now;
        --remaining;
      }
    }
  }
  prediction.completion_us = now;
  return prediction;
}

ExecutionCandidate BuildNsp(const std::vector<CanonicalRange>& ranges,
                            const DeterminerOptions& options) {
  ExecutionCandidate candidate;
  candidate.kind = ExecutionKind::kNsp;
  candidate.models.reserve(ranges.size());
  candidate.prediction.per_model.reserve(ranges.size());
  for (const CanonicalRange& range : ranges) {
    candidate.models.push_back(MakePlan(range, range.begin, 0, false));
  }
  const std::vector<double> zero_release(ranges.size(), 0.0);
  const std::optional<ReleasedUnrestrictedPrediction> released =
      PredictBlessWorkloadEquivalentTimeline(
          ranges, candidate.models, zero_release, zero_release,
          options.quantile, options.launch_overhead_us);
  if (!released.has_value()) {
    throw ProfileError("all-NSP prediction unexpectedly requires extrapolation");
  }
  candidate.prediction.unrestricted_suffix_us =
      released->unrestricted_service_us;
  std::uint64_t kernel_count = 0;
  for (const CanonicalRange& range : ranges) kernel_count += range.end - range.begin;
  candidate.prediction.launch_overhead_us =
      options.launch_overhead_us * static_cast<double>(kernel_count);
  candidate.prediction.predicted_completion_us = released->completion_us;
  candidate.nsp_model_count = static_cast<std::uint32_t>(ranges.size());
  for (std::size_t index = 0; index < ranges.size(); ++index) {
    const CanonicalRange& range = ranges[index];
    const double suffix = PredictBreadthFirst(
        {range}, {candidate.models[index]}, options.quantile);
    const double launch = options.launch_overhead_us *
                          static_cast<double>(range.end - range.begin);
    const double isolated = suffix + launch;
    ModelPredictionBreakdown prediction;
    prediction.model_id = range.model_id;
    prediction.unrestricted_suffix_us = suffix;
    prediction.launch_overhead_us = launch;
    prediction.predicted_completion_us =
        released->per_model_completion_us[index];
    prediction.concurrent_nsp_baseline_us = prediction.predicted_completion_us;
    prediction.isolated_nsp_us = isolated;
    prediction.selected_to_concurrent_nsp_ratio = 1.0;
    prediction.selected_to_isolated_nsp_ratio =
        prediction.predicted_completion_us / isolated;
    candidate.max_selected_to_concurrent_nsp_ratio = 1.0;
    candidate.max_selected_to_isolated_nsp_ratio = std::max(
        candidate.max_selected_to_isolated_nsp_ratio,
        prediction.selected_to_isolated_nsp_ratio);
    candidate.prediction.per_model.push_back(std::move(prediction));
  }
  ApplyDeadlineObjective(ranges, released->per_model_completion_us, options,
                         &candidate);
  return candidate;
}

std::optional<ExecutionCandidate> BuildAdaptive(
    const std::vector<CanonicalRange>& ranges,
    const std::vector<std::uint32_t>& selected_sms,
    const ExecutionCandidate& nsp_baseline,
    const DeterminerOptions& options) {
  ExecutionCandidate candidate;
  candidate.models.reserve(ranges.size());
  candidate.prediction.per_model.reserve(ranges.size());
  std::vector<double> prefix_done_us;
  std::vector<double> suffix_release_us;
  prefix_done_us.reserve(ranges.size());
  suffix_release_us.reserve(ranges.size());
  double restricted_max = 0.0;
  std::uint64_t nsp_kernel_count = 0;
  std::uint64_t semi_kernel_count = 0;

  for (std::size_t index = 0; index < ranges.size(); ++index) {
    const CanonicalRange& range = ranges[index];
    if (selected_sms[index] == 0) {
      ModelExecutionPlan plan = MakePlan(range, range.begin, 0, false);
      candidate.models.push_back(plan);
      prefix_done_us.push_back(0.0);
      suffix_release_us.push_back(0.0);
      nsp_kernel_count += range.end - range.begin;
      ++candidate.nsp_model_count;
      continue;
    }
    if (range.end - range.begin < 2U) return std::nullopt;
    const std::uint32_t split =
        range.begin + (range.end - range.begin) / 2U;
    ModelExecutionPlan plan =
        MakePlan(range, split, selected_sms[index], true);
    restricted_max = std::max(
        restricted_max,
        SumRange(ContextAt(*range.profile, selected_sms[index]), range.begin,
                 split, options.quantile));
    const double prefix_done =
        SumRange(ContextAt(*range.profile, selected_sms[index]), range.begin,
                 split, options.quantile) +
        options.launch_overhead_us * static_cast<double>(split - range.begin);
    prefix_done_us.push_back(prefix_done);
    suffix_release_us.push_back(prefix_done +
                                range.context_handoff_overhead_us);
    candidate.models.push_back(plan);
    semi_kernel_count += range.end - range.begin;
    ++candidate.semi_sp_model_count;
  }

  if (candidate.semi_sp_model_count == 0) {
    candidate.kind = ExecutionKind::kNsp;
  } else if (candidate.nsp_model_count == 0) {
    candidate.kind = ExecutionKind::kSemiSp;
  } else {
    candidate.kind = ExecutionKind::kMixed;
  }
  candidate.switch_count = candidate.semi_sp_model_count;

  const double nsp_launch =
      options.launch_overhead_us * static_cast<double>(nsp_kernel_count);
  double semi_context = 0.0;
  for (std::size_t index = 0; index < ranges.size(); ++index) {
    if (selected_sms[index] != 0) {
      semi_context += ranges[index].context_handoff_overhead_us;
    }
  }
  const double semi_launch =
      options.launch_overhead_us * static_cast<double>(semi_kernel_count);
  const std::optional<ReleasedUnrestrictedPrediction> released =
      PredictBlessWorkloadEquivalentTimeline(
          ranges, candidate.models, prefix_done_us, suffix_release_us,
          options.quantile, options.launch_overhead_us);
  if (!released.has_value()) return std::nullopt;
  candidate.prediction.restricted_prefix_us = restricted_max;
  candidate.prediction.unrestricted_suffix_us =
      released->unrestricted_service_us;
  candidate.prediction.context_overhead_us = semi_context;
  candidate.prediction.launch_overhead_us = nsp_launch + semi_launch;
  candidate.prediction.predicted_completion_us = released->completion_us;
  for (std::size_t index = 0; index < ranges.size(); ++index) {
    const CanonicalRange& range = ranges[index];
    const ModelExecutionPlan& plan = candidate.models[index];
    const double isolated_nsp =
        nsp_baseline.prediction.per_model[index].isolated_nsp_us;
    ModelPredictionBreakdown prediction;
    prediction.model_id = range.model_id;
    prediction.concurrent_nsp_baseline_us =
        nsp_baseline.prediction.per_model[index].concurrent_nsp_baseline_us;
    prediction.isolated_nsp_us = isolated_nsp;
    prediction.predicted_completion_us =
        released->per_model_completion_us[index];
    if (!plan.uses_restricted_context) {
      const std::optional<ReleasedUnrestrictedPrediction> model_unrestricted =
          PredictBlessWorkloadEquivalentTimeline(
              {range}, {plan}, {0.0}, {0.0}, options.quantile,
              options.launch_overhead_us);
      if (!model_unrestricted.has_value()) return std::nullopt;
      prediction.unrestricted_suffix_us =
          model_unrestricted->unrestricted_service_us;
      prediction.launch_overhead_us =
          options.launch_overhead_us *
          static_cast<double>(range.end - range.begin);
    } else {
      prediction.restricted_prefix_us = SumRange(
          ContextAt(*range.profile, plan.restricted_actual_sm), range.begin,
          plan.split_kernel, options.quantile);
      prediction.unrestricted_suffix_us = PredictBreadthFirst(
          {range}, {plan}, options.quantile);
      prediction.context_overhead_us = range.context_handoff_overhead_us;
      prediction.launch_overhead_us = options.launch_overhead_us *
                                      static_cast<double>(range.end - range.begin);
    }
    prediction.selected_to_isolated_nsp_ratio =
        prediction.predicted_completion_us / isolated_nsp;
    prediction.selected_to_concurrent_nsp_ratio =
        prediction.predicted_completion_us /
        prediction.concurrent_nsp_baseline_us;
    if (range.context_policy != ContextPolicy::kRestrictedOnly) {
      candidate.max_selected_to_concurrent_nsp_ratio = std::max(
          candidate.max_selected_to_concurrent_nsp_ratio,
          prediction.selected_to_concurrent_nsp_ratio);
    }
    candidate.max_selected_to_isolated_nsp_ratio = std::max(
        candidate.max_selected_to_isolated_nsp_ratio,
        prediction.selected_to_isolated_nsp_ratio);
    candidate.prediction.per_model.push_back(std::move(prediction));
  }
  ApplyDeadlineObjective(ranges, released->per_model_completion_us, options,
                         &candidate);
  return candidate;
}

bool Better(const ExecutionCandidate& left, const ExecutionCandidate& right) {
  if (left.predicted_feasible_deadline_misses !=
          right.predicted_feasible_deadline_misses ||
      left.max_feasible_deadline_ratio !=
          right.max_feasible_deadline_ratio ||
      left.deadline_weighted_completion_score !=
          right.deadline_weighted_completion_score) {
    return BetterDeadlineObjective(
        left.predicted_feasible_deadline_misses,
        left.max_feasible_deadline_ratio,
        left.deadline_weighted_completion_score,
        right.predicted_feasible_deadline_misses,
        right.max_feasible_deadline_ratio,
        right.deadline_weighted_completion_score);
  }
  if (left.prediction.predicted_completion_us <
      right.prediction.predicted_completion_us) return true;
  if (right.prediction.predicted_completion_us <
      left.prediction.predicted_completion_us) return false;
  if (left.switch_count != right.switch_count) {
    return left.switch_count < right.switch_count;
  }
  for (std::size_t index = 0; index < left.models.size(); ++index) {
    const ModelExecutionPlan& l = left.models[index];
    const ModelExecutionPlan& r = right.models[index];
    if (l.model_id != r.model_id) return l.model_id < r.model_id;
    if (l.restricted_actual_sm != r.restricted_actual_sm) {
      return l.restricted_actual_sm < r.restricted_actual_sm;
    }
  }
  return static_cast<int>(left.kind) < static_cast<int>(right.kind);
}

struct CandidateSearchOutcome {
  ExecutionCandidateAudit audit;
  bool has_switchable_range = false;
};

double OptimisticKernelDuration(const StaticKernelProfile& profile,
                                std::size_t kernel_index,
                                TimingQuantile quantile) {
  double result = std::numeric_limits<double>::infinity();
  for (const ProfileContext& context : profile.contexts) {
    result = std::min(result,
                      Duration(context.kernels.at(kernel_index), quantile));
  }
  return result;
}

struct AdaptiveChoicePrediction {
  std::uint32_t sm = 0;
  std::uint32_t split = 0;
  double prefix_done_us = 0.0;
  double suffix_release_us = 0.0;
  double earliest_completion_us = 0.0;
  double optimistic_suffix_work_us = 0.0;
  bool valid = true;
};

struct AdaptiveModelPredictionTable {
  std::vector<AdaptiveChoicePrediction> choices;
  std::vector<double> kernel_duration_by_available_sm;
  double minimum_earliest_completion_us =
      std::numeric_limits<double>::infinity();
  double minimum_suffix_release_us =
      std::numeric_limits<double>::infinity();
  double minimum_optimistic_suffix_work_us =
      std::numeric_limits<double>::infinity();
  bool all_choices_valid = true;
};

struct AdaptiveFastPrediction {
  double completion_us = 0.0;
  double max_selected_to_concurrent_nsp_ratio = 0.0;
  DeadlineObjective deadline{};
  bool preserves_nsp_or_deadline = true;
};

enum class CandidatePruneReason { kNone, kPareto, kIncumbent };

class AdaptiveCandidatePredictionTable {
 public:
  AdaptiveCandidatePredictionTable(
      const std::vector<CanonicalRange>& ranges,
      const DeterminerOptions& options)
      : ranges_(ranges), options_(options),
        physical_sm_(ranges.front().profile->physical_sm),
        cursors_(ranges.size()), completions_(ranges.size()),
        ready_(ranges.size()) {
    std::vector<bool> reachable_used_sm(options.restricted_sm_budget + 1U,
                                        false);
    reachable_used_sm[0] = true;
    for (const CanonicalRange& range : ranges) {
      std::vector<bool> next = reachable_used_sm;
      for (std::uint32_t used = 0; used < reachable_used_sm.size(); ++used) {
        if (!reachable_used_sm[used]) continue;
        for (std::uint32_t sm : range.sms) {
          if (used <= options.restricted_sm_budget - sm) {
            next[used + sm] = true;
          }
        }
      }
      reachable_used_sm = std::move(next);
    }
    std::vector<std::uint32_t> reachable_available_sms;
    for (std::uint32_t used = 0; used < reachable_used_sm.size(); ++used) {
      if (reachable_used_sm[used] && used < physical_sm_) {
        reachable_available_sms.push_back(physical_sm_ - used);
      }
    }
    per_model_.reserve(ranges.size());
    for (const CanonicalRange& range : ranges) {
      AdaptiveModelPredictionTable model;
      std::vector<double> optimistic_suffix(range.end + 1U, 0.0);
      for (std::uint32_t index = range.end; index > range.begin; --index) {
        optimistic_suffix[index - 1U] =
            optimistic_suffix[index] +
            OptimisticKernelDuration(*range.profile, index - 1U,
                                     options.quantile);
      }
      model.choices.reserve(range.sms.size() + 1U);
      const double launch_us =
          options.launch_overhead_us *
          static_cast<double>(range.end - range.begin);
      if (range.context_policy != ContextPolicy::kRestrictedOnly) {
        model.choices.push_back(
            {0, range.begin, 0.0, 0.0,
             optimistic_suffix[range.begin] + launch_us,
             optimistic_suffix[range.begin] + launch_us, true});
      }
      const bool restricted_valid = range.end - range.begin >= 2U;
      const std::uint32_t split =
          range.begin + (range.end - range.begin) / 2U;
      if (range.context_policy != ContextPolicy::kAny || restricted_valid) {
        for (std::uint32_t sm : range.sms) {
          if (restricted_valid) {
            const double prefix =
                SumRange(ContextAt(*range.profile, sm), range.begin, split,
                         options.quantile);
            const double prefix_done =
                prefix + options.launch_overhead_us *
                             static_cast<double>(split - range.begin);
            model.choices.push_back(
                {sm, split, prefix_done,
                 prefix_done + range.context_handoff_overhead_us,
                 prefix + optimistic_suffix[split] +
                     range.context_handoff_overhead_us + launch_us,
                 optimistic_suffix[split] +
                     options.launch_overhead_us *
                         static_cast<double>(range.end - split),
                 true});
          } else {
            model.choices.push_back(
                {sm, range.begin, 0.0, 0.0, 0.0, 0.0, false});
          }
        }
      }
      std::stable_sort(
          model.choices.begin(), model.choices.end(),
          [](const AdaptiveChoicePrediction& left,
             const AdaptiveChoicePrediction& right) {
            if (left.valid != right.valid) return left.valid;
            if (left.optimistic_suffix_work_us !=
                right.optimistic_suffix_work_us) {
              return left.optimistic_suffix_work_us <
                     right.optimistic_suffix_work_us;
            }
            return left.sm < right.sm;
          });
      for (const AdaptiveChoicePrediction& choice : model.choices) {
        model.minimum_earliest_completion_us = std::min(
            model.minimum_earliest_completion_us,
            choice.earliest_completion_us);
        model.minimum_suffix_release_us = std::min(
            model.minimum_suffix_release_us, choice.suffix_release_us);
        model.minimum_optimistic_suffix_work_us = std::min(
            model.minimum_optimistic_suffix_work_us,
            choice.optimistic_suffix_work_us);
        model.all_choices_valid = model.all_choices_valid && choice.valid;
      }
      const double invalid = std::numeric_limits<double>::quiet_NaN();
      model.kernel_duration_by_available_sm.assign(
          static_cast<std::size_t>(range.end - range.begin) *
              (physical_sm_ + 1U),
          invalid);
      for (std::uint32_t index = range.begin; index < range.end; ++index) {
        for (std::uint32_t available_sm : reachable_available_sms) {
          const std::optional<double> duration = WorkloadEquivalentDuration(
              *range.profile, index, available_sm, options.quantile);
          if (duration.has_value()) {
            model.kernel_duration_by_available_sm[
                static_cast<std::size_t>(index - range.begin) *
                    (physical_sm_ + 1U) +
                available_sm] = *duration;
          }
        }
      }
      per_model_.push_back(std::move(model));
    }
    const std::size_t count_states =
        (ranges_.size() + 1U) *
        (static_cast<std::size_t>(options_.restricted_sm_budget) + 1U) * 2U;
    descendant_count_memo_.assign(
        count_states, std::numeric_limits<std::uint64_t>::max());
  }

  const std::vector<AdaptiveChoicePrediction>& Choices(
      std::size_t model) const {
    return per_model_[model].choices;
  }

  CandidatePruneReason ProvesCannotImprove(
      const std::vector<const AdaptiveChoicePrediction*>& selected_choices,
      std::size_t selected_count,
      const ExecutionCandidate& nsp_baseline,
      const std::optional<double>& incumbent_completion_us) const {
    double global_completion_lower_bound = 0.0;
    double unrestricted_work_lower_bound = 0.0;
    bool pareto_rejected = false;
    for (std::size_t index = 0; index < ranges_.size(); ++index) {
      const AdaptiveChoicePrediction* found =
          index < selected_count ? selected_choices[index] : nullptr;
      if (found != nullptr && !found->valid) {
        return CandidatePruneReason::kNone;
      }
      if (found == nullptr && !per_model_[index].all_choices_valid) {
        return CandidatePruneReason::kNone;
      }
      const double earliest_completion_us =
          found == nullptr
              ? per_model_[index].minimum_earliest_completion_us
              : found->earliest_completion_us;
      const double optimistic_suffix_work_us =
          found == nullptr
              ? per_model_[index].minimum_optimistic_suffix_work_us
              : found->optimistic_suffix_work_us;
      const double concurrent_nsp =
          nsp_baseline.prediction.per_model[index]
              .concurrent_nsp_baseline_us;
      if (ranges_[index].context_policy != ContextPolicy::kRestrictedOnly &&
          !PreservesNspOrDeadline(ranges_[index], earliest_completion_us,
                                  concurrent_nsp, options_)) {
        pareto_rejected = true;
      }
      global_completion_lower_bound =
          std::max(global_completion_lower_bound,
                   earliest_completion_us);
      unrestricted_work_lower_bound += optimistic_suffix_work_us;
    }
    if (pareto_rejected) return CandidatePruneReason::kPareto;
    global_completion_lower_bound =
        std::max(global_completion_lower_bound,
                 unrestricted_work_lower_bound);
    for (std::size_t release_model = 0; release_model < selected_count;
         ++release_model) {
      const AdaptiveChoicePrediction* release_choice =
          selected_choices[release_model];
      double work_released_no_earlier = 0.0;
      for (std::size_t work_model = 0; work_model < ranges_.size();
           ++work_model) {
        const AdaptiveChoicePrediction* work_choice =
            work_model < selected_count ? selected_choices[work_model]
                                        : nullptr;
        const double earliest_release_us =
            work_choice == nullptr
                ? per_model_[work_model].minimum_suffix_release_us
                : work_choice->suffix_release_us;
        if (earliest_release_us >= release_choice->suffix_release_us) {
          work_released_no_earlier +=
              work_choice == nullptr
                  ? per_model_[work_model]
                        .minimum_optimistic_suffix_work_us
                  : work_choice->optimistic_suffix_work_us;
        }
      }
      global_completion_lower_bound = std::max(
          global_completion_lower_bound,
          release_choice->suffix_release_us + work_released_no_earlier);
    }
    const double pareto_tolerance = 1e-9 * std::max(
        {1.0, std::abs(nsp_baseline.prediction.predicted_completion_us),
         std::abs(global_completion_lower_bound)});
    const bool has_forced_restricted = std::any_of(
        ranges_.begin(), ranges_.end(), [](const CanonicalRange& range) {
          return range.context_policy == ContextPolicy::kRestrictedOnly;
        });
    if (!options_.ddl_aware && !has_forced_restricted &&
        nsp_baseline.prediction.predicted_completion_us + pareto_tolerance <
            global_completion_lower_bound) {
      return CandidatePruneReason::kPareto;
    }
    if (options_.ddl_aware || !incumbent_completion_us.has_value()) {
      return CandidatePruneReason::kNone;
    }
    const double tolerance = 1e-12 * std::max(
        {1.0, std::abs(*incumbent_completion_us),
         std::abs(global_completion_lower_bound)});
    return *incumbent_completion_us + tolerance <
                   global_completion_lower_bound
               ? CandidatePruneReason::kIncumbent
               : CandidatePruneReason::kNone;
  }

  std::uint64_t CountBudgetValidRestrictedDescendants(
      std::size_t index, std::uint32_t used,
      bool has_restricted_choice) {
    if (index == ranges_.size()) return has_restricted_choice ? 1U : 0U;
    const std::size_t state =
        ((index *
              (static_cast<std::size_t>(options_.restricted_sm_budget) + 1U) +
          used) *
             2U) +
        static_cast<std::size_t>(has_restricted_choice);
    std::uint64_t& memoized = descendant_count_memo_[state];
    if (memoized != std::numeric_limits<std::uint64_t>::max()) {
      return memoized;
    }
    memoized = 0;
    for (const AdaptiveChoicePrediction& choice : per_model_[index].choices) {
      if (choice.sm != 0 &&
          used > options_.restricted_sm_budget - choice.sm) {
        continue;
      }
      const std::uint64_t descendants =
          CountBudgetValidRestrictedDescendants(
              index + 1U, used + choice.sm,
              has_restricted_choice || choice.sm != 0);
      if (std::numeric_limits<std::uint64_t>::max() - memoized <
          descendants) {
        throw ProfileError("adaptive candidate count overflows uint64");
      }
      memoized += descendants;
    }
    return memoized;
  }

  std::optional<AdaptiveFastPrediction> Predict(
      const std::vector<const AdaptiveChoicePrediction*>& selected_choices,
      const ExecutionCandidate& nsp_baseline) {
    std::fill(completions_.begin(), completions_.end(), 0.0);
    for (std::size_t index = 0; index < ranges_.size(); ++index) {
      if (!selected_choices[index]->valid) {
        return std::nullopt;
      }
      cursors_[index] = selected_choices[index]->split;
    }
    double now = 0.0;
    std::size_t remaining = ranges_.size();
    while (remaining != 0) {
      std::size_t ready_count = 0;
      double next_release = std::numeric_limits<double>::infinity();
      std::uint64_t restricted_sm = 0;
      double next_prefix_done = std::numeric_limits<double>::infinity();
      for (std::size_t index = 0; index < ranges_.size(); ++index) {
        const AdaptiveChoicePrediction* choice = selected_choices[index];
        if (cursors_[index] < ranges_[index].end) {
          if (choice->suffix_release_us <= now) {
            ready_[ready_count++] = index;
          } else {
            next_release =
                std::min(next_release, choice->suffix_release_us);
          }
        }
        if (choice->sm != 0 && choice->prefix_done_us > now) {
          restricted_sm += choice->sm;
          next_prefix_done =
              std::min(next_prefix_done, choice->prefix_done_us);
        }
      }
      if (ready_count == 0) {
        if (!std::isfinite(next_release) || next_release < now) {
          throw ProfileError("released predictor cannot advance to a suffix");
        }
        now = next_release;
        continue;
      }
      if (restricted_sm >= physical_sm_) {
        if (!std::isfinite(next_prefix_done)) {
          throw ProfileError(
              "restricted prefixes leave no unrestricted SM capacity");
        }
        now = next_prefix_done;
        continue;
      }
      const std::uint32_t available_sm = static_cast<std::uint32_t>(
          static_cast<std::uint64_t>(physical_sm_) - restricted_sm);
      double wave_service_us = 0.0;
      for (std::size_t ready_index = 0; ready_index < ready_count;
           ++ready_index) {
        const std::size_t model = ready_[ready_index];
        const double duration =
            per_model_[model].kernel_duration_by_available_sm[
                static_cast<std::size_t>(
                    cursors_[model] - ranges_[model].begin) *
                    (physical_sm_ + 1U) +
                available_sm];
        if (!std::isfinite(duration)) return std::nullopt;
        wave_service_us += duration;
      }
      now += wave_service_us +
             options_.launch_overhead_us * static_cast<double>(ready_count);
      for (std::size_t ready_index = 0; ready_index < ready_count;
           ++ready_index) {
        const std::size_t model = ready_[ready_index];
        ++cursors_[model];
        if (cursors_[model] == ranges_[model].end) {
          completions_[model] = now;
          --remaining;
        }
      }
    }
    AdaptiveFastPrediction prediction;
    prediction.completion_us = now;
    for (std::size_t index = 0; index < ranges_.size(); ++index) {
      if (ranges_[index].context_policy != ContextPolicy::kRestrictedOnly) {
        prediction.max_selected_to_concurrent_nsp_ratio = std::max(
            prediction.max_selected_to_concurrent_nsp_ratio,
            completions_[index] /
                nsp_baseline.prediction.per_model[index]
                    .concurrent_nsp_baseline_us);
        prediction.preserves_nsp_or_deadline =
            prediction.preserves_nsp_or_deadline &&
            PreservesNspOrDeadline(
                ranges_[index], completions_[index],
                nsp_baseline.prediction.per_model[index]
                    .concurrent_nsp_baseline_us,
                options_);
      }
    }
    prediction.deadline =
        CalculateDeadlineObjective(ranges_, completions_, options_);
    return prediction;
  }

 private:
  const std::vector<CanonicalRange>& ranges_;
  const DeterminerOptions& options_;
  std::uint32_t physical_sm_ = 0;
  std::vector<AdaptiveModelPredictionTable> per_model_;
  std::vector<std::uint32_t> cursors_;
  std::vector<double> completions_;
  std::vector<std::size_t> ready_;
  std::vector<std::uint64_t> descendant_count_memo_;
};

void RecordAdmittedRestrictedCandidate(
    double predicted_completion_us, const ExecutionCandidate& nsp_baseline,
    ExecutionCandidateAudit* audit) {
  const double ratio = predicted_completion_us /
                       nsp_baseline.prediction.predicted_completion_us;
  if (audit->admitted_restricted_candidates == 0 ||
      ratio < audit->best_admitted_restricted_to_nsp_ratio) {
    audit->best_admitted_restricted_to_nsp_ratio = ratio;
  }
  ++audit->admitted_restricted_candidates;
}

void RecordAdmittedRestrictedCandidate(
    const ExecutionCandidate& candidate, const ExecutionCandidate& nsp_baseline,
    ExecutionCandidateAudit* audit) {
  RecordAdmittedRestrictedCandidate(
      candidate.prediction.predicted_completion_us, nsp_baseline, audit);
}

ExecutionKind AdaptiveKind(std::size_t restricted_count,
                           std::size_t model_count) {
  if (restricted_count == 0) return ExecutionKind::kNsp;
  return restricted_count == model_count ? ExecutionKind::kSemiSp
                                         : ExecutionKind::kMixed;
}

bool BetterAdaptivePrediction(
    const AdaptiveFastPrediction& left, std::size_t left_restricted_count,
    const std::vector<std::uint32_t>& left_sms,
    const AdaptiveFastPrediction& right, std::size_t right_restricted_count,
    const std::vector<std::uint32_t>& right_sms,
    const std::vector<CanonicalRange>& ranges) {
  if (left.deadline.feasible_misses != right.deadline.feasible_misses ||
      left.deadline.max_feasible_ratio !=
          right.deadline.max_feasible_ratio ||
      left.deadline.weighted_completion_score !=
          right.deadline.weighted_completion_score) {
    return BetterDeadlineObjective(
        left.deadline.feasible_misses, left.deadline.max_feasible_ratio,
        left.deadline.weighted_completion_score,
        right.deadline.feasible_misses, right.deadline.max_feasible_ratio,
        right.deadline.weighted_completion_score);
  }
  if (left.completion_us < right.completion_us) return true;
  if (right.completion_us < left.completion_us) return false;
  if (left_restricted_count != right_restricted_count) {
    return left_restricted_count < right_restricted_count;
  }
  for (std::size_t index = 0; index < ranges.size(); ++index) {
    const std::uint32_t left_actual_sm =
        left_sms[index] == 0 ? ranges[index].profile->physical_sm
                             : left_sms[index];
    const std::uint32_t right_actual_sm =
        right_sms[index] == 0 ? ranges[index].profile->physical_sm
                              : right_sms[index];
    if (left_actual_sm != right_actual_sm) {
      return left_actual_sm < right_actual_sm;
    }
  }
  return static_cast<int>(
             AdaptiveKind(left_restricted_count, ranges.size())) <
         static_cast<int>(
             AdaptiveKind(right_restricted_count, ranges.size()));
}

struct AdaptiveDecisionSearchResult {
  CandidateSearchOutcome outcome;
  ExecutionCandidate selected;
};

AdaptiveDecisionSearchResult SearchAdaptiveCandidates(
    const std::vector<CanonicalRange>& ranges,
    const DeterminerOptions& options) {
  AdaptiveDecisionSearchResult result;
  result.outcome.has_switchable_range = std::any_of(
      ranges.begin(), ranges.end(), [](const CanonicalRange& range) {
        return range.context_policy != ContextPolicy::kUnrestrictedOnly &&
               range.end - range.begin >= 2U;
      });
  const ExecutionCandidate nsp_baseline = BuildNsp(ranges, options);
  AdaptiveCandidatePredictionTable predictions(ranges, options);
  std::vector<std::uint32_t> selected_sms(ranges.size(), 0);
  std::vector<const AdaptiveChoicePrediction*> selected_choices(
      ranges.size(), nullptr);
  std::vector<std::uint32_t> best_sms(ranges.size(), 0);
  const bool nsp_is_legal = std::all_of(
      ranges.begin(), ranges.end(), [](const CanonicalRange& range) {
        return range.context_policy != ContextPolicy::kRestrictedOnly;
      });
  bool has_selected = nsp_is_legal;
  std::optional<double> best_completion_us =
      nsp_is_legal
          ? std::optional<double>(
                nsp_baseline.prediction.predicted_completion_us)
          : std::nullopt;
  AdaptiveFastPrediction best_prediction;
  if (nsp_is_legal) {
    best_prediction.completion_us =
        nsp_baseline.prediction.predicted_completion_us;
    best_prediction.max_selected_to_concurrent_nsp_ratio = 1.0;
    best_prediction.deadline =
        {nsp_baseline.predicted_feasible_deadline_misses,
         nsp_baseline.max_feasible_deadline_ratio,
         nsp_baseline.deadline_weighted_completion_score};
  }
  std::size_t best_restricted_count = 0;

  const auto record_pruned_subtree =
      [&](CandidatePruneReason reason, std::size_t next_index,
          std::uint32_t used, std::size_t restricted_count) {
        if (reason == CandidatePruneReason::kNone ||
            (reason == CandidatePruneReason::kIncumbent &&
             result.outcome.audit.admitted_restricted_candidates == 0)) {
          return false;
        }
        const std::uint64_t descendants =
            predictions.CountBudgetValidRestrictedDescendants(
                next_index, used, restricted_count != 0);
        if (descendants == 0) return false;
        result.outcome.audit.budget_valid_restricted_attempts += descendants;
        if (reason == CandidatePruneReason::kPareto) {
          result.outcome.audit.successful_restricted_predictions += descendants;
          result.outcome.audit.pareto_rejected_restricted_candidates +=
              descendants;
        } else {
          result.outcome.audit.lower_bound_pruned_restricted_candidates +=
              descendants;
        }
        return true;
      };

  std::function<void(std::size_t, std::uint32_t, std::size_t)> visit =
      [&](std::size_t index, std::uint32_t used,
          std::size_t restricted_count) {
        if (index == ranges.size()) {
          if (restricted_count == 0) return;
          ++result.outcome.audit.budget_valid_restricted_attempts;
          const std::optional<AdaptiveFastPrediction> prediction =
              predictions.Predict(selected_choices, nsp_baseline);
          if (!prediction.has_value()) return;
          ++result.outcome.audit.successful_restricted_predictions;
          if (!prediction->preserves_nsp_or_deadline) {
            ++result.outcome.audit.pareto_rejected_restricted_candidates;
            return;
          }
          RecordAdmittedRestrictedCandidate(
              prediction->completion_us, nsp_baseline,
              &result.outcome.audit);
          if (!has_selected ||
              BetterAdaptivePrediction(
                  *prediction, restricted_count, selected_sms,
                  best_prediction, best_restricted_count, best_sms, ranges)) {
            has_selected = true;
            best_completion_us = prediction->completion_us;
            best_prediction = *prediction;
            best_restricted_count = restricted_count;
            best_sms = selected_sms;
          }
          return;
        }
        for (const AdaptiveChoicePrediction& choice :
             predictions.Choices(index)) {
          if (choice.sm != 0 &&
              used > options.restricted_sm_budget - choice.sm) {
            continue;
          }
          selected_sms[index] = choice.sm;
          selected_choices[index] = &choice;
          const std::uint32_t next_used = used + choice.sm;
          const std::size_t next_restricted_count =
              restricted_count +
              static_cast<std::size_t>(choice.sm != 0);
          const CandidatePruneReason prune_reason =
              predictions.ProvesCannotImprove(
                  selected_choices, index + 1U, nsp_baseline,
                  best_completion_us);
          if (!record_pruned_subtree(prune_reason, index + 1U, next_used,
                                     next_restricted_count)) {
            visit(index + 1U, next_used, next_restricted_count);
          }
        }
  };
  visit(0, 0, 0);
  if (!has_selected) {
    const bool has_forced_restricted = std::any_of(
        ranges.begin(), ranges.end(), [](const CanonicalRange& range) {
          return range.context_policy == ContextPolicy::kRestrictedOnly;
        });
    if (has_forced_restricted && options.allow_forced_context_fallback) {
      std::vector<std::uint32_t> forced_sms(ranges.size(), 0);
      bool valid_forced_shape = true;
      for (std::size_t index = 0; index < ranges.size(); ++index) {
        if (ranges[index].context_policy == ContextPolicy::kRestrictedOnly) {
          if (ranges[index].sms.empty() ||
              ranges[index].end - ranges[index].begin < 2U) {
            valid_forced_shape = false;
            break;
          }
          forced_sms[index] = ranges[index].sms.front();
        }
      }
      if (valid_forced_shape) {
        const std::optional<ExecutionCandidate> predicted_forced = BuildAdaptive(
            ranges, forced_sms, nsp_baseline, options);
        ExecutionCandidate forced = predicted_forced.has_value()
                                        ? *predicted_forced
                                        : nsp_baseline;
        if (!predicted_forced.has_value()) {
          forced.switch_count = 0;
          forced.semi_sp_model_count = 0;
          forced.nsp_model_count = ranges.size();
          forced.prediction.restricted_prefix_us = 0.0;
          forced.prediction.context_overhead_us = 0.0;
          forced.prediction.predicted_completion_us = 0.0;
          forced.max_selected_to_concurrent_nsp_ratio = 1.0;
          forced.max_selected_to_isolated_nsp_ratio = 0.0;
          for (std::size_t index = 0; index < ranges.size(); ++index) {
            if (forced_sms[index] != 0) {
              const CanonicalRange& range = ranges[index];
              const std::uint32_t split =
                  range.begin + (range.end - range.begin) / 2U;
              forced.models[index] =
                  MakePlan(range, split, forced_sms[index], true);
              ModelPredictionBreakdown& prediction =
                  forced.prediction.per_model[index];
              prediction.restricted_prefix_us = SumRange(
                  ContextAt(*range.profile, forced_sms[index]), range.begin,
                  split, options.quantile);
              prediction.unrestricted_suffix_us = SumRange(
                  range.profile->contexts.front(), split, range.end,
                  options.quantile);
              prediction.context_overhead_us =
                  range.context_handoff_overhead_us;
              prediction.launch_overhead_us =
                  options.launch_overhead_us *
                  static_cast<double>(range.end - range.begin);
              prediction.predicted_completion_us =
                  prediction.restricted_prefix_us +
                  prediction.unrestricted_suffix_us +
                  prediction.context_overhead_us +
                  prediction.launch_overhead_us;
              prediction.selected_to_concurrent_nsp_ratio =
                  prediction.predicted_completion_us /
                  prediction.concurrent_nsp_baseline_us;
              prediction.selected_to_isolated_nsp_ratio =
                  prediction.predicted_completion_us /
                  prediction.isolated_nsp_us;
              ++forced.switch_count;
              ++forced.semi_sp_model_count;
              --forced.nsp_model_count;
              forced.prediction.restricted_prefix_us = std::max(
                  forced.prediction.restricted_prefix_us,
                  prediction.restricted_prefix_us);
              forced.prediction.context_overhead_us +=
                  prediction.context_overhead_us;
            }
            forced.prediction.predicted_completion_us = std::max(
                forced.prediction.predicted_completion_us,
                forced.prediction.per_model[index].predicted_completion_us);
            forced.max_selected_to_isolated_nsp_ratio = std::max(
                forced.max_selected_to_isolated_nsp_ratio,
                forced.prediction.per_model[index]
                    .selected_to_isolated_nsp_ratio);
          }
          forced.kind = AdaptiveKind(
              forced.semi_sp_model_count, ranges.size());
        }
        ++result.outcome.audit.budget_valid_restricted_attempts;
        ++result.outcome.audit.successful_restricted_predictions;
        RecordAdmittedRestrictedCandidate(
            forced, nsp_baseline, &result.outcome.audit);
        result.selected = std::move(forced);
        return result;
      }
    }
    throw ProfileError("no legal native execution configuration");
  }
  if (best_restricted_count == 0) {
    result.selected = nsp_baseline;
    return result;
  }
  std::optional<ExecutionCandidate> materialized =
      BuildAdaptive(ranges, best_sms, nsp_baseline, options);
  const double tolerance =
      1e-9 * std::max(1.0, std::abs(*best_completion_us));
  if (!materialized.has_value() ||
      std::abs(materialized->prediction.predicted_completion_us -
               *best_completion_us) > tolerance) {
    throw std::logic_error(
        "adaptive precomputed prediction differs from materialized winner");
  }
  result.selected = std::move(*materialized);
  return result;
}

template <typename Visitor>
CandidateSearchOutcome VisitCandidates(
    const std::vector<CanonicalRange>& ranges,
    const DeterminerOptions& options, Visitor&& visitor) {
  CandidateSearchOutcome outcome;
  outcome.has_switchable_range = std::any_of(
      ranges.begin(), ranges.end(), [](const CanonicalRange& range) {
        return range.context_policy != ContextPolicy::kUnrestrictedOnly &&
               range.end - range.begin >= 2U;
      });
  const ExecutionCandidate nsp_baseline = BuildNsp(ranges, options);
  std::vector<std::uint32_t> selected(ranges.size(), 0);

  if (options.require_forced_switch) {
    const std::size_t restricted_range_count = static_cast<std::size_t>(
        std::count_if(ranges.begin(), ranges.end(), [](const auto& range) {
          return range.context_policy != ContextPolicy::kUnrestrictedOnly;
        }));
    std::function<void(std::size_t, std::uint32_t)> visit =
        [&](std::size_t index, std::uint32_t used) {
          if (index == ranges.size()) {
            if (options.require_full_restricted_budget &&
                restricted_range_count > 1U &&
                used != options.restricted_sm_budget) {
              return;
            }
            const std::size_t restricted_count = static_cast<std::size_t>(
                std::count_if(selected.begin(), selected.end(),
                              [](std::uint32_t sm) { return sm != 0; }));
            if (restricted_count != 0) {
              ++outcome.audit.budget_valid_restricted_attempts;
            }
            std::optional<ExecutionCandidate> candidate = BuildAdaptive(
                ranges, selected, nsp_baseline, options);
            if (!candidate.has_value()) return;
            if (restricted_count != 0) {
              ++outcome.audit.successful_restricted_predictions;
              RecordAdmittedRestrictedCandidate(*candidate, nsp_baseline,
                                                 &outcome.audit);
            }
            visitor(std::move(*candidate));
            return;
          }
          if (ranges[index].context_policy ==
              ContextPolicy::kUnrestrictedOnly) {
            selected[index] = 0;
            visit(index + 1U, used);
            return;
          }
          for (std::uint32_t sm : ranges[index].sms) {
            if (used > options.restricted_sm_budget - sm) continue;
            selected[index] = sm;
            visit(index + 1U, used + sm);
          }
        };
    visit(0, 0);
    return outcome;
  }

  std::vector<std::vector<std::uint32_t>> choices(ranges.size());
  for (std::size_t index = 0; index < ranges.size(); ++index) {
    const CanonicalRange& range = ranges[index];
    if (range.context_policy == ContextPolicy::kUnrestrictedOnly ||
        (range.context_policy == ContextPolicy::kAny &&
         range.end - range.begin < 2U)) {
      choices[index].push_back(0);
      continue;
    }
    if (range.context_policy == ContextPolicy::kAny) {
      choices[index].push_back(0);
    }
    choices[index].insert(choices[index].end(), range.sms.begin(),
                          range.sms.end());
  }

  std::function<void(std::size_t, std::uint32_t, std::size_t)> visit =
      [&](std::size_t index, std::uint32_t used,
          std::size_t restricted_count) {
        if (index == ranges.size()) {
          if (restricted_count == 0) {
            visitor(ExecutionCandidate(nsp_baseline));
            return;
          }
          ++outcome.audit.budget_valid_restricted_attempts;
          std::optional<ExecutionCandidate> candidate = BuildAdaptive(
              ranges, selected, nsp_baseline, options);
          if (!candidate.has_value()) return;
          ++outcome.audit.successful_restricted_predictions;
          bool preserves_nsp_or_deadline = true;
          for (std::size_t model = 0; model < ranges.size(); ++model) {
            if (ranges[model].context_policy ==
                ContextPolicy::kRestrictedOnly) {
              continue;
            }
            preserves_nsp_or_deadline =
                preserves_nsp_or_deadline &&
                PreservesNspOrDeadline(
                    ranges[model],
                    candidate->prediction.per_model[model]
                        .predicted_completion_us,
                    nsp_baseline.prediction.per_model[model]
                        .concurrent_nsp_baseline_us,
                    options);
          }
          if (!preserves_nsp_or_deadline) {
            ++outcome.audit.pareto_rejected_restricted_candidates;
            return;
          }
          RecordAdmittedRestrictedCandidate(*candidate, nsp_baseline,
                                             &outcome.audit);
          visitor(std::move(*candidate));
          return;
        }
        for (std::uint32_t sm : choices[index]) {
          if (sm != 0 && used > options.restricted_sm_budget - sm) continue;
          selected[index] = sm;
          visit(index + 1U, used + sm,
                restricted_count + static_cast<std::size_t>(sm != 0));
        }
      };
  visit(0, 0, 0);
  return outcome;
}

}  // namespace

const char* ExecutionDecisionReasonName(
    ExecutionDecisionReason reason) noexcept {
  switch (reason) {
    case ExecutionDecisionReason::kRestrictedSelected:
      return "restricted_selected";
    case ExecutionDecisionReason::kNspNoSwitchableRange:
      return "nsp_no_switchable_range";
    case ExecutionDecisionReason::kNspNoValidRestrictedCandidate:
      return "nsp_no_valid_restricted_candidate";
    case ExecutionDecisionReason::kNspAllRestrictedParetoRejected:
      return "nsp_all_restricted_pareto_rejected";
    case ExecutionDecisionReason::kNspPredictedNotSlower:
      return "nsp_predicted_not_slower";
  }
  return "invalid";
}

ExecutionConfigurationDeterminer::ExecutionConfigurationDeterminer(
    DeterminerOptions options)
    : options_(options) {
  if (options_.restricted_sm_budget == 0 ||
      !std::isfinite(options_.context_switch_overhead_us) ||
      options_.context_switch_overhead_us < 0.0 ||
      !std::isfinite(options_.launch_overhead_us) ||
      options_.launch_overhead_us < 0.0 ||
      !std::isfinite(options_.max_per_model_nsp_slowdown) ||
      options_.max_per_model_nsp_slowdown < 1.0) {
    throw std::invalid_argument("invalid execution determiner options");
  }
}

std::vector<ExecutionCandidate> ExecutionConfigurationDeterminer::Enumerate(
    const std::vector<ActiveSquadRange>& active) const {
  const std::vector<CanonicalRange> ranges =
      Canonicalize(active, options_);
  std::vector<ExecutionCandidate> candidates;
  (void)VisitCandidates(ranges, options_, [&](ExecutionCandidate candidate) {
    candidates.push_back(std::move(candidate));
  });
  if (candidates.empty()) {
    throw ProfileError("no legal native execution configuration");
  }
  return candidates;
}

ExecutionDecision ExecutionConfigurationDeterminer::Decide(
    const std::vector<ActiveSquadRange>& active) const {
  const std::vector<CanonicalRange> ranges =
      Canonicalize(active, options_);
  std::optional<ExecutionCandidate> selected;
  CandidateSearchOutcome outcome;
  if (options_.require_forced_switch) {
    outcome = VisitCandidates(
        ranges, options_, [&](ExecutionCandidate candidate) {
          if (!selected.has_value() || Better(candidate, *selected)) {
            selected = std::move(candidate);
          }
        });
  } else {
    AdaptiveDecisionSearchResult search =
        SearchAdaptiveCandidates(ranges, options_);
    outcome = std::move(search.outcome);
    selected = std::move(search.selected);
  }
  if (!selected.has_value()) {
    throw ProfileError("no legal native execution configuration");
  }

  ExecutionDecision decision;
  decision.selected = std::move(*selected);
  decision.audit = outcome.audit;
  if (decision.selected.switch_count != 0) {
    decision.reason = ExecutionDecisionReason::kRestrictedSelected;
  } else if (!outcome.has_switchable_range) {
    decision.reason = ExecutionDecisionReason::kNspNoSwitchableRange;
  } else if (decision.audit.successful_restricted_predictions == 0) {
    decision.reason =
        ExecutionDecisionReason::kNspNoValidRestrictedCandidate;
  } else if (decision.audit.admitted_restricted_candidates == 0) {
    decision.reason =
        ExecutionDecisionReason::kNspAllRestrictedParetoRejected;
  } else {
    decision.reason = ExecutionDecisionReason::kNspPredictedNotSlower;
  }
  return decision;
}

ExecutionCandidate ExecutionConfigurationDeterminer::Choose(
    const std::vector<ActiveSquadRange>& active) const {
  return Decide(active).selected;
}

}  // namespace costm::native
