#include "squad_scheduler.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace costm::native {

namespace {

constexpr std::size_t kNoModel = std::numeric_limits<std::size_t>::max();

bool IsSupportedRole(SquadModelRole role) noexcept {
  switch (role) {
    case SquadModelRole::kHp:
    case SquadModelRole::kBe:
      return true;
  }
  return false;
}

}  // namespace

struct ProfileSquadScheduler::ScratchModel {
  std::uint32_t remaining = 0;
  std::uint32_t allocated = 0;
  std::uint32_t stable_rank = 0;
  std::uint32_t role_population = 0;
  bool active = false;
};

ProfileSquadScheduler::ProfileSquadScheduler(std::size_t max_models)
    : max_models_(max_models) {
  if (max_models == 0 ||
      max_models > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument(
        "squad scheduler max_models is outside the supported range");
  }
  scratch_ = std::make_unique<ScratchModel[]>(max_models);
  ranges_ = std::make_unique<SquadKernelRange[]>(max_models);
}

ProfileSquadScheduler::~ProfileSquadScheduler() = default;

bool ProfileSquadScheduler::Validate(
    const SquadModelScheduleInput* models, std::size_t model_count,
    SquadScheduleOptions options) noexcept {
  if (models == nullptr || model_count == 0 || model_count > max_models_ ||
      options.max_kernels < 2 ||
      options.max_consecutive_hp_squads == 0 ||
      options.current_hp_streak > options.max_consecutive_hp_squads) {
    return false;
  }
  bool hp_model_present = false;
  for (std::size_t model_index = 0; model_index < model_count; ++model_index) {
    const SquadModelScheduleInput& model = models[model_index];
    const KernelDurationProfileView& profile = model.unrestricted;
    const std::uint32_t schedule_limit =
        model.schedule_kernel_limit == 0 ? model.kernel_count
                                         : model.schedule_kernel_limit;
    if (model.model_id.empty() || !IsSupportedRole(model.role) ||
        model.kernel_count < 2 || model.cursor > model.kernel_count ||
        schedule_limit < model.cursor || schedule_limit > model.kernel_count ||
        profile.kernel_count != model.kernel_count ||
        profile.duration_us == nullptr ||
        profile.cumulative_tau_us == nullptr ||
        !std::isfinite(profile.total_duration_us) ||
        profile.total_duration_us <= 0.0 || !std::isfinite(model.elapsed_us) ||
        model.elapsed_us < 0.0 ||
        (options.ddl_aware && !std::isfinite(model.deadline_slack_us)) ||
        (model.ddl_interference_critical &&
         (!options.ddl_aware || model.role != SquadModelRole::kHp))) {
      return false;
    }
    for (std::size_t prior = 0; prior < model_index; ++prior) {
      if (models[prior].model_id == model.model_id) return false;
    }
    double prior_tau = 0.0;
    for (std::uint32_t kernel = 0; kernel < model.kernel_count; ++kernel) {
      const double duration = profile.duration_us[kernel];
      const double tau = profile.cumulative_tau_us[kernel];
      if (!std::isfinite(duration) || duration < 0.0 ||
          !std::isfinite(tau) || tau < 0.0 || tau < prior_tau) {
        return false;
      }
      prior_tau = tau;
    }
    hp_model_present = hp_model_present || model.role == SquadModelRole::kHp;
  }
  if (options.required_be_model_index != kNoModel &&
      (options.required_be_model_index >= model_count || hp_model_present ||
       models[options.required_be_model_index].cursor >=
           models[options.required_be_model_index].kernel_count)) {
    return false;
  }
  return true;
}

void ProfileSquadScheduler::ResetScratch(
    const SquadModelScheduleInput* models, std::size_t model_count) noexcept {
  for (std::size_t model_index = 0; model_index < model_count; ++model_index) {
    ScratchModel& scratch = scratch_[model_index];
    const std::uint32_t schedule_limit =
        models[model_index].schedule_kernel_limit == 0
            ? models[model_index].kernel_count
            : models[model_index].schedule_kernel_limit;
    scratch.remaining = schedule_limit - models[model_index].cursor;
    scratch.allocated = 0;
    scratch.stable_rank = 0;
    scratch.role_population = 0;
    scratch.active = scratch.remaining != 0;
  }
}

void ProfileSquadScheduler::AssignStableRanks(
    const SquadModelScheduleInput* models, std::size_t model_count) noexcept {
  for (std::size_t model_index = 0; model_index < model_count; ++model_index) {
    if (!scratch_[model_index].active) continue;
    std::uint32_t rank = 0;
    std::uint32_t population = 0;
    for (std::size_t other_index = 0; other_index < model_count;
         ++other_index) {
      if (!scratch_[other_index].active ||
          models[other_index].role != models[model_index].role) {
        continue;
      }
      ++population;
      if (models[other_index].model_id < models[model_index].model_id) ++rank;
    }
    scratch_[model_index].stable_rank = rank;
    scratch_[model_index].role_population = population;
  }
}

double ProfileSquadScheduler::ProgressDebt(
    const SquadModelScheduleInput& model,
    const ScratchModel& scratch) const noexcept {
  const std::uint32_t scheduled_kernel = model.cursor + scratch.allocated;
  const double scheduled_tau =
      scheduled_kernel == 0
          ? 0.0
          : model.unrestricted.cumulative_tau_us[scheduled_kernel - 1];
  return (scheduled_tau - model.elapsed_us) /
         model.unrestricted.total_duration_us;
}

std::uint32_t ProfileSquadScheduler::MinimumLegalTake(
    const ScratchModel& scratch,
    bool allow_single_kernel_ranges) const noexcept {
  const std::uint32_t available = scratch.remaining - scratch.allocated;
  if (available == 0) return 0;
  if (available == 1) return allow_single_kernel_ranges ? 1 : 0;
  if (available == 3 && !allow_single_kernel_ranges) return 3;
  return 2;
}

std::uint32_t ProfileSquadScheduler::NextLegalTake(
    const ScratchModel& scratch,
    bool allow_single_kernel_ranges) const noexcept {
  const std::uint32_t available = scratch.remaining - scratch.allocated;
  if (available == 0) return 0;
  if (scratch.allocated == 0) {
    return MinimumLegalTake(scratch, allow_single_kernel_ranges);
  }
  if (available == 1) return allow_single_kernel_ranges ? 1 : 0;
  return available == 2 ? 2 : 1;
}

std::size_t ProfileSquadScheduler::SelectByDebt(
    const SquadModelScheduleInput* models, std::size_t model_count,
    SquadModelRole role, std::uint32_t budget,
    bool allow_single_kernel_ranges) const noexcept {
  std::size_t selected = kNoModel;
  double selected_debt = 0.0;
  double selected_slack_us = 0.0;
  std::uint32_t selected_distance = 0;
  const std::uint32_t round_robin_rank =
      role == SquadModelRole::kHp ? hp_round_robin_rank_
                                  : be_round_robin_rank_;
  for (std::size_t model_index = 0; model_index < model_count; ++model_index) {
    const ScratchModel& scratch = scratch_[model_index];
    if (!scratch.active || models[model_index].role != role) continue;
    const std::uint32_t take =
        NextLegalTake(scratch, allow_single_kernel_ranges);
    if (take == 0 || take > budget) continue;
    const double debt = ProgressDebt(models[model_index], scratch);
    const double slack_us = models[model_index].deadline_slack_us;
    const std::uint32_t population = scratch.role_population;
    const std::uint32_t cursor =
        population == 0 ? 0 : round_robin_rank % population;
    const std::uint32_t distance =
        population == 0
            ? 0
            : (scratch.stable_rank + population - cursor) % population;
    bool prefer = selected == kNoModel;
    const bool ddl_rank = std::isfinite(slack_us) &&
                          std::isfinite(selected_slack_us);
    if (!prefer && ddl_rank) {
      const bool candidate_feasible = slack_us >= 0.0;
      const bool selected_feasible = selected_slack_us >= 0.0;
      prefer = candidate_feasible != selected_feasible
                   ? candidate_feasible
                   : candidate_feasible
                         ? slack_us < selected_slack_us
                         : slack_us > selected_slack_us;
    }
    if (!prefer && (!ddl_rank || slack_us == selected_slack_us)) {
      prefer = debt < selected_debt ||
        (debt == selected_debt && distance < selected_distance) ||
        (debt == selected_debt && distance == selected_distance &&
         models[model_index].model_id < models[selected].model_id);
    }
    if (prefer) {
      selected = model_index;
      selected_debt = debt;
      selected_slack_us = slack_us;
      selected_distance = distance;
    }
  }
  return selected;
}

std::size_t ProfileSquadScheduler::SelectCompletingBe(
    const SquadModelScheduleInput* models, std::size_t model_count,
    std::uint32_t budget, bool allow_single_kernel_ranges,
    bool ddl_aware) const noexcept {
  std::size_t selected = kNoModel;
  double selected_work = 0.0;
  double selected_slack_us = 0.0;
  for (std::size_t model_index = 0; model_index < model_count; ++model_index) {
    const ScratchModel& candidate = scratch_[model_index];
    if (!candidate.active ||
        models[model_index].role != SquadModelRole::kBe) {
      continue;
    }
    std::uint64_t required = candidate.remaining;
    bool feasible = true;
    bool competing_be = false;
    for (std::size_t other_index = 0; other_index < model_count;
         ++other_index) {
      if (other_index == model_index || !scratch_[other_index].active ||
          models[other_index].role != SquadModelRole::kBe) {
        continue;
      }
      competing_be = true;
      const std::uint32_t reservation = MinimumLegalTake(
          scratch_[other_index], allow_single_kernel_ranges);
      if (reservation == 0) {
        feasible = false;
        break;
      }
      required += reservation;
    }
    if (!competing_be || !feasible || required > budget) {
      continue;
    }
    double work = 0.0;
    for (std::uint32_t kernel = models[model_index].cursor;
         kernel < models[model_index].kernel_count; ++kernel) {
      work += models[model_index].unrestricted.duration_us[kernel];
    }
    const double slack_us = models[model_index].deadline_slack_us;
    bool prefer = selected == kNoModel;
    if (!prefer && ddl_aware) {
      const bool candidate_feasible = slack_us >= 0.0;
      const bool selected_feasible = selected_slack_us >= 0.0;
      prefer = candidate_feasible != selected_feasible
                   ? candidate_feasible
                   : candidate_feasible
                         ? slack_us < selected_slack_us
                         : slack_us > selected_slack_us;
    }
    if (!prefer && (!ddl_aware || slack_us == selected_slack_us)) {
      prefer = work < selected_work ||
               (work == selected_work &&
                models[model_index].model_id < models[selected].model_id);
    }
    if (prefer) {
      selected = model_index;
      selected_work = work;
      selected_slack_us = slack_us;
    }
  }
  return selected;
}

bool ProfileSquadScheduler::AllocateFair(
    const SquadModelScheduleInput* models, std::size_t model_count,
    SquadModelRole role, std::uint32_t* budget,
    bool allow_single_kernel_ranges) noexcept {
  bool allocated_any = false;
  while (*budget != 0) {
    const std::size_t selected =
        SelectByDebt(models, model_count, role, *budget,
                     allow_single_kernel_ranges);
    if (selected == kNoModel) break;
    ScratchModel& scratch = scratch_[selected];
    const std::uint32_t take =
        NextLegalTake(scratch, allow_single_kernel_ranges);
    scratch.allocated += take;
    *budget -= take;
    allocated_any = true;
    const std::uint32_t population = scratch.role_population;
    if (population != 0) {
      std::uint32_t& rank = role == SquadModelRole::kHp
                                ? hp_round_robin_rank_
                                : be_round_robin_rank_;
      rank = (scratch.stable_rank + 1) % population;
    }
  }
  return allocated_any;
}

bool ProfileSquadScheduler::AllocateHpPriority(
    const SquadModelScheduleInput* models, std::size_t model_count,
    std::uint32_t* budget, bool allow_single_kernel_ranges) noexcept {
  std::uint32_t be_reservation = 0;
  for (std::size_t model_index = 0; model_index < model_count; ++model_index) {
    if (!scratch_[model_index].active ||
        models[model_index].role != SquadModelRole::kBe) {
      continue;
    }
    const std::uint32_t take = MinimumLegalTake(
        scratch_[model_index], allow_single_kernel_ranges);
    if (take == 0 || take > *budget - std::min(*budget, be_reservation)) {
      return false;
    }
    be_reservation += take;
  }
  if (be_reservation > *budget || *budget - be_reservation < 2) return false;
  for (std::size_t model_index = 0; model_index < model_count; ++model_index) {
    if (!scratch_[model_index].active ||
        models[model_index].role != SquadModelRole::kBe) {
      continue;
    }
    const std::uint32_t take = MinimumLegalTake(
        scratch_[model_index], allow_single_kernel_ranges);
    scratch_[model_index].allocated = take;
    *budget -= take;
  }
  const bool hp_selected =
      AllocateFair(models, model_count, SquadModelRole::kHp, budget,
                   allow_single_kernel_ranges);
  if (!hp_selected) return false;
  AllocateFair(models, model_count, SquadModelRole::kBe, budget,
               allow_single_kernel_ranges);
  return true;
}

SquadScheduleResult ProfileSquadScheduler::BuildResult(
    const SquadModelScheduleInput* models, std::size_t model_count,
    SquadScheduleOptions options, bool hp_priority_round,
    bool hp_selected, bool be_completion_reserved,
    std::size_t be_completion_model_index) noexcept {
  SquadScheduleResult result;
  result.status = SquadScheduleStatus::kScheduled;
  result.ranges = ranges_.get();
  result.hp_priority_round = hp_priority_round;
  result.be_completion_reserved = be_completion_reserved;
  result.be_completion_model_index = be_completion_model_index;
  for (std::size_t model_index = 0; model_index < model_count; ++model_index) {
    const std::uint32_t count = scratch_[model_index].allocated;
    if (count == 0) continue;
    SquadKernelRange& range = ranges_[result.range_count++];
    range.model_index = model_index;
    range.model_id = models[model_index].model_id;
    range.begin_kernel = models[model_index].cursor;
    range.end_kernel = range.begin_kernel + count;
    result.total_kernels += count;
  }
  if (hp_priority_round && hp_selected) {
    result.next_hp_streak =
        options.current_hp_streak < options.max_consecutive_hp_squads
            ? options.current_hp_streak + 1
            : options.max_consecutive_hp_squads;
  } else {
    result.next_hp_streak = 0;
  }
  return result;
}

SquadScheduleResult ProfileSquadScheduler::Schedule(
    const SquadModelScheduleInput* models, std::size_t model_count,
    SquadScheduleOptions options) noexcept {
  SquadScheduleResult failed;
  failed.ranges = ranges_.get();
  failed.next_hp_streak = options.current_hp_streak;
  if (!Validate(models, model_count, options)) return failed;
  ResetScratch(models, model_count);
  for (std::size_t model_index = 0; model_index < model_count; ++model_index) {
    if (!options.allow_single_kernel_ranges && scratch_[model_index].active &&
        scratch_[model_index].remaining == 1) {
      failed.status = SquadScheduleStatus::kNoLegalCandidate;
      return failed;
    }
  }
  AssignStableRanks(models, model_count);

  if (options.full_remaining_ranges) {
    std::uint64_t required = 0;
    for (std::size_t model_index = 0; model_index < model_count;
         ++model_index) {
      required += scratch_[model_index].remaining;
    }
    if (required == 0 || required > options.max_kernels) {
      failed.status = SquadScheduleStatus::kNoLegalCandidate;
      return failed;
    }
    for (std::size_t model_index = 0; model_index < model_count;
         ++model_index) {
      scratch_[model_index].allocated = scratch_[model_index].remaining;
    }
    return BuildResult(models, model_count, options, false, false, false,
                       kNoModel);
  }

  bool hp_active = false;
  bool be_active = false;
  for (std::size_t model_index = 0; model_index < model_count; ++model_index) {
    if (!scratch_[model_index].active) continue;
    if (models[model_index].role == SquadModelRole::kHp) {
      hp_active = true;
    } else {
      be_active = true;
    }
  }
  std::size_t required_be_model_index = options.required_be_model_index;
  bool be_completion_reserved = false;
  if (required_be_model_index == kNoModel && options.prefer_be_completion &&
      !hp_active) {
    required_be_model_index = SelectCompletingBe(
        models, model_count, options.max_kernels,
        options.allow_single_kernel_ranges, options.ddl_aware);
    be_completion_reserved = required_be_model_index != kNoModel;
  }
  std::uint32_t budget = options.max_kernels;
  bool selected = false;
  if (required_be_model_index != kNoModel) {
    ScratchModel& required = scratch_[required_be_model_index];
    const std::uint32_t take = required.remaining;
    if (take == 0 || take > budget) {
      failed.status = SquadScheduleStatus::kNoLegalCandidate;
      return failed;
    }
    required.allocated = take;
    budget -= take;
    selected = true;
  }
  const bool forced_fairness =
      hp_active && be_active &&
      options.current_hp_streak >= options.max_consecutive_hp_squads;
  const bool hp_priority_round = hp_active && !forced_fairness;
  const bool ddl_exclusive_hp =
      hp_priority_round && be_active && options.ddl_aware &&
      std::any_of(models, models + model_count,
                  [](const SquadModelScheduleInput& model) {
                    return model.role == SquadModelRole::kHp &&
                           model.ddl_interference_critical;
                  });
  bool hp_selected = false;
  if (ddl_exclusive_hp) {
    hp_selected =
        AllocateFair(models, model_count, SquadModelRole::kHp, &budget,
                     options.allow_single_kernel_ranges);
    selected = selected || hp_selected;
  } else if (hp_priority_round && be_active) {
    const bool allocated = AllocateHpPriority(
        models, model_count, &budget, options.allow_single_kernel_ranges);
    selected = selected || allocated;
    hp_selected = allocated;
  } else if (hp_priority_round) {
    hp_selected =
        AllocateFair(models, model_count, SquadModelRole::kHp, &budget,
                     options.allow_single_kernel_ranges);
    selected = selected || hp_selected;
  } else {
    if (be_completion_reserved) {
      budget = std::min(budget, 2U);
    }
    selected = AllocateFair(models, model_count, SquadModelRole::kBe, &budget,
                            options.allow_single_kernel_ranges) ||
               selected;
  }
  if (!selected) {
    for (std::size_t model_index = 0; model_index < model_count; ++model_index) {
      scratch_[model_index].allocated = 0;
    }
    failed.status = SquadScheduleStatus::kNoLegalCandidate;
    return failed;
  }
  return BuildResult(models, model_count, options, hp_priority_round,
                     hp_selected, be_completion_reserved,
                     be_completion_reserved ? required_be_model_index
                                            : kNoModel);
}

}  // namespace costm::native
