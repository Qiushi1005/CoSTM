#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string_view>

namespace costm::native {

enum class SquadModelRole : std::uint8_t {
  kHp,
  kBe,
};

struct KernelDurationProfileView {
  const double* duration_us = nullptr;
  const double* cumulative_tau_us = nullptr;
  std::uint32_t kernel_count = 0;
  double total_duration_us = 0.0;
};

struct SquadModelScheduleInput {
  std::string_view model_id;
  SquadModelRole role = SquadModelRole::kBe;
  std::uint32_t cursor = 0;
  std::uint32_t kernel_count = 0;
  KernelDurationProfileView unrestricted;
  double elapsed_us = 0.0;
  // Zero preserves the historical full-tail scheduling window. Otherwise the
  // scheduler cannot allocate beyond this kernel boundary in this epoch.
  std::uint32_t schedule_kernel_limit = 0;
  double deadline_slack_us = std::numeric_limits<double>::infinity();
  bool ddl_interference_critical = false;
};

struct SquadScheduleOptions {
  std::uint32_t max_kernels = 50;
  std::uint32_t max_consecutive_hp_squads = 4;
  std::uint32_t current_hp_streak = 0;
  bool allow_single_kernel_ranges = false;
  // Complete this truncated BE window before distributing the remaining budget.
  std::size_t required_be_model_index =
      std::numeric_limits<std::size_t>::max();
  bool prefer_be_completion = false;
  // Ablation mode: make one scheduling epoch span every active request.
  bool full_remaining_ranges = false;
  bool ddl_aware = false;
};

struct SquadKernelRange {
  std::size_t model_index = 0;
  std::string_view model_id;
  std::uint32_t begin_kernel = 0;
  std::uint32_t end_kernel = 0;
};

enum class SquadScheduleStatus : std::uint8_t {
  kScheduled,
  kInvalidInput,
  kNoLegalCandidate,
};

struct SquadScheduleResult {
  SquadScheduleStatus status = SquadScheduleStatus::kInvalidInput;
  const SquadKernelRange* ranges = nullptr;
  std::size_t range_count = 0;
  std::uint32_t total_kernels = 0;
  std::uint32_t next_hp_streak = 0;
  bool hp_priority_round = false;
  bool be_completion_reserved = false;
  std::size_t be_completion_model_index =
      std::numeric_limits<std::size_t>::max();

  explicit operator bool() const noexcept {
    return status == SquadScheduleStatus::kScheduled;
  }
};

class ProfileSquadScheduler {
 public:
  explicit ProfileSquadScheduler(std::size_t max_models);
  ProfileSquadScheduler(const ProfileSquadScheduler&) = delete;
  ProfileSquadScheduler& operator=(const ProfileSquadScheduler&) = delete;
  ProfileSquadScheduler(ProfileSquadScheduler&&) = delete;
  ProfileSquadScheduler& operator=(ProfileSquadScheduler&&) = delete;
  ~ProfileSquadScheduler();

  SquadScheduleResult Schedule(const SquadModelScheduleInput* models,
                               std::size_t model_count,
                               SquadScheduleOptions options) noexcept;

  std::size_t max_models() const noexcept { return max_models_; }

 private:
  struct ScratchModel;

  bool Validate(const SquadModelScheduleInput* models,
                std::size_t model_count,
                SquadScheduleOptions options) noexcept;
  void ResetScratch(const SquadModelScheduleInput* models,
                    std::size_t model_count) noexcept;
  void AssignStableRanks(const SquadModelScheduleInput* models,
                         std::size_t model_count) noexcept;
  double ProgressDebt(const SquadModelScheduleInput& model,
                      const ScratchModel& scratch) const noexcept;
  std::uint32_t MinimumLegalTake(
      const ScratchModel& scratch,
      bool allow_single_kernel_ranges) const noexcept;
  std::uint32_t NextLegalTake(
      const ScratchModel& scratch,
      bool allow_single_kernel_ranges) const noexcept;
  std::size_t SelectByDebt(const SquadModelScheduleInput* models,
                           std::size_t model_count, SquadModelRole role,
                           std::uint32_t budget,
                           bool allow_single_kernel_ranges) const noexcept;
  std::size_t SelectCompletingBe(
      const SquadModelScheduleInput* models, std::size_t model_count,
      std::uint32_t budget, bool allow_single_kernel_ranges,
      bool ddl_aware) const noexcept;
  bool AllocateFair(const SquadModelScheduleInput* models,
                    std::size_t model_count, SquadModelRole role,
                    std::uint32_t* budget,
                    bool allow_single_kernel_ranges) noexcept;
  bool AllocateHpPriority(const SquadModelScheduleInput* models,
                          std::size_t model_count,
                          std::uint32_t* budget,
                          bool allow_single_kernel_ranges) noexcept;
  SquadScheduleResult BuildResult(const SquadModelScheduleInput* models,
                                  std::size_t model_count,
                                  SquadScheduleOptions options,
                                  bool hp_priority_round,
                                  bool hp_selected,
                                  bool be_completion_reserved,
                                  std::size_t be_completion_model_index) noexcept;

  std::size_t max_models_ = 0;
  std::unique_ptr<ScratchModel[]> scratch_;
  std::unique_ptr<SquadKernelRange[]> ranges_;
  std::uint32_t hp_round_robin_rank_ = 0;
  std::uint32_t be_round_robin_rank_ = 0;
};

}  // namespace costm::native
