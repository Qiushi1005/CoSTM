#include "kernel_profiler.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <exception>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "cuda_status.h"

namespace costm::native {
namespace {

ResourceCreationCounters AddCounters(const ResourceCreationCounters& left,
                                     const ResourceCreationCounters& right) {
  return {left.contexts + right.contexts,
          left.streams + right.streams,
          left.events + right.events,
          left.modules + right.modules,
          left.function_registrations + right.function_registrations,
          left.vmm_arenas + right.vmm_arenas};
}

ResourceCreationCounters Difference(const ResourceCreationCounters& after,
                                    const ResourceCreationCounters& before) {
  const auto subtract = [](std::uint64_t lhs, std::uint64_t rhs) {
    if (lhs < rhs) throw std::logic_error("resource creation counter regressed");
    return lhs - rhs;
  };
  return {subtract(after.contexts, before.contexts),
          subtract(after.streams, before.streams),
          subtract(after.events, before.events),
          subtract(after.modules, before.modules),
          subtract(after.function_registrations,
                   before.function_registrations),
          subtract(after.vmm_arenas, before.vmm_arenas)};
}

bool AnyCreations(const ResourceCreationCounters& counters) {
  return counters.contexts != 0 || counters.streams != 0 ||
         counters.events != 0 || counters.modules != 0 ||
         counters.function_registrations != 0 || counters.vmm_arenas != 0;
}

std::uint64_t CheckedProduct(
    const std::array<std::uint32_t, 3>& dimensions, const char* label) {
  std::uint64_t result = 1;
  for (std::uint32_t dimension : dimensions) {
    if (dimension == 0) {
      throw std::invalid_argument(std::string(label) +
                                  " dimensions must be positive");
    }
    if (result > std::numeric_limits<std::uint64_t>::max() / dimension) {
      throw std::overflow_error(std::string(label) +
                                " dimension product overflows uint64");
    }
    result *= dimension;
  }
  return result;
}

bool IsSha256(const std::string& value) {
  return value.size() == 64 &&
         std::all_of(value.begin(), value.end(), [](unsigned char character) {
           return (character >= '0' && character <= '9') ||
                  (character >= 'a' && character <= 'f');
         });
}

void WriteCounters(std::ostringstream& output,
                   const ResourceCreationCounters& counters) {
  output << "{\"contexts\":" << counters.contexts
         << ",\"events\":" << counters.events
         << ",\"function_registrations\":"
         << counters.function_registrations << ",\"modules\":"
         << counters.modules << ",\"streams\":" << counters.streams
         << ",\"vmm_arenas\":" << counters.vmm_arenas << '}';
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

std::string CsvField(const std::string& value) {
  if (value.find_first_of(",\"\r\n") == std::string::npos) return value;
  std::string result = "\"";
  for (char character : value) {
    if (character == '"') result.push_back('"');
    result.push_back(character);
  }
  result.push_back('"');
  return result;
}

void RequireFiniteNonnegative(double value, const char* label) {
  if (!std::isfinite(value) || value < 0.0) {
    throw std::runtime_error(std::string(label) +
                             " must be finite and nonnegative");
  }
}

void ValidateReport(const KernelProfileReport& report) {
  if (report.schema_version != 2 || report.model_id.empty() ||
      !IsSha256(report.manifest_sha256) || !IsSha256(report.plan_sha256) ||
      report.device_ordinal < 0 || report.physical_sm == 0 ||
      report.warmups == 0 || report.repeats < 2 || !report.correctness ||
      report.contexts.empty()) {
    throw std::invalid_argument("kernel profile report metadata is invalid");
  }
  if (AnyCreations(report.measurement_creations)) {
    throw std::invalid_argument(
        "kernel profile report has measurement-time resource creations");
  }
  std::vector<std::uint32_t> actual_sm;
  actual_sm.reserve(report.contexts.size());
  std::size_t expected_kernels = 0;
  for (std::size_t context_index = 0; context_index < report.contexts.size();
       ++context_index) {
    const ContextProfileSummary& context = report.contexts[context_index];
    if (context.slot_id != context_index || context.requested_sm == 0 ||
        context.actual_sm == 0 || context.actual_sm > report.physical_sm ||
        context.repeats != report.repeats || !context.correctness ||
        context.full_request_samples_us.size() != report.repeats ||
        context.kernels.empty()) {
      throw std::invalid_argument("kernel profile context summary is invalid");
    }
    if (context_index == 0 &&
        (context.restricted || context.actual_sm != report.physical_sm)) {
      throw std::invalid_argument("first profile context must be unrestricted");
    }
    if (context_index != 0 && !context.restricted) {
      throw std::invalid_argument("noninitial profile context must be restricted");
    }
    if (std::find(actual_sm.begin(), actual_sm.end(), context.actual_sm) !=
        actual_sm.end()) {
      throw std::invalid_argument("profile actual SM counts must be unique");
    }
    actual_sm.push_back(context.actual_sm);
    RequireFiniteNonnegative(context.full_request_p50_us,
                             "full request p50");
    RequireFiniteNonnegative(context.full_request_p95_us,
                             "full request p95");
    for (double sample : context.full_request_samples_us) {
      RequireFiniteNonnegative(sample, "full request sample");
    }
    if (context_index == 0) {
      expected_kernels = context.kernels.size();
    } else if (context.kernels.size() != expected_kernels) {
      throw std::invalid_argument("profile contexts have different kernel counts");
    }
    double previous_tau_p50 = 0.0;
    double previous_tau_p95 = 0.0;
    for (std::size_t ordinal = 0; ordinal < context.kernels.size(); ++ordinal) {
      const KernelProfileSummary& kernel = context.kernels[ordinal];
      if (kernel.ordinal != ordinal || kernel.kernel_id != ordinal ||
          kernel.symbol.empty()) {
        throw std::invalid_argument("kernel profile identity is invalid");
      }
      const KernelSmDemand& demand = kernel.sm_demand;
      if (demand.grid_blocks == 0 || demand.block_threads == 0 ||
          demand.block_threads >
              static_cast<std::uint64_t>(std::numeric_limits<int>::max()) ||
          demand.max_active_blocks_per_sm == 0 || demand.demand_sm == 0 ||
          demand.demand_sm > report.physical_sm ||
          demand.source != "cuda_grid_block_upper_bound" ||
          !std::isfinite(demand.demand_fraction) ||
          demand.demand_fraction <= 0.0 || demand.demand_fraction > 1.0) {
        throw std::invalid_argument("kernel SM demand is invalid");
      }
      const std::uint32_t expected_demand = static_cast<std::uint32_t>(
          std::min<std::uint64_t>(demand.grid_blocks, report.physical_sm));
      const double expected_fraction =
          static_cast<double>(expected_demand) /
          static_cast<double>(report.physical_sm);
      if (demand.demand_sm != expected_demand ||
          std::abs(demand.demand_fraction - expected_fraction) > 0.500001e-6) {
        throw std::invalid_argument("kernel SM demand formula is invalid");
      }
      if (context_index != 0) {
        const KernelProfileSummary& reference =
            report.contexts.front().kernels[ordinal];
        const KernelSmDemand& expected = reference.sm_demand;
        if (kernel.kernel_id != reference.kernel_id ||
            kernel.symbol != reference.symbol ||
            demand.grid_blocks != expected.grid_blocks ||
            demand.block_threads != expected.block_threads ||
            demand.max_active_blocks_per_sm !=
                expected.max_active_blocks_per_sm ||
            demand.demand_sm != expected.demand_sm ||
            demand.demand_fraction != expected.demand_fraction ||
            demand.source != expected.source) {
          throw std::invalid_argument(
              "kernel SM demand identity differs across contexts");
        }
      }
      RequireFiniteNonnegative(kernel.duration_p50_us, "kernel duration p50");
      RequireFiniteNonnegative(kernel.duration_p95_us, "kernel duration p95");
      RequireFiniteNonnegative(kernel.tau_p50_us, "kernel tau p50");
      RequireFiniteNonnegative(kernel.tau_p95_us, "kernel tau p95");
      if (kernel.tau_p50_us < previous_tau_p50 ||
          kernel.tau_p95_us < previous_tau_p95) {
        throw std::invalid_argument("kernel profile tau must be monotonic");
      }
      previous_tau_p50 = kernel.tau_p50_us;
      previous_tau_p95 = kernel.tau_p95_us;
    }
  }
}

}  // namespace

KernelSmDemand ComputeMaximumActiveSmDemand(
    const std::array<std::uint32_t, 3>& grid,
    const std::array<std::uint32_t, 3>& block,
    int max_active_blocks_per_sm, std::uint32_t physical_sm) {
  if (max_active_blocks_per_sm <= 0) {
    throw std::runtime_error(
        "CUDA occupancy returned a nonpositive active-block count");
  }
  if (physical_sm == 0) {
    throw std::invalid_argument("physical SM count must be positive");
  }
  KernelSmDemand result;
  result.grid_blocks = CheckedProduct(grid, "grid");
  result.block_threads = CheckedProduct(block, "block");
  if (result.block_threads >
      static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
    throw std::overflow_error("block thread count does not fit CUDA occupancy API");
  }
  result.max_active_blocks_per_sm =
      static_cast<std::uint32_t>(max_active_blocks_per_sm);
  result.demand_sm = static_cast<std::uint32_t>(
      std::min<std::uint64_t>(result.grid_blocks, physical_sm));
  result.demand_fraction =
      static_cast<double>(result.demand_sm) / static_cast<double>(physical_sm);
  result.source = "cuda_grid_block_upper_bound";
  return result;
}

double ProfilePercentile(std::vector<double> samples, double quantile) {
  if (samples.empty()) throw std::invalid_argument("percentile samples are empty");
  if (!std::isfinite(quantile) || quantile < 0.0 || quantile > 1.0) {
    throw std::invalid_argument("percentile quantile must be in [0, 1]");
  }
  for (double sample : samples) RequireFiniteNonnegative(sample, "profile sample");
  std::sort(samples.begin(), samples.end());
  const double position =
      quantile * static_cast<double>(samples.size() - 1U);
  const auto lower = static_cast<std::size_t>(std::floor(position));
  const auto upper = static_cast<std::size_t>(std::ceil(position));
  const double fraction = position - static_cast<double>(lower);
  return samples[lower] + fraction * (samples[upper] - samples[lower]);
}

NativeKernelProfiler::NativeKernelProfiler(NativeExecutor& executor)
    : executor_(executor) {
  executor_.RequireOperational();
  if (executor_.request_active_) {
    throw std::logic_error("cannot construct profiler during an active request");
  }
  if (executor_.profiler_active_) {
    throw std::logic_error("executor already has an active profiler");
  }
  executor_.context_pool_->RequireSmCanariesPassed();
  executor_.AssertRequiredArenasInitialized();
  executor_.profiler_active_ = true;
  try {
    CreateEventBanks();
    QueryKernelSmDemands();
  } catch (...) {
    DestroyEventBanksNoexcept();
    executor_.profiler_active_ = false;
    throw;
  }
}

void NativeKernelProfiler::QueryKernelSmDemands() {
  ContextSlot& slot = executor_.context_pool_->unrestricted();
  ScopedCurrentContext current(slot.context());
  const std::uint32_t physical_sm = executor_.context_pool_->physical_sm();
  kernel_sm_demands_.clear();
  kernel_sm_demands_.reserve(executor_.launches_.size());
  for (const NativeExecutor::BoundLaunch& launch : executor_.launches_) {
    const std::uint64_t block_threads = CheckedProduct(launch.block, "block");
    if (block_threads >
        static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
      throw std::overflow_error(
          "block thread count does not fit CUDA occupancy API");
    }
    int max_active_blocks_per_sm = 0;
    CheckCuda(cuOccupancyMaxActiveBlocksPerMultiprocessor(
                  &max_active_blocks_per_sm, slot.function(launch.kernel_id),
                  static_cast<int>(block_threads), launch.shared_bytes),
              "cuOccupancyMaxActiveBlocksPerMultiprocessor(profile deployment)");
    kernel_sm_demands_.push_back(ComputeMaximumActiveSmDemand(
        launch.grid, launch.block, max_active_blocks_per_sm, physical_sm));
  }
}

NativeKernelProfiler::~NativeKernelProfiler() {
  DestroyEventBanksNoexcept();
  executor_.profiler_active_ = false;
}

void NativeKernelProfiler::CreateEventBanks() {
  const std::size_t kernel_count = executor_.launches_.size();
  const std::vector<ContextSlot*> slots = executor_.context_pool_->slots();
  banks_.reserve(slots.size());
  try {
    for (ContextSlot* slot : slots) {
      banks_.push_back({});
      EventBank& bank = banks_.back();
      bank.slot = slot;
      bank.boundaries.assign(kernel_count + 1U, nullptr);
      ScopedCurrentContext current(slot->context());
      for (CUevent& event : bank.boundaries) {
        CheckCuda(cuEventCreate(&event, CU_EVENT_DEFAULT),
                  "cuEventCreate(profile boundary)");
        ++profiler_event_creations_;
      }
    }
  } catch (...) {
    DestroyEventBanksNoexcept();
    throw;
  }
}

void NativeKernelProfiler::DestroyEventBanksNoexcept() noexcept {
  for (EventBank& bank : banks_) {
    if (bank.slot == nullptr) continue;
    try {
      ScopedCurrentContext current(bank.slot->context());
      for (CUevent& event : bank.boundaries) {
        if (event != nullptr) cuEventDestroy(event);
        event = nullptr;
      }
    } catch (...) {
      executor_.Poison();
    }
  }
  banks_.clear();
}

ResourceCreationCounters NativeKernelProfiler::CreationSnapshot() const {
  ResourceCreationCounters profiler{};
  profiler.events = profiler_event_creations_;
  return AddCounters(executor_.TotalCreationCounters(), profiler);
}

void NativeKernelProfiler::RunIteration(EventBank& bank, double* durations_us,
                                        double* full_request_us) {
  try {
    ContextSlot& slot = *bank.slot;
    executor_.AssertSlotCanLaunch(slot);
    ScopedCurrentContext current(slot.context());
    CheckCuda(cuEventRecord(bank.boundaries.front(), slot.stream()),
              "cuEventRecord(profile boundary zero)");
    for (std::size_t index = 0; index < executor_.launches_.size(); ++index) {
      NativeExecutor::BoundLaunch& launch = executor_.launches_[index];
      CheckCuda(cuLaunchKernel(
                    slot.function(launch.kernel_id), launch.grid[0], launch.grid[1],
                    launch.grid[2], launch.block[0], launch.block[1], launch.block[2],
                    launch.shared_bytes, slot.stream(), launch.kernel_params.data(),
                    nullptr),
                "cuLaunchKernel(profile)");
      CheckCuda(cuEventRecord(bank.boundaries[index + 1U], slot.stream()),
                "cuEventRecord(profile boundary)");
    }
    CheckCuda(cuEventSynchronize(bank.boundaries.back()),
              "cuEventSynchronize(profile final boundary)");

    if (durations_us == nullptr && full_request_us == nullptr) return;
    if (durations_us == nullptr || full_request_us == nullptr) {
      throw std::invalid_argument("profile iteration outputs must be both null or nonnull");
    }
    for (std::size_t index = 0; index < executor_.launches_.size(); ++index) {
      float elapsed_ms = 0.0F;
      CheckCuda(cuEventElapsedTime(&elapsed_ms, bank.boundaries[index],
                                   bank.boundaries[index + 1U]),
                "cuEventElapsedTime(profile kernel)");
      durations_us[index] = static_cast<double>(elapsed_ms) * 1000.0;
      RequireFiniteNonnegative(durations_us[index], "kernel duration");
    }
    float full_ms = 0.0F;
    CheckCuda(cuEventElapsedTime(&full_ms, bank.boundaries.front(),
                                 bank.boundaries.back()),
              "cuEventElapsedTime(profile request)");
    *full_request_us = static_cast<double>(full_ms) * 1000.0;
    RequireFiniteNonnegative(*full_request_us, "full request duration");
  } catch (...) {
    executor_.Poison();
    throw;
  }
}

ConcurrentPairProfileSummary NativeKernelProfiler::RunConcurrentPair(
    NativeKernelProfiler& first, std::uint32_t first_sm,
    NativeKernelProfiler& second, std::uint32_t second_sm,
    std::uint32_t warmups, std::uint32_t repeats) {
  if (&first == &second) {
    throw std::invalid_argument("concurrent pair requires two profilers");
  }
  if (warmups == 0 || repeats < 2) {
    throw std::invalid_argument(
        "pair profile requires positive warmups and at least two repeats");
  }
  if (first.ran_ || second.ran_) {
    throw std::logic_error("pair profile cannot follow a complete kernel profile");
  }
  NativeExecutor& first_executor = first.executor_;
  NativeExecutor& second_executor = second.executor_;
  const std::uint32_t physical_sm =
      first_executor.context_pool_->physical_sm();
  if (second_executor.context_pool_->physical_sm() != physical_sm ||
      first_executor.config_.device_ordinal != second_executor.config_.device_ordinal ||
      first_sm + second_sm > physical_sm) {
    throw std::invalid_argument(
        "pair contexts must share one device and fit its physical SM budget");
  }
  const auto find_bank = [](NativeKernelProfiler& profiler,
                            std::uint32_t actual_sm) -> EventBank* {
    const auto selected = std::find_if(
        profiler.banks_.begin(), profiler.banks_.end(),
        [actual_sm](const EventBank& bank) {
          return bank.slot != nullptr && bank.slot->is_restricted() &&
                 bank.slot->actual_sm() == actual_sm;
        });
    if (selected == profiler.banks_.end()) {
      throw std::invalid_argument("pair profile SM is absent from the context pool");
    }
    return &*selected;
  };
  std::array<NativeKernelProfiler*, 2> profilers = {&first, &second};
  std::array<EventBank*, 2> banks = {
      find_bank(first, first_sm), find_bank(second, second_sm)};

  const auto run_iteration = [&]() {
    std::array<double, 2> elapsed_us{};
    std::array<std::uint64_t, 2> launch_ns{};
    std::array<std::exception_ptr, 2> failures{};
    std::atomic<unsigned int> ready{0};
    std::atomic<bool> release{false};
    std::array<std::thread, 2> threads;
    for (std::size_t model_index = 0; model_index < threads.size(); ++model_index) {
      threads[model_index] = std::thread([&, model_index] {
        bool announced = false;
        try {
          NativeKernelProfiler& profiler = *profilers[model_index];
          NativeExecutor& executor = profiler.executor_;
          EventBank& bank = *banks[model_index];
          ContextSlot& slot = *bank.slot;
          executor.AssertSlotCanLaunch(slot);
          ScopedCurrentContext current(slot.context());
          ready.fetch_add(1, std::memory_order_release);
          announced = true;
          while (!release.load(std::memory_order_acquire)) {
            std::this_thread::yield();
          }
          launch_ns[model_index] = static_cast<std::uint64_t>(
              std::chrono::duration_cast<std::chrono::nanoseconds>(
                  std::chrono::steady_clock::now().time_since_epoch())
                  .count());
          CheckCuda(cuEventRecord(bank.boundaries.front(), slot.stream()),
                    "cuEventRecord(pair boundary zero)");
          for (std::size_t kernel = 0; kernel < executor.launches_.size(); ++kernel) {
            NativeExecutor::BoundLaunch& launch = executor.launches_[kernel];
            CheckCuda(cuLaunchKernel(
                          slot.function(launch.kernel_id), launch.grid[0],
                          launch.grid[1], launch.grid[2], launch.block[0],
                          launch.block[1], launch.block[2], launch.shared_bytes,
                          slot.stream(), launch.kernel_params.data(), nullptr),
                      "cuLaunchKernel(pair profile)");
            CheckCuda(cuEventRecord(bank.boundaries[kernel + 1U], slot.stream()),
                      "cuEventRecord(pair boundary)");
          }
          CheckCuda(cuEventSynchronize(bank.boundaries.back()),
                    "cuEventSynchronize(pair final boundary)");
          float elapsed_ms = 0.0F;
          CheckCuda(cuEventElapsedTime(&elapsed_ms, bank.boundaries.front(),
                                       bank.boundaries.back()),
                    "cuEventElapsedTime(pair request)");
          elapsed_us[model_index] = static_cast<double>(elapsed_ms) * 1000.0;
          RequireFiniteNonnegative(elapsed_us[model_index],
                                   "pair request duration");
        } catch (...) {
          failures[model_index] = std::current_exception();
          if (!announced) ready.fetch_add(1, std::memory_order_release);
        }
      });
    }
    while (ready.load(std::memory_order_acquire) != threads.size()) {
      std::this_thread::yield();
    }
    release.store(true, std::memory_order_release);
    for (std::thread& thread : threads) thread.join();
    for (const std::exception_ptr& failure : failures) {
      if (failure != nullptr) {
        first_executor.Poison();
        second_executor.Poison();
        std::rethrow_exception(failure);
      }
    }
    const std::uint64_t skew_ns =
        launch_ns[0] > launch_ns[1] ? launch_ns[0] - launch_ns[1]
                                     : launch_ns[1] - launch_ns[0];
    return std::pair{elapsed_us, static_cast<double>(skew_ns) / 1000.0};
  };

  for (std::uint32_t warmup = 0; warmup < warmups; ++warmup) {
    (void)run_iteration();
  }
  ConcurrentPairProfileSummary result;
  result.actual_sm = {banks[0]->slot->actual_sm(), banks[1]->slot->actual_sm()};
  result.full_request_samples_us[0].reserve(repeats);
  result.full_request_samples_us[1].reserve(repeats);
  result.host_launch_skew_us.reserve(repeats);
  for (std::uint32_t repeat = 0; repeat < repeats; ++repeat) {
    const auto [elapsed, skew] = run_iteration();
    result.full_request_samples_us[0].push_back(elapsed[0]);
    result.full_request_samples_us[1].push_back(elapsed[1]);
    result.host_launch_skew_us.push_back(skew);
  }
  return result;
}

ContextProfileSummary NativeKernelProfiler::ProfileContext(
    EventBank& bank, std::uint32_t warmups, std::uint32_t repeats) {
  for (std::uint32_t index = 0; index < warmups; ++index) {
    RunIteration(bank, nullptr, nullptr);
  }

  const std::size_t kernel_count = executor_.launches_.size();
  std::vector<double> durations(kernel_count, 0.0);
  std::vector<std::vector<double>> kernel_samples(
      kernel_count, std::vector<double>(repeats, 0.0));
  std::vector<std::vector<double>> tau_samples(
      kernel_count, std::vector<double>(repeats, 0.0));
  std::vector<double> full_samples(repeats, 0.0);
  for (std::uint32_t repeat = 0; repeat < repeats; ++repeat) {
    RunIteration(bank, durations.data(), &full_samples[repeat]);
    double cumulative = 0.0;
    for (std::size_t kernel = 0; kernel < kernel_count; ++kernel) {
      kernel_samples[kernel][repeat] = durations[kernel];
      cumulative += durations[kernel];
      tau_samples[kernel][repeat] = cumulative;
    }
  }

  ContextProfileSummary result;
  result.slot_id = bank.slot->id();
  result.restricted = bank.slot->is_restricted();
  result.requested_sm = result.restricted ? bank.slot->requested_sm()
                                          : executor_.context_pool_->physical_sm();
  result.actual_sm = bank.slot->actual_sm();
  result.repeats = repeats;
  result.correctness = executor_.OutputMatchesReference();
  if (!result.correctness) {
    throw std::runtime_error("profiled output does not match artifact reference for SM " +
                             std::to_string(result.actual_sm));
  }
  result.full_request_p50_us = ProfilePercentile(full_samples, 0.50);
  result.full_request_p95_us = ProfilePercentile(full_samples, 0.95);
  result.full_request_samples_us = std::move(full_samples);
  result.kernels.reserve(kernel_count);
  for (std::size_t index = 0; index < kernel_count; ++index) {
    const LoadedKernel& kernel = executor_.plan_.kernels()[index];
    KernelProfileSummary summary;
    summary.ordinal = static_cast<std::uint32_t>(index);
    summary.kernel_id = kernel.record.id;
    summary.symbol = kernel.symbol;
    summary.sm_demand = kernel_sm_demands_.at(index);
    summary.duration_p50_us = ProfilePercentile(kernel_samples[index], 0.50);
    summary.duration_p95_us = ProfilePercentile(kernel_samples[index], 0.95);
    summary.tau_p50_us = ProfilePercentile(tau_samples[index], 0.50);
    summary.tau_p95_us = ProfilePercentile(tau_samples[index], 0.95);
    result.kernels.push_back(std::move(summary));
  }
  return result;
}

KernelProfileReport NativeKernelProfiler::Run(std::uint32_t warmups,
                                               std::uint32_t repeats) {
  if (ran_) throw std::logic_error("native profiler can run only once");
  if (warmups == 0) throw std::invalid_argument("profile warmups must be positive");
  if (repeats < 2) throw std::invalid_argument("profile repeats must be at least two");
  ran_ = true;
  const ResourceCreationCounters baseline = CreationSnapshot();

  KernelProfileReport report;
  report.model_id = executor_.audit_.model_id;
  report.manifest_sha256 = executor_.audit_.manifest_sha256;
  report.plan_sha256 = executor_.audit_.plan_sha256;
  report.device_ordinal = executor_.config_.device_ordinal;
  report.physical_sm = executor_.context_pool_->physical_sm();
  report.warmups = warmups;
  report.repeats = repeats;
  report.deployment_creations = baseline;
  report.contexts.reserve(banks_.size());
  for (EventBank& bank : banks_) {
    report.contexts.push_back(ProfileContext(bank, warmups, repeats));
  }
  report.measurement_creations = Difference(CreationSnapshot(), baseline);
  if (AnyCreations(report.measurement_creations)) {
    throw std::runtime_error("CUDA resources were created during profiling iterations");
  }
  report.correctness = std::all_of(
      report.contexts.begin(), report.contexts.end(),
      [](const ContextProfileSummary& context) { return context.correctness; });
  if (!report.correctness) throw std::runtime_error("profile correctness failed");
  return report;
}

std::string KernelProfileJson(const KernelProfileReport& report) {
  ValidateReport(report);
  std::ostringstream output;
  output << std::fixed << std::setprecision(6);
  output << "{\"contexts\":[";
  for (std::size_t context_index = 0; context_index < report.contexts.size();
       ++context_index) {
    if (context_index != 0) output << ',';
    const ContextProfileSummary& context = report.contexts[context_index];
    output << "{\"actual_sm\":" << context.actual_sm
           << ",\"correctness\":" << (context.correctness ? "true" : "false")
           << ",\"full_request_p50_us\":" << context.full_request_p50_us
           << ",\"full_request_p95_us\":" << context.full_request_p95_us
           << ",\"full_request_samples_us\":[";
    for (std::size_t sample = 0; sample < context.full_request_samples_us.size();
         ++sample) {
      if (sample != 0) output << ',';
      output << context.full_request_samples_us[sample];
    }
    output << "],\"kernels\":[";
    for (std::size_t kernel_index = 0; kernel_index < context.kernels.size();
         ++kernel_index) {
      if (kernel_index != 0) output << ',';
      const KernelProfileSummary& kernel = context.kernels[kernel_index];
      output << "{\"block_threads\":" << kernel.sm_demand.block_threads
             << ",\"demand_fraction\":" << kernel.sm_demand.demand_fraction
             << ",\"demand_sm\":" << kernel.sm_demand.demand_sm
             << ",\"duration_p50_us\":" << kernel.duration_p50_us
             << ",\"duration_p95_us\":" << kernel.duration_p95_us
             << ",\"grid_blocks\":" << kernel.sm_demand.grid_blocks
             << ",\"kernel_id\":" << kernel.kernel_id
             << ",\"max_active_blocks_per_sm\":"
             << kernel.sm_demand.max_active_blocks_per_sm
             << ",\"ordinal\":" << kernel.ordinal
             << ",\"source\":" << JsonString(kernel.sm_demand.source)
             << ",\"symbol\":" << JsonString(kernel.symbol)
             << ",\"tau_p50_us\":" << kernel.tau_p50_us
             << ",\"tau_p95_us\":" << kernel.tau_p95_us << '}';
    }
    output << "],\"repeats\":" << context.repeats
           << ",\"requested_sm\":" << context.requested_sm
           << ",\"restricted\":" << (context.restricted ? "true" : "false")
           << ",\"slot_id\":" << context.slot_id << '}';
  }
  output << "],\"correctness\":" << (report.correctness ? "true" : "false")
         << ",\"creation_counters\":{\"deployment\":";
  WriteCounters(output, report.deployment_creations);
  output << ",\"measurement\":";
  WriteCounters(output, report.measurement_creations);
  output << "},\"device_ordinal\":" << report.device_ordinal
         << ",\"manifest_sha256\":" << JsonString(report.manifest_sha256)
         << ",\"model_id\":" << JsonString(report.model_id)
         << ",\"physical_sm\":" << report.physical_sm
         << ",\"plan_sha256\":" << JsonString(report.plan_sha256)
         << ",\"repeats\":" << report.repeats
         << ",\"schema_version\":" << report.schema_version
         << ",\"warmups\":" << report.warmups << '}';
  return output.str();
}

std::string KernelProfileCsv(const KernelProfileReport& report) {
  ValidateReport(report);
  std::ostringstream output;
  output << std::fixed << std::setprecision(6);
  output << "schema_version,model_id,manifest_sha256,plan_sha256,slot_id,restricted,"
            "requested_sm,actual_sm,repeats,correctness,kernel_ordinal,kernel_id,"
            "kernel_symbol,grid_blocks,block_threads,max_active_blocks_per_sm,"
            "demand_sm,demand_fraction,source,duration_p50_us,duration_p95_us,"
            "tau_p50_us,tau_p95_us,"
            "full_request_p50_us,full_request_p95_us\n";
  for (const ContextProfileSummary& context : report.contexts) {
    for (const KernelProfileSummary& kernel : context.kernels) {
      output << report.schema_version << ',' << CsvField(report.model_id) << ','
             << report.manifest_sha256 << ',' << report.plan_sha256 << ','
             << context.slot_id << ',' << (context.restricted ? "true" : "false")
             << ',' << context.requested_sm << ',' << context.actual_sm << ','
             << context.repeats << ','
             << (context.correctness ? "true" : "false") << ',' << kernel.ordinal
             << ',' << kernel.kernel_id << ',' << CsvField(kernel.symbol) << ','
             << kernel.sm_demand.grid_blocks << ','
             << kernel.sm_demand.block_threads << ','
             << kernel.sm_demand.max_active_blocks_per_sm << ','
             << kernel.sm_demand.demand_sm << ','
             << kernel.sm_demand.demand_fraction << ','
             << CsvField(kernel.sm_demand.source) << ','
             << kernel.duration_p50_us << ',' << kernel.duration_p95_us << ','
             << kernel.tau_p50_us << ',' << kernel.tau_p95_us << ','
             << context.full_request_p50_us << ',' << context.full_request_p95_us
             << '\n';
    }
  }
  return output.str();
}

}  // namespace costm::native
