#include "benchmark_manager.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <thread>
#include <time.h>
#include <tuple>
#include <utility>

#include "execution_config.h"
#include "squad_scheduler.h"

namespace costm::native {
namespace {

constexpr std::size_t kMaxManifestBytes = 64U * 1024U * 1024U;
constexpr std::size_t kMaxMetadataBytes = 16U * 1024U * 1024U;
constexpr std::uint64_t kWarmupRequestBit = 1ULL << 63;
constexpr std::uint32_t kProtectedHpSmReserve = 16;
constexpr double kDdlHpUrgencyThreshold = 0.45;
constexpr double kDdlPreemptionMarginUs = 500.0;
constexpr const char* kLaunchOverheadSource =
    "median_of_model_warmup_launch_canary_medians";
constexpr const char* kLaunchOverheadSampleContract =
    "high_bit_warmup_only_per_cuLaunchKernel_host_api_wall;"
    "median_per_model_then_median_across_models;measurement_timing_disabled";
constexpr const char* kFixedLaunchOverheadSource =
    "pair_reference_fixed_launch_overhead";
constexpr const char* kFixedLaunchOverheadSampleContract =
    "pair_reference_applied_scalar;"
    "warmup_canary_observed_for_drift_only;measurement_timing_disabled";
constexpr const char* kContextHandoffSource =
    "median_of_model_warmup_handoff_canary_medians";
constexpr const char* kContextHandoffSampleContract =
    "one_real_restricted_to_unrestricted_warmup_per_sample;"
    "push_unrestricted_context_plus_cross_context_stream_wait_plus_segment_start_event;"
    "stops_before_first_unrestricted_cuLaunchKernel;"
    "median_per_model_then_median_across_models";
constexpr const char* kExplicitContextHandoffSampleContract =
    "explicit_diagnostic_value_no_runtime_samples";
constexpr const char* kTimingCertificateContextHandoffSource =
    "timing_nsight_certificate_v1_zero_delay_incremental_p50";
constexpr const char* kTimingCertificateContextHandoffSampleContract =
    "timing_nsight_certificate_v1;"
    "zero_delay_incremental_cross_context_gap_ns.p50;"
    "nanoseconds_to_microseconds;no_runtime_samples";

double Median(std::vector<double> values) {
  if (values.empty()) {
    throw std::logic_error("launch-overhead calibration has no model samples");
  }
  std::sort(values.begin(), values.end());
  const std::size_t middle = values.size() / 2U;
  if (values.size() % 2U != 0U) return values[middle];
  return (values[middle - 1U] + values[middle]) / 2.0;
}

void ValidateLaunchCanary(const LaunchOverheadCanary& canary) {
  if (!std::isfinite(canary.launch_overhead_us) ||
      canary.launch_overhead_us <= 0.0 || canary.source.empty() ||
      canary.warmup_sample_count == 0 ||
      canary.measurement_sample_count != 0) {
    throw std::logic_error("launch-overhead canary contract is invalid");
  }
}

struct AdaptiveDecisionCacheRangeKey {
  std::string model_id;
  std::string manifest_sha256;
  std::string plan_sha256;
  std::uint32_t begin_kernel = 0;
  std::uint32_t end_kernel = 0;
  ContextPolicy context_policy = ContextPolicy::kAny;
  double context_handoff_overhead_us = 0.0;
  std::int64_t deadline_budget_bucket =
      std::numeric_limits<std::int64_t>::max();
  std::vector<std::uint32_t> allowed_sms;

  bool operator<(const AdaptiveDecisionCacheRangeKey& other) const {
    return std::tie(model_id, manifest_sha256, plan_sha256, begin_kernel,
                    end_kernel, context_policy, context_handoff_overhead_us,
                    deadline_budget_bucket, allowed_sms) <
           std::tie(other.model_id, other.manifest_sha256, other.plan_sha256,
                    other.begin_kernel, other.end_kernel, other.context_policy,
                    other.context_handoff_overhead_us,
                    other.deadline_budget_bucket, other.allowed_sms);
  }
};

struct AdaptiveDecisionCacheKey {
  std::uint32_t restricted_sm_budget = 0;
  std::vector<AdaptiveDecisionCacheRangeKey> ranges;

  bool operator<(const AdaptiveDecisionCacheKey& other) const {
    return std::tie(restricted_sm_budget, ranges) <
           std::tie(other.restricted_sm_budget, other.ranges);
  }
};

AdaptiveDecisionCacheKey MakeAdaptiveDecisionCacheKey(
    const std::vector<ActiveSquadRange>& active_ranges,
    std::uint32_t restricted_sm_budget) {
  AdaptiveDecisionCacheKey key;
  key.restricted_sm_budget = restricted_sm_budget;
  key.ranges.reserve(active_ranges.size());
  for (const ActiveSquadRange& range : active_ranges) {
    if (range.profile == nullptr) {
      throw std::logic_error("adaptive cache range has no profile");
    }
    if (!std::isfinite(range.context_handoff_overhead_us) ||
        range.context_handoff_overhead_us < 0.0) {
      throw std::logic_error(
          "adaptive cache range has invalid context handoff overhead");
    }
    std::vector<std::uint32_t> allowed_sms = range.restricted_actual_sms;
    std::sort(allowed_sms.begin(), allowed_sms.end());
    allowed_sms.erase(std::unique(allowed_sms.begin(), allowed_sms.end()),
                      allowed_sms.end());
    key.ranges.push_back(
        {range.model_id, range.profile->manifest_sha256,
         range.profile->plan_sha256, range.begin_kernel, range.end_kernel,
         range.context_policy, range.context_handoff_overhead_us,
         std::isfinite(range.deadline_budget_us)
             ? static_cast<std::int64_t>(
                   std::floor(range.deadline_budget_us / 250.0))
             : std::numeric_limits<std::int64_t>::max(),
         std::move(allowed_sms)});
  }
  std::sort(key.ranges.begin(), key.ranges.end());
  return key;
}

bool CandidateSearchCountsAreZero(const ExecutionCandidateAudit& audit) {
  return audit.budget_valid_restricted_attempts == 0 &&
         audit.lower_bound_pruned_restricted_candidates == 0 &&
         audit.successful_restricted_predictions == 0 &&
         audit.pareto_rejected_restricted_candidates == 0 &&
         audit.admitted_restricted_candidates == 0 &&
         audit.best_admitted_restricted_to_nsp_ratio == 0.0;
}

void RecordAdaptiveDecisionAudit(SchedulerRunAudit* scheduler,
                                 ExecutionDecisionReason reason,
                                 std::uint32_t selected_switch_count,
                                 const ExecutionCandidateAudit& decision_audit,
                                 std::uint32_t batch_width,
                                 double decision_time_us,
                                 double max_admitted_to_nsp_ratio) {
  if (scheduler == nullptr || batch_width == 0 ||
      !std::isfinite(decision_time_us) || decision_time_us < 0.0 ||
      decision_audit.cache_hits > 1 ||
      std::isnan(max_admitted_to_nsp_ratio) ||
      max_admitted_to_nsp_ratio < 1.0) {
    throw std::logic_error("adaptive candidate audit is invalid");
  }
  AdaptiveCandidateRunAudit& run = scheduler->adaptive_candidate_audit;
  const bool cache_hit = decision_audit.cache_hits == 1;
  if (cache_hit) {
    if (!CandidateSearchCountsAreZero(decision_audit)) {
      throw std::logic_error("adaptive cache hit repeated candidate search");
    }
    ++run.cache_hits;
  } else {
    if (decision_audit.lower_bound_pruned_restricted_candidates >
            decision_audit.budget_valid_restricted_attempts ||
        decision_audit.successful_restricted_predictions >
            decision_audit.budget_valid_restricted_attempts -
                decision_audit.lower_bound_pruned_restricted_candidates ||
        decision_audit.successful_restricted_predictions !=
            decision_audit.pareto_rejected_restricted_candidates +
                decision_audit.admitted_restricted_candidates ||
        (decision_audit.admitted_restricted_candidates == 0
             ? decision_audit.best_admitted_restricted_to_nsp_ratio != 0.0
             : (!std::isfinite(
                    decision_audit.best_admitted_restricted_to_nsp_ratio) ||
                decision_audit.best_admitted_restricted_to_nsp_ratio <= 0.0 ||
                decision_audit.best_admitted_restricted_to_nsp_ratio >
                    max_admitted_to_nsp_ratio * (1.0 + 1e-9)))) {
      throw std::logic_error("adaptive candidate search counts are inconsistent");
    }
    ++run.cache_misses;
    run.budget_valid_restricted_attempts +=
        decision_audit.budget_valid_restricted_attempts;
    run.lower_bound_pruned_restricted_candidates +=
        decision_audit.lower_bound_pruned_restricted_candidates;
    run.successful_restricted_predictions +=
        decision_audit.successful_restricted_predictions;
    run.pareto_rejected_restricted_candidates +=
        decision_audit.pareto_rejected_restricted_candidates;
    if (decision_audit.admitted_restricted_candidates != 0 &&
        (run.admitted_restricted_candidates == 0 ||
         decision_audit.best_admitted_restricted_to_nsp_ratio <
             run.best_admitted_restricted_to_nsp_ratio)) {
      run.best_admitted_restricted_to_nsp_ratio =
          decision_audit.best_admitted_restricted_to_nsp_ratio;
    }
    run.admitted_restricted_candidates +=
        decision_audit.admitted_restricted_candidates;
  }

  const bool restricted_selected = selected_switch_count != 0;
  if (restricted_selected !=
      (reason == ExecutionDecisionReason::kRestrictedSelected)) {
    throw std::logic_error("adaptive decision reason disagrees with selection");
  }
  if (!cache_hit) {
    switch (reason) {
      case ExecutionDecisionReason::kRestrictedSelected:
      case ExecutionDecisionReason::kNspPredictedNotSlower:
        if (decision_audit.admitted_restricted_candidates == 0) {
          throw std::logic_error(
              "adaptive decision lacks an admitted restricted candidate");
        }
        break;
      case ExecutionDecisionReason::kNspNoSwitchableRange:
        if (!CandidateSearchCountsAreZero(decision_audit)) {
          throw std::logic_error(
              "no-switchable decision reported restricted candidates");
        }
        break;
      case ExecutionDecisionReason::kNspNoValidRestrictedCandidate:
        if (decision_audit.successful_restricted_predictions != 0) {
          throw std::logic_error(
              "no-valid decision reported a successful prediction");
        }
        break;
      case ExecutionDecisionReason::kNspAllRestrictedParetoRejected:
        if (decision_audit.successful_restricted_predictions == 0 ||
            decision_audit.admitted_restricted_candidates != 0) {
          throw std::logic_error(
              "Pareto-rejected decision has inconsistent candidates");
        }
        break;
    }
  }

  switch (reason) {
    case ExecutionDecisionReason::kRestrictedSelected:
      ++run.restricted_selected;
      break;
    case ExecutionDecisionReason::kNspNoSwitchableRange:
      ++run.nsp_no_switchable_range;
      break;
    case ExecutionDecisionReason::kNspNoValidRestrictedCandidate:
      ++run.nsp_no_valid_restricted_candidate;
      break;
    case ExecutionDecisionReason::kNspAllRestrictedParetoRejected:
      ++run.nsp_all_restricted_pareto_rejected;
      break;
    case ExecutionDecisionReason::kNspPredictedNotSlower:
      ++run.nsp_predicted_not_slower;
      break;
  }
  ++run.batch_width_histogram[batch_width];
  run.decision_time_us.push_back(decision_time_us);
}

bool UsesUnrestrictedOnlyPolicy(BenchmarkExecutionMode mode) {
  return mode == BenchmarkExecutionMode::kUnrestricted ||
         mode == BenchmarkExecutionMode::kPoolPreservingUnrestricted;
}

bool IsAdaptivePolicy(BenchmarkExecutionMode mode) {
  return mode == BenchmarkExecutionMode::kAdaptive ||
         mode == BenchmarkExecutionMode::kAdaptiveNoSwitch;
}

const char* ContextPolicyName(ContextPolicy policy) {
  switch (policy) {
    case ContextPolicy::kAny:
      return "any";
    case ContextPolicy::kUnrestrictedOnly:
      return "unrestricted";
    case ContextPolicy::kRestrictedOnly:
      return "restricted";
  }
  return "invalid";
}

const char* RequestLaunchPolicy(BenchmarkExecutionMode mode) {
  switch (mode) {
    case BenchmarkExecutionMode::kUnrestricted:
    case BenchmarkExecutionMode::kPoolPreservingUnrestricted:
      return "unrestricted_only";
    case BenchmarkExecutionMode::kAdaptive:
      return "adaptive_per_model_nsp_or_restricted_to_unrestricted";
    case BenchmarkExecutionMode::kAdaptiveNoSwitch:
      return "adaptive_per_model_nsp_or_unrestricted_prefix_to_suffix";
    case BenchmarkExecutionMode::kSwitch:
      return "restricted_to_unrestricted_switch";
  }
  throw std::logic_error("benchmark execution mode is invalid");
}

bool DeploysRestrictedPool(BenchmarkExecutionMode mode) {
  return mode != BenchmarkExecutionMode::kUnrestricted;
}

const char* ExecutionModeName(BenchmarkExecutionMode mode) {
  switch (mode) {
    case BenchmarkExecutionMode::kSwitch:
      return "switch";
    case BenchmarkExecutionMode::kAdaptive:
      return "adaptive";
    case BenchmarkExecutionMode::kAdaptiveNoSwitch:
      return "adaptive_no_switch";
    case BenchmarkExecutionMode::kUnrestricted:
      return "unrestricted";
    case BenchmarkExecutionMode::kPoolPreservingUnrestricted:
      return "pool_preserving_unrestricted";
  }
  throw std::logic_error("benchmark execution mode is invalid");
}

const char* MechanismName(BenchmarkExecutionMode mode) {
  switch (mode) {
    case BenchmarkExecutionMode::kSwitch:
      return "costm_switch";
    case BenchmarkExecutionMode::kUnrestricted:
      return "costm_unrestricted";
    case BenchmarkExecutionMode::kAdaptive:
      return "costm_adaptive";
    case BenchmarkExecutionMode::kAdaptiveNoSwitch:
      return "costm_adaptive_no_switch";
    case BenchmarkExecutionMode::kPoolPreservingUnrestricted:
      return "costm_pool_preserving_unrestricted";
  }
  throw std::logic_error("benchmark execution mode is invalid");
}

void RecordCompletion(RequestRecord* record, const ExecutionSample& sample,
                      std::uint64_t completion_ns,
                      std::uint64_t drain_deadline_ns) {
  if (!sample.complete) {
    throw std::runtime_error("native executor returned an incomplete sample");
  }
  record->complete_ns = completion_ns;
  record->native_service_us = sample.native_service_us;
  record->restricted_gpu_us = sample.restricted_gpu_us;
  record->unrestricted_gpu_us = sample.unrestricted_gpu_us;
  record->restricted_boundary_to_unrestricted_submit_gap_us =
      sample.restricted_boundary_to_unrestricted_submit_gap_us;
  record->host_handoff_api_wall_us = sample.host_handoff_api_wall_us;
  if (completion_ns > drain_deadline_ns) {
    record->status = "timed_out";
    record->error = "request completed after the drain deadline";
  } else {
    record->status = "completed";
  }
}

std::uint64_t NowNanoseconds() {
  timespec timestamp{};
  if (clock_gettime(CLOCK_MONOTONIC, &timestamp) != 0) {
    throw std::system_error(errno, std::generic_category(),
                            "clock_gettime(CLOCK_MONOTONIC)");
  }
  return static_cast<std::uint64_t>(timestamp.tv_sec) * 1000000000ULL +
         static_cast<std::uint64_t>(timestamp.tv_nsec);
}

std::uint64_t SecondsToNanoseconds(double seconds, const char* label) {
  if (!std::isfinite(seconds) || seconds < 0.0 ||
      seconds > static_cast<double>(std::numeric_limits<long long>::max()) /
                    1.0e9) {
    throw std::invalid_argument(std::string(label) + " must be finite and nonnegative");
  }
  return static_cast<std::uint64_t>(std::llround(seconds * 1.0e9));
}

bool SleepUntilOrAbort(std::uint64_t deadline_ns,
                       const std::atomic<bool>& abort,
                       const std::atomic<bool>& stop_waiting) {
  while (true) {
    if (abort.load()) return false;
    if (stop_waiting.load()) return true;
    const std::uint64_t now = NowNanoseconds();
    if (now >= deadline_ns) return true;
    const std::uint64_t remaining = deadline_ns - now;
    if (remaining <= 100000) {
      std::this_thread::yield();
      continue;
    }
    const std::uint64_t sleep_ns =
        std::min<std::uint64_t>(remaining - 50000, 1000000);
    timespec duration{static_cast<time_t>(sleep_ns / 1000000000ULL),
                      static_cast<long>(sleep_ns % 1000000000ULL)};
    while (nanosleep(&duration, &duration) != 0 && errno == EINTR) {}
  }
}

class ProducerThreadGuard {
 public:
  ProducerThreadGuard(std::thread& thread, std::atomic<bool>& abort,
                      std::condition_variable& gate_condition) noexcept
      : thread_(thread), abort_(abort), gate_condition_(gate_condition) {}

  ProducerThreadGuard(const ProducerThreadGuard&) = delete;
  ProducerThreadGuard& operator=(const ProducerThreadGuard&) = delete;

  ~ProducerThreadGuard() {
    if (!thread_.joinable()) return;
    abort_.store(true);
    gate_condition_.notify_all();
    thread_.join();
  }

  void Join() {
    if (thread_.joinable()) thread_.join();
  }

 private:
  std::thread& thread_;
  std::atomic<bool>& abort_;
  std::condition_variable& gate_condition_;
};

std::string ReadFile(const std::filesystem::path& path, std::size_t limit,
                     const char* label) {
  std::error_code size_error;
  const std::uintmax_t size = std::filesystem::file_size(path, size_error);
  if (size_error) {
    throw std::runtime_error(std::string("cannot stat ") + label + ": " +
                             path.string());
  }
  if (size > limit) throw std::runtime_error(std::string(label) + " is too large");
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw std::runtime_error(std::string("cannot open ") + label + ": " +
                             path.string());
  }
  std::string bytes(static_cast<std::size_t>(size), '\0');
  if (!bytes.empty() &&
      !input.read(bytes.data(), static_cast<std::streamsize>(bytes.size()))) {
    throw std::runtime_error(std::string("cannot read ") + label + ": " +
                             path.string());
  }
  return bytes;
}

constexpr std::array<std::uint32_t, 64> kSha256Round = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU,
    0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U, 0xd807aa98U, 0x12835b01U,
    0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U,
    0xc19bf174U, 0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
    0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU, 0x983e5152U,
    0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U,
    0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU,
    0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U,
    0xd6990624U, 0xf40e3585U, 0x106aa070U, 0x19a4c116U, 0x1e376c08U,
    0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU,
    0x682e6ff3U, 0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
    0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U};

std::uint32_t RotateRight(std::uint32_t value, unsigned int count) {
  return (value >> count) | (value << (32U - count));
}

void Sha256Block(const std::uint8_t* block,
                 std::array<std::uint32_t, 8>* state) {
  std::array<std::uint32_t, 64> words{};
  for (std::size_t index = 0; index < 16; ++index) {
    words[index] = (static_cast<std::uint32_t>(block[index * 4]) << 24U) |
                   (static_cast<std::uint32_t>(block[index * 4 + 1]) << 16U) |
                   (static_cast<std::uint32_t>(block[index * 4 + 2]) << 8U) |
                   static_cast<std::uint32_t>(block[index * 4 + 3]);
  }
  for (std::size_t index = 16; index < words.size(); ++index) {
    const std::uint32_t s0 = RotateRight(words[index - 15], 7) ^
                             RotateRight(words[index - 15], 18) ^
                             (words[index - 15] >> 3U);
    const std::uint32_t s1 = RotateRight(words[index - 2], 17) ^
                             RotateRight(words[index - 2], 19) ^
                             (words[index - 2] >> 10U);
    words[index] = words[index - 16] + s0 + words[index - 7] + s1;
  }
  auto [a, b, c, d, e, f, g, h] = *state;
  for (std::size_t index = 0; index < words.size(); ++index) {
    const std::uint32_t sum1 =
        RotateRight(e, 6) ^ RotateRight(e, 11) ^ RotateRight(e, 25);
    const std::uint32_t choose = (e & f) ^ ((~e) & g);
    const std::uint32_t temporary1 =
        h + sum1 + choose + kSha256Round[index] + words[index];
    const std::uint32_t sum0 =
        RotateRight(a, 2) ^ RotateRight(a, 13) ^ RotateRight(a, 22);
    const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
    const std::uint32_t temporary2 = sum0 + majority;
    h = g;
    g = f;
    f = e;
    e = d + temporary1;
    d = c;
    c = b;
    b = a;
    a = temporary1 + temporary2;
  }
  (*state)[0] += a;
  (*state)[1] += b;
  (*state)[2] += c;
  (*state)[3] += d;
  (*state)[4] += e;
  (*state)[5] += f;
  (*state)[6] += g;
  (*state)[7] += h;
}

std::string Sha256Hex(std::string_view bytes) {
  std::array<std::uint32_t, 8> state = {0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U,
                                        0xa54ff53aU, 0x510e527fU, 0x9b05688cU,
                                        0x1f83d9abU, 0x5be0cd19U};
  std::size_t offset = 0;
  while (offset + 64 <= bytes.size()) {
    Sha256Block(reinterpret_cast<const std::uint8_t*>(bytes.data() + offset), &state);
    offset += 64;
  }
  std::array<std::uint8_t, 128> tail{};
  const std::size_t remaining = bytes.size() - offset;
  if (remaining != 0) std::memcpy(tail.data(), bytes.data() + offset, remaining);
  tail[remaining] = 0x80U;
  const std::size_t padded = remaining < 56 ? 64 : 128;
  const std::uint64_t bit_count = static_cast<std::uint64_t>(bytes.size()) * 8ULL;
  for (std::size_t index = 0; index < 8; ++index) {
    tail[padded - 1 - index] =
        static_cast<std::uint8_t>(bit_count >> static_cast<unsigned int>(index * 8));
  }
  Sha256Block(tail.data(), &state);
  if (padded == 128) Sha256Block(tail.data() + 64, &state);
  std::ostringstream output;
  output << std::hex << std::setfill('0');
  for (const std::uint32_t word : state) output << std::setw(8) << word;
  return output.str();
}

struct JsonValue {
  enum class Kind { kNull, kBoolean, kNumber, kString, kArray, kObject };
  Kind kind = Kind::kNull;
  bool boolean = false;
  double number = 0.0;
  std::string string;
  std::vector<JsonValue> array;
  std::map<std::string, JsonValue> object;
};

class JsonParser {
 public:
  explicit JsonParser(std::string_view input) : input_(input) {}

  JsonValue Parse() {
    JsonValue value = ParseValue(0);
    SkipWhitespace();
    if (position_ != input_.size()) throw std::runtime_error("arrival metadata has trailing data");
    return value;
  }

 private:
  void SkipWhitespace() {
    while (position_ < input_.size() &&
           (input_[position_] == ' ' || input_[position_] == '\n' ||
            input_[position_] == '\r' || input_[position_] == '\t')) {
      ++position_;
    }
  }

  bool Consume(char expected) {
    SkipWhitespace();
    if (position_ >= input_.size() || input_[position_] != expected) return false;
    ++position_;
    return true;
  }

  void RequireLiteral(std::string_view literal) {
    if (input_.substr(position_, literal.size()) != literal) {
      throw std::runtime_error("arrival metadata contains invalid JSON");
    }
    position_ += literal.size();
  }

  std::string ParseString() {
    if (!Consume('"')) throw std::runtime_error("arrival metadata expected a string");
    std::string result;
    while (position_ < input_.size()) {
      const unsigned char character = static_cast<unsigned char>(input_[position_++]);
      if (character == '"') return result;
      if (character < 0x20U) throw std::runtime_error("arrival metadata string is invalid");
      if (character != '\\') {
        result.push_back(static_cast<char>(character));
        continue;
      }
      if (position_ >= input_.size()) throw std::runtime_error("arrival metadata escape is invalid");
      const char escaped = input_[position_++];
      switch (escaped) {
        case '"': result.push_back('"'); break;
        case '\\': result.push_back('\\'); break;
        case '/': result.push_back('/'); break;
        case 'b': result.push_back('\b'); break;
        case 'f': result.push_back('\f'); break;
        case 'n': result.push_back('\n'); break;
        case 'r': result.push_back('\r'); break;
        case 't': result.push_back('\t'); break;
        default: throw std::runtime_error("arrival metadata escape is unsupported");
      }
    }
    throw std::runtime_error("arrival metadata string is unterminated");
  }

  JsonValue ParseNumber() {
    SkipWhitespace();
    const std::size_t begin = position_;
    while (position_ < input_.size() &&
           std::string_view("-+0123456789.eE").find(input_[position_]) !=
               std::string_view::npos) {
      ++position_;
    }
    if (begin == position_) throw std::runtime_error("arrival metadata expected a number");
    const std::string token(input_.substr(begin, position_ - begin));
    char* end = nullptr;
    errno = 0;
    const double number = std::strtod(token.c_str(), &end);
    if (errno != 0 || end != token.c_str() + token.size() || !std::isfinite(number)) {
      throw std::runtime_error("arrival metadata number is invalid");
    }
    JsonValue value;
    value.kind = JsonValue::Kind::kNumber;
    value.number = number;
    return value;
  }

  JsonValue ParseValue(std::size_t depth) {
    if (depth > 64) throw std::runtime_error("arrival metadata is too deeply nested");
    SkipWhitespace();
    if (position_ >= input_.size()) throw std::runtime_error("arrival metadata is truncated");
    if (input_[position_] == '{') {
      ++position_;
      JsonValue value;
      value.kind = JsonValue::Kind::kObject;
      SkipWhitespace();
      if (Consume('}')) return value;
      while (true) {
        const std::string key = ParseString();
        if (!Consume(':')) throw std::runtime_error("arrival metadata object lacks ':'");
        if (!value.object.emplace(key, ParseValue(depth + 1)).second) {
          throw std::runtime_error("arrival metadata has a duplicate key");
        }
        if (Consume('}')) return value;
        if (!Consume(',')) throw std::runtime_error("arrival metadata object lacks ','");
      }
    }
    if (input_[position_] == '[') {
      ++position_;
      JsonValue value;
      value.kind = JsonValue::Kind::kArray;
      SkipWhitespace();
      if (Consume(']')) return value;
      while (true) {
        value.array.push_back(ParseValue(depth + 1));
        if (Consume(']')) return value;
        if (!Consume(',')) throw std::runtime_error("arrival metadata array lacks ','");
      }
    }
    if (input_[position_] == '"') {
      JsonValue value;
      value.kind = JsonValue::Kind::kString;
      value.string = ParseString();
      return value;
    }
    if (input_[position_] == 't') {
      RequireLiteral("true");
      JsonValue value;
      value.kind = JsonValue::Kind::kBoolean;
      value.boolean = true;
      return value;
    }
    if (input_[position_] == 'f') {
      RequireLiteral("false");
      JsonValue value;
      value.kind = JsonValue::Kind::kBoolean;
      return value;
    }
    if (input_[position_] == 'n') {
      RequireLiteral("null");
      return {};
    }
    return ParseNumber();
  }

  std::string_view input_;
  std::size_t position_ = 0;
};

const JsonValue& Member(const JsonValue& value, const std::string& key) {
  if (value.kind != JsonValue::Kind::kObject) {
    throw std::runtime_error("arrival metadata root is not an object");
  }
  const auto found = value.object.find(key);
  if (found == value.object.end()) {
    throw std::runtime_error("arrival metadata lacks " + key);
  }
  return found->second;
}

double Number(const JsonValue& value, const char* label) {
  if (value.kind != JsonValue::Kind::kNumber || !std::isfinite(value.number)) {
    throw std::runtime_error(std::string("arrival metadata ") + label + " is not numeric");
  }
  return value.number;
}

std::uint64_t Unsigned(const JsonValue& value, const char* label) {
  const double number = Number(value, label);
  if (number < 0.0 || std::floor(number) != number ||
      number > static_cast<double>(std::numeric_limits<std::uint64_t>::max())) {
    throw std::runtime_error(std::string("arrival metadata ") + label + " is not unsigned");
  }
  return static_cast<std::uint64_t>(number);
}

const std::string& String(const JsonValue& value, const char* label) {
  if (value.kind != JsonValue::Kind::kString) {
    throw std::runtime_error(std::string("arrival metadata ") + label + " is not a string");
  }
  return value.string;
}

void RequireObjectKeys(const JsonValue& value, const std::set<std::string>& expected,
                       const char* label) {
  if (value.kind != JsonValue::Kind::kObject) {
    throw std::runtime_error(std::string(label) + " is not an object");
  }
  std::set<std::string> actual;
  for (const auto& [key, unused] : value.object) {
    (void)unused;
    actual.insert(key);
  }
  if (actual != expected) throw std::runtime_error(std::string(label) + " has invalid fields");
}

template <typename Integer>
Integer ParseUnsignedText(std::string_view value, const char* label) {
  Integer result{};
  const auto [end, error] =
      std::from_chars(value.data(), value.data() + value.size(), result);
  if (error != std::errc{} || end != value.data() + value.size()) {
    throw std::runtime_error(std::string("arrival CSV has invalid ") + label);
  }
  return result;
}

double ParseDoubleText(std::string_view value, const char* label) {
  const std::string token(value);
  char* end = nullptr;
  errno = 0;
  const double result = std::strtod(token.c_str(), &end);
  if (errno != 0 || end != token.c_str() + token.size() || !std::isfinite(result)) {
    throw std::runtime_error(std::string("arrival CSV has invalid ") + label);
  }
  return result;
}

std::array<std::string_view, 4> SplitCsvRow(std::string_view row) {
  std::array<std::string_view, 4> result{};
  std::size_t begin = 0;
  for (std::size_t field = 0; field < result.size(); ++field) {
    const std::size_t comma = row.find(',', begin);
    if (field + 1 == result.size()) {
      if (comma != std::string_view::npos) throw std::runtime_error("arrival CSV row has extra fields");
      result[field] = row.substr(begin);
    } else {
      if (comma == std::string_view::npos) throw std::runtime_error("arrival CSV row lacks fields");
      result[field] = row.substr(begin, comma - begin);
      begin = comma + 1;
    }
  }
  return result;
}

std::string ExpectedRequestId(std::uint32_t client_id, std::uint64_t sequence) {
  std::ostringstream output;
  output << "client" << client_id << "-request" << std::setw(6) << std::setfill('0')
         << sequence;
  return output.str();
}

std::string JsonString(std::string_view value) {
  std::ostringstream output;
  output << '"';
  for (const unsigned char character : value) {
    switch (character) {
      case '"': output << "\\\""; break;
      case '\\': output << "\\\\"; break;
      case '\n': output << "\\n"; break;
      case '\r': output << "\\r"; break;
      case '\t': output << "\\t"; break;
      default:
        if (character < 0x20U) {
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

std::string CsvField(std::string_view value) {
  if (value.find_first_of(",\"\r\n") == std::string_view::npos) return std::string(value);
  std::string result = "\"";
  for (const char character : value) {
    if (character == '"') result.push_back('"');
    result.push_back(character);
  }
  result.push_back('"');
  return result;
}

struct WorkerState {
  explicit WorkerState(BenchmarkModel source) : model(std::move(source)) {
    const ProfileContext& unrestricted = model.profile->contexts.front();
    unrestricted_duration_us.resize(model.kernel_count);
    unrestricted_tau_us.resize(model.kernel_count);
    for (std::size_t index = 0; index < model.kernel_count; ++index) {
      unrestricted_duration_us[index] =
          unrestricted.kernels[index].duration_p50_us;
      unrestricted_tau_us[index] = unrestricted.kernels[index].tau_p50_us;
      weighted_demand_us += unrestricted_duration_us[index] *
                            static_cast<double>(
                                unrestricted.kernels[index].demand_sm);
    }
    total_duration_us = unrestricted.full_request_p50_us;
    interference_sensitivity = std::clamp(
        weighted_demand_us /
            (total_duration_us * static_cast<double>(model.profile->physical_sm)),
        0.0, 1.0);
  }
  BenchmarkModel model;
  std::vector<double> unrestricted_duration_us;
  std::vector<double> unrestricted_tau_us;
  double total_duration_us = 0.0;
  double weighted_demand_us = 0.0;
  double interference_sensitivity = 0.0;
  std::mutex mutex;
  std::vector<std::size_t> queue;
  std::size_t queue_head = 0;
  enum class Phase {
    kIdle,
    kSquadReady,
    kNspInFlight,
    kRestrictedInFlight,
    kUnrestrictedReady,
    kUnrestrictedInFlight,
    kUnrestrictedOnlyInFlight,
    kFailedTerminal,
  };
  Phase phase = Phase::kIdle;
  BenchmarkRequestToken request{};
  BenchmarkSquadToken squad{};
  BenchmarkNspSquadToken nsp_squad{};
  std::size_t active_index = std::numeric_limits<std::size_t>::max();
  std::uint64_t request_forced_switch_squads = 0;
  std::uint64_t request_nsp_squads = 0;
  std::uint64_t request_semi_sp_squads = 0;
  std::uint64_t lease_squad_id = 0;
  std::uint64_t lease_generation = 0;
  std::uint32_t unrestricted_kernel_cursor = 0;
  std::uint32_t unrestricted_chunk_kernels = 0;
  std::uint64_t unrestricted_ready_ns = 0;
  std::uint64_t request_unrestricted_chunks = 0;
  double request_unrestricted_schedule_wait_us = 0.0;
  bool request_isolated_counted = false;
  std::uint32_t isolated_hybrid_target_end = 0;
  bool active_isolated_hybrid = false;
  bool unrestricted_chunk_completes_squad = false;
  bool early_unrestricted_chunk = false;
  bool adaptive_batch_member = false;
  std::uint64_t adaptive_batch_id = 0;
  bool adaptive_batch_hp = false;
  bool ddl_interference_isolation_active = false;
};

struct UnrestrictedChunkPlan {
  std::uint32_t kernels = 0;
  double profiled_us = 0.0;
};

struct EarlySuffixSubmission {
  std::size_t worker_index = 0;
  std::uint32_t kernels = 0;
  double profiled_us = 0.0;
};

double ProfiledRangeUs(const WorkerState& worker, std::uint32_t begin,
                       std::uint32_t end) {
  if (begin > end || end > worker.model.kernel_count) {
    throw std::logic_error("profiled range is outside the request");
  }
  double total_us = 0.0;
  for (std::uint32_t kernel = begin; kernel < end; ++kernel) {
    total_us += worker.unrestricted_duration_us[kernel];
  }
  return total_us;
}

double EstimatedInterferenceMultiplier(const WorkerState& worker,
                                       std::size_t contending_models) {
  return std::min(
      3.0,
      1.0 +
          0.4 * static_cast<double>(
                    contending_models == 0 ? 0 : contending_models - 1U) *
              (0.5 + worker.interference_sensitivity));
}

std::uint32_t DdlKernelQuantumEnd(const WorkerState& worker,
                                  std::uint32_t cursor,
                                  std::uint32_t scheduling_end,
                                  double deadline_slack_us, bool is_hp,
                                  double hp_target_us) {
  if (cursor >= scheduling_end || scheduling_end > worker.model.kernel_count ||
      !std::isfinite(deadline_slack_us) || worker.model.ddl_us <= 0.0) {
    throw std::logic_error("DDL kernel quantum input is invalid");
  }
  const double normalized_surplus = std::clamp(
      std::max(0.0, deadline_slack_us) / worker.model.ddl_us, 0.0, 1.0);
  const double pressure = 1.0 - normalized_surplus;
  // Preserve a re-evaluation point even for HP work when other requests are
  // active or imminent.  The caller removes this cap when the GPU is truly
  // single-tenant, so the boundary only pays for useful preemption choices.
  const double target_us =
      is_hp ? std::max(250.0, hp_target_us)
            : 1500.0 - 750.0 * pressure;

  std::uint32_t end = cursor;
  double profiled_us = 0.0;
  while (end < scheduling_end &&
         (end - cursor < 2U || profiled_us < target_us)) {
    profiled_us += worker.unrestricted_duration_us[end];
    ++end;
  }
  // Avoid manufacturing a one-kernel tail solely because of the quantum.
  if (scheduling_end - end == 1U) end = scheduling_end;
  return end;
}

UnrestrictedChunkPlan PlanUnrestrictedChunk(
    const WorkerState& worker, std::uint32_t quantum_us) {
  const std::uint32_t end = worker.squad.plan.end_kernel;
  if (worker.unrestricted_kernel_cursor >= end) {
    throw std::logic_error("unrestricted chunk cursor is outside its squad");
  }

  UnrestrictedChunkPlan plan;
  while (worker.unrestricted_kernel_cursor + plan.kernels < end) {
    const double next_us = worker.unrestricted_duration_us[
        worker.unrestricted_kernel_cursor + plan.kernels];
    if (plan.kernels != 0 &&
        plan.profiled_us + next_us > static_cast<double>(quantum_us)) {
      break;
    }
    plan.profiled_us += next_us;
    ++plan.kernels;
    if (plan.profiled_us >= static_cast<double>(quantum_us)) break;
  }
  return plan;
}

struct MetricSummary {
  std::size_t offered = 0;
  std::size_t completed = 0;
  std::size_t timed_out = 0;
  std::size_t failed = 0;
  std::size_t in_window_completed = 0;
  double throughput_rps = 0.0;
  double effective_throughput_rps = 0.0;
  std::vector<double> service_ms;
  std::vector<double> e2e_ms;
};

MetricSummary Summarize(const BenchmarkResult& result,
                        const std::uint32_t* selected_client) {
  MetricSummary summary;
  std::uint64_t latest_completion = result.epoch_ns;
  for (const RequestRecord& row : result.requests) {
    if (selected_client != nullptr && row.client_id != *selected_client) continue;
    ++summary.offered;
    if (row.status == "completed") {
      ++summary.completed;
      latest_completion = std::max(latest_completion, row.complete_ns);
      summary.service_ms.push_back(
          static_cast<double>(row.complete_ns - row.start_ns) / 1.0e6);
      summary.e2e_ms.push_back(
          static_cast<double>(row.complete_ns - row.scheduled_ns) / 1.0e6);
      if (row.complete_ns <= result.measurement_end_ns) {
        ++summary.in_window_completed;
      }
    } else if (row.status == "timed_out") {
      ++summary.timed_out;
    } else if (row.status == "failed") {
      ++summary.failed;
    } else {
      throw std::logic_error("benchmark result contains a nonterminal request");
    }
  }
  summary.throughput_rps =
      static_cast<double>(summary.in_window_completed) / result.options.measurement_seconds;
  const double effective_seconds = std::max(
      result.options.measurement_seconds,
      static_cast<double>(latest_completion - result.epoch_ns) / 1.0e9);
  summary.effective_throughput_rps =
      effective_seconds > 0.0 ? static_cast<double>(summary.completed) / effective_seconds : 0.0;
  return summary;
}

double Percentile(std::vector<double> values, double fraction) {
  if (values.empty()) throw std::invalid_argument("percentile requires samples");
  std::sort(values.begin(), values.end());
  const double rank = fraction * static_cast<double>(values.size() - 1);
  const std::size_t lower = static_cast<std::size_t>(std::floor(rank));
  const std::size_t upper = std::min(lower + 1, values.size() - 1);
  return values[lower] + (rank - static_cast<double>(lower)) *
                             (values[upper] - values[lower]);
}

void WriteLatencySummary(std::ostringstream& output,
                         const std::vector<double>& samples) {
  output << "{\"count\":" << samples.size() << ",\"p50\":";
  if (samples.empty()) {
    output << "null,\"p95\":null,\"p99\":null}";
    return;
  }
  output << Percentile(samples, 0.50) << ",\"p95\":"
         << Percentile(samples, 0.95) << ",\"p99\":"
         << Percentile(samples, 0.99) << '}';
}

void WriteMetricSummary(std::ostringstream& output, const MetricSummary& summary) {
  output << "{\"completed\":" << summary.completed
         << ",\"completion_rate\":"
         << (summary.offered == 0
                 ? 0.0
                 : static_cast<double>(summary.completed) /
                       static_cast<double>(summary.offered))
         << ",\"e2e_ms\":";
  WriteLatencySummary(output, summary.e2e_ms);
  output << ",\"effective_throughput_rps\":" << summary.effective_throughput_rps
         << ",\"failed\":" << summary.failed
         << ",\"in_window_completed\":" << summary.in_window_completed
         << ",\"offered\":" << summary.offered << ",\"service_ms\":";
  WriteLatencySummary(output, summary.service_ms);
  output << ",\"throughput_rps\":" << summary.throughput_rps
         << ",\"timed_out\":" << summary.timed_out << '}';
}

void WriteFile(const std::filesystem::path& path, const std::string& payload) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  if (!output ||
      !output.write(payload.data(), static_cast<std::streamsize>(payload.size())) ||
      !output.flush()) {
    throw std::runtime_error("cannot write benchmark output: " + path.string());
  }
}

}  // namespace

ArrivalManifest LoadArrivalManifest(const std::filesystem::path& path) {
  const std::filesystem::path absolute = std::filesystem::absolute(path).lexically_normal();
  const std::filesystem::path metadata_path =
      std::filesystem::path(absolute.string() + ".metadata.json");
  const std::string csv = ReadFile(absolute, kMaxManifestBytes, "arrival CSV");
  const std::string metadata_bytes =
      ReadFile(metadata_path, kMaxMetadataBytes, "arrival metadata");
  const JsonValue metadata = JsonParser(metadata_bytes).Parse();
  RequireObjectKeys(
      metadata,
      {"client_count", "columns", "csv_file", "csv_sha256", "drain_deadline_offset_seconds",
       "drain_seconds", "measurement_seconds", "request_count", "schema_version", "specs"},
      "arrival metadata");
  if (Unsigned(Member(metadata, "schema_version"), "schema_version") != 1) {
    throw std::runtime_error("unsupported arrival metadata schema version");
  }
  if (String(Member(metadata, "csv_file"), "csv_file") != absolute.filename().string()) {
    throw std::runtime_error("arrival metadata names another CSV file");
  }
  const JsonValue& columns = Member(metadata, "columns");
  const std::array<std::string, 4> expected_columns = {
      "request_id", "client_id", "sequence", "offset_seconds"};
  if (columns.kind != JsonValue::Kind::kArray || columns.array.size() != 4) {
    throw std::runtime_error("arrival metadata columns are invalid");
  }
  for (std::size_t index = 0; index < expected_columns.size(); ++index) {
    if (String(columns.array[index], "column") != expected_columns[index]) {
      throw std::runtime_error("arrival metadata columns are invalid");
    }
  }
  const std::string digest = Sha256Hex(csv);
  const std::string expected_digest = String(Member(metadata, "csv_sha256"), "csv_sha256");
  if (digest != expected_digest) throw std::runtime_error("arrival CSV checksum mismatch");

  ArrivalManifest result;
  result.path = absolute;
  result.csv_sha256 = digest;
  const std::uint64_t client_count = Unsigned(Member(metadata, "client_count"), "client_count");
  if (client_count == 0 || client_count > std::numeric_limits<std::uint32_t>::max()) {
    throw std::runtime_error("arrival metadata client_count is invalid");
  }
  result.client_count = static_cast<std::uint32_t>(client_count);
  result.measurement_seconds = Number(Member(metadata, "measurement_seconds"), "measurement_seconds");
  result.drain_seconds = Number(Member(metadata, "drain_seconds"), "drain_seconds");
  if (result.measurement_seconds <= 0.0 || result.drain_seconds != 30.0 ||
      Number(Member(metadata, "drain_deadline_offset_seconds"), "drain deadline") !=
          result.measurement_seconds + result.drain_seconds) {
    throw std::runtime_error("arrival metadata measurement/drain boundary is invalid");
  }

  std::istringstream input(csv);
  std::string line;
  if (!std::getline(input, line)) throw std::runtime_error("arrival CSV is empty");
  if (!line.empty() && line.back() == '\r') line.pop_back();
  if (line != "request_id,client_id,sequence,offset_seconds") {
    throw std::runtime_error("arrival CSV has invalid columns");
  }
  std::vector<std::uint64_t> next_sequence(result.client_count, 0);
  std::vector<std::uint64_t> per_client_count(result.client_count, 0);
  while (std::getline(input, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    const auto fields = SplitCsvRow(line);
    Arrival arrival;
    arrival.request_id = std::string(fields[0]);
    arrival.client_id = ParseUnsignedText<std::uint32_t>(fields[1], "client_id");
    arrival.sequence = ParseUnsignedText<std::uint64_t>(fields[2], "sequence");
    arrival.offset_seconds = ParseDoubleText(fields[3], "offset_seconds");
    if (arrival.client_id >= result.client_count || arrival.offset_seconds < 0.0 ||
        arrival.offset_seconds >= result.measurement_seconds) {
      throw std::runtime_error("arrival CSV row is outside its declared range");
    }
    if (arrival.sequence != next_sequence[arrival.client_id]++ ||
        arrival.request_id != ExpectedRequestId(arrival.client_id, arrival.sequence)) {
      throw std::runtime_error("arrival CSV request identity is invalid");
    }
    if (!result.requests.empty()) {
      const Arrival& prior = result.requests.back();
      if (arrival.offset_seconds < prior.offset_seconds ||
          (arrival.offset_seconds == prior.offset_seconds &&
           std::pair(arrival.client_id, arrival.sequence) <
               std::pair(prior.client_id, prior.sequence))) {
        throw std::runtime_error("arrival CSV is not globally ordered");
      }
    }
    ++per_client_count[arrival.client_id];
    result.requests.push_back(std::move(arrival));
  }
  if (result.requests.size() != Unsigned(Member(metadata, "request_count"), "request_count")) {
    throw std::runtime_error("arrival CSV request count mismatch");
  }
  const JsonValue& specs = Member(metadata, "specs");
  if (specs.kind != JsonValue::Kind::kArray || specs.array.size() != result.client_count) {
    throw std::runtime_error("arrival metadata specs are invalid");
  }
  std::set<std::uint32_t> spec_clients;
  for (const JsonValue& spec : specs.array) {
    RequireObjectKeys(spec,
                      {"client_id", "distribution", "duration_seconds", "offered_count",
                       "rps", "seed"},
                      "arrival metadata spec");
    const std::uint64_t client = Unsigned(Member(spec, "client_id"), "spec client_id");
    if (client >= result.client_count || !spec_clients.insert(static_cast<std::uint32_t>(client)).second ||
        Number(Member(spec, "duration_seconds"), "spec duration") != result.measurement_seconds ||
        Unsigned(Member(spec, "offered_count"), "spec offered_count") !=
            per_client_count[client]) {
      throw std::runtime_error("arrival metadata spec does not match the CSV");
    }
    const std::string& distribution =
        String(Member(spec, "distribution"), "spec distribution");
    const double rps = Number(Member(spec, "rps"), "spec rps");
    const double offered = rps * result.measurement_seconds;
    const bool poisson = distribution == "poisson";
    if ((distribution != "uniform" && distribution != "exponential" &&
         distribution != "rotating_hotspot" && !poisson) || rps <= 0.0 ||
        !std::isfinite(offered) ||
        offered > static_cast<double>(std::numeric_limits<std::uint64_t>::max()) ||
        (!poisson && static_cast<std::uint64_t>(std::floor(offered)) !=
                         per_client_count[client])) {
      throw std::runtime_error("arrival metadata workload spec is invalid");
    }
    (void)Unsigned(Member(spec, "seed"), "spec seed");
  }
  return result;
}

std::string FileSha256(const std::filesystem::path& path) {
  return Sha256Hex(ReadFile(path, kMaxManifestBytes, "profile"));
}

BenchmarkResult RunBenchmark(std::vector<BenchmarkModel> models,
                             const std::vector<Arrival>& arrivals,
                             BenchmarkOptions options) {
  if (models.empty()) throw std::invalid_argument("benchmark requires at least one model");
  if (arrivals.empty()) throw std::invalid_argument("benchmark requires at least one arrival");
  if (options.execution_mode != BenchmarkExecutionMode::kSwitch &&
      options.execution_mode != BenchmarkExecutionMode::kAdaptive &&
      options.execution_mode != BenchmarkExecutionMode::kAdaptiveNoSwitch &&
      options.execution_mode != BenchmarkExecutionMode::kUnrestricted &&
      options.execution_mode !=
          BenchmarkExecutionMode::kPoolPreservingUnrestricted) {
    throw std::invalid_argument("benchmark execution mode is invalid");
  }
  if (options.prefer_be_completion &&
      !IsAdaptivePolicy(options.execution_mode)) {
    throw std::invalid_argument(
        "BE completion preference requires adaptive execution");
  }
  if ((options.reconfiguration_trace || options.whole_request_boundary) &&
      options.execution_mode != BenchmarkExecutionMode::kAdaptive) {
    throw std::invalid_argument(
        "reconfiguration tracing and whole-request boundaries require adaptive execution");
  }
  if (options.ddl_aware &&
      (options.execution_mode != BenchmarkExecutionMode::kAdaptive ||
       options.hp_policy != HpPolicyMode::kAuto)) {
    throw std::invalid_argument(
        "DDL-aware scheduling requires adaptive execution and automatic HP");
  }
  if (!std::isfinite(options.ddl_multiplier) ||
      options.ddl_multiplier <= 1.0) {
    throw std::invalid_argument("DDL multiplier must be finite and above 1");
  }
  if (!std::isfinite(options.measurement_seconds) || options.measurement_seconds <= 0.0 ||
      !std::isfinite(options.drain_seconds) || options.drain_seconds <= 0.0 ||
      options.squad_kernels < 2 || options.restricted_sm_budget == 0 ||
      options.max_consecutive_hp_squads == 0 ||
      options.be_only_squad_kernels < 2 ||
      options.hp_unrestricted_quantum_us == 0 ||
      options.be_unrestricted_quantum_us == 0) {
    throw std::invalid_argument("benchmark measurement and drain must be finite and positive");
  }
  if (!std::isfinite(options.context_handoff_overhead_us) ||
      (!options.auto_calibrate_context_handoff &&
       options.context_handoff_overhead_us < 0.0) ||
      options.context_handoff_overhead_source.empty()) {
    throw std::invalid_argument("context handoff calibration is invalid");
  }
  if (!std::isfinite(options.launch_overhead_us) ||
      (!options.auto_calibrate_launch_overhead &&
       options.launch_overhead_us <= 0.0)) {
    throw std::invalid_argument("launch overhead calibration is invalid");
  }
  if (options.auto_calibrate_context_handoff &&
      (options.warmup_requests == 0 ||
       (options.execution_mode != BenchmarkExecutionMode::kSwitch &&
        options.execution_mode != BenchmarkExecutionMode::kAdaptive))) {
    throw std::invalid_argument(
        "runtime context handoff calibration requires switch/adaptive mode and warmups");
  }
  std::set<std::uint32_t> clients;
  std::set<std::string> model_ids;
  std::vector<std::unique_ptr<WorkerState>> workers;
  BenchmarkResult result;
  result.options = options;
  if (options.reconfiguration_trace) {
    result.reconfiguration_trace.reserve(arrivals.size() * 64U);
  }
  result.scheduler_audit.require_forced_switch =
      options.execution_mode == BenchmarkExecutionMode::kSwitch;
  for (BenchmarkModel& model : models) {
    if (!clients.insert(model.client_id).second ||
        !model_ids.insert(model.model_id).second || model.model_id.empty() ||
        model.role.empty() || model.profile == nullptr ||
        model.profile_sha256.size() != 64 ||
        (DeploysRestrictedPool(options.execution_mode) &&
         model.restricted_contexts.empty()) ||
        (options.execution_mode == BenchmarkExecutionMode::kUnrestricted &&
         !model.restricted_contexts.empty()) ||
        model.executor == nullptr || model.kernel_count < 2 ||
        (options.execution_mode == BenchmarkExecutionMode::kSwitch &&
         options.squad_kernels == 2 && model.kernel_count % 2 != 0) ||
        (model.isolated_nsp &&
         (model.role != "BE" || !IsAdaptivePolicy(options.execution_mode))) ||
        (model.role != "HP" && model.role != "BE")) {
      throw std::invalid_argument("benchmark model binding is invalid");
    }
    if (options.ddl_aware &&
        (!std::isfinite(model.solo_p99_us) || model.solo_p99_us <= 0.0 ||
         !std::isfinite(model.ddl_us) || model.ddl_us <= model.solo_p99_us)) {
      throw std::invalid_argument(
          "DDL-aware benchmark model calibration is invalid");
    }
    if (model.profile->model_id != model.model_id ||
        model.profile->contexts.empty() ||
        model.profile->contexts.front().kernels.size() != model.kernel_count ||
        model.profile->physical_sm == 0 ||
        (DeploysRestrictedPool(options.execution_mode) &&
         model.profile->physical_sm < options.restricted_sm_budget)) {
      throw std::invalid_argument("benchmark model profile is invalid");
    }
    std::vector<std::uint32_t> pool_sms;
    pool_sms.reserve(model.restricted_contexts.size());
    for (std::size_t index = 0; index < model.restricted_contexts.size(); ++index) {
      const RestrictedContextBinding& binding = model.restricted_contexts[index];
      if (binding.actual_sm == 0 ||
          binding.actual_sm > options.restricted_sm_budget ||
          binding.restricted_index != index ||
          std::find(pool_sms.begin(), pool_sms.end(), binding.actual_sm) !=
              pool_sms.end()) {
        throw std::invalid_argument("benchmark restricted context map is invalid");
      }
      const bool profiled = std::any_of(
          model.profile->contexts.begin(), model.profile->contexts.end(),
          [&](const ProfileContext& context) {
            return context.restricted && context.actual_sm == binding.actual_sm;
          });
      if (!profiled) {
        throw std::invalid_argument(
            "benchmark restricted context has no matching profile");
      }
      pool_sms.push_back(binding.actual_sm);
    }
    ModelRunRecord model_record;
    model_record.client_id = model.client_id;
    model_record.model_id = model.model_id;
    model_record.role = model.role;
    model_record.profile_sha256 = model.profile_sha256;
    model_record.manifest_sha256 = model.profile->manifest_sha256;
    model_record.plan_sha256 = model.profile->plan_sha256;
    model_record.isolated_nsp = model.isolated_nsp;
    model_record.context_policy = model.context_policy;
    model_record.solo_p99_us = model.solo_p99_us;
    model_record.ddl_us = model.ddl_us;
    model_record.restricted_pool = model.restricted_contexts;
    model_record.restricted_pool_actual_sms = std::move(pool_sms);
    model_record.restricted_sm_selection_counts.assign(
        model.restricted_contexts.size(), 0);
    result.models.push_back(std::move(model_record));
    workers.push_back(std::make_unique<WorkerState>(std::move(model)));
  }
  std::sort(workers.begin(), workers.end(), [](const auto& left, const auto& right) {
    return left->model.client_id < right->model.client_id;
  });
  std::sort(result.models.begin(), result.models.end(),
            [](const ModelRunRecord& left, const ModelRunRecord& right) {
              return left.client_id < right.client_id;
            });
  for (std::size_t index = 0; index < workers.size(); ++index) {
    if (workers[index]->model.client_id != index) {
      throw std::invalid_argument("benchmark client IDs must be contiguous from zero");
    }
  }
  const bool has_isolated_nsp_models = std::any_of(
      workers.begin(), workers.end(), [](const auto& worker) {
        return worker->model.isolated_nsp;
      });
  if (options.hp_policy == HpPolicyMode::kAuto && has_isolated_nsp_models) {
    throw std::invalid_argument(
        "automatic HP policy does not support isolated NSP models");
  }
  if (options.whole_request_boundary && has_isolated_nsp_models) {
    throw std::invalid_argument(
        "whole-request boundaries do not support isolated NSP models");
  }
  double prior_offset = -1.0;
  std::set<std::string> request_ids;
  std::vector<std::uint64_t> next_sequences(workers.size(), 0);
  std::vector<std::size_t> requests_per_client(workers.size(), 0);
  result.requests.resize(arrivals.size());
  for (std::size_t index = 0; index < arrivals.size(); ++index) {
    const Arrival& arrival = arrivals[index];
    if (arrival.client_id >= workers.size() || !std::isfinite(arrival.offset_seconds) ||
        arrival.offset_seconds < 0.0 || arrival.offset_seconds >= options.measurement_seconds ||
        arrival.offset_seconds < prior_offset ||
        !request_ids.insert(arrival.request_id).second ||
        arrival.sequence != next_sequences[arrival.client_id]++) {
      throw std::invalid_argument("benchmark arrivals are invalid or unsorted");
    }
    prior_offset = arrival.offset_seconds;
    ++requests_per_client[arrival.client_id];
    RequestRecord& record = result.requests[index];
    record.request_id = arrival.request_id;
    record.client_id = arrival.client_id;
    record.sequence = arrival.sequence;
    record.model_id = workers[arrival.client_id]->model.model_id;
    record.role = workers[arrival.client_id]->model.role;
    record.ddl_us = workers[arrival.client_id]->model.ddl_us;
  }
  for (std::size_t index = 0; index < workers.size(); ++index) {
    workers[index]->queue.reserve(requests_per_client[index]);
  }

  std::mutex producer_gate_mutex;
  std::condition_variable producer_gate_condition;
  bool producer_ready = false;
  bool release_producer = false;
  std::atomic<bool> abort_producer{false};
  std::exception_ptr producer_error;
  std::mutex arrival_publish_mutex;
  std::mutex wake_mutex;
  std::condition_variable wake_condition;
  std::atomic<bool> producer_done{false};
  std::atomic<bool> runtime_failed{false};
  std::vector<LaunchOverheadCanary> warmup_launch_canaries(workers.size());
  std::vector<std::vector<double>> warmup_context_handoff_samples(
      workers.size());

  const auto fail_record = [&](RequestRecord* record, const std::string& message) {
    if (!record->status.empty()) return;
    record->complete_ns = NowNanoseconds();
    record->status = "failed";
    record->error = message;
  };

  for (std::size_t index = 0; index < workers.size(); ++index) {
    WorkerState& worker = *workers[index];
    for (std::uint32_t warmup = 0; warmup < options.warmup_requests; ++warmup) {
      const std::uint64_t request_id =
          kWarmupRequestBit | (static_cast<std::uint64_t>(worker.model.client_id) << 32U) |
          warmup;
      const ExecutionSample sample =
          worker.model.executor->ExecuteWarmup(request_id);
      if (!sample.complete) {
        throw std::runtime_error("warmup execution did not complete for " +
                                 worker.model.model_id);
      }
      if (options.auto_calibrate_context_handoff) {
        if (!std::isfinite(sample.host_handoff_api_wall_us) ||
            sample.host_handoff_api_wall_us <= 0.0) {
          throw std::runtime_error(
              "warmup context handoff canary is invalid for " +
              worker.model.model_id);
        }
        warmup_context_handoff_samples[index].push_back(
            sample.host_handoff_api_wall_us);
      }
    }
    if (!worker.model.executor->ValidateOutput()) {
      throw std::runtime_error("pre-measurement output validation failed for " +
                               worker.model.model_id);
    }
    LaunchOverheadCanary canary =
        worker.model.executor->ReadLaunchOverheadCanary();
    ValidateLaunchCanary(canary);
    if (canary.measurement_launch_count != 0) {
      throw std::logic_error(
          "launch-overhead canary observed measurement launches before measurement");
    }
    warmup_launch_canaries[index] = canary;
    result.models[index].launch_overhead_canary = canary;
    result.models[index].output_valid_before = true;
    if (requests_per_client[index] >
        std::numeric_limits<std::size_t>::max() /
            worker.model.kernel_count) {
      throw std::overflow_error("run evidence squad capacity overflow");
    }
    worker.model.executor->ReserveRunEvidence(
        requests_per_client[index],
        requests_per_client[index] * worker.model.kernel_count);
    worker.model.executor->ResetRunAudit();
  }
  std::vector<double> model_medians;
  model_medians.reserve(warmup_launch_canaries.size());
  LaunchOverheadCalibration& calibration =
      result.launch_overhead_calibration;
  calibration.source = options.auto_calibrate_launch_overhead
                          ? kLaunchOverheadSource
                          : kFixedLaunchOverheadSource;
  calibration.sample_contract =
      options.auto_calibrate_launch_overhead
          ? kLaunchOverheadSampleContract
          : kFixedLaunchOverheadSampleContract;
  calibration.model_count = warmup_launch_canaries.size();
  for (const LaunchOverheadCanary& canary : warmup_launch_canaries) {
    model_medians.push_back(canary.launch_overhead_us);
    calibration.warmup_sample_count += canary.warmup_sample_count;
  }
  calibration.observed_warmup_median_us = Median(model_medians);
  calibration.launch_overhead_us = options.auto_calibrate_launch_overhead
                                      ? calibration.observed_warmup_median_us
                                      : options.launch_overhead_us;
  calibration.runtime_calibrated = options.auto_calibrate_launch_overhead;
  if (!std::isfinite(calibration.observed_warmup_median_us) ||
      calibration.observed_warmup_median_us <= 0.0 ||
      !std::isfinite(calibration.launch_overhead_us) ||
      calibration.launch_overhead_us <= 0.0 ||
      calibration.warmup_sample_count == 0) {
    throw std::logic_error("launch-overhead calibration is invalid");
  }
  ContextHandoffCalibration& handoff =
      result.context_handoff_calibration;
  if (options.auto_calibrate_context_handoff) {
    std::vector<double> model_handoff_medians;
    model_handoff_medians.reserve(workers.size());
    handoff.source = kContextHandoffSource;
    handoff.sample_contract = kContextHandoffSampleContract;
    handoff.model_count = workers.size();
    handoff.runtime_calibrated = true;
    for (std::size_t index = 0; index < workers.size(); ++index) {
      ModelRunRecord& model = result.models[index];
      model.context_handoff_warmup_sample_count =
          warmup_context_handoff_samples[index].size();
      model.context_handoff_warmup_median_us =
          Median(warmup_context_handoff_samples[index]);
      handoff.warmup_sample_count +=
          model.context_handoff_warmup_sample_count;
      model_handoff_medians.push_back(
          model.context_handoff_warmup_median_us);
    }
    handoff.overhead_us = Median(std::move(model_handoff_medians));
    options.context_handoff_overhead_us = handoff.overhead_us;
    options.context_handoff_overhead_source = handoff.source;
    result.options = options;
  } else {
    handoff.overhead_us = options.context_handoff_overhead_us;
    handoff.source = options.context_handoff_overhead_source;
    handoff.sample_contract =
        handoff.source == kTimingCertificateContextHandoffSource
            ? kTimingCertificateContextHandoffSampleContract
            : kExplicitContextHandoffSampleContract;
  }

  std::size_t admission_cursor = 0;
  std::size_t unrestricted_cursor = 0;
  std::size_t isolated_cursor = 0;
  std::uint32_t consecutive_hp_squads = 0;
  std::uint32_t consecutive_hp_unrestricted_chunks = 0;
  std::uint64_t next_global_squad_id = 1;
  std::string prior_configuration_signature;
  std::vector<std::size_t> batch_workers;
  batch_workers.reserve(workers.size());
  std::vector<std::size_t> active_batch_workers;
  active_batch_workers.reserve(workers.size());
  std::size_t active_batch_remaining = 0;
  bool active_batch_has_hp = false;
  std::uint64_t active_adaptive_batch_id = 0;
  std::size_t auto_hp_worker = std::numeric_limits<std::size_t>::max();
  std::uint32_t auto_hp_hold_squads = 0;
  double auto_hp_selected_slack_us =
      std::numeric_limits<double>::infinity();
  std::vector<SquadModelScheduleInput> schedule_inputs(workers.size());
  std::vector<std::size_t> schedule_to_worker(workers.size());
  std::size_t max_context_choices = 0;
  std::size_t max_model_id_bytes = 0;
  for (const auto& worker : workers) {
    max_context_choices = std::max(
        max_context_choices, worker->model.restricted_contexts.size());
    max_model_id_bytes =
        std::max(max_model_id_bytes, worker->model.model_id.size());
  }
  std::vector<std::vector<ActiveSquadRange>> active_range_scratch(
      workers.size() + 1U);
  for (std::size_t count = 1; count <= workers.size(); ++count) {
    active_range_scratch[count].resize(count);
    for (ActiveSquadRange& range : active_range_scratch[count]) {
      range.model_id.reserve(max_model_id_bytes);
      range.restricted_actual_sms.reserve(max_context_choices);
    }
  }
  std::vector<SmLeaseRecord> lease_records(workers.size());
  std::vector<EarlySuffixSubmission> early_suffix_submissions;
  early_suffix_submissions.reserve(workers.size());
  ProfileSquadScheduler squad_scheduler(workers.size());
  DeterminerOptions determiner_options;
  determiner_options.restricted_sm_budget = options.restricted_sm_budget;
  determiner_options.context_switch_overhead_us =
      options.context_handoff_overhead_us;
  determiner_options.launch_overhead_us =
        result.launch_overhead_calibration.launch_overhead_us;
  determiner_options.quantile = TimingQuantile::kP50;
  determiner_options.require_forced_switch =
      options.execution_mode == BenchmarkExecutionMode::kSwitch;
  determiner_options.allow_forced_context_fallback = std::any_of(
      workers.begin(), workers.end(), [](const auto& worker) {
        return worker->model.context_policy == ContextPolicy::kRestrictedOnly;
      });
  determiner_options.ddl_aware = options.ddl_aware;
  determiner_options.enforce_per_model_nsp_guard =
      options.enforce_per_model_nsp_guard;
  determiner_options.max_per_model_nsp_slowdown =
      options.max_per_model_nsp_slowdown;
  ExecutionConfigurationDeterminer determiner(determiner_options);
  const std::uint32_t protected_be_sm_budget =
      options.restricted_sm_budget > kProtectedHpSmReserve
          ? options.restricted_sm_budget - kProtectedHpSmReserve
          : options.restricted_sm_budget;
  result.scheduler_audit.protected_be_sm_budget = protected_be_sm_budget;
  DeterminerOptions protected_be_determiner_options = determiner_options;
  protected_be_determiner_options.restricted_sm_budget =
      protected_be_sm_budget;
  protected_be_determiner_options.require_forced_switch = false;
  protected_be_determiner_options.require_full_restricted_budget = false;
  ExecutionConfigurationDeterminer protected_be_determiner(
      protected_be_determiner_options);
  std::map<AdaptiveDecisionCacheKey, ExecutionDecision>
      adaptive_decision_cache;
  GlobalSmLeaseTable lease_table(workers.size(),
                                 options.restricted_sm_budget);

  const auto effective_hp = [&](std::size_t index) {
    return options.hp_policy == HpPolicyMode::kAuto
               ? index == auto_hp_worker
               : workers[index]->model.role == "HP";
  };

  const auto ddl_contending_model_count =
      [&](std::uint64_t now_ns, double ddl_us) {
        const double horizon_delta_ns = ddl_us * 1000.0;
        const std::uint64_t horizon_ns =
            horizon_delta_ns >=
                    static_cast<double>(
                        std::numeric_limits<std::uint64_t>::max() - now_ns)
                ? std::numeric_limits<std::uint64_t>::max()
                : now_ns + static_cast<std::uint64_t>(
                               std::ceil(horizon_delta_ns));
        std::size_t count = 0;
        for (const auto& candidate : workers) {
          bool contending =
              candidate->phase != WorkerState::Phase::kIdle &&
              candidate->phase != WorkerState::Phase::kFailedTerminal;
          if (!contending) {
            std::lock_guard<std::mutex> lock(candidate->mutex);
            contending = candidate->queue_head < candidate->queue.size();
          }
          if (!contending) {
            for (const RequestRecord& future : result.requests) {
              if (future.scheduled_ns > now_ns &&
                  future.scheduled_ns <= horizon_ns &&
                  future.client_id == candidate->model.client_id) {
                contending = true;
                break;
              }
            }
          }
          count += static_cast<std::size_t>(contending);
        }
        return std::max<std::size_t>(1U, count);
      };

  const auto ddl_deadline_ns = [](std::uint64_t scheduled_ns,
                                  double ddl_us) {
    const long double deadline_ns =
        static_cast<long double>(scheduled_ns) +
        static_cast<long double>(ddl_us) * 1000.0L;
    return deadline_ns >=
                   static_cast<long double>(
                       std::numeric_limits<std::uint64_t>::max())
               ? std::numeric_limits<std::uint64_t>::max()
               : static_cast<std::uint64_t>(std::ceil(deadline_ns));
  };

  const auto select_auto_hp = [&]() {
    if (options.hp_policy != HpPolicyMode::kAuto ||
        active_batch_remaining != 0) {
      return;
    }
    constexpr std::uint32_t kMinimumHoldSquads = 4;
    constexpr double kSwitchMargin = 1.15;
    const std::uint64_t now = NowNanoseconds();
    std::size_t selected = workers.size();
    double selected_score = -1.0;
    double current_score = -1.0;
    double selected_slack_us = std::numeric_limits<double>::infinity();
    double current_slack_us = std::numeric_limits<double>::infinity();
    double selected_solo_slack_us =
        std::numeric_limits<double>::infinity();
    double current_solo_slack_us =
        std::numeric_limits<double>::infinity();
    double selected_deadline_remaining_us =
        std::numeric_limits<double>::infinity();
    double current_deadline_remaining_us =
        std::numeric_limits<double>::infinity();
    int selected_urgency_class = 3;
    int current_urgency_class = 3;
    const auto ddl_urgency_class = [](double shared_slack_us,
                                      double solo_slack_us,
                                      double recovery_guard_us) {
      if (solo_slack_us < 0.0) return 2;
      return shared_slack_us < recovery_guard_us ? 0 : 1;
    };
    const auto ddl_state_precedes = [](int left_class, double left_shared,
                                       double left_solo,
                                       double left_deadline_remaining,
                                       int right_class, double right_shared,
                                       double right_solo,
                                       double right_deadline_remaining) {
      if (left_class != right_class) return left_class < right_class;
      if (left_class == 0 &&
          left_deadline_remaining != right_deadline_remaining) {
        return left_deadline_remaining < right_deadline_remaining;
      }
      if (left_class == 0) return left_solo < right_solo;
      if (left_class == 1) return left_shared < right_shared;
      return left_solo > right_solo;
    };
    for (std::size_t index = 0; index < workers.size(); ++index) {
      WorkerState& worker = *workers[index];
      if (worker.model.isolated_nsp ||
          worker.phase != WorkerState::Phase::kSquadReady) {
        continue;
      }
      const std::uint32_t cursor =
          worker.model.executor->KernelCursor(worker.request);
      double remaining_us = 0.0;
      for (std::uint32_t kernel = cursor;
           kernel < worker.model.kernel_count; ++kernel) {
        remaining_us += worker.unrestricted_duration_us[kernel];
      }
      const double interference_multiplier =
          EstimatedInterferenceMultiplier(
              worker,
              ddl_contending_model_count(now, worker.model.ddl_us));
      const double predicted_shared_remaining_us =
          remaining_us * interference_multiplier;
      const RequestRecord& request = result.requests[worker.active_index];
      const double elapsed_us =
          now >= request.scheduled_ns
              ? static_cast<double>(now - request.scheduled_ns) / 1000.0
              : 0.0;
      std::size_t queued_requests = 0;
      double slack_us = 0.0;
      double solo_slack_us = 0.0;
      double deadline_remaining_us = 0.0;
      int urgency_class = 3;
      double score = 0.0;
      if (options.ddl_aware) {
        deadline_remaining_us = worker.model.ddl_us - elapsed_us;
        slack_us = worker.model.ddl_us - elapsed_us -
                   predicted_shared_remaining_us;
        solo_slack_us =
            worker.model.ddl_us - elapsed_us - remaining_us;
        urgency_class = ddl_urgency_class(
            slack_us, solo_slack_us, worker.model.solo_p99_us);
        score = (elapsed_us + predicted_shared_remaining_us) /
                worker.model.ddl_us;
      }
      {
        std::lock_guard<std::mutex> lock(worker.mutex);
        queued_requests = worker.queue.size() - worker.queue_head;
        if (options.ddl_aware) {
          // Include the next runnable request without letting a doomed queue
          // tail monopolize HP service.
          if (worker.queue_head < worker.queue.size()) {
            const double predicted_finish_us =
                predicted_shared_remaining_us +
                worker.model.solo_p99_us * interference_multiplier;
            const double predicted_solo_finish_us =
                remaining_us + worker.model.solo_p99_us;
            const RequestRecord& queued =
                result.requests[worker.queue[worker.queue_head]];
            const double queued_age_us =
                now >= queued.scheduled_ns
                    ? static_cast<double>(now - queued.scheduled_ns) / 1000.0
                    : 0.0;
            const double queued_slack_us =
                worker.model.ddl_us - queued_age_us - predicted_finish_us;
            const double queued_solo_slack_us =
                worker.model.ddl_us - queued_age_us -
                predicted_solo_finish_us;
            const double queued_deadline_remaining_us =
                worker.model.ddl_us - queued_age_us;
            const int queued_urgency_class = ddl_urgency_class(
                queued_slack_us, queued_solo_slack_us,
                worker.model.solo_p99_us);
            if (ddl_state_precedes(
                    queued_urgency_class, queued_slack_us,
                    queued_solo_slack_us,
                    queued_deadline_remaining_us, urgency_class, slack_us,
                    solo_slack_us, deadline_remaining_us)) {
              slack_us = queued_slack_us;
              solo_slack_us = queued_solo_slack_us;
              deadline_remaining_us = queued_deadline_remaining_us;
              urgency_class = queued_urgency_class;
              score = (queued_age_us + predicted_finish_us) /
                      worker.model.ddl_us;
            }
          }
        }
      }
      if (!options.ddl_aware) {
        if (queued_requests == 0) continue;
        slack_us = 0.0;
        score = (1.0 + static_cast<double>(queued_requests)) * elapsed_us /
                std::max(1.0, remaining_us);
      }
      if (index == auto_hp_worker) {
        current_score = score;
        current_slack_us = slack_us;
        current_solo_slack_us = solo_slack_us;
        current_deadline_remaining_us = deadline_remaining_us;
        current_urgency_class = urgency_class;
      }
      bool prefer_candidate = selected == workers.size();
      if (!prefer_candidate && options.ddl_aware) {
        prefer_candidate = ddl_state_precedes(
            urgency_class, slack_us, solo_slack_us,
            deadline_remaining_us, selected_urgency_class,
            selected_slack_us, selected_solo_slack_us,
            selected_deadline_remaining_us);
        if (!prefer_candidate && urgency_class == selected_urgency_class &&
            slack_us == selected_slack_us &&
            solo_slack_us == selected_solo_slack_us &&
            deadline_remaining_us == selected_deadline_remaining_us) {
          prefer_candidate =
              worker.model.model_id < workers[selected]->model.model_id;
        }
      } else if (!prefer_candidate) {
        prefer_candidate =
            score > selected_score ||
            (score == selected_score && slack_us < selected_slack_us) ||
            (score == selected_score && slack_us == selected_slack_us &&
             worker.model.model_id < workers[selected]->model.model_id);
      }
      if (prefer_candidate) {
        selected = index;
        selected_score = score;
        selected_slack_us = slack_us;
        selected_solo_slack_us = solo_slack_us;
        selected_deadline_remaining_us = deadline_remaining_us;
        selected_urgency_class = urgency_class;
      }
    }
    if (selected == workers.size() ||
        (options.ddl_aware && selected_score < kDdlHpUrgencyThreshold)) {
      auto_hp_worker = workers.size();
      auto_hp_hold_squads = 0;
      auto_hp_selected_slack_us =
          std::numeric_limits<double>::infinity();
      return;
    }
    bool urgent_preemption = false;
    if (options.ddl_aware && auto_hp_worker < workers.size() &&
        selected != auto_hp_worker && current_score >= 0.0) {
      if (selected_urgency_class != current_urgency_class) {
        urgent_preemption =
            selected_urgency_class < current_urgency_class;
      } else if (selected_urgency_class == 0) {
        urgent_preemption =
            selected_deadline_remaining_us + kDdlPreemptionMarginUs <
                current_deadline_remaining_us ||
            (selected_deadline_remaining_us ==
                 current_deadline_remaining_us &&
             selected_solo_slack_us + kDdlPreemptionMarginUs <
                 current_solo_slack_us);
      } else if (selected_urgency_class == 1) {
        urgent_preemption =
            selected_slack_us + kDdlPreemptionMarginUs < current_slack_us;
      } else {
        urgent_preemption =
            selected_solo_slack_us >
            current_solo_slack_us + kDdlPreemptionMarginUs;
      }
    }
    if (!urgent_preemption && auto_hp_worker < workers.size() &&
        current_score >= 0.0 &&
        workers[auto_hp_worker]->phase == WorkerState::Phase::kSquadReady &&
        auto_hp_hold_squads < kMinimumHoldSquads) {
      selected = auto_hp_worker;
      selected_slack_us = current_slack_us;
    } else if (!urgent_preemption && auto_hp_worker < workers.size() &&
               current_score >= 0.0 &&
               workers[auto_hp_worker]->phase ==
                   WorkerState::Phase::kSquadReady &&
               selected != auto_hp_worker && !options.ddl_aware &&
               selected_score < current_score * kSwitchMargin) {
      selected = auto_hp_worker;
      selected_slack_us = current_slack_us;
    }
    if (selected != auto_hp_worker) {
      if (auto_hp_worker < workers.size()) {
        ++result.scheduler_audit.auto_hp_switches;
      }
      auto_hp_worker = selected;
      auto_hp_hold_squads = 0;
    }
    auto_hp_selected_slack_us = selected_slack_us;
  };

  const auto submit_unrestricted_chunk =
      [&](std::size_t index, std::uint32_t kernels, double profiled_us,
          bool queued_early) {
        if (kernels == 0 || !std::isfinite(profiled_us) ||
            profiled_us < 0.0) {
          throw std::logic_error(
              "unrestricted chunk has an invalid profiled boundary");
        }
        WorkerState& worker = *workers[index];
        worker.unrestricted_chunk_kernels = kernels;
        worker.unrestricted_chunk_completes_squad =
            worker.model.executor->SubmitUnrestrictedChunk(worker.squad,
                                                             kernels);
        worker.early_unrestricted_chunk = queued_early;
        ++worker.request_unrestricted_chunks;
        ++result.scheduler_audit.unrestricted_chunks;
        result.scheduler_audit.max_profiled_unrestricted_chunk_us =
            std::max(result.scheduler_audit.max_profiled_unrestricted_chunk_us,
                     profiled_us);
        const bool chunk_hp = IsAdaptivePolicy(options.execution_mode)
                                  ? worker.adaptive_batch_hp
                                  : effective_hp(index);
        if (chunk_hp) {
          ++result.scheduler_audit.hp_unrestricted_chunks;
        } else {
          ++result.scheduler_audit.be_unrestricted_chunks;
        }
        if (queued_early) {
          ++result.scheduler_audit.event_queued_suffix_chunks;
        } else if (lease_table.active_count() != 0) {
          ++result.scheduler_audit
                .unrestricted_chunks_while_restricted_active;
          result.scheduler_audit.max_restricted_sm_during_unrestricted =
              std::max(
                  result.scheduler_audit
                      .max_restricted_sm_during_unrestricted,
                  lease_table.audit().active_sm);
        }
      };

  const auto finish_scheduled_request = [&](std::size_t index) {
    WorkerState& worker = *workers[index];
    const std::uint64_t completion_ns = NowNanoseconds();
    const ExecutionSample sample =
        worker.model.executor->FinishRequest(worker.request);
    RequestRecord& record = result.requests[worker.active_index];
    RecordCompletion(&record, sample, completion_ns,
                     result.drain_deadline_ns);
    record.unrestricted_schedule_wait_us =
        worker.request_unrestricted_schedule_wait_us;
    record.unrestricted_chunks = worker.request_unrestricted_chunks;
    record.forced_switch_squads = worker.request_forced_switch_squads;
    record.nsp_squads = worker.request_nsp_squads;
    record.semi_sp_squads = worker.request_semi_sp_squads;
    ModelRunRecord& model = result.models[index];
    model.forced_switch_squads += worker.request_forced_switch_squads;
    model.nsp_squads += worker.request_nsp_squads;
    model.semi_sp_squads += worker.request_semi_sp_squads;
    if (worker.request_forced_switch_squads != 0) {
      ++model.forced_switch_requests;
    }
    worker.adaptive_batch_member = false;
    worker.adaptive_batch_hp = false;
    worker.adaptive_batch_id = 0;
    worker.early_unrestricted_chunk = false;
    worker.isolated_hybrid_target_end = 0;
    worker.active_isolated_hybrid = false;
    worker.active_index = std::numeric_limits<std::size_t>::max();
    worker.phase = WorkerState::Phase::kIdle;
  };

  const auto complete_adaptive_batch_member = [&](std::size_t index) {
    WorkerState& worker = *workers[index];
    if (!worker.adaptive_batch_member) return;
    const bool gates_active_batch =
        worker.adaptive_batch_id == active_adaptive_batch_id &&
        (options.whole_request_boundary || !active_batch_has_hp ||
         worker.adaptive_batch_hp);
    worker.adaptive_batch_member = false;
    worker.adaptive_batch_hp = false;
    worker.adaptive_batch_id = 0;
    if (!gates_active_batch) return;
    if (active_batch_remaining == 0) {
      throw std::logic_error("adaptive squad barrier underflow");
    }
    --active_batch_remaining;
    if (active_batch_remaining == 0) {
      ++result.scheduler_audit.adaptive_batches_completed;
      active_batch_workers.clear();
      active_batch_has_hp = false;
      active_adaptive_batch_id = 0;
    }
  };

  const auto poison_run = [&](const std::string& message) {
    if (runtime_failed.exchange(true)) return;
    result.run_failed = true;
    result.failure = message;
    while (lease_table.active_count() != 0) {
      const SmLeaseRecord active = lease_table.active_records()[0];
      lease_table.ReleaseLease(active.model_index, active.squad_id,
                               active.squad_generation);
    }
    result.scheduler_audit.leases = lease_table.audit();
    for (auto& worker : workers) {
      worker->model.executor->Poison();
      worker->phase = WorkerState::Phase::kFailedTerminal;
      if (worker->active_index != std::numeric_limits<std::size_t>::max()) {
        fail_record(&result.requests[worker->active_index], message);
        worker->active_index = std::numeric_limits<std::size_t>::max();
      }
    }
    batch_workers.clear();
    active_batch_workers.clear();
    active_batch_remaining = 0;
    active_batch_has_hp = false;
    active_adaptive_batch_id = 0;
  };

  const auto terminal = [&]() {
    if (!producer_done.load()) return false;
    for (const auto& worker : workers) {
      std::lock_guard<std::mutex> lock(worker->mutex);
      if (worker->queue_head != worker->queue.size() ||
          (worker->phase != WorkerState::Phase::kIdle &&
           worker->phase != WorkerState::Phase::kFailedTerminal)) {
        return false;
      }
    }
    return true;
  };

  std::thread producer([&]() {
    try {
      {
        std::unique_lock<std::mutex> lock(producer_gate_mutex);
        producer_ready = true;
        producer_gate_condition.notify_all();
        producer_gate_condition.wait(lock, [&]() {
          return release_producer || abort_producer.load();
        });
        if (abort_producer.load()) {
          producer_done.store(true);
          wake_condition.notify_one();
          return;
        }
      }

      for (std::size_t begin = 0; begin < arrivals.size();) {
        if (abort_producer.load()) break;
        const Arrival& arrival = arrivals[begin];
        const std::uint64_t scheduled =
            result.epoch_ns +
            SecondsToNanoseconds(arrival.offset_seconds, "arrival offset");
        if (!runtime_failed.load() &&
            !SleepUntilOrAbort(scheduled, abort_producer, runtime_failed)) {
          break;
        }
        std::size_t end = begin + 1;
        while (end < arrivals.size() &&
               result.epoch_ns +
                       SecondsToNanoseconds(arrivals[end].offset_seconds,
                                            "arrival offset") ==
                   scheduled) {
          ++end;
        }
        {
          std::lock_guard<std::mutex> publish_lock(arrival_publish_mutex);
          const std::uint64_t submit_ns = NowNanoseconds();
          for (std::size_t index = begin; index < end; ++index) {
            const Arrival& grouped_arrival = arrivals[index];
            RequestRecord& record = result.requests[index];
            record.scheduled_ns = scheduled;
            record.submit_ns = submit_ns;
            WorkerState& worker = *workers[grouped_arrival.client_id];
            std::lock_guard<std::mutex> lock(worker.mutex);
            worker.queue.push_back(index);
          }
        }
        wake_condition.notify_one();
        begin = end;
      }
    } catch (...) {
      producer_error = std::current_exception();
    }
    producer_done.store(true);
    wake_condition.notify_one();
    producer_gate_condition.notify_all();
  });
  ProducerThreadGuard producer_guard(
      producer, abort_producer, producer_gate_condition);

  {
    std::unique_lock<std::mutex> lock(producer_gate_mutex);
    producer_gate_condition.wait(
        lock, [&]() { return producer_ready || producer_done.load(); });
    if (!producer_ready) {
      lock.unlock();
      producer_guard.Join();
      if (producer_error) std::rethrow_exception(producer_error);
      throw std::runtime_error("arrival producer stopped before the epoch gate");
    }
    result.epoch_ns = NowNanoseconds();
    result.measurement_end_ns =
        result.epoch_ns +
        SecondsToNanoseconds(options.measurement_seconds, "measurement");
    result.drain_deadline_ns =
        result.measurement_end_ns +
        SecondsToNanoseconds(options.drain_seconds, "drain");
    release_producer = true;
  }
  producer_gate_condition.notify_all();

  while (!terminal()) {
    bool progressed = false;
    try {
      if (!runtime_failed.load()) {
        if (UsesUnrestrictedOnlyPolicy(options.execution_mode)) {
          for (std::size_t index = 0; index < workers.size(); ++index) {
            WorkerState& worker = *workers[index];
            if (worker.phase !=
                    WorkerState::Phase::kUnrestrictedOnlyInFlight ||
                !worker.model.executor->PollUnrestrictedRange(
                    worker.request)) {
              continue;
            }
            const std::uint64_t completion_ns = NowNanoseconds();
            const ExecutionSample sample =
                worker.model.executor->FinishRequest(worker.request);
            RequestRecord& record = result.requests[worker.active_index];
            RecordCompletion(&record, sample, completion_ns,
                             result.drain_deadline_ns);
            record.unrestricted_schedule_wait_us = 0.0;
            record.unrestricted_chunks = 0;
            record.forced_switch_squads = 0;
            worker.active_index = std::numeric_limits<std::size_t>::max();
            worker.phase = WorkerState::Phase::kIdle;
            progressed = true;
          }
        }
        if (options.execution_mode == BenchmarkExecutionMode::kSwitch) {
          for (std::size_t index = 0; index < workers.size(); ++index) {
            WorkerState& worker = *workers[index];
            if (worker.phase == WorkerState::Phase::kRestrictedInFlight &&
                worker.model.executor->PollRestricted(worker.squad)) {
              lease_table.ReleaseLease(index, worker.lease_squad_id,
                                       worker.lease_generation);
              if (worker.early_unrestricted_chunk) {
                worker.early_unrestricted_chunk = false;
                worker.phase = WorkerState::Phase::kUnrestrictedInFlight;
              } else {
                worker.phase = WorkerState::Phase::kUnrestrictedReady;
                worker.unrestricted_ready_ns = NowNanoseconds();
              }
              progressed = true;
            }
            if (worker.phase == WorkerState::Phase::kUnrestrictedInFlight &&
                worker.model.executor->PollUnrestrictedChunk(worker.squad)) {
              worker.unrestricted_kernel_cursor +=
                  worker.unrestricted_chunk_kernels;
              if (!worker.unrestricted_chunk_completes_squad) {
                worker.phase = WorkerState::Phase::kUnrestrictedReady;
                worker.unrestricted_ready_ns = NowNanoseconds();
              } else if (worker.model.executor->RequestHasMore(worker.request)) {
                worker.phase = WorkerState::Phase::kSquadReady;
              } else {
                const std::uint64_t completion_ns = NowNanoseconds();
                const ExecutionSample sample =
                    worker.model.executor->FinishRequest(worker.request);
                RequestRecord& record = result.requests[worker.active_index];
                RecordCompletion(&record, sample, completion_ns,
                                 result.drain_deadline_ns);
                record.unrestricted_schedule_wait_us =
                    worker.request_unrestricted_schedule_wait_us;
                record.unrestricted_chunks =
                    worker.request_unrestricted_chunks;
                record.forced_switch_squads =
                    worker.request_forced_switch_squads;
                record.nsp_squads = worker.request_nsp_squads;
                record.semi_sp_squads = worker.request_semi_sp_squads;
                ModelRunRecord& model = result.models[index];
                model.forced_switch_squads +=
                    worker.request_forced_switch_squads;
                model.nsp_squads += worker.request_nsp_squads;
                model.semi_sp_squads += worker.request_semi_sp_squads;
                ++model.forced_switch_requests;
                worker.active_index = std::numeric_limits<std::size_t>::max();
                worker.phase = WorkerState::Phase::kIdle;
              }
              progressed = true;
            }
          }
        }
        if (IsAdaptivePolicy(options.execution_mode)) {
          for (std::size_t index = 0; index < workers.size(); ++index) {
            WorkerState& worker = *workers[index];
            if (worker.phase == WorkerState::Phase::kRestrictedInFlight &&
                worker.model.executor->PollRestricted(worker.squad)) {
              lease_table.ReleaseLease(index, worker.lease_squad_id,
                                       worker.lease_generation);
              if (!worker.early_unrestricted_chunk) {
                worker.unrestricted_kernel_cursor =
                    worker.squad.plan.split_kernel;
                const std::uint32_t suffix_kernels =
                    worker.squad.plan.end_kernel -
                    worker.squad.plan.split_kernel;
                double suffix_profiled_us = 0.0;
                for (std::uint32_t kernel = worker.squad.plan.split_kernel;
                     kernel < worker.squad.plan.end_kernel; ++kernel) {
                  suffix_profiled_us +=
                      worker.unrestricted_duration_us[kernel];
                }
                submit_unrestricted_chunk(index, suffix_kernels,
                                           suffix_profiled_us, false);
                if (!worker.unrestricted_chunk_completes_squad) {
                  throw std::logic_error(
                      "adaptive Semi-SP did not submit its complete U suffix");
                }
              }
              worker.early_unrestricted_chunk = false;
              worker.phase = WorkerState::Phase::kUnrestrictedInFlight;
              progressed = true;
            }
            if (worker.phase == WorkerState::Phase::kUnrestrictedInFlight &&
                worker.model.executor->PollUnrestrictedChunk(worker.squad)) {
              worker.unrestricted_kernel_cursor +=
                  worker.unrestricted_chunk_kernels;
              if (!worker.unrestricted_chunk_completes_squad ||
                  worker.unrestricted_kernel_cursor !=
                      worker.squad.plan.end_kernel) {
                throw std::logic_error(
                    "adaptive Semi-SP completed a partial U suffix");
              }
              complete_adaptive_batch_member(index);
              if (worker.model.executor->RequestHasMore(worker.request)) {
                worker.phase = WorkerState::Phase::kSquadReady;
              } else {
                finish_scheduled_request(index);
              }
              progressed = true;
            }
            if (worker.phase != WorkerState::Phase::kNspInFlight ||
                !worker.model.executor->PollNspSquad(worker.nsp_squad)) {
              continue;
            }
            complete_adaptive_batch_member(index);
            if (worker.model.isolated_nsp) {
              // One logical hybrid chunk may span several physical batches.
              const std::uint32_t cursor =
                  worker.model.executor->KernelCursor(worker.request);
              if (worker.active_isolated_hybrid) {
                if (worker.isolated_hybrid_target_end == 0 ||
                    cursor > worker.isolated_hybrid_target_end) {
                  throw std::logic_error(
                      "hybrid isolated NSP chunk exceeded its target");
                }
                if (cursor == worker.isolated_hybrid_target_end) {
                  worker.isolated_hybrid_target_end = 0;
                }
              } else if (worker.model.executor->RequestHasMore(
                             worker.request)) {
                worker.isolated_hybrid_target_end =
                    cursor + std::min(options.be_only_squad_kernels,
                                      worker.model.kernel_count - cursor);
              }
              worker.active_isolated_hybrid = false;
            }
            if (worker.model.executor->RequestHasMore(worker.request)) {
              worker.phase = WorkerState::Phase::kSquadReady;
            } else {
              finish_scheduled_request(index);
            }
            progressed = true;
          }
        }
      }

      if (!runtime_failed.load()) {
        std::lock_guard<std::mutex> publish_lock(arrival_publish_mutex);
        const std::size_t scan_begin = admission_cursor;
        std::size_t next_admission_cursor = admission_cursor;
        for (std::size_t offset = 0; offset < workers.size(); ++offset) {
          const std::size_t index = (scan_begin + offset) % workers.size();
          WorkerState& worker = *workers[index];
          if (worker.phase != WorkerState::Phase::kIdle) {
            continue;
          }
          std::size_t request_index = std::numeric_limits<std::size_t>::max();
          {
            std::lock_guard<std::mutex> lock(worker.mutex);
            if (worker.queue_head < worker.queue.size()) {
              request_index = worker.queue[worker.queue_head++];
            }
          }
          if (request_index == std::numeric_limits<std::size_t>::max()) continue;
          RequestRecord& record = result.requests[request_index];
          const std::uint64_t now = NowNanoseconds();
          if (now >= result.drain_deadline_ns) {
            record.complete_ns = now;
            record.status = "timed_out";
            record.error = "request did not start before the drain deadline";
          } else {
            record.start_ns = now;
            worker.active_index = request_index;
            worker.request = worker.model.executor->BeginRequest(
                static_cast<std::uint64_t>(request_index) + 1);
            worker.request_forced_switch_squads = 0;
            worker.request_nsp_squads = 0;
            worker.request_semi_sp_squads = 0;
            worker.request_unrestricted_chunks = 0;
            worker.request_unrestricted_schedule_wait_us = 0.0;
            worker.request_isolated_counted = false;
            worker.isolated_hybrid_target_end = 0;
            worker.active_isolated_hybrid = false;
            worker.early_unrestricted_chunk = false;
            worker.adaptive_batch_member = false;
            worker.adaptive_batch_id = 0;
            worker.adaptive_batch_hp = false;
            worker.ddl_interference_isolation_active = false;
            if (UsesUnrestrictedOnlyPolicy(options.execution_mode)) {
              worker.model.executor->SubmitUnrestrictedRange(
                  worker.request, 0, worker.model.kernel_count);
              worker.phase =
                  WorkerState::Phase::kUnrestrictedOnlyInFlight;
            } else {
              worker.phase = WorkerState::Phase::kSquadReady;
            }
          }
          next_admission_cursor = (index + 1) % workers.size();
          progressed = true;
        }
        admission_cursor = next_admission_cursor;
      }

      select_auto_hp();
      const bool restricted_gate_unrestricted_in_flight = std::any_of(
          workers.begin(), workers.end(), [](const auto& worker) {
            return worker->phase ==
                   WorkerState::Phase::kUnrestrictedInFlight;
          });
      bool hp_unrestricted_pending = false;
      bool hp_squad_ready = false;
      for (std::size_t index = 0; index < workers.size(); ++index) {
        const WorkerState& worker = *workers[index];
        if (!effective_hp(index)) continue;
        hp_unrestricted_pending = hp_unrestricted_pending ||
            worker.phase == WorkerState::Phase::kUnrestrictedReady ||
            worker.phase == WorkerState::Phase::kUnrestrictedInFlight ||
            worker.phase == WorkerState::Phase::kNspInFlight;
        hp_squad_ready = hp_squad_ready ||
            worker.phase == WorkerState::Phase::kSquadReady;
      }
      bool be_unrestricted_pending = false;
      for (std::size_t index = 0; index < workers.size(); ++index) {
        be_unrestricted_pending = be_unrestricted_pending ||
            (!effective_hp(index) &&
             workers[index]->phase == WorkerState::Phase::kUnrestrictedReady);
      }
      const bool isolated_ready = has_isolated_nsp_models &&
          std::any_of(workers.begin(), workers.end(), [](const auto& worker) {
            return worker->model.role == "BE" &&
                   worker->model.isolated_nsp &&
                   worker->phase == WorkerState::Phase::kSquadReady;
          });
      const bool shared_squad_ready = has_isolated_nsp_models &&
          std::any_of(workers.begin(), workers.end(), [](const auto& worker) {
            return !worker->model.isolated_nsp &&
                   worker->phase == WorkerState::Phase::kSquadReady;
          });
      const bool gpu_work_pending =
          isolated_ready && !hp_squad_ready && !hp_unrestricted_pending &&
          std::any_of(workers.begin(), workers.end(), [](const auto& worker) {
            return worker->phase == WorkerState::Phase::kNspInFlight ||
                   worker->phase == WorkerState::Phase::kRestrictedInFlight ||
                   worker->phase == WorkerState::Phase::kUnrestrictedReady ||
                   worker->phase == WorkerState::Phase::kUnrestrictedInFlight ||
                   worker->phase ==
                       WorkerState::Phase::kUnrestrictedOnlyInFlight;
          });
      std::size_t isolated_worker = workers.size();
      if (IsAdaptivePolicy(options.execution_mode) && !hp_squad_ready &&
          !hp_unrestricted_pending && !gpu_work_pending &&
          active_batch_remaining == 0) {
        for (std::size_t offset = 0; offset < workers.size(); ++offset) {
          const std::size_t index =
              (isolated_cursor + offset) % workers.size();
          const WorkerState& worker = *workers[index];
          if (worker.model.role == "BE" && worker.model.isolated_nsp &&
              worker.phase == WorkerState::Phase::kSquadReady) {
            isolated_worker = index;
            break;
          }
        }
      }
      const bool isolate_batch = isolated_worker != workers.size();
      const std::uint32_t hybrid_batch_kernel_budget =
          std::min(options.squad_kernels, options.be_only_squad_kernels);
      const bool hybrid_isolation_batch =
          isolate_batch && shared_squad_ready &&
          hybrid_batch_kernel_budget >= 4 &&
          workers[isolated_worker]->isolated_hybrid_target_end != 0;
      const std::uint32_t hybrid_isolated_kernel_budget =
          std::max(2U, hybrid_batch_kernel_budget / 2U);
      if (isolate_batch && !shared_squad_ready) {
        workers[isolated_worker]->isolated_hybrid_target_end = 0;
      }
      if (!be_unrestricted_pending && active_batch_remaining == 0) {
        consecutive_hp_unrestricted_chunks = 0;
      }
      const bool force_be_unrestricted =
          be_unrestricted_pending &&
          consecutive_hp_unrestricted_chunks >=
              options.max_consecutive_hp_squads;
      const bool isolation_waiting_for_drain =
          IsAdaptivePolicy(options.execution_mode) && isolated_ready &&
          !hp_squad_ready && !hp_unrestricted_pending && gpu_work_pending;
      const bool can_schedule_restricted =
          lease_table.active_count() == 0 && !hp_unrestricted_pending &&
          !force_be_unrestricted && !isolation_waiting_for_drain &&
          !(options.execution_mode == BenchmarkExecutionMode::kSwitch &&
            hp_squad_ready && restricted_gate_unrestricted_in_flight);
      if (!runtime_failed.load() &&
          (options.execution_mode == BenchmarkExecutionMode::kSwitch ||
           IsAdaptivePolicy(options.execution_mode)) &&
          can_schedule_restricted && active_batch_remaining == 0) {
        std::size_t active_count = 0;
        std::size_t hybrid_isolated_schedule_index =
            std::numeric_limits<std::size_t>::max();
        bool active_has_hp = false;
        bool ddl_hp_preemption_point_needed = false;
        for (std::size_t index = 0; index < workers.size(); ++index) {
          WorkerState& worker = *workers[index];
          if (worker.phase != WorkerState::Phase::kSquadReady) continue;
          if (worker.model.isolated_nsp &&
              (!isolate_batch || index != isolated_worker)) {
            continue;
          }
          if (isolate_batch && !hybrid_isolation_batch &&
              index != isolated_worker) {
            continue;
          }
          const std::uint32_t cursor =
              worker.model.executor->KernelCursor(worker.request);
          if (hybrid_isolation_batch && index == isolated_worker &&
              cursor >= worker.isolated_hybrid_target_end) {
            throw std::logic_error(
                "hybrid isolated NSP target is not ahead of its cursor");
          }
          const std::uint32_t schedule_kernel_count =
              hybrid_isolation_batch && index == isolated_worker
                  ? cursor + std::min(
                                 hybrid_isolated_kernel_budget,
                                 worker.isolated_hybrid_target_end - cursor)
                  : worker.model.kernel_count;
          if (cursor >= schedule_kernel_count) {
            throw std::logic_error(
                "executor kernel cursor is inconsistent with request state");
          }
          schedule_to_worker[active_count] = index;
          const bool worker_is_hp = effective_hp(index);
          const std::uint64_t schedule_now_ns = NowNanoseconds();
          const RequestRecord& active_request =
              result.requests[worker.active_index];
          const double elapsed_us =
              schedule_now_ns >= active_request.start_ns
                  ? static_cast<double>(schedule_now_ns -
                                        active_request.start_ns) /
                        1000.0
                  : 0.0;
          double deadline_slack_us =
              std::numeric_limits<double>::infinity();
          std::uint32_t schedule_kernel_limit = 0;
          bool ddl_interference_critical = false;
          if (options.ddl_aware) {
            const double deadline_elapsed_us =
                schedule_now_ns >= active_request.scheduled_ns
                    ? static_cast<double>(schedule_now_ns -
                                          active_request.scheduled_ns) /
                          1000.0
                    : 0.0;
            const double solo_remaining_us =
                ProfiledRangeUs(worker, cursor, worker.model.kernel_count);
            const double solo_slack_us =
                worker.model.ddl_us - deadline_elapsed_us - solo_remaining_us;
            const std::size_t ddl_contenders =
                ddl_contending_model_count(schedule_now_ns,
                                            worker.model.ddl_us);
            const double interference_multiplier =
                EstimatedInterferenceMultiplier(worker, ddl_contenders);
            deadline_slack_us =
                worker.model.ddl_us - deadline_elapsed_us -
                solo_remaining_us * interference_multiplier;
            ddl_interference_critical =
                worker_is_hp &&
                (worker.ddl_interference_isolation_active ||
                 (solo_slack_us >= 0.0 &&
                  deadline_slack_us < worker.model.solo_p99_us));
            worker.ddl_interference_isolation_active =
                worker.ddl_interference_isolation_active ||
                ddl_interference_critical;
            bool hp_preemption_point_needed = false;
            double hp_preemption_target_us =
                std::numeric_limits<double>::infinity();
            if (worker_is_hp) {
              const std::uint64_t active_deadline_ns = ddl_deadline_ns(
                  active_request.scheduled_ns, worker.model.ddl_us);
              const double hp_completion_multiplier =
                  ddl_interference_critical ? 1.0
                                            : interference_multiplier;
              const long double predicted_completion_ns_value =
                  static_cast<long double>(schedule_now_ns) +
                  static_cast<long double>(solo_remaining_us) *
                      hp_completion_multiplier * 1000.0L;
              const std::uint64_t predicted_completion_ns =
                  predicted_completion_ns_value >=
                          static_cast<long double>(
                              std::numeric_limits<std::uint64_t>::max())
                      ? std::numeric_limits<std::uint64_t>::max()
                      : static_cast<std::uint64_t>(
                            std::ceil(predicted_completion_ns_value));
              const std::uint64_t preemption_horizon_ns =
                  std::min(active_deadline_ns, predicted_completion_ns);
              for (const RequestRecord& future : result.requests) {
                if (future.scheduled_ns <= schedule_now_ns ||
                    future.scheduled_ns >= preemption_horizon_ns) {
                  continue;
                }
                const auto future_worker = std::find_if(
                    workers.begin(), workers.end(),
                    [&](const std::unique_ptr<WorkerState>& candidate) {
                      return candidate->model.client_id == future.client_id;
                    });
                if (future_worker == workers.end()) {
                  throw std::logic_error(
                      "future DDL request has no matching worker");
                }
                const std::uint64_t future_deadline_ns = ddl_deadline_ns(
                    future.scheduled_ns, (*future_worker)->model.ddl_us);
                if (future_deadline_ns +
                        static_cast<std::uint64_t>(
                            std::ceil(kDdlPreemptionMarginUs * 1000.0)) <
                    active_deadline_ns) {
                  hp_preemption_point_needed = true;
                  const double until_arrival_us =
                      future.scheduled_ns > schedule_now_ns
                          ? static_cast<double>(future.scheduled_ns -
                                                schedule_now_ns) /
                                1000.0
                          : 0.0;
                  hp_preemption_target_us = std::min(
                      hp_preemption_target_us,
                      std::max(250.0, until_arrival_us /
                                          hp_completion_multiplier));
                }
              }
              ddl_hp_preemption_point_needed =
                  ddl_hp_preemption_point_needed ||
                  hp_preemption_point_needed;
            }
            if (!options.whole_request_boundary &&
                (!worker_is_hp || hp_preemption_point_needed)) {
              schedule_kernel_limit = DdlKernelQuantumEnd(
                  worker, cursor, schedule_kernel_count, deadline_slack_us,
                  worker_is_hp, hp_preemption_target_us);
            }
          }
          schedule_inputs[active_count] = {
              worker.model.model_id,
              worker_is_hp ? SquadModelRole::kHp : SquadModelRole::kBe,
              cursor,
              schedule_kernel_count,
              {worker.unrestricted_duration_us.data(),
               worker.unrestricted_tau_us.data(), schedule_kernel_count,
               worker.total_duration_us},
              elapsed_us,
              schedule_kernel_limit,
              deadline_slack_us,
              ddl_interference_critical};
          if (hybrid_isolation_batch && index == isolated_worker) {
            hybrid_isolated_schedule_index = active_count;
          }
          active_has_hp = active_has_hp || worker_is_hp;
          ++active_count;
        }
        if (active_count != 0) {
          if (options.ddl_aware && active_count == 1U &&
              !ddl_hp_preemption_point_needed) {
            schedule_inputs[0].schedule_kernel_limit = 0;
          }
          const bool adaptive_hp_protection =
              IsAdaptivePolicy(options.execution_mode) &&
              options.hp_policy == HpPolicyMode::kBinding &&
              (active_has_hp || hp_unrestricted_pending);
          std::uint32_t max_squad_kernels =
              isolate_batch && !hybrid_isolation_batch
                  ? std::max(
                        2U,
                        std::min(
                            options.be_only_squad_kernels,
                            workers[isolated_worker]->model.kernel_count -
                                workers[isolated_worker]
                                    ->model.executor->KernelCursor(
                                    workers[isolated_worker]->request)))
                  : active_has_hp &&
                            (options.hp_policy == HpPolicyMode::kBinding ||
                             options.ddl_aware)
                        ? options.squad_kernels
                        : std::min(options.squad_kernels,
                                   options.be_only_squad_kernels);
          if (options.whole_request_boundary) {
            std::uint64_t remaining_kernels = 0;
            for (std::size_t index = 0; index < active_count; ++index) {
              remaining_kernels +=
                  schedule_inputs[index].kernel_count -
                  schedule_inputs[index].cursor;
            }
            if (remaining_kernels >
                std::numeric_limits<std::uint32_t>::max()) {
              throw std::overflow_error(
                  "whole-request scheduling kernel budget overflow");
            }
            max_squad_kernels = std::max(
                2U, static_cast<std::uint32_t>(remaining_kernels));
          }
          const SquadScheduleResult schedule = squad_scheduler.Schedule(
              schedule_inputs.data(), active_count,
              {max_squad_kernels, options.max_consecutive_hp_squads,
               consecutive_hp_squads,
               IsAdaptivePolicy(options.execution_mode),
               hybrid_isolation_batch
                   ? hybrid_isolated_schedule_index
                   : std::numeric_limits<std::size_t>::max(),
               (options.prefer_be_completion || options.ddl_aware) &&
                   !isolate_batch && !active_has_hp,
               options.whole_request_boundary,
               options.ddl_aware});
          if (!schedule) {
            throw std::runtime_error(
                "profile squad scheduler found no legal candidate");
          }
          if (options.ddl_aware &&
              std::any_of(schedule_inputs.begin(),
                          schedule_inputs.begin() + active_count,
                          [](const SquadModelScheduleInput& input) {
                            return input.schedule_kernel_limit != 0 &&
                                   input.schedule_kernel_limit <
                                       input.kernel_count;
                          })) {
            ++result.scheduler_audit.ddl_time_sliced_batches;
          }
          if (options.ddl_aware && schedule.hp_priority_round &&
              std::any_of(schedule_inputs.begin(),
                          schedule_inputs.begin() + active_count,
                          [](const SquadModelScheduleInput& input) {
                            return input.ddl_interference_critical;
                          }) &&
              std::all_of(schedule.ranges,
                          schedule.ranges + schedule.range_count,
                          [&](const SquadKernelRange& range) {
                            return schedule_inputs[range.model_index].role ==
                                   SquadModelRole::kHp;
                          })) {
            ++result.scheduler_audit.ddl_interference_isolation_batches;
          }
          if (schedule.be_completion_reserved) {
            if (schedule.be_completion_model_index >= active_count) {
              throw std::logic_error(
                  "BE completion reservation selected an invalid model");
            }
            const std::size_t reserved_worker =
                schedule_to_worker[schedule.be_completion_model_index];
            ++result.scheduler_audit.be_completion_reservation_batches;
            ++result.models[reserved_worker]
                  .be_completion_reservation_batches;
          }
          std::vector<ActiveSquadRange>& active_ranges =
              active_range_scratch[schedule.range_count];
          const std::uint64_t ddl_decision_now_ns = NowNanoseconds();
          for (std::size_t range_index = 0;
               range_index < schedule.range_count; ++range_index) {
            const SquadKernelRange& range = schedule.ranges[range_index];
            const std::size_t worker_index =
                schedule_to_worker[range.model_index];
            WorkerState& worker = *workers[worker_index];
            ActiveSquadRange& active_range = active_ranges[range_index];
            active_range.model_id = worker.model.model_id;
            active_range.profile = worker.model.profile;
            active_range.begin_kernel = range.begin_kernel;
            active_range.end_kernel = range.end_kernel;
            const bool forced_restricted_tail =
                worker.model.context_policy ==
                    ContextPolicy::kRestrictedOnly &&
                range.end_kernel - range.begin_kernel < 2U;
            active_range.context_policy =
                isolate_batch && worker_index == isolated_worker
                    ? ContextPolicy::kUnrestrictedOnly
                    : forced_restricted_tail
                    ? ContextPolicy::kUnrestrictedOnly
                    : worker.model.context_policy != ContextPolicy::kAny
                    ? worker.model.context_policy
                    : IsAdaptivePolicy(options.execution_mode)
                    ? options.hp_policy == HpPolicyMode::kBinding &&
                              worker.model.role == "HP"
                          ? ContextPolicy::kUnrestrictedOnly
                          : ContextPolicy::kAny
                    : ContextPolicy::kAny;
            active_range.context_handoff_overhead_us =
                options.auto_calibrate_context_handoff
                    ? result.models[worker_index]
                          .context_handoff_warmup_median_us
                    : options.context_handoff_overhead_us;
            if (options.ddl_aware) {
              const RequestRecord& request =
                  result.requests[worker.active_index];
              const double deadline_elapsed_us =
                  ddl_decision_now_ns >= request.scheduled_ns
                      ? static_cast<double>(ddl_decision_now_ns -
                                            request.scheduled_ns) /
                            1000.0
                      : 0.0;
              active_range.deadline_budget_us =
                  worker.model.ddl_us - deadline_elapsed_us -
                  ProfiledRangeUs(worker, range.end_kernel,
                                  worker.model.kernel_count);
              active_range.ddl_us = worker.model.ddl_us;
            } else {
              active_range.deadline_budget_us =
                  std::numeric_limits<double>::infinity();
              active_range.ddl_us = 0.0;
            }
            active_range.restricted_actual_sms.clear();
            for (const RestrictedContextBinding& binding :
                 worker.model.restricted_contexts) {
              if (!adaptive_hp_protection ||
                  binding.actual_sm <= protected_be_sm_budget) {
                active_range.restricted_actual_sms.push_back(binding.actual_sm);
              }
            }
          }
          const std::uint64_t decision_begin = NowNanoseconds();
          const bool adaptive = IsAdaptivePolicy(options.execution_mode);
          const bool protected_adaptive = adaptive_hp_protection;
          ExecutionDecisionReason adaptive_reason =
              ExecutionDecisionReason::kNspNoSwitchableRange;
          ExecutionCandidateAudit adaptive_decision_audit;
          ExecutionCandidate uncached_configuration;
          const ExecutionCandidate* selected_configuration = nullptr;
          if (adaptive) {
            AdaptiveDecisionCacheKey cache_key =
                MakeAdaptiveDecisionCacheKey(
                    active_ranges,
                    protected_adaptive ? protected_be_sm_budget
                                       : options.restricted_sm_budget);
            const auto cached = adaptive_decision_cache.find(cache_key);
            if (cached == adaptive_decision_cache.end()) {
              ExecutionDecision decision =
                  protected_adaptive
                      ? protected_be_determiner.Decide(active_ranges)
                      : determiner.Decide(active_ranges);
              const auto inserted = adaptive_decision_cache.emplace(
                  std::move(cache_key), std::move(decision));
              if (!inserted.second) {
                throw std::logic_error(
                    "adaptive decision cache insertion failed");
              }
              selected_configuration = &inserted.first->second.selected;
              adaptive_reason = inserted.first->second.reason;
              adaptive_decision_audit = inserted.first->second.audit;
            } else {
              selected_configuration = &cached->second.selected;
              adaptive_reason = cached->second.reason;
              adaptive_decision_audit.cache_hits = 1;
            }
          } else {
            uncached_configuration = determiner.Choose(active_ranges);
            selected_configuration = &uncached_configuration;
          }
          if (selected_configuration == nullptr) {
            throw std::logic_error("execution configuration was not selected");
          }
          const ExecutionCandidate& configuration = *selected_configuration;
          if (options.ddl_aware) {
            ++result.scheduler_audit.ddl_context_objective_decisions;
            std::uint32_t nsp_predicted_misses = 0;
            for (const ModelPredictionBreakdown& prediction :
                 configuration.prediction.per_model) {
              const auto range = std::find_if(
                  active_ranges.begin(), active_ranges.end(),
                  [&](const ActiveSquadRange& item) {
                    return item.model_id == prediction.model_id;
                  });
              if (range == active_ranges.end()) {
                throw std::logic_error(
                    "DDL objective lost its active range binding");
              }
              if (range->deadline_budget_us > 0.0 &&
                  prediction.concurrent_nsp_baseline_us >
                      range->deadline_budget_us) {
                ++nsp_predicted_misses;
              }
            }
            if (configuration.predicted_feasible_deadline_misses <
                nsp_predicted_misses) {
              ++result.scheduler_audit
                    .ddl_predicted_miss_avoiding_decisions;
            }
          }
          const std::uint64_t decision_end = NowNanoseconds();
          const double decision_us =
              static_cast<double>(decision_end - decision_begin) / 1000.0;
          ++result.scheduler_audit.configuration_decisions;
          result.scheduler_audit.configuration_decision_total_us +=
              decision_us;
          result.scheduler_audit.configuration_decision_max_us = std::max(
              result.scheduler_audit.configuration_decision_max_us,
              decision_us);
          if (adaptive) {
            RecordAdaptiveDecisionAudit(
                &result.scheduler_audit, adaptive_reason,
                configuration.switch_count, adaptive_decision_audit,
                static_cast<std::uint32_t>(active_ranges.size()), decision_us,
                !options.enforce_per_model_nsp_guard || options.ddl_aware ||
                        std::any_of(
                            active_ranges.begin(), active_ranges.end(),
                            [](const ActiveSquadRange& range) {
                              return range.context_policy ==
                                     ContextPolicy::kRestrictedOnly;
                            })
                    ? std::numeric_limits<double>::infinity()
                    : options.max_per_model_nsp_slowdown);
          }
          if ((options.execution_mode == BenchmarkExecutionMode::kSwitch &&
               configuration.kind != ExecutionKind::kSemiSp) ||
              configuration.models.size() != active_ranges.size() ||
              configuration.prediction.per_model.size() !=
                  active_ranges.size()) {
            throw std::runtime_error(
                "configuration determiner returned an invalid execution plan");
          }
          if (isolate_batch) {
            const auto isolated_range = std::find_if(
                schedule.ranges, schedule.ranges + schedule.range_count,
                [&](const SquadKernelRange& range) {
                  return schedule_to_worker[range.model_index] ==
                         isolated_worker;
                });
            const auto isolated_plan = std::find_if(
                configuration.models.begin(), configuration.models.end(),
                [&](const ModelExecutionPlan& plan) {
                  return plan.model_id ==
                         workers[isolated_worker]->model.model_id;
                });
            if (isolated_range == schedule.ranges + schedule.range_count ||
                isolated_plan == configuration.models.end() ||
                isolated_plan->uses_restricted_context ||
                isolated_range->begin_kernel !=
                    workers[isolated_worker]->model.executor->KernelCursor(
                        workers[isolated_worker]->request) ||
                isolated_range->end_kernel <=
                    isolated_range->begin_kernel ||
                isolated_range->end_kernel - isolated_range->begin_kernel >
                    options.be_only_squad_kernels ||
                (hybrid_isolation_batch &&
                 isolated_range->end_kernel >
                     workers[isolated_worker]->isolated_hybrid_target_end) ||
                (!hybrid_isolation_batch &&
                 (schedule.range_count != 1 ||
                  configuration.models.size() != 1 ||
                  configuration.kind != ExecutionKind::kNsp)) ||
                (hybrid_isolation_batch &&
                 (schedule.range_count < 2 ||
                  configuration.kind == ExecutionKind::kSemiSp))) {
              throw std::logic_error(
                  "isolated BE chunk was not selected as one bounded NSP range");
            }
          }
          batch_workers.clear();
          const std::uint64_t global_squad_id = next_global_squad_id++;
          std::size_t lease_count = 0;
          std::size_t nsp_plan_count = 0;
          std::size_t semi_plan_count = 0;
          std::uint32_t protected_be_active_sm = 0;
          early_suffix_submissions.clear();
          for (std::size_t plan_index = 0;
               plan_index < configuration.models.size(); ++plan_index) {
            const ModelExecutionPlan& plan = configuration.models[plan_index];
            const auto range = std::find_if(
                schedule.ranges, schedule.ranges + schedule.range_count,
                [&](const SquadKernelRange& item) {
                  return item.model_id == plan.model_id;
                });
            if (range == schedule.ranges + schedule.range_count) {
              throw std::logic_error(
                  "configuration plan does not match scheduled squad");
            }
            const std::size_t worker_index =
                schedule_to_worker[range->model_index];
            WorkerState& worker = *workers[worker_index];
            batch_workers.push_back(worker_index);
            if (IsAdaptivePolicy(options.execution_mode) &&
                options.hp_policy == HpPolicyMode::kBinding &&
                worker.model.role == "HP" &&
                plan.uses_restricted_context) {
              throw std::logic_error(
                  "adaptive context plan violated its binding role");
            }
            if (!plan.uses_restricted_context) {
              ++nsp_plan_count;
              continue;
            }
            ++semi_plan_count;
            const auto binding = std::find_if(
                worker.model.restricted_contexts.begin(),
                worker.model.restricted_contexts.end(),
                [&](const RestrictedContextBinding& item) {
                  return item.actual_sm == plan.restricted_actual_sm;
                });
            if (binding == worker.model.restricted_contexts.end()) {
              throw std::runtime_error(
                  "selected actual SM is absent from runtime context pool");
            }
            worker.lease_squad_id = global_squad_id;
            worker.lease_generation = global_squad_id;
            lease_records[lease_count++] =
                {static_cast<std::uint32_t>(worker_index),
                 worker.request.request_id, worker.request.generation,
                 global_squad_id, worker.lease_generation,
                 static_cast<std::uint32_t>(binding->restricted_index + 1U),
                 binding->actual_sm};
            if (!effective_hp(worker_index)) {
              protected_be_active_sm += binding->actual_sm;
            }
          }
          if (protected_adaptive &&
              protected_be_active_sm > protected_be_sm_budget) {
            throw std::logic_error(
                "protected BE plan exceeded its spatial budget");
          }
          if (protected_adaptive) {
            result.scheduler_audit.protected_be_peak_active_sm =
                std::max(result.scheduler_audit.protected_be_peak_active_sm,
                         protected_be_active_sm);
          }
          if (nsp_plan_count != configuration.nsp_model_count ||
              semi_plan_count != configuration.semi_sp_model_count ||
              lease_count != semi_plan_count ||
              (configuration.kind == ExecutionKind::kNsp &&
               semi_plan_count != 0) ||
              (configuration.kind == ExecutionKind::kSemiSp &&
               nsp_plan_count != 0) ||
              (configuration.kind == ExecutionKind::kMixed &&
               (nsp_plan_count == 0 || semi_plan_count == 0))) {
            throw std::logic_error(
                "configuration kind disagrees with per-model plans");
          }
          if (lease_count != 0 &&
              !lease_table.TryAcquireBatch(lease_records.data(),
                                           lease_count)) {
            throw std::runtime_error(
                "configuration exceeded global restricted SM budget");
          }
          if (lease_count != 0 &&
              restricted_gate_unrestricted_in_flight) {
            ++result.scheduler_audit
                  .restricted_batches_while_unrestricted_active;
            result.scheduler_audit
                .max_restricted_sm_during_unrestricted =
                std::max(
                    result.scheduler_audit
                        .max_restricted_sm_during_unrestricted,
                    lease_table.audit().active_sm);
          }
          std::uint64_t first_submit_ns = 0;
          std::uint64_t last_submit_ns = 0;
          for (std::size_t plan_index = 0;
               plan_index < configuration.models.size(); ++plan_index) {
            const ModelExecutionPlan& plan =
                configuration.models[plan_index];
            const auto selected = std::find_if(
                batch_workers.begin(), batch_workers.end(),
                [&](std::size_t worker_index) {
                  return workers[worker_index]->model.model_id ==
                         plan.model_id;
                });
            if (selected == batch_workers.end()) {
              throw std::logic_error(
                  "configuration plan lost its runtime worker binding");
            }
            WorkerState& worker = *workers[*selected];
            if (IsAdaptivePolicy(options.execution_mode)) {
              const ModelPredictionBreakdown& prediction =
                  configuration.prediction.per_model[plan_index];
              const auto predicted_range = std::find_if(
                  active_ranges.begin(), active_ranges.end(),
                  [&](const ActiveSquadRange& range) {
                    return range.model_id == plan.model_id;
                  });
              const bool forced_context_batch = std::any_of(
                  active_ranges.begin(), active_ranges.end(),
                  [](const ActiveSquadRange& range) {
                      return range.context_policy ==
                             ContextPolicy::kRestrictedOnly;
                    });
              const bool preserves_nsp_or_deadline =
                  prediction.selected_to_concurrent_nsp_ratio <=
                      options.max_per_model_nsp_slowdown * (1.0 + 1e-9) ||
                  (options.ddl_aware &&
                   predicted_range != active_ranges.end() &&
                   predicted_range->deadline_budget_us > 0.0 &&
                   prediction.predicted_completion_us <=
                       predicted_range->deadline_budget_us * (1.0 + 1e-9));
              if (prediction.model_id != plan.model_id ||
                  predicted_range == active_ranges.end() ||
                  (options.enforce_per_model_nsp_guard &&
                   !forced_context_batch &&
                   !preserves_nsp_or_deadline)) {
                ++result.scheduler_audit
                      .adaptive_pareto_guard_violations;
                throw std::logic_error(
                    "adaptive per-model Pareto guard was violated");
              }
              ModelRunRecord& model = result.models[*selected];
              ++model.adaptive_prediction_decisions;
              model.adaptive_predicted_selected_total_us +=
                  prediction.predicted_completion_us;
              model.adaptive_predicted_concurrent_nsp_total_us +=
                  prediction.concurrent_nsp_baseline_us;
              model.adaptive_predicted_isolated_nsp_total_us +=
                  prediction.isolated_nsp_us;
              model.adaptive_max_selected_to_concurrent_nsp_ratio =
                  std::max(
                      model.adaptive_max_selected_to_concurrent_nsp_ratio,
                      prediction.selected_to_concurrent_nsp_ratio);
              model.adaptive_max_selected_to_isolated_nsp_ratio =
                  std::max(
                      model.adaptive_max_selected_to_isolated_nsp_ratio,
                      prediction.selected_to_isolated_nsp_ratio);
              if (options.ddl_aware &&
                  prediction.selected_to_concurrent_nsp_ratio > 1.0 + 1e-9 &&
                  preserves_nsp_or_deadline) {
                ++result.scheduler_audit
                      .ddl_deadline_preserving_slowdown_plans;
              }
            }
            if (!plan.uses_restricted_context) {
              if (first_submit_ns == 0) first_submit_ns = NowNanoseconds();
              worker.nsp_squad = worker.model.executor->SubmitNspSquad(
                  worker.request,
                  {plan.begin_kernel, plan.end_kernel});
              last_submit_ns = NowNanoseconds();
              worker.adaptive_batch_member =
                  IsAdaptivePolicy(options.execution_mode);
              worker.adaptive_batch_id =
                  worker.adaptive_batch_member ? global_squad_id : 0;
              worker.adaptive_batch_hp = effective_hp(*selected);
              worker.phase = WorkerState::Phase::kNspInFlight;
              ++worker.request_nsp_squads;
              continue;
            }
            const auto binding = std::find_if(
                worker.model.restricted_contexts.begin(),
                worker.model.restricted_contexts.end(),
                [&](const RestrictedContextBinding& item) {
                  return item.actual_sm == plan.restricted_actual_sm;
                });
            if (binding == worker.model.restricted_contexts.end()) {
              throw std::logic_error(
                  "Semi-SP plan lost its restricted context binding");
            }
            if (first_submit_ns == 0) first_submit_ns = NowNanoseconds();
            worker.squad = worker.model.executor->SubmitRestrictedSegment(
                worker.request,
                {plan.begin_kernel, plan.split_kernel, plan.end_kernel,
                 binding->restricted_index});
            last_submit_ns = NowNanoseconds();
            worker.unrestricted_kernel_cursor = plan.split_kernel;
            worker.adaptive_batch_member =
                IsAdaptivePolicy(options.execution_mode);
            worker.adaptive_batch_id =
                worker.adaptive_batch_member ? global_squad_id : 0;
            worker.adaptive_batch_hp = effective_hp(*selected);
            double suffix_profiled_us = 0.0;
            std::uint32_t early_suffix_kernels = 0;
            if (options.execution_mode == BenchmarkExecutionMode::kAdaptive &&
                options.prequeue_adaptive_suffix) {
              early_suffix_kernels = plan.end_kernel - plan.split_kernel;
              for (std::uint32_t kernel = plan.split_kernel;
                   kernel < plan.end_kernel; ++kernel) {
                suffix_profiled_us += worker.unrestricted_duration_us[kernel];
              }
              early_suffix_submissions.push_back(
                  {*selected, early_suffix_kernels, suffix_profiled_us});
            }
            worker.phase = WorkerState::Phase::kRestrictedInFlight;
            if (options.execution_mode !=
                BenchmarkExecutionMode::kAdaptiveNoSwitch) {
              ++worker.request_forced_switch_squads;
            }
            ++worker.request_semi_sp_squads;
            const std::size_t pool_index = static_cast<std::size_t>(
                binding - worker.model.restricted_contexts.begin());
            ++result.models[*selected]
                  .restricted_sm_selection_counts[pool_index];
          }
          // All R prefixes are now submitted.  Queue each U suffix behind
          // its Context-local boundary event before returning to polling.
          for (const EarlySuffixSubmission& submission :
               early_suffix_submissions) {
            WorkerState& worker = *workers[submission.worker_index];
            if (first_submit_ns == 0) first_submit_ns = NowNanoseconds();
            submit_unrestricted_chunk(submission.worker_index,
                                       submission.kernels,
                                       submission.profiled_us, true);
            last_submit_ns = NowNanoseconds();
            if (IsAdaptivePolicy(options.execution_mode) &&
                !worker.unrestricted_chunk_completes_squad) {
              throw std::logic_error(
                  "adaptive Semi-SP did not pre-submit its complete U suffix");
            }
          }
          if (options.reconfiguration_trace) {
            if (first_submit_ns == 0 || last_submit_ns < first_submit_ns) {
              throw std::logic_error(
                  "reconfiguration trace observed no kernel submission");
            }
            std::vector<std::string> signature_parts;
            signature_parts.reserve(configuration.models.size());
            for (const ModelExecutionPlan& plan : configuration.models) {
              const auto selected = std::find_if(
                  batch_workers.begin(), batch_workers.end(),
                  [&](std::size_t worker_index) {
                    return workers[worker_index]->model.model_id ==
                           plan.model_id;
                  });
              if (selected == batch_workers.end()) {
                throw std::logic_error(
                    "reconfiguration trace lost its runtime worker binding");
              }
              std::string part = plan.model_id;
              part += effective_hp(*selected) ? ":HP:" : ":BE:";
              part += plan.uses_restricted_context
                          ? "R" + std::to_string(plan.restricted_actual_sm)
                          : "U";
              signature_parts.push_back(std::move(part));
            }
            std::sort(signature_parts.begin(), signature_parts.end());
            std::string selected_signature;
            for (std::size_t index = 0; index < signature_parts.size();
                 ++index) {
              if (index != 0) selected_signature.push_back(';');
              selected_signature += signature_parts[index];
            }
            const bool changed = !prior_configuration_signature.empty() &&
                                 selected_signature !=
                                     prior_configuration_signature;
            result.reconfiguration_trace.push_back(
                {global_squad_id, decision_begin, decision_end,
                 first_submit_ns, last_submit_ns, changed,
                 prior_configuration_signature, selected_signature});
            prior_configuration_signature = std::move(selected_signature);
          }
          consecutive_hp_squads = schedule.next_hp_streak;
          const bool scheduled_has_hp = std::any_of(
              batch_workers.begin(), batch_workers.end(),
              [&](std::size_t index) {
                return workers[index]->adaptive_batch_hp;
              });
          if (options.hp_policy == HpPolicyMode::kAuto && scheduled_has_hp) {
            ++auto_hp_hold_squads;
            ++result.scheduler_audit.auto_hp_decisions;
            ++result.models[auto_hp_worker].auto_hp_squads;
            if (options.ddl_aware) {
              ++result.scheduler_audit.ddl_aware_decisions;
              if (auto_hp_selected_slack_us < 0.0) {
                ++result.scheduler_audit.ddl_negative_slack_decisions;
              }
            }
          }
          ++result.scheduler_audit.global_squad_count;
          result.scheduler_audit.nsp_squads += nsp_plan_count;
          if (options.execution_mode !=
              BenchmarkExecutionMode::kAdaptiveNoSwitch) {
            result.scheduler_audit.forced_switch_squads += semi_plan_count;
          }
          result.scheduler_audit.semi_sp_squads += semi_plan_count;
          if (options.ddl_aware) {
            result.scheduler_audit.ddl_context_switch_model_plans +=
                semi_plan_count;
          }
          result.scheduler_audit.scheduled_ranges += schedule.range_count;
          result.scheduler_audit.scheduled_kernels +=
              schedule.total_kernels;
          result.scheduler_audit.predicted_completion_total_us +=
              configuration.prediction.predicted_completion_us;
          result.scheduler_audit.predicted_completion_max_us = std::max(
              result.scheduler_audit.predicted_completion_max_us,
              configuration.prediction.predicted_completion_us);
          if (IsAdaptivePolicy(options.execution_mode)) {
            active_batch_workers = batch_workers;
            active_batch_has_hp = scheduled_has_hp;
            active_adaptive_batch_id = global_squad_id;
            active_batch_remaining = options.whole_request_boundary
                                         ? active_batch_workers.size()
                                         : active_batch_has_hp
                                         ? static_cast<std::size_t>(
                                               std::count_if(
                                                   batch_workers.begin(),
                                                   batch_workers.end(),
                                                   [&](std::size_t index) {
                                                     return workers[index]
                                                                ->adaptive_batch_hp;
                                                   }))
                                         : active_batch_workers.size();
            if (active_batch_remaining == 0) {
              throw std::logic_error(
                  "adaptive batch has no completion-gating member");
            }
            ++result.scheduler_audit.adaptive_batches_started;
            if (configuration.kind == ExecutionKind::kNsp) {
              ++result.scheduler_audit.adaptive_nsp_batches;
              result.scheduler_audit.adaptive_nsp_only_model_plans +=
                  nsp_plan_count;
            } else if (configuration.kind == ExecutionKind::kSemiSp) {
              ++result.scheduler_audit.adaptive_semi_sp_batches;
              result.scheduler_audit.adaptive_semi_only_model_plans +=
                  semi_plan_count;
            } else {
              ++result.scheduler_audit.adaptive_mixed_batches;
              result.scheduler_audit.adaptive_mixed_nsp_model_plans +=
                  nsp_plan_count;
              result.scheduler_audit.adaptive_mixed_semi_sp_model_plans +=
                  semi_plan_count;
            }
            result.scheduler_audit.adaptive_nsp_model_plans +=
                nsp_plan_count;
            result.scheduler_audit.adaptive_semi_sp_model_plans +=
                semi_plan_count;
            result.scheduler_audit
                .adaptive_max_selected_to_concurrent_nsp_ratio =
                std::max(
                    result.scheduler_audit
                        .adaptive_max_selected_to_concurrent_nsp_ratio,
                    configuration.max_selected_to_concurrent_nsp_ratio);
            result.scheduler_audit
                .adaptive_max_selected_to_isolated_nsp_ratio =
                std::max(
                    result.scheduler_audit
                        .adaptive_max_selected_to_isolated_nsp_ratio,
                    configuration.max_selected_to_isolated_nsp_ratio);
            result.scheduler_audit.max_adaptive_batch_ranges = std::max(
                result.scheduler_audit.max_adaptive_batch_ranges,
                static_cast<std::uint32_t>(active_batch_workers.size()));
            if (isolate_batch) {
              ++result.scheduler_audit.isolated_nsp_batches;
              ++result.scheduler_audit.isolated_nsp_ranges;
              WorkerState& isolated_state = *workers[isolated_worker];
              ModelRunRecord& isolated_model = result.models[isolated_worker];
              ++isolated_model.isolated_nsp_batches;
              ++isolated_model.isolated_nsp_ranges;
              if (!isolated_state.request_isolated_counted) {
                isolated_state.request_isolated_counted = true;
                ++result.scheduler_audit.isolated_nsp_requests;
                ++isolated_model.isolated_nsp_requests;
              }
              isolated_state.active_isolated_hybrid =
                  hybrid_isolation_batch;
              isolated_cursor = (isolated_worker + 1U) % workers.size();
            }
          }
          progressed = true;
        }
      }

      if (!runtime_failed.load() &&
          options.execution_mode == BenchmarkExecutionMode::kSwitch) {
        const bool unrestricted_in_flight = std::any_of(
            workers.begin(), workers.end(), [](const auto& worker) {
              return worker->phase ==
                     WorkerState::Phase::kUnrestrictedInFlight;
            });
        if (!unrestricted_in_flight) {
          std::size_t selected = workers.size();
          const bool force_be_now =
              force_be_unrestricted && lease_table.active_count() == 0;
          if (!force_be_now && lease_table.active_count() == 0) {
            for (std::size_t offset = 0; offset < workers.size(); ++offset) {
              const std::size_t index =
                  (unrestricted_cursor + offset) % workers.size();
              const WorkerState& worker = *workers[index];
              if (worker.model.role == "HP" &&
                  worker.phase == WorkerState::Phase::kUnrestrictedReady) {
                selected = index;
                break;
              }
            }
          }
          const bool hp_active = std::any_of(
              workers.begin(), workers.end(), [](const auto& worker) {
                return worker->model.role == "HP" &&
                       worker->phase != WorkerState::Phase::kIdle &&
                       worker->phase != WorkerState::Phase::kFailedTerminal;
              });
          if (selected == workers.size() && (force_be_now || !hp_active)) {
            for (std::size_t offset = 0; offset < workers.size(); ++offset) {
              const std::size_t index =
                  (unrestricted_cursor + offset) % workers.size();
              const WorkerState& worker = *workers[index];
              if (worker.model.role != "HP" &&
                  worker.phase == WorkerState::Phase::kUnrestrictedReady) {
                selected = index;
                break;
              }
            }
          }
          if (selected != workers.size()) {
            WorkerState& worker = *workers[selected];
            const std::uint32_t quantum_us =
                worker.model.role == "HP"
                    ? options.hp_unrestricted_quantum_us
                    : options.be_unrestricted_quantum_us;
            const UnrestrictedChunkPlan chunk = PlanUnrestrictedChunk(
                worker, quantum_us);
            if (chunk.kernels == 0 || worker.unrestricted_ready_ns == 0) {
              throw std::logic_error(
                  "unrestricted chunk lacks a valid ready boundary");
            }
            const std::uint64_t submit_ns = NowNanoseconds();
            if (submit_ns < worker.unrestricted_ready_ns) {
              throw std::logic_error(
                  "unrestricted ready timestamp is in the future");
            }
            worker.request_unrestricted_schedule_wait_us +=
                static_cast<double>(submit_ns - worker.unrestricted_ready_ns) /
                1000.0;
            worker.unrestricted_ready_ns = 0;
            worker.unrestricted_chunk_kernels = chunk.kernels;
            worker.unrestricted_chunk_completes_squad =
                worker.model.executor->SubmitUnrestrictedChunk(
                    worker.squad,
                    worker.unrestricted_chunk_kernels);
            if (worker.unrestricted_chunk_completes_squad !=
                (worker.unrestricted_kernel_cursor +
                     worker.unrestricted_chunk_kernels ==
                 worker.squad.plan.end_kernel)) {
              throw std::logic_error(
                  "executor returned an invalid unrestricted chunk boundary");
            }
            ++worker.request_unrestricted_chunks;
            ++result.scheduler_audit.unrestricted_chunks;
            result.scheduler_audit.max_profiled_unrestricted_chunk_us =
                std::max(
                    result.scheduler_audit.max_profiled_unrestricted_chunk_us,
                    chunk.profiled_us);
            if (worker.model.role == "HP") {
              ++result.scheduler_audit.hp_unrestricted_chunks;
              ++consecutive_hp_unrestricted_chunks;
              result.scheduler_audit.max_consecutive_hp_unrestricted_chunks =
                  std::max(
                      result.scheduler_audit
                          .max_consecutive_hp_unrestricted_chunks,
                      consecutive_hp_unrestricted_chunks);
            } else {
              ++result.scheduler_audit.be_unrestricted_chunks;
              if (force_be_now) {
                ++result.scheduler_audit.forced_be_progress_chunks;
                if (hp_active) {
                  ++result.scheduler_audit
                        .forced_be_progress_while_hp_active;
                }
              }
              consecutive_hp_unrestricted_chunks = 0;
            }
            if (lease_table.active_count() != 0) {
              ++result.scheduler_audit
                    .unrestricted_chunks_while_restricted_active;
              result.scheduler_audit
                  .max_restricted_sm_during_unrestricted =
                  std::max(
                      result.scheduler_audit
                          .max_restricted_sm_during_unrestricted,
                      lease_table.audit().active_sm);
            }
            worker.phase = WorkerState::Phase::kUnrestrictedInFlight;
            unrestricted_cursor = (selected + 1) % workers.size();
            progressed = true;
          }
        }
      }
    } catch (const std::exception& error) {
      poison_run(error.what());
      progressed = true;
    } catch (...) {
      poison_run("native executor raised a nonstandard exception");
      progressed = true;
    }

    if (runtime_failed.load()) {
      for (auto& worker : workers) {
        std::lock_guard<std::mutex> lock(worker->mutex);
        while (worker->queue_head < worker->queue.size()) {
          fail_record(&result.requests[worker->queue[worker->queue_head++]],
                      result.failure);
        }
      }
    }
    if (!progressed) {
      std::unique_lock<std::mutex> lock(wake_mutex);
      // R->U handoffs are already queued through CUDA events.  This bounded
      // sleep only polls completions and cannot delay suffix submission.
      wake_condition.wait_for(lock, std::chrono::microseconds(10));
    }
  }

  if (!runtime_failed.load()) {
    if (result.scheduler_audit.adaptive_batches_started !=
        result.scheduler_audit.adaptive_batches_completed) {
      throw std::logic_error("adaptive global squad barrier is not quiescent");
    }
    lease_table.RequireQuiescent();
    result.scheduler_audit.leases = lease_table.audit();
    for (std::size_t index = 0; index < workers.size(); ++index) {
      try {
        const LaunchOverheadCanary canary =
            workers[index]->model.executor->ReadLaunchOverheadCanary();
        ValidateLaunchCanary(canary);
        const LaunchOverheadCanary& warmup = warmup_launch_canaries[index];
        if (canary.launch_overhead_us != warmup.launch_overhead_us ||
            canary.source != warmup.source ||
            canary.warmup_sample_count != warmup.warmup_sample_count ||
            canary.measurement_sample_count != 0 ||
            (requests_per_client[index] != 0 &&
             canary.measurement_launch_count == 0)) {
          throw std::logic_error(
              "launch-overhead canary changed or sampled during measurement");
        }
        result.models[index].launch_overhead_canary = canary;
        result.launch_overhead_calibration.measurement_sample_count +=
            canary.measurement_sample_count;
        result.launch_overhead_calibration.measurement_launch_count +=
            canary.measurement_launch_count;
        result.models[index].output_valid_after =
            workers[index]->model.executor->ValidateOutput();
        if (!result.models[index].output_valid_after) {
          result.models[index].output_validation_error =
              "post-measurement output did not match the artifact reference";
        }
      } catch (const std::exception& error) {
        result.models[index].output_validation_error = error.what();
        result.run_failed = true;
        result.failure = error.what();
      } catch (...) {
        result.models[index].output_validation_error =
            "post-measurement validation raised a nonstandard exception";
        result.run_failed = true;
        result.failure = result.models[index].output_validation_error;
      }
    }
  }

  producer_guard.Join();
  if (producer_error) std::rethrow_exception(producer_error);

  std::size_t timed_out_requests = 0;
  for (RequestRecord& record : result.requests) {
    if (record.status.empty()) {
      throw std::logic_error("benchmark did not reconcile every offered request");
    }
    if (record.ddl_us > 0.0 && record.complete_ns >= record.scheduled_ns) {
      const double e2e_us =
          static_cast<double>(record.complete_ns - record.scheduled_ns) /
          1000.0;
      record.completion_slack_us = record.ddl_us - e2e_us;
      record.within_ddl =
          record.status == "completed" && record.completion_slack_us >= 0.0;
    }
    if (record.status == "timed_out") ++timed_out_requests;
  }
  if (timed_out_requests != 0 && !result.run_failed) {
    result.run_failed = true;
    result.failure = std::to_string(timed_out_requests) +
                     " request(s) exceeded the drain deadline";
  }
  return result;
}

std::string RequestCsv(const BenchmarkResult& result) {
  std::ostringstream output;
  output << "request_id,client,model,role,scheduled_ns,submit_ns,start_ns,complete_ns,"
            "admission_delay_ms,queue_wait_ms,service_ms,execution_ms,e2e_ms,status,warmup,split_kernel,"
            "forced_switch_squads,unrestricted_chunks,native_service_ms,"
            "restricted_gpu_ms,unrestricted_gpu_ms,boundary_submit_gap_us,"
            "restricted_boundary_to_unrestricted_submit_gap_us,"
            "host_handoff_api_wall_us,"
            "boundary_submit_gap_us_deprecated_source,"
            "unrestricted_schedule_wait_us,nsp_squads,semi_sp_squads,"
            "ddl_ms,completion_slack_ms,within_ddl,error\n";
  output << std::fixed << std::setprecision(6);
  for (const RequestRecord& row : result.requests) {
    output << CsvField(row.request_id) << ',' << row.client_id << ','
           << CsvField(row.model_id) << ',' << CsvField(row.role) << ','
           << row.scheduled_ns << ',' << row.submit_ns << ',';
    if (row.start_ns != 0) output << row.start_ns;
    output << ',';
    if (row.complete_ns != 0) output << row.complete_ns;
    output << ',' << static_cast<double>(row.submit_ns - row.scheduled_ns) / 1.0e6 << ',';
    if (row.start_ns != 0) {
      output << static_cast<double>(row.start_ns - row.scheduled_ns) / 1.0e6;
    }
    output << ',';
    if (row.start_ns != 0 && row.complete_ns != 0) {
      output << static_cast<double>(row.complete_ns - row.start_ns) / 1.0e6;
    }
    output << ',';
    if (row.start_ns != 0 && row.complete_ns != 0) {
      output << static_cast<double>(row.complete_ns - row.start_ns) / 1.0e6;
    }
    output << ',';
    if (row.status == "completed") {
      output << static_cast<double>(row.complete_ns - row.scheduled_ns) / 1.0e6;
    }
    output << ',' << row.status << ",False,dynamic,"
           << row.forced_switch_squads << ',' << row.unrestricted_chunks << ','
           << row.native_service_us / 1000.0 << ','
           << row.restricted_gpu_us / 1000.0 << ','
           << row.unrestricted_gpu_us / 1000.0 << ','
           << row.restricted_boundary_to_unrestricted_submit_gap_us << ','
           << row.restricted_boundary_to_unrestricted_submit_gap_us << ','
           << row.host_handoff_api_wall_us << ','
           << "restricted_boundary_to_unrestricted_submit_gap_us" << ','
           << row.unrestricted_schedule_wait_us << ',' << row.nsp_squads << ','
           << row.semi_sp_squads << ',';
    if (row.ddl_us > 0.0) {
      output << row.ddl_us / 1000.0 << ','
             << row.completion_slack_us / 1000.0 << ','
             << (row.within_ddl ? "true" : "false");
    } else {
      output << ",,";
    }
    output << ',' << CsvField(row.error) << '\n';
  }
  return output.str();
}

std::string ReconfigurationTraceCsv(const BenchmarkResult& result) {
  std::ostringstream output;
  output << "global_squad_id,decision_begin_ns,decision_end_ns,first_submit_ns,"
            "last_submit_ns,decision_us,dispatch_us,submission_span_us,changed,"
            "prior_signature,selected_signature\n";
  output << std::fixed << std::setprecision(6);
  for (const ReconfigurationTraceRecord& row :
       result.reconfiguration_trace) {
    if (row.decision_end_ns < row.decision_begin_ns ||
        row.first_submit_ns < row.decision_end_ns ||
        row.last_submit_ns < row.first_submit_ns) {
      throw std::logic_error(
          "reconfiguration trace timestamps are not monotonic");
    }
    output << row.global_squad_id << ',' << row.decision_begin_ns << ','
           << row.decision_end_ns << ',' << row.first_submit_ns << ','
           << row.last_submit_ns << ','
           << static_cast<double>(row.decision_end_ns -
                                  row.decision_begin_ns) /
                  1000.0
           << ','
           << static_cast<double>(row.first_submit_ns -
                                  row.decision_end_ns) /
                  1000.0
           << ','
           << static_cast<double>(row.last_submit_ns -
                                  row.first_submit_ns) /
                  1000.0
           << ',' << (row.changed ? "true" : "false") << ','
           << CsvField(row.prior_signature) << ','
           << CsvField(row.selected_signature) << '\n';
  }
  return output.str();
}

void WriteAdaptiveCandidateAudit(std::ostringstream& output,
                                 const AdaptiveCandidateRunAudit& audit,
                                 bool allow_forced_slowdown) {
  const std::uint64_t reason_count =
      audit.restricted_selected + audit.nsp_no_switchable_range +
      audit.nsp_no_valid_restricted_candidate +
      audit.nsp_all_restricted_pareto_rejected +
      audit.nsp_predicted_not_slower;
  std::uint64_t histogram_count = 0;
  for (const auto& [width, count] : audit.batch_width_histogram) {
    if (width == 0) {
      throw std::logic_error("adaptive batch-width histogram contains zero");
    }
    histogram_count += count;
  }
  if (audit.schema_version != 1 ||
      audit.lower_bound_pruned_restricted_candidates >
          audit.budget_valid_restricted_attempts ||
      audit.successful_restricted_predictions >
          audit.budget_valid_restricted_attempts -
              audit.lower_bound_pruned_restricted_candidates ||
      audit.successful_restricted_predictions !=
          audit.pareto_rejected_restricted_candidates +
              audit.admitted_restricted_candidates ||
      (audit.admitted_restricted_candidates == 0
           ? audit.best_admitted_restricted_to_nsp_ratio != 0.0
           : (!std::isfinite(audit.best_admitted_restricted_to_nsp_ratio) ||
              audit.best_admitted_restricted_to_nsp_ratio <= 0.0 ||
              (!allow_forced_slowdown &&
               audit.best_admitted_restricted_to_nsp_ratio > 1.0 + 1e-9)))) {
    throw std::logic_error(
        "adaptive candidate search-count audit is inconsistent");
  }
  if (reason_count != audit.cache_hits + audit.cache_misses) {
    throw std::logic_error(
        "adaptive candidate reason count " + std::to_string(reason_count) +
        " differs from cache decisions " +
        std::to_string(audit.cache_hits + audit.cache_misses) + " [" +
        std::to_string(audit.restricted_selected) + "," +
        std::to_string(audit.nsp_no_switchable_range) + "," +
        std::to_string(audit.nsp_no_valid_restricted_candidate) + "," +
        std::to_string(audit.nsp_all_restricted_pareto_rejected) + "," +
        std::to_string(audit.nsp_predicted_not_slower) + "]");
  }
  if (reason_count != 0 && audit.cache_misses == 0) {
    throw std::logic_error("adaptive candidate audit has no cold decision");
  }
  if (((audit.restricted_selected != 0 ||
        audit.nsp_predicted_not_slower != 0) !=
       (audit.admitted_restricted_candidates != 0))) {
    throw std::logic_error(
        "adaptive candidate reason disagrees with admitted candidates");
  }
  if (audit.nsp_all_restricted_pareto_rejected != 0 &&
      audit.pareto_rejected_restricted_candidates == 0) {
    throw std::logic_error(
        "adaptive Pareto-rejected reason has no rejected candidate");
  }
  if (histogram_count != reason_count ||
      audit.decision_time_us.size() != reason_count ||
      std::any_of(audit.decision_time_us.begin(), audit.decision_time_us.end(),
                  [](double value) {
                    return !std::isfinite(value) || value < 0.0;
                  })) {
    throw std::logic_error(
        "adaptive candidate sample-count audit is inconsistent");
  }

  output << "{\"schema_version\":" << audit.schema_version
         << ",\"cache_hits\":" << audit.cache_hits
         << ",\"cache_misses\":" << audit.cache_misses
         << ",\"budget_valid_restricted_attempts\":"
         << audit.budget_valid_restricted_attempts
         << ",\"lower_bound_pruned_restricted_candidates\":"
         << audit.lower_bound_pruned_restricted_candidates
         << ",\"successful_restricted_predictions\":"
         << audit.successful_restricted_predictions
         << ",\"pareto_rejected_restricted_candidates\":"
         << audit.pareto_rejected_restricted_candidates
         << ",\"admitted_restricted_candidates\":"
         << audit.admitted_restricted_candidates
         << ",\"best_admitted_restricted_to_nsp_ratio\":"
         << audit.best_admitted_restricted_to_nsp_ratio
         << ",\"selection_reason_counts\":{\"restricted_selected\":"
         << audit.restricted_selected
         << ",\"nsp_no_switchable_range\":"
         << audit.nsp_no_switchable_range
         << ",\"nsp_no_valid_restricted_candidate\":"
         << audit.nsp_no_valid_restricted_candidate
         << ",\"nsp_all_restricted_pareto_rejected\":"
         << audit.nsp_all_restricted_pareto_rejected
         << ",\"nsp_predicted_not_slower\":"
         << audit.nsp_predicted_not_slower
         << "},\"batch_width_histogram\":{";
  bool first = true;
  for (const auto& [width, count] : audit.batch_width_histogram) {
    if (!first) output << ',';
    first = false;
    output << JsonString(std::to_string(width)) << ':' << count;
  }
  output << "},\"decision_time_us\":{\"samples\":"
         << audit.decision_time_us.size() << ",\"p50\":";
  if (audit.decision_time_us.empty()) {
    output << "null,\"p95\":null,\"p99\":null,\"max\":null}}";
    return;
  }
  output << Percentile(audit.decision_time_us, 0.50)
         << ",\"p95\":" << Percentile(audit.decision_time_us, 0.95)
         << ",\"p99\":" << Percentile(audit.decision_time_us, 0.99)
         << ",\"max\":"
         << *std::max_element(audit.decision_time_us.begin(),
                              audit.decision_time_us.end())
         << "}}";
}

void ValidateAdaptiveSchedulerAudit(const BenchmarkResult& result) {
  if (!IsAdaptivePolicy(result.options.execution_mode) || result.run_failed) {
    return;
  }
  const SchedulerRunAudit& audit = result.scheduler_audit;
  const std::uint64_t restricted_batches =
      audit.adaptive_semi_sp_batches + audit.adaptive_mixed_batches;
  const std::uint64_t batch_count =
      audit.adaptive_nsp_batches + restricted_batches;
  const std::uint64_t nsp_plans =
      audit.adaptive_nsp_only_model_plans +
      audit.adaptive_mixed_nsp_model_plans;
  const std::uint64_t semi_plans =
      audit.adaptive_semi_only_model_plans +
      audit.adaptive_mixed_semi_sp_model_plans;
  std::uint64_t histogram_count = 0;
  std::uint64_t histogram_ranges = 0;
  for (const auto& [width, count] :
       audit.adaptive_candidate_audit.batch_width_histogram) {
    histogram_count += count;
    histogram_ranges += static_cast<std::uint64_t>(width) * count;
  }
  const bool switch_enabled =
      result.options.execution_mode == BenchmarkExecutionMode::kAdaptive;
  const bool has_forced_restricted_context = std::any_of(
      result.models.begin(), result.models.end(),
      [](const ModelRunRecord& model) {
        return model.context_policy == ContextPolicy::kRestrictedOnly;
      });
  std::uint64_t model_isolated_batches = 0;
  std::uint64_t model_isolated_ranges = 0;
  std::uint64_t model_isolated_requests = 0;
  std::uint64_t model_be_completion_reservations = 0;
  std::uint64_t model_auto_hp_squads = 0;
  for (const ModelRunRecord& model : result.models) {
    if ((!model.isolated_nsp &&
         (model.isolated_nsp_batches != 0 ||
          model.isolated_nsp_ranges != 0 ||
          model.isolated_nsp_requests != 0)) ||
        (model.be_completion_reservation_batches != 0 &&
         (model.role != "BE" || model.isolated_nsp)) ||
        model.isolated_nsp_batches != model.isolated_nsp_ranges ||
        model.isolated_nsp_requests > model.isolated_nsp_ranges ||
        (model.isolated_nsp &&
         (model.nsp_squads != model.isolated_nsp_ranges ||
          model.semi_sp_squads != 0 || model.forced_switch_squads != 0))) {
      throw std::logic_error("isolated NSP model audit is inconsistent");
    }
    model_isolated_batches += model.isolated_nsp_batches;
    model_isolated_ranges += model.isolated_nsp_ranges;
    model_isolated_requests += model.isolated_nsp_requests;
    model_be_completion_reservations +=
        model.be_completion_reservation_batches;
    model_auto_hp_squads += model.auto_hp_squads;
  }
  const bool auto_hp_audit_invalid =
      result.options.hp_policy == HpPolicyMode::kAuto
          ? (audit.auto_hp_decisions != model_auto_hp_squads ||
             audit.auto_hp_decisions > audit.global_squad_count ||
             audit.auto_hp_switches > audit.auto_hp_decisions)
          : (audit.auto_hp_decisions != 0 || audit.auto_hp_switches != 0 ||
             model_auto_hp_squads != 0);
  const bool ddl_audit_invalid =
      result.options.ddl_aware
          ? (audit.ddl_aware_decisions != audit.auto_hp_decisions ||
             audit.ddl_negative_slack_decisions >
                 audit.ddl_aware_decisions ||
             audit.ddl_context_objective_decisions !=
                 audit.configuration_decisions ||
             audit.ddl_time_sliced_batches > audit.configuration_decisions ||
             audit.ddl_context_switch_model_plans != semi_plans ||
             audit.ddl_deadline_preserving_slowdown_plans >
                 audit.scheduled_ranges ||
             audit.ddl_predicted_miss_avoiding_decisions >
                 audit.configuration_decisions ||
             audit.ddl_interference_isolation_batches >
                 audit.configuration_decisions)
          : (audit.ddl_aware_decisions != 0 ||
             audit.ddl_negative_slack_decisions != 0 ||
             audit.ddl_time_sliced_batches != 0 ||
             audit.ddl_context_objective_decisions != 0 ||
             audit.ddl_context_switch_model_plans != 0 ||
             audit.ddl_deadline_preserving_slowdown_plans != 0 ||
             audit.ddl_predicted_miss_avoiding_decisions != 0 ||
             audit.ddl_interference_isolation_batches != 0);
  if (audit.configuration_decisions == 0 ||
      batch_count != audit.configuration_decisions ||
      audit.adaptive_batches_started != audit.configuration_decisions ||
      audit.adaptive_batches_completed != audit.configuration_decisions ||
      audit.global_squad_count != audit.configuration_decisions ||
      audit.adaptive_nsp_only_model_plans < audit.adaptive_nsp_batches ||
      audit.adaptive_semi_only_model_plans <
          audit.adaptive_semi_sp_batches ||
      audit.adaptive_mixed_nsp_model_plans < audit.adaptive_mixed_batches ||
      audit.adaptive_mixed_semi_sp_model_plans <
          audit.adaptive_mixed_batches ||
      nsp_plans != audit.adaptive_nsp_model_plans ||
      semi_plans != audit.adaptive_semi_sp_model_plans ||
      nsp_plans + semi_plans != audit.scheduled_ranges ||
      audit.nsp_squads != nsp_plans || audit.semi_sp_squads != semi_plans ||
      audit.leases.acquired_batches != restricted_batches ||
      audit.leases.rejected_budget_batches != 0 ||
      audit.leases.peak_active_sm > result.options.restricted_sm_budget ||
      audit.protected_be_peak_active_sm > audit.protected_be_sm_budget ||
      audit.adaptive_pareto_guard_violations != 0 ||
      audit.isolated_nsp_batches != audit.isolated_nsp_ranges ||
      audit.isolated_nsp_requests > audit.isolated_nsp_ranges ||
      audit.isolated_nsp_batches != model_isolated_batches ||
      audit.isolated_nsp_ranges != model_isolated_ranges ||
      audit.isolated_nsp_requests != model_isolated_requests ||
      audit.be_completion_reservation_batches !=
          model_be_completion_reservations ||
      audit.be_completion_reservation_batches > audit.global_squad_count ||
      (!result.options.prefer_be_completion && !result.options.ddl_aware &&
       audit.be_completion_reservation_batches != 0) ||
      audit.isolated_nsp_batches >
          audit.adaptive_nsp_batches + audit.adaptive_mixed_batches ||
      audit.isolated_nsp_ranges > audit.adaptive_nsp_model_plans ||
      audit.adaptive_max_selected_to_concurrent_nsp_ratio <= 0.0 ||
      (result.options.enforce_per_model_nsp_guard &&
       !has_forced_restricted_context && !result.options.ddl_aware &&
       audit.adaptive_max_selected_to_concurrent_nsp_ratio >
           result.options.max_per_model_nsp_slowdown * (1.0 + 1e-9)) ||
      audit.forced_switch_squads != (switch_enabled ? semi_plans : 0) ||
      histogram_count != audit.configuration_decisions ||
      histogram_ranges != audit.scheduled_ranges || auto_hp_audit_invalid ||
      ddl_audit_invalid) {
    throw std::logic_error("adaptive scheduler run audit is inconsistent");
  }
}

void ValidateLaunchOverheadCalibration(const BenchmarkResult& result) {
  const LaunchOverheadCalibration& calibration =
      result.launch_overhead_calibration;
  const bool runtime_calibrated = calibration.runtime_calibrated;
  const char* expected_source = runtime_calibrated
                                    ? kLaunchOverheadSource
                                    : kFixedLaunchOverheadSource;
  const char* expected_contract = runtime_calibrated
                                      ? kLaunchOverheadSampleContract
                                      : kFixedLaunchOverheadSampleContract;
  if (!std::isfinite(calibration.launch_overhead_us) ||
      calibration.launch_overhead_us <= 0.0 ||
      !std::isfinite(calibration.observed_warmup_median_us) ||
      calibration.observed_warmup_median_us <= 0.0 ||
      calibration.source != expected_source ||
      calibration.sample_contract != expected_contract ||
      calibration.runtime_calibrated !=
          result.options.auto_calibrate_launch_overhead ||
      calibration.model_count != result.models.size() ||
      calibration.warmup_sample_count == 0 ||
      calibration.measurement_sample_count != 0) {
    throw std::logic_error("launch-overhead calibration contract is invalid");
  }

  std::uint64_t warmup_samples = 0;
  std::uint64_t measurement_samples = 0;
  std::uint64_t measurement_launches = 0;
  std::vector<double> model_medians;
  model_medians.reserve(result.models.size());
  for (const ModelRunRecord& model : result.models) {
    ValidateLaunchCanary(model.launch_overhead_canary);
    warmup_samples += model.launch_overhead_canary.warmup_sample_count;
    measurement_samples +=
        model.launch_overhead_canary.measurement_sample_count;
    measurement_launches +=
        model.launch_overhead_canary.measurement_launch_count;
    model_medians.push_back(model.launch_overhead_canary.launch_overhead_us);
  }
  const double expected = Median(std::move(model_medians));
  const double tolerance =
      1e-12 * std::max(1.0, std::abs(calibration.launch_overhead_us));
  if (warmup_samples != calibration.warmup_sample_count ||
      measurement_samples != calibration.measurement_sample_count ||
      measurement_launches != calibration.measurement_launch_count ||
      std::abs(expected - calibration.observed_warmup_median_us) > tolerance ||
      (runtime_calibrated &&
       std::abs(expected - calibration.launch_overhead_us) > tolerance) ||
      (!runtime_calibrated &&
       std::abs(calibration.launch_overhead_us -
                result.options.launch_overhead_us) > tolerance) ||
      (!result.run_failed && measurement_launches == 0)) {
    throw std::logic_error("launch-overhead calibration counts are inconsistent");
  }
}

void ValidateContextHandoffCalibration(const BenchmarkResult& result) {
  const ContextHandoffCalibration& calibration =
      result.context_handoff_calibration;
  const double tolerance =
      1e-12 * std::max(1.0, std::abs(calibration.overhead_us));
  if (!std::isfinite(calibration.overhead_us) ||
      calibration.overhead_us < 0.0 || calibration.source.empty() ||
      std::abs(calibration.overhead_us -
               result.options.context_handoff_overhead_us) > tolerance ||
      calibration.source != result.options.context_handoff_overhead_source) {
    throw std::logic_error("context handoff calibration contract is invalid");
  }
  if (!calibration.runtime_calibrated) {
    const bool timing_certificate =
        calibration.source == kTimingCertificateContextHandoffSource;
    const char* expected_contract =
        timing_certificate ? kTimingCertificateContextHandoffSampleContract
                           : kExplicitContextHandoffSampleContract;
    if (result.options.auto_calibrate_context_handoff ||
        calibration.sample_contract != expected_contract ||
        calibration.model_count != 0 || calibration.warmup_sample_count != 0) {
      throw std::logic_error("explicit context handoff calibration is invalid");
    }
    for (const ModelRunRecord& model : result.models) {
      if (model.context_handoff_warmup_median_us != 0.0 ||
          model.context_handoff_warmup_sample_count != 0) {
        throw std::logic_error(
            "explicit context handoff calibration has warmup samples");
      }
    }
    return;
  }
  if (!result.options.auto_calibrate_context_handoff ||
      calibration.source != kContextHandoffSource ||
      calibration.sample_contract != kContextHandoffSampleContract ||
      calibration.model_count != result.models.size() ||
      calibration.warmup_sample_count == 0 || calibration.overhead_us <= 0.0) {
    throw std::logic_error("runtime context handoff calibration is invalid");
  }
  std::uint64_t sample_count = 0;
  std::vector<double> model_medians;
  model_medians.reserve(result.models.size());
  for (const ModelRunRecord& model : result.models) {
    if (!std::isfinite(model.context_handoff_warmup_median_us) ||
        model.context_handoff_warmup_median_us <= 0.0 ||
        model.context_handoff_warmup_sample_count !=
            result.options.warmup_requests) {
      throw std::logic_error(
          "model context handoff calibration samples are invalid");
    }
    sample_count += model.context_handoff_warmup_sample_count;
    model_medians.push_back(model.context_handoff_warmup_median_us);
  }
  const double expected = Median(std::move(model_medians));
  if (sample_count != calibration.warmup_sample_count ||
      std::abs(expected - calibration.overhead_us) > tolerance) {
    throw std::logic_error("context handoff calibration counts are inconsistent");
  }
}

std::string SummaryJson(const BenchmarkResult& result) {
  ValidateLaunchOverheadCalibration(result);
  ValidateContextHandoffCalibration(result);
  ValidateAdaptiveSchedulerAudit(result);
  std::ostringstream output;
  output << std::setprecision(12);
  output << "{\"aggregate\":";
  WriteMetricSummary(output, Summarize(result, nullptr));
  output << ",\"arrival_manifest\":" << JsonString(result.arrival_manifest.string())
         << ",\"arrival_manifest_sha256\":"
         << JsonString(result.arrival_manifest_sha256)
         << ",\"drain_deadline_ns\":" << result.drain_deadline_ns
         << ",\"drain_seconds\":" << result.options.drain_seconds
         << ",\"epoch_ns\":" << result.epoch_ns
         << ",\"measurement_end_ns\":" << result.measurement_end_ns
         << ",\"measurement_seconds\":" << result.options.measurement_seconds
         << ",\"execution_mode\":"
         << JsonString(ExecutionModeName(result.options.execution_mode))
         << ",\"execution_policy\":{\"context_pool_layout\":"
         << JsonString(DeploysRestrictedPool(result.options.execution_mode)
                           ? "unrestricted_plus_all_restricted"
                           : "unrestricted_only")
         << ",\"pool_preserving_ablation\":"
         << (result.options.execution_mode ==
                     BenchmarkExecutionMode::kPoolPreservingUnrestricted
                 ? "true"
                 : "false")
         << ",\"unrestricted_stream_priority_policy\":"
         << JsonString(result.options.hp_policy == HpPolicyMode::kBinding
                           ? "role_priority"
                           : "uniform_priority")
         << ",\"request_launch_policy\":"
         << JsonString(RequestLaunchPolicy(result.options.execution_mode))
         << "},\"mechanism\":"
         << JsonString(MechanismName(result.options.execution_mode))
         << ",\"run_failed\":"
         << (result.run_failed ? "true" : "false")
         << ",\"failure\":" << JsonString(result.failure)
         << ",\"scheduler\":{\"be_only_squad_kernels\":"
         << result.options.be_only_squad_kernels
         << ",\"hp_policy\":"
         << JsonString(result.options.hp_policy == HpPolicyMode::kBinding
                           ? "binding"
                           : result.options.hp_policy == HpPolicyMode::kNone
                                 ? "none"
                                 : result.options.hp_policy ==
                                           HpPolicyMode::kConfigured
                                       ? "configured"
                                       : "auto")
         << ",\"configured_hp_model_id\":"
         << JsonString(result.options.configured_hp_model_id)
         << ",\"per_model_nsp_guard\":"
         << (result.options.enforce_per_model_nsp_guard ? "true" : "false")
         << ",\"max_per_model_nsp_slowdown\":"
         << result.options.max_per_model_nsp_slowdown
         << ",\"configuration_objective\":"
         << JsonString(result.options.enforce_per_model_nsp_guard
                           ? "costm_per_model_guarded_makespan"
                           : "bless_paper_squad_makespan")
         << ",\"adaptive_suffix_submission\":"
         << JsonString(result.options.prequeue_adaptive_suffix
                           ? "event_queued"
                           : "host_ordered_after_prefix_completion")
         << ",\"reconfiguration_trace\":"
         << (result.options.reconfiguration_trace ? "true" : "false")
         << ",\"reconfiguration_trace_records\":"
         << result.reconfiguration_trace.size()
         << ",\"whole_request_boundary\":"
         << (result.options.whole_request_boundary ? "true" : "false")
         << ",\"ddl_aware\":"
         << (result.options.ddl_aware ? "true" : "false")
         << ",\"ddl_multiplier\":" << result.options.ddl_multiplier
         << ",\"ddl_policy\":"
         << JsonString(
                "firm_least_laxity_time_quantum_interference_context")
         << ",\"ddl_hp_urgency_threshold\":"
         << kDdlHpUrgencyThreshold
         << ",\"ddl_preemption_margin_us\":"
         << kDdlPreemptionMarginUs
         << ",\"prefer_be_completion\":"
         << (result.options.prefer_be_completion ? "true" : "false")
         << ",\"be_completion_reservation_batches\":"
         << result.scheduler_audit.be_completion_reservation_batches
         << ",\"auto_hp_decisions\":"
         << result.scheduler_audit.auto_hp_decisions
         << ",\"auto_hp_switches\":"
         << result.scheduler_audit.auto_hp_switches
         << ",\"ddl_aware_decisions\":"
         << result.scheduler_audit.ddl_aware_decisions
         << ",\"ddl_negative_slack_decisions\":"
         << result.scheduler_audit.ddl_negative_slack_decisions
         << ",\"ddl_time_sliced_batches\":"
         << result.scheduler_audit.ddl_time_sliced_batches
         << ",\"ddl_context_objective_decisions\":"
         << result.scheduler_audit.ddl_context_objective_decisions
         << ",\"ddl_context_switch_model_plans\":"
         << result.scheduler_audit.ddl_context_switch_model_plans
         << ",\"ddl_deadline_preserving_slowdown_plans\":"
         << result.scheduler_audit.ddl_deadline_preserving_slowdown_plans
         << ",\"ddl_predicted_miss_avoiding_decisions\":"
         << result.scheduler_audit.ddl_predicted_miss_avoiding_decisions
         << ",\"ddl_interference_isolation_batches\":"
         << result.scheduler_audit.ddl_interference_isolation_batches
         << ",\"hp_unrestricted_quantum_us\":"
         << result.options.hp_unrestricted_quantum_us
         << ",\"be_unrestricted_quantum_us\":"
         << result.options.be_unrestricted_quantum_us
         << ",\"be_unrestricted_chunks\":"
         << result.scheduler_audit.be_unrestricted_chunks
         << ",\"max_consecutive_hp_squads\":"
         << result.options.max_consecutive_hp_squads
         << ",\"configuration_decision_max_us\":"
         << result.scheduler_audit.configuration_decision_max_us
         << ",\"configuration_decision_total_us\":"
         << result.scheduler_audit.configuration_decision_total_us
         << ",\"configuration_decisions\":"
         << result.scheduler_audit.configuration_decisions
         << ",\"adaptive_batches_started\":"
         << result.scheduler_audit.adaptive_batches_started
         << ",\"adaptive_batches_completed\":"
         << result.scheduler_audit.adaptive_batches_completed
         << ",\"adaptive_nsp_batches\":"
         << result.scheduler_audit.adaptive_nsp_batches
         << ",\"adaptive_semi_sp_batches\":"
         << result.scheduler_audit.adaptive_semi_sp_batches
         << ",\"adaptive_mixed_batches\":"
         << result.scheduler_audit.adaptive_mixed_batches
         << ",\"adaptive_nsp_only_model_plans\":"
         << result.scheduler_audit.adaptive_nsp_only_model_plans
         << ",\"adaptive_semi_only_model_plans\":"
         << result.scheduler_audit.adaptive_semi_only_model_plans
         << ",\"adaptive_mixed_nsp_model_plans\":"
         << result.scheduler_audit.adaptive_mixed_nsp_model_plans
         << ",\"adaptive_mixed_semi_sp_model_plans\":"
         << result.scheduler_audit.adaptive_mixed_semi_sp_model_plans
         << ",\"adaptive_nsp_model_plans\":"
         << result.scheduler_audit.adaptive_nsp_model_plans
         << ",\"adaptive_semi_sp_model_plans\":"
         << result.scheduler_audit.adaptive_semi_sp_model_plans
         << ",\"adaptive_pareto_guard_violations\":"
         << result.scheduler_audit.adaptive_pareto_guard_violations
         << ",\"isolated_nsp_batches\":"
         << result.scheduler_audit.isolated_nsp_batches
         << ",\"isolated_nsp_ranges\":"
         << result.scheduler_audit.isolated_nsp_ranges
         << ",\"isolated_nsp_requests\":"
         << result.scheduler_audit.isolated_nsp_requests
         << ",\"adaptive_max_selected_to_concurrent_nsp_ratio\":"
         << result.scheduler_audit
                .adaptive_max_selected_to_concurrent_nsp_ratio
         << ",\"adaptive_max_selected_to_isolated_nsp_ratio\":"
         << result.scheduler_audit
                .adaptive_max_selected_to_isolated_nsp_ratio
         << ",\"adaptive_candidate_audit\":";
  WriteAdaptiveCandidateAudit(
      output, result.scheduler_audit.adaptive_candidate_audit,
      std::any_of(result.models.begin(), result.models.end(),
                  [](const ModelRunRecord& model) {
                    return model.context_policy ==
                           ContextPolicy::kRestrictedOnly;
                  }) ||
          result.options.ddl_aware);
  output << ",\"max_adaptive_batch_ranges\":"
         << result.scheduler_audit.max_adaptive_batch_ranges
         << ",\"context_handoff_overhead_us\":"
         << result.options.context_handoff_overhead_us
         << ",\"context_handoff_overhead_source\":"
         << JsonString(result.options.context_handoff_overhead_source)
         << ",\"context_handoff_calibration\":{\"overhead_us\":"
         << result.context_handoff_calibration.overhead_us
         << ",\"model_count\":"
         << result.context_handoff_calibration.model_count
         << ",\"runtime_calibrated\":"
         << (result.context_handoff_calibration.runtime_calibrated ? "true"
                                                                  : "false")
         << ",\"sample_contract\":"
         << JsonString(result.context_handoff_calibration.sample_contract)
         << ",\"source\":"
         << JsonString(result.context_handoff_calibration.source)
         << ",\"warmup_sample_count\":"
         << result.context_handoff_calibration.warmup_sample_count << '}'
         << ",\"launch_overhead_observed_warmup_median_us\":"
         << result.launch_overhead_calibration.observed_warmup_median_us
         << ",\"launch_overhead_runtime_calibrated\":"
         << (result.launch_overhead_calibration.runtime_calibrated ? "true"
                                                                  : "false")
         << ",\"launch_overhead_calibration\":{\"launch_overhead_us\":"
         << result.launch_overhead_calibration.launch_overhead_us
         << ",\"measurement_launch_count\":"
         << result.launch_overhead_calibration.measurement_launch_count
         << ",\"measurement_sample_count\":"
         << result.launch_overhead_calibration.measurement_sample_count
         << ",\"model_count\":"
         << result.launch_overhead_calibration.model_count
         << ",\"sample_contract\":"
         << JsonString(result.launch_overhead_calibration.sample_contract)
         << ",\"source\":"
         << JsonString(result.launch_overhead_calibration.source)
         << ",\"warmup_sample_count\":"
         << result.launch_overhead_calibration.warmup_sample_count << '}'
         << ",\"forced_be_progress_chunks\":"
         << result.scheduler_audit.forced_be_progress_chunks
         << ",\"forced_be_progress_while_hp_active\":"
         << result.scheduler_audit.forced_be_progress_while_hp_active
         << ",\"forced_switch_squads\":"
         << result.scheduler_audit.forced_switch_squads
         << ",\"nsp_squads\":" << result.scheduler_audit.nsp_squads
         << ",\"semi_sp_squads\":"
         << result.scheduler_audit.semi_sp_squads
         << ",\"global_squad_count\":"
         << result.scheduler_audit.global_squad_count
         << ",\"hp_unrestricted_chunks\":"
         << result.scheduler_audit.hp_unrestricted_chunks
         << ",\"lease_acquired_batches\":"
         << result.scheduler_audit.leases.acquired_batches
         << ",\"restricted_lease_peak_active_sm\":"
         << result.scheduler_audit.leases.peak_active_sm
         << ",\"protected_be_sm_budget\":"
         << result.scheduler_audit.protected_be_sm_budget
         << ",\"protected_be_peak_active_sm\":"
         << result.scheduler_audit.protected_be_peak_active_sm
         << ",\"lease_rejected_budget_batches\":"
         << result.scheduler_audit.leases.rejected_budget_batches
         << ",\"predicted_completion_max_us\":"
         << result.scheduler_audit.predicted_completion_max_us
         << ",\"predicted_completion_total_us\":"
         << result.scheduler_audit.predicted_completion_total_us
         << ",\"max_consecutive_hp_unrestricted_chunks\":"
         << result.scheduler_audit.max_consecutive_hp_unrestricted_chunks
         << ",\"max_profiled_unrestricted_chunk_us\":"
         << result.scheduler_audit.max_profiled_unrestricted_chunk_us
         << ",\"max_restricted_sm_during_unrestricted\":"
         << result.scheduler_audit.max_restricted_sm_during_unrestricted
         << ",\"require_forced_switch\":"
         << (result.scheduler_audit.require_forced_switch ? "true" : "false")
         << ",\"restricted_sm_budget\":"
         << result.options.restricted_sm_budget
         << ",\"restricted_batches_while_unrestricted_active\":"
         << result.scheduler_audit
                .restricted_batches_while_unrestricted_active
         << ",\"scheduled_kernels\":"
         << result.scheduler_audit.scheduled_kernels
         << ",\"scheduled_ranges\":"
         << result.scheduler_audit.scheduled_ranges
         << ",\"squad_kernels\":" << result.options.squad_kernels
         << ",\"unrestricted_chunks\":"
         << result.scheduler_audit.unrestricted_chunks
         << ",\"event_queued_suffix_chunks\":"
         << result.scheduler_audit.event_queued_suffix_chunks
         << ",\"unrestricted_chunks_while_restricted_active\":"
         << result.scheduler_audit
                .unrestricted_chunks_while_restricted_active
         << ",\"unrestricted_context_semantics\":"
         << JsonString(
                result.options.execution_mode == BenchmarkExecutionMode::kSwitch
                    ? "may_overlap_restricted_contexts"
                    : IsAdaptivePolicy(result.options.execution_mode)
                          ? result.options.execution_mode ==
                                    BenchmarkExecutionMode::kAdaptive
                                ? result.options.prequeue_adaptive_suffix
                                      ? "adaptive_event_queued_suffix_hp_scoped_barrier"
                                      : "adaptive_host_ordered_suffix_hp_scoped_barrier"
                                : "adaptive_no_switch_host_ordered_suffix_hp_scoped_barrier"
                    : result.options.execution_mode ==
                              BenchmarkExecutionMode::kPoolPreservingUnrestricted
                          ? "restricted_contexts_deployed_but_never_launched"
                          : "no_restricted_contexts_deployed")
         << "},\"models\":[";
  for (std::size_t index = 0; index < result.models.size(); ++index) {
    if (index != 0) output << ',';
    const ModelRunRecord& model = result.models[index];
    output << "{\"client_id\":" << model.client_id << ",\"metrics\":";
    WriteMetricSummary(output, Summarize(result, &model.client_id));
    output << ",\"model_id\":" << JsonString(model.model_id)
           << ",\"output_valid_after\":"
           << (model.output_valid_after ? "true" : "false")
           << ",\"output_valid_before\":"
           << (model.output_valid_before ? "true" : "false")
           << ",\"output_validation_error\":"
           << JsonString(model.output_validation_error)
           << ",\"launch_overhead_canary\":{\"launch_overhead_us\":"
           << model.launch_overhead_canary.launch_overhead_us
           << ",\"measurement_launch_count\":"
           << model.launch_overhead_canary.measurement_launch_count
           << ",\"measurement_sample_count\":"
           << model.launch_overhead_canary.measurement_sample_count
           << ",\"source\":"
           << JsonString(model.launch_overhead_canary.source)
           << ",\"warmup_sample_count\":"
           << model.launch_overhead_canary.warmup_sample_count << '}'
           << ",\"context_handoff_warmup_median_us\":"
           << model.context_handoff_warmup_median_us
           << ",\"context_handoff_warmup_sample_count\":"
           << model.context_handoff_warmup_sample_count
           << ",\"profile_sha256\":" << JsonString(model.profile_sha256)
           << ",\"profile_manifest_sha256\":"
           << JsonString(model.manifest_sha256)
           << ",\"profile_plan_sha256\":" << JsonString(model.plan_sha256)
           << ",\"solo_p99_us\":" << model.solo_p99_us
           << ",\"ddl_us\":" << model.ddl_us
           << ",\"restricted_pool_actual_sms\":[";
    for (std::size_t pool_index = 0;
         pool_index < model.restricted_pool_actual_sms.size(); ++pool_index) {
      if (pool_index != 0) output << ',';
      output << model.restricted_pool_actual_sms[pool_index];
    }
    output << "],\"restricted_sm_selection_counts\":[";
    for (std::size_t pool_index = 0;
         pool_index < model.restricted_sm_selection_counts.size(); ++pool_index) {
      if (pool_index != 0) output << ',';
      output << model.restricted_sm_selection_counts[pool_index];
    }
    output << "],\"restricted_contexts_deployed\":"
           << model.restricted_pool.size()
           << ",\"restricted_context_launch_policy\":"
           << JsonString(result.options.execution_mode ==
                                 BenchmarkExecutionMode::kUnrestricted ||
                             result.options.execution_mode ==
                                 BenchmarkExecutionMode::kPoolPreservingUnrestricted
                             ? "never"
                             : IsAdaptivePolicy(result.options.execution_mode)
                                   ? result.options.execution_mode ==
                                             BenchmarkExecutionMode::kAdaptive
                                         ? "adaptive"
                                         : "never_selected_prefixes_use_unrestricted"
                                   : "scheduled")
           << ",\"restricted_pool_actual_sm_to_index\":[";
    for (std::size_t pool_index = 0;
         pool_index < model.restricted_pool.size(); ++pool_index) {
      if (pool_index != 0) output << ',';
      output << "{\"actual_sm\":" << model.restricted_pool[pool_index].actual_sm
             << ",\"restricted_index\":"
             << model.restricted_pool[pool_index].restricted_index << '}';
    }
    output << "],\"role\":" << JsonString(model.role)
           << ",\"context_policy\":"
           << JsonString(ContextPolicyName(model.context_policy))
           << ",\"auto_hp_squads\":" << model.auto_hp_squads
           << ",\"be_completion_reservation_batches\":"
           << model.be_completion_reservation_batches
           << ",\"isolated_nsp\":"
           << (model.isolated_nsp ? "true" : "false")
           << ",\"isolated_nsp_batches\":"
           << model.isolated_nsp_batches
           << ",\"isolated_nsp_ranges\":"
           << model.isolated_nsp_ranges
           << ",\"isolated_nsp_requests\":"
           << model.isolated_nsp_requests
           << ",\"forced_switch_requests\":"
           << model.forced_switch_requests
           << ",\"forced_switch_squads\":"
           << model.forced_switch_squads
           << ",\"nsp_squads\":" << model.nsp_squads
           << ",\"semi_sp_squads\":" << model.semi_sp_squads
           << ",\"adaptive_prediction_decisions\":"
           << model.adaptive_prediction_decisions
           << ",\"adaptive_predicted_selected_total_us\":"
           << model.adaptive_predicted_selected_total_us
           << ",\"adaptive_predicted_concurrent_nsp_total_us\":"
           << model.adaptive_predicted_concurrent_nsp_total_us
           << ",\"adaptive_predicted_isolated_nsp_total_us\":"
           << model.adaptive_predicted_isolated_nsp_total_us
           << ",\"adaptive_max_selected_to_concurrent_nsp_ratio\":"
           << model.adaptive_max_selected_to_concurrent_nsp_ratio
           << ",\"adaptive_max_selected_to_isolated_nsp_ratio\":"
           << model.adaptive_max_selected_to_isolated_nsp_ratio << '}';
  }
  output << "],\"schema_version\":1,\"warmup_requests_per_model\":"
         << result.options.warmup_requests << '}';
  return output.str();
}

void WriteBenchmarkOutputs(const std::filesystem::path& result_directory,
                           const BenchmarkResult& result) {
  std::error_code error;
  std::filesystem::create_directories(result_directory, error);
  if (error) {
    throw std::runtime_error("cannot create benchmark result directory: " +
                             result_directory.string());
  }
  const std::filesystem::path requests = result_directory / "request_latency.csv";
  const std::filesystem::path summary = result_directory / "summary.json";
  const std::filesystem::path reconfiguration_trace =
      result_directory / "reconfiguration_trace.csv";
  if (std::filesystem::exists(requests) || std::filesystem::exists(summary) ||
      (result.options.reconfiguration_trace &&
       std::filesystem::exists(reconfiguration_trace))) {
    throw std::runtime_error("benchmark output already exists in " +
                             result_directory.string());
  }
  WriteFile(requests, RequestCsv(result));
  if (result.options.reconfiguration_trace) {
    WriteFile(reconfiguration_trace, ReconfigurationTraceCsv(result));
  }
  WriteFile(summary, SummaryJson(result) + "\n");
}

}  // namespace costm::native
