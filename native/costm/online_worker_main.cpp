#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "artifact_loader.h"
#include "native_executor.h"
#include "online_json.h"
#include "profile_loader.h"

namespace costm::native::online {
namespace {

constexpr std::uint32_t kProtocolVersion = 2;
constexpr std::uint64_t kWarmupRequestBit = 1ULL << 63U;
constexpr double kUnrestrictedQuantumUs = 1500.0;
constexpr double kUnrestrictedTailCoalesceUs = 3000.0;
constexpr double kSplitPredictionGuard = 1.05;
constexpr double kSplitHandoffReserveUs = 500.0;
constexpr double kConcurrentAdmissionGuard = 1.20;

enum class SessionMode {
  kAdaptive,
  kCoarseTimeshare,
  kRestrictedOnly,
  kExclusive,
  kSpatialQuota,
};

struct ModelArgument {
  std::string model_id;
  std::filesystem::path artifact;
  std::filesystem::path profile;
  std::vector<std::uint32_t> restricted_sms;
};

struct CommandLine {
  bool help = false;
  int descriptor = -1;
  int device = -1;
  int physical_device = -1;
  std::string session_id;
  std::string worker_id;
  SessionMode mode = SessionMode::kAdaptive;
  std::size_t max_batches = 0;
  std::uint32_t warmup_requests = 2;
  std::uint32_t state_epoch_us = 5000;
  std::filesystem::path audit_directory;
  std::vector<ModelArgument> models;
};

struct BatchCommand {
  std::uint64_t command_sequence = 0;
  std::uint64_t native_request_id = 0;
  std::uint32_t requested_sm = 0;
  std::uint64_t absolute_deadline_ns = 0;
  std::uint64_t worker_receive_ns = 0;
  double predicted_service_us = 0.0;
  double unrestricted_service_us = 0.0;
  std::string batch_id;
  std::string model_id;
  std::vector<std::string> logical_request_ids;
};

struct ResidentModel {
  std::string model_id;
  std::unique_ptr<NativeExecutor> executor;
  std::map<std::uint32_t, std::size_t> context_index_by_actual_sm;
  std::map<std::uint32_t, std::vector<double>> cumulative_p95_fraction_by_sm;
  std::uint32_t kernel_count = 0;
  std::uint32_t physical_sm = 0;
  bool profile_driven = false;
  std::size_t accepted_batches = 0;
};

enum class ActivePhase {
  kUnrestrictedFull,
  kRestrictedPrefix,
  kWaitingUnrestricted,
  kUnrestrictedSuffix,
  kSpatialQuotaFull,
};

struct ActiveRequest {
  BatchCommand command;
  ActivePhase phase = ActivePhase::kUnrestrictedFull;
  RequestToken request{};
  NspSquadToken nsp_squad{};
  std::uint64_t generation = 0;
  std::uint64_t dispatch_ns = 0;
  std::uint32_t split_kernel = 0;
  std::uint32_t unrestricted_cursor = 0;
  std::uint32_t unrestricted_chunk_kernels = 0;
  std::size_t restricted_index = 0;
  double predicted_remaining_us = 0.0;
  std::string execution_path;
};

constexpr std::string_view kUsage =
    "Usage: costm-native-online-worker --fd N --session ID --worker-id ID "
    "--device N [--physical-device N] "
    "--mode adaptive|coarse-timeshare|restricted-only|exclusive|spatial-quota "
    "--max-batches N --audit-dir DIR "
    "--model MODEL,ARTIFACT[,PROFILE],SM1|SM2|... [--model ...]\n";

std::uint64_t NowNanoseconds() {
  timespec timestamp{};
  if (clock_gettime(CLOCK_MONOTONIC_RAW, &timestamp) != 0) {
    throw std::system_error(errno, std::generic_category(),
                            "clock_gettime(CLOCK_MONOTONIC_RAW)");
  }
  return static_cast<std::uint64_t>(timestamp.tv_sec) * 1000000000ULL +
         static_cast<std::uint64_t>(timestamp.tv_nsec);
}

template <typename Integer>
Integer ParseInteger(std::string_view text, const char* label) {
  Integer result{};
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), result);
  if (error != std::errc{} || end != text.data() + text.size()) {
    throw std::invalid_argument(std::string(label) + " must be an integer");
  }
  return result;
}

std::string RequireValue(int argc, char** argv, int* index,
                         const std::string& option) {
  if (*index + 1 >= argc) {
    throw std::invalid_argument(option + " requires a value");
  }
  return argv[++*index];
}

SessionMode ParseMode(std::string_view value) {
  if (value == "adaptive") return SessionMode::kAdaptive;
  if (value == "coarse-timeshare") return SessionMode::kCoarseTimeshare;
  if (value == "restricted-only") return SessionMode::kRestrictedOnly;
  if (value == "exclusive") return SessionMode::kExclusive;
  if (value == "spatial-quota") return SessionMode::kSpatialQuota;
  throw std::invalid_argument("online worker mode is invalid");
}

const char* ModeName(SessionMode mode) {
  switch (mode) {
    case SessionMode::kAdaptive: return "adaptive";
    case SessionMode::kCoarseTimeshare: return "coarse-timeshare";
    case SessionMode::kRestrictedOnly: return "restricted-only";
    case SessionMode::kExclusive: return "exclusive";
    case SessionMode::kSpatialQuota: return "spatial-quota";
  }
  throw std::logic_error("online worker mode is invalid");
}

NativeExecutionMode ExecutorMode(SessionMode mode) {
  switch (mode) {
    case SessionMode::kAdaptive:
    case SessionMode::kCoarseTimeshare:
      return NativeExecutionMode::kAdaptive;
    case SessionMode::kRestrictedOnly:
    case SessionMode::kSpatialQuota:
      return NativeExecutionMode::kRestrictedOnly;
    case SessionMode::kExclusive: return NativeExecutionMode::kUnrestricted;
  }
  throw std::logic_error("online worker mode is invalid");
}

ModelArgument ParseModel(std::string_view value) {
  const std::size_t first = value.find(',');
  const std::size_t second =
      first == std::string_view::npos ? first : value.find(',', first + 1U);
  const std::size_t third =
      second == std::string_view::npos ? second : value.find(',', second + 1U);
  if (first == 0 || first == std::string_view::npos ||
      second == first + 1U || second == std::string_view::npos ||
      second + 1U >= value.size()) {
    throw std::invalid_argument(
        "--model must be MODEL,ARTIFACT[,PROFILE],SM1|SM2|...");
  }
  ModelArgument result;
  result.model_id = std::string(value.substr(0, first));
  result.artifact = std::string(value.substr(first + 1U, second - first - 1U));
  std::string_view sm_list;
  if (third == std::string_view::npos) {
    sm_list = value.substr(second + 1U);
  } else {
    if (third == second + 1U || third + 1U >= value.size()) {
      throw std::invalid_argument("online model profile or SM pool is empty");
    }
    result.profile =
        std::string(value.substr(second + 1U, third - second - 1U));
    sm_list = value.substr(third + 1U);
  }
  if (sm_list == "-") return result;
  std::size_t begin = 0;
  while (true) {
    const std::size_t separator = sm_list.find('|', begin);
    const std::string_view item = sm_list.substr(
        begin, separator == std::string_view::npos
                   ? std::string_view::npos
                   : separator - begin);
    const std::uint32_t sm = ParseInteger<std::uint32_t>(item, "restricted SM");
    if (sm == 0 ||
        std::find(result.restricted_sms.begin(), result.restricted_sms.end(),
                  sm) != result.restricted_sms.end()) {
      throw std::invalid_argument(
          "restricted SM values must be unique and positive");
    }
    result.restricted_sms.push_back(sm);
    if (separator == std::string_view::npos) break;
    begin = separator + 1U;
  }
  return result;
}

CommandLine ParseCommandLine(int argc, char** argv) {
  CommandLine result;
  for (int index = 1; index < argc; ++index) {
    const std::string option = argv[index];
    if (option == "--help") {
      result.help = true;
    } else if (option == "--fd") {
      result.descriptor = ParseInteger<int>(
          RequireValue(argc, argv, &index, option), "socket descriptor");
    } else if (option == "--device") {
      result.device = ParseInteger<int>(
          RequireValue(argc, argv, &index, option), "CUDA device");
    } else if (option == "--physical-device") {
      result.physical_device = ParseInteger<int>(
          RequireValue(argc, argv, &index, option), "physical CUDA device");
    } else if (option == "--session") {
      result.session_id = RequireValue(argc, argv, &index, option);
    } else if (option == "--worker-id") {
      result.worker_id = RequireValue(argc, argv, &index, option);
    } else if (option == "--mode") {
      result.mode = ParseMode(RequireValue(argc, argv, &index, option));
    } else if (option == "--max-batches") {
      result.max_batches = ParseInteger<std::size_t>(
          RequireValue(argc, argv, &index, option), "maximum batches");
    } else if (option == "--warmup") {
      result.warmup_requests = ParseInteger<std::uint32_t>(
          RequireValue(argc, argv, &index, option), "warmup requests");
    } else if (option == "--state-epoch-us") {
      result.state_epoch_us = ParseInteger<std::uint32_t>(
          RequireValue(argc, argv, &index, option), "state epoch");
    } else if (option == "--audit-dir") {
      result.audit_directory = RequireValue(argc, argv, &index, option);
    } else if (option == "--model") {
      result.models.push_back(
          ParseModel(RequireValue(argc, argv, &index, option)));
    } else {
      throw std::invalid_argument("unknown online worker option: " + option);
    }
  }
  if (result.help) return result;
  if (result.descriptor < 0 || result.device < 0 || result.session_id.empty() ||
      result.worker_id.empty() || result.max_batches == 0 ||
      result.audit_directory.empty() || result.models.empty()) {
    throw std::invalid_argument("online worker arguments are incomplete");
  }
  if (result.physical_device < 0) result.physical_device = result.device;
  if (result.state_epoch_us == 0) {
    throw std::invalid_argument("online state epoch must be positive");
  }
  std::set<std::string> model_ids;
  for (const ModelArgument& model : result.models) {
    if (!model_ids.insert(model.model_id).second) {
      throw std::invalid_argument("online worker model IDs must be unique");
    }
    if (result.mode == SessionMode::kExclusive &&
        !model.restricted_sms.empty()) {
      throw std::invalid_argument("exclusive mode requires '-' SM pools");
    }
    if (result.mode != SessionMode::kExclusive &&
        model.restricted_sms.empty()) {
      throw std::invalid_argument("selected mode requires restricted SM pools");
    }
  }
  return result;
}

std::string StringArrayJson(const std::vector<std::string>& values) {
  std::ostringstream output;
  output << '[';
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index != 0) output << ',';
    output << JsonString(values[index]);
  }
  output << ']';
  return output.str();
}

double PositiveNumber(const JsonValue& value, const char* label) {
  if (value.kind != JsonValue::Kind::kNumber || !std::isfinite(value.number) ||
      value.number <= 0.0) {
    throw std::runtime_error(std::string("online message ") + label +
                             " is not a positive finite number");
  }
  return value.number;
}

std::uint64_t DecimalNanoseconds(const JsonValue& value, const char* label) {
  return ParseInteger<std::uint64_t>(String(value, label), label);
}

const char* PhaseName(ActivePhase phase) {
  switch (phase) {
    case ActivePhase::kUnrestrictedFull: return "unrestricted_full";
    case ActivePhase::kRestrictedPrefix: return "restricted_prefix";
    case ActivePhase::kWaitingUnrestricted: return "waiting_unrestricted";
    case ActivePhase::kUnrestrictedSuffix: return "unrestricted_suffix";
    case ActivePhase::kSpatialQuotaFull: return "spatial_quota_full";
  }
  throw std::logic_error("online active phase is invalid");
}

void WriteText(const std::filesystem::path& path, std::string_view payload) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  if (!output ||
      !output.write(payload.data(), static_cast<std::streamsize>(payload.size())) ||
      !output.put('\n') || !output.flush()) {
    throw std::runtime_error("cannot write online worker audit: " + path.string());
  }
}

ProfileIdentity BuildProfileIdentity(const VerifiedArtifact& artifact) {
  ProfileIdentity identity;
  identity.model_id = artifact.model_id();
  identity.manifest_sha256 = artifact.manifest_sha256();
  identity.plan_sha256 = artifact.plan().sha256();
  identity.kernels.reserve(artifact.plan().kernels().size());
  for (std::size_t ordinal = 0; ordinal < artifact.plan().kernels().size();
       ++ordinal) {
    const LoadedKernel& kernel = artifact.plan().kernels()[ordinal];
    identity.kernels.push_back(
        {static_cast<std::uint32_t>(ordinal), kernel.record.id, kernel.symbol});
  }
  return identity;
}

std::vector<double> CumulativeP95Fractions(const ProfileContext& context,
                                           std::uint32_t kernel_count) {
  if (context.kernels.size() != kernel_count) {
    throw std::runtime_error("online profile kernel count differs from artifact");
  }
  double total_us = 0.0;
  for (const ProfileKernel& kernel : context.kernels) {
    total_us += kernel.duration_p95_us;
  }
  if (!std::isfinite(total_us) || total_us <= 0.0) {
    throw std::runtime_error("online profile has no positive P95 kernel time");
  }
  std::vector<double> cumulative(kernel_count + 1U, 0.0);
  double elapsed_us = 0.0;
  for (std::uint32_t index = 0; index < kernel_count; ++index) {
    elapsed_us += context.kernels[index].duration_p95_us;
    cumulative[index + 1U] = std::min(1.0, elapsed_us / total_us);
  }
  cumulative.back() = 1.0;
  return cumulative;
}

class WorkerSession {
 public:
  explicit WorkerSession(CommandLine command) : command_(std::move(command)) {}

  int Run() {
    PrepareAuditDirectory();
    LoadModels();
    WarmupAndReset();
    SendReady();
    reader_ = std::thread([this]() { ReaderLoop(); });
    OwnerLoop();
    if (fatal_.load()) {
      (void)shutdown(command_.descriptor, SHUT_RDWR);
    }
    if (reader_.joinable()) reader_.join();
    if (!fatal_.load()) {
      std::ostringstream body;
      body << "\"command_sequence\":" << stop_command_sequence_;
      Send("stopped", body.str());
    }
    WriteAudits();
    for (auto& [unused, model] : models_) {
      (void)unused;
      model.executor->Close();
    }
    return fatal_.load() ? 3 : 0;
  }

 private:
  void PrepareAuditDirectory() {
    std::error_code error;
    if (std::filesystem::exists(command_.audit_directory, error)) {
      if (error || !std::filesystem::is_directory(command_.audit_directory, error) ||
          std::filesystem::directory_iterator(command_.audit_directory, error) !=
              std::filesystem::directory_iterator()) {
        throw std::runtime_error("online worker audit directory is not empty");
      }
    } else if (!std::filesystem::create_directories(command_.audit_directory,
                                                     error) ||
               error) {
      throw std::runtime_error("cannot create online worker audit directory");
    }
  }

  void LoadModels() {
    for (const ModelArgument& argument : command_.models) {
      VerifiedArtifact artifact = LoadVerifiedArtifact(argument.artifact);
      if (artifact.model_id() != argument.model_id) {
        throw std::runtime_error("artifact model ID differs from --model binding");
      }
      ProfileIdentity profile_identity = BuildProfileIdentity(artifact);
      const std::uint32_t kernel_count =
          static_cast<std::uint32_t>(artifact.plan().kernels().size());
      if (kernel_count < 2) {
        throw std::runtime_error("online native artifact has fewer than two kernels");
      }
      auto executor = NativeExecutor::CreateVerified(
          std::move(artifact), command_.device,
          command_.mode == SessionMode::kExclusive
              ? std::vector<std::uint32_t>{}
              : argument.restricted_sms,
          false, ExecutorMode(command_.mode));
      const std::uint32_t physical_sm = executor->context_pool().physical_sm();
      if (physical_sm_ == 0) {
        physical_sm_ = physical_sm;
      } else if (physical_sm_ != physical_sm) {
        throw std::runtime_error("resident models report different physical SM counts");
      }
      ResidentModel resident;
      resident.model_id = argument.model_id;
      resident.kernel_count = kernel_count;
      resident.physical_sm = physical_sm;
      for (std::size_t index = 0;
           index < executor->context_pool().restricted_count(); ++index) {
        const std::uint32_t actual =
            executor->context_pool().restricted(index).actual_sm();
        if (!resident.context_index_by_actual_sm.emplace(actual, index).second) {
          throw std::runtime_error("restricted contexts collapse to duplicate SMs");
        }
      }
      if (!argument.profile.empty()) {
        profile_identity.physical_sm = physical_sm;
        const StaticKernelProfile profile =
            LoadStaticKernelProfile(argument.profile, profile_identity);
        if (profile.device_ordinal != command_.device) {
          throw std::runtime_error(
              "online profile CUDA device does not match worker device");
        }
        for (const ProfileContext& context : profile.contexts) {
          if (context.actual_sm != physical_sm &&
              resident.context_index_by_actual_sm.find(context.actual_sm) ==
                  resident.context_index_by_actual_sm.end()) {
            continue;
          }
          resident.cumulative_p95_fraction_by_sm.emplace(
              context.actual_sm,
              CumulativeP95Fractions(context, kernel_count));
        }
        if (resident.cumulative_p95_fraction_by_sm.find(physical_sm) ==
            resident.cumulative_p95_fraction_by_sm.end()) {
          throw std::runtime_error(
              "online profile lacks unrestricted physical-SM context");
        }
        for (const auto& [sm, unused] : resident.context_index_by_actual_sm) {
          (void)unused;
          if (resident.cumulative_p95_fraction_by_sm.find(sm) ==
              resident.cumulative_p95_fraction_by_sm.end()) {
            throw std::runtime_error(
                "online profile lacks resident restricted-SM context");
          }
        }
        resident.profile_driven = true;
      }
      resident.executor = std::move(executor);
      models_.emplace(resident.model_id, std::move(resident));
    }
  }

  std::size_t DefaultContext(const ResidentModel& model) const {
    if (model.context_index_by_actual_sm.empty()) {
      throw std::logic_error("restricted execution lacks a context");
    }
    return model.context_index_by_actual_sm.rbegin()->second;
  }

  std::size_t SelectedContext(const ResidentModel& model,
                              std::uint32_t requested_sm) const {
    if (requested_sm == 0) return DefaultContext(model);
    const auto found = model.context_index_by_actual_sm.find(requested_sm);
    if (found == model.context_index_by_actual_sm.end()) {
      throw std::invalid_argument("requested SM is not a resident context tier");
    }
    return found->second;
  }

  RequestTimingRecord Execute(ResidentModel& model, std::uint64_t request_id,
                              std::uint32_t requested_sm) {
    if (command_.mode == SessionMode::kExclusive) {
      const RequestToken request = model.executor->BeginRequest(request_id);
      model.executor->SubmitUnrestrictedRange(request, 0, model.kernel_count);
      while (!model.executor->PollUnrestrictedRange(request)) {
        std::this_thread::yield();
      }
      return model.executor->FinishRequest(request);
    }
    const std::size_t restricted_index = SelectedContext(model, requested_sm);
    if (command_.mode == SessionMode::kRestrictedOnly ||
        command_.mode == SessionMode::kSpatialQuota) {
      return model.executor->RunRestrictedRequest(request_id, restricted_index);
    }
    return model.executor->RunSquadSwitch(
        request_id, restricted_index, std::max(1U, model.kernel_count / 2U));
  }

  void WarmupAndReset() {
    std::uint64_t warmup_id = kWarmupRequestBit;
    for (auto& [unused, model] : models_) {
      (void)unused;
      for (std::uint32_t index = 0; index < command_.warmup_requests; ++index) {
        (void)Execute(model, warmup_id++, 0);
      }
      if (!model.executor->OutputMatchesReference()) {
        throw std::runtime_error("online worker warmup output validation failed");
      }
      model.executor->ResetOnlineRunAudit();
    }
  }

  std::string Envelope(std::string_view type, std::string_view body) {
    std::ostringstream output;
    output << "{\"schema_version\":" << kProtocolVersion
           << ",\"type\":" << JsonString(type)
           << ",\"session_id\":" << JsonString(command_.session_id)
           << ",\"worker_id\":" << JsonString(command_.worker_id)
           << ",\"event_sequence\":" << ++event_sequence_;
    if (!body.empty()) output << ',' << body;
    output << '}';
    return output.str();
  }

  void Send(std::string_view type, std::string_view body) {
    std::lock_guard<std::mutex> lock(send_mutex_);
    WriteFrame(command_.descriptor, Envelope(type, body));
  }

  void SendReady() {
    std::ostringstream body;
    body << "\"pid\":" << static_cast<long long>(getpid())
         << ",\"device\":" << command_.device
         << ",\"physical_device\":" << command_.physical_device
         << ",\"mode\":" << JsonString(ModeName(command_.mode))
         << ",\"clock\":\"CLOCK_MONOTONIC_RAW\",\"models\":[";
    std::size_t ordinal = 0;
    for (const auto& [model_id, model] : models_) {
      if (ordinal++ != 0) body << ',';
      body << "{\"model_id\":" << JsonString(model_id)
           << ",\"kernel_count\":" << model.kernel_count
           << ",\"actual_sm\":[";
      std::size_t sm_ordinal = 0;
      for (const auto& [sm, unused] : model.context_index_by_actual_sm) {
        (void)unused;
        if (sm_ordinal++ != 0) body << ',';
        body << sm;
      }
      body << "],\"profile_driven\":"
           << (model.profile_driven ? "true" : "false") << '}';
    }
    body << "]";
    Send("ready", body.str());
  }

  void SendState() {
    std::size_t queued = 0;
    double queue_work_us = 0.0;
    bool draining = false;
    std::optional<BatchCommand> serialized_active;
    std::uint64_t serialized_dispatch_ns = 0;
    {
      std::lock_guard<std::mutex> lock(queue_mutex_);
      queued = queue_.size();
      for (const BatchCommand& command : queue_) {
        queue_work_us += command.predicted_service_us;
      }
      draining = drain_requested_;
      serialized_active = serialized_active_;
      serialized_dispatch_ns = serialized_dispatch_ns_;
    }
    const std::uint64_t now_ns = NowNanoseconds();
    double earliest_delay_us = 0.0;
    if (serialized_active.has_value()) {
      earliest_delay_us = serialized_active->predicted_service_us;
    }
    if (!unrestricted_lease_batch_id_.empty()) {
      const auto lease = std::find_if(
          active_by_model_.begin(), active_by_model_.end(),
          [&](const auto& row) {
            return row.second.command.batch_id == unrestricted_lease_batch_id_;
          });
      if (lease != active_by_model_.end()) {
        earliest_delay_us = std::max(
            earliest_delay_us, lease->second.predicted_remaining_us);
      }
    } else if (restricted_sm_in_use_ >= physical_sm_ && !active_by_model_.empty()) {
      double minimum = std::numeric_limits<double>::infinity();
      for (const auto& [unused, active] : active_by_model_) {
        (void)unused;
        if (active.phase == ActivePhase::kRestrictedPrefix ||
            active.phase == ActivePhase::kSpatialQuotaFull) {
          minimum = std::min(minimum, active.predicted_remaining_us);
        }
      }
      if (std::isfinite(minimum)) earliest_delay_us = minimum;
    }
    const std::uint64_t earliest_available_ns =
        earliest_delay_us * 1000.0 >=
                static_cast<double>(std::numeric_limits<std::uint64_t>::max() -
                                    now_ns)
            ? std::numeric_limits<std::uint64_t>::max()
            : now_ns + static_cast<std::uint64_t>(earliest_delay_us * 1000.0);
    std::ostringstream body;
    body << "\"generated_ns\":" << JsonString(std::to_string(now_ns))
         << ",\"queue_depth\":" << queued
         << ",\"queue_work_us\":" << queue_work_us
         << ",\"active_batches\":[";
    std::size_t ordinal = 0;
    if (serialized_active.has_value()) {
      const BatchCommand& command = *serialized_active;
      body << "{\"batch_id\":" << JsonString(command.batch_id)
           << ",\"model_id\":" << JsonString(command.model_id)
           << ",\"phase\":" << JsonString("serialized_full")
           << ",\"requested_sm\":" << command.requested_sm
           << ",\"absolute_deadline_ns\":"
           << JsonString(std::to_string(command.absolute_deadline_ns))
           << ",\"cpu_dispatch_ns\":"
           << JsonString(std::to_string(serialized_dispatch_ns))
           << ",\"predicted_remaining_us\":"
           << command.predicted_service_us << '}';
      ++ordinal;
    }
    for (const auto& [unused, active] : active_by_model_) {
      (void)unused;
      if (ordinal++ != 0) body << ',';
      body << "{\"batch_id\":" << JsonString(active.command.batch_id)
           << ",\"model_id\":" << JsonString(active.command.model_id)
           << ",\"phase\":" << JsonString(PhaseName(active.phase))
           << ",\"requested_sm\":" << active.command.requested_sm
           << ",\"absolute_deadline_ns\":"
           << JsonString(std::to_string(active.command.absolute_deadline_ns))
           << ",\"cpu_dispatch_ns\":"
           << JsonString(std::to_string(active.dispatch_ns))
           << ",\"predicted_remaining_us\":"
           << active.predicted_remaining_us << '}';
    }
    body << ']'
         << ",\"restricted_sm_in_use\":" << restricted_sm_in_use_
         << ",\"unrestricted_lease_batch_id\":"
         << (unrestricted_lease_batch_id_.empty()
                 ? "null"
                 : JsonString(unrestricted_lease_batch_id_))
         << ",\"earliest_available_ns\":"
         << JsonString(std::to_string(earliest_available_ns))
         << ",\"draining\":" << (draining ? "true" : "false");
    Send("state", body.str());
  }

  void SendError(std::string_view code, std::string_view message,
                 std::uint64_t command_sequence = 0,
                 std::string_view batch_id = {}) noexcept {
    try {
      std::ostringstream body;
      body << "\"code\":" << JsonString(code)
           << ",\"message\":" << JsonString(message)
           << ",\"command_sequence\":" << command_sequence
           << ",\"batch_id\":"
           << (batch_id.empty() ? "null" : JsonString(batch_id));
      Send("error", body.str());
    } catch (...) {
    }
  }

  void ReaderLoop() noexcept {
    try {
      std::uint64_t expected_sequence = 1;
      while (true) {
        const JsonValue message = ParseJson(ReadFrame(command_.descriptor));
        if (Unsigned(Member(message, "schema_version"), "schema_version") !=
                kProtocolVersion ||
            String(Member(message, "session_id"), "session_id") !=
                command_.session_id ||
            String(Member(message, "worker_id"), "worker_id") !=
                command_.worker_id) {
          throw std::runtime_error("online message envelope mismatch");
        }
        const std::uint64_t sequence =
            Unsigned(Member(message, "sequence"), "sequence");
        if (sequence != expected_sequence++) {
          throw std::runtime_error("online command sequence is not monotonic");
        }
        const std::string type = String(Member(message, "type"), "type");
        if (type == "submit_batch") {
          BatchCommand command;
          command.command_sequence = sequence;
          command.native_request_id = Unsigned(
              Member(message, "native_request_id"), "native_request_id");
          command.requested_sm = static_cast<std::uint32_t>(Unsigned(
              Member(message, "requested_sm"), "requested_sm"));
          command.absolute_deadline_ns = DecimalNanoseconds(
              Member(message, "absolute_deadline_ns"),
              "absolute_deadline_ns");
          command.predicted_service_us = PositiveNumber(
              Member(message, "predicted_service_us"),
              "predicted_service_us");
          command.unrestricted_service_us = PositiveNumber(
              Member(message, "unrestricted_service_us"),
              "unrestricted_service_us");
          command.batch_id = String(Member(message, "batch_id"), "batch_id");
          command.model_id = String(Member(message, "model_id"), "model_id");
          command.logical_request_ids = StringArray(
              Member(message, "logical_request_ids"), "logical_request_ids");
          if (String(Member(message, "mode"), "mode") !=
                  ModeName(command_.mode) ||
              models_.find(command.model_id) == models_.end()) {
            throw std::runtime_error("online batch names an invalid mode or model");
          }
          std::size_t queue_position = 0;
          {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            ResidentModel& model = models_.at(command.model_id);
            if (drain_requested_) {
              throw std::runtime_error("online batch arrived after drain");
            }
            if (queue_.size() >= command_.max_batches * models_.size()) {
              throw std::runtime_error("online worker command queue is full");
            }
            if (!batch_ids_.insert(command.batch_id).second ||
                !native_request_ids_.insert(command.native_request_id).second) {
              throw std::runtime_error("online batch identity is duplicated");
            }
            if (++model.accepted_batches > command_.max_batches) {
              throw std::runtime_error("online model batch capacity is exhausted");
            }
            queue_position = queue_.size() + active_batch_count_.load();
          }
          command.worker_receive_ns = NowNanoseconds();
          std::ostringstream accepted;
          accepted << "\"command_sequence\":" << sequence
                   << ",\"batch_id\":" << JsonString(command.batch_id)
                   << ",\"worker_receive_ns\":"
                   << JsonString(std::to_string(command.worker_receive_ns))
                   << ",\"queue_position\":" << queue_position;
          Send("accepted", accepted.str());
          {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            queue_.push_back(std::move(command));
          }
          queue_condition_.notify_one();
          if (command_.mode != SessionMode::kAdaptive &&
              command_.mode != SessionMode::kCoarseTimeshare &&
              command_.mode != SessionMode::kSpatialQuota) {
            SendState();
          }
        } else if (type == "drain") {
          {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            if (drain_requested_) {
              throw std::runtime_error("online drain is duplicated");
            }
            drain_requested_ = true;
            drain_command_sequence_ = sequence;
          }
          queue_condition_.notify_one();
          if (command_.mode != SessionMode::kAdaptive &&
              command_.mode != SessionMode::kCoarseTimeshare &&
              command_.mode != SessionMode::kSpatialQuota) {
            SendState();
          }
        } else if (type == "stop") {
          {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            if (!drained_) {
              throw std::runtime_error("online stop arrived before drained");
            }
            stop_requested_ = true;
            stop_command_sequence_ = sequence;
          }
          queue_condition_.notify_one();
          return;
        } else {
          throw std::runtime_error("online command type is unsupported");
        }
      }
    } catch (const std::exception& error) {
      {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        fatal_.store(true);
        failure_ = error.what();
      }
      SendError("protocol_error", error.what());
      queue_condition_.notify_one();
    }
  }

  void SendBatchStarted(const BatchCommand& command,
                        std::uint64_t dispatch_ns) {
    std::ostringstream started;
    started << "\"command_sequence\":" << command.command_sequence
            << ",\"batch_id\":" << JsonString(command.batch_id)
            << ",\"model_id\":" << JsonString(command.model_id)
            << ",\"cpu_dispatch_ns\":"
            << JsonString(std::to_string(dispatch_ns));
    Send("batch_started", started.str());
  }

  void SendBatchCompleted(const BatchCommand& command,
                          const RequestTimingRecord& timing,
                          std::uint64_t dispatch_ns,
                          std::string_view execution_path,
                          std::uint32_t split_kernel) {
    const std::uint64_t finish_ns = NowNanoseconds();
    const double gpu_elapsed_us =
        timing.restricted_gpu_us + timing.unrestricted_gpu_us;
    const std::uint64_t gpu_begin_estimate_ns =
        gpu_elapsed_us * 1000.0 >= static_cast<double>(finish_ns)
            ? 0
            : finish_ns - static_cast<std::uint64_t>(gpu_elapsed_us * 1000.0);
    std::ostringstream completed;
    completed << "\"command_sequence\":" << command.command_sequence
              << ",\"batch_id\":" << JsonString(command.batch_id)
              << ",\"model_id\":" << JsonString(command.model_id)
              << ",\"native_request_id\":" << command.native_request_id
              << ",\"logical_request_ids\":"
              << StringArrayJson(command.logical_request_ids)
              << ",\"cpu_dispatch_ns\":"
              << JsonString(std::to_string(dispatch_ns))
              << ",\"worker_finish_ns\":"
              << JsonString(std::to_string(finish_ns))
              << ",\"gpu_interval_begin_estimate_ns\":"
              << JsonString(std::to_string(gpu_begin_estimate_ns))
              << ",\"gpu_clock_correlation\":"
                 "\"host_finish_minus_cuda_event_elapsed\""
              << ",\"native_service_us\":" << timing.service_wall_us
              << ",\"restricted_gpu_us\":" << timing.restricted_gpu_us
              << ",\"unrestricted_gpu_us\":"
              << timing.unrestricted_gpu_us
              << ",\"gpu_elapsed_us\":" << gpu_elapsed_us
              << ",\"execution_path\":" << JsonString(execution_path)
              << ",\"split_kernel\":" << split_kernel
              << ",\"complete\":" << (timing.complete ? "true" : "false");
    Send("batch_completed", completed.str());
    ++completed_batches_;
  }

  void CompleteDrain() {
    ValidateOutputs();
    WriteAudits();
    {
      std::lock_guard<std::mutex> lock(queue_mutex_);
      drained_ = true;
    }
    std::ostringstream body;
    body << "\"command_sequence\":" << drain_command_sequence_
         << ",\"completed_batches\":" << completed_batches_;
    Send("drained", body.str());
  }

  bool HasAdaptiveContention() {
    std::set<std::string> model_ids;
    for (const auto& [model_id, unused] : active_by_model_) {
      (void)unused;
      model_ids.insert(model_id);
    }
    std::lock_guard<std::mutex> lock(queue_mutex_);
    for (const BatchCommand& command : queue_) {
      model_ids.insert(command.model_id);
      if (model_ids.size() >= 2) return true;
    }
    return false;
  }

  double CumulativeFraction(const ResidentModel& model, std::uint32_t sm,
                            std::uint32_t kernel) const {
    if (kernel > model.kernel_count) {
      throw std::logic_error("online cumulative kernel is out of range");
    }
    const auto profile = model.cumulative_p95_fraction_by_sm.find(sm);
    if (profile != model.cumulative_p95_fraction_by_sm.end()) {
      return profile->second.at(kernel);
    }
    return static_cast<double>(kernel) /
           static_cast<double>(model.kernel_count);
  }

  double RestrictedFraction(const ResidentModel& model,
                            const BatchCommand& command,
                            std::uint32_t split) const {
    return CumulativeFraction(model, command.requested_sm, split);
  }

  double UnrestrictedFraction(const ResidentModel& model,
                              std::uint32_t split) const {
    return CumulativeFraction(model, model.physical_sm, split);
  }

  double PredictedSplitServiceUs(const ResidentModel& model,
                                 const BatchCommand& command,
                                 std::uint32_t split) const {
    return command.predicted_service_us *
               RestrictedFraction(model, command, split) +
           command.unrestricted_service_us *
               (1.0 - UnrestrictedFraction(model, split));
  }

  std::vector<std::uint32_t> CandidateSplitKernels(
      const ResidentModel& model, const BatchCommand& command) const {
    std::vector<std::uint32_t> candidates;
    const auto profile =
        model.cumulative_p95_fraction_by_sm.find(command.requested_sm);
    for (const double target : {0.25, 0.50}) {
      std::uint32_t candidate = 0;
      if (profile == model.cumulative_p95_fraction_by_sm.end()) {
        candidate = static_cast<std::uint32_t>(
            static_cast<double>(model.kernel_count) * target);
      } else {
        const auto found = std::lower_bound(profile->second.begin() + 1,
                                            profile->second.end(), target);
        candidate = static_cast<std::uint32_t>(
            std::distance(profile->second.begin(), found));
      }
      candidate = std::clamp(candidate, 1U, model.kernel_count - 1U);
      if (std::find(candidates.begin(), candidates.end(), candidate) ==
          candidates.end()) {
        candidates.push_back(candidate);
      }
    }
    return candidates;
  }

  std::uint32_t SelectUnrestrictedChunkKernels(
      const ResidentModel& model, const ActiveRequest& active,
      std::uint64_t now_ns, bool has_competitor) const {
    if (active.unrestricted_cursor >= model.kernel_count) {
      throw std::logic_error("unrestricted cursor is already complete");
    }
    if (!has_competitor) {
      return model.kernel_count - active.unrestricted_cursor;
    }
    const auto profile =
        model.cumulative_p95_fraction_by_sm.find(model.physical_sm);
    if (profile == model.cumulative_p95_fraction_by_sm.end()) {
      return std::min<std::uint32_t>(32U,
                                     model.kernel_count -
                                         active.unrestricted_cursor);
    }
    const double current = profile->second.at(active.unrestricted_cursor);
    const double remaining_us = active.command.unrestricted_service_us *
                                (1.0 - current);
    const double time_to_deadline_us =
        active.command.absolute_deadline_ns > now_ns
            ? static_cast<double>(active.command.absolute_deadline_ns - now_ns) /
                  1000.0
            : 0.0;
    const double slack_us = time_to_deadline_us - remaining_us;
    const bool coalesce_tail =
        remaining_us <= kUnrestrictedTailCoalesceUs ||
        slack_us <= kSplitHandoffReserveUs;
    const double target =
        coalesce_tail
            ? 1.0
            : std::min(1.0, current + kUnrestrictedQuantumUs /
                                        active.command.unrestricted_service_us);
    const auto found = std::lower_bound(
        profile->second.begin() + active.unrestricted_cursor + 1,
        profile->second.end(), target);
    const std::uint32_t end = std::clamp(
        static_cast<std::uint32_t>(
            std::distance(profile->second.begin(), found)),
        active.unrestricted_cursor + 1U, model.kernel_count);
    return end - active.unrestricted_cursor;
  }

  void UpdateUnrestrictedRemaining(const ResidentModel& model,
                                   ActiveRequest* active) const {
    active->predicted_remaining_us =
        active->command.unrestricted_service_us *
        (1.0 - UnrestrictedFraction(model, active->unrestricted_cursor));
  }

  bool HasImminentUnrestrictedCompetitor(
      const ActiveRequest& selected, std::uint64_t now_ns) const {
    const double selected_finish_us =
        selected.predicted_remaining_us * kSplitPredictionGuard;
    for (const auto& [unused, active] : active_by_model_) {
      (void)unused;
      if (active.command.batch_id == selected.command.batch_id) continue;
      if (active.phase == ActivePhase::kWaitingUnrestricted) return true;
      if (active.phase != ActivePhase::kRestrictedPrefix) continue;
      const ResidentModel& model = models_.at(active.command.model_id);
      const double predicted_prefix_us =
          active.command.predicted_service_us *
          RestrictedFraction(model, active.command, active.split_kernel);
      const double elapsed_us =
          now_ns > active.dispatch_ns
              ? static_cast<double>(now_ns - active.dispatch_ns) / 1000.0
              : 0.0;
      const double remaining_prefix_us =
          std::max(0.0, predicted_prefix_us - elapsed_us);
      if (remaining_prefix_us < selected_finish_us) return true;
    }
    return false;
  }

  std::optional<BatchCommand> PopAdaptiveCommand(
      bool restricted, std::uint64_t now_ns,
      std::uint32_t restricted_sm_limit =
          std::numeric_limits<std::uint32_t>::max()) {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    const std::uint32_t effective_restricted_limit =
        std::min(physical_sm_, restricted_sm_limit);
    auto selected = queue_.end();
    for (auto row = queue_.begin(); row != queue_.end(); ++row) {
      if (active_by_model_.find(row->model_id) != active_by_model_.end()) {
        continue;
      }
      if (restricted &&
          (row->requested_sm == 0 ||
           restricted_sm_in_use_ + row->requested_sm >
               effective_restricted_limit)) {
        continue;
      }
      if (restricted) {
        const ResidentModel& model = models_.at(row->model_id);
        const std::uint32_t split = SelectSplitKernel(model, *row, now_ns);
        double required_us = PredictedSplitServiceUs(model, *row, split);
        for (const auto& [unused, active] : active_by_model_) {
          (void)unused;
          if (active.phase == ActivePhase::kRestrictedPrefix) {
            const ResidentModel& active_model = models_.at(active.command.model_id);
            required_us += active.command.unrestricted_service_us *
                           (1.0 - UnrestrictedFraction(
                                      active_model, active.split_kernel));
          } else {
            required_us += active.predicted_remaining_us;
          }
        }
        required_us = required_us *
                          (active_by_model_.empty() ? 1.15 : 1.05) +
                      kSplitHandoffReserveUs;
        const long double predicted_finish_ns =
            static_cast<long double>(now_ns) + required_us * 1000.0L;
        if (predicted_finish_ns >=
            static_cast<long double>(row->absolute_deadline_ns)) {
          continue;
        }
      }
      if (selected == queue_.end() ||
          std::tie(row->absolute_deadline_ns, row->worker_receive_ns,
                   row->command_sequence) <
              std::tie(selected->absolute_deadline_ns,
                       selected->worker_receive_ns,
                       selected->command_sequence)) {
        selected = row;
      }
    }
    if (selected == queue_.end()) return std::nullopt;
    BatchCommand result = std::move(*selected);
    queue_.erase(selected);
    return result;
  }

  bool UnrestrictedLeaseHasAdmissionSlack(std::uint64_t now_ns) const {
    for (const auto& [unused, active] : active_by_model_) {
      (void)unused;
      if (active.command.batch_id != unrestricted_lease_batch_id_) continue;
      const double guarded_remaining_us =
          active.predicted_remaining_us * kConcurrentAdmissionGuard +
          kSplitHandoffReserveUs;
      const long double guarded_finish_ns =
          static_cast<long double>(now_ns) + guarded_remaining_us * 1000.0L;
      return guarded_finish_ns <
             static_cast<long double>(active.command.absolute_deadline_ns);
    }
    throw std::logic_error("unrestricted lease owner is not active");
  }

  std::uint32_t SelectSplitKernel(const ResidentModel& model,
                                  const BatchCommand& command,
                                  std::uint64_t now_ns) const {
    if (command_.mode == SessionMode::kCoarseTimeshare) {
      return std::max(1U, model.kernel_count - 1U);
    }
    const std::vector<std::uint32_t> candidates =
        CandidateSplitKernels(model, command);
    std::uint32_t best = candidates.front();
    auto score = [&](std::uint32_t split) {
      const double predicted_us =
          PredictedSplitServiceUs(model, command, split);
      const long double completion_ns =
          static_cast<long double>(now_ns) +
          (predicted_us * kSplitPredictionGuard + kSplitHandoffReserveUs) *
              1000.0L;
      const long double lateness_ns = std::max(
          0.0L,
          completion_ns - static_cast<long double>(command.absolute_deadline_ns));
      const int miss = lateness_ns > 0.0L ? 1 : 0;
      const double restricted_fraction =
          RestrictedFraction(model, command, split);
      return std::tuple<int, long double, double, double, std::uint32_t>{
          miss, lateness_ns,
          miss == 0 ? -restricted_fraction : predicted_us,
          predicted_us, split};
    };
    auto best_score = score(best);
    for (const std::uint32_t candidate : candidates) {
      const auto candidate_score = score(candidate);
      if (candidate_score < best_score) {
        best = candidate;
        best_score = candidate_score;
      }
    }
    return best;
  }

  void StartAdaptiveFast(BatchCommand command) {
    ResidentModel& model = models_.at(command.model_id);
    ActiveRequest active;
    active.command = std::move(command);
    active.phase = ActivePhase::kUnrestrictedFull;
    active.dispatch_ns = NowNanoseconds();
    active.predicted_remaining_us = active.command.unrestricted_service_us;
    active.execution_path =
        command_.mode == SessionMode::kCoarseTimeshare
            ? "coarse_unrestricted_epoch"
            : "unrestricted_fast";
    active.request = model.executor->BeginRequest(active.command.native_request_id);
    active.nsp_squad = model.executor->SubmitNspSquad(
        active.request, {0, model.kernel_count});
    const std::string batch_id = active.command.batch_id;
    const std::uint64_t dispatch_ns = active.dispatch_ns;
    const BatchCommand started = active.command;
    const std::string model_id = active.command.model_id;
    if (!active_by_model_.emplace(model_id, std::move(active)).second) {
      throw std::logic_error("adaptive model already has an active request");
    }
    unrestricted_lease_batch_id_ = batch_id;
    active_batch_count_.fetch_add(1);
    ++fast_path_requests_;
    maximum_concurrent_models_ = std::max(
        maximum_concurrent_models_, active_by_model_.size());
    SendBatchStarted(started, dispatch_ns);
  }

  void StartAdaptiveRestricted(BatchCommand command) {
    ResidentModel& model = models_.at(command.model_id);
    ActiveRequest active;
    active.command = std::move(command);
    active.phase = ActivePhase::kRestrictedPrefix;
    active.dispatch_ns = NowNanoseconds();
    active.restricted_index = SelectedContext(model, active.command.requested_sm);
    active.split_kernel = SelectSplitKernel(model, active.command,
                                            active.dispatch_ns);
    active.unrestricted_cursor = active.split_kernel;
    active.predicted_remaining_us = PredictedSplitServiceUs(
        model, active.command, active.split_kernel);
    active.execution_path =
        command_.mode == SessionMode::kCoarseTimeshare
            ? "coarse_restricted_epoch"
            : "restricted_prefix_unrestricted_suffix";
    active.generation = model.executor->BeginRestrictedPrefix(
        active.command.native_request_id, active.restricted_index,
        active.split_kernel);
    const std::uint32_t requested_sm = active.command.requested_sm;
    const std::uint64_t dispatch_ns = active.dispatch_ns;
    const BatchCommand started = active.command;
    const std::string model_id = active.command.model_id;
    if (!active_by_model_.emplace(model_id, std::move(active)).second) {
      throw std::logic_error("adaptive model already has an active request");
    }
    restricted_sm_in_use_ += requested_sm;
    active_batch_count_.fetch_add(1);
    ++switched_requests_;
    maximum_concurrent_models_ = std::max(
        maximum_concurrent_models_, active_by_model_.size());
    SendBatchStarted(started, dispatch_ns);
  }

  bool SubmitNextUnrestrictedLease(std::uint64_t now_ns) {
    if (!unrestricted_lease_batch_id_.empty()) return false;
    auto selected = active_by_model_.end();
    std::size_t waiting_count = 0;
    for (auto row = active_by_model_.begin(); row != active_by_model_.end(); ++row) {
      if (row->second.phase != ActivePhase::kWaitingUnrestricted) continue;
      ++waiting_count;
      const long double completion_ns =
          static_cast<long double>(now_ns) +
          row->second.predicted_remaining_us * 1000.0L;
      const long double slack_ns =
          static_cast<long double>(row->second.command.absolute_deadline_ns) -
          completion_ns;
      const long double age_ns =
          static_cast<long double>(now_ns - row->second.command.worker_receive_ns);
      const auto rank = std::tuple<bool, long double, long double, std::uint64_t>{
          slack_ns >= 0.0L, slack_ns, -age_ns,
          row->second.command.command_sequence};
      if (selected == active_by_model_.end()) {
        selected = row;
        continue;
      }
      const long double selected_completion_ns =
          static_cast<long double>(now_ns) +
          selected->second.predicted_remaining_us * 1000.0L;
      const long double selected_slack_ns =
          static_cast<long double>(selected->second.command.absolute_deadline_ns) -
          selected_completion_ns;
      const long double selected_age_ns = static_cast<long double>(
          now_ns - selected->second.command.worker_receive_ns);
      const auto selected_rank =
          std::tuple<bool, long double, long double, std::uint64_t>{
              selected_slack_ns >= 0.0L, selected_slack_ns,
              -selected_age_ns, selected->second.command.command_sequence};
      if (rank < selected_rank) selected = row;
    }
    if (selected == active_by_model_.end()) return false;
    ResidentModel& model = models_.at(selected->first);
    const bool has_waiting_competitor = waiting_count > 1U;
    const bool has_imminent_competitor =
        !has_waiting_competitor &&
        HasImminentUnrestrictedCompetitor(selected->second, now_ns);
    const bool has_competitor =
        has_waiting_competitor || has_imminent_competitor;
    selected->second.unrestricted_chunk_kernels =
        SelectUnrestrictedChunkKernels(model, selected->second, now_ns,
                                       has_competitor);
    model.executor->SubmitUnrestrictedSquad(
        selected->second.generation,
        selected->second.unrestricted_chunk_kernels);
    selected->second.phase = ActivePhase::kUnrestrictedSuffix;
    unrestricted_lease_batch_id_ = selected->second.command.batch_id;
    ++unrestricted_lease_handoffs_;
    ++unrestricted_chunks_;
    if (has_competitor) ++unrestricted_contended_chunks_;
    if (has_imminent_competitor) {
      ++unrestricted_imminent_competitor_chunks_;
    }
    return true;
  }

  bool PollAdaptiveRequests() {
    bool transitioned = false;
    for (auto row = active_by_model_.begin(); row != active_by_model_.end();) {
      ActiveRequest& active = row->second;
      ResidentModel& model = models_.at(row->first);
      std::optional<RequestTimingRecord> completed;
      if (active.phase == ActivePhase::kUnrestrictedFull) {
        if (model.executor->PollNspSquad(active.nsp_squad)) {
          completed = model.executor->FinishRequest(active.request);
        }
      } else if (active.phase == ActivePhase::kRestrictedPrefix) {
        if (model.executor->PollRestrictedPrefix(active.generation)) {
          if (restricted_sm_in_use_ < active.command.requested_sm) {
            throw std::logic_error("restricted SM accounting underflow");
          }
          restricted_sm_in_use_ -= active.command.requested_sm;
          active.phase = ActivePhase::kWaitingUnrestricted;
          UpdateUnrestrictedRemaining(model, &active);
          transitioned = true;
        }
      } else if (active.phase == ActivePhase::kUnrestrictedSuffix) {
        if (model.executor->PollUnrestrictedSquad(active.generation)) {
          active.unrestricted_cursor = std::min(
              model.kernel_count,
              active.unrestricted_cursor + active.unrestricted_chunk_kernels);
          active.unrestricted_chunk_kernels = 0;
          if (model.executor->HasMore(active.generation)) {
            if (unrestricted_lease_batch_id_ != active.command.batch_id) {
              throw std::logic_error("unrestricted lease ownership differs");
            }
            unrestricted_lease_batch_id_.clear();
            active.phase = ActivePhase::kWaitingUnrestricted;
            UpdateUnrestrictedRemaining(model, &active);
            transitioned = true;
          } else {
            completed = model.executor->Finish(active.generation);
          }
        }
      }
      if (!completed.has_value()) {
        ++row;
        continue;
      }
      if (unrestricted_lease_batch_id_ == active.command.batch_id) {
        unrestricted_lease_batch_id_.clear();
      }
      SendBatchCompleted(active.command, *completed, active.dispatch_ns,
                         active.execution_path, active.split_kernel);
      active_batch_count_.fetch_sub(1);
      row = active_by_model_.erase(row);
      transitioned = true;
    }
    return transitioned;
  }

  bool ScheduleAdaptive(std::uint64_t now_ns) {
    bool transitioned = PollAdaptiveRequests();
    if (SubmitNextUnrestrictedLease(now_ns)) transitioned = true;
    if (!unrestricted_lease_batch_id_.empty()) {
      if (!UnrestrictedLeaseHasAdmissionSlack(now_ns)) return transitioned;
      const std::uint32_t concurrent_restricted_limit = physical_sm_ / 2U;
      while (true) {
        std::optional<BatchCommand> command =
            PopAdaptiveCommand(true, now_ns, concurrent_restricted_limit);
        if (!command.has_value()) break;
        StartAdaptiveRestricted(std::move(*command));
        ++restricted_admissions_during_unrestricted_;
        transitioned = true;
        if (restricted_sm_in_use_ >= concurrent_restricted_limit) break;
      }
      return transitioned;
    }

    if (active_by_model_.empty() && !HasAdaptiveContention()) {
      std::optional<BatchCommand> command = PopAdaptiveCommand(false, now_ns);
      if (command.has_value()) {
        StartAdaptiveFast(std::move(*command));
        return true;
      }
      return transitioned;
    }
    if (!HasAdaptiveContention()) return transitioned;
    while (true) {
      std::optional<BatchCommand> command = PopAdaptiveCommand(true, now_ns);
      if (!command.has_value()) break;
      StartAdaptiveRestricted(std::move(*command));
      transitioned = true;
      if (restricted_sm_in_use_ >= physical_sm_) break;
    }
    if (active_by_model_.empty()) {
      std::optional<BatchCommand> command = PopAdaptiveCommand(false, now_ns);
      if (command.has_value()) {
        StartAdaptiveFast(std::move(*command));
        transitioned = true;
      }
    }
    return transitioned;
  }

  void AdaptiveOwnerLoop() {
    std::uint64_t next_state_ns = NowNanoseconds();
    while (true) {
      bool stop = false;
      bool should_drain = false;
      {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        stop = fatal_.load() || stop_requested_;
        should_drain = drain_requested_ && !drained_ && queue_.empty() &&
                       active_by_model_.empty();
      }
      if (stop) break;
      try {
        bool transitioned = ScheduleAdaptive(NowNanoseconds());
        if (should_drain && active_by_model_.empty()) {
          CompleteDrain();
          transitioned = true;
        }
        const std::uint64_t now_ns = NowNanoseconds();
        if (transitioned || now_ns >= next_state_ns) {
          SendState();
          next_state_ns = now_ns +
                          static_cast<std::uint64_t>(command_.state_epoch_us) *
                              1000ULL;
        }
        if (!transitioned) {
          std::unique_lock<std::mutex> lock(queue_mutex_);
          queue_condition_.wait_for(lock, std::chrono::microseconds(50));
        }
      } catch (const std::exception& error) {
        SendError("native_execution_error", error.what());
        {
          std::lock_guard<std::mutex> lock(queue_mutex_);
          failure_ = error.what();
        }
        fatal_.store(true);
        queue_condition_.notify_one();
      }
    }
  }

  std::optional<BatchCommand> PopSpatialQuotaCommand() {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    auto selected = queue_.end();
    for (auto row = queue_.begin(); row != queue_.end(); ++row) {
      if (active_by_model_.find(row->model_id) != active_by_model_.end() ||
          row->requested_sm == 0 ||
          restricted_sm_in_use_ + row->requested_sm > physical_sm_) {
        continue;
      }
      if (selected == queue_.end() ||
          std::tie(row->absolute_deadline_ns, row->worker_receive_ns,
                   row->command_sequence) <
              std::tie(selected->absolute_deadline_ns,
                       selected->worker_receive_ns,
                       selected->command_sequence)) {
        selected = row;
      }
    }
    if (selected == queue_.end()) return std::nullopt;
    BatchCommand result = std::move(*selected);
    queue_.erase(selected);
    return result;
  }

  void StartSpatialQuota(BatchCommand command) {
    ResidentModel& model = models_.at(command.model_id);
    ActiveRequest active;
    active.command = std::move(command);
    active.phase = ActivePhase::kSpatialQuotaFull;
    active.dispatch_ns = NowNanoseconds();
    active.restricted_index = SelectedContext(
        model, active.command.requested_sm);
    active.predicted_remaining_us = active.command.predicted_service_us;
    active.execution_path = "spatial_quota_full";
    active.request = model.executor->BeginRequest(
        active.command.native_request_id);
    model.executor->SubmitRestrictedRange(
        active.request, 0, model.kernel_count, active.restricted_index);
    const std::uint32_t requested_sm = active.command.requested_sm;
    const std::uint64_t dispatch_ns = active.dispatch_ns;
    const BatchCommand started = active.command;
    const std::string model_id = active.command.model_id;
    if (!active_by_model_.emplace(model_id, std::move(active)).second) {
      throw std::logic_error("spatial-quota model already has an active request");
    }
    restricted_sm_in_use_ += requested_sm;
    active_batch_count_.fetch_add(1);
    ++spatial_quota_requests_;
    maximum_concurrent_models_ = std::max(
        maximum_concurrent_models_, active_by_model_.size());
    SendBatchStarted(started, dispatch_ns);
  }

  bool PollSpatialQuotaRequests() {
    bool transitioned = false;
    for (auto row = active_by_model_.begin(); row != active_by_model_.end();) {
      ActiveRequest& active = row->second;
      ResidentModel& model = models_.at(row->first);
      if (active.phase != ActivePhase::kSpatialQuotaFull) {
        throw std::logic_error("spatial-quota worker owns a non-spatial request");
      }
      if (!model.executor->PollRestrictedRange(active.request)) {
        ++row;
        continue;
      }
      const RequestTimingRecord completed =
          model.executor->FinishRequest(active.request);
      if (restricted_sm_in_use_ < active.command.requested_sm) {
        throw std::logic_error("spatial-quota SM accounting underflow");
      }
      restricted_sm_in_use_ -= active.command.requested_sm;
      SendBatchCompleted(active.command, completed, active.dispatch_ns,
                         active.execution_path, 0);
      active_batch_count_.fetch_sub(1);
      row = active_by_model_.erase(row);
      transitioned = true;
    }
    return transitioned;
  }

  bool ScheduleSpatialQuota() {
    bool transitioned = PollSpatialQuotaRequests();
    while (true) {
      std::optional<BatchCommand> command = PopSpatialQuotaCommand();
      if (!command.has_value()) break;
      StartSpatialQuota(std::move(*command));
      transitioned = true;
      if (restricted_sm_in_use_ >= physical_sm_) break;
    }
    return transitioned;
  }

  void SpatialQuotaOwnerLoop() {
    std::uint64_t next_state_ns = NowNanoseconds();
    while (true) {
      bool stop = false;
      bool should_drain = false;
      {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        stop = fatal_.load() || stop_requested_;
        should_drain = drain_requested_ && !drained_ && queue_.empty() &&
                       active_by_model_.empty();
      }
      if (stop) break;
      try {
        bool transitioned = ScheduleSpatialQuota();
        if (should_drain && active_by_model_.empty()) {
          CompleteDrain();
          transitioned = true;
        }
        const std::uint64_t now_ns = NowNanoseconds();
        if (transitioned || now_ns >= next_state_ns) {
          SendState();
          next_state_ns = now_ns +
                          static_cast<std::uint64_t>(command_.state_epoch_us) *
                              1000ULL;
        }
        if (!transitioned) {
          std::unique_lock<std::mutex> lock(queue_mutex_);
          queue_condition_.wait_for(lock, std::chrono::microseconds(50));
        }
      } catch (const std::exception& error) {
        SendError("native_execution_error", error.what());
        {
          std::lock_guard<std::mutex> lock(queue_mutex_);
          failure_ = error.what();
        }
        fatal_.store(true);
        queue_condition_.notify_one();
      }
    }
  }

  void SerializedOwnerLoop() {
    while (true) {
      BatchCommand command;
      bool have_command = false;
      bool should_drain = false;
      bool publish_state = false;
      {
        std::unique_lock<std::mutex> lock(queue_mutex_);
        publish_state = !queue_condition_.wait_for(
            lock, std::chrono::microseconds(command_.state_epoch_us), [&]() {
          return fatal_.load() || stop_requested_ || !queue_.empty() ||
                 (drain_requested_ && !drained_ &&
                  !serialized_active_.has_value());
        });
        if (publish_state) {
          // Send outside the state lock.
        } else
        if (fatal_.load() || stop_requested_) break;
        if (!publish_state && !queue_.empty()) {
          command = std::move(queue_.front());
          queue_.pop_front();
          serialized_active_ = command;
          active_batch_count_.store(1);
          have_command = true;
        } else if (!publish_state && drain_requested_ && !drained_ &&
                   !serialized_active_.has_value()) {
          should_drain = true;
        }
      }
      if (publish_state) {
        SendState();
        continue;
      }
      if (should_drain) {
        try {
          CompleteDrain();
        } catch (const std::exception& error) {
          SendError("drain_validation_error", error.what(),
                    drain_command_sequence_);
          {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            failure_ = error.what();
          }
          fatal_.store(true);
          queue_condition_.notify_one();
        }
        continue;
      }
      if (!have_command) continue;
      try {
        ResidentModel& model = models_.at(command.model_id);
        const std::uint64_t dispatch_ns = NowNanoseconds();
        {
          std::lock_guard<std::mutex> lock(queue_mutex_);
          serialized_dispatch_ns_ = dispatch_ns;
        }
        SendBatchStarted(command, dispatch_ns);
        const RequestTimingRecord timing = Execute(
            model, command.native_request_id, command.requested_sm);
        const std::string_view execution_path =
            command_.mode == SessionMode::kExclusive
                ? "exclusive_full"
                : "restricted_full";
        SendBatchCompleted(command, timing, dispatch_ns, execution_path, 0);
        {
          std::lock_guard<std::mutex> lock(queue_mutex_);
          serialized_active_.reset();
          serialized_dispatch_ns_ = 0;
          active_batch_count_.store(0);
        }
        queue_condition_.notify_one();
        SendState();
      } catch (const std::exception& error) {
        SendError("native_execution_error", error.what(),
                  command.command_sequence, command.batch_id);
        {
          std::lock_guard<std::mutex> lock(queue_mutex_);
          serialized_active_.reset();
          serialized_dispatch_ns_ = 0;
          active_batch_count_.store(0);
          failure_ = error.what();
        }
        fatal_.store(true);
        queue_condition_.notify_one();
      }
    }
  }

  void OwnerLoop() {
    if (command_.mode == SessionMode::kAdaptive ||
        command_.mode == SessionMode::kCoarseTimeshare) {
      AdaptiveOwnerLoop();
    } else if (command_.mode == SessionMode::kSpatialQuota) {
      SpatialQuotaOwnerLoop();
    } else {
      SerializedOwnerLoop();
    }
  }

  void ValidateOutputs() {
    for (auto& [model_id, model] : models_) {
      if (!model.executor->OutputMatchesReference()) {
        throw std::runtime_error("online output validation failed for " + model_id);
      }
    }
  }

  void WriteAudits() {
    if (audits_written_) return;
    std::size_t index = 0;
    for (const auto& [unused, model] : models_) {
      (void)unused;
      WriteText(command_.audit_directory /
                    ("executor_audit_" + std::to_string(index++) + ".json"),
                model.executor->AuditJson());
    }
    const std::size_t profile_driven_models =
        static_cast<std::size_t>(std::count_if(
            models_.begin(), models_.end(), [](const auto& row) {
              return row.second.profile_driven;
            }));
    std::ostringstream summary;
    summary << "{\"schema_version\":1,\"kind\":"
               "\"costm_native_online_worker\",\"session_id\":"
            << JsonString(command_.session_id) << ",\"worker_id\":"
            << JsonString(command_.worker_id) << ",\"device\":"
            << command_.device << ",\"physical_device\":"
            << command_.physical_device << ",\"mode\":"
            << JsonString(ModeName(command_.mode))
            << ",\"profile_driven_models\":" << profile_driven_models
            << ",\"completed_batches\":" << completed_batches_
            << ",\"fast_path_requests\":" << fast_path_requests_
            << ",\"switched_requests\":" << switched_requests_
            << ",\"maximum_concurrent_models\":"
            << maximum_concurrent_models_
            << ",\"unrestricted_lease_handoffs\":"
            << unrestricted_lease_handoffs_
            << ",\"unrestricted_chunks\":" << unrestricted_chunks_
            << ",\"unrestricted_contended_chunks\":"
            << unrestricted_contended_chunks_
            << ",\"unrestricted_imminent_competitor_chunks\":"
            << unrestricted_imminent_competitor_chunks_
            << ",\"restricted_admissions_during_unrestricted\":"
            << restricted_admissions_during_unrestricted_
            << ",\"spatial_quota_requests\":"
            << spatial_quota_requests_
            << ",\"fatal\":" << (fatal_.load() ? "true" : "false")
            << ",\"failure\":"
            << (failure_.empty() ? "null" : JsonString(failure_)) << '}';
    WriteText(command_.audit_directory / "worker_summary.json", summary.str());
    audits_written_ = true;
  }

  CommandLine command_;
  std::map<std::string, ResidentModel> models_;
  std::mutex send_mutex_;
  std::uint64_t event_sequence_ = 0;
  std::mutex queue_mutex_;
  std::condition_variable queue_condition_;
  std::deque<BatchCommand> queue_;
  std::set<std::string> batch_ids_;
  std::set<std::uint64_t> native_request_ids_;
  std::map<std::string, ActiveRequest> active_by_model_;
  std::optional<BatchCommand> serialized_active_;
  std::uint64_t serialized_dispatch_ns_ = 0;
  std::atomic<std::size_t> active_batch_count_{0};
  std::uint32_t physical_sm_ = 0;
  std::uint32_t restricted_sm_in_use_ = 0;
  std::string unrestricted_lease_batch_id_;
  std::thread reader_;
  std::atomic<bool> fatal_{false};
  bool drain_requested_ = false;
  bool drained_ = false;
  bool stop_requested_ = false;
  bool audits_written_ = false;
  std::uint64_t drain_command_sequence_ = 0;
  std::uint64_t stop_command_sequence_ = 0;
  std::uint64_t completed_batches_ = 0;
  std::uint64_t fast_path_requests_ = 0;
  std::uint64_t switched_requests_ = 0;
  std::uint64_t unrestricted_lease_handoffs_ = 0;
  std::uint64_t unrestricted_chunks_ = 0;
  std::uint64_t unrestricted_contended_chunks_ = 0;
  std::uint64_t unrestricted_imminent_competitor_chunks_ = 0;
  std::uint64_t restricted_admissions_during_unrestricted_ = 0;
  std::uint64_t spatial_quota_requests_ = 0;
  std::size_t maximum_concurrent_models_ = 0;
  std::string failure_;
};

}  // namespace
}  // namespace costm::native::online

int main(int argc, char** argv) {
  try {
    std::signal(SIGPIPE, SIG_IGN);
    auto command = costm::native::online::ParseCommandLine(argc, argv);
    if (command.help) {
      std::cout << costm::native::online::kUsage;
      return 0;
    }
    return costm::native::online::WorkerSession(std::move(command)).Run();
  } catch (const std::exception& error) {
    std::cerr << "online worker error: " << error.what() << '\n';
    return 2;
  }
}
