#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "artifact_loader.h"
#include "benchmark_manager.h"
#include "memory_contract.h"
#include "native_executor.h"
#include "profile_loader.h"

namespace costm::native {
namespace {

ExecutionSample ToExecutionSample(const RequestTimingRecord& timing) {
  return {timing.complete,
          timing.service_wall_us,
          timing.restricted_gpu_us,
          timing.unrestricted_gpu_us,
          timing.restricted_boundary_to_unrestricted_submit_gap_us,
          timing.host_handoff_api_wall_us};
}

bool UsesUnrestrictedOnlyPolicy(BenchmarkExecutionMode mode) {
  return mode == BenchmarkExecutionMode::kUnrestricted ||
         mode == BenchmarkExecutionMode::kPoolPreservingUnrestricted;
}

double LinearPercentile(std::vector<double> values, double quantile) {
  if (values.empty() || !std::isfinite(quantile) || quantile < 0.0 ||
      quantile > 1.0) {
    throw std::invalid_argument("percentile input is invalid");
  }
  std::sort(values.begin(), values.end());
  const double position =
      static_cast<double>(values.size() - 1U) * quantile;
  const std::size_t lower = static_cast<std::size_t>(std::floor(position));
  const std::size_t upper = static_cast<std::size_t>(std::ceil(position));
  const double weight = position - static_cast<double>(lower);
  return values[lower] * (1.0 - weight) + values[upper] * weight;
}

NativeExecutionMode NativeMode(BenchmarkExecutionMode mode) {
  switch (mode) {
    case BenchmarkExecutionMode::kSwitch:
      return NativeExecutionMode::kSwitch;
    case BenchmarkExecutionMode::kAdaptive:
      return NativeExecutionMode::kAdaptive;
    case BenchmarkExecutionMode::kAdaptiveNoSwitch:
      return NativeExecutionMode::kAdaptiveNoSwitch;
    case BenchmarkExecutionMode::kUnrestricted:
      return NativeExecutionMode::kUnrestricted;
    case BenchmarkExecutionMode::kPoolPreservingUnrestricted:
      return NativeExecutionMode::kPoolPreservingUnrestricted;
  }
  throw std::logic_error("benchmark execution mode is invalid");
}

class NativeBenchmarkExecutor final : public BenchmarkExecutor {
 public:
  NativeBenchmarkExecutor(NativeExecutor* executor, BenchmarkExecutionMode mode)
      : executor_(executor), mode_(mode) {
    if (executor_ == nullptr) throw std::invalid_argument("native executor is null");
  }

  ExecutionSample ExecuteWarmup(std::uint64_t request_id) override {
    const std::uint32_t kernel_count =
        static_cast<std::uint32_t>(executor_->plan().kernels().size());
    if (UsesUnrestrictedOnlyPolicy(mode_)) {
      const RequestToken request = executor_->BeginRequest(request_id);
      executor_->SubmitUnrestrictedRange(request, 0, kernel_count);
      while (!executor_->PollUnrestrictedRange(request)) {
        std::this_thread::yield();
      }
      return ToExecutionSample(executor_->FinishRequest(request));
    }
    return ToExecutionSample(
        executor_->RunSquadSwitch(request_id, 0, kernel_count / 2U));
  }

  BenchmarkRequestToken BeginRequest(std::uint64_t request_id) override {
    const RequestToken token = executor_->BeginRequest(request_id);
    return {token.generation, token.request_id};
  }

  void SubmitUnrestrictedRange(BenchmarkRequestToken request,
                               std::uint32_t begin_kernel,
                               std::uint32_t end_kernel) override {
    executor_->SubmitUnrestrictedRange(
        {request.generation, request.request_id}, begin_kernel, end_kernel);
  }

  bool PollUnrestrictedRange(BenchmarkRequestToken request) override {
    return executor_->PollUnrestrictedRange(
        {request.generation, request.request_id});
  }

  BenchmarkNspSquadToken SubmitNspSquad(
      BenchmarkRequestToken request, BenchmarkNspSquad squad) override {
    const NspSquadToken token = executor_->SubmitNspSquad(
        {request.generation, request.request_id},
        {squad.begin_kernel, squad.end_kernel});
    return {{token.request.generation, token.request.request_id},
            token.generation,
            {token.plan.begin_kernel, token.plan.end_kernel}};
  }

  bool PollNspSquad(BenchmarkNspSquadToken squad) override {
    return executor_->PollNspSquad(
        {{squad.request.generation, squad.request.request_id},
         squad.generation,
         {squad.plan.begin_kernel, squad.plan.end_kernel}});
  }

  BenchmarkSquadToken SubmitRestrictedSegment(
      BenchmarkRequestToken request, BenchmarkSquad squad) override {
    const SquadToken token = executor_->SubmitRestrictedSegment(
        {request.generation, request.request_id},
        {squad.begin_kernel, squad.split_kernel, squad.end_kernel,
         squad.restricted_index});
    return {{token.request.generation, token.request.request_id}, token.generation,
            {token.plan.begin_kernel, token.plan.split_kernel,
             token.plan.end_kernel, token.plan.restricted_index}};
  }

  bool PollRestricted(BenchmarkSquadToken squad) override {
    return executor_->PollRestricted(ToNativeSquad(squad));
  }

  bool SubmitUnrestrictedChunk(BenchmarkSquadToken squad,
                               std::uint32_t max_kernels) override {
    return executor_->SubmitUnrestrictedChunk(ToNativeSquad(squad),
                                               max_kernels);
  }

  bool PollUnrestrictedChunk(BenchmarkSquadToken squad) override {
    return executor_->PollUnrestrictedChunk(ToNativeSquad(squad));
  }

  bool RequestHasMore(BenchmarkRequestToken request) const override {
    return executor_->RequestHasMore({request.generation, request.request_id});
  }

  std::uint32_t KernelCursor(BenchmarkRequestToken request) const override {
    return executor_->KernelCursor({request.generation, request.request_id});
  }

  ExecutionSample FinishRequest(BenchmarkRequestToken request) override {
    return ToExecutionSample(
        executor_->FinishRequest({request.generation, request.request_id}));
  }

  bool ValidateOutput() override { return executor_->OutputMatchesReference(); }

  LaunchOverheadCanary ReadLaunchOverheadCanary() override {
    const NativeLaunchOverheadCanary canary =
        executor_->ReadLaunchOverheadCanary();
    return {canary.launch_overhead_us,
            canary.source,
            canary.warmup_sample_count,
            canary.measurement_sample_count,
            canary.measurement_launch_count};
  }

  void ReserveRunEvidence(std::size_t request_capacity,
                          std::size_t squad_capacity) override {
    executor_->ReserveRunEvidence(request_capacity, squad_capacity);
  }

  void ResetRunAudit() override { executor_->ResetRunAudit(); }

  void Poison() noexcept override { executor_->Poison(); }

 private:
  static SquadToken ToNativeSquad(BenchmarkSquadToken squad) {
    return {{squad.request.generation, squad.request.request_id}, squad.generation,
            {squad.plan.begin_kernel, squad.plan.split_kernel,
             squad.plan.end_kernel, squad.plan.restricted_index}};
  }

  NativeExecutor* executor_ = nullptr;
  BenchmarkExecutionMode mode_ = BenchmarkExecutionMode::kSwitch;
};

struct ModelArgument {
  std::uint32_t client_id = 0;
  std::string role;
  std::filesystem::path artifact;
  std::filesystem::path profile;
  std::vector<std::uint32_t> restricted_sms;
  bool isolated_nsp = false;
};

struct CommandLine {
  bool help = false;
  std::filesystem::path arrival;
  std::filesystem::path result_directory;
  std::vector<ModelArgument> models;
  std::uint32_t squad_kernels = 50;
  std::uint32_t max_consecutive_hp_squads = 4;
  std::uint32_t be_only_squad_kernels = 12;
  bool prefer_be_completion = false;
  bool reconfiguration_trace = false;
  bool whole_request_boundary = false;
  bool ddl_aware = false;
  bool bless_paper_objective = false;
  bool host_ordered_handoff = false;
  double max_per_model_nsp_slowdown = 1.0;
  double ddl_multiplier = 3.0;
  bool ddl_multiplier_explicit = false;
  std::uint32_t hp_unrestricted_quantum_us = 2000;
  std::uint32_t be_unrestricted_quantum_us = 500;
  double context_handoff_overhead_us = 0.0;
  std::string context_handoff_overhead_source =
      "median_of_model_warmup_handoff_canary_medians";
  bool auto_calibrate_context_handoff = true;
  bool context_handoff_source_explicit = false;
  double launch_overhead_us = 0.0;
  bool auto_calibrate_launch_overhead = true;
  HpPolicyMode hp_policy = HpPolicyMode::kBinding;
  std::string configured_hp_model_id;
  std::string forced_context_model_id;
  ContextPolicy forced_context_policy = ContextPolicy::kAny;
  std::uint32_t forced_context_sm = 0;
  int device = 0;
  BenchmarkExecutionMode mode = BenchmarkExecutionMode::kSwitch;
};

constexpr std::string_view kUsage =
    "Usage: costm-native --arrival FILE --result-dir DIR \\\n  --model CLIENT,ROLE,ARTIFACT,PROFILE,SM1|SM2|...[,shared|isolated] [--model ...] [options]\n"
    "Options:\n"
    "  --mode unrestricted|pool-unrestricted|switch|adaptive|adaptive-no-switch\n"
    "                       execution mode (default switch)\n"
    "  --arrival FILE       hash-bound arrival CSV with .metadata.json sidecar\n"
    "  --result-dir DIR     new or empty result directory\n"
    "  --model SPEC         one client/model binding; optional scheduling policy\n"
    "                       defaults to shared; isolated is adaptive BE-only\n"
    "  --squad-kernels N    maximum kernels per squad (default 50)\n"
    "  --be-only-kernels N  maximum BE-only squad kernels (default 12)\n"
    "  --prefer-be-completion reserve a feasible completing BE range (default off)\n"
    "  --reconfiguration-trace write per-decision submit timestamps\n"
    "  --whole-request-boundary only reconsider after active requests finish\n"
    "  --bless-paper-objective choose squad makespan without CoSTM's per-model NSP guard\n"
    "  --host-ordered-handoff submit unrestricted suffix after host observes prefix completion\n"
    "  --max-per-model-nsp-slowdown R  bounded CoSTM guard ratio at least 1 (default 1)\n"
    "  --ddl-aware         choose automatic HP from per-model solo-p99 DDL\n"
    "  --ddl-multiplier N  DDL / solo-p99 ratio above 1 (default 3)\n"
    "  --hp-u-quantum-us N  profiled HP unrestricted quantum (default 2000)\n"
    "  --be-u-quantum-us N  profiled BE unrestricted quantum (default 500)\n"
    "  --context-handoff-us auto|N  warmup-calibrated R-to-U prelaunch cost\n"
    "                              (default auto; explicit N defaults to diagnostic)\n"
    "  --context-handoff-source diagnostic|timing-certificate\n"
    "                              provenance of an explicit N value\n"
    "  --launch-overhead-us auto|N  launch cost used by the scheduler\n"
    "                              (default auto; fixed N is for paired A/B)\n"
    "  --max-hp-squads N    consecutive HP squad budget (default 4)\n"
    "  --hp-policy P         binding|none|auto|MODEL_ID (default binding)\n"
    "  --force-context M=C   force MODEL_ID to one SM count or unrestricted\n"
    "  --device N           CUDA device ordinal (default 0)\n"
    "  --help               show this message without initializing CUDA\n"
    "\n"
    "The manager performs 10 warmups per model, uses one open-loop producer and\n"
    "one CUDA owner for all model contexts, then drains to the manifest deadline.\n";

std::string RequireValue(int argc, char** argv, int* index,
                         const std::string& option) {
  if (*index + 1 >= argc) throw std::invalid_argument(option + " requires a value");
  return argv[++*index];
}

template <typename Integer>
Integer ParseInteger(std::string_view value, const char* label) {
  Integer result{};
  const auto [end, error] =
      std::from_chars(value.data(), value.data() + value.size(), result);
  if (error != std::errc{} || end != value.data() + value.size()) {
    throw std::invalid_argument(std::string(label) + " must be an integer");
  }
  return result;
}

double ParseDouble(std::string_view value, const char* label) {
  const std::string token(value);
  char* end = nullptr;
  errno = 0;
  const double result = std::strtod(token.c_str(), &end);
  if (errno != 0 || end != token.c_str() + token.size() ||
      !std::isfinite(result)) {
    throw std::invalid_argument(std::string(label) + " must be finite");
  }
  return result;
}

ModelArgument ParseModelArgument(const std::string& value) {
  std::vector<std::string_view> fields;
  std::size_t begin = 0;
  while (true) {
    const std::size_t comma = value.find(',', begin);
    fields.emplace_back(value.data() + begin,
                        (comma == std::string::npos ? value.size() : comma) - begin);
    if (comma == std::string::npos) break;
    begin = comma + 1;
  }
  if ((fields.size() != 5 && fields.size() != 6) || fields[1].empty() ||
      fields[2].empty()) {
    throw std::invalid_argument(
        "--model must be CLIENT,ROLE,ARTIFACT,PROFILE,SM1|SM2|..."
        "[,shared|isolated]");
  }
  ModelArgument result;
  result.client_id = ParseInteger<std::uint32_t>(fields[0], "model client ID");
  result.role = fields[1];
  if (result.role != "HP" && result.role != "BE") {
    throw std::invalid_argument("model role must be HP or BE");
  }
  result.artifact = std::string(fields[2]);
  result.profile = std::string(fields[3]);
  if (result.profile.empty() || fields[4].empty()) {
    throw std::invalid_argument("model profile and SM field are required");
  }
  if (fields.size() == 6) {
    if (fields[5] == "isolated") {
      result.isolated_nsp = true;
    } else if (fields[5] != "shared") {
      throw std::invalid_argument(
          "model scheduling policy must be shared or isolated");
    }
  }
  if (fields[4] == "-") return result;
  std::size_t sm_begin = 0;
  while (true) {
    const std::size_t separator = fields[4].find('|', sm_begin);
    const std::string_view item = fields[4].substr(
        sm_begin, separator == std::string_view::npos
                      ? std::string_view::npos
                      : separator - sm_begin);
    if (item.empty()) {
      throw std::invalid_argument(
          "model restricted SM pool contains an empty item");
    }
    const std::uint32_t sm =
        ParseInteger<std::uint32_t>(item, "model restricted SM");
    if (sm == 0 ||
        std::find(result.restricted_sms.begin(), result.restricted_sms.end(), sm) !=
            result.restricted_sms.end()) {
      throw std::invalid_argument(
          "model restricted SM values must be unique and positive");
    }
    result.restricted_sms.push_back(sm);
    if (separator == std::string_view::npos) break;
    sm_begin = separator + 1;
  }
  return result;
}

CommandLine ParseCommandLine(int argc, char** argv) {
  CommandLine result;
  for (int index = 1; index < argc; ++index) {
    const std::string option = argv[index];
    if (option == "--help") {
      result.help = true;
    } else if (option == "--arrival") {
      result.arrival = RequireValue(argc, argv, &index, option);
    } else if (option == "--result-dir") {
      result.result_directory = RequireValue(argc, argv, &index, option);
    } else if (option == "--model") {
      result.models.push_back(
          ParseModelArgument(RequireValue(argc, argv, &index, option)));
    } else if (option == "--mode") {
      const std::string mode = RequireValue(argc, argv, &index, option);
      if (mode == "switch") {
        result.mode = BenchmarkExecutionMode::kSwitch;
      } else if (mode == "adaptive") {
        result.mode = BenchmarkExecutionMode::kAdaptive;
      } else if (mode == "adaptive-no-switch") {
        result.mode = BenchmarkExecutionMode::kAdaptiveNoSwitch;
      } else if (mode == "unrestricted") {
        result.mode = BenchmarkExecutionMode::kUnrestricted;
      } else if (mode == "pool-unrestricted") {
        result.mode = BenchmarkExecutionMode::kPoolPreservingUnrestricted;
      } else {
        throw std::invalid_argument(
            "--mode must be unrestricted, pool-unrestricted, switch, adaptive, "
            "or adaptive-no-switch");
      }
    } else if (option == "--squad-kernels") {
      result.squad_kernels = ParseInteger<std::uint32_t>(
          RequireValue(argc, argv, &index, option), "squad kernels");
    } else if (option == "--be-only-kernels") {
      result.be_only_squad_kernels = ParseInteger<std::uint32_t>(
          RequireValue(argc, argv, &index, option), "BE-only squad kernels");
    } else if (option == "--prefer-be-completion") {
      result.prefer_be_completion = true;
    } else if (option == "--reconfiguration-trace") {
      result.reconfiguration_trace = true;
    } else if (option == "--whole-request-boundary") {
      result.whole_request_boundary = true;
    } else if (option == "--bless-paper-objective") {
      result.bless_paper_objective = true;
    } else if (option == "--host-ordered-handoff") {
      result.host_ordered_handoff = true;
    } else if (option == "--max-per-model-nsp-slowdown") {
      result.max_per_model_nsp_slowdown = ParseDouble(
          RequireValue(argc, argv, &index, option),
          "maximum per-model NSP slowdown");
    } else if (option == "--ddl-aware") {
      result.ddl_aware = true;
    } else if (option == "--ddl-multiplier") {
      result.ddl_multiplier = ParseDouble(
          RequireValue(argc, argv, &index, option), "DDL multiplier");
      result.ddl_multiplier_explicit = true;
    } else if (option == "--hp-u-quantum-us") {
      result.hp_unrestricted_quantum_us = ParseInteger<std::uint32_t>(
          RequireValue(argc, argv, &index, option),
          "HP unrestricted quantum");
    } else if (option == "--be-u-quantum-us") {
      result.be_unrestricted_quantum_us = ParseInteger<std::uint32_t>(
          RequireValue(argc, argv, &index, option),
          "BE unrestricted quantum");
    } else if (option == "--context-handoff-us") {
      const std::string value = RequireValue(argc, argv, &index, option);
      if (value == "auto") {
        result.context_handoff_overhead_us = 0.0;
        result.context_handoff_overhead_source =
            "median_of_model_warmup_handoff_canary_medians";
        result.auto_calibrate_context_handoff = true;
      } else {
        result.context_handoff_overhead_us =
            ParseDouble(value, "context handoff overhead");
        if (!result.context_handoff_source_explicit) {
          result.context_handoff_overhead_source = "cli_diagnostic_override";
        }
        result.auto_calibrate_context_handoff = false;
      }
    } else if (option == "--context-handoff-source") {
      const std::string value = RequireValue(argc, argv, &index, option);
      if (value == "diagnostic") {
        result.context_handoff_overhead_source = "cli_diagnostic_override";
      } else if (value == "timing-certificate") {
        result.context_handoff_overhead_source =
            "timing_nsight_certificate_v1_zero_delay_incremental_p50";
      } else {
        throw std::invalid_argument(
            "--context-handoff-source must be diagnostic or timing-certificate");
      }
      result.context_handoff_source_explicit = true;
    } else if (option == "--launch-overhead-us") {
      const std::string value = RequireValue(argc, argv, &index, option);
      if (value == "auto") {
        result.launch_overhead_us = 0.0;
        result.auto_calibrate_launch_overhead = true;
      } else {
        result.launch_overhead_us =
            ParseDouble(value, "launch overhead");
        result.auto_calibrate_launch_overhead = false;
      }
    } else if (option == "--max-hp-squads") {
      result.max_consecutive_hp_squads = ParseInteger<std::uint32_t>(
          RequireValue(argc, argv, &index, option), "maximum consecutive HP squads");
    } else if (option == "--hp-policy") {
      const std::string value = RequireValue(argc, argv, &index, option);
      if (value == "binding") {
        result.hp_policy = HpPolicyMode::kBinding;
        result.configured_hp_model_id.clear();
      } else if (value == "none") {
        result.hp_policy = HpPolicyMode::kNone;
        result.configured_hp_model_id.clear();
      } else if (value == "auto") {
        result.hp_policy = HpPolicyMode::kAuto;
        result.configured_hp_model_id.clear();
      } else if (!value.empty()) {
        result.hp_policy = HpPolicyMode::kConfigured;
        result.configured_hp_model_id = value;
      } else {
        throw std::invalid_argument("--hp-policy must not be empty");
      }
    } else if (option == "--force-context") {
      const std::string value = RequireValue(argc, argv, &index, option);
      const std::size_t separator = value.find('=');
      if (!result.forced_context_model_id.empty() || separator == 0 ||
          separator == std::string::npos || separator + 1 >= value.size()) {
        throw std::invalid_argument(
            "--force-context must be one MODEL_ID=SM|unrestricted binding");
      }
      result.forced_context_model_id = value.substr(0, separator);
      const std::string context = value.substr(separator + 1);
      if (context == "unrestricted") {
        result.forced_context_policy = ContextPolicy::kUnrestrictedOnly;
      } else {
        result.forced_context_sm =
            ParseInteger<std::uint32_t>(context, "forced context SM");
        if (result.forced_context_sm == 0) {
          throw std::invalid_argument("forced context SM must be positive");
        }
        result.forced_context_policy = ContextPolicy::kRestrictedOnly;
      }
    } else if (option == "--device") {
      result.device = ParseInteger<int>(RequireValue(argc, argv, &index, option),
                                        "device ordinal");
    } else {
      throw std::invalid_argument("unknown option: " + option);
    }
  }
  if (result.help) return result;
  if (result.arrival.empty() || result.result_directory.empty() ||
      result.models.empty()) {
    throw std::invalid_argument("--arrival, --result-dir and --model are required");
  }
  if (result.device < 0) throw std::invalid_argument("device ordinal must be nonnegative");
  if (result.squad_kernels < 2 || result.be_only_squad_kernels < 2 ||
      result.hp_unrestricted_quantum_us == 0 ||
      result.be_unrestricted_quantum_us == 0 ||
      result.max_consecutive_hp_squads == 0 ||
      (!result.auto_calibrate_context_handoff &&
       result.context_handoff_overhead_us < 0.0) ||
      (!result.auto_calibrate_launch_overhead &&
       result.launch_overhead_us <= 0.0) ||
      !std::isfinite(result.max_per_model_nsp_slowdown) ||
      result.max_per_model_nsp_slowdown < 1.0) {
    throw std::invalid_argument("scheduler bounds must be positive");
  }
  if (result.mode == BenchmarkExecutionMode::kAdaptiveNoSwitch &&
      result.auto_calibrate_context_handoff) {
    throw std::invalid_argument(
        "adaptive-no-switch requires an explicit handoff calibration value");
  }
  if (result.context_handoff_source_explicit &&
      result.auto_calibrate_context_handoff) {
    throw std::invalid_argument(
        "--context-handoff-source requires an explicit --context-handoff-us N");
  }
  if (result.prefer_be_completion &&
      result.mode != BenchmarkExecutionMode::kAdaptive &&
      result.mode != BenchmarkExecutionMode::kAdaptiveNoSwitch) {
    throw std::invalid_argument(
        "--prefer-be-completion requires adaptive or adaptive-no-switch mode");
  }
  if ((result.reconfiguration_trace || result.whole_request_boundary) &&
      result.mode != BenchmarkExecutionMode::kAdaptive) {
    throw std::invalid_argument(
        "--reconfiguration-trace and --whole-request-boundary require adaptive mode");
  }
  if (result.ddl_aware &&
      (result.mode != BenchmarkExecutionMode::kAdaptive ||
       result.hp_policy != HpPolicyMode::kAuto)) {
    throw std::invalid_argument(
        "--ddl-aware requires adaptive mode and --hp-policy auto");
  }
  if (result.bless_paper_objective &&
      (result.mode != BenchmarkExecutionMode::kAdaptive ||
       result.hp_policy != HpPolicyMode::kNone || result.ddl_aware ||
       result.prefer_be_completion || !result.host_ordered_handoff)) {
    throw std::invalid_argument(
        "--bless-paper-objective requires adaptive mode, --hp-policy none, "
        "DDL off, completion preference off, and host-ordered handoff");
  }
  if (result.host_ordered_handoff &&
      result.mode != BenchmarkExecutionMode::kAdaptive) {
    throw std::invalid_argument(
        "--host-ordered-handoff requires adaptive mode");
  }
  if (!std::isfinite(result.ddl_multiplier) ||
      result.ddl_multiplier <= 1.0 ||
      (result.ddl_multiplier_explicit && !result.ddl_aware)) {
    throw std::invalid_argument(
        "--ddl-multiplier must be above 1 and requires --ddl-aware");
  }
  if (result.hp_policy != HpPolicyMode::kBinding &&
      result.mode != BenchmarkExecutionMode::kAdaptive &&
      result.mode != BenchmarkExecutionMode::kAdaptiveNoSwitch) {
    throw std::invalid_argument(
        "--hp-policy none, auto, or MODEL_ID requires adaptive mode");
  }
  if (!result.forced_context_model_id.empty() &&
      result.mode != BenchmarkExecutionMode::kAdaptive &&
      result.mode != BenchmarkExecutionMode::kAdaptiveNoSwitch) {
    throw std::invalid_argument(
        "--force-context requires adaptive or adaptive-no-switch mode");
  }
  if ((result.mode == BenchmarkExecutionMode::kUnrestricted ||
       result.mode == BenchmarkExecutionMode::kPoolPreservingUnrestricted) &&
      result.auto_calibrate_context_handoff) {
    result.auto_calibrate_context_handoff = false;
    result.context_handoff_overhead_us = 0.0;
    result.context_handoff_overhead_source = "not_applicable_unrestricted_only";
  }
  std::sort(result.models.begin(), result.models.end(),
            [](const ModelArgument& left, const ModelArgument& right) {
              return left.client_id < right.client_id;
            });
  for (std::size_t index = 0; index < result.models.size(); ++index) {
    if (result.models[index].client_id != index) {
      throw std::invalid_argument("model client IDs must be unique and contiguous from zero");
    }
    if (result.mode != BenchmarkExecutionMode::kUnrestricted &&
        result.models[index].restricted_sms.empty()) {
      throw std::invalid_argument(
          "switch, adaptive, adaptive-no-switch and pool-unrestricted modes "
          "require a nonempty SM pool");
    }
    if (result.mode == BenchmarkExecutionMode::kUnrestricted &&
        !result.models[index].restricted_sms.empty()) {
      throw std::invalid_argument(
          "unrestricted mode requires '-' instead of an SM pool");
    }
    if (result.models[index].isolated_nsp &&
        (result.models[index].role != "BE" ||
         (result.mode != BenchmarkExecutionMode::kAdaptive &&
          result.mode != BenchmarkExecutionMode::kAdaptiveNoSwitch))) {
      throw std::invalid_argument(
          "isolated model scheduling requires a BE model in adaptive or "
          "adaptive-no-switch mode");
    }
  }
  return result;
}

void RequireUnusedResultDirectory(const std::filesystem::path& path) {
  std::error_code error;
  if (!std::filesystem::exists(path, error)) return;
  if (error || !std::filesystem::is_directory(path, error)) {
    throw std::runtime_error("result path is not a directory: " + path.string());
  }
  if (std::filesystem::directory_iterator(path, error) !=
      std::filesystem::directory_iterator()) {
    throw std::runtime_error("result directory is not empty: " + path.string());
  }
  if (error) throw std::runtime_error("cannot inspect result directory: " + path.string());
}

void WriteText(const std::filesystem::path& path, const std::string& payload) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  if (!output ||
      !output.write(payload.data(), static_cast<std::streamsize>(payload.size())) ||
      !output.put('\n') || !output.flush()) {
    throw std::runtime_error("cannot write executor audit: " + path.string());
  }
}

std::string EscapeError(const std::string& message) {
  std::string escaped;
  escaped.reserve(message.size());
  for (const unsigned char character : message) {
    if (character == '"' || character == '\\') escaped.push_back('\\');
    escaped.push_back(character < 0x20U ? ' ' : static_cast<char>(character));
  }
  return escaped;
}

int Run(const CommandLine& command) {
  RequireUnusedResultDirectory(command.result_directory);
  ArrivalManifest manifest = LoadArrivalManifest(command.arrival);
  if (manifest.client_count != command.models.size()) {
    throw std::runtime_error("arrival client count does not match --model bindings");
  }

  std::vector<std::unique_ptr<NativeExecutor>> executors;
  std::vector<std::unique_ptr<NativeBenchmarkExecutor>> benchmark_executors;
  std::vector<StaticKernelProfile> profiles;
  std::vector<BenchmarkModel> bindings;
  executors.reserve(command.models.size());
  benchmark_executors.reserve(command.models.size());
  profiles.reserve(command.models.size());
  bindings.reserve(command.models.size());
  bool configured_hp_found = false;
  bool forced_context_found = false;
  std::uint32_t physical_sm = 0;
  for (const ModelArgument& model : command.models) {
    VerifiedArtifact artifact = LoadVerifiedArtifact(model.artifact);
    const std::string model_id = artifact.model_id();
    const bool forced_context =
        model_id == command.forced_context_model_id;
    forced_context_found = forced_context_found || forced_context;
    if (forced_context &&
        command.forced_context_policy == ContextPolicy::kRestrictedOnly &&
        std::find(model.restricted_sms.begin(), model.restricted_sms.end(),
                  command.forced_context_sm) == model.restricted_sms.end()) {
      throw std::invalid_argument(
          "forced context SM is absent from the model SM pool");
    }
    const bool scheduling_hp =
        command.hp_policy == HpPolicyMode::kBinding
            ? model.role == "HP"
            : command.hp_policy == HpPolicyMode::kConfigured &&
                  model_id == command.configured_hp_model_id;
    configured_hp_found = configured_hp_found || scheduling_hp;
    const std::uint32_t kernel_count =
        static_cast<std::uint32_t>(artifact.plan().kernels().size());
    if (kernel_count < 2) {
      throw std::runtime_error("artifact has fewer than two kernels for " + model_id);
    }
    ProfileIdentity identity;
    identity.model_id = model_id;
    identity.manifest_sha256 = artifact.manifest_sha256();
    identity.plan_sha256 = artifact.plan().sha256();
    identity.kernels.reserve(artifact.plan().kernels().size());
    for (std::size_t ordinal = 0; ordinal < artifact.plan().kernels().size();
         ++ordinal) {
      const LoadedKernel& kernel = artifact.plan().kernels()[ordinal];
      identity.kernels.push_back(
          {static_cast<std::uint32_t>(ordinal), kernel.record.id, kernel.symbol});
    }
    const std::vector<std::uint32_t> runtime_restricted_sms =
        forced_context &&
                command.forced_context_policy == ContextPolicy::kRestrictedOnly
            ? std::vector<std::uint32_t>{command.forced_context_sm}
            : model.restricted_sms;
    auto executor = NativeExecutor::CreateVerified(
        std::move(artifact), command.device,
        command.mode == BenchmarkExecutionMode::kUnrestricted
            ? std::vector<std::uint32_t>{}
            : runtime_restricted_sms,
        command.hp_policy == HpPolicyMode::kBinding && model.role == "HP",
        NativeMode(command.mode));
    NativeExecutor* handle = executor.get();
    identity.physical_sm = handle->context_pool().physical_sm();
    if (physical_sm == 0) {
      physical_sm = identity.physical_sm;
    } else if (physical_sm != identity.physical_sm) {
      throw std::runtime_error("loaded models disagree on physical SM count");
    }
    StaticKernelProfile profile =
        LoadStaticKernelProfile(model.profile, identity);
    if (profile.device_ordinal != command.device) {
      throw std::runtime_error("profile CUDA device does not match --device for " +
                               model_id);
    }
    std::vector<RestrictedContextBinding> restricted_contexts;
    restricted_contexts.reserve(handle->context_pool().restricted_count());
    for (std::size_t index = 0;
         index < handle->context_pool().restricted_count(); ++index) {
      const std::uint32_t actual_sm =
          handle->context_pool().restricted(index).actual_sm();
      const auto profile_context =
          std::find_if(profile.contexts.begin(), profile.contexts.end(),
                       [&](const ProfileContext& context) {
                         return context.restricted &&
                                context.actual_sm == actual_sm;
                       });
      if (profile_context == profile.contexts.end()) {
        throw std::runtime_error(
            "runtime restricted SM is absent from profile for " + model_id);
      }
      restricted_contexts.push_back({actual_sm, index});
    }
    double solo_p99_us = 0.0;
    double ddl_us = 0.0;
    if (command.ddl_aware) {
      const auto unrestricted = std::find_if(
          profile.contexts.begin(), profile.contexts.end(),
          [](const ProfileContext& context) { return !context.restricted; });
      if (unrestricted == profile.contexts.end() ||
          unrestricted->full_request_samples_us.empty()) {
        throw std::runtime_error(
            "DDL-aware mode requires unrestricted profile samples for " +
            model_id);
      }
      solo_p99_us =
          LinearPercentile(unrestricted->full_request_samples_us, 0.99);
      ddl_us = command.ddl_multiplier * solo_p99_us;
      if (!std::isfinite(solo_p99_us) || solo_p99_us <= 0.0 ||
          !std::isfinite(ddl_us) || ddl_us <= solo_p99_us) {
        throw std::runtime_error("DDL calibration is invalid for " + model_id);
      }
    }
    profiles.push_back(std::move(profile));
    auto benchmark_executor =
        std::make_unique<NativeBenchmarkExecutor>(handle, command.mode);
    bindings.push_back(
        {model.client_id,
         model_id,
         scheduling_hp ? "HP" : "BE",
         &profiles.back(),
         FileSha256(model.profile),
         std::move(restricted_contexts),
         benchmark_executor.get(),
         kernel_count,
         model.isolated_nsp,
         forced_context ? command.forced_context_policy
                        : ContextPolicy::kAny,
         solo_p99_us,
         ddl_us});
    benchmark_executors.push_back(std::move(benchmark_executor));
    executors.push_back(std::move(executor));
  }
  if (command.hp_policy == HpPolicyMode::kConfigured && !configured_hp_found) {
    throw std::invalid_argument("--hp-policy MODEL_ID must match one loaded model");
  }
  if (!command.forced_context_model_id.empty() && !forced_context_found) {
    throw std::invalid_argument(
        "--force-context MODEL_ID must match one loaded model");
  }

  BenchmarkOptions benchmark_options{10, manifest.measurement_seconds,
                                     manifest.drain_seconds,
                                     command.squad_kernels,
                                     physical_sm,
                                     command.max_consecutive_hp_squads};
  benchmark_options.execution_mode = command.mode;
  benchmark_options.be_only_squad_kernels = command.be_only_squad_kernels;
  benchmark_options.prefer_be_completion = command.prefer_be_completion;
  benchmark_options.hp_unrestricted_quantum_us =
      command.hp_unrestricted_quantum_us;
  benchmark_options.be_unrestricted_quantum_us =
      command.be_unrestricted_quantum_us;
  benchmark_options.context_handoff_overhead_us =
      command.context_handoff_overhead_us;
  benchmark_options.context_handoff_overhead_source =
      command.context_handoff_overhead_source;
  benchmark_options.auto_calibrate_context_handoff =
      command.auto_calibrate_context_handoff;
  benchmark_options.launch_overhead_us = command.launch_overhead_us;
  benchmark_options.auto_calibrate_launch_overhead =
      command.auto_calibrate_launch_overhead;
  benchmark_options.hp_policy = command.hp_policy;
  benchmark_options.configured_hp_model_id = command.configured_hp_model_id;
  benchmark_options.reconfiguration_trace = command.reconfiguration_trace;
  benchmark_options.whole_request_boundary = command.whole_request_boundary;
  benchmark_options.ddl_aware = command.ddl_aware;
  benchmark_options.ddl_multiplier = command.ddl_multiplier;
  benchmark_options.enforce_per_model_nsp_guard =
      !command.bless_paper_objective;
  benchmark_options.max_per_model_nsp_slowdown =
      command.max_per_model_nsp_slowdown;
  benchmark_options.prequeue_adaptive_suffix =
      !command.host_ordered_handoff;
  BenchmarkResult result =
      RunBenchmark(std::move(bindings), manifest.requests,
                   benchmark_options);
  result.arrival_manifest = manifest.path;
  result.arrival_manifest_sha256 = manifest.csv_sha256;
  std::vector<const ExecutorAudit*> audits;
  audits.reserve(executors.size());
  for (const auto& executor : executors) audits.push_back(&executor->audit());
  const MemoryContractReport memory_contract = BuildMemoryContract(audits);
  if (!memory_contract.passed) {
    result.run_failed = true;
    result.failure = "memory contract failed";
  }
  WriteBenchmarkOutputs(command.result_directory, result);
  WriteText(command.result_directory / "memory_contract.json",
            MemoryContractJson(memory_contract));
  for (std::size_t index = 0; index < executors.size(); ++index) {
    WriteText(command.result_directory /
                  ("executor_audit_client" + std::to_string(index) + ".json"),
              executors[index]->AuditJson());
  }

  bool valid = !result.run_failed;
  for (const ModelRunRecord& model : result.models) {
    valid = valid && model.output_valid_before && model.output_valid_after;
  }
  for (const RequestRecord& request : result.requests) {
    valid = valid && request.status == "completed";
  }
  valid = valid && memory_contract.passed;
  for (auto& executor : executors) executor->Close();
  std::cout << SummaryJson(result) << '\n';
  return valid ? 0 : 3;
}

}  // namespace
}  // namespace costm::native

int main(int argc, char** argv) {
  try {
    const auto command = costm::native::ParseCommandLine(argc, argv);
    if (command.help) {
      std::cout << costm::native::kUsage;
      return 0;
    }
    return costm::native::Run(command);
  } catch (const std::exception& error) {
    std::cerr << "{\"message\":\""
              << costm::native::EscapeError(error.what())
              << "\",\"status\":\"error\"}\n";
    return 2;
  }
}
