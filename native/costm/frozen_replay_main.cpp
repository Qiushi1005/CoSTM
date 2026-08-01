#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "artifact_loader.h"
#include "memory_contract.h"
#include "native_executor.h"
#include "profile_loader.h"

namespace costm::native {
namespace {

using Clock = std::chrono::steady_clock;

constexpr std::string_view kUsage =
    "Usage: costm-frozen-replay --mode adaptive|adaptive-no-switch \\\n"
    "  --model ARTIFACT,PROFILE,RESTRICTED_SM,BEGIN,SPLIT,END --model ... \\\n"
    "  --selection-provenance-sha256 SHA256 \\\n"
    "  --warmups N --iterations N --result-dir DIR [--device N]\n"
    "\n"
    "Runs exactly two verified models through prefix NSP, one frozen Semi-SP\n"
    "squad, and suffix NSP. Submission order alternates without device-wide\n"
    "synchronization.\n";

struct ModelArgument {
  std::filesystem::path artifact;
  std::filesystem::path profile;
  std::uint32_t restricted_sm = 0;
  std::uint32_t begin_kernel = 0;
  std::uint32_t split_kernel = 0;
  std::uint32_t end_kernel = 0;
};

struct CommandLine {
  bool help = false;
  NativeExecutionMode mode = NativeExecutionMode::kAdaptive;
  std::string mode_name = "adaptive";
  std::vector<ModelArgument> models;
  std::string selection_provenance_sha256;
  std::uint32_t warmups = 10;
  std::uint32_t iterations = 100;
  std::filesystem::path result_directory;
  int device = 0;
};

struct ModelState {
  ModelArgument argument;
  std::string model_id;
  std::string manifest_sha256;
  std::string plan_sha256;
  std::string profile_sha256;
  std::uint32_t kernel_count = 0;
  std::uint32_t actual_sm = 0;
  std::size_t restricted_index = 0;
  StaticKernelProfile profile;
  std::unique_ptr<NativeExecutor> executor;
  bool output_valid_after_warmup = false;
  bool output_valid_after_measurement = false;
};

struct TrialModelRecord {
  std::uint32_t iteration = 0;
  std::uint32_t submit_order = 0;
  std::size_t model_index = 0;
  std::uint64_t request_id = 0;
  double fixed_squad_makespan_us = 0.0;
  double request_makespan_us = 0.0;
  double fixed_restricted_gpu_us = 0.0;
  double fixed_unrestricted_gpu_us = 0.0;
  RequestTimingRecord timing;
};

struct RoundResult {
  double fixed_squad_makespan_us = 0.0;
  double request_makespan_us = 0.0;
  std::array<double, 2> fixed_restricted_gpu_us{};
  std::array<double, 2> fixed_unrestricted_gpu_us{};
  std::array<RequestTimingRecord, 2> timings{};
};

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
  std::array<std::uint32_t, 8> state = {
      0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
      0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};
  std::size_t offset = 0;
  while (offset + 64 <= bytes.size()) {
    Sha256Block(reinterpret_cast<const std::uint8_t*>(bytes.data() + offset),
                &state);
    offset += 64;
  }
  std::array<std::uint8_t, 128> tail{};
  const std::size_t remaining = bytes.size() - offset;
  std::copy_n(reinterpret_cast<const std::uint8_t*>(bytes.data() + offset),
              remaining, tail.data());
  tail[remaining] = 0x80U;
  const std::size_t padded = remaining < 56 ? 64 : 128;
  const std::uint64_t bit_count =
      static_cast<std::uint64_t>(bytes.size()) * 8ULL;
  for (std::size_t index = 0; index < 8; ++index) {
    tail[padded - 1 - index] = static_cast<std::uint8_t>(
        bit_count >> static_cast<unsigned int>(index * 8));
  }
  Sha256Block(tail.data(), &state);
  if (padded == 128) Sha256Block(tail.data() + 64, &state);
  std::ostringstream output;
  output << std::hex << std::setfill('0');
  for (const std::uint32_t word : state) output << std::setw(8) << word;
  return output.str();
}

std::string RequireValue(int argc, char** argv, int* index,
                         const std::string& option) {
  if (*index + 1 >= argc) {
    throw std::invalid_argument(option + " requires a value");
  }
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

bool IsSha256(std::string_view value) {
  return value.size() == 64U &&
         std::all_of(value.begin(), value.end(), [](const char character) {
           return (character >= '0' && character <= '9') ||
                  (character >= 'a' && character <= 'f');
         });
}

ModelArgument ParseModelArgument(const std::string& value) {
  std::array<std::string_view, 6> fields{};
  std::size_t begin = 0;
  for (std::size_t index = 0; index < fields.size(); ++index) {
    const std::size_t comma = value.find(',', begin);
    if ((index + 1U != fields.size() && comma == std::string::npos) ||
        (index + 1U == fields.size() && comma != std::string::npos)) {
      throw std::invalid_argument(
          "--model must be ARTIFACT,PROFILE,RESTRICTED_SM,BEGIN,SPLIT,END");
    }
    fields[index] = std::string_view(value).substr(
        begin, comma == std::string::npos ? std::string_view::npos
                                          : comma - begin);
    begin = comma == std::string::npos ? value.size() : comma + 1U;
  }
  if (fields[0].empty() || fields[1].empty()) {
    throw std::invalid_argument("model artifact and profile are required");
  }
  ModelArgument result;
  result.artifact = std::string(fields[0]);
  result.profile = std::string(fields[1]);
  result.restricted_sm =
      ParseInteger<std::uint32_t>(fields[2], "model restricted SM");
  result.begin_kernel =
      ParseInteger<std::uint32_t>(fields[3], "model begin kernel");
  result.split_kernel =
      ParseInteger<std::uint32_t>(fields[4], "model split kernel");
  result.end_kernel =
      ParseInteger<std::uint32_t>(fields[5], "model end kernel");
  if (result.restricted_sm == 0 ||
      !(result.begin_kernel < result.split_kernel &&
        result.split_kernel < result.end_kernel)) {
    throw std::invalid_argument(
        "model restricted SM must be positive and begin < split < end");
  }
  return result;
}

CommandLine ParseCommandLine(int argc, char** argv) {
  CommandLine result;
  for (int index = 1; index < argc; ++index) {
    const std::string option = argv[index];
    if (option == "--help") {
      result.help = true;
    } else if (option == "--mode") {
      result.mode_name = RequireValue(argc, argv, &index, option);
      if (result.mode_name == "adaptive") {
        result.mode = NativeExecutionMode::kAdaptive;
      } else if (result.mode_name == "adaptive-no-switch") {
        result.mode = NativeExecutionMode::kAdaptiveNoSwitch;
      } else {
        throw std::invalid_argument(
            "--mode must be adaptive or adaptive-no-switch");
      }
    } else if (option == "--model") {
      result.models.push_back(
          ParseModelArgument(RequireValue(argc, argv, &index, option)));
    } else if (option == "--selection-provenance-sha256") {
      result.selection_provenance_sha256 =
          RequireValue(argc, argv, &index, option);
    } else if (option == "--warmups") {
      result.warmups = ParseInteger<std::uint32_t>(
          RequireValue(argc, argv, &index, option), "warmups");
    } else if (option == "--iterations") {
      result.iterations = ParseInteger<std::uint32_t>(
          RequireValue(argc, argv, &index, option), "iterations");
    } else if (option == "--result-dir") {
      result.result_directory = RequireValue(argc, argv, &index, option);
    } else if (option == "--device") {
      result.device = ParseInteger<int>(RequireValue(argc, argv, &index, option),
                                        "device ordinal");
    } else {
      throw std::invalid_argument("unknown option: " + option);
    }
  }
  if (result.help) return result;
  if (result.models.size() != 2) {
    throw std::invalid_argument("exactly two --model arguments are required");
  }
  if (!IsSha256(result.selection_provenance_sha256)) {
    throw std::invalid_argument(
        "--selection-provenance-sha256 must be a lowercase SHA-256");
  }
  if (result.warmups == 0 || result.iterations == 0) {
    throw std::invalid_argument("--warmups and --iterations must be positive");
  }
  if (result.result_directory.empty()) {
    throw std::invalid_argument("--result-dir is required");
  }
  if (result.device < 0) {
    throw std::invalid_argument("--device must be nonnegative");
  }
  return result;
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
  std::string output = "\"";
  for (const char character : value) {
    if (character == '"') output.push_back('"');
    output.push_back(character);
  }
  output.push_back('"');
  return output;
}

std::string EscapeError(std::string_view message) {
  std::string result;
  result.reserve(message.size());
  for (const unsigned char character : message) {
    if (character == '"' || character == '\\') result.push_back('\\');
    result.push_back(character < 0x20U ? ' ' : static_cast<char>(character));
  }
  return result;
}

void PrepareResultDirectory(const std::filesystem::path& path) {
  std::error_code error;
  if (std::filesystem::exists(path, error)) {
    if (error || !std::filesystem::is_directory(path, error)) {
      throw std::runtime_error("result path is not a directory: " +
                               path.string());
    }
    if (std::filesystem::directory_iterator(path, error) !=
        std::filesystem::directory_iterator()) {
      throw std::runtime_error("result directory is not empty: " +
                               path.string());
    }
    if (error) {
      throw std::runtime_error("cannot inspect result directory: " +
                               path.string());
    }
    return;
  }
  if (error || !std::filesystem::create_directories(path, error) || error) {
    throw std::runtime_error("cannot create result directory: " +
                             path.string());
  }
}

void WriteText(const std::filesystem::path& path, const std::string& payload) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  if (!output ||
      !output.write(payload.data(), static_cast<std::streamsize>(payload.size())) ||
      !output.put('\n') || !output.flush()) {
    throw std::runtime_error("cannot write result file: " + path.string());
  }
}

std::string FileSha256(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw std::runtime_error("cannot open file for hashing: " + path.string());
  }
  std::ostringstream bytes;
  bytes << input.rdbuf();
  if (input.bad()) {
    throw std::runtime_error("cannot read file for hashing: " + path.string());
  }
  return Sha256Hex(bytes.str());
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

ModelState LoadModel(const ModelArgument& argument, const CommandLine& command) {
  VerifiedArtifact artifact = LoadVerifiedArtifact(argument.artifact);
  ProfileIdentity identity = BuildProfileIdentity(artifact);
  const std::uint32_t kernel_count =
      static_cast<std::uint32_t>(artifact.plan().kernels().size());
  if (!(argument.begin_kernel < argument.split_kernel &&
        argument.split_kernel < argument.end_kernel &&
        argument.end_kernel <= kernel_count)) {
    throw std::runtime_error(
        "frozen squad must satisfy begin < split < end <= kernel count for " +
        identity.model_id);
  }

  auto executor = NativeExecutor::CreateVerified(
      std::move(artifact), command.device, {argument.restricted_sm}, false,
      command.mode);
  identity.physical_sm = executor->context_pool().physical_sm();
  StaticKernelProfile profile =
      LoadStaticKernelProfile(argument.profile, identity);
  if (profile.device_ordinal != command.device) {
    throw std::runtime_error("profile CUDA device does not match --device for " +
                             identity.model_id);
  }
  const ContextSlot& restricted = executor->context_pool().restricted(0);
  if (restricted.actual_sm() != argument.restricted_sm) {
    throw std::runtime_error(
        "runtime restricted SM differs from the frozen requested SM for " +
        identity.model_id);
  }
  const auto context =
      std::find_if(profile.contexts.begin(), profile.contexts.end(),
                   [&](const ProfileContext& item) {
                     return item.restricted &&
                            item.actual_sm == restricted.actual_sm();
                   });
  if (context == profile.contexts.end()) {
    throw std::runtime_error("runtime restricted SM is absent from profile for " +
                             identity.model_id);
  }

  ModelState result;
  result.argument = argument;
  result.model_id = identity.model_id;
  result.manifest_sha256 = identity.manifest_sha256;
  result.plan_sha256 = identity.plan_sha256;
  result.profile_sha256 = FileSha256(argument.profile);
  result.kernel_count = kernel_count;
  result.actual_sm = restricted.actual_sm();
  result.profile = std::move(profile);
  result.executor = std::move(executor);
  return result;
}

std::string FixedPlanCanonicalJson(const CommandLine& command,
                                   const std::array<ModelState, 2>& models) {
  std::ostringstream output;
  output << "{\"models\":[";
  for (std::size_t index = 0; index < models.size(); ++index) {
    if (index != 0) output << ',';
    const ModelState& model = models[index];
    output << "{\"artifact_manifest_sha256\":"
           << JsonString(model.manifest_sha256) << ",\"begin_kernel\":"
           << model.argument.begin_kernel << ",\"end_kernel\":"
           << model.argument.end_kernel << ",\"model_id\":"
           << JsonString(model.model_id) << ",\"model_index\":" << index
           << ",\"profile_sha256\":" << JsonString(model.profile_sha256)
           << ",\"restricted_sm\":" << model.argument.restricted_sm
           << ",\"split_kernel\":" << model.argument.split_kernel << '}';
  }
  output << "],\"schema_version\":2,\"selection_provenance_sha256\":"
         << JsonString(command.selection_provenance_sha256) << '}';
  return output.str();
}

RoundResult RunRound(std::array<ModelState, 2>* models,
                     std::uint64_t round_id, bool reverse_order) {
  const std::array<std::size_t, 2> order =
      reverse_order ? std::array<std::size_t, 2>{1, 0}
                    : std::array<std::size_t, 2>{0, 1};
  const Clock::time_point request_start = Clock::now();
  std::array<RequestToken, 2> requests{};
  for (const std::size_t index : order) {
    ModelState& model = (*models)[index];
    const std::uint64_t request_id = round_id * 2U + index;
    requests[index] = model.executor->BeginRequest(request_id);
  }

  auto drain_nsp = [&](const std::array<NspSquadToken, 2>& tokens,
                       const std::array<bool, 2>& submitted) {
    std::array<bool, 2> complete = {!submitted[0], !submitted[1]};
    std::size_t completed = static_cast<std::size_t>(complete[0]) +
                            static_cast<std::size_t>(complete[1]);
    while (completed != models->size()) {
      bool progressed = false;
      for (const std::size_t index : order) {
        if (complete[index] ||
            !(*models)[index].executor->PollNspSquad(tokens[index])) {
          continue;
        }
        complete[index] = true;
        ++completed;
        progressed = true;
      }
      if (!progressed) std::this_thread::yield();
    }
  };

  std::array<NspSquadToken, 2> prefix_tokens{};
  std::array<bool, 2> prefix_submitted{};
  for (const std::size_t index : order) {
    const ModelArgument& argument = (*models)[index].argument;
    if (argument.begin_kernel == 0) continue;
    prefix_tokens[index] = (*models)[index].executor->SubmitNspSquad(
        requests[index], {0, argument.begin_kernel});
    prefix_submitted[index] = true;
  }
  drain_nsp(prefix_tokens, prefix_submitted);

  const Clock::time_point fixed_squad_start = Clock::now();
  std::array<SquadToken, 2> squad_tokens{};
  for (const std::size_t index : order) {
    ModelState& model = (*models)[index];
    const ModelArgument& argument = model.argument;
    squad_tokens[index] = model.executor->SubmitRestrictedSegment(
        requests[index],
        {argument.begin_kernel, argument.split_kernel, argument.end_kernel,
         model.restricted_index});
  }

  struct SquadProgress {
    bool restricted_complete = false;
    bool unrestricted_submitted = false;
    bool complete = false;
  };
  std::array<SquadProgress, 2> squad_progress{};
  std::size_t completed_squads = 0;
  while (completed_squads != models->size()) {
    bool progressed = false;
    for (const std::size_t index : order) {
      SquadProgress& progress = squad_progress[index];
      NativeExecutor& executor = *(*models)[index].executor;
      const ModelArgument& argument = (*models)[index].argument;
      if (progress.complete) continue;
      if (!progress.restricted_complete) {
        if (!executor.PollRestricted(squad_tokens[index])) continue;
        progress.restricted_complete = true;
        const std::uint32_t suffix_kernels =
            argument.end_kernel - argument.split_kernel;
        if (!executor.SubmitUnrestrictedChunk(squad_tokens[index],
                                              suffix_kernels)) {
          throw std::logic_error(
              "frozen Semi-SP unrestricted segment was not submitted whole");
        }
        progress.unrestricted_submitted = true;
        progressed = true;
      } else if (progress.unrestricted_submitted &&
                 executor.PollUnrestrictedChunk(squad_tokens[index])) {
        progress.complete = true;
        ++completed_squads;
        progressed = true;
      }
    }
    if (!progressed) std::this_thread::yield();
  }
  const Clock::time_point fixed_squad_complete = Clock::now();

  std::array<NspSquadToken, 2> suffix_tokens{};
  std::array<bool, 2> suffix_submitted{};
  for (const std::size_t index : order) {
    const ModelState& model = (*models)[index];
    if (model.argument.end_kernel == model.kernel_count) continue;
    suffix_tokens[index] = model.executor->SubmitNspSquad(
        requests[index], {model.argument.end_kernel, model.kernel_count});
    suffix_submitted[index] = true;
  }
  drain_nsp(suffix_tokens, suffix_submitted);
  const Clock::time_point request_complete = Clock::now();

  RoundResult result;
  for (const std::size_t index : order) {
    NativeExecutor& executor = *(*models)[index].executor;
    result.timings[index] = executor.FinishRequest(requests[index]);
    const auto& squads = executor.audit().squads;
    const auto semi = std::find_if(
        squads.begin(), squads.end(), [](const SquadAuditRecord& squad) {
          return squad.execution_kind == "semi_sp";
        });
    if (semi == squads.end() ||
        std::find_if(std::next(semi), squads.end(),
                     [](const SquadAuditRecord& squad) {
                       return squad.execution_kind == "semi_sp";
                     }) != squads.end()) {
      throw std::logic_error(
          "frozen request did not produce exactly one Semi-SP squad audit");
    }
    result.fixed_restricted_gpu_us[index] = semi->restricted_gpu_us;
    result.fixed_unrestricted_gpu_us[index] = semi->unrestricted_gpu_us;
  }
  result.fixed_squad_makespan_us =
      std::chrono::duration<double, std::micro>(fixed_squad_complete -
                                                fixed_squad_start)
          .count();
  result.request_makespan_us =
      std::chrono::duration<double, std::micro>(request_complete - request_start)
          .count();
  return result;
}

double Percentile(std::vector<double> values, double quantile) {
  if (values.empty()) throw std::logic_error("percentile input is empty");
  std::sort(values.begin(), values.end());
  const double position = quantile * static_cast<double>(values.size() - 1U);
  const std::size_t lower = static_cast<std::size_t>(std::floor(position));
  const std::size_t upper = static_cast<std::size_t>(std::ceil(position));
  const double weight = position - static_cast<double>(lower);
  return values[lower] * (1.0 - weight) + values[upper] * weight;
}

double Mean(const std::vector<double>& values) {
  if (values.empty()) throw std::logic_error("mean input is empty");
  double total = 0.0;
  for (const double value : values) total += value;
  return total / static_cast<double>(values.size());
}

std::string TrialsCsv(const std::vector<TrialModelRecord>& records,
                      const std::array<ModelState, 2>& models,
                      std::string_view mode) {
  std::ostringstream output;
  output << std::fixed << std::setprecision(3);
  output << "trial_index,iteration,submit_order,model_index,model_id,request_id,mode,"
            "artifact,profile,restricted_sm_requested,restricted_sm_actual,"
            "restricted_context_index,begin_kernel,split_kernel,end_kernel,"
            "service_us,fixed_squad_makespan_us,request_makespan_us,"
            "fixed_restricted_gpu_us,fixed_unrestricted_gpu_us,"
            "full_request_restricted_gpu_us,full_request_unrestricted_gpu_us,"
            "restricted_boundary_to_unrestricted_submit_gap_us,"
            "host_handoff_api_wall_us,cross_context_wait_count,complete\n";
  for (const TrialModelRecord& record : records) {
    const ModelState& model = models[record.model_index];
    const RequestTimingRecord& timing = record.timing;
    output << record.iteration << ',' << record.iteration << ','
           << record.submit_order << ','
           << record.model_index << ',' << CsvField(model.model_id) << ','
           << record.request_id << ',' << CsvField(mode) << ','
           << CsvField(model.argument.artifact.string()) << ','
           << CsvField(model.argument.profile.string()) << ','
           << model.argument.restricted_sm << ',' << model.actual_sm << ','
           << model.restricted_index << ',' << model.argument.begin_kernel << ','
           << model.argument.split_kernel << ',' << model.argument.end_kernel
           << ',' << timing.service_wall_us << ','
           << record.fixed_squad_makespan_us << ','
           << record.request_makespan_us << ','
           << record.fixed_restricted_gpu_us << ','
           << record.fixed_unrestricted_gpu_us << ','
           << timing.restricted_gpu_us << ',' << timing.unrestricted_gpu_us << ','
           << timing.restricted_boundary_to_unrestricted_submit_gap_us << ','
           << timing.host_handoff_api_wall_us << ','
           << timing.cross_context_wait_count << ','
           << (timing.complete ? "true" : "false") << '\n';
  }
  return output.str();
}

std::string SummaryJson(const CommandLine& command,
                        const std::array<ModelState, 2>& models,
                        const std::vector<TrialModelRecord>& records,
                        const std::vector<double>& fixed_squad_makespans,
                        const std::vector<double>& request_makespans,
                        double measurement_wall_us,
                        const MemoryContractReport& memory_contract) {
  std::ostringstream output;
  output << std::fixed << std::setprecision(6);
  const bool outputs_valid =
      std::all_of(models.begin(), models.end(), [](const ModelState& model) {
        return model.output_valid_after_warmup &&
               model.output_valid_after_measurement;
      });
  bool timings_valid = records.size() == command.iterations * models.size();
  std::size_t completed_model_runs = 0;
  for (const TrialModelRecord& record : records) {
    completed_model_runs += static_cast<std::size_t>(record.timing.complete);
    timings_valid = timings_valid && record.timing.complete &&
                    record.timing.service_wall_us > 0.0 &&
                    record.request_makespan_us >= record.timing.service_wall_us &&
                    record.request_makespan_us >=
                        record.fixed_squad_makespan_us &&
                    record.fixed_unrestricted_gpu_us > 0.0 &&
                    record.timing.unrestricted_gpu_us >=
                        record.fixed_unrestricted_gpu_us &&
                    record.timing.restricted_gpu_us ==
                        record.fixed_restricted_gpu_us &&
                    (command.mode == NativeExecutionMode::kAdaptive
                         ? record.fixed_restricted_gpu_us > 0.0
                         : record.fixed_restricted_gpu_us == 0.0);
  }
  const bool passed = outputs_valid && timings_valid && memory_contract.passed;
  const std::size_t expected_model_runs =
      static_cast<std::size_t>(command.iterations) * models.size();
  const std::string fixed_plan = FixedPlanCanonicalJson(command, models);
  const double throughput_rps =
      static_cast<double>(completed_model_runs) * 1'000'000.0 /
      measurement_wall_us;
  output << "{\"closed_loop\":{\"completed_model_requests\":"
         << completed_model_runs << ",\"measurement_wall_us\":"
         << measurement_wall_us << ",\"throughput_rps\":" << throughput_rps
         << "},\"completion\":{\"completed_model_runs\":"
         << completed_model_runs << ",\"expected_model_runs\":"
         << expected_model_runs << ",\"rate\":"
         << static_cast<double>(completed_model_runs) /
                static_cast<double>(expected_model_runs)
         << "},\"device\":" << command.device << ",\"execution_mode\":"
         << JsonString(command.mode_name) << ",\"fixed_plan\":" << fixed_plan
         << ",\"fixed_plan_sha256\":" << JsonString(Sha256Hex(fixed_plan))
         << ",\"fixed_squad_makespan_us\":{\"mean\":"
         << Mean(fixed_squad_makespans)
         << ",\"p50\":" << Percentile(fixed_squad_makespans, 0.50)
         << ",\"p95\":" << Percentile(fixed_squad_makespans, 0.95)
         << ",\"p99\":" << Percentile(fixed_squad_makespans, 0.99)
         << "},\"iterations\":" << command.iterations
         << ",\"memory_contract_passed\":"
         << (memory_contract.passed ? "true" : "false")
         << ",\"mode\":" << JsonString(command.mode_name)
         << ",\"models\":[";
  for (std::size_t model_index = 0; model_index < models.size(); ++model_index) {
    if (model_index != 0) output << ',';
    const ModelState& model = models[model_index];
    std::vector<double> service;
    std::vector<double> fixed_restricted_gpu;
    std::vector<double> fixed_unrestricted_gpu;
    std::vector<double> full_request_restricted_gpu;
    std::vector<double> full_request_unrestricted_gpu;
    std::vector<double> boundary_gap;
    std::vector<double> handoff;
    std::uint64_t cross_context_waits = 0;
    for (const TrialModelRecord& record : records) {
      if (record.model_index != model_index) continue;
      service.push_back(record.timing.service_wall_us);
      fixed_restricted_gpu.push_back(record.fixed_restricted_gpu_us);
      fixed_unrestricted_gpu.push_back(record.fixed_unrestricted_gpu_us);
      full_request_restricted_gpu.push_back(record.timing.restricted_gpu_us);
      full_request_unrestricted_gpu.push_back(record.timing.unrestricted_gpu_us);
      boundary_gap.push_back(
          record.timing.restricted_boundary_to_unrestricted_submit_gap_us);
      handoff.push_back(record.timing.host_handoff_api_wall_us);
      cross_context_waits += record.timing.cross_context_wait_count;
    }
    output << "{\"actual_restricted_sm\":" << model.actual_sm
           << ",\"artifact\":" << JsonString(model.argument.artifact.string())
           << ",\"boundary_to_u_submit_gap_us_mean\":" << Mean(boundary_gap)
           << ",\"cross_context_waits\":" << cross_context_waits
           << ",\"host_handoff_api_wall_us_mean\":" << Mean(handoff)
           << ",\"manifest_sha256\":" << JsonString(model.manifest_sha256)
           << ",\"model_id\":" << JsonString(model.model_id)
           << ",\"model_index\":" << model_index
           << ",\"output_valid_after_measurement\":"
           << (model.output_valid_after_measurement ? "true" : "false")
           << ",\"output_valid_after_warmup\":"
           << (model.output_valid_after_warmup ? "true" : "false")
           << ",\"plan\":{\"begin_kernel\":"
           << model.argument.begin_kernel << ",\"end_kernel\":"
           << model.argument.end_kernel << ",\"restricted_context_index\":"
           << model.restricted_index << ",\"restricted_sm_requested\":"
           << model.argument.restricted_sm << ",\"split_kernel\":"
           << model.argument.split_kernel << "},\"plan_sha256\":"
           << JsonString(model.plan_sha256) << ",\"profile\":"
           << JsonString(model.argument.profile.string())
           << ",\"profile_sha256\":" << JsonString(model.profile_sha256)
           << ",\"profile_schema_version\":" << model.profile.schema_version
           << ",\"fixed_restricted_gpu_us_mean\":"
           << Mean(fixed_restricted_gpu)
           << ",\"fixed_unrestricted_gpu_us_mean\":"
           << Mean(fixed_unrestricted_gpu)
           << ",\"full_request_restricted_gpu_us_mean\":"
           << Mean(full_request_restricted_gpu)
           << ",\"service_us\":{\"mean\":" << Mean(service)
           << ",\"p50\":" << Percentile(service, 0.50)
           << ",\"p95\":" << Percentile(service, 0.95)
           << ",\"p99\":" << Percentile(service, 0.99)
           << "},\"full_request_unrestricted_gpu_us_mean\":"
           << Mean(full_request_unrestricted_gpu)
           << '}';
  }
  output << "],\"passed\":" << (passed ? "true" : "false")
         << ",\"percentile_method\":\"linear_interpolation_n_minus_1\""
         << ",\"request_makespan_us\":{\"mean\":"
         << Mean(request_makespans)
         << ",\"p50\":" << Percentile(request_makespans, 0.50)
         << ",\"p95\":" << Percentile(request_makespans, 0.95)
         << ",\"p99\":" << Percentile(request_makespans, 0.99)
         << "},\"schema_version\":2,\"status\":"
         << JsonString(passed ? "passed" : "failed")
         << ",\"trial_model_rows\":" << records.size()
         << ",\"warmups\":" << command.warmups << '}';
  return output.str();
}

int Run(const CommandLine& command) {
  PrepareResultDirectory(command.result_directory);
  std::array<ModelState, 2> models = {
      LoadModel(command.models[0], command),
      LoadModel(command.models[1], command)};
  if (models[0].model_id == models[1].model_id ||
      models[0].manifest_sha256 == models[1].manifest_sha256) {
    throw std::runtime_error("the two frozen replay models must be distinct");
  }
  if (models[0].profile.physical_sm != models[1].profile.physical_sm ||
      models[0].actual_sm + models[1].actual_sm >
          models[0].profile.physical_sm) {
    throw std::runtime_error(
        "frozen restricted SM allocations exceed one physical GPU");
  }
  const std::uint32_t total_squad_kernels =
      (models[0].argument.end_kernel - models[0].argument.begin_kernel) +
      (models[1].argument.end_kernel - models[1].argument.begin_kernel);
  if (total_squad_kernels > 50U) {
    throw std::runtime_error(
        "the two frozen Semi-SP ranges exceed the 50-kernel squad bound");
  }

  for (std::uint32_t iteration = 0; iteration < command.warmups; ++iteration) {
    (void)RunRound(&models, static_cast<std::uint64_t>(iteration) + 1U,
                   iteration % 2U != 0U);
  }
  for (ModelState& model : models) {
    model.output_valid_after_warmup = model.executor->OutputMatchesReference();
    if (!model.output_valid_after_warmup) {
      throw std::runtime_error("warmup output validation failed for " +
                               model.model_id);
    }
    model.executor->ResetRunAudit();
  }

  std::vector<TrialModelRecord> records;
  std::vector<double> fixed_squad_makespans;
  std::vector<double> request_makespans;
  records.reserve(static_cast<std::size_t>(command.iterations) * models.size());
  fixed_squad_makespans.reserve(command.iterations);
  request_makespans.reserve(command.iterations);
  const Clock::time_point measurement_start = Clock::now();
  for (std::uint32_t iteration = 0; iteration < command.iterations; ++iteration) {
    const bool reverse_order = iteration % 2U != 0U;
    const std::uint64_t round_id =
        static_cast<std::uint64_t>(command.warmups) + iteration + 1U;
    RoundResult round = RunRound(&models, round_id, reverse_order);
    fixed_squad_makespans.push_back(round.fixed_squad_makespan_us);
    request_makespans.push_back(round.request_makespan_us);
    for (std::size_t model_index = 0; model_index < models.size(); ++model_index) {
      const std::uint32_t submit_order =
          reverse_order ? static_cast<std::uint32_t>(1U - model_index)
                        : static_cast<std::uint32_t>(model_index);
      records.push_back(
          {iteration, submit_order, model_index, round_id * 2U + model_index,
           round.fixed_squad_makespan_us, round.request_makespan_us,
           round.fixed_restricted_gpu_us[model_index],
           round.fixed_unrestricted_gpu_us[model_index],
           round.timings[model_index]});
    }
  }
  const double measurement_wall_us =
      std::chrono::duration<double, std::micro>(Clock::now() - measurement_start)
          .count();

  for (ModelState& model : models) {
    model.output_valid_after_measurement = model.executor->OutputMatchesReference();
  }
  std::vector<const ExecutorAudit*> audits = {
      &models[0].executor->audit(), &models[1].executor->audit()};
  const MemoryContractReport memory_contract = BuildMemoryContract(audits);
  const std::string summary = SummaryJson(
      command, models, records, fixed_squad_makespans, request_makespans,
      measurement_wall_us, memory_contract);
  WriteText(command.result_directory / "trials.csv",
            TrialsCsv(records, models, command.mode_name));
  WriteText(command.result_directory / "summary.json", summary);
  WriteText(command.result_directory / "executor_audit_model0.json",
            models[0].executor->AuditJson());
  WriteText(command.result_directory / "executor_audit_model1.json",
            models[1].executor->AuditJson());
  WriteText(command.result_directory / "memory_contract.json",
            MemoryContractJson(memory_contract));

  bool valid = memory_contract.passed &&
               records.size() == command.iterations * models.size() &&
               std::all_of(models.begin(), models.end(),
                           [](const ModelState& model) {
                             return model.output_valid_after_warmup &&
                                    model.output_valid_after_measurement;
                           });
  for (const TrialModelRecord& record : records) {
    valid = valid && record.timing.complete &&
            record.timing.service_wall_us > 0.0 &&
            record.request_makespan_us >= record.timing.service_wall_us &&
            record.request_makespan_us >= record.fixed_squad_makespan_us &&
            record.fixed_unrestricted_gpu_us > 0.0 &&
            record.timing.unrestricted_gpu_us >=
                record.fixed_unrestricted_gpu_us &&
            record.timing.restricted_gpu_us ==
                record.fixed_restricted_gpu_us &&
            (command.mode == NativeExecutionMode::kAdaptive
                 ? record.fixed_restricted_gpu_us > 0.0
                 : record.fixed_restricted_gpu_us == 0.0);
  }
  for (ModelState& model : models) model.executor->Close();
  std::cout << summary << '\n';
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
