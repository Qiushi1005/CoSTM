#include <charconv>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <unistd.h>

#include "artifact_loader.h"
#include "kernel_profiler.h"
#include "native_executor.h"

namespace costm::native {
namespace {

struct CommandLine {
  bool help = false;
  std::filesystem::path artifact;
  std::vector<std::uint32_t> restricted_sm;
  int device = 0;
  std::uint32_t warmups = 10;
  std::uint32_t repeats = 50;
  std::filesystem::path json;
  std::filesystem::path csv;
};

constexpr std::string_view kUsage =
    "Usage: costm-kernel-profiler --artifact ROOT "
    "--restricted-sm 20,40,60 --json FILE --csv FILE [options]\n"
    "Options:\n"
    "  --artifact ROOT         canonical hash-bound artifact directory\n"
    "  --restricted-sm LIST    comma-separated unique restricted SM counts\n"
    "  --device N              CUDA device ordinal (default 0)\n"
    "  --warmups N             full-model warmups per context (default 10)\n"
    "  --repeats N             measured repeats per context (default 50)\n"
    "  --json FILE             canonical JSON report (must not exist)\n"
    "  --csv FILE              canonical per-kernel CSV (must not exist)\n"
    "  --help                  show this message without initializing CUDA\n";

std::string RequireValue(int argc, char** argv, int* index,
                         const std::string& option) {
  if (*index + 1 >= argc) throw std::invalid_argument(option + " requires a value");
  return argv[++*index];
}

template <typename Integer>
Integer ParseInteger(const std::string& value, const std::string& label) {
  Integer result{};
  const auto [position, error] =
      std::from_chars(value.data(), value.data() + value.size(), result);
  if (value.empty() || error != std::errc{} ||
      position != value.data() + value.size()) {
    throw std::invalid_argument(label + " must be an integer: " + value);
  }
  return result;
}

void AppendSmList(const std::string& value, std::vector<std::uint32_t>* output) {
  std::size_t begin = 0;
  while (begin <= value.size()) {
    const std::size_t comma = value.find(',', begin);
    const std::size_t end = comma == std::string::npos ? value.size() : comma;
    const std::string token = value.substr(begin, end - begin);
    const std::uint32_t sm = ParseInteger<std::uint32_t>(token, "--restricted-sm");
    if (sm == 0) throw std::invalid_argument("--restricted-sm values must be positive");
    output->push_back(sm);
    if (comma == std::string::npos) break;
    begin = comma + 1;
  }
}

CommandLine ParseCommandLine(int argc, char** argv) {
  CommandLine result;
  for (int index = 1; index < argc; ++index) {
    const std::string option = argv[index];
    if (option == "--help") {
      result.help = true;
    } else if (option == "--artifact") {
      result.artifact = RequireValue(argc, argv, &index, option);
    } else if (option == "--restricted-sm") {
      AppendSmList(RequireValue(argc, argv, &index, option),
                   &result.restricted_sm);
    } else if (option == "--device") {
      result.device = ParseInteger<int>(RequireValue(argc, argv, &index, option),
                                        option);
    } else if (option == "--warmups") {
      result.warmups = ParseInteger<std::uint32_t>(
          RequireValue(argc, argv, &index, option), option);
    } else if (option == "--repeats") {
      result.repeats = ParseInteger<std::uint32_t>(
          RequireValue(argc, argv, &index, option), option);
    } else if (option == "--json") {
      result.json = RequireValue(argc, argv, &index, option);
    } else if (option == "--csv") {
      result.csv = RequireValue(argc, argv, &index, option);
    } else {
      throw std::invalid_argument("unknown option: " + option);
    }
  }
  if (result.help) return result;
  if (result.artifact.empty() || result.restricted_sm.empty() || result.json.empty() ||
      result.csv.empty()) {
    throw std::invalid_argument(
        "--artifact, --restricted-sm, --json and --csv are required");
  }
  if (result.device < 0) throw std::invalid_argument("--device must be nonnegative");
  if (result.warmups == 0 || result.warmups > 100000) {
    throw std::invalid_argument("--warmups must be in [1, 100000]");
  }
  if (result.repeats < 2 || result.repeats > 100000) {
    throw std::invalid_argument("--repeats must be in [2, 100000]");
  }
  if (result.restricted_sm.size() > 32) {
    throw std::invalid_argument("at most 32 restricted SM contexts may be profiled");
  }
  const std::set<std::uint32_t> unique_sm(result.restricted_sm.begin(),
                                          result.restricted_sm.end());
  if (unique_sm.size() != result.restricted_sm.size()) {
    throw std::invalid_argument("--restricted-sm values must be unique");
  }
  if (std::filesystem::absolute(result.json).lexically_normal() ==
      std::filesystem::absolute(result.csv).lexically_normal()) {
    throw std::invalid_argument("--json and --csv must name different files");
  }
  return result;
}

std::string EscapeError(const std::string& message) {
  std::string escaped;
  escaped.reserve(message.size());
  for (char character : message) {
    if (character == '"' || character == '\\') escaped.push_back('\\');
    escaped.push_back(static_cast<unsigned char>(character) < 0x20 ? ' ' : character);
  }
  return escaped;
}

void WriteFile(const std::filesystem::path& path, const std::string& payload) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  if (!output ||
      !output.write(payload.data(), static_cast<std::streamsize>(payload.size()))) {
    throw std::runtime_error("could not write profile output: " + path.string());
  }
  if ((payload.empty() || payload.back() != '\n') && !output.put('\n')) {
    throw std::runtime_error("could not terminate profile output: " + path.string());
  }
  if (!output.flush()) {
    throw std::runtime_error("could not flush profile output: " + path.string());
  }
}

void PublishOutputs(const std::filesystem::path& json_path,
                    const std::string& json_payload,
                    const std::filesystem::path& csv_path,
                    const std::string& csv_payload) {
  std::error_code error;
  if (std::filesystem::exists(json_path, error) || error) {
    throw std::runtime_error("JSON output already exists or cannot be inspected: " +
                             json_path.string());
  }
  error.clear();
  if (std::filesystem::exists(csv_path, error) || error) {
    throw std::runtime_error("CSV output already exists or cannot be inspected: " +
                             csv_path.string());
  }
  const std::string suffix = ".tmp." + std::to_string(static_cast<long long>(getpid()));
  const std::filesystem::path json_temporary(json_path.string() + suffix);
  const std::filesystem::path csv_temporary(csv_path.string() + suffix);
  if (std::filesystem::exists(json_temporary) ||
      std::filesystem::exists(csv_temporary)) {
    throw std::runtime_error("temporary profile output already exists");
  }
  bool json_published = false;
  try {
    WriteFile(json_temporary, json_payload);
    WriteFile(csv_temporary, csv_payload);
    std::filesystem::rename(json_temporary, json_path);
    json_published = true;
    std::filesystem::rename(csv_temporary, csv_path);
  } catch (...) {
    std::error_code ignored;
    std::filesystem::remove(json_temporary, ignored);
    std::filesystem::remove(csv_temporary, ignored);
    if (json_published) std::filesystem::remove(json_path, ignored);
    throw;
  }
}

int Run(const CommandLine& command) {
  auto executor = NativeExecutor::CreateVerified(
      LoadVerifiedArtifact(command.artifact), command.device,
      command.restricted_sm);
  KernelProfileReport report;
  {
    NativeKernelProfiler profiler(*executor);
    report = profiler.Run(command.warmups, command.repeats);
  }
  const std::string json = KernelProfileJson(report);
  const std::string csv = KernelProfileCsv(report);
  executor->Close();
  PublishOutputs(command.json, json, command.csv, csv);
  std::cout << "{\"contexts\":" << report.contexts.size()
            << ",\"csv\":\"" << EscapeError(command.csv.string())
            << "\",\"json\":\"" << EscapeError(command.json.string())
            << "\",\"status\":\"complete\"}\n";
  return 0;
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
