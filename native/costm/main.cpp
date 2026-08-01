#include <charconv>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "artifact_loader.h"
#include "native_executor.h"

namespace costm::native {
namespace {

struct CommandLine {
  bool help = false;
  std::filesystem::path artifact;
  std::vector<std::uint32_t> restricted_sm;
  std::uint32_t split_kernel = 0;
  std::uint64_t request_id = 1;
  std::size_t restricted_index = 0;
  int device = 0;
  std::filesystem::path audit;
};

constexpr std::string_view kUsage =
    "Usage: costm-executor --artifact ROOT --restricted-sm N "
    "--split-kernel K [options]\n"
    "Options:\n"
    "  --artifact ROOT         canonical hash-bound artifact directory\n"
    "  --restricted-sm N       repeat for each restricted context\n"
    "  --restricted-index N    context used by this request (default 0)\n"
    "  --request-id N          auditable request ID (default 1)\n"
    "  --device N              CUDA device ordinal (default 0)\n"
    "  --audit FILE            write JSON to FILE instead of stdout\n"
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
  if (error != std::errc{} || position != value.data() + value.size()) {
    throw std::invalid_argument(label + " must be an integer: " + value);
  }
  return result;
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
      result.restricted_sm.push_back(ParseInteger<std::uint32_t>(
          RequireValue(argc, argv, &index, option), option));
    } else if (option == "--split-kernel") {
      result.split_kernel = ParseInteger<std::uint32_t>(
          RequireValue(argc, argv, &index, option), option);
    } else if (option == "--request-id") {
      result.request_id = ParseInteger<std::uint64_t>(
          RequireValue(argc, argv, &index, option), option);
    } else if (option == "--restricted-index") {
      result.restricted_index = ParseInteger<std::size_t>(
          RequireValue(argc, argv, &index, option), option);
    } else if (option == "--device") {
      result.device = ParseInteger<int>(RequireValue(argc, argv, &index, option), option);
    } else if (option == "--audit") {
      result.audit = RequireValue(argc, argv, &index, option);
    } else {
      throw std::invalid_argument("unknown option: " + option);
    }
  }
  if (result.help) return result;
  if (result.artifact.empty() || result.restricted_sm.empty() ||
      result.split_kernel == 0) {
    throw std::invalid_argument("--artifact, --restricted-sm and --split-kernel are required");
  }
  return result;
}

void WriteText(const std::filesystem::path& path, const std::string& payload) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  if (!output || !output.write(payload.data(), static_cast<std::streamsize>(payload.size())) ||
      !output.put('\n') || !output.flush()) {
    throw std::runtime_error("could not write audit file: " + path.string());
  }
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

int Run(const CommandLine& command) {
  auto executor = NativeExecutor::CreateVerified(
      LoadVerifiedArtifact(command.artifact), command.device, command.restricted_sm);
  executor->RunSquadSwitch(command.request_id, command.restricted_index,
                           command.split_kernel);
  if (!executor->OutputMatchesReference()) {
    throw std::runtime_error("native output does not match the hash-bound reference output");
  }
  const std::string audit = executor->AuditJson();
  executor->Close();
  if (command.audit.empty()) {
    std::cout << audit << '\n';
  } else {
    WriteText(command.audit, audit);
  }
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
    std::cerr << "{\"message\":\"" << costm::native::EscapeError(error.what())
              << "\",\"status\":\"error\"}\n";
    return 2;
  }
}
