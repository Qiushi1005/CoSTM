#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <unistd.h>

#include "artifact_loader.h"
#include "kernel_profiler.h"
#include "native_executor.h"

namespace costm::native {
namespace {

struct SmPair {
  std::uint32_t first = 0;
  std::uint32_t second = 0;
};

struct CommandLine {
  bool help = false;
  std::array<std::filesystem::path, 2> artifacts;
  std::size_t artifact_count = 0;
  std::vector<SmPair> sm_pairs;
  int device = 0;
  std::uint32_t warmups = 3;
  std::uint32_t repeats = 12;
  std::filesystem::path json;
  std::filesystem::path csv;
};

constexpr std::string_view kUsage =
    "Usage: costm-edge-pair-profiler --model ARTIFACT --model ARTIFACT "
    "--sm-pair FIRST,SECOND [--sm-pair ...] --json FILE --csv FILE [options]\n"
    "Options:\n"
    "  --device N       CUDA ordinal (default 0)\n"
    "  --warmups N      concurrent full-request warmups (default 3)\n"
    "  --repeats N      measured concurrent repeats (default 12)\n";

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
  if (value.empty() || error != std::errc{} || end != value.data() + value.size()) {
    throw std::invalid_argument(std::string(label) + " must be an integer");
  }
  return result;
}

SmPair ParseSmPair(const std::string& value) {
  const std::size_t comma = value.find(',');
  if (comma == std::string::npos || value.find(',', comma + 1U) != std::string::npos) {
    throw std::invalid_argument("--sm-pair must be FIRST,SECOND");
  }
  SmPair result{
      ParseInteger<std::uint32_t>(std::string_view(value).substr(0, comma),
                                  "first SM"),
      ParseInteger<std::uint32_t>(std::string_view(value).substr(comma + 1U),
                                  "second SM")};
  if (result.first == 0 || result.second == 0) {
    throw std::invalid_argument("SM pair values must be positive");
  }
  return result;
}

CommandLine ParseCommandLine(int argc, char** argv) {
  CommandLine result;
  for (int index = 1; index < argc; ++index) {
    const std::string option = argv[index];
    if (option == "--help") {
      result.help = true;
    } else if (option == "--model") {
      if (result.artifact_count == result.artifacts.size()) {
        throw std::invalid_argument("exactly two --model values are permitted");
      }
      result.artifacts[result.artifact_count++] =
          RequireValue(argc, argv, &index, option);
    } else if (option == "--sm-pair") {
      result.sm_pairs.push_back(ParseSmPair(RequireValue(argc, argv, &index, option)));
    } else if (option == "--device") {
      result.device = ParseInteger<int>(RequireValue(argc, argv, &index, option),
                                        "device");
    } else if (option == "--warmups") {
      result.warmups = ParseInteger<std::uint32_t>(
          RequireValue(argc, argv, &index, option), "warmups");
    } else if (option == "--repeats") {
      result.repeats = ParseInteger<std::uint32_t>(
          RequireValue(argc, argv, &index, option), "repeats");
    } else if (option == "--json") {
      result.json = RequireValue(argc, argv, &index, option);
    } else if (option == "--csv") {
      result.csv = RequireValue(argc, argv, &index, option);
    } else {
      throw std::invalid_argument("unknown option: " + option);
    }
  }
  if (result.help) return result;
  if (result.artifact_count != 2 || result.sm_pairs.empty() || result.json.empty() ||
      result.csv.empty()) {
    throw std::invalid_argument(
        "two --model values, --sm-pair, --json and --csv are required");
  }
  if (result.device < 0 || result.warmups == 0 || result.repeats < 2) {
    throw std::invalid_argument("device/warmup/repeat values are invalid");
  }
  if (result.json.lexically_normal() == result.csv.lexically_normal()) {
    throw std::invalid_argument("JSON and CSV outputs must differ");
  }
  std::set<std::pair<std::uint32_t, std::uint32_t>> unique;
  for (const SmPair& pair : result.sm_pairs) {
    if (!unique.emplace(pair.first, pair.second).second) {
      throw std::invalid_argument("duplicate SM pair");
    }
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
  if (value.find_first_of(",\"\r\n") == std::string_view::npos) {
    return std::string(value);
  }
  std::string output = "\"";
  for (const char character : value) {
    if (character == '"') output.push_back('"');
    output.push_back(character);
  }
  output.push_back('"');
  return output;
}

void WriteFile(const std::filesystem::path& path, const std::string& payload) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  if (!output || !output.write(payload.data(),
                               static_cast<std::streamsize>(payload.size())) ||
      !output.flush()) {
    throw std::runtime_error("cannot write pair profile output: " + path.string());
  }
}

void PublishOutputs(const CommandLine& command, const std::string& json,
                    const std::string& csv) {
  for (const std::filesystem::path& path : {command.json, command.csv}) {
    if (std::filesystem::exists(path)) {
      throw std::runtime_error("pair profile output already exists: " + path.string());
    }
    if (!path.parent_path().empty()) {
      std::filesystem::create_directories(path.parent_path());
    }
  }
  const std::string suffix = ".tmp." + std::to_string(static_cast<long long>(getpid()));
  const std::filesystem::path json_tmp(command.json.string() + suffix);
  const std::filesystem::path csv_tmp(command.csv.string() + suffix);
  bool json_published = false;
  try {
    WriteFile(json_tmp, json);
    WriteFile(csv_tmp, csv);
    std::filesystem::rename(json_tmp, command.json);
    json_published = true;
    std::filesystem::rename(csv_tmp, command.csv);
  } catch (...) {
    std::error_code ignored;
    std::filesystem::remove(json_tmp, ignored);
    std::filesystem::remove(csv_tmp, ignored);
    if (json_published) std::filesystem::remove(command.json, ignored);
    throw;
  }
}

int Run(const CommandLine& command) {
  std::array<std::vector<std::uint32_t>, 2> contexts;
  for (const SmPair& pair : command.sm_pairs) {
    contexts[0].push_back(pair.first);
    contexts[1].push_back(pair.second);
  }
  for (auto& values : contexts) {
    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
  }
  std::array<std::unique_ptr<NativeExecutor>, 2> executors = {
      NativeExecutor::CreateVerified(LoadVerifiedArtifact(command.artifacts[0]),
                                     command.device, contexts[0]),
      NativeExecutor::CreateVerified(LoadVerifiedArtifact(command.artifacts[1]),
                                     command.device, contexts[1])};
  const std::array<std::string, 2> model_ids = {
      executors[0]->audit().model_id, executors[1]->audit().model_id};
  if (model_ids[0] == model_ids[1]) {
    throw std::invalid_argument("pair profile requires two different models");
  }
  std::vector<ConcurrentPairProfileSummary> reports;
  reports.reserve(command.sm_pairs.size());
  {
    NativeKernelProfiler first(*executors[0]);
    NativeKernelProfiler second(*executors[1]);
    for (const SmPair& pair : command.sm_pairs) {
      reports.push_back(NativeKernelProfiler::RunConcurrentPair(
          first, pair.first, second, pair.second, command.warmups,
          command.repeats));
    }
  }
  const bool correctness = executors[0]->OutputMatchesReference() &&
                           executors[1]->OutputMatchesReference();
  if (!correctness) throw std::runtime_error("pair profile output validation failed");

  std::ostringstream csv;
  csv << std::fixed << std::setprecision(6)
      << "allocation_index,iteration,model_index,model_id,victim_sm,"
         "corunner_model,corunner_sm,service_us,host_launch_skew_us\n";
  for (std::size_t allocation = 0; allocation < reports.size(); ++allocation) {
    const ConcurrentPairProfileSummary& report = reports[allocation];
    for (std::size_t iteration = 0;
         iteration < report.full_request_samples_us[0].size(); ++iteration) {
      for (std::size_t model = 0; model < model_ids.size(); ++model) {
        const std::size_t peer = 1U - model;
        csv << allocation << ',' << iteration << ',' << model << ','
            << CsvField(model_ids[model]) << ',' << report.actual_sm[model] << ','
            << CsvField(model_ids[peer]) << ',' << report.actual_sm[peer] << ','
            << report.full_request_samples_us[model][iteration] << ','
            << report.host_launch_skew_us[iteration] << '\n';
      }
    }
  }

  std::ostringstream json;
  json << std::fixed << std::setprecision(6)
       << "{\"allocations\":[";
  for (std::size_t allocation = 0; allocation < reports.size(); ++allocation) {
    if (allocation != 0) json << ',';
    const ConcurrentPairProfileSummary& report = reports[allocation];
    json << "{\"host_launch_skew_us_p95\":"
         << ProfilePercentile(report.host_launch_skew_us, 0.95)
         << ",\"models\":[";
    for (std::size_t model = 0; model < model_ids.size(); ++model) {
      if (model != 0) json << ',';
      json << "{\"model_id\":" << JsonString(model_ids[model])
           << ",\"p50_us\":"
           << ProfilePercentile(report.full_request_samples_us[model], 0.50)
           << ",\"p95_us\":"
           << ProfilePercentile(report.full_request_samples_us[model], 0.95)
           << ",\"sm\":" << report.actual_sm[model] << '}';
    }
    json << "]}";
  }
  json << "],\"correctness\":true,\"device\":" << command.device
       << ",\"kind\":\"costm_edge_concurrent_pair_profile\",\"models\":["
       << JsonString(model_ids[0]) << ',' << JsonString(model_ids[1])
       << "],\"repeats\":" << command.repeats
       << ",\"schema_version\":1,\"warmups\":" << command.warmups << "}\n";

  executors[1]->Close();
  executors[0]->Close();
  PublishOutputs(command, json.str(), csv.str());
  std::cout << "{\"allocations\":" << reports.size()
            << ",\"rows\":" << reports.size() * command.repeats * 2U
            << ",\"status\":\"complete\"}\n";
  return 0;
}

std::string EscapeError(const std::string& message) {
  std::string output;
  for (const unsigned char character : message) {
    if (character == '"' || character == '\\') output.push_back('\\');
    output.push_back(character < 0x20U ? ' ' : static_cast<char>(character));
  }
  return output;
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
