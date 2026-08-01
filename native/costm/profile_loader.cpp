#include "profile_loader.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <variant>

namespace costm::native {
namespace {

class JsonValue {
 public:
  using Object = std::vector<std::pair<std::string, JsonValue>>;
  using Array = std::vector<JsonValue>;
  using Storage = std::variant<std::nullptr_t, bool, double, std::string, Array,
                               Object>;

  JsonValue() : value_(nullptr) {}
  explicit JsonValue(bool value) : value_(value) {}
  explicit JsonValue(double value) : value_(value) {}
  explicit JsonValue(std::string value) : value_(std::move(value)) {}
  explicit JsonValue(Array value) : value_(std::move(value)) {}
  explicit JsonValue(Object value) : value_(std::move(value)) {}

  bool IsBool() const { return std::holds_alternative<bool>(value_); }
  bool IsNumber() const { return std::holds_alternative<double>(value_); }
  bool IsString() const { return std::holds_alternative<std::string>(value_); }
  bool IsArray() const { return std::holds_alternative<Array>(value_); }
  bool IsObject() const { return std::holds_alternative<Object>(value_); }
  bool Bool() const { return std::get<bool>(value_); }
  double Number() const { return std::get<double>(value_); }
  const std::string& String() const { return std::get<std::string>(value_); }
  const Array& ArrayValue() const { return std::get<Array>(value_); }
  const Object& ObjectValue() const { return std::get<Object>(value_); }

 private:
  Storage value_;
};

class JsonParser {
 public:
  explicit JsonParser(std::string input) : input_(std::move(input)) {}

  JsonValue Parse() {
    SkipWhitespace();
    JsonValue result = ParseValue();
    SkipWhitespace();
    if (position_ != input_.size()) Fail("trailing JSON data");
    return result;
  }

 private:
  [[noreturn]] void Fail(const char* message) const {
    throw ProfileError(std::string("profile JSON at byte ") +
                       std::to_string(position_) + ": " + message);
  }

  void SkipWhitespace() {
    while (position_ < input_.size()) {
      const char character = input_[position_];
      if (character != ' ' && character != '\n' && character != '\r' &&
          character != '\t') {
        break;
      }
      ++position_;
    }
  }

  bool Consume(char expected) {
    if (position_ < input_.size() && input_[position_] == expected) {
      ++position_;
      return true;
    }
    return false;
  }

  JsonValue ParseValue() {
    SkipWhitespace();
    if (position_ == input_.size()) Fail("missing value");
    switch (input_[position_]) {
      case '{': return ParseObject();
      case '[': return ParseArray();
      case '"': return JsonValue(ParseString());
      case 't': return ParseLiteral("true", JsonValue(true));
      case 'f': return ParseLiteral("false", JsonValue(false));
      case 'n': return ParseLiteral("null", JsonValue());
      default: return ParseNumber();
    }
  }

  JsonValue ParseLiteral(std::string_view literal, JsonValue value) {
    if (input_.compare(position_, literal.size(), literal) != 0) {
      Fail("invalid literal");
    }
    position_ += literal.size();
    return value;
  }

  static int HexValue(char character) {
    if (character >= '0' && character <= '9') return character - '0';
    if (character >= 'a' && character <= 'f') return character - 'a' + 10;
    if (character >= 'A' && character <= 'F') return character - 'A' + 10;
    return -1;
  }

  void AppendCodepoint(std::string* output, std::uint32_t codepoint) {
    if (codepoint >= 0xD800U && codepoint <= 0xDFFFU) {
      Fail("unpaired UTF-16 surrogate");
    }
    if (codepoint <= 0x7FU) {
      output->push_back(static_cast<char>(codepoint));
    } else if (codepoint <= 0x7FFU) {
      output->push_back(static_cast<char>(0xC0U | (codepoint >> 6U)));
      output->push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
    } else if (codepoint <= 0xFFFFU) {
      output->push_back(static_cast<char>(0xE0U | (codepoint >> 12U)));
      output->push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3FU)));
      output->push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
    } else if (codepoint <= 0x10FFFFU) {
      output->push_back(static_cast<char>(0xF0U | (codepoint >> 18U)));
      output->push_back(static_cast<char>(0x80U | ((codepoint >> 12U) & 0x3FU)));
      output->push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3FU)));
      output->push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
    } else {
      Fail("invalid Unicode codepoint");
    }
  }

  std::string ParseString() {
    if (!Consume('"')) Fail("expected string");
    std::string result;
    while (position_ < input_.size()) {
      const unsigned char character =
          static_cast<unsigned char>(input_[position_++]);
      if (character == '"') return result;
      if (character < 0x20U) Fail("control character in string");
      if (character != '\\') {
        result.push_back(static_cast<char>(character));
        continue;
      }
      if (position_ == input_.size()) Fail("unterminated escape");
      const char escape = input_[position_++];
      switch (escape) {
        case '"': result.push_back('"'); break;
        case '\\': result.push_back('\\'); break;
        case '/': result.push_back('/'); break;
        case 'b': result.push_back('\b'); break;
        case 'f': result.push_back('\f'); break;
        case 'n': result.push_back('\n'); break;
        case 'r': result.push_back('\r'); break;
        case 't': result.push_back('\t'); break;
        case 'u': {
          if (position_ + 4U > input_.size()) Fail("short Unicode escape");
          std::uint32_t codepoint = 0;
          for (int index = 0; index < 4; ++index) {
            const int nibble = HexValue(input_[position_++]);
            if (nibble < 0) Fail("invalid Unicode escape");
            codepoint = (codepoint << 4U) | static_cast<std::uint32_t>(nibble);
          }
          if (codepoint >= 0xD800U && codepoint <= 0xDBFFU) {
            if (position_ + 6U > input_.size() || input_[position_] != '\\' ||
                input_[position_ + 1U] != 'u') {
              Fail("unpaired UTF-16 high surrogate");
            }
            position_ += 2U;
            std::uint32_t low = 0;
            for (int index = 0; index < 4; ++index) {
              const int nibble = HexValue(input_[position_++]);
              if (nibble < 0) Fail("invalid Unicode escape");
              low = (low << 4U) | static_cast<std::uint32_t>(nibble);
            }
            if (low < 0xDC00U || low > 0xDFFFU) {
              Fail("invalid UTF-16 low surrogate");
            }
            codepoint = 0x10000U + ((codepoint - 0xD800U) << 10U) +
                        (low - 0xDC00U);
          }
          AppendCodepoint(&result, codepoint);
          break;
        }
        default: Fail("invalid string escape");
      }
    }
    Fail("unterminated string");
  }

  JsonValue ParseNumber() {
    const std::size_t begin = position_;
    if (Consume('-') && position_ == input_.size()) Fail("invalid number");
    if (position_ == input_.size()) Fail("invalid number");
    if (input_[position_] == '0') {
      ++position_;
      if (position_ < input_.size() && input_[position_] >= '0' &&
          input_[position_] <= '9') {
        Fail("leading zero in number");
      }
    } else {
      if (input_[position_] < '1' || input_[position_] > '9') {
        Fail("invalid number");
      }
      while (position_ < input_.size() && input_[position_] >= '0' &&
             input_[position_] <= '9') {
        ++position_;
      }
    }
    if (Consume('.')) {
      if (position_ == input_.size() || input_[position_] < '0' ||
          input_[position_] > '9') {
        Fail("fraction requires digits");
      }
      while (position_ < input_.size() && input_[position_] >= '0' &&
             input_[position_] <= '9') {
        ++position_;
      }
    }
    if (position_ < input_.size() &&
        (input_[position_] == 'e' || input_[position_] == 'E')) {
      ++position_;
      if (position_ < input_.size() &&
          (input_[position_] == '+' || input_[position_] == '-')) {
        ++position_;
      }
      if (position_ == input_.size() || input_[position_] < '0' ||
          input_[position_] > '9') {
        Fail("exponent requires digits");
      }
      while (position_ < input_.size() && input_[position_] >= '0' &&
             input_[position_] <= '9') {
        ++position_;
      }
    }
    const std::string token = input_.substr(begin, position_ - begin);
    char* end = nullptr;
    const double value = std::strtod(token.c_str(), &end);
    if (end != token.c_str() + token.size() || !std::isfinite(value)) {
      Fail("number is not finite");
    }
    return JsonValue(value);
  }

  JsonValue ParseArray() {
    if (!Consume('[')) Fail("expected array");
    JsonValue::Array values;
    SkipWhitespace();
    if (Consume(']')) return JsonValue(std::move(values));
    while (true) {
      values.push_back(ParseValue());
      SkipWhitespace();
      if (Consume(']')) return JsonValue(std::move(values));
      if (!Consume(',')) Fail("expected array comma");
      SkipWhitespace();
    }
  }

  JsonValue ParseObject() {
    if (!Consume('{')) Fail("expected object");
    JsonValue::Object values;
    SkipWhitespace();
    if (Consume('}')) return JsonValue(std::move(values));
    while (true) {
      SkipWhitespace();
      if (position_ == input_.size() || input_[position_] != '"') {
        Fail("object key must be a string");
      }
      const std::string key = ParseString();
      if (std::any_of(values.begin(), values.end(), [&](const auto& entry) {
            return entry.first == key;
          })) {
        Fail("duplicate object key");
      }
      SkipWhitespace();
      if (!Consume(':')) Fail("expected object colon");
      values.emplace_back(key, ParseValue());
      SkipWhitespace();
      if (Consume('}')) return JsonValue(std::move(values));
      if (!Consume(',')) Fail("expected object comma");
    }
  }

  std::string input_;
  std::size_t position_ = 0;
};

const JsonValue& Field(const JsonValue& object, std::string_view name) {
  if (!object.IsObject()) throw ProfileError("profile value is not an object");
  for (const auto& entry : object.ObjectValue()) {
    if (entry.first == name) return entry.second;
  }
  throw ProfileError("profile missing field: " + std::string(name));
}

bool HasField(const JsonValue& object, std::string_view name) {
  if (!object.IsObject()) return false;
  return std::any_of(object.ObjectValue().begin(), object.ObjectValue().end(),
                     [&](const auto& entry) { return entry.first == name; });
}

void RequireKeys(const JsonValue& object,
                 std::initializer_list<std::string_view> expected) {
  if (!object.IsObject()) throw ProfileError("profile value is not an object");
  for (const auto& entry : object.ObjectValue()) {
    if (std::find(expected.begin(), expected.end(), entry.first) ==
        expected.end()) {
      throw ProfileError("unknown profile field: " + entry.first);
    }
  }
  for (const std::string_view key : expected) {
    if (!HasField(object, key)) {
      throw ProfileError("profile missing field: " + std::string(key));
    }
  }
}

std::string StringField(const JsonValue& object, std::string_view name) {
  const JsonValue& value = Field(object, name);
  if (!value.IsString() || value.String().empty()) {
    throw ProfileError("profile field must be a nonempty string: " +
                       std::string(name));
  }
  return value.String();
}

bool BoolField(const JsonValue& object, std::string_view name) {
  const JsonValue& value = Field(object, name);
  if (!value.IsBool()) throw ProfileError("profile field must be boolean: " +
                                          std::string(name));
  return value.Bool();
}

double NumberField(const JsonValue& object, std::string_view name) {
  const JsonValue& value = Field(object, name);
  if (!value.IsNumber() || !std::isfinite(value.Number())) {
    throw ProfileError("profile field must be finite number: " +
                       std::string(name));
  }
  return value.Number();
}

std::uint64_t UnsignedField(const JsonValue& object, std::string_view name,
                            std::uint64_t maximum) {
  const double number = NumberField(object, name);
  if (number < 0.0 || std::floor(number) != number ||
      number > static_cast<double>(maximum)) {
    throw ProfileError("profile field must be an unsigned integer: " +
                       std::string(name));
  }
  return static_cast<std::uint64_t>(number);
}

std::uint32_t U32Field(const JsonValue& object, std::string_view name) {
  return static_cast<std::uint32_t>(
      UnsignedField(object, name, std::numeric_limits<std::uint32_t>::max()));
}

void RequireFiniteNonnegative(double value, std::string_view name,
                              bool strictly_positive = false) {
  if (!std::isfinite(value) || value < 0.0 ||
      (strictly_positive && value == 0.0)) {
    throw ProfileError("profile number is out of range: " + std::string(name));
  }
}

bool IsSha256(const std::string& value) {
  return value.size() == 64U &&
         std::all_of(value.begin(), value.end(), [](unsigned char character) {
           return (character >= '0' && character <= '9') ||
                  (character >= 'a' && character <= 'f');
         });
}

ProfileCreationCounters ParseCounters(const JsonValue& value) {
  RequireKeys(value, {"contexts", "events", "function_registrations",
                      "modules", "streams", "vmm_arenas"});
  return {UnsignedField(value, "contexts", std::numeric_limits<std::uint64_t>::max()),
          UnsignedField(value, "events", std::numeric_limits<std::uint64_t>::max()),
          UnsignedField(value, "function_registrations",
                        std::numeric_limits<std::uint64_t>::max()),
          UnsignedField(value, "modules", std::numeric_limits<std::uint64_t>::max()),
          UnsignedField(value, "streams", std::numeric_limits<std::uint64_t>::max()),
          UnsignedField(value, "vmm_arenas",
                        std::numeric_limits<std::uint64_t>::max())};
}

ProfileKernel ParseKernel(const JsonValue& value, std::uint32_t physical_sm) {
  RequireKeys(value, {"block_threads", "demand_fraction", "demand_sm",
                      "duration_p50_us", "duration_p95_us", "grid_blocks",
                      "kernel_id", "max_active_blocks_per_sm", "ordinal",
                      "source", "symbol", "tau_p50_us", "tau_p95_us"});
  ProfileKernel result;
  result.ordinal = U32Field(value, "ordinal");
  result.kernel_id = U32Field(value, "kernel_id");
  result.symbol = StringField(value, "symbol");
  result.grid_blocks = UnsignedField(value, "grid_blocks",
                                     std::numeric_limits<std::uint64_t>::max());
  result.block_threads = UnsignedField(value, "block_threads",
                                       std::numeric_limits<std::uint64_t>::max());
  result.max_active_blocks_per_sm = U32Field(value, "max_active_blocks_per_sm");
  result.demand_sm = U32Field(value, "demand_sm");
  result.demand_fraction = NumberField(value, "demand_fraction");
  result.source = StringField(value, "source");
  result.duration_p50_us = NumberField(value, "duration_p50_us");
  result.duration_p95_us = NumberField(value, "duration_p95_us");
  result.tau_p50_us = NumberField(value, "tau_p50_us");
  result.tau_p95_us = NumberField(value, "tau_p95_us");
  if (result.grid_blocks == 0 || result.block_threads == 0 ||
      result.max_active_blocks_per_sm == 0 || result.demand_sm == 0 ||
      result.demand_sm > physical_sm ||
      result.source != "cuda_grid_block_upper_bound") {
    throw ProfileError("invalid kernel occupancy identity");
  }
  const double expected_fraction =
      static_cast<double>(result.demand_sm) / static_cast<double>(physical_sm);
  if (!std::isfinite(result.demand_fraction) ||
      result.demand_fraction <= 0.0 || result.demand_fraction > 1.0 ||
      std::abs(result.demand_fraction - expected_fraction) > 0.500001e-6) {
    throw ProfileError("kernel demand_fraction is inconsistent with demand_sm");
  }
  const std::uint64_t expected_demand =
      std::min<std::uint64_t>(result.grid_blocks, physical_sm);
  if (expected_demand != result.demand_sm) {
    throw ProfileError(
        "kernel demand_sm is inconsistent with maximum active SM bound");
  }
  RequireFiniteNonnegative(result.duration_p50_us, "duration_p50_us");
  RequireFiniteNonnegative(result.duration_p95_us, "duration_p95_us");
  RequireFiniteNonnegative(result.tau_p50_us, "tau_p50_us");
  RequireFiniteNonnegative(result.tau_p95_us, "tau_p95_us");
  if (result.duration_p95_us < result.duration_p50_us ||
      result.tau_p95_us < result.tau_p50_us) {
    throw ProfileError("kernel p95 must not be below p50");
  }
  return result;
}

ProfileContext ParseContext(const JsonValue& value, std::uint32_t physical_sm,
                            std::uint32_t repeats) {
  RequireKeys(value, {"actual_sm", "correctness", "full_request_p50_us",
                      "full_request_p95_us", "full_request_samples_us",
                      "kernels", "repeats", "requested_sm", "restricted",
                      "slot_id"});
  ProfileContext result;
  result.slot_id = U32Field(value, "slot_id");
  result.restricted = BoolField(value, "restricted");
  result.requested_sm = U32Field(value, "requested_sm");
  result.actual_sm = U32Field(value, "actual_sm");
  result.repeats = U32Field(value, "repeats");
  result.correctness = BoolField(value, "correctness");
  result.full_request_p50_us = NumberField(value, "full_request_p50_us");
  result.full_request_p95_us = NumberField(value, "full_request_p95_us");
  const JsonValue& samples = Field(value, "full_request_samples_us");
  if (!samples.IsArray() || samples.ArrayValue().size() != repeats) {
    throw ProfileError("full request sample count does not match repeats");
  }
  result.full_request_samples_us.reserve(samples.ArrayValue().size());
  for (const JsonValue& sample : samples.ArrayValue()) {
    if (!sample.IsNumber()) throw ProfileError("full request sample is not numeric");
    RequireFiniteNonnegative(sample.Number(), "full_request_sample");
    result.full_request_samples_us.push_back(sample.Number());
  }
  const JsonValue& kernels = Field(value, "kernels");
  if (!kernels.IsArray() || kernels.ArrayValue().empty()) {
    throw ProfileError("context kernel list is empty");
  }
  result.kernels.reserve(kernels.ArrayValue().size());
  for (const JsonValue& kernel : kernels.ArrayValue()) {
    result.kernels.push_back(ParseKernel(kernel, physical_sm));
  }
  if (result.requested_sm == 0 || result.actual_sm == 0 ||
      result.actual_sm > physical_sm || result.repeats != repeats ||
      !result.correctness || result.full_request_p50_us <= 0.0 ||
      result.full_request_p95_us < result.full_request_p50_us) {
    throw ProfileError("invalid context profile metadata");
  }
  return result;
}

void ValidateCrossContext(const StaticKernelProfile& report,
                          const ProfileIdentity& expected) {
  if (report.contexts.empty()) throw ProfileError("profile has no contexts");
  if (report.contexts.front().restricted ||
      report.contexts.front().actual_sm != report.physical_sm ||
      report.contexts.front().requested_sm != report.physical_sm) {
    throw ProfileError("first profile context must be unrestricted physical SM");
  }
  std::vector<std::uint32_t> actual_sms;
  std::size_t kernel_count = report.contexts.front().kernels.size();
  std::vector<std::uint32_t> kernel_ids;
  kernel_ids.reserve(kernel_count);
  for (std::size_t index = 0; index < report.contexts.size(); ++index) {
    const ProfileContext& context = report.contexts[index];
    if (context.slot_id != index || context.repeats != report.repeats ||
        context.requested_sm == 0 || context.requested_sm > report.physical_sm ||
        (index != 0 && !context.restricted) ||
        (index != 0 && context.actual_sm == report.physical_sm) ||
        std::find(actual_sms.begin(), actual_sms.end(), context.actual_sm) !=
            actual_sms.end()) {
      throw ProfileError("profile context slots or actual SM values are invalid");
    }
    actual_sms.push_back(context.actual_sm);
    if (context.kernels.size() != kernel_count) {
      throw ProfileError("profile context kernel counts differ");
    }
    double prior_tau_p50 = 0.0;
    double prior_tau_p95 = 0.0;
    for (std::size_t kernel_index = 0; kernel_index < kernel_count;
         ++kernel_index) {
      const ProfileKernel& kernel = context.kernels[kernel_index];
      if (kernel.ordinal != kernel_index ||
          kernel.tau_p50_us < prior_tau_p50 ||
          kernel.tau_p95_us < prior_tau_p95) {
        throw ProfileError("kernel identity or tau sequence is invalid");
      }
      if (index == 0) {
        if (std::find(kernel_ids.begin(), kernel_ids.end(), kernel.kernel_id) !=
            kernel_ids.end()) {
          throw ProfileError("profile kernel IDs are not unique");
        }
        kernel_ids.push_back(kernel.kernel_id);
      } else if (kernel.kernel_id != kernel_ids[kernel_index]) {
        throw ProfileError("kernel IDs differ across contexts");
      }
      prior_tau_p50 = kernel.tau_p50_us;
      prior_tau_p95 = kernel.tau_p95_us;
      if (index != 0) {
        const ProfileKernel& reference = report.contexts.front().kernels[kernel_index];
        if (kernel.symbol != reference.symbol ||
            kernel.grid_blocks != reference.grid_blocks ||
            kernel.block_threads != reference.block_threads ||
            kernel.max_active_blocks_per_sm != reference.max_active_blocks_per_sm ||
            kernel.demand_sm != reference.demand_sm ||
            kernel.demand_fraction != reference.demand_fraction ||
            kernel.source != reference.source) {
          throw ProfileError("kernel identity differs across contexts");
        }
      }
    }
  }
  if (expected.model_id != report.model_id ||
      expected.manifest_sha256 != report.manifest_sha256 ||
      expected.plan_sha256 != report.plan_sha256 ||
      expected.physical_sm != report.physical_sm) {
    throw ProfileError("profile identity does not match artifact");
  }
  if (expected.kernels.empty() || expected.kernels.size() != kernel_count) {
    throw ProfileError("profile kernel count does not match artifact");
  }
  for (std::size_t index = 0; index < kernel_count; ++index) {
    const auto& expected_kernel = expected.kernels[index];
    const auto& actual_kernel = report.contexts.front().kernels[index];
    if (expected_kernel.ordinal != actual_kernel.ordinal ||
        expected_kernel.kernel_id != actual_kernel.kernel_id ||
        expected_kernel.symbol != actual_kernel.symbol) {
      throw ProfileError("profile kernel identity does not match artifact");
    }
  }
}

}  // namespace

StaticKernelProfile LoadStaticKernelProfile(
    const std::filesystem::path& path, const ProfileIdentity& expected) {
  std::error_code size_error;
  const std::uintmax_t file_size = std::filesystem::file_size(path, size_error);
  constexpr std::uintmax_t kMaxProfileBytes = 64ULL * 1024ULL * 1024ULL;
  if (size_error || file_size == 0 || file_size > kMaxProfileBytes) {
    throw ProfileError("profile file is missing, empty, or too large");
  }
  std::ifstream input(path, std::ios::binary);
  if (!input) throw ProfileError("cannot open profile: " + path.string());
  std::ostringstream buffer;
  buffer << input.rdbuf();
  const std::string bytes = buffer.str();
  if (bytes.empty()) throw ProfileError("profile is empty");
  JsonParser parser(bytes);
  const JsonValue root = parser.Parse();
  RequireKeys(root, {"contexts", "correctness", "creation_counters",
                     "device_ordinal", "manifest_sha256", "model_id",
                     "physical_sm", "plan_sha256", "repeats",
                     "schema_version", "warmups"});
  StaticKernelProfile report;
  report.schema_version = U32Field(root, "schema_version");
  report.model_id = StringField(root, "model_id");
  report.manifest_sha256 = StringField(root, "manifest_sha256");
  report.plan_sha256 = StringField(root, "plan_sha256");
  report.device_ordinal = static_cast<int>(
      UnsignedField(root, "device_ordinal", std::numeric_limits<int>::max()));
  report.physical_sm = U32Field(root, "physical_sm");
  report.warmups = U32Field(root, "warmups");
  report.repeats = U32Field(root, "repeats");
  report.correctness = BoolField(root, "correctness");
  if (report.schema_version != 2 || report.model_id.empty() ||
      !IsSha256(report.manifest_sha256) || !IsSha256(report.plan_sha256) ||
      report.device_ordinal < 0 || report.physical_sm == 0 || report.warmups == 0 ||
      report.repeats < 2 || !report.correctness) {
    throw ProfileError("invalid profile metadata");
  }
  const JsonValue& counters = Field(root, "creation_counters");
  RequireKeys(counters, {"deployment", "measurement"});
  report.deployment_creations = ParseCounters(Field(counters, "deployment"));
  report.measurement_creations = ParseCounters(Field(counters, "measurement"));
  if (report.measurement_creations.contexts != 0 ||
      report.measurement_creations.events != 0 ||
      report.measurement_creations.function_registrations != 0 ||
      report.measurement_creations.modules != 0 ||
      report.measurement_creations.streams != 0 ||
      report.measurement_creations.vmm_arenas != 0) {
    throw ProfileError("profile records measurement-time resource creation");
  }
  const JsonValue& contexts = Field(root, "contexts");
  if (!contexts.IsArray() || contexts.ArrayValue().empty()) {
    throw ProfileError("profile contexts are empty");
  }
  report.contexts.reserve(contexts.ArrayValue().size());
  for (const JsonValue& context : contexts.ArrayValue()) {
    report.contexts.push_back(ParseContext(context, report.physical_sm,
                                           report.repeats));
  }
  ValidateCrossContext(report, expected);
  return report;
}

}  // namespace costm::native
