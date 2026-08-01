#include "artifact_loader.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <cmath>
#include <set>
#include <sstream>
#include <string_view>
#include <type_traits>
#include <utility>

namespace costm::native {
namespace {

constexpr std::uint64_t kMaxManifestBytes = 16ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kMaxArtifactPayloadBytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;
constexpr std::size_t kMaxJsonDepth = 128;
constexpr std::size_t kMaxJsonNodes = 1000000;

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

std::uint32_t RotateRight(std::uint32_t value, unsigned count) {
  return (value >> count) | (value << (32U - count));
}

void Sha256Block(const std::uint8_t* block,
                 std::array<std::uint32_t, 8>* state) {
  std::array<std::uint32_t, 64> words{};
  for (std::size_t index = 0; index < 16; ++index) {
    const std::size_t offset = index * 4;
    words[index] = (static_cast<std::uint32_t>(block[offset]) << 24U) |
                   (static_cast<std::uint32_t>(block[offset + 1]) << 16U) |
                   (static_cast<std::uint32_t>(block[offset + 2]) << 8U) |
                   static_cast<std::uint32_t>(block[offset + 3]);
  }
  for (std::size_t index = 16; index < words.size(); ++index) {
    const std::uint32_t left = words[index - 15];
    const std::uint32_t right = words[index - 2];
    const std::uint32_t sigma0 =
        RotateRight(left, 7) ^ RotateRight(left, 18) ^ (left >> 3U);
    const std::uint32_t sigma1 =
        RotateRight(right, 17) ^ RotateRight(right, 19) ^ (right >> 10U);
    words[index] = words[index - 16] + sigma0 + words[index - 7] + sigma1;
  }

  std::uint32_t a = (*state)[0];
  std::uint32_t b = (*state)[1];
  std::uint32_t c = (*state)[2];
  std::uint32_t d = (*state)[3];
  std::uint32_t e = (*state)[4];
  std::uint32_t f = (*state)[5];
  std::uint32_t g = (*state)[6];
  std::uint32_t h = (*state)[7];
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

std::string Sha256Hex(const std::vector<std::uint8_t>& bytes) {
  std::array<std::uint32_t, 8> state = {
      0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
      0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};
  std::size_t offset = 0;
  while (bytes.size() - offset >= 64) {
    Sha256Block(bytes.data() + offset, &state);
    offset += 64;
  }
  std::array<std::uint8_t, 128> tail{};
  const std::size_t remaining = bytes.size() - offset;
  if (remaining != 0) {
    std::memcpy(tail.data(), bytes.data() + offset, remaining);
  }
  tail[remaining] = 0x80U;
  const std::size_t padded = remaining < 56 ? 64 : 128;
  const std::uint64_t bits = static_cast<std::uint64_t>(bytes.size()) * 8U;
  for (std::size_t index = 0; index < 8; ++index) {
    tail[padded - 1 - index] =
        static_cast<std::uint8_t>(bits >> (index * 8U));
  }
  Sha256Block(tail.data(), &state);
  if (padded == 128) {
    Sha256Block(tail.data() + 64, &state);
  }
  std::ostringstream output;
  output << std::hex << std::setfill('0');
  for (std::uint32_t word : state) {
    output << std::setw(8) << word;
  }
  return output.str();
}

bool IsLowerHexDigest(const std::string& digest) {
  if (digest.size() != 64) return false;
  for (char value : digest) {
    if (!((value >= '0' && value <= '9') || (value >= 'a' && value <= 'f'))) {
      return false;
    }
  }
  return true;
}

bool IsValidUtf8(const std::string& text);

struct JsonValue {
  enum class Kind { kNull, kBoolean, kNumber, kString, kArray, kObject };

  Kind kind = Kind::kNull;
  bool boolean = false;
  std::string text;
  std::vector<JsonValue> array;
  std::vector<std::pair<std::string, JsonValue>> object;
};

void AppendUtf8(std::uint32_t codepoint, std::string* output) {
  if (codepoint <= 0x7fU) {
    output->push_back(static_cast<char>(codepoint));
  } else if (codepoint <= 0x7ffU) {
    output->push_back(static_cast<char>(0xc0U | (codepoint >> 6U)));
    output->push_back(static_cast<char>(0x80U | (codepoint & 0x3fU)));
  } else if (codepoint <= 0xffffU) {
    output->push_back(static_cast<char>(0xe0U | (codepoint >> 12U)));
    output->push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3fU)));
    output->push_back(static_cast<char>(0x80U | (codepoint & 0x3fU)));
  } else {
    output->push_back(static_cast<char>(0xf0U | (codepoint >> 18U)));
    output->push_back(static_cast<char>(0x80U | ((codepoint >> 12U) & 0x3fU)));
    output->push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3fU)));
    output->push_back(static_cast<char>(0x80U | (codepoint & 0x3fU)));
  }
}

class JsonParser {
 public:
  explicit JsonParser(std::string_view input) : input_(input) {}

  JsonValue Parse() {
    JsonValue result = ParseValue(0);
    SkipWhitespace();
    if (position_ != input_.size()) Fail("trailing bytes");
    return result;
  }

 private:
  [[noreturn]] void Fail(const std::string& detail) const {
    throw ArtifactError("manifest JSON " + detail + " at byte " +
                        std::to_string(position_));
  }

  void SkipWhitespace() {
    while (position_ < input_.size()) {
      const char value = input_[position_];
      if (value != ' ' && value != '\n' && value != '\r' && value != '\t') break;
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

  void Require(char expected) {
    if (!Consume(expected)) Fail(std::string("expected '") + expected + "'");
  }

  bool ConsumeLiteral(std::string_view literal) {
    if (input_.substr(position_, literal.size()) != literal) return false;
    position_ += literal.size();
    return true;
  }

  std::uint32_t ParseHex4() {
    if (input_.size() - position_ < 4) Fail("has a truncated Unicode escape");
    std::uint32_t result = 0;
    for (unsigned index = 0; index < 4; ++index) {
      const char value = input_[position_++];
      result <<= 4U;
      if (value >= '0' && value <= '9') {
        result |= static_cast<std::uint32_t>(value - '0');
      } else if (value >= 'a' && value <= 'f') {
        result |= static_cast<std::uint32_t>(value - 'a' + 10);
      } else if (value >= 'A' && value <= 'F') {
        result |= static_cast<std::uint32_t>(value - 'A' + 10);
      } else {
        Fail("has a non-hexadecimal Unicode escape");
      }
    }
    return result;
  }

  std::string ParseString() {
    Require('"');
    std::string output;
    while (position_ < input_.size()) {
      const unsigned char value =
          static_cast<unsigned char>(input_[position_++]);
      if (value == '"') {
        if (!IsValidUtf8(output)) Fail("string is not valid UTF-8");
        return output;
      }
      if (value < 0x20U) Fail("string contains an unescaped control byte");
      if (value != '\\') {
        output.push_back(static_cast<char>(value));
        continue;
      }
      if (position_ == input_.size()) Fail("has a truncated string escape");
      const char escaped = input_[position_++];
      switch (escaped) {
        case '"': output.push_back('"'); break;
        case '\\': output.push_back('\\'); break;
        case '/': output.push_back('/'); break;
        case 'b': output.push_back('\b'); break;
        case 'f': output.push_back('\f'); break;
        case 'n': output.push_back('\n'); break;
        case 'r': output.push_back('\r'); break;
        case 't': output.push_back('\t'); break;
        case 'u': {
          std::uint32_t codepoint = ParseHex4();
          if (codepoint >= 0xd800U && codepoint <= 0xdbffU) {
            if (!Consume('\\') || !Consume('u')) {
              Fail("high surrogate is not followed by a low surrogate");
            }
            const std::uint32_t low = ParseHex4();
            if (low < 0xdc00U || low > 0xdfffU) {
              Fail("high surrogate is not followed by a low surrogate");
            }
            codepoint = 0x10000U + ((codepoint - 0xd800U) << 10U) +
                        (low - 0xdc00U);
          } else if (codepoint >= 0xdc00U && codepoint <= 0xdfffU) {
            Fail("string contains an unpaired low surrogate");
          }
          AppendUtf8(codepoint, &output);
          break;
        }
        default: Fail("contains an unknown string escape");
      }
    }
    Fail("string is unterminated");
  }

  std::string ParseNumber() {
    const std::size_t begin = position_;
    Consume('-');
    if (Consume('0')) {
      if (position_ < input_.size() && input_[position_] >= '0' &&
          input_[position_] <= '9') {
        Fail("number has a leading zero");
      }
    } else {
      if (position_ == input_.size() || input_[position_] < '1' ||
          input_[position_] > '9') {
        Fail("number has no integer part");
      }
      while (position_ < input_.size() && input_[position_] >= '0' &&
             input_[position_] <= '9') {
        ++position_;
      }
    }
    if (Consume('.')) {
      const std::size_t fraction = position_;
      while (position_ < input_.size() && input_[position_] >= '0' &&
             input_[position_] <= '9') {
        ++position_;
      }
      if (fraction == position_) Fail("number has an empty fraction");
    }
    if (position_ < input_.size() &&
        (input_[position_] == 'e' || input_[position_] == 'E')) {
      ++position_;
      if (position_ < input_.size() &&
          (input_[position_] == '+' || input_[position_] == '-')) {
        ++position_;
      }
      const std::size_t exponent = position_;
      while (position_ < input_.size() && input_[position_] >= '0' &&
             input_[position_] <= '9') {
        ++position_;
      }
      if (exponent == position_) Fail("number has an empty exponent");
    }
    return std::string(input_.substr(begin, position_ - begin));
  }

  JsonValue ParseValue(std::size_t depth) {
    if (depth > kMaxJsonDepth) Fail("nesting exceeds the depth limit");
    if (++nodes_ > kMaxJsonNodes) Fail("node count exceeds the safety limit");
    SkipWhitespace();
    if (position_ == input_.size()) Fail("value is truncated");
    JsonValue result;
    const char first = input_[position_];
    if (first == 'n') {
      if (!ConsumeLiteral("null")) Fail("has an invalid literal");
    } else if (first == 't') {
      if (!ConsumeLiteral("true")) Fail("has an invalid literal");
      result.kind = JsonValue::Kind::kBoolean;
      result.boolean = true;
    } else if (first == 'f') {
      if (!ConsumeLiteral("false")) Fail("has an invalid literal");
      result.kind = JsonValue::Kind::kBoolean;
    } else if (first == '"') {
      result.kind = JsonValue::Kind::kString;
      result.text = ParseString();
    } else if (first == '[') {
      result.kind = JsonValue::Kind::kArray;
      ++position_;
      SkipWhitespace();
      if (Consume(']')) return result;
      while (true) {
        result.array.push_back(ParseValue(depth + 1));
        SkipWhitespace();
        if (Consume(']')) break;
        Require(',');
      }
    } else if (first == '{') {
      result.kind = JsonValue::Kind::kObject;
      ++position_;
      SkipWhitespace();
      if (Consume('}')) return result;
      std::set<std::string> keys;
      while (true) {
        SkipWhitespace();
        if (position_ == input_.size() || input_[position_] != '"') {
          Fail("object key is not a string");
        }
        std::string key = ParseString();
        if (!keys.insert(key).second) Fail("contains a duplicate object key");
        SkipWhitespace();
        Require(':');
        result.object.emplace_back(std::move(key), ParseValue(depth + 1));
        SkipWhitespace();
        if (Consume('}')) break;
        Require(',');
      }
    } else if (first == '-' || (first >= '0' && first <= '9')) {
      result.kind = JsonValue::Kind::kNumber;
      result.text = ParseNumber();
    } else {
      Fail("has an unexpected token");
    }
    return result;
  }

  std::string_view input_;
  std::size_t position_ = 0;
  std::size_t nodes_ = 0;
};

std::string CanonicalNumber(const std::string& token) {
  if (token.find_first_of(".eE") == std::string::npos) {
    if (token == "-0") return "0";
    return token;
  }
  double value = 0.0;
  const auto [end, error] =
      std::from_chars(token.data(), token.data() + token.size(), value,
                      std::chars_format::general);
  if (error != std::errc{} || end != token.data() + token.size() ||
      !std::isfinite(value)) {
    throw ArtifactError("manifest JSON number is outside finite double range");
  }
  if (token.find('E') != std::string::npos) return {};
  const std::size_t exponent = token.find('e');
  const std::size_t mantissa_end =
      exponent == std::string::npos ? token.size() : exponent;
  const std::size_t decimal = token.find('.');
  if (decimal != std::string::npos && decimal < mantissa_end) {
    const std::string_view fraction(token.data() + decimal + 1,
                                    mantissa_end - decimal - 1);
    if (fraction.empty() ||
        (fraction.back() == '0' && fraction != "0")) {
      return {};
    }
  }
  if (exponent != std::string::npos) {
    if (decimal != std::string::npos && token[mantissa_end - 1] == '0') return {};
    if (exponent + 3 >= token.size() ||
        (token[exponent + 1] != '+' && token[exponent + 1] != '-')) {
      return {};
    }
    const std::string_view digits(token.data() + exponent + 2,
                                  token.size() - exponent - 2);
    if (digits.size() < 2 ||
        (digits.size() > 2 && digits.front() == '0')) {
      return {};
    }
  }
  return token;
}

void AppendHex4(std::uint32_t value, std::string* output) {
  constexpr char kHex[] = "0123456789abcdef";
  output->append("\\u");
  for (int shift = 12; shift >= 0; shift -= 4) {
    output->push_back(kHex[(value >> static_cast<unsigned>(shift)) & 0xfU]);
  }
}

std::uint32_t NextCodepoint(const std::string& text, std::size_t* index) {
  const auto* data = reinterpret_cast<const unsigned char*>(text.data());
  const unsigned char first = data[(*index)++];
  if (first <= 0x7fU) return first;
  unsigned remaining = 0;
  std::uint32_t codepoint = 0;
  if (first <= 0xdfU) {
    remaining = 1;
    codepoint = first & 0x1fU;
  } else if (first <= 0xefU) {
    remaining = 2;
    codepoint = first & 0x0fU;
  } else {
    remaining = 3;
    codepoint = first & 0x07U;
  }
  for (unsigned count = 0; count < remaining; ++count) {
    codepoint = (codepoint << 6U) | (data[(*index)++] & 0x3fU);
  }
  return codepoint;
}

void AppendCanonicalString(const std::string& value, std::string* output) {
  output->push_back('"');
  std::size_t index = 0;
  while (index < value.size()) {
    const std::uint32_t codepoint = NextCodepoint(value, &index);
    switch (codepoint) {
      case '"': output->append("\\\""); break;
      case '\\': output->append("\\\\"); break;
      case '\b': output->append("\\b"); break;
      case '\f': output->append("\\f"); break;
      case '\n': output->append("\\n"); break;
      case '\r': output->append("\\r"); break;
      case '\t': output->append("\\t"); break;
      default:
        if (codepoint < 0x20U || codepoint == 0x7fU || codepoint > 0x7fU) {
          if (codepoint <= 0xffffU) {
            AppendHex4(codepoint, output);
          } else {
            const std::uint32_t scalar = codepoint - 0x10000U;
            AppendHex4(0xd800U + (scalar >> 10U), output);
            AppendHex4(0xdc00U + (scalar & 0x3ffU), output);
          }
        } else {
          output->push_back(static_cast<char>(codepoint));
        }
    }
  }
  output->push_back('"');
}

void AppendCanonicalJson(const JsonValue& value, std::size_t indent,
                         std::string* output) {
  switch (value.kind) {
    case JsonValue::Kind::kNull: output->append("null"); return;
    case JsonValue::Kind::kBoolean:
      output->append(value.boolean ? "true" : "false");
      return;
    case JsonValue::Kind::kNumber: {
      const std::string canonical = CanonicalNumber(value.text);
      if (canonical.empty()) {
        throw ArtifactError("manifest JSON number is not canonical");
      }
      output->append(canonical);
      return;
    }
    case JsonValue::Kind::kString:
      AppendCanonicalString(value.text, output);
      return;
    case JsonValue::Kind::kArray:
      if (value.array.empty()) {
        output->append("[]");
        return;
      }
      output->append("[\n");
      for (std::size_t index = 0; index < value.array.size(); ++index) {
        output->append(indent + 2, ' ');
        AppendCanonicalJson(value.array[index], indent + 2, output);
        output->append(index + 1 == value.array.size() ? "\n" : ",\n");
      }
      output->append(indent, ' ');
      output->push_back(']');
      return;
    case JsonValue::Kind::kObject: {
      if (value.object.empty()) {
        output->append("{}");
        return;
      }
      std::vector<const std::pair<std::string, JsonValue>*> members;
      members.reserve(value.object.size());
      for (const auto& member : value.object) members.push_back(&member);
      std::sort(members.begin(), members.end(), [](const auto* left, const auto* right) {
        return left->first < right->first;
      });
      output->append("{\n");
      for (std::size_t index = 0; index < members.size(); ++index) {
        output->append(indent + 2, ' ');
        AppendCanonicalString(members[index]->first, output);
        output->append(": ");
        AppendCanonicalJson(members[index]->second, indent + 2, output);
        output->append(index + 1 == members.size() ? "\n" : ",\n");
      }
      output->append(indent, ' ');
      output->push_back('}');
      return;
    }
  }
}

const JsonValue& RequireKind(const JsonValue& value, JsonValue::Kind kind,
                             const std::string& label) {
  if (value.kind != kind) throw ArtifactError(label + " has the wrong JSON type");
  return value;
}

const JsonValue& RequireMember(const JsonValue& object, const std::string& key,
                               const std::string& label) {
  RequireKind(object, JsonValue::Kind::kObject, label);
  for (const auto& [candidate, value] : object.object) {
    if (candidate == key) return value;
  }
  throw ArtifactError(label + " is missing member " + key);
}

std::uint64_t RequireUnsigned(const JsonValue& value, const std::string& label) {
  RequireKind(value, JsonValue::Kind::kNumber, label);
  if (value.text.empty() || value.text.front() == '-' ||
      value.text.find_first_of(".eE") != std::string::npos) {
    throw ArtifactError(label + " must be an unsigned integer");
  }
  std::uint64_t result = 0;
  const auto [end, error] =
      std::from_chars(value.text.data(), value.text.data() + value.text.size(), result);
  if (error != std::errc{} || end != value.text.data() + value.text.size()) {
    throw ArtifactError(label + " is outside uint64 range");
  }
  return result;
}

std::string RequireString(const JsonValue& value, const std::string& label) {
  RequireKind(value, JsonValue::Kind::kString, label);
  return value.text;
}

double RequireFiniteNumber(const JsonValue& value, const std::string& label) {
  RequireKind(value, JsonValue::Kind::kNumber, label);
  char* end = nullptr;
  const double result = std::strtod(value.text.c_str(), &end);
  if (end != value.text.c_str() + value.text.size() || !std::isfinite(result) ||
      result < 0.0) {
    throw ArtifactError(label + " must be a finite nonnegative number");
  }
  return result;
}

bool CheckedAdd(std::uint64_t left, std::uint64_t right,
                std::uint64_t* result) {
  if (left > std::numeric_limits<std::uint64_t>::max() - right) return false;
  *result = left + right;
  return true;
}

bool CheckedMultiply(std::uint64_t left, std::uint64_t right,
                     std::uint64_t* result) {
  if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
    return false;
  }
  *result = left * right;
  return true;
}

template <typename Record>
std::vector<Record> CopyRecords(const std::vector<std::uint8_t>& bytes,
                                std::uint64_t* offset, std::uint32_t count) {
  static_assert(std::is_trivially_copyable_v<Record>);
  std::uint64_t record_bytes = 0;
  std::uint64_t end = 0;
  if (!CheckedMultiply(sizeof(Record), count, &record_bytes) ||
      !CheckedAdd(*offset, record_bytes, &end) || end > bytes.size()) {
    throw ArtifactError("plan record span is outside the file");
  }
  std::vector<Record> records(count);
  if (record_bytes != 0) {
    std::memcpy(records.data(), bytes.data() + *offset,
                static_cast<std::size_t>(record_bytes));
  }
  *offset = end;
  return records;
}

bool IsPowerOfTwo(std::uint64_t value) {
  return value != 0 && (value & (value - 1)) == 0;
}

bool IsValidUtf8(const std::string& text) {
  const auto* data = reinterpret_cast<const unsigned char*>(text.data());
  std::size_t index = 0;
  while (index < text.size()) {
    const unsigned char first = data[index++];
    if (first <= 0x7fU) continue;
    unsigned remaining = 0;
    std::uint32_t codepoint = 0;
    if (first >= 0xc2U && first <= 0xdfU) {
      remaining = 1;
      codepoint = first & 0x1fU;
    } else if (first >= 0xe0U && first <= 0xefU) {
      remaining = 2;
      codepoint = first & 0x0fU;
    } else if (first >= 0xf0U && first <= 0xf4U) {
      remaining = 3;
      codepoint = first & 0x07U;
    } else {
      return false;
    }
    if (remaining > text.size() - index) return false;
    for (unsigned position = 0; position < remaining; ++position) {
      const unsigned char next = data[index++];
      if ((next & 0xc0U) != 0x80U) return false;
      codepoint = (codepoint << 6U) | (next & 0x3fU);
    }
    if ((remaining == 1 && codepoint < 0x80U) ||
        (remaining == 2 && codepoint < 0x800U) ||
        (remaining == 3 && codepoint < 0x10000U) ||
        (codepoint >= 0xd800U && codepoint <= 0xdfffU) ||
        codepoint > 0x10ffffU) {
      return false;
    }
  }
  return true;
}

std::vector<std::uint8_t> ReadRegularFile(const std::filesystem::path& path,
                                          std::uint64_t byte_limit,
                                          const std::string& label) {
  std::error_code error;
  const std::filesystem::file_status status = std::filesystem::symlink_status(path, error);
  if (error || std::filesystem::is_symlink(status) ||
      !std::filesystem::is_regular_file(status)) {
    throw ArtifactError(label + " is not a regular non-symlink file");
  }
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) throw ArtifactError("could not open " + label);
  const std::streamoff end = input.tellg();
  if (end < 0 || static_cast<std::uint64_t>(end) > byte_limit ||
      static_cast<std::uint64_t>(end) >
          static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max()) ||
      static_cast<std::uint64_t>(end) >
          static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max())) {
    throw ArtifactError(label + " exceeds its byte limit");
  }
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(end));
  input.seekg(0);
  if (!bytes.empty()) {
    input.read(reinterpret_cast<char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
  }
  if (!input || input.peek() != std::char_traits<char>::eof()) {
    throw ArtifactError("could not read a stable complete " + label);
  }
  return bytes;
}

void RequireExactMembers(const JsonValue& object,
                         const std::set<std::string>& expected,
                         const std::string& label) {
  RequireKind(object, JsonValue::Kind::kObject, label);
  std::set<std::string> actual;
  for (const auto& member : object.object) actual.insert(member.first);
  if (actual != expected) throw ArtifactError(label + " has unexpected members");
}

struct ManifestFileRecord {
  std::uint64_t bytes = 0;
  std::string sha256;
};

std::map<std::string, ManifestFileRecord> ParseFileRecords(
    const JsonValue& document) {
  static const std::set<std::string> kExpected = {
      "constants.bin", "modules/module-000.cubin", "plan.bin",
      "reference/input.bin", "reference/output.bin"};
  const JsonValue& files = RequireMember(document, "files", "manifest");
  RequireKind(files, JsonValue::Kind::kObject, "manifest files");
  std::set<std::string> actual;
  std::map<std::string, ManifestFileRecord> result;
  for (const auto& [path, raw_record] : files.object) {
    actual.insert(path);
    RequireExactMembers(raw_record, {"bytes", "sha256"},
                        "manifest file record " + path);
    ManifestFileRecord record;
    record.bytes = RequireUnsigned(
        RequireMember(raw_record, "bytes", "manifest file record " + path),
        path + " bytes");
    record.sha256 = RequireString(
        RequireMember(raw_record, "sha256", "manifest file record " + path),
        path + " SHA-256");
    if (record.bytes == 0 || record.bytes > kMaxArtifactPayloadBytes) {
      throw ArtifactError(path + " has an invalid manifest byte count");
    }
    if (!IsLowerHexDigest(record.sha256)) {
      throw ArtifactError(path + " has an invalid manifest SHA-256");
    }
    result.emplace(path, std::move(record));
  }
  if (actual != kExpected) {
    throw ArtifactError("manifest files table does not match the artifact contract");
  }
  return result;
}

void ValidateArtifactTree(const std::filesystem::path& root) {
  static const std::set<std::string> kExpectedFiles = {
      "constants.bin", "manifest.json", "modules/module-000.cubin", "plan.bin",
      "reference/input.bin", "reference/output.bin"};
  static const std::set<std::string> kExpectedDirectories = {"modules", "reference"};
  std::error_code error;
  const auto root_status = std::filesystem::symlink_status(root, error);
  if (error || std::filesystem::is_symlink(root_status) ||
      !std::filesystem::is_directory(root_status)) {
    throw ArtifactError("artifact root is not a regular non-symlink directory");
  }
  std::set<std::string> files;
  std::set<std::string> directories;
  for (std::filesystem::recursive_directory_iterator iterator(root, error), end;
       !error && iterator != end; iterator.increment(error)) {
    const auto status = iterator->symlink_status(error);
    if (error) break;
    const std::string relative = iterator->path().lexically_relative(root).generic_string();
    if (std::filesystem::is_symlink(status)) {
      throw ArtifactError(relative + " is a forbidden artifact symlink");
    }
    if (std::filesystem::is_directory(status)) {
      directories.insert(relative);
    } else if (std::filesystem::is_regular_file(status)) {
      files.insert(relative);
    } else {
      throw ArtifactError(relative + " has a forbidden artifact file type");
    }
  }
  if (error) throw ArtifactError("could not enumerate artifact tree: " + error.message());
  if (files != kExpectedFiles || directories != kExpectedDirectories) {
    throw ArtifactError("artifact tree does not match the canonical file contract");
  }
}

std::uint64_t UniqueArenaBytes(const ArtifactPlan& plan, ArenaKind kind,
                               const std::string& label) {
  const ArenaRecord* found = nullptr;
  for (const ArenaRecord& arena : plan.arenas()) {
    if (arena.kind != static_cast<std::uint32_t>(kind)) continue;
    if (found != nullptr) throw ArtifactError("plan has multiple " + label + " arenas");
    found = &arena;
  }
  if (found == nullptr) throw ArtifactError("plan has no " + label + " arena");
  return found->bytes;
}

}  // namespace

ArtifactPlan ArtifactPlan::DecodeVerified(
    const std::vector<std::uint8_t>& bytes,
    const std::string& expected_sha256) {
  if (!IsLowerHexDigest(expected_sha256)) {
    throw ArtifactError("expected plan SHA-256 must be 64 lowercase hex characters");
  }
  const std::string digest = Sha256Hex(bytes);
  if (digest != expected_sha256) throw ArtifactError("plan SHA-256 mismatch");
  if (bytes.size() < sizeof(PlanHeader)) throw ArtifactError("plan header is truncated");

  PlanHeader header{};
  std::memcpy(&header, bytes.data(), sizeof(header));
  if (std::memcmp(header.magic, kPlanMagic, sizeof(kPlanMagic)) != 0) {
    throw ArtifactError("plan magic mismatch");
  }
  if (header.schema_version != kPlanSchemaVersion) {
    throw ArtifactError("plan schema version mismatch");
  }
  if (header.arena_count > kMaxArenaRecords ||
      header.tensor_count > kMaxTensorRecords ||
      header.kernel_count > kMaxKernelRecords ||
      header.argument_count > kMaxArgumentRecords ||
      header.string_bytes > kMaxStringBytes) {
    throw ArtifactError("plan record count exceeds a safety limit");
  }

  std::uint64_t computed_payload = 0;
  for (const auto& [count, size] :
       {std::pair<std::uint64_t, std::uint64_t>{header.arena_count,
                                                sizeof(ArenaRecord)},
        {header.tensor_count, sizeof(TensorRecord)},
        {header.kernel_count, sizeof(KernelRecord)},
        {header.argument_count, sizeof(ArgumentRecord)},
        {header.string_bytes, 1}}) {
    std::uint64_t span = 0;
    if (!CheckedMultiply(count, size, &span) ||
        !CheckedAdd(computed_payload, span, &computed_payload)) {
      throw ArtifactError("plan payload byte count overflows");
    }
  }
  std::uint64_t total_bytes = 0;
  if (computed_payload != header.payload_bytes ||
      !CheckedAdd(sizeof(PlanHeader), computed_payload, &total_bytes) ||
      total_bytes != bytes.size()) {
    throw ArtifactError("plan payload byte count mismatch");
  }

  std::uint64_t offset = sizeof(PlanHeader);
  ArtifactPlan plan;
  plan.arenas_ = CopyRecords<ArenaRecord>(bytes, &offset, header.arena_count);
  plan.tensors_ = CopyRecords<TensorRecord>(bytes, &offset, header.tensor_count);
  std::vector<KernelRecord> kernels =
      CopyRecords<KernelRecord>(bytes, &offset, header.kernel_count);
  plan.arguments_ =
      CopyRecords<ArgumentRecord>(bytes, &offset, header.argument_count);
  const std::uint64_t strings_offset = offset;

  for (std::size_t index = 0; index < plan.arenas_.size(); ++index) {
    const ArenaRecord& arena = plan.arenas_[index];
    if (arena.id != index || arena.kind > static_cast<std::uint32_t>(ArenaKind::kControl) ||
        arena.bytes == 0 || !IsPowerOfTwo(arena.alignment)) {
      throw ArtifactError("invalid arena record at index " + std::to_string(index));
    }
  }
  for (std::size_t index = 0; index < plan.tensors_.size(); ++index) {
    const TensorRecord& tensor = plan.tensors_[index];
    if (tensor.id != index || tensor.arena_id >= plan.arenas_.size() ||
        tensor.bytes == 0 || tensor.offset > plan.arenas_[tensor.arena_id].bytes ||
        tensor.bytes > plan.arenas_[tensor.arena_id].bytes - tensor.offset) {
      throw ArtifactError("invalid tensor record at index " + std::to_string(index));
    }
  }

  std::uint64_t next_argument = 0;
  std::uint64_t next_string = 0;
  std::map<std::string, std::pair<std::uint32_t, std::uint32_t>> known_symbols;
  plan.kernels_.reserve(kernels.size());
  for (std::size_t index = 0; index < kernels.size(); ++index) {
    const KernelRecord& kernel = kernels[index];
    if (kernel.id != index || kernel.symbol_bytes == 0 ||
        kernel.symbol_offset > header.string_bytes ||
        kernel.symbol_bytes > header.string_bytes - kernel.symbol_offset ||
        kernel.argument_first != next_argument ||
        kernel.argument_first > plan.arguments_.size() ||
        kernel.argument_count > plan.arguments_.size() - kernel.argument_first) {
      throw ArtifactError("invalid kernel record at index " + std::to_string(index));
    }
    for (std::uint32_t dimension : kernel.grid) {
      if (dimension == 0) throw ArtifactError("kernel grid dimension is zero");
    }
    for (std::uint32_t dimension : kernel.block) {
      if (dimension == 0) throw ArtifactError("kernel block dimension is zero");
    }
    const auto* symbol_data = reinterpret_cast<const char*>(
        bytes.data() + strings_offset + kernel.symbol_offset);
    std::string symbol(symbol_data, kernel.symbol_bytes);
    if (symbol.find('\0') != std::string::npos || !IsValidUtf8(symbol)) {
      throw ArtifactError("kernel symbol is not canonical UTF-8");
    }
    const auto found = known_symbols.find(symbol);
    if (found == known_symbols.end()) {
      if (kernel.symbol_offset != next_string) {
        throw ArtifactError("kernel string table is not canonical");
      }
      known_symbols.emplace(
          symbol, std::pair{kernel.symbol_offset, kernel.symbol_bytes});
      next_string += kernel.symbol_bytes;
    } else if (found->second !=
               std::pair{kernel.symbol_offset, kernel.symbol_bytes}) {
      throw ArtifactError("duplicate kernel symbol uses a different string span");
    }
    next_argument += kernel.argument_count;
    plan.kernels_.push_back(LoadedKernel{kernel, std::move(symbol)});
  }
  if (next_argument != plan.arguments_.size() || next_string != header.string_bytes) {
    throw ArtifactError("plan contains uncovered argument or string records");
  }

  constexpr std::array<std::uint8_t, 4> kScalarBytes = {1, 2, 4, 8};
  for (std::size_t index = 0; index < plan.arguments_.size(); ++index) {
    const ArgumentRecord& argument = plan.arguments_[index];
    if (argument.reserved != 0) {
      throw ArtifactError("argument reserved field is nonzero");
    }
    if (argument.kind == static_cast<std::uint8_t>(ArgumentKind::kPointer)) {
      if (argument.value_bytes != 8 || argument.tensor_id >= plan.tensors_.size() ||
          argument.tensor_offset >= plan.tensors_[argument.tensor_id].bytes) {
        throw ArtifactError("invalid pointer argument at index " +
                            std::to_string(index));
      }
      for (std::uint8_t byte : argument.immediate) {
        if (byte != 0) throw ArtifactError("pointer immediate storage is nonzero");
      }
    } else if (argument.kind ==
               static_cast<std::uint8_t>(ArgumentKind::kImmediate)) {
      bool valid_width = false;
      for (std::uint8_t width : kScalarBytes) valid_width |= argument.value_bytes == width;
      if (!valid_width || argument.tensor_id != 0 || argument.tensor_offset != 0) {
        throw ArtifactError("invalid immediate argument at index " +
                            std::to_string(index));
      }
      for (std::size_t byte = argument.value_bytes; byte < sizeof(argument.immediate);
           ++byte) {
        if (argument.immediate[byte] != 0) {
          throw ArtifactError("immediate argument padding is nonzero");
        }
      }
    } else {
      throw ArtifactError("unknown argument kind at index " + std::to_string(index));
    }
  }
  plan.sha256_ = digest;
  return plan;
}

VerifiedArtifact LoadVerifiedArtifact(const std::filesystem::path& root) {
  ValidateArtifactTree(root);
  const std::vector<std::uint8_t> manifest_bytes =
      ReadRegularFile(root / "manifest.json", kMaxManifestBytes, "manifest.json");
  if (manifest_bytes.empty()) throw ArtifactError("manifest.json is empty");
  const std::string manifest_text(manifest_bytes.begin(), manifest_bytes.end());
  JsonValue document = JsonParser(manifest_text).Parse();
  RequireKind(document, JsonValue::Kind::kObject, "manifest");
  std::string canonical;
  AppendCanonicalJson(document, 0, &canonical);
  canonical.push_back('\n');
  if (canonical != manifest_text) {
    throw ArtifactError("manifest JSON is not canonical");
  }
  if (RequireUnsigned(RequireMember(document, "schema_version", "manifest"),
                      "manifest schema_version") != 1) {
    throw ArtifactError("unsupported artifact schema version");
  }
  if (RequireUnsigned(RequireMember(document, "plan_schema_version", "manifest"),
                      "manifest plan_schema_version") != kPlanSchemaVersion) {
    throw ArtifactError("unsupported plan schema version");
  }
  const JsonValue& model = RequireMember(document, "model", "manifest");
  RequireKind(model, JsonValue::Kind::kObject, "manifest model");
  const std::string model_id = RequireString(
      RequireMember(model, "id", "manifest model"), "manifest model ID");
  if (model_id.empty()) throw ArtifactError("manifest model ID is empty");

  const auto file_records = ParseFileRecords(document);
  std::map<std::string, VerifiedPayload> payloads;
  for (const auto& [relative, record] : file_records) {
    std::vector<std::uint8_t> bytes =
        ReadRegularFile(root / relative, record.bytes, relative);
    if (bytes.size() != record.bytes) {
      throw ArtifactError(relative + " byte count does not match manifest");
    }
    const std::string digest = Sha256Hex(bytes);
    if (digest != record.sha256) {
      throw ArtifactError(relative + " SHA-256 does not match manifest");
    }
    payloads.emplace(relative,
                     VerifiedPayload{relative, digest, std::move(bytes)});
  }

  const JsonValue& modules = RequireMember(document, "modules", "manifest");
  RequireKind(modules, JsonValue::Kind::kArray, "manifest modules");
  if (modules.array.size() != 1) {
    throw ArtifactError("manifest must describe exactly one module");
  }
  const JsonValue& module = modules.array.front();
  RequireExactMembers(module, {"id", "path", "symbols"}, "manifest module");
  const std::uint64_t module_id = RequireUnsigned(
      RequireMember(module, "id", "manifest module"), "manifest module ID");
  const std::string module_path = RequireString(
      RequireMember(module, "path", "manifest module"), "manifest module path");
  if (module_id != 0 || module_path != "modules/module-000.cubin") {
    throw ArtifactError("manifest module identity is invalid");
  }

  VerifiedArtifact artifact;
  artifact.model_id_ = model_id;
  artifact.manifest_sha256_ = Sha256Hex(manifest_bytes);
  const JsonValue& correctness = RequireMember(document, "correctness", "manifest");
  RequireExactMembers(correctness, {"atol", "rtol"}, "manifest correctness");
  artifact.atol_ = RequireFiniteNumber(
      RequireMember(correctness, "atol", "manifest correctness"),
      "manifest correctness atol");
  artifact.rtol_ = RequireFiniteNumber(
      RequireMember(correctness, "rtol", "manifest correctness"),
      "manifest correctness rtol");
  artifact.plan_ = ArtifactPlan::DecodeVerified(payloads.at("plan.bin").bytes,
                                                payloads.at("plan.bin").sha256);
  if (UniqueArenaBytes(artifact.plan_, ArenaKind::kConstant, "constant") !=
      payloads.at("constants.bin").bytes.size()) {
    throw ArtifactError("constants.bin bytes do not match the plan constant arena");
  }
  if (UniqueArenaBytes(artifact.plan_, ArenaKind::kInput, "input") !=
      payloads.at("reference/input.bin").bytes.size()) {
    throw ArtifactError("reference/input.bin bytes do not match the plan input arena");
  }

  const std::uint64_t kernel_count = RequireUnsigned(
      RequireMember(document, "kernel_count", "manifest"), "manifest kernel_count");
  if (kernel_count != artifact.plan_.kernels().size()) {
    throw ArtifactError("manifest kernel count does not match plan");
  }
  for (const LoadedKernel& kernel : artifact.plan_.kernels()) {
    if (kernel.record.module_id != 0) {
      throw ArtifactError("plan kernel refers to an undeclared module");
    }
  }
  const JsonValue& symbols = RequireMember(module, "symbols", "manifest module");
  RequireKind(symbols, JsonValue::Kind::kArray, "manifest module symbols");
  std::vector<std::string> manifest_symbols;
  manifest_symbols.reserve(symbols.array.size());
  for (const JsonValue& symbol : symbols.array) {
    const std::string value = RequireString(symbol, "manifest module symbol");
    if (value.empty()) throw ArtifactError("manifest module symbol is empty");
    manifest_symbols.push_back(value);
  }
  if (!std::is_sorted(manifest_symbols.begin(), manifest_symbols.end()) ||
      std::adjacent_find(manifest_symbols.begin(), manifest_symbols.end()) !=
          manifest_symbols.end()) {
    throw ArtifactError("manifest module symbols are not canonical unique order");
  }
  std::vector<std::string> plan_symbols;
  plan_symbols.reserve(artifact.plan_.kernels().size());
  for (const LoadedKernel& kernel : artifact.plan_.kernels()) {
    plan_symbols.push_back(kernel.symbol);
  }
  std::sort(plan_symbols.begin(), plan_symbols.end());
  plan_symbols.erase(std::unique(plan_symbols.begin(), plan_symbols.end()),
                     plan_symbols.end());
  if (manifest_symbols != plan_symbols) {
    throw ArtifactError("manifest module symbols do not match plan kernels");
  }

  std::vector<std::uint8_t>& output_payload =
      payloads.at("reference/output.bin").bytes;
  const JsonValue& outputs = RequireMember(document, "outputs", "manifest");
  RequireKind(outputs, JsonValue::Kind::kArray, "manifest outputs");
  if (outputs.array.empty()) throw ArtifactError("manifest outputs are empty");
  std::set<std::uint32_t> output_tensor_ids;
  for (const JsonValue& row : outputs.array) {
    RequireExactMembers(row, {"bytes", "file_offset", "sha256", "tensor_id"},
                        "manifest output");
    const std::uint64_t tensor_id = RequireUnsigned(
        RequireMember(row, "tensor_id", "manifest output"), "output tensor_id");
    const std::uint64_t file_offset = RequireUnsigned(
        RequireMember(row, "file_offset", "manifest output"), "output file_offset");
    const std::uint64_t bytes = RequireUnsigned(
        RequireMember(row, "bytes", "manifest output"), "output bytes");
    const std::string sha256 = RequireString(
        RequireMember(row, "sha256", "manifest output"), "output SHA-256");
    if (tensor_id >= artifact.plan_.tensors().size() ||
        artifact.plan_.tensors()[tensor_id].bytes != bytes ||
        artifact.plan_.arenas()[artifact.plan_.tensors()[tensor_id].arena_id].kind !=
            static_cast<std::uint32_t>(ArenaKind::kOutput) ||
        file_offset > payloads.at("reference/output.bin").bytes.size() ||
        bytes > payloads.at("reference/output.bin").bytes.size() - file_offset ||
        !IsLowerHexDigest(sha256) ||
        !output_tensor_ids.insert(static_cast<std::uint32_t>(tensor_id)).second) {
      throw ArtifactError("manifest output slice is invalid");
    }
    const auto begin = output_payload.begin() +
                       static_cast<std::vector<std::uint8_t>::difference_type>(file_offset);
    const auto end = begin +
                     static_cast<std::vector<std::uint8_t>::difference_type>(bytes);
    if (Sha256Hex(std::vector<std::uint8_t>(begin, end)) != sha256) {
      throw ArtifactError("manifest output slice SHA-256 does not match its bytes");
    }
    artifact.output_slices_.push_back(
        {static_cast<std::uint32_t>(tensor_id), file_offset, bytes, sha256});
  }

  artifact.modules_.push_back(
      VerifiedModule{0, std::move(payloads.at("modules/module-000.cubin"))});
  artifact.constants_ = std::move(payloads.at("constants.bin"));
  artifact.input_ = std::move(payloads.at("reference/input.bin"));
  artifact.reference_output_ = std::move(payloads.at("reference/output.bin"));
  return artifact;
}

}  // namespace costm::native
