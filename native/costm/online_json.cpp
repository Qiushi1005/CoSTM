#include "online_json.h"

#include <arpa/inet.h>
#include <unistd.h>

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <system_error>

namespace costm::native::online {
namespace {

constexpr std::uint32_t kMaximumFrameBytes = 4U * 1024U * 1024U;

class Parser {
 public:
  explicit Parser(std::string_view input) : input_(input) {}

  JsonValue Parse() {
    JsonValue value = ParseValue(0);
    SkipWhitespace();
    if (position_ != input_.size()) {
      throw std::runtime_error("online JSON has trailing data");
    }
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
    if (position_ >= input_.size() || input_[position_] != expected) {
      return false;
    }
    ++position_;
    return true;
  }

  void RequireLiteral(std::string_view literal) {
    if (input_.substr(position_, literal.size()) != literal) {
      throw std::runtime_error("online message contains invalid JSON");
    }
    position_ += literal.size();
  }

  std::string ParseString() {
    if (!Consume('"')) throw std::runtime_error("online JSON expected a string");
    std::string result;
    while (position_ < input_.size()) {
      const unsigned char character =
          static_cast<unsigned char>(input_[position_++]);
      if (character == '"') return result;
      if (character < 0x20U) {
        throw std::runtime_error("online JSON string contains a control byte");
      }
      if (character != '\\') {
        result.push_back(static_cast<char>(character));
        continue;
      }
      if (position_ >= input_.size()) {
        throw std::runtime_error("online JSON escape is truncated");
      }
      switch (input_[position_++]) {
        case '"': result.push_back('"'); break;
        case '\\': result.push_back('\\'); break;
        case '/': result.push_back('/'); break;
        case 'b': result.push_back('\b'); break;
        case 'f': result.push_back('\f'); break;
        case 'n': result.push_back('\n'); break;
        case 'r': result.push_back('\r'); break;
        case 't': result.push_back('\t'); break;
        default:
          throw std::runtime_error("online JSON escape is unsupported");
      }
    }
    throw std::runtime_error("online JSON string is unterminated");
  }

  JsonValue ParseNumber() {
    SkipWhitespace();
    const std::size_t begin = position_;
    while (position_ < input_.size() &&
           std::string_view("-+0123456789.eE").find(input_[position_]) !=
               std::string_view::npos) {
      ++position_;
    }
    if (begin == position_) {
      throw std::runtime_error("online JSON expected a number");
    }
    const std::string token(input_.substr(begin, position_ - begin));
    char* end = nullptr;
    errno = 0;
    const double number = std::strtod(token.c_str(), &end);
    if (errno != 0 || end != token.c_str() + token.size() ||
        !std::isfinite(number)) {
      throw std::runtime_error("online JSON number is invalid");
    }
    JsonValue result;
    result.kind = JsonValue::Kind::kNumber;
    result.number = number;
    return result;
  }

  JsonValue ParseValue(std::size_t depth) {
    if (depth > 64) throw std::runtime_error("online JSON is too deeply nested");
    SkipWhitespace();
    if (position_ >= input_.size()) {
      throw std::runtime_error("online JSON is truncated");
    }
    if (input_[position_] == '{') {
      ++position_;
      JsonValue value;
      value.kind = JsonValue::Kind::kObject;
      SkipWhitespace();
      if (Consume('}')) return value;
      while (true) {
        const std::string key = ParseString();
        if (!Consume(':')) throw std::runtime_error("online JSON object lacks ':'");
        if (!value.object.emplace(key, ParseValue(depth + 1)).second) {
          throw std::runtime_error("online JSON object has a duplicate key");
        }
        if (Consume('}')) return value;
        if (!Consume(',')) throw std::runtime_error("online JSON object lacks ','");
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
        if (!Consume(',')) throw std::runtime_error("online JSON array lacks ','");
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

void ReadExact(int descriptor, void* destination, std::size_t bytes) {
  auto* cursor = static_cast<unsigned char*>(destination);
  std::size_t complete = 0;
  while (complete < bytes) {
    const ssize_t count =
        read(descriptor, cursor + complete, bytes - complete);
    if (count == 0) throw std::runtime_error("online socket disconnected");
    if (count < 0) {
      if (errno == EINTR) continue;
      throw std::system_error(errno, std::generic_category(), "read online frame");
    }
    complete += static_cast<std::size_t>(count);
  }
}

void WriteExact(int descriptor, const void* source, std::size_t bytes) {
  const auto* cursor = static_cast<const unsigned char*>(source);
  std::size_t complete = 0;
  while (complete < bytes) {
    const ssize_t count =
        write(descriptor, cursor + complete, bytes - complete);
    if (count < 0) {
      if (errno == EINTR) continue;
      throw std::system_error(errno, std::generic_category(), "write online frame");
    }
    if (count == 0) throw std::runtime_error("online socket write made no progress");
    complete += static_cast<std::size_t>(count);
  }
}

}  // namespace

JsonValue ParseJson(std::string_view input) { return Parser(input).Parse(); }

const JsonValue& Member(const JsonValue& value, const std::string& key) {
  if (value.kind != JsonValue::Kind::kObject) {
    throw std::runtime_error("online message root is not an object");
  }
  const auto found = value.object.find(key);
  if (found == value.object.end()) {
    throw std::runtime_error("online message lacks " + key);
  }
  return found->second;
}

const JsonValue* OptionalMember(const JsonValue& value, const std::string& key) {
  if (value.kind != JsonValue::Kind::kObject) {
    throw std::runtime_error("online message root is not an object");
  }
  const auto found = value.object.find(key);
  return found == value.object.end() ? nullptr : &found->second;
}

std::string String(const JsonValue& value, const char* label) {
  if (value.kind != JsonValue::Kind::kString || value.string.empty()) {
    throw std::runtime_error(std::string("online message ") + label +
                             " is not a nonempty string");
  }
  return value.string;
}

std::uint64_t Unsigned(const JsonValue& value, const char* label) {
  if (value.kind != JsonValue::Kind::kNumber || !std::isfinite(value.number) ||
      value.number < 0.0 || std::floor(value.number) != value.number ||
      value.number >
          static_cast<double>(std::numeric_limits<std::uint64_t>::max())) {
    throw std::runtime_error(std::string("online message ") + label +
                             " is not an unsigned integer");
  }
  return static_cast<std::uint64_t>(value.number);
}

std::vector<std::string> StringArray(const JsonValue& value,
                                     const char* label) {
  if (value.kind != JsonValue::Kind::kArray || value.array.empty()) {
    throw std::runtime_error(std::string("online message ") + label +
                             " is not a nonempty array");
  }
  std::vector<std::string> result;
  result.reserve(value.array.size());
  for (const JsonValue& item : value.array) {
    result.push_back(String(item, label));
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

std::string ReadFrame(int descriptor) {
  std::uint32_t network_size = 0;
  ReadExact(descriptor, &network_size, sizeof(network_size));
  const std::uint32_t size = ntohl(network_size);
  if (size == 0 || size > kMaximumFrameBytes) {
    throw std::runtime_error("online frame length is invalid");
  }
  std::string result(size, '\0');
  ReadExact(descriptor, result.data(), result.size());
  return result;
}

void WriteFrame(int descriptor, std::string_view payload) {
  if (payload.empty() || payload.size() > kMaximumFrameBytes) {
    throw std::runtime_error("online frame length is invalid");
  }
  const std::uint32_t network_size =
      htonl(static_cast<std::uint32_t>(payload.size()));
  WriteExact(descriptor, &network_size, sizeof(network_size));
  WriteExact(descriptor, payload.data(), payload.size());
}

}  // namespace costm::native::online
