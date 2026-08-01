#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace costm::native::online {

struct JsonValue {
  enum class Kind { kNull, kBoolean, kNumber, kString, kArray, kObject };
  Kind kind = Kind::kNull;
  bool boolean = false;
  double number = 0.0;
  std::string string;
  std::vector<JsonValue> array;
  std::map<std::string, JsonValue> object;
};

JsonValue ParseJson(std::string_view input);
const JsonValue& Member(const JsonValue& value, const std::string& key);
const JsonValue* OptionalMember(const JsonValue& value, const std::string& key);
std::string String(const JsonValue& value, const char* label);
std::uint64_t Unsigned(const JsonValue& value, const char* label);
std::vector<std::string> StringArray(const JsonValue& value, const char* label);
std::string JsonString(std::string_view value);

std::string ReadFrame(int descriptor);
void WriteFrame(int descriptor, std::string_view payload);

}  // namespace costm::native::online
