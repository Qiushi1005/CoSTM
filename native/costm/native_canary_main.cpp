#include <cuda.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <unistd.h>

#include "cuda_status.h"
#include "vmm_arena.h"

namespace costm::native {
namespace {

constexpr std::uint64_t kMinimumEventGenerations = 100000;
constexpr std::uint64_t kMaximumEventGenerations = 10000000;
constexpr std::uint64_t kEventCompletionInterval = 1024;
constexpr std::uint32_t kDefaultRestrictedSm = 40;
constexpr std::uint32_t kDefaultSmIterations = 100000;
constexpr std::uint32_t kIsolatedBlocksPerSm = 32;
constexpr std::uint32_t kConcurrentBlocksPerSlot = 1;
constexpr std::uint64_t kDigestMask = 0x9e3779b97f4a7c15ULL;
constexpr std::uint64_t kAckMask = 0xd1b54a32d192ed03ULL;
constexpr std::size_t kControlBytes = 4096;
constexpr std::size_t kSmStartGateOffset = 64;
constexpr std::size_t kWeightHashOutputOffset = 128;
constexpr std::uint32_t kWeightElements = 4096;
constexpr std::size_t kWeightBytes =
    static_cast<std::size_t>(kWeightElements) * sizeof(std::uint64_t);
constexpr std::size_t kBitmapAlignment = 64;
constexpr std::size_t kSmTimelineAlignment = alignof(std::uint64_t);
constexpr std::size_t kBitmapCount = 4;
constexpr std::array<std::uint64_t, 3> kFormalTimingDelaysNs = {
    0, 50000, 200000};
constexpr std::uint32_t kMinimumTimingRepeats = 30;
constexpr std::uint32_t kMaximumTimingRepeats = 10000;

constexpr std::uint64_t CompletionCheckpointCount(std::uint64_t generations) {
  return generations / kEventCompletionInterval +
         (generations % kEventCompletionInterval != 0 ? 1U : 0U);
}

static_assert(kEventCompletionInterval > 0 && kEventCompletionInterval <= 1024,
              "event completion interval must remain bounded");
static_assert(CompletionCheckpointCount(100000) == 98,
              "100000 generations must require 98 completion checkpoints");

constexpr const char kCanaryPtx[] = R"ptx(
.version 7.5
.target sm_70
.address_size 64

.visible .entry costm_write_payload(
  .param .u64 arena,
  .param .u64 sequence,
  .param .u64 payload
)
{
  .reg .pred %p<2>;
  .reg .b32 %r<2>;
  .reg .b64 %rd<8>;
  mov.u32 %r0, %tid.x;
  setp.ne.u32 %p0, %r0, 0;
  @%p0 bra WRITE_DONE;
  ld.param.u64 %rd0, [arena];
  ld.param.u64 %rd1, [sequence];
  ld.param.u64 %rd2, [payload];
  mov.u64 %rd3, 0x9e3779b97f4a7c15;
  xor.b64 %rd4, %rd1, %rd2;
  xor.b64 %rd4, %rd4, %rd3;
  st.global.u64 [%rd0], %rd1;
  st.global.u64 [%rd0+8], %rd2;
  st.global.u64 [%rd0+16], %rd4;
  membar.gl;
WRITE_DONE:
  ret;
}

.visible .entry costm_verify_payload_and_ack(
  .param .u64 arena,
  .param .u64 expected_sequence,
  .param .u64 expected_payload
)
{
  .reg .pred %p<4>;
  .reg .b32 %r<2>;
  .reg .b64 %rd<16>;
  mov.u32 %r0, %tid.x;
  setp.ne.u32 %p0, %r0, 0;
  @%p0 bra VERIFY_PAYLOAD_DONE;
  ld.param.u64 %rd0, [arena];
  ld.param.u64 %rd1, [expected_sequence];
  ld.param.u64 %rd2, [expected_payload];
  mov.u64 %rd3, 0x9e3779b97f4a7c15;
  xor.b64 %rd4, %rd1, %rd2;
  xor.b64 %rd4, %rd4, %rd3;
  ld.global.u64 %rd5, [%rd0];
  ld.global.u64 %rd6, [%rd0+8];
  ld.global.u64 %rd7, [%rd0+16];
  setp.ne.u64 %p1, %rd5, %rd1;
  @%p1 bra VERIFY_PAYLOAD_BAD;
  setp.ne.u64 %p2, %rd6, %rd2;
  @%p2 bra VERIFY_PAYLOAD_BAD;
  setp.ne.u64 %p3, %rd7, %rd4;
  @%p3 bra VERIFY_PAYLOAD_BAD;
  bra VERIFY_PAYLOAD_ACK;
VERIFY_PAYLOAD_BAD:
  ld.global.u64 %rd8, [%rd0+24];
  add.u64 %rd8, %rd8, 1;
  st.global.u64 [%rd0+24], %rd8;
VERIFY_PAYLOAD_ACK:
  mov.u64 %rd9, 0xd1b54a32d192ed03;
  xor.b64 %rd10, %rd4, %rd9;
  st.global.u64 [%rd0+32], %rd1;
  st.global.u64 [%rd0+40], %rd10;
  membar.gl;
VERIFY_PAYLOAD_DONE:
  ret;
}

.visible .entry costm_verify_ack(
  .param .u64 arena,
  .param .u64 expected_sequence,
  .param .u64 expected_payload
)
{
  .reg .pred %p<3>;
  .reg .b32 %r<2>;
  .reg .b64 %rd<14>;
  mov.u32 %r0, %tid.x;
  setp.ne.u32 %p0, %r0, 0;
  @%p0 bra VERIFY_ACK_DONE;
  ld.param.u64 %rd0, [arena];
  ld.param.u64 %rd1, [expected_sequence];
  ld.param.u64 %rd2, [expected_payload];
  mov.u64 %rd3, 0x9e3779b97f4a7c15;
  mov.u64 %rd4, 0xd1b54a32d192ed03;
  xor.b64 %rd5, %rd1, %rd2;
  xor.b64 %rd5, %rd5, %rd3;
  xor.b64 %rd6, %rd5, %rd4;
  ld.global.u64 %rd7, [%rd0+32];
  ld.global.u64 %rd8, [%rd0+40];
  setp.ne.u64 %p1, %rd7, %rd1;
  @%p1 bra VERIFY_ACK_BAD;
  setp.ne.u64 %p2, %rd8, %rd6;
  @%p2 bra VERIFY_ACK_BAD;
  bra VERIFY_ACK_DONE;
VERIFY_ACK_BAD:
  ld.global.u64 %rd9, [%rd0+24];
  add.u64 %rd9, %rd9, 1;
  st.global.u64 [%rd0+24], %rd9;
  membar.gl;
VERIFY_ACK_DONE:
  ret;
}

.visible .entry costm_initialize_weights(
  .param .u64 weights,
  .param .u32 elements
)
{
  .reg .pred %p<2>;
  .reg .b32 %r<6>;
  .reg .b64 %rd<10>;
  ld.param.u64 %rd0, [weights];
  ld.param.u32 %r0, [elements];
  mov.u32 %r1, %ctaid.x;
  mov.u32 %r2, %ntid.x;
  mov.u32 %r3, %tid.x;
  mad.lo.u32 %r4, %r1, %r2, %r3;
  setp.ge.u32 %p0, %r4, %r0;
  @%p0 bra INIT_WEIGHTS_DONE;
  cvt.u64.u32 %rd1, %r4;
  mov.u64 %rd2, 0x5851f42d4c957f2d;
  mul.lo.u64 %rd3, %rd1, %rd2;
  mov.u64 %rd4, 0x14057b7ef767814f;
  xor.b64 %rd5, %rd3, %rd4;
  mul.wide.u32 %rd6, %r4, 8;
  add.s64 %rd7, %rd0, %rd6;
  st.global.u64 [%rd7], %rd5;
INIT_WEIGHTS_DONE:
  ret;
}

.visible .entry costm_hash_weights(
  .param .u64 weights,
  .param .u32 elements,
  .param .u64 output
)
{
  .reg .pred %p<3>;
  .reg .b32 %r<5>;
  .reg .b64 %rd<10>;
  mov.u32 %r0, %tid.x;
  setp.ne.u32 %p0, %r0, 0;
  @%p0 bra HASH_WEIGHTS_DONE;
  ld.param.u64 %rd0, [weights];
  ld.param.u32 %r1, [elements];
  ld.param.u64 %rd1, [output];
  mov.u32 %r2, 0;
  mov.u64 %rd2, 0;
HASH_WEIGHTS_LOOP:
  setp.ge.u32 %p1, %r2, %r1;
  @%p1 bra HASH_WEIGHTS_STORE;
  mul.wide.u32 %rd3, %r2, 8;
  add.s64 %rd4, %rd0, %rd3;
  ld.global.u64 %rd5, [%rd4];
  xor.b64 %rd2, %rd2, %rd5;
  add.u32 %r2, %r2, 1;
  bra HASH_WEIGHTS_LOOP;
HASH_WEIGHTS_STORE:
  st.global.u64 [%rd1], %rd2;
  membar.gl;
HASH_WEIGHTS_DONE:
  ret;
}

.visible .entry costm_sm_bitmap(
  .param .u64 bitmap,
  .param .u64 timeline,
  .param .u64 start_gate,
  .param .u32 gate_bit,
  .param .u32 gate_mask,
  .param .u32 iterations
)
{
  .reg .pred %p<4>;
  .reg .b32 %r<16>;
  .reg .b64 %rd<6>;
  ld.param.u64 %rd0, [bitmap];
  ld.param.u64 %rd3, [timeline];
  ld.param.u64 %rd4, [start_gate];
  ld.param.u32 %r10, [gate_bit];
  ld.param.u32 %r11, [gate_mask];
  ld.param.u32 %r0, [iterations];
  mov.u32 %r1, %tid.x;
  setp.ne.u32 %p0, %r1, 0;
  @%p0 bra SM_DONE;
  mov.u32 %r2, %smid;
  shr.u32 %r3, %r2, 5;
  mul.wide.u32 %rd1, %r3, 4;
  add.s64 %rd2, %rd0, %rd1;
  and.b32 %r4, %r2, 31;
  mov.u32 %r5, 1;
  shl.b32 %r6, %r5, %r4;
  atom.global.or.b32 %r7, [%rd2], %r6;
  atom.global.or.b32 %r12, [%rd4], %r10;
SM_GATE_WAIT:
  ld.volatile.global.u32 %r13, [%rd4];
  and.b32 %r14, %r13, %r11;
  setp.ne.u32 %p2, %r14, %r11;
  @%p2 bra SM_GATE_WAIT;
  membar.gl;
  mov.u64 %rd1, %globaltimer;
  atom.global.min.u64 %rd2, [%rd3], %rd1;
  add.u32 %r8, %r2, %r0;
SM_LOOP:
  mad.lo.u32 %r8, %r8, 1664525, 1013904223;
  sub.u32 %r0, %r0, 1;
  setp.ne.u32 %p1, %r0, 0;
  @%p1 bra SM_LOOP;
  atom.global.xor.b32 %r9, [%rd3+16], %r8;
  mov.u64 %rd1, %globaltimer;
  atom.global.max.u64 %rd2, [%rd3+8], %rd1;
SM_DONE:
  ret;
}
)ptx";

constexpr const char kTimingPtx[] = R"ptx(
.version 7.5
.target sm_70
.address_size 64

.visible .entry costm_timing_same_start(
  .param .u64 output
)
{
  .reg .b64 %rd<3>;
  ld.param.u64 %rd0, [output];
  mov.u64 %rd1, %globaltimer;
  st.global.u64 [%rd0], %rd1;
  membar.gl;
  ret;
}

.visible .entry costm_timing_delay_same(
  .param .u64 delay_ns,
  .param .u64 sink
)
{
  .reg .pred %p<2>;
  .reg .b64 %rd<7>;
  ld.param.u64 %rd0, [delay_ns];
  ld.param.u64 %rd1, [sink];
  mov.u64 %rd2, %globaltimer;
TIMING_DELAY_SAME_LOOP:
  mov.u64 %rd3, %globaltimer;
  sub.u64 %rd4, %rd3, %rd2;
  setp.lt.u64 %p0, %rd4, %rd0;
  @%p0 bra TIMING_DELAY_SAME_LOOP;
  xor.b64 %rd5, %rd3, %rd2;
  st.global.u64 [%rd1], %rd5;
  membar.gl;
  ret;
}

.visible .entry costm_timing_same_end(
  .param .u64 output
)
{
  .reg .b64 %rd<3>;
  ld.param.u64 %rd0, [output];
  mov.u64 %rd1, %globaltimer;
  st.global.u64 [%rd0], %rd1;
  membar.gl;
  ret;
}

.visible .entry costm_timing_cross_prefix_end(
  .param .u64 output
)
{
  .reg .b64 %rd<3>;
  ld.param.u64 %rd0, [output];
  mov.u64 %rd1, %globaltimer;
  st.global.u64 [%rd0], %rd1;
  membar.gl;
  ret;
}

.visible .entry costm_timing_delay_cross(
  .param .u64 delay_ns,
  .param .u64 sink
)
{
  .reg .pred %p<2>;
  .reg .b64 %rd<7>;
  ld.param.u64 %rd0, [delay_ns];
  ld.param.u64 %rd1, [sink];
  mov.u64 %rd2, %globaltimer;
TIMING_DELAY_CROSS_LOOP:
  mov.u64 %rd3, %globaltimer;
  sub.u64 %rd4, %rd3, %rd2;
  setp.lt.u64 %p0, %rd4, %rd0;
  @%p0 bra TIMING_DELAY_CROSS_LOOP;
  xor.b64 %rd5, %rd3, %rd2;
  st.global.u64 [%rd1], %rd5;
  membar.gl;
  ret;
}

.visible .entry costm_timing_cross_suffix_start(
  .param .u64 output
)
{
  .reg .b64 %rd<3>;
  ld.param.u64 %rd0, [output];
  mov.u64 %rd1, %globaltimer;
  st.global.u64 [%rd0], %rd1;
  membar.gl;
  ret;
}
)ptx";

enum class CanaryMode { kCoverage, kTiming };

struct CommandLine {
  bool help = false;
  CanaryMode mode = CanaryMode::kCoverage;
  int device = 0;
  std::uint32_t restricted_sm = kDefaultRestrictedSm;
  std::uint64_t event_generations = kMinimumEventGenerations;
  std::uint32_t sm_iterations = kDefaultSmIterations;
  std::uint32_t timing_repeats = kMinimumTimingRepeats;
  std::filesystem::path output;
};

constexpr std::string_view kUsage =
    "Usage: costm-native-canary --output FILE [options]\n"
    "Options:\n"
    "  --mode MODE            coverage (default) or timing\n"
    "  --device N              CUDA device ordinal (default 0)\n"
    "  --restricted-sm N       requested restricted Context SMs (default 40)\n"
    "  --event-generations N   event generations, minimum/default 100000\n"
    "  --sm-iterations N       work per SM bitmap block (default 100000)\n"
    "  --timing-repeats N      repeats per fixed delay, minimum/default 30\n"
    "  --output FILE           new JSON evidence file\n"
    "  --help                  print help without initializing CUDA\n";

template <typename Integer>
Integer ParseInteger(const std::string& value, const char* label) {
  if (value.empty() || value.front() == '-') {
    throw std::invalid_argument(std::string(label) + " must be a non-negative integer");
  }
  errno = 0;
  char* end = nullptr;
  const unsigned long long parsed = std::strtoull(value.c_str(), &end, 10);
  if (errno == ERANGE || end == value.c_str() || *end != '\0' ||
      parsed > static_cast<unsigned long long>(std::numeric_limits<Integer>::max())) {
    throw std::invalid_argument(std::string(label) + " is invalid");
  }
  return static_cast<Integer>(parsed);
}

std::string RequireValue(int argc, char** argv, int* index,
                         const std::string& option) {
  if (*index + 1 >= argc) {
    throw std::invalid_argument(option + " requires a value");
  }
  return argv[++*index];
}

CommandLine ParseCommandLine(int argc, char** argv) {
  CommandLine result;
  for (int index = 1; index < argc; ++index) {
    const std::string option = argv[index];
    if (option == "--help") {
      result.help = true;
    } else if (option == "--mode") {
      const std::string value = RequireValue(argc, argv, &index, option);
      if (value == "coverage") {
        result.mode = CanaryMode::kCoverage;
      } else if (value == "timing") {
        result.mode = CanaryMode::kTiming;
      } else {
        throw std::invalid_argument("--mode must be coverage or timing");
      }
    } else if (option == "--device") {
      result.device = ParseInteger<int>(RequireValue(argc, argv, &index, option),
                                        "device");
    } else if (option == "--restricted-sm") {
      result.restricted_sm = ParseInteger<std::uint32_t>(
          RequireValue(argc, argv, &index, option), "restricted SM");
    } else if (option == "--event-generations") {
      result.event_generations = ParseInteger<std::uint64_t>(
          RequireValue(argc, argv, &index, option), "event generations");
    } else if (option == "--sm-iterations") {
      result.sm_iterations = ParseInteger<std::uint32_t>(
          RequireValue(argc, argv, &index, option), "SM iterations");
    } else if (option == "--timing-repeats") {
      result.timing_repeats = ParseInteger<std::uint32_t>(
          RequireValue(argc, argv, &index, option), "timing repeats");
    } else if (option == "--output") {
      result.output = RequireValue(argc, argv, &index, option);
    } else {
      throw std::invalid_argument("unknown option: " + option);
    }
  }
  if (result.help) return result;
  if (result.output.empty()) throw std::invalid_argument("--output is required");
  if (result.restricted_sm == 0) {
    throw std::invalid_argument("--restricted-sm must be positive");
  }
  if (result.event_generations < kMinimumEventGenerations ||
      result.event_generations > kMaximumEventGenerations) {
    throw std::invalid_argument(
        "--event-generations must be in [100000, 10000000]");
  }
  if (result.sm_iterations == 0) {
    throw std::invalid_argument("--sm-iterations must be positive");
  }
  if (result.timing_repeats < kMinimumTimingRepeats ||
      result.timing_repeats > kMaximumTimingRepeats) {
    throw std::invalid_argument("--timing-repeats must be in [30, 10000]");
  }
  if (std::filesystem::exists(result.output)) {
    throw std::invalid_argument("refusing to overwrite output: " +
                                result.output.string());
  }
  return result;
}

std::string JsonString(std::string_view value) {
  std::ostringstream output;
  output << '"';
  for (const unsigned char character : value) {
    switch (character) {
      case '"':
        output << "\\\"";
        break;
      case '\\':
        output << "\\\\";
        break;
      case '\b':
        output << "\\b";
        break;
      case '\f':
        output << "\\f";
        break;
      case '\n':
        output << "\\n";
        break;
      case '\r':
        output << "\\r";
        break;
      case '\t':
        output << "\\t";
        break;
      default:
        if (character < 0x20) {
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

void WriteAtomic(const std::filesystem::path& output_path,
                 const std::string& contents) {
  if (std::filesystem::exists(output_path)) {
    throw std::runtime_error("refusing to overwrite output: " +
                             output_path.string());
  }
  const std::filesystem::path temporary =
      output_path.string() + ".tmp." + std::to_string(getpid());
  if (std::filesystem::exists(temporary)) {
    throw std::runtime_error("temporary output already exists: " +
                             temporary.string());
  }
  try {
    std::ofstream stream(temporary, std::ios::binary | std::ios::out);
    if (!stream) {
      throw std::runtime_error("cannot create output: " + temporary.string());
    }
    stream.write(contents.data(), static_cast<std::streamsize>(contents.size()));
    stream.close();
    if (!stream) {
      throw std::runtime_error("cannot finish output: " + temporary.string());
    }
    std::error_code publish_error;
    std::filesystem::create_hard_link(temporary, output_path, publish_error);
    if (publish_error) {
      throw std::runtime_error("cannot publish output without overwrite: " +
                               output_path.string() + ": " +
                               publish_error.message());
    }
    std::filesystem::remove(temporary);
  } catch (...) {
    std::error_code ignored;
    std::filesystem::remove(temporary, ignored);
    throw;
  }
}

std::uint64_t PayloadFor(std::uint64_t sequence) {
  return sequence * 0x5851f42d4c957f2dULL + 0x14057b7ef767814fULL;
}

std::uint64_t DigestFor(std::uint64_t sequence, std::uint64_t payload) {
  return sequence ^ payload ^ kDigestMask;
}

std::uint64_t WeightValueFor(std::uint64_t index) {
  return (index * 0x5851f42d4c957f2dULL) ^ 0x14057b7ef767814fULL;
}

template <typename Handle>
std::uint64_t HandleValue(Handle handle) {
  return static_cast<std::uint64_t>(
      reinterpret_cast<std::uintptr_t>(handle));
}

std::uint64_t Fnv1a64(std::string_view value) {
  std::uint64_t result = 1469598103934665603ULL;
  for (const unsigned char byte : value) {
    result ^= byte;
    result *= 1099511628211ULL;
  }
  return result;
}

class CurrentContext {
 public:
  explicit CurrentContext(CUcontext context) : context_(context) {
    CheckCuda(cuCtxPushCurrent(context_), "cuCtxPushCurrent(native canary)");
  }
  CurrentContext(const CurrentContext&) = delete;
  CurrentContext& operator=(const CurrentContext&) = delete;
  ~CurrentContext() {
    CUcontext popped = nullptr;
    if (cuCtxPopCurrent(&popped) != CUDA_SUCCESS || popped != context_) {
      std::terminate();
    }
  }

 private:
  CUcontext context_ = nullptr;
};

enum FunctionIndex : std::size_t {
  kWritePayload = 0,
  kVerifyPayloadAndAck = 1,
  kVerifyAck = 2,
  kInitializeWeights = 3,
  kHashWeights = 4,
  kSmBitmap = 5,
  kFunctionCount = 6,
};

constexpr std::array<const char*, kFunctionCount> kFunctionNames = {
    "costm_write_payload", "costm_verify_payload_and_ack",
    "costm_verify_ack", "costm_initialize_weights", "costm_hash_weights",
    "costm_sm_bitmap"};

struct Slot {
  std::string name;
  bool restricted = false;
  std::uint32_t requested_sm = 0;
  std::uint32_t actual_sm = 0;
  CUcontext context = nullptr;
  CUstream stream = nullptr;
  CUevent outbound_event = nullptr;
  CUmodule module = nullptr;
  std::array<CUfunction, kFunctionCount> functions{};
};

struct HostAuditCounters {
  std::uint64_t context_creations = 0;
  std::uint64_t stream_creations = 0;
  std::uint64_t event_creations = 0;
  std::uint64_t module_load_calls = 0;
  std::uint64_t function_lookup_calls = 0;
  std::uint64_t kernel_launch_calls = 0;
  std::uint64_t event_record_calls = 0;
  std::uint64_t stream_wait_event_calls = 0;
  std::uint64_t stream_synchronize_calls = 0;
  std::uint64_t memset_calls = 0;
  std::uint64_t evidence_dtoh_calls = 0;
  std::uint64_t event_generations_completed = 0;
  std::uint64_t event_completion_checkpoints = 0;
  std::uint64_t event_completion_stream_sync_calls = 0;
  std::uint64_t occupancy_query_calls = 0;
  std::uint64_t vmm_consumer_registrations = 0;
  std::uint64_t switch_window_copy_operations = 0;
  std::uint64_t module_load_calls_during_canaries = 0;
};

void DestroySlotNoexcept(Slot* slot) noexcept {
  if (slot == nullptr || slot->context == nullptr) return;
  if (cuCtxPushCurrent(slot->context) == CUDA_SUCCESS) {
    if (slot->stream != nullptr) cuStreamSynchronize(slot->stream);
    if (slot->outbound_event != nullptr) cuEventDestroy(slot->outbound_event);
    if (slot->module != nullptr) cuModuleUnload(slot->module);
    if (slot->stream != nullptr) cuStreamDestroy(slot->stream);
    CUcontext popped = nullptr;
    cuCtxPopCurrent(&popped);
  }
  cuCtxDestroy(slot->context);
  slot->context = nullptr;
}

class SlotSet {
 public:
  SlotSet() = default;
  SlotSet(const SlotSet&) = delete;
  SlotSet& operator=(const SlotSet&) = delete;
  ~SlotSet() {
    DestroySlotNoexcept(&slots_[1]);
    DestroySlotNoexcept(&slots_[0]);
  }

  Slot& operator[](std::size_t index) { return slots_.at(index); }
  const Slot& operator[](std::size_t index) const { return slots_.at(index); }

 private:
  std::array<Slot, 2> slots_{};
};

void CreateSlot(Slot* slot, CUdevice device, const char* name, bool restricted,
                std::uint32_t requested_sm, HostAuditCounters* counters) {
  slot->name = name;
  slot->restricted = restricted;
  slot->requested_sm = requested_sm;
  CUexecAffinityParam affinity{};
  affinity.type = CU_EXEC_AFFINITY_TYPE_SM_COUNT;
  affinity.param.smCount.val = requested_sm;
  CheckCuda(cuCtxCreate_v3(&slot->context, restricted ? &affinity : nullptr,
                           restricted ? 1 : 0, CU_CTX_SCHED_AUTO, device),
            "cuCtxCreate_v3(native canary)");
  ++counters->context_creations;
  bool current = true;
  try {
    CUexecAffinityParam actual{};
    actual.type = CU_EXEC_AFFINITY_TYPE_SM_COUNT;
    CheckCuda(cuCtxGetExecAffinity(&actual, CU_EXEC_AFFINITY_TYPE_SM_COUNT),
              "cuCtxGetExecAffinity(native canary)");
    slot->actual_sm = actual.param.smCount.val;
    CheckCuda(cuStreamCreate(&slot->stream, CU_STREAM_NON_BLOCKING),
              "cuStreamCreate(native canary)");
    ++counters->stream_creations;
    CheckCuda(cuEventCreate(&slot->outbound_event, CU_EVENT_DISABLE_TIMING),
              "cuEventCreate(native canary)");
    ++counters->event_creations;
    CheckCuda(cuModuleLoadData(&slot->module, kCanaryPtx),
              "cuModuleLoadData(native canary)");
    ++counters->module_load_calls;
    for (std::size_t index = 0; index < kFunctionCount; ++index) {
      CheckCuda(cuModuleGetFunction(&slot->functions[index], slot->module,
                                    kFunctionNames[index]),
                "cuModuleGetFunction(native canary)");
      ++counters->function_lookup_calls;
    }
    CUcontext popped = nullptr;
    CheckCuda(cuCtxPopCurrent(&popped), "cuCtxPopCurrent(native canary create)");
    current = false;
    if (popped != slot->context) {
      throw std::runtime_error("native canary context stack changed during creation");
    }
  } catch (...) {
    if (current) {
      CUcontext popped = nullptr;
      cuCtxPopCurrent(&popped);
    }
    DestroySlotNoexcept(slot);
    throw;
  }
}

void RequireSlotContract(const SlotSet& slots, std::uint32_t physical_sm) {
  const Slot& unrestricted = slots[0];
  const Slot& restricted = slots[1];
  if (unrestricted.context == nullptr || restricted.context == nullptr ||
      unrestricted.context == restricted.context ||
      unrestricted.requested_sm != physical_sm ||
      unrestricted.actual_sm != unrestricted.requested_sm ||
      restricted.actual_sm != restricted.requested_sm ||
      restricted.actual_sm == 0 ||
      restricted.actual_sm >= physical_sm) {
    throw std::runtime_error("native canary Context/SM contract failed");
  }
  if (unrestricted.module == nullptr || restricted.module == nullptr ||
      unrestricted.module == restricted.module) {
    throw std::runtime_error("native canary module handles are not slot-local");
  }
  for (std::size_t index = 0; index < kFunctionCount; ++index) {
    if (unrestricted.functions[index] == nullptr ||
        restricted.functions[index] == nullptr ||
        unrestricted.functions[index] == restricted.functions[index]) {
      throw std::runtime_error(
          "native canary function handles are not slot-local");
    }
  }
}

void Launch(const VmmArena& arena, Slot& slot, CUfunction function,
            void** parameters, const char* operation,
            HostAuditCounters* counters, std::uint32_t blocks = 1,
            std::uint32_t threads = 1) {
  arena.AssertConsumerCanLaunch(slot.context, slot.stream);
  CheckCuda(cuLaunchKernel(function, blocks, 1, 1, threads, 1, 1, 0,
                           slot.stream, parameters, nullptr),
            operation);
  ++counters->kernel_launch_calls;
}

struct ControlEvidence {
  std::uint64_t sequence = 0;
  std::uint64_t payload = 0;
  std::uint64_t digest = 0;
  std::uint64_t mismatch_count = 0;
  std::uint64_t ack_sequence = 0;
  std::uint64_t ack_digest = 0;
};

ControlEvidence RunEventCanary(const CommandLine& command,
                               const VmmArena& arena, SlotSet* slots,
                               HostAuditCounters* counters) {
  Slot& source = (*slots)[0];
  Slot& target = (*slots)[1];
  {
    CurrentContext current(source.context);
    CheckCuda(cuMemsetD8Async(arena.address(), 0, kControlBytes, source.stream),
              "cuMemsetD8Async(native canary control)");
    ++counters->memset_calls;
    CheckCuda(cuStreamSynchronize(source.stream),
              "cuStreamSynchronize(native canary control)");
    ++counters->stream_synchronize_calls;
  }

  for (std::uint64_t batch_begin = 1;
       batch_begin <= command.event_generations;) {
    const std::uint64_t batch_generations = std::min(
        kEventCompletionInterval, command.event_generations - batch_begin + 1);
    const std::uint64_t batch_end = batch_begin + batch_generations - 1;
    for (std::uint64_t sequence = batch_begin; sequence <= batch_end;
         ++sequence) {
      std::uint64_t payload = PayloadFor(sequence);
      CUdeviceptr address = arena.address();
      {
        CurrentContext current(source.context);
        void* parameters[] = {&address, &sequence, &payload};
        Launch(arena, source, source.functions[kWritePayload], parameters,
               "cuLaunchKernel(native canary write)", counters);
        CheckCuda(cuEventRecord(source.outbound_event, source.stream),
                  "cuEventRecord(native canary A)");
        ++counters->event_record_calls;
      }
      {
        CurrentContext current(target.context);
        CheckCuda(cuStreamWaitEvent(target.stream, source.outbound_event, 0),
                  "cuStreamWaitEvent(native canary A-to-B)");
        ++counters->stream_wait_event_calls;
        void* parameters[] = {&address, &sequence, &payload};
        Launch(arena, target, target.functions[kVerifyPayloadAndAck], parameters,
               "cuLaunchKernel(native canary verify/ack)", counters);
        CheckCuda(cuEventRecord(target.outbound_event, target.stream),
                  "cuEventRecord(native canary B)");
        ++counters->event_record_calls;
      }
      {
        CurrentContext current(source.context);
        CheckCuda(cuStreamWaitEvent(source.stream, target.outbound_event, 0),
                  "cuStreamWaitEvent(native canary B-to-A)");
        ++counters->stream_wait_event_calls;
        void* parameters[] = {&address, &sequence, &payload};
        Launch(arena, source, source.functions[kVerifyAck], parameters,
               "cuLaunchKernel(native canary verify ack)", counters);
      }
    }
    {
      CurrentContext current(source.context);
      CheckCuda(cuStreamSynchronize(source.stream),
                "cuStreamSynchronize(native canary event checkpoint A)");
      ++counters->stream_synchronize_calls;
      ++counters->event_completion_stream_sync_calls;
    }
    {
      CurrentContext current(target.context);
      CheckCuda(cuStreamSynchronize(target.stream),
                "cuStreamSynchronize(native canary event checkpoint B)");
      ++counters->stream_synchronize_calls;
      ++counters->event_completion_stream_sync_calls;
    }
    ++counters->event_completion_checkpoints;
    counters->event_generations_completed += batch_generations;
    batch_begin = batch_end + 1;
  }

  ControlEvidence evidence;
  {
    CurrentContext current(source.context);
    CheckCuda(cuMemcpyDtoH(&evidence, arena.address(), sizeof(evidence)),
              "cuMemcpyDtoH(native canary evidence)");
    ++counters->evidence_dtoh_calls;
  }
  const std::uint64_t expected_sequence = command.event_generations;
  const std::uint64_t expected_payload = PayloadFor(expected_sequence);
  const std::uint64_t expected_digest =
      DigestFor(expected_sequence, expected_payload);
  if (evidence.sequence != expected_sequence ||
      evidence.payload != expected_payload ||
      evidence.digest != expected_digest || evidence.mismatch_count != 0 ||
      evidence.ack_sequence != expected_sequence ||
      evidence.ack_digest != (expected_digest ^ kAckMask)) {
    throw std::runtime_error(
        "native canary observed stale or incorrect cross-Context data");
  }
  return evidence;
}

struct WeightHashEvidence {
  std::uint64_t unrestricted_hash = 0;
  std::uint64_t restricted_hash = 0;
  std::uint64_t expected_hash = 0;
};

WeightHashEvidence RunWeightCanary(const VmmArena& arena, SlotSet* slots,
                                   CUdeviceptr weights,
                                   HostAuditCounters* counters) {
  Slot& unrestricted = (*slots)[0];
  Slot& restricted = (*slots)[1];
  CUdeviceptr unrestricted_output =
      arena.address() + kWeightHashOutputOffset;
  CUdeviceptr restricted_output =
      unrestricted_output + sizeof(std::uint64_t);
  std::uint32_t elements = kWeightElements;
  const std::uint32_t blocks = (elements + 255U) / 256U;
  {
    CurrentContext current(unrestricted.context);
    void* initialize_parameters[] = {&weights, &elements};
    Launch(arena, unrestricted, unrestricted.functions[kInitializeWeights],
           initialize_parameters,
           "cuLaunchKernel(native canary initialize weights)", counters, blocks,
           256);
    CheckCuda(cuEventRecord(unrestricted.outbound_event, unrestricted.stream),
              "cuEventRecord(native canary immutable weights)");
    ++counters->event_record_calls;
    void* hash_parameters[] = {&weights, &elements, &unrestricted_output};
    Launch(arena, unrestricted, unrestricted.functions[kHashWeights],
           hash_parameters, "cuLaunchKernel(native canary hash weights A)",
           counters);
  }
  {
    CurrentContext current(restricted.context);
    CheckCuda(cuStreamWaitEvent(restricted.stream, unrestricted.outbound_event,
                                0),
              "cuStreamWaitEvent(native canary immutable weights)");
    ++counters->stream_wait_event_calls;
    void* hash_parameters[] = {&weights, &elements, &restricted_output};
    Launch(arena, restricted, restricted.functions[kHashWeights],
           hash_parameters, "cuLaunchKernel(native canary hash weights B)",
           counters);
    CheckCuda(cuStreamSynchronize(restricted.stream),
              "cuStreamSynchronize(native canary hash weights B)");
    ++counters->stream_synchronize_calls;
  }
  {
    CurrentContext current(unrestricted.context);
    CheckCuda(cuStreamSynchronize(unrestricted.stream),
              "cuStreamSynchronize(native canary hash weights A)");
    ++counters->stream_synchronize_calls;
  }

  WeightHashEvidence evidence;
  std::array<std::uint64_t, 2> hashes{};
  {
    CurrentContext current(unrestricted.context);
    CheckCuda(cuMemcpyDtoH(hashes.data(), unrestricted_output,
                          sizeof(hashes)),
              "cuMemcpyDtoH(native canary weight hashes)");
    ++counters->evidence_dtoh_calls;
  }
  evidence.unrestricted_hash = hashes[0];
  evidence.restricted_hash = hashes[1];
  for (std::uint64_t index = 0; index < kWeightElements; ++index) {
    evidence.expected_hash ^= WeightValueFor(index);
  }
  if (evidence.unrestricted_hash != evidence.expected_hash ||
      evidence.restricted_hash != evidence.expected_hash) {
    throw std::runtime_error(
        "native canary immutable weight hashes differ across Contexts");
  }
  return evidence;
}

constexpr std::size_t AlignUp(std::size_t value, std::size_t alignment) {
  if (alignment == 0 || value >
                            std::numeric_limits<std::size_t>::max() -
                                (alignment - 1)) {
    throw std::overflow_error("native canary alignment overflow");
  }
  return ((value + alignment - 1) / alignment) * alignment;
}

static_assert(AlignUp(3 * sizeof(std::uint32_t), kSmTimelineAlignment) == 16,
              "80-SM bitmap must not misalign the SM timeline");

std::uint32_t Popcount(const std::vector<std::uint32_t>& bitmap) {
  std::uint32_t result = 0;
  for (std::uint32_t word : bitmap) {
    result += static_cast<std::uint32_t>(__builtin_popcount(word));
  }
  return result;
}

void RequireBitmapInRange(const std::vector<std::uint32_t>& bitmap,
                          std::uint32_t physical_sm) {
  if (bitmap.empty()) throw std::runtime_error("native canary SM bitmap is empty");
  const std::uint32_t remainder = physical_sm % 32U;
  if (remainder != 0U) {
    const std::uint32_t mask = (1U << remainder) - 1U;
    if ((bitmap.back() & ~mask) != 0U) {
      throw std::runtime_error("native canary SM bitmap exceeds physical range");
    }
  }
}

struct SmEvidence {
  struct Timeline {
    std::uint64_t first_start = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t last_end = 0;
    std::uint32_t sink = 0;
    std::uint32_t reserved = 0;
  };

  std::vector<std::uint32_t> isolated_unrestricted;
  std::vector<std::uint32_t> isolated_restricted;
  std::vector<std::uint32_t> concurrent_unrestricted;
  std::vector<std::uint32_t> concurrent_restricted;
  std::vector<std::uint32_t> concurrent_intersection;
  std::array<Timeline, kBitmapCount> timelines{};
  std::uint32_t concurrent_start_gate = 0;
  std::uint32_t isolated_unrestricted_launch_blocks = 0;
  std::uint32_t isolated_restricted_launch_blocks = 0;
  std::uint32_t concurrent_launch_blocks_per_slot = 0;
  std::uint32_t unrestricted_max_active_blocks_per_sm = 0;
  std::uint32_t restricted_max_active_blocks_per_sm = 0;
};

static_assert(sizeof(SmEvidence::Timeline) == 24,
              "SM timeline evidence layout changed");

SmEvidence RunSmCanary(const CommandLine& command, std::uint32_t physical_sm,
                       const VmmArena& arena, SlotSet* slots,
                       const std::array<CUdeviceptr, kBitmapCount>& addresses,
                       std::size_t bitmap_bytes, std::size_t timeline_offset,
                       HostAuditCounters* counters) {
  Slot& unrestricted = (*slots)[0];
  Slot& restricted = (*slots)[1];
  if (unrestricted.actual_sm >
          std::numeric_limits<std::uint32_t>::max() / kIsolatedBlocksPerSm ||
      restricted.actual_sm >
          std::numeric_limits<std::uint32_t>::max() / kIsolatedBlocksPerSm) {
    throw std::overflow_error("native canary isolated SM block count overflow");
  }
  SmEvidence evidence;
  evidence.isolated_unrestricted_launch_blocks =
      unrestricted.actual_sm * kIsolatedBlocksPerSm;
  evidence.isolated_restricted_launch_blocks =
      restricted.actual_sm * kIsolatedBlocksPerSm;
  evidence.concurrent_launch_blocks_per_slot = kConcurrentBlocksPerSlot;
  if (evidence.concurrent_launch_blocks_per_slot == 0 ||
      static_cast<std::uint64_t>(evidence.concurrent_launch_blocks_per_slot) *
              2U >
          physical_sm) {
    throw std::runtime_error("native canary concurrent SM block bound failed");
  }
  auto query_occupancy = [&](Slot& slot, const char* operation) {
    CurrentContext current(slot.context);
    int max_active_blocks = 0;
    CheckCuda(cuOccupancyMaxActiveBlocksPerMultiprocessor(
                  &max_active_blocks, slot.functions[kSmBitmap], 32, 0),
              operation);
    ++counters->occupancy_query_calls;
    if (max_active_blocks <= 0) {
      throw std::runtime_error("native canary SM kernel has zero occupancy");
    }
    return static_cast<std::uint32_t>(max_active_blocks);
  };
  evidence.unrestricted_max_active_blocks_per_sm = query_occupancy(
      unrestricted, "cuOccupancyMaxActiveBlocksPerMultiprocessor(native canary A)");
  evidence.restricted_max_active_blocks_per_sm = query_occupancy(
      restricted, "cuOccupancyMaxActiveBlocksPerMultiprocessor(native canary B)");
  CUdeviceptr start_gate = arena.address() + kSmStartGateOffset;
  auto launch_bitmap = [&](Slot& slot, CUdeviceptr address,
                           std::uint32_t gate_bit, std::uint32_t gate_mask,
                           std::uint32_t blocks, const char* operation) {
    CUdeviceptr timeline = address + timeline_offset;
    if (address % alignof(std::uint32_t) != 0 ||
        timeline % kSmTimelineAlignment != 0 ||
        start_gate % alignof(std::uint32_t) != 0) {
      throw std::runtime_error("native canary SM evidence address is misaligned");
    }
    std::uint32_t iterations = command.sm_iterations;
    void* parameters[] = {&address, &timeline, &start_gate, &gate_bit,
                          &gate_mask, &iterations};
    CheckCuda(cuMemsetD8Async(address, 0, bitmap_bytes, slot.stream),
              "cuMemsetD8Async(native canary SM bitmap)");
    ++counters->memset_calls;
    CheckCuda(cuMemsetD8Async(timeline, 0, sizeof(SmEvidence::Timeline),
                              slot.stream),
              "cuMemsetD8Async(native canary SM timeline)");
    ++counters->memset_calls;
    CheckCuda(cuMemsetD8Async(timeline, 0xff, sizeof(std::uint64_t),
                              slot.stream),
              "cuMemsetD8Async(native canary SM timeline start)");
    ++counters->memset_calls;
    Launch(arena, slot, slot.functions[kSmBitmap], parameters, operation,
           counters, blocks, 32);
  };

  {
    CurrentContext current(unrestricted.context);
    CheckCuda(cuMemsetD8Async(start_gate, 0, sizeof(std::uint32_t),
                              unrestricted.stream),
              "cuMemsetD8Async(native canary isolated U gate)");
    ++counters->memset_calls;
    launch_bitmap(unrestricted, addresses[0], 1U, 1U,
                  evidence.isolated_unrestricted_launch_blocks,
                  "cuLaunchKernel(native canary isolated U SM)");
    CheckCuda(cuStreamSynchronize(unrestricted.stream),
              "cuStreamSynchronize(native canary isolated U SM)");
    ++counters->stream_synchronize_calls;
  }
  {
    CurrentContext current(restricted.context);
    CheckCuda(cuMemsetD8Async(start_gate, 0, sizeof(std::uint32_t),
                              restricted.stream),
              "cuMemsetD8Async(native canary isolated R gate)");
    ++counters->memset_calls;
    launch_bitmap(restricted, addresses[1], 1U, 1U,
                  evidence.isolated_restricted_launch_blocks,
                  "cuLaunchKernel(native canary isolated R SM)");
    CheckCuda(cuStreamSynchronize(restricted.stream),
              "cuStreamSynchronize(native canary isolated R SM)");
    ++counters->stream_synchronize_calls;
  }
  {
    CurrentContext current(unrestricted.context);
    CheckCuda(cuMemsetD8Async(start_gate, 0, sizeof(std::uint32_t),
                              unrestricted.stream),
              "cuMemsetD8Async(native canary concurrent gate)");
    ++counters->memset_calls;
    CheckCuda(cuStreamSynchronize(unrestricted.stream),
              "cuStreamSynchronize(native canary concurrent gate)");
    ++counters->stream_synchronize_calls;
    launch_bitmap(unrestricted, addresses[2], 1U, 3U,
                  evidence.concurrent_launch_blocks_per_slot,
                  "cuLaunchKernel(native canary concurrent U SM)");
  }
  {
    CurrentContext current(restricted.context);
    launch_bitmap(restricted, addresses[3], 2U, 3U,
                  evidence.concurrent_launch_blocks_per_slot,
                  "cuLaunchKernel(native canary concurrent R SM)");
  }
  {
    CurrentContext current(unrestricted.context);
    CheckCuda(cuStreamSynchronize(unrestricted.stream),
              "cuStreamSynchronize(native canary concurrent U SM)");
    ++counters->stream_synchronize_calls;
  }
  {
    CurrentContext current(restricted.context);
    CheckCuda(cuStreamSynchronize(restricted.stream),
              "cuStreamSynchronize(native canary concurrent R SM)");
    ++counters->stream_synchronize_calls;
  }

  const std::size_t words = bitmap_bytes / sizeof(std::uint32_t);
  std::array<std::vector<std::uint32_t>*, kBitmapCount> destinations = {
      &evidence.isolated_unrestricted, &evidence.isolated_restricted,
      &evidence.concurrent_unrestricted, &evidence.concurrent_restricted};
  {
    CurrentContext current(unrestricted.context);
    for (std::size_t index = 0; index < kBitmapCount; ++index) {
      destinations[index]->assign(words, 0);
      CheckCuda(cuMemcpyDtoH(destinations[index]->data(), addresses[index],
                            bitmap_bytes),
                "cuMemcpyDtoH(native canary SM bitmap)");
      ++counters->evidence_dtoh_calls;
      CheckCuda(cuMemcpyDtoH(&evidence.timelines[index],
                            addresses[index] + timeline_offset,
                            sizeof(SmEvidence::Timeline)),
                "cuMemcpyDtoH(native canary SM timeline)");
      ++counters->evidence_dtoh_calls;
    }
    CheckCuda(cuMemcpyDtoH(&evidence.concurrent_start_gate, start_gate,
                          sizeof(evidence.concurrent_start_gate)),
              "cuMemcpyDtoH(native canary concurrent gate)");
    ++counters->evidence_dtoh_calls;
  }
  for (const auto* bitmap : destinations) {
    RequireBitmapInRange(*bitmap, physical_sm);
  }
  if (Popcount(evidence.isolated_unrestricted) != unrestricted.actual_sm ||
      Popcount(evidence.isolated_restricted) != restricted.actual_sm ||
      Popcount(evidence.concurrent_unrestricted) == 0 ||
      Popcount(evidence.concurrent_unrestricted) >
          evidence.concurrent_launch_blocks_per_slot ||
      Popcount(evidence.concurrent_restricted) == 0 ||
      Popcount(evidence.concurrent_restricted) >
          evidence.concurrent_launch_blocks_per_slot ||
      evidence.concurrent_start_gate != 3U) {
    throw std::runtime_error("native canary SM bitmap contradicts affinity");
  }
  for (const SmEvidence::Timeline& timeline : evidence.timelines) {
    if (timeline.first_start == std::numeric_limits<std::uint64_t>::max() ||
        timeline.last_end <= timeline.first_start) {
      throw std::runtime_error("native canary SM timeline is invalid");
    }
  }
  const std::uint64_t overlap_begin =
      std::max(evidence.timelines[2].first_start,
               evidence.timelines[3].first_start);
  const std::uint64_t overlap_end =
      std::min(evidence.timelines[2].last_end,
               evidence.timelines[3].last_end);
  if (overlap_end <= overlap_begin) {
    throw std::runtime_error(
        "native canary concurrent Context intervals did not overlap");
  }
  evidence.concurrent_intersection.assign(words, 0);
  for (std::size_t index = 0; index < words; ++index) {
    evidence.concurrent_intersection[index] =
        evidence.concurrent_unrestricted[index] &
        evidence.concurrent_restricted[index];
  }
  return evidence;
}

std::string BitmapJson(const std::vector<std::uint32_t>& bitmap) {
  std::ostringstream output;
  output << '[';
  for (std::size_t index = 0; index < bitmap.size(); ++index) {
    if (index != 0) output << ',';
    output << bitmap[index];
  }
  output << ']';
  return output.str();
}

std::string FunctionHandlesJson(const Slot& slot) {
  std::ostringstream output;
  output << '[';
  for (std::size_t index = 0; index < slot.functions.size(); ++index) {
    if (index != 0) output << ',';
    output << HandleValue(slot.functions[index]);
  }
  output << ']';
  return output.str();
}

std::string SuccessJson(const CommandLine& command, const char* device_name,
                        int driver_version, std::uint32_t physical_sm,
                        const SlotSet& slots, const VmmArena& arena,
                        const ControlEvidence& control,
                        const WeightHashEvidence& weights,
                        const SmEvidence& sm_evidence,
                        const HostAuditCounters& counters) {
  std::ostringstream output;
  output << "{\"configuration\":{\"event_generations\":"
         << command.event_generations << ",\"restricted_sm_requested\":"
         << command.restricted_sm << ",\"sm_iterations\":"
         << command.sm_iterations
         << ",\"timeout_enforced_by_outer_runner\":true}"
         << ",\"coverage\":{\"event\":true,\"module\":true,\"sm\":true"
         << ",\"timing_cupti_nsight\":false,\"vmm\":true}"
         << ",\"device\":{\"driver_version\":"
         << driver_version << ",\"name\":" << JsonString(device_name)
         << ",\"ordinal\":" << command.device << ",\"physical_sm\":"
         << physical_sm << "},\"event\":{\"event_record_calls\":"
         << counters.event_record_calls << ",\"generations_completed\":"
         << counters.event_generations_completed
         << ",\"completion_confirmed_only_after_sync\":true"
         << ",\"completion_checkpoint_count\":"
         << counters.event_completion_checkpoints
         << ",\"completion_interval_generations\":"
         << kEventCompletionInterval << ",\"completion_stream_sync_calls\":"
         << counters.event_completion_stream_sync_calls
         << ",\"dependency_order\":\"A_to_B_to_A\",\"event_pool_size\":2"
         << ",\"generation_reuse\":true"
         << ",\"mismatch_count\":"
         << control.mismatch_count << ",\"stream_wait_event_calls\":"
         << counters.stream_wait_event_calls << "},\"formal_gate_complete\":false"
         << ",\"host_audit\":{\"context_creations\":"
         << counters.context_creations << ",\"event_creations\":"
         << counters.event_creations << ",\"evidence_dtoh_calls\":"
         << counters.evidence_dtoh_calls << ",\"function_lookup_calls\":"
         << counters.function_lookup_calls << ",\"kernel_launch_calls\":"
         << counters.kernel_launch_calls << ",\"memset_calls\":"
         << counters.memset_calls << ",\"module_load_calls\":"
         << counters.module_load_calls << ",\"stream_creations\":"
         << counters.stream_creations << ",\"stream_synchronize_calls\":"
         << counters.stream_synchronize_calls
         << ",\"occupancy_query_calls\":" << counters.occupancy_query_calls
         << ",\"vmm_consumer_registrations\":"
         << counters.vmm_consumer_registrations << "},\"module\":{"
         << "\"deployment_module_load_calls\":"
         << counters.module_load_calls
         << ",\"distinct_function_handles\":true"
         << ",\"distinct_module_handles\":true"
         << ",\"image_fnv1a64\":" << Fnv1a64(kCanaryPtx)
         << ",\"image_kind\":\"embedded_ptx_sm70\""
         << ",\"module_load_calls_during_canaries\":"
         << counters.module_load_calls_during_canaries
         << ",\"same_image\":true},\"passed\":true"
         << ",\"schema_version\":1"
         << ",\"scope\":\"vmm_event_module_sm_v1\",\"slots\":[";
  for (std::size_t index = 0; index < 2; ++index) {
    if (index != 0) output << ',';
    const Slot& slot = slots[index];
    output << "{\"actual_sm\":" << slot.actual_sm
           << ",\"context_handle\":" << HandleValue(slot.context)
           << ",\"event_handle\":" << HandleValue(slot.outbound_event)
           << ",\"function_handles\":" << FunctionHandlesJson(slot)
           << ",\"module_handle\":" << HandleValue(slot.module)
           << ",\"name\":" << JsonString(slot.name)
           << ",\"requested_sm\":" << slot.requested_sm
           << ",\"restricted\":" << (slot.restricted ? "true" : "false")
           << ",\"stream_handle\":" << HandleValue(slot.stream)
           << ",\"vmm_virtual_address\":" << arena.address() << '}';
  }
  output << "],\"sm\":{\"concurrent_block_policy\":"
         << "\"one_warp_block_per_slot\""
         << ",\"concurrent_launch_blocks_per_slot\":"
         << sm_evidence.concurrent_launch_blocks_per_slot
         << ",\"concurrent_total_launch_blocks\":"
         << 2U * sm_evidence.concurrent_launch_blocks_per_slot
         << ",\"concurrent\":[{\"bitmap\":"
         << BitmapJson(sm_evidence.concurrent_unrestricted)
         << ",\"first_start_globaltimer\":"
         << sm_evidence.timelines[2].first_start
         << ",\"last_end_globaltimer\":"
         << sm_evidence.timelines[2].last_end
         << ",\"observed_sm\":"
         << Popcount(sm_evidence.concurrent_unrestricted)
         << ",\"launch_blocks\":"
         << sm_evidence.concurrent_launch_blocks_per_slot
         << ",\"max_active_blocks_per_sm\":"
         << sm_evidence.unrestricted_max_active_blocks_per_sm
         << ",\"slot\":\"A\"},{\"bitmap\":"
         << BitmapJson(sm_evidence.concurrent_restricted)
         << ",\"first_start_globaltimer\":"
         << sm_evidence.timelines[3].first_start
         << ",\"last_end_globaltimer\":"
         << sm_evidence.timelines[3].last_end
         << ",\"observed_sm\":"
         << Popcount(sm_evidence.concurrent_restricted)
         << ",\"launch_blocks\":"
         << sm_evidence.concurrent_launch_blocks_per_slot
         << ",\"max_active_blocks_per_sm\":"
         << sm_evidence.restricted_max_active_blocks_per_sm
         << ",\"slot\":\"B\"}],\"device_start_gate_mask\":"
         << sm_evidence.concurrent_start_gate
         << ",\"globaltimer_intervals_overlap\":true"
         << ",\"intersection_bitmap\":"
         << BitmapJson(sm_evidence.concurrent_intersection)
         << ",\"intersection_sm\":"
         << Popcount(sm_evidence.concurrent_intersection)
         << ",\"isolated\":[{\"bitmap\":"
         << BitmapJson(sm_evidence.isolated_unrestricted)
         << ",\"observed_sm\":"
         << Popcount(sm_evidence.isolated_unrestricted)
         << ",\"launch_blocks\":"
         << sm_evidence.isolated_unrestricted_launch_blocks
         << ",\"slot\":\"A\"},{\"bitmap\":"
         << BitmapJson(sm_evidence.isolated_restricted)
         << ",\"observed_sm\":"
         << Popcount(sm_evidence.isolated_restricted)
         << ",\"launch_blocks\":"
         << sm_evidence.isolated_restricted_launch_blocks
         << ",\"slot\":\"B\"}]},\"vmm\":{\"ack_digest\":"
         << control.ack_digest << ",\"ack_sequence\":"
         << control.ack_sequence << ",\"consumer_count\":2"
         << ",\"digest\":" << control.digest
         << ",\"evidence_dtoh_operations\":"
         << counters.evidence_dtoh_calls
         << ",\"granularity\":" << arena.granularity()
         << ",\"mapped_bytes\":" << arena.bytes()
         << ",\"mismatch_count\":" << control.mismatch_count
         << ",\"payload\":" << control.payload
         << ",\"physical_allocation_identity\":"
         << arena.allocation_identity() << ",\"same_virtual_address\":true"
         << ",\"sequence\":" << control.sequence
         << ",\"switch_window_copy_operations\":"
         << counters.switch_window_copy_operations
         << ",\"virtual_address\":" << arena.address()
         << "},\"weight\":{\"bytes\":" << kWeightBytes
         << ",\"copy_operations\":"
         << counters.switch_window_copy_operations
         << ",\"elements\":" << kWeightElements
         << ",\"expected_hash\":" << weights.expected_hash
         << ",\"immutable_after_initialization\":true"
         << ",\"restricted_hash\":" << weights.restricted_hash
         << ",\"unrestricted_hash\":" << weights.unrestricted_hash
         << "}}\n";
  return output.str();
}

enum TimingFunctionIndex : std::size_t {
  kTimingSameStart = 0,
  kTimingDelaySame = 1,
  kTimingSameEnd = 2,
  kTimingCrossPrefixEnd = 3,
  kTimingDelayCross = 4,
  kTimingCrossSuffixStart = 5,
  kTimingFunctionCount = 6,
};

constexpr std::array<const char*, kTimingFunctionCount> kTimingFunctionNames = {
    "costm_timing_same_start",       "costm_timing_delay_same",
    "costm_timing_same_end",         "costm_timing_cross_prefix_end",
    "costm_timing_delay_cross",      "costm_timing_cross_suffix_start"};

struct TimingSlot {
  std::string name;
  bool restricted = false;
  std::uint32_t requested_sm = 0;
  std::uint32_t actual_sm = 0;
  CUcontext context = nullptr;
  CUstream stream = nullptr;
  CUevent outbound_event = nullptr;
  CUmodule module = nullptr;
  std::array<CUfunction, kTimingFunctionCount> functions{};
};

void DestroyTimingSlotNoexcept(TimingSlot* slot) noexcept {
  if (slot == nullptr || slot->context == nullptr) return;
  if (cuCtxPushCurrent(slot->context) == CUDA_SUCCESS) {
    if (slot->stream != nullptr) cuStreamSynchronize(slot->stream);
    if (slot->outbound_event != nullptr) cuEventDestroy(slot->outbound_event);
    if (slot->module != nullptr) cuModuleUnload(slot->module);
    if (slot->stream != nullptr) cuStreamDestroy(slot->stream);
    CUcontext popped = nullptr;
    cuCtxPopCurrent(&popped);
  }
  cuCtxDestroy(slot->context);
  slot->context = nullptr;
}

class TimingSlotSet {
 public:
  TimingSlotSet() = default;
  TimingSlotSet(const TimingSlotSet&) = delete;
  TimingSlotSet& operator=(const TimingSlotSet&) = delete;
  ~TimingSlotSet() {
    DestroyTimingSlotNoexcept(&slots_[1]);
    DestroyTimingSlotNoexcept(&slots_[0]);
  }

  TimingSlot& operator[](std::size_t index) { return slots_.at(index); }
  const TimingSlot& operator[](std::size_t index) const {
    return slots_.at(index);
  }

 private:
  std::array<TimingSlot, 2> slots_{};
};

struct TimingAuditCounters {
  std::uint64_t context_creations = 0;
  std::uint64_t stream_creations = 0;
  std::uint64_t event_creations = 0;
  std::uint64_t module_load_calls = 0;
  std::uint64_t function_lookup_calls = 0;
  std::uint64_t kernel_launch_calls = 0;
  std::uint64_t event_record_calls = 0;
  std::uint64_t stream_wait_event_calls = 0;
  std::uint64_t stream_synchronize_calls = 0;
  std::uint64_t memset_calls = 0;
  std::uint64_t evidence_dtoh_calls = 0;
  std::uint64_t vmm_consumer_registrations = 0;
  std::uint64_t measurement_context_push_calls = 0;
  std::uint64_t measurement_context_pop_calls = 0;
};

struct TimingContextApiDuration {
  std::uint64_t push_ns = 0;
  std::uint64_t pop_ns = 0;
};

struct TimingHostSample {
  TimingContextApiDuration same;
  TimingContextApiDuration cross_prefix;
  TimingContextApiDuration cross_suffix;
  TimingContextApiDuration reverse;
};

std::uint64_t HostNowNanoseconds() {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

class TimedCurrentContext {
 public:
  TimedCurrentContext(CUcontext context, TimingContextApiDuration* duration,
                      TimingAuditCounters* counters)
      : context_(context), duration_(duration), counters_(counters) {
    if (context_ == nullptr || duration_ == nullptr || counters_ == nullptr) {
      throw std::invalid_argument(
          "timed Context scope requires live audit storage");
    }
    const std::uint64_t start = HostNowNanoseconds();
    CheckCuda(cuCtxPushCurrent(context_),
              "cuCtxPushCurrent(native timing sample)");
    const std::uint64_t end = HostNowNanoseconds();
    duration_->push_ns = end - start;
    ++counters_->measurement_context_push_calls;
  }

  TimedCurrentContext(const TimedCurrentContext&) = delete;
  TimedCurrentContext& operator=(const TimedCurrentContext&) = delete;

  ~TimedCurrentContext() {
    const std::uint64_t start = HostNowNanoseconds();
    CUcontext popped = nullptr;
    const CUresult status = cuCtxPopCurrent(&popped);
    const std::uint64_t end = HostNowNanoseconds();
    if (status != CUDA_SUCCESS || popped != context_) std::terminate();
    duration_->pop_ns = end - start;
    ++counters_->measurement_context_pop_calls;
  }

 private:
  CUcontext context_ = nullptr;
  TimingContextApiDuration* duration_ = nullptr;
  TimingAuditCounters* counters_ = nullptr;
};

void CreateTimingSlot(TimingSlot* slot, CUdevice device, const char* name,
                      bool restricted, std::uint32_t requested_sm,
                      TimingAuditCounters* counters) {
  slot->name = name;
  slot->restricted = restricted;
  slot->requested_sm = requested_sm;
  CUexecAffinityParam affinity{};
  affinity.type = CU_EXEC_AFFINITY_TYPE_SM_COUNT;
  affinity.param.smCount.val = requested_sm;
  CheckCuda(cuCtxCreate_v3(&slot->context, restricted ? &affinity : nullptr,
                           restricted ? 1 : 0, CU_CTX_SCHED_AUTO, device),
            "cuCtxCreate_v3(native timing canary)");
  ++counters->context_creations;
  bool current = true;
  try {
    CUexecAffinityParam actual{};
    actual.type = CU_EXEC_AFFINITY_TYPE_SM_COUNT;
    CheckCuda(cuCtxGetExecAffinity(&actual, CU_EXEC_AFFINITY_TYPE_SM_COUNT),
              "cuCtxGetExecAffinity(native timing canary)");
    slot->actual_sm = actual.param.smCount.val;
    CheckCuda(cuStreamCreate(&slot->stream, CU_STREAM_NON_BLOCKING),
              "cuStreamCreate(native timing canary)");
    ++counters->stream_creations;
    CheckCuda(cuEventCreate(&slot->outbound_event, CU_EVENT_DISABLE_TIMING),
              "cuEventCreate(native timing canary)");
    ++counters->event_creations;
    CheckCuda(cuModuleLoadData(&slot->module, kTimingPtx),
              "cuModuleLoadData(native timing canary)");
    ++counters->module_load_calls;
    for (std::size_t index = 0; index < kTimingFunctionCount; ++index) {
      CheckCuda(cuModuleGetFunction(&slot->functions[index], slot->module,
                                    kTimingFunctionNames[index]),
                "cuModuleGetFunction(native timing canary)");
      ++counters->function_lookup_calls;
    }
    CUcontext popped = nullptr;
    CheckCuda(cuCtxPopCurrent(&popped),
              "cuCtxPopCurrent(native timing canary create)");
    current = false;
    if (popped != slot->context) {
      throw std::runtime_error(
          "native timing canary context stack changed during creation");
    }
  } catch (...) {
    if (current) {
      CUcontext popped = nullptr;
      cuCtxPopCurrent(&popped);
    }
    DestroyTimingSlotNoexcept(slot);
    throw;
  }
}

void RequireTimingSlotContract(const TimingSlotSet& slots,
                               std::uint32_t physical_sm) {
  const TimingSlot& unrestricted = slots[0];
  const TimingSlot& restricted = slots[1];
  if (unrestricted.context == nullptr || restricted.context == nullptr ||
      unrestricted.context == restricted.context ||
      unrestricted.actual_sm != physical_sm || restricted.actual_sm == 0 ||
      restricted.actual_sm >= physical_sm || unrestricted.stream == nullptr ||
      restricted.stream == nullptr ||
      unrestricted.module == nullptr || restricted.module == nullptr ||
      unrestricted.module == restricted.module) {
    throw std::runtime_error("native timing canary Context contract failed");
  }
  for (std::size_t index = 0; index < kTimingFunctionCount; ++index) {
    if (unrestricted.functions[index] == nullptr ||
        restricted.functions[index] == nullptr ||
        unrestricted.functions[index] == restricted.functions[index]) {
      throw std::runtime_error(
          "native timing canary function handles are not Context-local");
    }
  }
}

void LaunchTiming(const VmmArena& arena, TimingSlot& slot,
                  CUfunction function, void** parameters,
                  const char* operation, TimingAuditCounters* counters) {
  arena.AssertConsumerCanLaunch(slot.context, slot.stream);
  CheckCuda(cuLaunchKernel(function, 1, 1, 1, 1, 1, 1, 0, slot.stream,
                           parameters, nullptr),
            operation);
  ++counters->kernel_launch_calls;
}

struct TimingDeviceSample {
  std::uint64_t same_start = 0;
  std::uint64_t same_end = 0;
  std::uint64_t cross_prefix_end = 0;
  std::uint64_t cross_suffix_start = 0;
  std::uint64_t same_sink = 0;
  std::uint64_t cross_sink = 0;
};

static_assert(sizeof(TimingDeviceSample) == 6 * sizeof(std::uint64_t),
              "native timing sample layout changed");

std::string TimingSuccessJson(
    const CommandLine& command, const char* device_name, int driver_version,
    std::uint32_t physical_sm, const TimingSlotSet& slots,
    const VmmArena& arena, const std::vector<TimingDeviceSample>& samples,
    const std::vector<TimingHostSample>& host_samples,
    const TimingAuditCounters& counters) {
  if (host_samples.size() != samples.size()) {
    throw std::logic_error("native timing host/device sample counts differ");
  }
  std::ostringstream output;
  output << "{\"configuration\":{\"delay_ns\":[0,50000,200000]"
         << ",\"formal_delays\":true,\"repeats_per_delay\":"
         << command.timing_repeats << ",\"sample_count\":"
         << samples.size()
         << ",\"timeout_enforced_by_outer_runner\":true}"
         << ",\"coverage\":{\"timing\":\"raw\"}"
         << ",\"device\":{\"driver_version\":" << driver_version
         << ",\"name\":" << JsonString(device_name)
         << ",\"ordinal\":" << command.device
         << ",\"physical_sm\":" << physical_sm << '}'
         << ",\"formal_configuration\":true"
         << ",\"formal_gate_complete\":false"
         << ",\"host_audit\":{\"context_creations\":"
         << counters.context_creations << ",\"event_creations\":"
         << counters.event_creations << ",\"event_record_calls\":"
         << counters.event_record_calls << ",\"evidence_dtoh_calls\":"
         << counters.evidence_dtoh_calls << ",\"function_lookup_calls\":"
         << counters.function_lookup_calls << ",\"kernel_launch_calls\":"
         << counters.kernel_launch_calls << ",\"memset_calls\":"
         << counters.memset_calls << ",\"module_load_calls\":"
         << counters.module_load_calls << ",\"stream_creations\":"
         << counters.stream_creations << ",\"stream_synchronize_calls\":"
         << counters.stream_synchronize_calls
         << ",\"measurement_context_pop_calls\":"
         << counters.measurement_context_pop_calls
         << ",\"measurement_context_push_calls\":"
         << counters.measurement_context_push_calls
         << ",\"stream_wait_event_calls\":"
         << counters.stream_wait_event_calls
         << ",\"vmm_consumer_registrations\":"
         << counters.vmm_consumer_registrations << '}'
         << ",\"kernel_names\":[";
  for (std::size_t index = 0; index < kTimingFunctionNames.size(); ++index) {
    if (index != 0) output << ',';
    output << JsonString(kTimingFunctionNames[index]);
  }
  output << "]"
         << ",\"mode\":\"timing\",\"module\":{\"image_fnv1a64\":"
         << Fnv1a64(kTimingPtx)
         << ",\"image_kind\":\"embedded_ptx_sm70\"}"
         << ",\"passed\":true,\"samples\":[";
  std::size_t sample_index = 0;
  for (std::size_t delay_index = 0;
       delay_index < kFormalTimingDelaysNs.size(); ++delay_index) {
    for (std::uint32_t repeat = 0; repeat < command.timing_repeats;
         ++repeat, ++sample_index) {
      if (sample_index != 0) output << ',';
      const TimingDeviceSample& sample = samples.at(sample_index);
      const TimingHostSample& host = host_samples.at(sample_index);
      output << "{\"cross_context\":{\"prefix_context_handle\":"
             << HandleValue(slots[1].context)
             << ",\"prefix_end_globaltimer\":" << sample.cross_prefix_end
             << ",\"prefix_stream_handle\":"
             << HandleValue(slots[1].stream)
             << ",\"suffix_context_handle\":"
             << HandleValue(slots[0].context)
             << ",\"suffix_start_globaltimer\":"
             << sample.cross_suffix_start
             << ",\"suffix_stream_handle\":"
             << HandleValue(slots[0].stream) << '}'
             << ",\"delay_index\":" << delay_index
             << ",\"delay_ns\":" << kFormalTimingDelaysNs[delay_index]
             << ",\"host_context_api_ns\":{"
                "\"cross_prefix\":{\"pop\":"
             << host.cross_prefix.pop_ns << ",\"push\":"
             << host.cross_prefix.push_ns
             << "},\"cross_suffix\":{\"pop\":"
             << host.cross_suffix.pop_ns << ",\"push\":"
             << host.cross_suffix.push_ns
             << "},\"reverse\":{\"pop\":" << host.reverse.pop_ns
             << ",\"push\":" << host.reverse.push_ns
             << "},\"same\":{\"pop\":" << host.same.pop_ns
             << ",\"push\":" << host.same.push_ns << "}}"
             << ",\"repeat\":" << repeat
             << ",\"same_context\":{\"context_handle\":"
             << HandleValue(slots[0].context)
             << ",\"end_globaltimer\":" << sample.same_end
             << ",\"start_globaltimer\":" << sample.same_start
             << ",\"stream_handle\":" << HandleValue(slots[0].stream)
             << "},\"sequence\":" << sample_index << '}';
    }
  }
  output << "],\"schema_version\":1,\"scope\":\"timing_nsight_raw_v1\""
         << ",\"slots\":[";
  for (std::size_t index = 0; index < 2; ++index) {
    if (index != 0) output << ',';
    const TimingSlot& slot = slots[index];
    output << "{\"actual_sm\":" << slot.actual_sm
           << ",\"context_handle\":" << HandleValue(slot.context)
           << ",\"event_handle\":" << HandleValue(slot.outbound_event)
           << ",\"function_handles\":[";
    for (std::size_t function = 0; function < slot.functions.size(); ++function) {
      if (function != 0) output << ',';
      output << HandleValue(slot.functions[function]);
    }
    output << "]"
           << ",\"module_handle\":" << HandleValue(slot.module)
           << ",\"name\":" << JsonString(slot.name)
           << ",\"requested_sm\":" << slot.requested_sm
           << ",\"restricted\":"
           << (slot.restricted ? "true" : "false")
           << ",\"stream_handle\":" << HandleValue(slot.stream)
           << ",\"vmm_virtual_address\":" << arena.address() << '}';
  }
  output << "],\"vmm\":{\"consumer_count\":2,\"granularity\":"
         << arena.granularity() << ",\"mapped_bytes\":" << arena.bytes()
         << ",\"physical_allocation_identity\":"
         << arena.allocation_identity()
         << ",\"same_virtual_address\":true,\"virtual_address\":"
         << arena.address() << "}}\n";
  return output.str();
}

int RunTiming(const CommandLine& command) {
  CheckCuda(cuInit(0), "cuInit(native timing canary)");
  int device_count = 0;
  CheckCuda(cuDeviceGetCount(&device_count),
            "cuDeviceGetCount(native timing canary)");
  if (command.device < 0 || command.device >= device_count) {
    throw std::invalid_argument("CUDA device ordinal is out of range");
  }
  CUdevice device = 0;
  CheckCuda(cuDeviceGet(&device, command.device),
            "cuDeviceGet(native timing canary)");
  int physical_sm_value = 0;
  CheckCuda(cuDeviceGetAttribute(&physical_sm_value,
                                 CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                                 device),
            "cuDeviceGetAttribute(native timing SM count)");
  if (physical_sm_value <= 1 ||
      command.restricted_sm >= static_cast<std::uint32_t>(physical_sm_value)) {
    throw std::invalid_argument(
        "restricted SM count must be below the physical SM count");
  }
  const std::uint32_t physical_sm =
      static_cast<std::uint32_t>(physical_sm_value);
  int driver_version = 0;
  CheckCuda(cuDriverGetVersion(&driver_version),
            "cuDriverGetVersion(native timing canary)");
  char device_name[256]{};
  CheckCuda(cuDeviceGetName(device_name, sizeof(device_name), device),
            "cuDeviceGetName(native timing canary)");

  TimingAuditCounters counters;
  TimingSlotSet slots;
  CreateTimingSlot(&slots[0], device, "U", false, physical_sm, &counters);
  CreateTimingSlot(&slots[1], device, "R", true, command.restricted_sm,
                   &counters);
  RequireTimingSlotContract(slots, physical_sm);

  const std::size_t sample_count =
      kFormalTimingDelaysNs.size() * command.timing_repeats;
  if (sample_count >
      std::numeric_limits<std::size_t>::max() / sizeof(TimingDeviceSample)) {
    throw std::overflow_error("native timing sample arena size overflow");
  }
  const std::size_t evidence_bytes = sample_count * sizeof(TimingDeviceSample);
  std::vector<TimingHostSample> host_samples(sample_count);
  VmmArena arena = VmmArena::Create(device, evidence_bytes);
  for (std::size_t index = 0; index < 2; ++index) {
    arena.RegisterConsumer(slots[index].context, slots[index].stream);
    ++counters.vmm_consumer_registrations;
  }
  arena.OpenSubmissions();
  {
    CurrentContext current(slots[0].context);
    CheckCuda(cuMemsetD8Async(arena.address(), 0, evidence_bytes,
                              slots[0].stream),
              "cuMemsetD8Async(native timing evidence)");
    ++counters.memset_calls;
    CheckCuda(cuStreamSynchronize(slots[0].stream),
              "cuStreamSynchronize(native timing evidence)");
    ++counters.stream_synchronize_calls;
  }

  std::size_t sample_index = 0;
  for (std::uint64_t delay_ns : kFormalTimingDelaysNs) {
    for (std::uint32_t repeat = 0; repeat < command.timing_repeats;
         ++repeat, ++sample_index) {
      const CUdeviceptr base =
          arena.address() + sample_index * sizeof(TimingDeviceSample);
      CUdeviceptr same_start = base + offsetof(TimingDeviceSample, same_start);
      CUdeviceptr same_end = base + offsetof(TimingDeviceSample, same_end);
      CUdeviceptr cross_prefix_end =
          base + offsetof(TimingDeviceSample, cross_prefix_end);
      CUdeviceptr cross_suffix_start =
          base + offsetof(TimingDeviceSample, cross_suffix_start);
      CUdeviceptr same_sink = base + offsetof(TimingDeviceSample, same_sink);
      CUdeviceptr cross_sink = base + offsetof(TimingDeviceSample, cross_sink);
      {
        TimedCurrentContext current(slots[0].context,
                                    &host_samples[sample_index].same,
                                    &counters);
        void* start_parameters[] = {&same_start};
        LaunchTiming(arena, slots[0],
                     slots[0].functions[kTimingSameStart], start_parameters,
                     "cuLaunchKernel(timing same_start)", &counters);
        void* delay_parameters[] = {&delay_ns, &same_sink};
        LaunchTiming(arena, slots[0],
                     slots[0].functions[kTimingDelaySame], delay_parameters,
                     "cuLaunchKernel(timing delay_same)", &counters);
        void* end_parameters[] = {&same_end};
        LaunchTiming(arena, slots[0], slots[0].functions[kTimingSameEnd],
                     end_parameters, "cuLaunchKernel(timing same_end)",
                     &counters);
        CheckCuda(cuEventRecord(slots[0].outbound_event, slots[0].stream),
                  "cuEventRecord(timing same chain)");
        ++counters.event_record_calls;
      }
      {
        TimedCurrentContext current(slots[1].context,
                                    &host_samples[sample_index].cross_prefix,
                                    &counters);
        CheckCuda(cuStreamWaitEvent(slots[1].stream,
                                    slots[0].outbound_event, 0),
                  "cuStreamWaitEvent(timing U-to-R serialization)");
        ++counters.stream_wait_event_calls;
        void* prefix_parameters[] = {&cross_prefix_end};
        LaunchTiming(arena, slots[1],
                     slots[1].functions[kTimingCrossPrefixEnd],
                     prefix_parameters,
                     "cuLaunchKernel(timing cross_prefix_end)", &counters);
        CheckCuda(cuEventRecord(slots[1].outbound_event, slots[1].stream),
                  "cuEventRecord(timing cross prefix)");
        ++counters.event_record_calls;
      }
      {
        TimedCurrentContext current(slots[0].context,
                                    &host_samples[sample_index].cross_suffix,
                                    &counters);
        CheckCuda(cuStreamWaitEvent(slots[0].stream,
                                    slots[1].outbound_event, 0),
                  "cuStreamWaitEvent(timing R-to-U handoff)");
        ++counters.stream_wait_event_calls;
        void* delay_parameters[] = {&delay_ns, &cross_sink};
        LaunchTiming(arena, slots[0],
                     slots[0].functions[kTimingDelayCross], delay_parameters,
                     "cuLaunchKernel(timing delay_cross)", &counters);
        void* suffix_parameters[] = {&cross_suffix_start};
        LaunchTiming(arena, slots[0],
                     slots[0].functions[kTimingCrossSuffixStart],
                     suffix_parameters,
                     "cuLaunchKernel(timing cross_suffix_start)", &counters);
        CheckCuda(cuEventRecord(slots[0].outbound_event, slots[0].stream),
                  "cuEventRecord(timing cross suffix)");
        ++counters.event_record_calls;
      }
      {
        TimedCurrentContext current(slots[1].context,
                                    &host_samples[sample_index].reverse,
                                    &counters);
        CheckCuda(cuStreamWaitEvent(slots[1].stream,
                                    slots[0].outbound_event, 0),
                  "cuStreamWaitEvent(timing reverse dependency)");
        ++counters.stream_wait_event_calls;
      }
    }
  }
  {
    CurrentContext current(slots[1].context);
    CheckCuda(cuStreamSynchronize(slots[1].stream),
              "cuStreamSynchronize(native timing R)");
    ++counters.stream_synchronize_calls;
  }
  {
    CurrentContext current(slots[0].context);
    CheckCuda(cuStreamSynchronize(slots[0].stream),
              "cuStreamSynchronize(native timing U)");
    ++counters.stream_synchronize_calls;
  }

  std::vector<TimingDeviceSample> evidence(sample_count);
  {
    CurrentContext current(slots[0].context);
    CheckCuda(cuMemcpyDtoH(evidence.data(), arena.address(), evidence_bytes),
              "cuMemcpyDtoH(native timing evidence)");
    ++counters.evidence_dtoh_calls;
  }
  for (const TimingDeviceSample& sample : evidence) {
    if (sample.same_start == 0 || sample.same_end <= sample.same_start ||
        sample.cross_prefix_end == 0 ||
        sample.cross_suffix_start <= sample.cross_prefix_end) {
      throw std::runtime_error("native timing globaltimer evidence is invalid");
    }
  }
  if (counters.context_creations != 2 || counters.stream_creations != 2 ||
      counters.event_creations != 2 || counters.module_load_calls != 2 ||
      counters.function_lookup_calls != 2 * kTimingFunctionCount ||
      counters.kernel_launch_calls != 6 * sample_count ||
      counters.event_record_calls != 3 * sample_count ||
      counters.stream_wait_event_calls != 3 * sample_count ||
      counters.stream_synchronize_calls != 3 || counters.memset_calls != 1 ||
      counters.evidence_dtoh_calls != 1 ||
      counters.vmm_consumer_registrations != 2 ||
      counters.measurement_context_push_calls != 4 * sample_count ||
      counters.measurement_context_pop_calls != 4 * sample_count) {
    throw std::runtime_error(
        "native timing canary host audit counters are inconsistent");
  }
  const std::string json = TimingSuccessJson(
      command, device_name, driver_version, physical_sm, slots, arena,
      evidence, host_samples, counters);
  arena.CloseSubmissionsAndRelease();
  WriteAtomic(command.output, json);
  return 0;
}

int RunCoverage(const CommandLine& command) {
  CheckCuda(cuInit(0), "cuInit(native canary)");
  int device_count = 0;
  CheckCuda(cuDeviceGetCount(&device_count), "cuDeviceGetCount(native canary)");
  if (command.device < 0 || command.device >= device_count) {
    throw std::invalid_argument("CUDA device ordinal is out of range");
  }
  CUdevice device = 0;
  CheckCuda(cuDeviceGet(&device, command.device), "cuDeviceGet(native canary)");
  int physical_sm_value = 0;
  CheckCuda(cuDeviceGetAttribute(&physical_sm_value,
                                 CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                                 device),
            "cuDeviceGetAttribute(SM count)");
  if (physical_sm_value <= 1 ||
      command.restricted_sm >= static_cast<std::uint32_t>(physical_sm_value)) {
    throw std::invalid_argument(
        "restricted SM count must be below the physical SM count");
  }
  const std::uint32_t physical_sm =
      static_cast<std::uint32_t>(physical_sm_value);
  int driver_version = 0;
  CheckCuda(cuDriverGetVersion(&driver_version), "cuDriverGetVersion(native canary)");
  char device_name[256]{};
  CheckCuda(cuDeviceGetName(device_name, sizeof(device_name), device),
            "cuDeviceGetName(native canary)");

  HostAuditCounters counters;
  SlotSet slots;
  CreateSlot(&slots[0], device, "A", false, physical_sm, &counters);
  CreateSlot(&slots[1], device, "B", true, command.restricted_sm, &counters);
  RequireSlotContract(slots, physical_sm);
  const std::uint64_t module_load_baseline = counters.module_load_calls;

  const std::size_t bitmap_words = (physical_sm + 31U) / 32U;
  const std::size_t bitmap_bytes = bitmap_words * sizeof(std::uint32_t);
  const std::size_t timeline_offset =
      AlignUp(bitmap_bytes, kSmTimelineAlignment);
  const std::size_t bitmap_stride =
      AlignUp(timeline_offset + sizeof(SmEvidence::Timeline), kBitmapAlignment);
  if (bitmap_stride >
      (std::numeric_limits<std::size_t>::max() - kControlBytes -
       kWeightBytes) /
          kBitmapCount) {
    throw std::overflow_error("native canary arena size overflow");
  }
  VmmArena arena = VmmArena::Create(
      device, kControlBytes + kWeightBytes + kBitmapCount * bitmap_stride);
  for (std::size_t index = 0; index < 2; ++index) {
    arena.RegisterConsumer(slots[index].context, slots[index].stream);
    ++counters.vmm_consumer_registrations;
  }
  arena.OpenSubmissions();

  const CUdeviceptr weight_address = arena.address() + kControlBytes;
  std::array<CUdeviceptr, kBitmapCount> bitmap_addresses{};
  for (std::size_t index = 0; index < bitmap_addresses.size(); ++index) {
    bitmap_addresses[index] =
        weight_address + kWeightBytes + index * bitmap_stride;
  }
  const ControlEvidence control =
      RunEventCanary(command, arena, &slots, &counters);
  const WeightHashEvidence weights =
      RunWeightCanary(arena, &slots, weight_address, &counters);
  const SmEvidence sm_evidence =
      RunSmCanary(command, physical_sm, arena, &slots, bitmap_addresses,
                  bitmap_bytes, timeline_offset, &counters);
  counters.module_load_calls_during_canaries =
      counters.module_load_calls - module_load_baseline;
  const std::uint64_t expected_event_completion_checkpoints =
      CompletionCheckpointCount(command.event_generations);
  if (counters.context_creations != 2 || counters.stream_creations != 2 ||
      counters.event_creations != 2 || counters.module_load_calls != 2 ||
      counters.function_lookup_calls != 2 * kFunctionCount ||
      counters.vmm_consumer_registrations != 2 ||
      counters.event_generations_completed != command.event_generations ||
      counters.event_completion_checkpoints !=
          expected_event_completion_checkpoints ||
      counters.event_completion_stream_sync_calls !=
          2 * expected_event_completion_checkpoints ||
      counters.occupancy_query_calls != 2 ||
      counters.event_record_calls != 2 * command.event_generations + 1 ||
      counters.stream_wait_event_calls != 2 * command.event_generations + 1 ||
      counters.switch_window_copy_operations != 0 ||
      counters.module_load_calls_during_canaries != 0) {
    throw std::runtime_error("native canary host audit counters are inconsistent");
  }
  const std::string json = SuccessJson(command, device_name, driver_version,
                                       physical_sm, slots, arena, control,
                                       weights, sm_evidence, counters);
  arena.CloseSubmissionsAndRelease();
  WriteAtomic(command.output, json);
  return 0;
}

int Run(const CommandLine& command) {
  return command.mode == CanaryMode::kTiming ? RunTiming(command)
                                             : RunCoverage(command);
}

}  // namespace
}  // namespace costm::native

int main(int argc, char** argv) {
  using namespace costm::native;
  std::filesystem::path output;
  CanaryMode mode = CanaryMode::kCoverage;
  try {
    const CommandLine command = ParseCommandLine(argc, argv);
    if (command.help) {
      std::cout << kUsage;
      return 0;
    }
    output = command.output;
    mode = command.mode;
    return Run(command);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    if (!output.empty() && !std::filesystem::exists(output)) {
      try {
        WriteAtomic(output,
                    "{\"error\":" + JsonString(error.what()) +
                        ",\"formal_gate_complete\":false,\"passed\":false"
                        ",\"schema_version\":1,\"scope\":" +
                        JsonString(mode == CanaryMode::kTiming
                                       ? "timing_nsight_raw_v1"
                                       : "vmm_event_module_sm_v1") +
                        "}\n");
      } catch (...) {
      }
    }
    return 2;
  }
}
