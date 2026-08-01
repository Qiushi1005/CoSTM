#pragma once

#include <climits>
#include <cstddef>
#include <cstdint>

namespace costm::native {

inline constexpr char kPlanMagic[8] = {'S','T','L','P','L','A','N','1'};
inline constexpr std::uint32_t kPlanSchemaVersion = 1;
inline constexpr std::uint64_t kMaxPlanBytes = 64ULL * 1024ULL * 1024ULL;
inline constexpr std::uint32_t kMaxArenaRecords = 64;
inline constexpr std::uint32_t kMaxTensorRecords = 250000;
inline constexpr std::uint32_t kMaxKernelRecords = 100000;
inline constexpr std::uint32_t kMaxArgumentRecords = 1000000;
inline constexpr std::uint32_t kMaxStringBytes = 16U * 1024U * 1024U;

static_assert(CHAR_BIT == 8, "the plan format requires 8-bit bytes");
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__,
              "the plan format requires a little-endian host");
#elif defined(_WIN32)
static_assert(true, "Windows targets supported by this runtime are little-endian");
#else
#error "cannot prove that the host uses the plan format's little-endian byte order"
#endif

enum class ArenaKind : std::uint32_t {
  kConstant = 0,
  kInput = 1,
  kActivation = 2,
  kOutput = 3,
  kWorkspace = 4,
  kControl = 5,
};

enum class ArgumentKind : std::uint8_t {
  kPointer = 0,
  kImmediate = 1,
};

#pragma pack(push, 1)
struct PlanHeader {
  char magic[8];
  std::uint32_t schema_version;
  std::uint32_t arena_count;
  std::uint32_t tensor_count;
  std::uint32_t kernel_count;
  std::uint32_t argument_count;
  std::uint32_t string_bytes;
  std::uint64_t payload_bytes;
};

struct ArenaRecord {
  std::uint32_t id;
  std::uint32_t kind;
  std::uint64_t bytes;
  std::uint64_t alignment;
};

struct TensorRecord {
  std::uint32_t id;
  std::uint32_t arena_id;
  std::uint64_t offset;
  std::uint64_t bytes;
};

struct KernelRecord {
  std::uint32_t id;
  std::uint32_t module_id;
  std::uint32_t symbol_offset;
  std::uint32_t symbol_bytes;
  std::uint32_t grid[3];
  std::uint32_t block[3];
  std::uint32_t shared_bytes;
  std::uint32_t argument_first;
  std::uint32_t argument_count;
};

struct ArgumentRecord {
  std::uint8_t kind;
  std::uint8_t value_bytes;
  std::uint16_t reserved;
  std::uint32_t tensor_id;
  std::uint64_t tensor_offset;
  std::uint8_t immediate[8];
};
#pragma pack(pop)

static_assert(sizeof(PlanHeader) == 40);
static_assert(sizeof(ArenaRecord) == 24);
static_assert(sizeof(TensorRecord) == 24);
static_assert(sizeof(KernelRecord) == 52);
static_assert(sizeof(ArgumentRecord) == 24);

}  // namespace costm::native
