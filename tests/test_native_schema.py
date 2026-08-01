import dataclasses
import re
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from costm.native.schema import (
    ARGUMENT_STRUCT,
    ARENA_STRUCT,
    HEADER_STRUCT,
    KERNEL_STRUCT,
    MAX_ARENA_RECORDS,
    MAX_ARGUMENT_RECORDS,
    MAX_KERNEL_RECORDS,
    MAX_PLAN_BYTES,
    MAX_STRING_BYTES,
    MAX_TENSOR_RECORDS,
    PLAN_MAGIC,
    PLAN_SCHEMA_VERSION,
    TENSOR_STRUCT,
    ArenaKind,
    ArenaRecord,
    ArgumentKind,
    ArgumentRecord,
    KernelRecord,
    PlanError,
    StaticPlan,
    TensorRecord,
    decode_plan,
    encode_plan,
)


ROOT = Path(__file__).resolve().parents[1]


def sample_plan() -> StaticPlan:
    return StaticPlan(
        arenas=(
            ArenaRecord(0, ArenaKind.CONSTANT, 4096, 65536),
            ArenaRecord(1, ArenaKind.ACTIVATION, 8192, 65536),
        ),
        tensors=(
            TensorRecord(0, 0, 256, 1024),
            TensorRecord(1, 1, 0, 4096),
        ),
        kernels=(
            KernelRecord(
                0,
                0,
                "fused_conv",
                (1, 1, 1),
                (256, 1, 1),
                0,
                0,
                2,
            ),
        ),
        arguments=(
            ArgumentRecord.pointer(0, 0),
            ArgumentRecord.immediate((7).to_bytes(4, "little")),
        ),
    )


class StaticPlanTests(unittest.TestCase):
    def test_binary_round_trip_is_canonical(self):
        encoded = encode_plan(sample_plan())
        decoded = decode_plan(encoded)

        self.assertEqual(decoded, sample_plan())
        self.assertEqual(encoded, encode_plan(decoded))
        self.assertEqual(encoded[:8], PLAN_MAGIC)
        self.assertEqual(PLAN_SCHEMA_VERSION, 1)

    def test_records_are_immutable(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            sample_plan().arenas[0].bytes = 1

    def test_control_arena_is_part_of_the_wire_contract(self):
        plan = StaticPlan(
            arenas=(ArenaRecord(0, ArenaKind.CONTROL, 65536, 65536),),
            tensors=(),
            kernels=(),
            arguments=(),
        )
        self.assertEqual(decode_plan(encode_plan(plan)), plan)

    def test_immediate_requires_small_bytes_like_input_before_conversion(self):
        for invalid in (4, True, 1 << 100, "abcd", object()):
            with self.subTest(value=type(invalid).__name__):
                with self.assertRaisesRegex(PlanError, "bytes-like"):
                    ArgumentRecord.immediate(invalid)

        self.assertEqual(
            ArgumentRecord.immediate(memoryview(b"\x01\x02")).immediate_bytes,
            b"\x01\x02" + bytes(6),
        )
        with self.assertRaisesRegex(PlanError, "bytes-like"):
            ArgumentRecord(ArgumentKind.IMMEDIATE, 4, 0, 0, 1 << 100)

    def test_rejects_wrong_record_and_enum_types(self):
        plan = sample_plan()
        replacements = (
            ("arenas", (object(),), "ArenaRecord"),
            ("tensors", (object(),), "TensorRecord"),
            ("kernels", (object(),), "KernelRecord"),
            ("arguments", (object(),), "ArgumentRecord"),
        )
        for field, records, message in replacements:
            with self.subTest(field=field):
                with self.assertRaisesRegex(PlanError, message):
                    encode_plan(dataclasses.replace(plan, **{field: records}))

        for invalid_kind in (0, False):
            with self.subTest(arena_kind=invalid_kind):
                arena = dataclasses.replace(plan.arenas[0], kind=invalid_kind)
                with self.assertRaisesRegex(PlanError, "ArenaKind"):
                    encode_plan(dataclasses.replace(plan, arenas=(arena, plan.arenas[1])))
            with self.subTest(argument_kind=invalid_kind):
                argument = dataclasses.replace(plan.arguments[0], kind=invalid_kind)
                with self.assertRaisesRegex(PlanError, "ArgumentKind"):
                    encode_plan(
                        dataclasses.replace(
                            plan, arguments=(argument, plan.arguments[1])
                        )
                    )

        with self.assertRaisesRegex(PlanError, "unsigned"):
            encode_plan(
                dataclasses.replace(
                    plan,
                    arenas=(dataclasses.replace(plan.arenas[0], id=False), plan.arenas[1]),
                )
            )

    def test_rejects_truncation_and_bad_magic(self):
        encoded = encode_plan(sample_plan())
        for damaged in (encoded[:-1], b"BADMAGIC" + encoded[8:]):
            with self.subTest(size=len(damaged)):
                with self.assertRaises(PlanError):
                    decode_plan(damaged)

    def test_rejects_unknown_arena_and_argument_kinds(self):
        encoded = bytearray(encode_plan(sample_plan()))
        arena_kind_offset = HEADER_STRUCT.size + 4
        encoded[arena_kind_offset : arena_kind_offset + 4] = struct.pack("<I", 99)
        with self.assertRaisesRegex(PlanError, "arena kind"):
            decode_plan(bytes(encoded))

        encoded = bytearray(encode_plan(sample_plan()))
        arguments_offset = (
            HEADER_STRUCT.size
            + 2 * ARENA_STRUCT.size
            + 2 * TENSOR_STRUCT.size
            + KERNEL_STRUCT.size
        )
        encoded[arguments_offset] = 99
        with self.assertRaisesRegex(PlanError, "argument kind"):
            decode_plan(bytes(encoded))

    def test_decode_rejects_version_reserved_trailing_and_noncanonical_data(self):
        encoded = bytearray(encode_plan(sample_plan()))
        struct.pack_into("<I", encoded, 8, PLAN_SCHEMA_VERSION + 1)
        with self.assertRaisesRegex(PlanError, "schema version"):
            decode_plan(bytes(encoded))

        encoded = bytearray(encode_plan(sample_plan()))
        arguments_offset = (
            HEADER_STRUCT.size
            + 2 * ARENA_STRUCT.size
            + 2 * TENSOR_STRUCT.size
            + KERNEL_STRUCT.size
        )
        struct.pack_into("<H", encoded, arguments_offset + 2, 1)
        with self.assertRaisesRegex(PlanError, "reserved"):
            decode_plan(bytes(encoded))

        with self.assertRaisesRegex(PlanError, "plan size"):
            decode_plan(encode_plan(sample_plan()) + b"x")

        encoded = bytearray(encode_plan(sample_plan()))
        header = list(HEADER_STRUCT.unpack_from(encoded))
        header[6] += 1
        header[7] += 1
        HEADER_STRUCT.pack_into(encoded, 0, *header)
        encoded.extend(b"x")
        with self.assertRaisesRegex(PlanError, "not canonical"):
            decode_plan(bytes(encoded))

    def test_decode_rejects_invalid_ids_ranges_and_padding(self):
        encoded = bytearray(encode_plan(sample_plan()))
        struct.pack_into("<I", encoded, HEADER_STRUCT.size, 7)
        with self.assertRaisesRegex(PlanError, "arena IDs"):
            decode_plan(bytes(encoded))

        encoded = bytearray(encode_plan(sample_plan()))
        tensor_offset = HEADER_STRUCT.size + 2 * ARENA_STRUCT.size
        struct.pack_into("<Q", encoded, tensor_offset + 8, 4090)
        with self.assertRaisesRegex(PlanError, "exceeds arena"):
            decode_plan(bytes(encoded))

        encoded = bytearray(encode_plan(sample_plan()))
        kernel_offset = tensor_offset + 2 * TENSOR_STRUCT.size
        struct.pack_into("<I", encoded, kernel_offset + 48, 3)
        with self.assertRaisesRegex(PlanError, "argument range"):
            decode_plan(bytes(encoded))

        encoded = bytearray(encode_plan(sample_plan()))
        arguments_offset = kernel_offset + KERNEL_STRUCT.size
        second_immediate = arguments_offset + ARGUMENT_STRUCT.size + 16
        encoded[second_immediate + 4] = 1
        with self.assertRaisesRegex(PlanError, "padding"):
            decode_plan(bytes(encoded))

    def test_decode_checks_global_and_count_limits_before_records(self):
        count_fields = (
            (12, MAX_ARENA_RECORDS, "arena count"),
            (16, MAX_TENSOR_RECORDS, "tensor count"),
            (20, MAX_KERNEL_RECORDS, "kernel count"),
            (24, MAX_ARGUMENT_RECORDS, "argument count"),
            (28, MAX_STRING_BYTES, "string bytes"),
        )
        for offset, limit, label in count_fields:
            with self.subTest(label=label):
                encoded = bytearray(encode_plan(sample_plan()))
                struct.pack_into("<I", encoded, offset, limit + 1)
                with self.assertRaisesRegex(PlanError, f"{label}.*limit"):
                    decode_plan(bytes(encoded))

        valid = encode_plan(sample_plan())
        with mock.patch("costm.native.schema.MAX_PLAN_BYTES", len(valid) - 1):
            with self.assertRaisesRegex(PlanError, "plan bytes.*limit"):
                decode_plan(valid)

    def test_rejects_bad_string_offset_and_non_utf8_symbol(self):
        encoded = bytearray(encode_plan(sample_plan()))
        kernel_offset = (
            HEADER_STRUCT.size + 2 * ARENA_STRUCT.size + 2 * TENSOR_STRUCT.size
        )
        symbol_offset_field = kernel_offset + 8
        encoded[symbol_offset_field : symbol_offset_field + 4] = struct.pack("<I", 1000)
        with self.assertRaisesRegex(PlanError, "symbol range"):
            decode_plan(bytes(encoded))

        encoded = bytearray(encode_plan(sample_plan()))
        encoded[-1] = 0xFF
        with self.assertRaisesRegex(PlanError, "UTF-8"):
            decode_plan(bytes(encoded))

    def test_rejects_non_contiguous_ids_and_non_power_of_two_alignment(self):
        plan = sample_plan()
        bad_id = dataclasses.replace(
            plan,
            arenas=(dataclasses.replace(plan.arenas[0], id=1), plan.arenas[1]),
        )
        with self.assertRaisesRegex(PlanError, "arena IDs"):
            encode_plan(bad_id)

        bad_alignment = dataclasses.replace(
            plan,
            arenas=(dataclasses.replace(plan.arenas[0], alignment=12288), plan.arenas[1]),
        )
        with self.assertRaisesRegex(PlanError, "power of two"):
            encode_plan(bad_alignment)

    def test_rejects_tensor_and_pointer_bounds(self):
        plan = sample_plan()
        bad_tensor = dataclasses.replace(
            plan,
            tensors=(dataclasses.replace(plan.tensors[0], offset=3585), plan.tensors[1]),
        )
        with self.assertRaisesRegex(PlanError, "exceeds arena"):
            encode_plan(bad_tensor)

        bad_pointer = dataclasses.replace(
            plan,
            arguments=(ArgumentRecord.pointer(0, 1024), plan.arguments[1]),
        )
        with self.assertRaisesRegex(PlanError, "pointer offset"):
            encode_plan(bad_pointer)

    def test_rejects_kernel_argument_ranges_and_invalid_launch_dimensions(self):
        plan = sample_plan()
        bad_range = dataclasses.replace(
            plan,
            kernels=(dataclasses.replace(plan.kernels[0], argument_count=3),),
        )
        with self.assertRaisesRegex(PlanError, "argument range"):
            encode_plan(bad_range)

        bad_grid = dataclasses.replace(
            plan,
            kernels=(dataclasses.replace(plan.kernels[0], grid=(0, 1, 1)),),
        )
        with self.assertRaisesRegex(PlanError, "grid"):
            encode_plan(bad_grid)

    def test_rejects_invalid_immediate_width(self):
        plan = sample_plan()
        bad_argument = ArgumentRecord(
            ArgumentKind.IMMEDIATE,
            3,
            0,
            0,
            b"abc" + bytes(5),
        )
        with self.assertRaisesRegex(PlanError, "scalar width"):
            encode_plan(dataclasses.replace(plan, arguments=(plan.arguments[0], bad_argument)))

    def test_duplicate_symbols_share_one_canonical_string(self):
        plan = sample_plan()
        second = dataclasses.replace(
            plan.kernels[0], id=1, argument_first=2, argument_count=0
        )
        plan = dataclasses.replace(plan, kernels=(plan.kernels[0], second))
        encoded = encode_plan(plan)
        header = HEADER_STRUCT.unpack_from(encoded)

        self.assertEqual(header[6], len("fused_conv".encode("utf-8")))
        self.assertEqual(decode_plan(encoded), plan)


class PlanLayoutTests(unittest.TestCase):
    def test_python_and_cpp_layouts_are_identical(self):
        source = """
#include <cstddef>
#include <cstring>
#include <iomanip>
#include <iostream>
#include "native/costm/plan_format.h"
int main() {
  using namespace costm::native;
  std::cout << sizeof(PlanHeader) << " "
            << sizeof(ArenaRecord) << " "
            << sizeof(TensorRecord) << " "
            << sizeof(KernelRecord) << " "
            << sizeof(ArgumentRecord) << "\\n";
  std::cout << kMaxPlanBytes << " "
            << kMaxArenaRecords << " "
            << kMaxTensorRecords << " "
            << kMaxKernelRecords << " "
            << kMaxArgumentRecords << " "
            << kMaxStringBytes << "\\n";
  std::cout << offsetof(PlanHeader, magic) << " "
            << offsetof(PlanHeader, schema_version) << " "
            << offsetof(PlanHeader, arena_count) << " "
            << offsetof(PlanHeader, tensor_count) << " "
            << offsetof(PlanHeader, kernel_count) << " "
            << offsetof(PlanHeader, argument_count) << " "
            << offsetof(PlanHeader, string_bytes) << " "
            << offsetof(PlanHeader, payload_bytes) << " "
            << offsetof(ArenaRecord, alignment) << " "
            << offsetof(TensorRecord, offset) << " "
            << offsetof(KernelRecord, grid) << " "
            << offsetof(KernelRecord, block) << " "
            << offsetof(KernelRecord, argument_count) << " "
            << offsetof(ArgumentRecord, reserved) << " "
            << offsetof(ArgumentRecord, tensor_id) << " "
            << offsetof(ArgumentRecord, tensor_offset) << " "
            << offsetof(ArgumentRecord, immediate) << "\\n";
  PlanHeader marker{};
  std::memcpy(marker.magic, kPlanMagic, sizeof(marker.magic));
  marker.schema_version = 0x01020304U;
  marker.arena_count = 0x11121314U;
  marker.tensor_count = 0x21222324U;
  marker.kernel_count = 0x31323334U;
  marker.argument_count = 0x41424344U;
  marker.string_bytes = 0x51525354U;
  marker.payload_bytes = 0x0102030405060708ULL;
  const auto* marker_bytes = reinterpret_cast<const unsigned char*>(&marker);
  for (std::size_t index = 0; index < sizeof(marker); ++index) {
    const auto byte = marker_bytes[index];
    std::cout << std::hex << std::setw(2) << std::setfill('0')
              << static_cast<unsigned>(byte);
  }
  std::cout << "\\n";
}
"""
        with tempfile.TemporaryDirectory() as temporary:
            temporary_path = Path(temporary)
            source_path = temporary_path / "probe.cpp"
            executable = temporary_path / "probe"
            source_path.write_text(source, encoding="utf-8")
            subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-I",
                    str(ROOT),
                    str(source_path),
                    "-o",
                    str(executable),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            output = subprocess.check_output([str(executable)], text=True).splitlines()
            sizes = tuple(int(value) for value in output[0].split())
            limits = tuple(int(value) for value in output[1].split())
            offsets = tuple(int(value) for value in output[2].split())
            marker = bytes.fromhex(output[3])

        self.assertEqual(
            sizes,
            (
                HEADER_STRUCT.size,
                ARENA_STRUCT.size,
                TENSOR_STRUCT.size,
                KERNEL_STRUCT.size,
                ARGUMENT_STRUCT.size,
            ),
        )
        self.assertEqual(
            limits,
            (
                MAX_PLAN_BYTES,
                MAX_ARENA_RECORDS,
                MAX_TENSOR_RECORDS,
                MAX_KERNEL_RECORDS,
                MAX_ARGUMENT_RECORDS,
                MAX_STRING_BYTES,
            ),
        )
        self.assertEqual(
            offsets,
            (0, 8, 12, 16, 20, 24, 28, 32, 16, 8, 16, 28, 48, 2, 4, 8, 16),
        )
        self.assertEqual(
            marker,
            HEADER_STRUCT.pack(
                PLAN_MAGIC,
                0x01020304,
                0x11121314,
                0x21222324,
                0x31323334,
                0x41424344,
                0x51525354,
                0x0102030405060708,
            ),
        )

    def test_cpp_header_exposes_the_same_magic_and_version(self):
        header = (ROOT / "native/costm/plan_format.h").read_text(encoding="utf-8")
        magic_match = re.search(r"kPlanMagic\[8\]\s*=\s*\{([^}]+)\}", header)
        version_match = re.search(r"kPlanSchemaVersion\s*=\s*(\d+)", header)

        self.assertIsNotNone(magic_match)
        self.assertIsNotNone(version_match)
        cpp_magic = bytes(
            ord(character)
            for character in re.findall(r"'([^'])'", magic_match.group(1))
        )
        self.assertEqual(cpp_magic, PLAN_MAGIC)
        self.assertEqual(int(version_match.group(1)), PLAN_SCHEMA_VERSION)
        self.assertRegex(
            header,
            r"static_assert\(__BYTE_ORDER__\s*==\s*__ORDER_LITTLE_ENDIAN__",
        )


if __name__ == "__main__":
    unittest.main()
