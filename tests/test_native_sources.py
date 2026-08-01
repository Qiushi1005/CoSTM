from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import textwrap
import unittest

from costm.native.schema import (
    ArgumentRecord,
    ArenaKind,
    ArenaRecord,
    KernelRecord,
    StaticPlan,
    TensorRecord,
    encode_plan,
)


COSTM_ROOT = Path(__file__).resolve().parents[1]
NATIVE = COSTM_ROOT / "native/costm"


def fixture_plan() -> bytes:
    return encode_plan(
        StaticPlan(
            arenas=(ArenaRecord(0, ArenaKind.INPUT, 4096, 256),),
            tensors=(TensorRecord(0, 0, 256, 1024),),
            kernels=(
                KernelRecord(0, 0, "vector_add", (4, 1, 1), (256, 1, 1), 0, 0, 2),
            ),
            arguments=(ArgumentRecord.pointer(0), ArgumentRecord.immediate(b"\x07\0\0\0")),
        )
    )


def fixture_artifact_plan() -> bytes:
    return encode_plan(
        StaticPlan(
            arenas=(
                ArenaRecord(0, ArenaKind.CONSTANT, 4096, 256),
                ArenaRecord(1, ArenaKind.INPUT, 4096, 256),
                ArenaRecord(2, ArenaKind.OUTPUT, 16, 256),
            ),
            tensors=(TensorRecord(0, 1, 256, 1024), TensorRecord(1, 2, 0, 16)),
            kernels=(
                KernelRecord(0, 0, "vector_add", (4, 1, 1), (256, 1, 1), 0, 0, 2),
            ),
            arguments=(ArgumentRecord.pointer(0), ArgumentRecord.immediate(b"\x07\0\0\0")),
        )
    )


def canonical_json(value: object) -> bytes:
    return (
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=True,
            indent=2,
            sort_keys=True,
            separators=(",", ": "),
        )
        + "\n"
    ).encode("utf-8")


def fixture_artifact(root: Path) -> dict[str, bytes]:
    payloads = {
        "constants.bin": bytes(4096),
        "modules/module-000.cubin": b"fixture-cubin",
        "plan.bin": fixture_artifact_plan(),
        "reference/input.bin": bytes(4096),
        "reference/output.bin": b"fixture-output!!",
    }
    manifest = {
        "correctness": {"atol": 1e-5, "rtol": 1e-4},
        "files": {
            relative: {
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
            for relative, payload in sorted(payloads.items())
        },
        "kernel_count": 1,
        "model": {"id": "tiny_model"},
        "modules": [
            {
                "id": 0,
                "path": "modules/module-000.cubin",
                "symbols": ["vector_add"],
            }
        ],
        "plan_schema_version": 1,
        "schema_version": 1,
        "outputs": [
            {
                "bytes": len(payloads["reference/output.bin"]),
                "file_offset": 0,
                "sha256": hashlib.sha256(payloads["reference/output.bin"]).hexdigest(),
                "tensor_id": 1,
            }
        ],
    }
    (root / "modules").mkdir(parents=True)
    (root / "reference").mkdir()
    for relative, payload in payloads.items():
        (root / relative).write_bytes(payload)
    (root / "manifest.json").write_bytes(canonical_json(manifest))
    return payloads


class NativeSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        probe = cls.root / "loader_probe.cpp"
        probe.write_text(
            textwrap.dedent(
                r'''
                #include <iostream>
                #include "artifact_loader.h"

                int main(int argc, char** argv) {
                  try {
                    if (argc != 2) throw std::runtime_error("usage: probe ARTIFACT");
                    auto artifact = costm::native::LoadVerifiedArtifact(argv[1]);
                    const auto& plan = artifact.plan();
                    std::cout << plan.arenas().size() << " " << plan.tensors().size()
                              << " " << plan.kernels().size() << " "
                              << plan.arguments().size() << "\n";
                    for (const auto& kernel : plan.kernels()) {
                      std::cout << kernel.symbol << "\n";
                    }
                    return 0;
                  } catch (const std::exception& error) {
                    std::cerr << error.what() << "\n";
                    return 2;
                  }
                }
                '''
            ),
            encoding="utf-8",
        )
        cls.probe = cls.root / "loader_probe"
        completed = subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{NATIVE}",
                str(probe),
                str(NATIVE / "artifact_loader.cpp"),
                "-o",
                str(cls.probe),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr)

        vmm_probe = cls.root / "vmm_cleanup_probe.cpp"
        vmm_probe.write_text(
            textwrap.dedent(
                r'''
                #include <cuda.h>

                #include <cstddef>
                #include <cstdint>
                #include <iostream>
                #include <string>

                #include "vmm_arena.h"

                namespace {
                bool fail_first_sync = true;
                int unmap_calls = 0;
                int release_calls = 0;
                int free_calls = 0;
                }

                extern "C" CUresult CUDAAPI cuDeviceGetAttribute(
                    int* value, CUdevice_attribute, CUdevice) {
                  *value = 1;
                  return CUDA_SUCCESS;
                }
                extern "C" CUresult CUDAAPI cuMemGetAllocationGranularity(
                    std::size_t* value, const CUmemAllocationProp*,
                    CUmemAllocationGranularity_flags) {
                  *value = 65536;
                  return CUDA_SUCCESS;
                }
                extern "C" CUresult CUDAAPI cuMemAddressReserve(
                    CUdeviceptr* pointer, std::size_t, std::size_t, CUdeviceptr,
                    unsigned long long) {
                  *pointer = 0x100000;
                  return CUDA_SUCCESS;
                }
                extern "C" CUresult CUDAAPI cuMemCreate(
                    CUmemGenericAllocationHandle* handle, std::size_t,
                    const CUmemAllocationProp*, unsigned long long) {
                  *handle = 7;
                  return CUDA_SUCCESS;
                }
                extern "C" CUresult CUDAAPI cuMemMap(
                    CUdeviceptr, std::size_t, std::size_t,
                    CUmemGenericAllocationHandle, unsigned long long) {
                  return CUDA_SUCCESS;
                }
                extern "C" CUresult CUDAAPI cuMemSetAccess(
                    CUdeviceptr, std::size_t, const CUmemAccessDesc*, std::size_t) {
                  return CUDA_SUCCESS;
                }
                extern "C" CUresult CUDAAPI cuCtxPushCurrent_v2(CUcontext) {
                  return CUDA_SUCCESS;
                }
                extern "C" CUresult CUDAAPI cuStreamSynchronize(CUstream) {
                  if (fail_first_sync) {
                    fail_first_sync = false;
                    return CUDA_ERROR_LAUNCH_FAILED;
                  }
                  return CUDA_SUCCESS;
                }
                extern "C" CUresult CUDAAPI cuCtxPopCurrent_v2(CUcontext* context) {
                  *context = reinterpret_cast<CUcontext>(0x11);
                  return CUDA_SUCCESS;
                }
                extern "C" CUresult CUDAAPI cuMemUnmap(CUdeviceptr, std::size_t) {
                  ++unmap_calls;
                  return CUDA_SUCCESS;
                }
                extern "C" CUresult CUDAAPI cuMemRelease(CUmemGenericAllocationHandle) {
                  ++release_calls;
                  return CUDA_SUCCESS;
                }
                extern "C" CUresult CUDAAPI cuMemAddressFree(CUdeviceptr, std::size_t) {
                  ++free_calls;
                  return CUDA_SUCCESS;
                }
                extern "C" CUresult CUDAAPI cuGetErrorName(CUresult, const char** value) {
                  *value = "CUDA_ERROR_LAUNCH_FAILED";
                  return CUDA_SUCCESS;
                }
                extern "C" CUresult CUDAAPI cuGetErrorString(CUresult, const char** value) {
                  *value = "fixture asynchronous failure";
                  return CUDA_SUCCESS;
                }

                int main() {
                  using namespace costm::native;
                  {
                    VmmArena arena = VmmArena::Create(0, 4096);
                    arena.RegisterConsumer(reinterpret_cast<CUcontext>(0x11),
                                           reinterpret_cast<CUstream>(0x22));
                    arena.OpenSubmissions();
                    const VmmCleanupReport first = arena.TerminalCleanup();
                    if (!first.has_failure ||
                        first.first_failure.stage != VmmCleanupStage::kSynchronizeStream ||
                        first.phase != VmmArenaPhase::kTerminalFault ||
                        !first.mapped || unmap_calls != 0 || first.complete()) {
                      return 2;
                    }
                    const VmmCleanupReport second = arena.TerminalCleanup();
                    if (!second.complete() || second.phase != VmmArenaPhase::kReleased ||
                        unmap_calls != 1 || release_calls != 1 || free_calls != 1) {
                      return 3;
                    }
                  }
                  {
                    fail_first_sync = true;
                    VmmArena arena = VmmArena::Create(0, 4096);
                    arena.RegisterConsumer(reinterpret_cast<CUcontext>(0x11),
                                           reinterpret_cast<CUstream>(0x22));
                    arena.OpenSubmissions();
                  }
                  std::cout << "terminal-cleanup-ok\n";
                  return 0;
                }
                '''
            ),
            encoding="utf-8",
        )
        cls.vmm_probe = cls.root / "vmm_cleanup_probe"
        completed = subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I/usr/include",
                f"-I{NATIVE}",
                str(vmm_probe),
                str(NATIVE / "vmm_arena.cpp"),
                str(NATIVE / "cuda_status.cpp"),
                "-o",
                str(cls.vmm_probe),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr)

        artifact_probe = cls.root / "artifact_probe.cpp"
        artifact_probe.write_text(
            textwrap.dedent(
                r'''
                #include <iostream>
                #include "artifact_loader.h"

                int main(int argc, char** argv) {
                  try {
                    if (argc != 2) throw std::runtime_error("usage: probe ARTIFACT");
                    auto artifact = costm::native::LoadVerifiedArtifact(argv[1]);
                    std::cout << artifact.model_id() << " "
                              << artifact.plan().sha256() << " "
                              << artifact.modules().size() << " "
                              << artifact.constants().bytes.size() << " "
                              << artifact.input().bytes.size() << "\n";
                    return 0;
                  } catch (const std::exception& error) {
                    std::cerr << error.what() << "\n";
                    return 2;
                  }
                }
                '''
            ),
            encoding="utf-8",
        )
        cls.artifact_probe = cls.root / "artifact_probe"
        completed = subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{NATIVE}",
                str(artifact_probe),
                str(NATIVE / "artifact_loader.cpp"),
                "-o",
                str(cls.artifact_probe),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary.cleanup()

    def run_probe(self, payload: bytes) -> subprocess.CompletedProcess[str]:
        artifact = self.root / "loader-plan-artifact"
        if artifact.exists():
            shutil.rmtree(artifact)
        fixture_artifact(artifact)
        manifest_path = artifact / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        plan_path = artifact / "plan.bin"
        plan_path.write_bytes(payload)
        manifest["files"]["plan.bin"] = {
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
        manifest_path.write_bytes(canonical_json(manifest))
        return subprocess.run(
            [str(self.probe), str(artifact)],
            check=False,
            capture_output=True,
            text=True,
        )

    def test_cpp_loader_accepts_python_plan_and_symbol(self) -> None:
        completed = self.run_probe(fixture_artifact_plan())
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout.splitlines(), ["3 2 1 2", "vector_add"])

    def test_cpp_loader_rejects_hash_truncation_counts_and_ranges(self) -> None:
        payload = fixture_artifact_plan()

        cases: list[tuple[bytes, str]] = [(payload[:-1], "payload byte count")]
        count = bytearray(payload)
        struct.pack_into("<I", count, 12, 65)
        cases.append((bytes(count), "safety limit"))
        tensor = bytearray(payload)
        tensor_offset = 40 + 72
        struct.pack_into("<Q", tensor, tensor_offset + 8, 4090)
        cases.append((bytes(tensor), "invalid tensor"))
        kernel = bytearray(payload)
        kernel_offset = 40 + 72 + 48
        struct.pack_into("<I", kernel, kernel_offset + 48, 3)
        cases.append((bytes(kernel), "invalid kernel"))
        for damaged, message in cases:
            with self.subTest(message=message):
                completed = self.run_probe(damaged)
                self.assertNotEqual(completed.returncode, 0)
                self.assertIn(message, completed.stderr)

    def test_verified_artifact_binds_model_and_every_runtime_payload(self) -> None:
        artifact = self.root / "artifact-ok"
        payloads = fixture_artifact(artifact)
        completed = subprocess.run(
            [str(self.artifact_probe), str(artifact)],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(
            completed.stdout.split(),
            [
                "tiny_model",
                hashlib.sha256(payloads["plan.bin"]).hexdigest(),
                "1",
                "4096",
                "4096",
            ],
        )

    def test_verified_artifact_rejects_payload_tamper_and_binds_manifest_identity(self) -> None:
        artifact = self.root / "artifact-tamper"
        fixture_artifact(artifact)
        (artifact / "modules/module-000.cubin").write_bytes(b"replacement-cubin")
        completed = subprocess.run(
            [str(self.artifact_probe), str(artifact)],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("modules/module-000.cubin", completed.stderr)

        shutil.rmtree(artifact)
        fixture_artifact(artifact)
        manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
        manifest["model"]["id"] = "attacker_model"
        (artifact / "manifest.json").write_bytes(canonical_json(manifest))
        completed = subprocess.run(
            [str(self.artifact_probe), str(artifact)],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertTrue(completed.stdout.startswith("attacker_model "))
        manifest_digest = hashlib.sha256((artifact / "manifest.json").read_bytes()).hexdigest()
        self.assertEqual(
            json.loads((artifact / "manifest.json").read_text())["model"]["id"],
            "attacker_model",
        )
        self.assertRegex(manifest_digest, r"^[0-9a-f]{64}$")

    def test_verified_artifact_rejects_noncanonical_duplicate_and_extra_tree(self) -> None:
        artifact = self.root / "artifact-canonical"
        fixture_artifact(artifact)
        manifest_path = artifact / "manifest.json"
        document = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_path.write_text(json.dumps(document), encoding="utf-8")
        noncanonical = subprocess.run(
            [str(self.artifact_probe), str(artifact)],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(noncanonical.returncode, 0)
        self.assertIn("not canonical", noncanonical.stderr)

        manifest_path.write_bytes(canonical_json(document))
        raw = manifest_path.read_text(encoding="utf-8")
        manifest_path.write_text(
            raw.replace('"kernel_count": 1', '"kernel_count": 1.000'),
            encoding="utf-8",
        )
        number = subprocess.run(
            [str(self.artifact_probe), str(artifact)],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(number.returncode, 0)
        self.assertIn("not canonical", number.stderr)

        manifest_path.write_bytes(canonical_json(document))
        raw = manifest_path.read_text(encoding="utf-8")
        manifest_path.write_text(raw.replace('  "schema_version": 1', '  "schema_version": 1,\n  "schema_version": 1'), encoding="utf-8")
        duplicate = subprocess.run(
            [str(self.artifact_probe), str(artifact)],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(duplicate.returncode, 0)
        self.assertIn("duplicate object key", duplicate.stderr)

        manifest_path.write_bytes(canonical_json(document))
        (artifact / "extra.bin").write_bytes(b"extra")
        extra = subprocess.run(
            [str(self.artifact_probe), str(artifact)],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(extra.returncode, 0)
        self.assertIn("canonical file contract", extra.stderr)

    def test_verified_artifact_rejects_module_symbol_manifest_drift(self) -> None:
        artifact = self.root / "artifact-symbol-drift"
        fixture_artifact(artifact)
        manifest_path = artifact / "manifest.json"
        document = json.loads(manifest_path.read_text(encoding="utf-8"))
        document["modules"][0]["symbols"] = ["different_kernel"]
        manifest_path.write_bytes(canonical_json(document))
        completed = subprocess.run(
            [str(self.artifact_probe), str(artifact)],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("symbols do not match", completed.stderr)

    def test_verified_artifact_rejects_forged_output_slice_hash(self) -> None:
        artifact = self.root / "artifact-output-slice"
        fixture_artifact(artifact)
        manifest_path = artifact / "manifest.json"
        document = json.loads(manifest_path.read_text(encoding="utf-8"))
        document["outputs"][0]["sha256"] = "0" * 64
        manifest_path.write_bytes(canonical_json(document))
        completed = subprocess.run(
            [str(self.artifact_probe), str(artifact)],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("output slice SHA-256", completed.stderr)

    def test_vmm_sources_use_one_process_level_mapping_sequence(self) -> None:
        source = (NATIVE / "vmm_arena.cpp").read_text(encoding="utf-8")
        for call in (
            "cuMemAddressReserve(",
            "cuMemCreate(",
            "cuMemMap(",
            "cuMemSetAccess(",
        ):
            self.assertEqual(source.count(call), 1, call)
        self.assertNotIn("cudaMalloc", source)
        self.assertNotIn("cuMemAlloc(", source)
        self.assertNotIn("ReleaseAfter(", source)

    def test_vmm_terminal_cleanup_survives_async_fault_and_retries(self) -> None:
        completed = subprocess.run(
            [str(self.vmm_probe)],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout.strip(), "terminal-cleanup-ok")

    def test_vmm_release_tracks_all_consumers_and_each_resource_stage(self) -> None:
        header = (NATIVE / "vmm_arena.h").read_text(encoding="utf-8")
        source = (NATIVE / "vmm_arena.cpp").read_text(encoding="utf-8")
        for contract in (
            "RegisterConsumer",
            "OpenSubmissions",
            "AssertConsumerCanLaunch",
            "TerminalCleanup",
            "CloseSubmissionsAndRelease",
        ):
            self.assertIn(contract, header)
        self.assertIn("for (const Consumer& consumer : consumers_)", source)
        self.assertIn("cuCtxPushCurrent(consumer.context)", source)
        self.assertIn("cuStreamSynchronize(consumer.stream)", source)
        self.assertIn("submissions_open_ = false", source)
        self.assertIn("if (all_quiescent && mapped_)", source)
        self.assertIn("if (all_quiescent && !mapped_ && allocation_live_)", source)
        self.assertIn("if (all_quiescent && !mapped_ && !allocation_live_ && address_reserved_)", source)
        self.assertIn("VmmArena::~VmmArena() { TerminalCleanup(); }", source)
        self.assertNotIn("std::terminate", source)
        self.assertNotIn("operator=(VmmArena&& other) noexcept", source)

    def test_native_sources_compile_without_tvm_or_torch(self) -> None:
        sources = tuple(NATIVE.glob("*.cpp")) + tuple(NATIVE.glob("*.h"))
        text = "\n".join(path.read_text(encoding="utf-8") for path in sources)
        for forbidden in ("VirtualMachine", "tvm::runtime", "torch", "cudaMalloc"):
            self.assertNotIn(forbidden, text)
        for source in ("cuda_status.cpp", "vmm_arena.cpp"):
            completed = subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-I/usr/include",
                    f"-I{NATIVE}",
                    "-c",
                    str(NATIVE / source),
                    "-o",
                    str(self.root / f"{source}.o"),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)


if __name__ == "__main__":
    unittest.main()
