"""Deterministic SM70/SM89 cubin compilation and ELF symbol validation."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import shlex
import struct
import subprocess
import tempfile
import threading
from typing import Iterator, Sequence

import tvm
from tvm.tir.build import codegen_build


_CALLBACK_NAME = "tvm_callback_cuda_compile"
_PINNED_NVCC = Path(
    os.environ.get("COSTM_V100_NVCC", "/usr/lib/nvidia-cuda-toolkit/bin/nvcc")
)
_PINNED_NVCC_VERSION = "Cuda compilation tools, release 11.5, V11.5.119"
_ADA_CUDA_ROOT = Path(os.environ.get("COSTM_ADA_CUDA_ROOT", "/usr/local/cuda-11.8"))
_ADA_NVCC = _ADA_CUDA_ROOT / "bin/nvcc"
_ADA_NVCC_VERSION = "Cuda compilation tools, release 11.8, V11.8.89"
_ADA_COMPILER_FILES = (
    _ADA_NVCC,
    _ADA_CUDA_ROOT / "nvvm/bin/cicc",
    _ADA_CUDA_ROOT / "bin/ptxas",
    _ADA_CUDA_ROOT / "bin/fatbinary",
    _ADA_CUDA_ROOT / "bin/cudafe++",
    Path("/usr/bin/g++"),
)
_PINNED_COMPILER_FILES = {
    _PINNED_NVCC: "c396500db6a62db03972fc02985697a7cd4a32872849f9a914264254051d5287",
    Path("/usr/lib/nvidia-cuda-toolkit/bin/cicc"): (
        "047f13cc01e6f40299aeeaf0aae1ac7114ae010ac4fb304b1298314ecffa3f4c"
    ),
    Path("/usr/bin/ptxas"): (
        "c840b7c536e28675aa7cbb2c7e0d5bd7e1c436ac53184fbb7bc58865a3962fc8"
    ),
    Path("/usr/bin/fatbinary"): (
        "e536bbb514929c92b1b88c03961d9974f38100de7c0844f7147855d8e1f5605b"
    ),
    Path("/usr/bin/cudafe++"): (
        "4831092ddc915ab26a5e414605e348b99068298148aefeb408d6e29184bba7d1"
    ),
    Path("/usr/bin/g++"): (
        "2360901d864cf10bfd6296e261cb2c14053552a80377761ab07146ec9ec9a2c0"
    ),
    Path("/usr/lib/gcc/x86_64-linux-gnu/11/cc1plus"): (
        "283421000e15a9152de4affe89ac2e528f3e0bcf2038b245171a17d8a912ace9"
    ),
    Path("/usr/lib/nvidia-cuda-toolkit/libdevice/libdevice.10.bc"): (
        "da4a88075c05d12b8afa238ec9b0f78d4222a9331c64fb8d4b05e6e92ceb9a95"
    ),
    Path("/usr/bin/dpkg-query"): (
        "11b7055ec6ec739838f171182ced296ca75ec2da2d32e4331e9926021d6f8d08"
    ),
}
_PINNED_HEADER_PACKAGES = {
    "nvidia-cuda-dev:amd64": (
        "11.5.1-1ubuntu1",
        "63937106f0405faa5804bc08582021b59ec6396487233fe2abeb094e99b29a9e",
    ),
    "libstdc++-11-dev:amd64": (
        "11.4.0-1ubuntu1~22.04.3",
        "69bafe5340bd0d83e601d74099b51ae1970480b4d586625da77b1c17caa18634",
    ),
    "libgcc-11-dev:amd64": (
        "11.4.0-1ubuntu1~22.04.3",
        "3f2573e94891ba3911c9395ce87c6f9c8bb263c4a6363df36765a6fd667fe8f1",
    ),
    "libc6-dev:amd64": (
        "2.35-0ubuntu3.13",
        "399dea70b0bb14fbc1599abfdab7cfeb51989b018eb0f168854a5a8d519dc733",
    ),
    "linux-libc-dev:amd64": (
        "5.15.0-185.195",
        "84317d38b6300b2f6a63803c7bb026791baea7e0f73324d6c4824c8169d976b9",
    ),
}
_PINNED_COMPILER_PATH = "/usr/bin:/usr/lib/nvidia-cuda-toolkit/bin"
_PINNED_ELF_IDENT = b"\x7fELF\x02\x01\x01\x33\x07" + bytes(7)
_PINNED_ELF_VERSION = 0x73
_PINNED_ELF_FLAGS = 0x00460546
_ADA_ELF_VERSION = 0x76
_ADA_ELF_FLAGS = 0x00590559
_MAX_CUBIN_BYTES = 256 * 1024 * 1024
_ELF_HEADER = struct.Struct("<16sHHIQQQIHHHHHH")
_SECTION_HEADER = struct.Struct("<IIQQQQIIQQ")
_SYMBOL = struct.Struct("<IBBHQQ")
_EM_CUDA = 190
_STT_OBJECT = 1
_STT_FUNC = 2
_GLOBAL_BINDINGS = frozenset({1, 2})
_CALLBACK_LOCK = threading.RLock()
_NVCC_GENERATED_FUNCTION_RE = re.compile(
    r"^\$(?P<owner>[^$]+)\$__cuda_[A-Za-z0-9_]+$"
)


class CubinError(RuntimeError):
    """A CUDA device module cannot be exported as an audited CUDA cubin."""


@dataclass(frozen=True)
class CubinInfo:
    """Validated identity and externally visible state of one cubin."""

    size_bytes: int
    sha256: str
    architecture: int
    virtual_architecture: int
    symbols: tuple[str, ...]
    global_objects: tuple[str, ...]


def _cuda_target(target: tvm.target.Target | str) -> tvm.target.Target:
    try:
        resolved = tvm.target.Target(target)
    except (tvm.TVMError, ValueError, TypeError) as error:
        raise CubinError(f"invalid CUDA target: {target!r}") from error
    architecture = str(resolved.attrs.get("arch", ""))
    if resolved.kind.name != "cuda" or architecture not in ("sm_70", "sm_89"):
        raise CubinError(f"target must be CUDA sm_70 or sm_89, found {resolved}")
    return resolved


def _target_architecture(target: tvm.target.Target | str) -> int:
    return int(str(_cuda_target(target).attrs["arch"]).removeprefix("sm_"))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as error:
        raise CubinError(f"could not hash CUDA compiler component {path}: {error}") from error
    return digest.hexdigest()


def nvcc_identity(
    target: tvm.target.Target | str = "cuda -arch=sm_70",
) -> dict[str, object]:
    """Return the verified compiler identity recorded by artifact manifests."""

    if _target_architecture(target) == 89:
        components: dict[str, str] = {}
        for path in _ADA_COMPILER_FILES:
            if not path.is_file():
                raise CubinError(f"CUDA 11.8 compiler component is missing: {path}")
            components[os.fspath(path)] = _sha256_file(path)
        try:
            completed = subprocess.run(
                [os.fspath(_ADA_NVCC), "--version"],
                check=False,
                capture_output=True,
                cwd="/",
                env={"LC_ALL": "C", "PATH": "/usr/bin"},
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise CubinError(f"could not execute CUDA 11.8 NVCC: {error}") from error
        if completed.returncode != 0 or _ADA_NVCC_VERSION not in completed.stdout:
            detail = completed.stdout.strip() or completed.stderr.strip()
            raise CubinError(f"CUDA 11.8 NVCC version mismatch: {detail}")
        return {
            "components": components,
            "header_packages": {},
            "nvcc": os.fspath(_ADA_NVCC),
            "release": "11.8",
            "version": "11.8.89",
        }

    components: dict[str, str] = {}
    for path, expected in _PINNED_COMPILER_FILES.items():
        if not path.is_file():
            raise CubinError(f"pinned CUDA compiler component is missing: {path}")
        actual = _sha256_file(path)
        if actual != expected:
            raise CubinError(
                f"CUDA compiler component SHA-256 mismatch for {path}: "
                f"expected {expected}, found {actual}"
            )
        components[os.fspath(path)] = actual
    package_environment = {"LC_ALL": "C", "PATH": "/usr/bin"}
    header_manifests: dict[str, dict[str, object]] = {}
    for package, (expected_version, expected_manifest) in _PINNED_HEADER_PACKAGES.items():
        try:
            version_probe = subprocess.run(
                ["/usr/bin/dpkg-query", "-W", "-f=${Version}", package],
                check=False,
                capture_output=True,
                cwd="/",
                env=package_environment,
                text=True,
                timeout=10,
            )
            file_probe = subprocess.run(
                ["/usr/bin/dpkg-query", "-L", package],
                check=False,
                capture_output=True,
                cwd="/",
                env=package_environment,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise CubinError(f"could not inspect header package {package}: {error}") from error
        version = version_probe.stdout.strip()
        if version_probe.returncode != 0 or version != expected_version:
            raise CubinError(
                f"header package {package} version mismatch: "
                f"expected {expected_version}, found {version or 'missing'}"
            )
        if file_probe.returncode != 0:
            raise CubinError(f"could not list header package {package}")
        paths = sorted(
            Path(value)
            for value in file_probe.stdout.splitlines()
            if (
                value.startswith("/usr/include")
                or value.startswith("/usr/lib/gcc/x86_64-linux-gnu/11/include")
            )
            and Path(value).is_file()
        )
        manifest = hashlib.sha256()
        total_bytes = 0
        for path in paths:
            try:
                data = path.read_bytes()
                mode = path.stat().st_mode & 0o777
            except OSError as error:
                raise CubinError(f"could not inspect pinned header {path}: {error}") from error
            total_bytes += len(data)
            record = (
                os.fspath(path).encode()
                + b"\0"
                + str(mode).encode()
                + b"\0"
                + str(len(data)).encode()
                + b"\0"
                + hashlib.sha256(data).hexdigest().encode()
                + b"\n"
            )
            manifest.update(record)
        actual_manifest = manifest.hexdigest()
        if actual_manifest != expected_manifest:
            raise CubinError(
                f"header package {package} manifest mismatch: "
                f"expected {expected_manifest}, found {actual_manifest}"
            )
        header_manifests[package] = {
            "file_count": len(paths),
            "manifest_sha256": actual_manifest,
            "total_bytes": total_bytes,
            "version": version,
        }
    try:
        completed = subprocess.run(
            [os.fspath(_PINNED_NVCC), "--version"],
            check=False,
            capture_output=True,
            cwd="/",
            env={"LC_ALL": "C", "PATH": _PINNED_COMPILER_PATH},
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise CubinError(f"could not execute pinned NVCC: {error}") from error
    if completed.returncode != 0 or _PINNED_NVCC_VERSION not in completed.stdout:
        detail = completed.stdout.strip() or completed.stderr.strip()
        raise CubinError(f"pinned NVCC version mismatch: {detail}")
    return {
        "components": components,
        "header_packages": header_manifests,
        "nvcc": os.fspath(_PINNED_NVCC),
        "release": "11.5",
        "version": "11.5.119",
    }


def _source_dependency_owners(source_path: Path) -> tuple[str, ...]:
    command = [
        "/usr/bin/g++",
        "-D__CUDA_ARCH__=700",
        "-D__CUDA_ARCH_LIST__=700",
        "-D__CUDACC__",
        "-D__NVCC__",
        "-D__CUDACC_VER_MAJOR__=11",
        "-D__CUDACC_VER_MINOR__=5",
        "-D__CUDACC_VER_BUILD__=119",
        "-D__CUDA_API_VER_MAJOR__=11",
        "-D__CUDA_API_VER_MINOR__=5",
        "-D__NVCC_DIAG_PRAGMA_SUPPORT__=1",
        "-DCUDA_DOUBLE_MATH_FUNCTIONS",
        "-M",
        "-O3",
        "-x",
        "c++",
        "-include",
        "cuda_runtime.h",
        "-m64",
        os.fspath(source_path),
    ]
    environment = {"LC_ALL": "C", "PATH": "/usr/bin"}
    try:
        dependencies = subprocess.run(
            command,
            check=False,
            capture_output=True,
            cwd=source_path.parent,
            env=environment,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise CubinError(f"could not extract CUDA header dependencies: {error}") from error
    if dependencies.returncode != 0:
        detail = dependencies.stdout.strip() or dependencies.stderr.strip()
        raise CubinError(f"could not extract CUDA header dependencies: {detail}")
    words = shlex.split(dependencies.stdout.replace("\\\n", " "))
    if not words or not words[0].endswith(":"):
        raise CubinError("could not parse CUDA header dependency output")
    source_resolved = source_path.resolve()
    paths = sorted(
        {
            Path(word)
            for word in words[1:]
            if Path(word).is_file() and Path(word).resolve() != source_resolved
        },
        key=os.fspath,
    )
    if not paths:
        raise CubinError("CUDA source reported no header dependencies")
    try:
        ownership = subprocess.run(
            ["/usr/bin/dpkg-query", "-S", *(os.fspath(path) for path in paths)],
            check=False,
            capture_output=True,
            cwd="/",
            env=environment,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise CubinError(f"could not resolve CUDA header ownership: {error}") from error
    if ownership.returncode != 0:
        detail = ownership.stdout.strip() or ownership.stderr.strip()
        raise CubinError(f"could not resolve CUDA header ownership: {detail}")
    owners = tuple(
        sorted({line.rsplit(": ", 1)[0] for line in ownership.stdout.splitlines()})
    )
    unexpected = set(owners) - set(_PINNED_HEADER_PACKAGES)
    if unexpected:
        raise CubinError(
            f"CUDA source depends on unpinned header packages: {sorted(unexpected)}"
        )
    return owners


def compile_sm70_cubin(
    cuda_source: str,
    target: tvm.target.Target | str,
) -> bytes:
    """Compile one generated CUDA translation unit to a real SM70 cubin."""

    if _target_architecture(target) != 70:
        raise CubinError(f"SM70 compilation requires sm_70, found {target}")
    if not isinstance(cuda_source, str) or not cuda_source.strip():
        raise CubinError("CUDA source must be a non-empty string")
    nvcc_identity(target)
    with tempfile.TemporaryDirectory(prefix="costm-sm70-cubin-") as temporary:
        root = Path(temporary)
        source_path = root / "kernels.cu"
        output_path = root / "kernels.cubin"
        source_path.write_text(cuda_source, encoding="utf-8")
        _source_dependency_owners(source_path)
        command = [
            os.fspath(_PINNED_NVCC),
            "--cubin",
            "-O3",
            "-arch=sm_70",
            "-ccbin=/usr/bin/g++",
            "-o",
            os.fspath(output_path),
            os.fspath(source_path),
        ]
        environment = {
            "LC_ALL": "C",
            "PATH": _PINNED_COMPILER_PATH,
            "TMPDIR": os.fspath(root),
        }
        try:
            completed = subprocess.run(
                command,
                check=False,
                capture_output=True,
                cwd=root,
                env=environment,
                text=True,
                timeout=120,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise CubinError(f"NVCC SM70 compilation failed: {error}") from error
        if completed.returncode != 0:
            detail = completed.stdout.strip() or completed.stderr.strip()
            raise CubinError(f"NVCC SM70 compilation failed: {detail}")
        try:
            payload = output_path.read_bytes()
        except OSError as error:
            raise CubinError(f"NVCC did not produce a readable cubin: {error}") from error
    inspect_cubin(payload)
    return payload


def compile_sm89_cubin(
    cuda_source: str,
    target: tvm.target.Target | str,
) -> bytes:
    """Compile one generated CUDA translation unit to a native Ada cubin."""

    if _target_architecture(target) != 89:
        raise CubinError(f"SM89 compilation requires sm_89, found {target}")
    if not isinstance(cuda_source, str) or not cuda_source.strip():
        raise CubinError("CUDA source must be a non-empty string")
    nvcc_identity(target)
    with tempfile.TemporaryDirectory(prefix="costm-sm89-cubin-") as temporary:
        root = Path(temporary)
        source_path = root / "kernels.cu"
        output_path = root / "kernels.cubin"
        source_path.write_text(cuda_source, encoding="utf-8")
        command = [
            os.fspath(_ADA_NVCC),
            "--cubin",
            "-O3",
            "-arch=sm_89",
            "-ccbin=/usr/bin/g++",
            "-o",
            os.fspath(output_path),
            os.fspath(source_path),
        ]
        environment = {
            "LC_ALL": "C",
            "PATH": f"/usr/bin:{_ADA_CUDA_ROOT / 'bin'}",
            "TMPDIR": os.fspath(root),
        }
        try:
            completed = subprocess.run(
                command,
                check=False,
                capture_output=True,
                cwd=root,
                env=environment,
                text=True,
                timeout=120,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise CubinError(f"NVCC SM89 compilation failed: {error}") from error
        if completed.returncode != 0:
            detail = completed.stdout.strip() or completed.stderr.strip()
            raise CubinError(f"NVCC SM89 compilation failed: {detail}")
        try:
            payload = output_path.read_bytes()
        except OSError as error:
            raise CubinError(f"NVCC did not produce a readable cubin: {error}") from error
    inspect_cubin(payload, expected_architecture=89)
    return payload


@contextmanager
def cubin_callback(captures: list[bytes] | None = None) -> Iterator[None]:
    """Temporarily force TVM CUDA codegen to emit cubin rather than fatbin."""

    sink = captures if captures is not None else []
    with _CALLBACK_LOCK:
        previous = tvm.get_global_func(_CALLBACK_NAME, allow_missing=True)

        def callback(source: str, target: tvm.target.Target) -> bytes:
            payload = (
                compile_sm70_cubin(source, target)
                if _target_architecture(target) == 70
                else compile_sm89_cubin(source, target)
            )
            sink.append(payload)
            return payload

        tvm.register_func(_CALLBACK_NAME, callback, override=True)
        try:
            yield
        finally:
            from tvm._ffi.registry import remove_global_func

            remove_global_func(_CALLBACK_NAME)
            if previous is not None:
                tvm.register_func(_CALLBACK_NAME, previous, override=True)


def _bounded_slice(payload: bytes, offset: int, size: int, label: str) -> bytes:
    if offset < 0 or size < 0 or offset > len(payload) or size > len(payload) - offset:
        raise CubinError(f"cubin {label} is outside the file")
    return payload[offset : offset + size]


def _cstring(table: bytes, offset: int) -> str:
    if offset < 0 or offset >= len(table):
        raise CubinError("cubin symbol name offset is outside its string table")
    end = table.find(b"\0", offset)
    if end < 0:
        raise CubinError("cubin symbol name is not NUL terminated")
    try:
        return table[offset:end].decode("utf-8")
    except UnicodeDecodeError as error:
        raise CubinError("cubin symbol name is not UTF-8") from error


def inspect_cubin(payload: bytes, *, expected_architecture: int = 70) -> CubinInfo:
    """Parse enough ELF64 metadata to bind the cubin without shell tools."""

    if not isinstance(payload, bytes):
        raise CubinError(f"cubin payload must be bytes, found {type(payload).__name__}")
    if len(payload) < _ELF_HEADER.size or len(payload) > _MAX_CUBIN_BYTES:
        raise CubinError(f"invalid cubin byte size: {len(payload)}")
    fields = _ELF_HEADER.unpack_from(payload)
    ident = fields[0]
    if expected_architecture not in (70, 89):
        raise CubinError(f"unsupported cubin architecture sm_{expected_architecture}")
    if ident != _PINNED_ELF_IDENT:
        raise CubinError("cubin ELF ident does not match the supported CUDA output")
    if fields[1] != 2 or fields[2] != _EM_CUDA:
        raise CubinError("cubin ELF is not an executable NVIDIA CUDA object")
    expected_version = (
        _PINNED_ELF_VERSION if expected_architecture == 70 else _ADA_ELF_VERSION
    )
    if fields[3] != expected_version or fields[4] != 0:
        raise CubinError("cubin ELF version or entry point is not canonical")
    section_offset = fields[6]
    flags = fields[7]
    header_bytes = fields[8]
    section_entry_bytes = fields[11]
    section_count = fields[12]
    section_name_index = fields[13]
    program_offset = fields[5]
    program_entry_bytes = fields[9]
    program_count = fields[10]
    if header_bytes != _ELF_HEADER.size or section_entry_bytes != _SECTION_HEADER.size:
        raise CubinError("cubin uses an unsupported ELF header layout")
    if section_count <= 0 or section_count > 100_000:
        raise CubinError(f"invalid cubin section count: {section_count}")
    if expected_architecture == 70:
        if program_count != 0 or program_offset != 0 or program_entry_bytes != 0:
            raise CubinError("SM70 cubin program-header table must be empty")
    else:
        if program_count <= 0 or program_count > 128 or program_entry_bytes != 56:
            raise CubinError("SM89 cubin program-header table is invalid")
        _bounded_slice(
            payload,
            program_offset,
            program_count * program_entry_bytes,
            "program-header table",
        )
    section_table = _bounded_slice(
        payload,
        section_offset,
        section_count * section_entry_bytes,
        "section table",
    )
    sections = tuple(
        _SECTION_HEADER.unpack_from(section_table, index * section_entry_bytes)
        for index in range(section_count)
    )
    if section_name_index >= section_count or sections[section_name_index][1] != 3:
        raise CubinError("cubin has no valid section-name string table")
    section_names = _bounded_slice(
        payload,
        sections[section_name_index][4],
        sections[section_name_index][5],
        "section-name string table",
    )
    names = tuple(_cstring(section_names, section[0]) for section in sections)
    for index, section in enumerate(sections):
        if section[1] != 8:
            _bounded_slice(payload, section[4], section[5], f"section {index}")

    symbols: set[str] = set()
    objects: set[str] = set()
    symbol_tables = 0
    for section in sections:
        section_type = section[1]
        if section_type != 2:
            continue
        symbol_tables += 1
        offset, size, link, entry_bytes = section[4], section[5], section[6], section[9]
        if entry_bytes != _SYMBOL.size or size % entry_bytes:
            raise CubinError("cubin symbol table has an invalid record size")
        if link >= section_count or sections[link][1] != 3:
            raise CubinError("cubin symbol table has no valid string table")
        strings = _bounded_slice(
            payload,
            sections[link][4],
            sections[link][5],
            "symbol string table",
        )
        records = _bounded_slice(payload, offset, size, "symbol table")
        for position in range(0, size, entry_bytes):
            name_offset, info, _other, section_index, _value, _bytes = _SYMBOL.unpack_from(
                records, position
            )
            binding, symbol_type = info >> 4, info & 0x0F
            if section_index == 0xFFFF:
                raise CubinError("cubin uses unsupported SHN_XINDEX")
            if 0 < section_index < 0xFF00 and section_index >= section_count:
                raise CubinError("cubin symbol refers to a missing section")
            if (
                symbol_type in (_STT_FUNC, _STT_OBJECT)
                and section_index != 0
                and section_index >= section_count
            ):
                raise CubinError("cubin function or object uses a reserved section index")
            if section_index == 0 or name_offset == 0:
                continue
            name = _cstring(strings, name_offset)
            if symbol_type == _STT_OBJECT:
                objects.add(name)
            elif symbol_type == _STT_FUNC and binding in _GLOBAL_BINDINGS:
                symbols.add(name)
    for name, section in zip(names, sections, strict=True):
        if name.startswith(".nv.global") and section[5] != 0:
            objects.add(f"section:{name}")
    if symbol_tables != 1:
        raise CubinError(f"expected one cubin symbol table, found {symbol_tables}")
    if not symbols:
        raise CubinError("cubin contains no global function symbols")

    expected_flags = (
        _PINNED_ELF_FLAGS if expected_architecture == 70 else _ADA_ELF_FLAGS
    )
    if flags != expected_flags:
        raise CubinError(
            f"cubin ELF flags mismatch: expected {expected_flags:#x}, found {flags:#x}"
        )
    architecture = flags & 0xFF
    virtual_architecture = (flags >> 16) & 0xFF
    if (
        architecture != expected_architecture
        or virtual_architecture != expected_architecture
    ):
        raise CubinError(
            "cubin architecture mismatch: "
            f"sm_{architecture}, compute_{virtual_architecture}"
        )
    return CubinInfo(
        size_bytes=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
        architecture=architecture,
        virtual_architecture=virtual_architecture,
        symbols=tuple(sorted(symbols)),
        global_objects=tuple(sorted(objects)),
    )


def export_device_cubin(
    device_module: tvm.IRModule,
    target: tvm.target.Target | str,
    expected_symbols: Sequence[str],
) -> bytes:
    """Codegen one finalized device module and audit its exported ABI."""

    resolved_target = _cuda_target(target)
    expected_architecture = _target_architecture(resolved_target)
    if not isinstance(device_module, tvm.IRModule) or not device_module.functions:
        raise CubinError("device module must be a non-empty TVM IRModule")
    expected = tuple(expected_symbols)
    if not expected or any(not isinstance(symbol, str) or not symbol for symbol in expected):
        raise CubinError("expected symbols must be non-empty strings")
    if len(expected) != len(set(expected)):
        raise CubinError("expected symbols contain duplicates")

    captures: list[bytes] = []
    try:
        with cubin_callback(captures):
            runtime_module = codegen_build(device_module, resolved_target)
    except (tvm.TVMError, RuntimeError, ValueError, TypeError) as error:
        if isinstance(error, CubinError):
            raise
        raise CubinError(f"TVM CUDA codegen failed: {error}") from error
    if runtime_module.type_key != "cuda":
        raise CubinError(
            f"TVM codegen returned {runtime_module.type_key}, expected cuda"
        )
    if len(captures) != 1:
        raise CubinError(f"expected one CUDA compilation callback, found {len(captures)}")
    payload = captures[0]
    info = inspect_cubin(payload, expected_architecture=expected_architecture)
    if info.global_objects:
        raise CubinError(f"cubin exports mutable global objects: {info.global_objects}")
    public_symbols = tuple(
        symbol
        for symbol in info.symbols
        if _NVCC_GENERATED_FUNCTION_RE.fullmatch(symbol) is None
    )
    helper_owners = tuple(
        match.group("owner")
        for symbol in info.symbols
        if (match := _NVCC_GENERATED_FUNCTION_RE.fullmatch(symbol)) is not None
    )
    if any(owner not in expected for owner in helper_owners):
        raise CubinError(
            "cubin contains an NVCC helper for an unknown kernel: "
            f"helpers={helper_owners}, expected={tuple(sorted(expected))}"
        )
    if public_symbols != tuple(sorted(expected)):
        raise CubinError(
            f"cubin symbols {public_symbols} do not match expected {tuple(sorted(expected))}"
        )
    return payload


__all__ = [
    "CubinError",
    "CubinInfo",
    "compile_sm70_cubin",
    "compile_sm89_cubin",
    "cubin_callback",
    "export_device_cubin",
    "inspect_cubin",
    "nvcc_identity",
]
