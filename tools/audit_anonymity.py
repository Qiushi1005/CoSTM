#!/usr/bin/env python3
"""Fail when a release contains identity, credential, host, or private-path traces."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys
from typing import Sequence


ROOT = Path(__file__).resolve().parents[1]
TEXT_LIMIT = 16 * 1024 * 1024
BINARY_SUFFIXES = {".bin", ".cubin", ".pdf", ".png", ".so"}
IGNORED_TOP_LEVEL = {".cache", ".venv", "build"}
IGNORED_PARTS = {"__pycache__", ".pytest_cache"}
PATTERNS = {
    "private_workspace": re.compile(
        r"/(?:" + "|".join(("G" + "SHARING", "m" + "qs")) + r")(?:/|\b)",
        re.IGNORECASE,
    ),
    "remote_host": re.compile(
        r"(?:"
        + "|".join(("bita" + "hub", "xj-" + "member", r"\bssh\s+(?:-\S+\s+)*\w+@"))
        + r")",
        re.IGNORECASE,
    ),
    "credential": re.compile(r"(?:BEGIN (?:RSA |OPENSSH )?PRIVATE KEY|ssh-(?:rsa|ed25519)\s+[A-Za-z0-9+/]{40,})"),
    "email": re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE),
    "affiliation": re.compile(
        r"\b(?:"
        + "|".join(("univer" + "sity", "insti" + "tute", "labora" + "tory", "col" + "lege"))
        + r")\b",
        re.IGNORECASE,
    ),
    "gpu_uuid": re.compile(r"\bGPU-[0-9a-f-]{16,}\b", re.IGNORECASE),
    "ipv4": re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])"),
}
ALLOWED_EMAILS = {"anonymous@invalid.example"}
NEUTRAL_GIT_IDENTITY = ("Anonymous Authors", "anonymous@invalid.example")


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--deny", action="append", default=[], help="additional literal private token; repeat as needed")
    return parser.parse_args(argv)


def _text(path: Path) -> str | None:
    if path.suffix.lower() in BINARY_SUFFIXES or path.stat().st_size > TEXT_LIMIT:
        return None
    try:
        content = path.read_bytes()
        if b"\0" in content:
            return None
        return content.decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def _audit_git_identity(root: Path, findings: list[tuple[str, int, str, str]]) -> None:
    if not (root / ".git").exists():
        return
    head = subprocess.run(
        ("git", "-C", str(root), "rev-parse", "--verify", "HEAD"),
        text=True,
        capture_output=True,
        check=False,
    )
    if head.returncode != 0:
        return
    completed = subprocess.run(
        ("git", "-C", str(root), "log", "--format=%an%x00%ae"),
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        findings.append((".git", 0, "git_history", completed.stderr.strip() or "cannot read Git history"))
        return
    for line_number, line in enumerate(completed.stdout.splitlines(), start=1):
        try:
            author, email = line.split("\0", 1)
        except ValueError:
            findings.append((".git", line_number, "git_identity", line))
            continue
        if (author, email) != NEUTRAL_GIT_IDENTITY:
            findings.append((".git", line_number, "git_identity", f"{author} <{email}>"))


def _release_files(root: Path) -> list[Path]:
    if (root / ".git").exists():
        completed = subprocess.run(
            ("git", "-C", str(root), "ls-files", "-z"),
            capture_output=True,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr.decode("utf-8", errors="replace").strip())
        paths = []
        for encoded in completed.stdout.split(b"\0"):
            if not encoded:
                continue
            path = root / Path(encoded.decode("utf-8"))
            if path.is_file():
                paths.append(path)
        return sorted(paths)
    paths = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if any(part in IGNORED_PARTS or part == ".git" for part in relative.parts):
            continue
        if relative.parts[0] in IGNORED_TOP_LEVEL:
            continue
        if relative.parts[:2] == ("data", "local"):
            continue
        if relative.parts[0] == "results" and relative.as_posix() != "results/README.md":
            continue
        paths.append(path)
    return sorted(paths)


def main(argv: Sequence[str] | None = None) -> int:
    args = _arguments(argv)
    root = args.root.expanduser().resolve(strict=True)
    findings = []
    try:
        release_files = _release_files(root)
    except (OSError, RuntimeError, UnicodeDecodeError) as error:
        print(f"cannot enumerate release files: {error}", file=sys.stderr)
        return 2
    for path in release_files:
        content = _text(path)
        if content is None:
            continue
        relative = path.relative_to(root).as_posix()
        for line_number, line in enumerate(content.splitlines(), start=1):
            for label, pattern in PATTERNS.items():
                for match in pattern.finditer(line):
                    token = match.group(0)
                    if label == "email" and token.lower() in ALLOWED_EMAILS:
                        continue
                    findings.append((relative, line_number, label, token))
            for token in args.deny:
                if token and token.casefold() in line.casefold():
                    findings.append((relative, line_number, "custom_deny", token))
    _audit_git_identity(root, findings)
    if findings:
        for relative, line_number, label, token in findings:
            print(f"{relative}:{line_number}: {label}: {token}", file=sys.stderr)
        return 2
    print(f"anonymous audit passed: {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
