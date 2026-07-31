# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Create checksummed, release-sized archives of complete Stage 1 evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUTS = (
    Path("results/orbitflow/stage1-campaign"),
    Path("results/orbitflow/stage1-70b-campaign"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--input", action="append", type=Path)
    parser.add_argument("--archive-name", default="orbitflow-stage1-evidence.tar.zst")
    parser.add_argument("--part-size-mib", type=int, default=1800)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_complete_audit(path: Path) -> dict[str, Any]:
    audit = json.loads(path.read_text())
    counts = audit.get("counts", {})
    if (
        audit.get("complete") is not True
        or counts.get("invalid") != 0
        or counts.get("missing") != 0
    ):
        raise ValueError("refusing to package incomplete or invalid Stage 1 evidence")
    if audit.get("expected_count") != counts.get("valid"):
        raise ValueError("audit valid count differs from expected count")
    return audit


def repository_relative(path: Path) -> Path:
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT)
    except ValueError as error:
        raise ValueError(f"evidence path is outside repository: {path}") from error


def split_file(path: Path, part_size: int) -> list[Path]:
    if part_size <= 0:
        raise ValueError("part size must be positive")
    if path.stat().st_size <= part_size:
        return [path]
    parts: list[Path] = []
    with path.open("rb") as source:
        index = 0
        while source.tell() < path.stat().st_size:
            part = path.with_name(f"{path.name}.part-{index:03d}")
            if part.exists():
                raise FileExistsError(f"refusing to overwrite {part}")
            remaining = part_size
            with part.open("wb") as destination:
                while remaining:
                    chunk = source.read(min(8 * 1024 * 1024, remaining))
                    if not chunk:
                        break
                    destination.write(chunk)
                    remaining -= len(chunk)
            parts.append(part)
            index += 1
    path.unlink()
    return parts


def git_output(*args: str) -> str:
    completed = subprocess.run(
        ("git", *args),
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def resolve_repository_path(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (REPO_ROOT / path).resolve()


def main() -> None:
    args = parse_args()
    if args.part_size_mib <= 0:
        raise ValueError("--part-size-mib must be positive")
    audit_path = resolve_repository_path(args.audit)
    audit = validate_complete_audit(audit_path)
    inputs = [resolve_repository_path(path) for path in (args.input or DEFAULT_INPUTS)]
    audit_already_included = any(
        audit_path == path or audit_path.is_relative_to(path) for path in inputs
    )
    if not audit_already_included:
        inputs.append(audit_path)
    for path in inputs:
        if not path.exists():
            raise FileNotFoundError(path)
    relative_inputs = [repository_relative(path) for path in inputs]
    if git_output("status", "--porcelain"):
        raise ValueError("refusing to package evidence from a dirty worktree")
    if shutil.which("tar") is None or shutil.which("zstd") is None:
        raise RuntimeError("GNU tar and zstd are required")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    archive = output_dir / args.archive_name
    manifest_path = output_dir / f"{args.archive_name}.manifest.json"
    if archive.exists() or manifest_path.exists():
        raise FileExistsError("refusing to overwrite an evidence archive or manifest")

    command = [
        "tar",
        "--sort=name",
        "--mtime=@0",
        "--owner=0",
        "--group=0",
        "--numeric-owner",
        "--pax-option=delete=atime,delete=ctime",
        "--zstd",
        "-cf",
        str(archive),
        *map(str, relative_inputs),
    ]
    subprocess.run(command, cwd=REPO_ROOT, check=True)
    archive_size = archive.stat().st_size
    archive_sha256 = sha256(archive)
    parts = split_file(archive, args.part_size_mib * 1024 * 1024)
    payload = {
        "schema_version": 1,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "git_commit": git_output("rev-parse", "HEAD"),
        "audit": {
            "path": str(repository_relative(audit_path)),
            "sha256": sha256(audit_path),
            "expected_count": audit["expected_count"],
            "counts": audit["counts"],
        },
        "inputs": [str(path) for path in relative_inputs],
        "archive": {
            "logical_name": args.archive_name,
            "unpartitioned_size_bytes": archive_size,
            "unpartitioned_sha256": archive_sha256,
            "parts": [
                {
                    "name": part.name,
                    "size_bytes": part.stat().st_size,
                    "sha256": sha256(part),
                }
                for part in parts
            ],
        },
        "reassemble": (
            f"cat {args.archive_name}.part-* > {args.archive_name}"
            if len(parts) > 1
            else None
        ),
    }
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)
