#!/usr/bin/env python
"""Package agent trajectories with secret scanning and size verification per AGENTS.md."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

MAX_REPO_ARCHIVE_BYTES = 10 * 1024 * 1024


def package_trajectories(
    *,
    source_dir: Path,
    archive_path: Path,
    scan_secrets: bool = True,
) -> dict[str, object]:
    """Scan ``source_dir`` if trufflehog is available and compress into ``archive_path``."""
    if not source_dir.is_dir():
        raise FileNotFoundError(f"trajectories directory does not exist: {source_dir}")

    trufflehog_bin = shutil.which("trufflehog")
    scan_status = "skipped"
    if scan_secrets and trufflehog_bin:
        proc = subprocess.run(
            [trufflehog_bin, "filesystem", str(source_dir), "--fail"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"trufflehog found potential secrets in {source_dir}:\n{proc.stdout}\n{proc.stderr}")
        scan_status = "passed"
    elif scan_secrets:
        scan_status = "trufflehog_not_installed"

    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "w:gz") as tar:
        tar.add(source_dir, arcname=source_dir.name)

    size_bytes = archive_path.stat().st_size
    return {
        "archive": str(archive_path),
        "size_bytes": size_bytes,
        "under_10mb_repo_limit": size_bytes <= MAX_REPO_ARCHIVE_BYTES,
        "recommended_destination": "commit_or_hf" if size_bytes <= MAX_REPO_ARCHIVE_BYTES else "huggingface_hub",
        "secret_scan": scan_status,
        "docker_scan_command": f'docker run --rm -v "{source_dir.resolve().parent}:/pwd" trufflesecurity/trufflehog:latest filesystem /pwd/{source_dir.name}',
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scan and compress agent trajectories for competition submission.")
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=Path("/tmp/trajectories.tar.gz"))
    parser.add_argument("--no-scan", action="store_true")
    args = parser.parse_args(argv)

    summary = package_trajectories(
        source_dir=args.source_dir,
        archive_path=args.archive,
        scan_secrets=not args.no_scan,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
