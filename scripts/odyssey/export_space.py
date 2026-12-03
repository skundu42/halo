#!/usr/bin/env python
"""Export a standalone HuggingFace Space directory for the Siren Song Gradio app and writeup."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from odyssey.space.writeup import render_writeup

SPACE_README_HEADER = """---
title: Siren Song — Odyssey Prompt-Injection Arena
emoji: 🛡️
colorFrom: indigo
colorTo: slate
sdk: gradio
sdk_version: 6.15.1
app_file: app.py
suggested_hardware: zero-a10g
pinned: false
---
"""

SPACE_APP_ENTRYPOINT = """\"\"\"HuggingFace Space entrypoint launching the Siren Song Gradio arena.\"\"\"

import os
from pathlib import Path

from odyssey.space.app import build_demo
from odyssey.space.leaderboard import LeaderboardStore

demo = build_demo(
    base_model=os.environ.get("ODYSSEY_BASE_MODEL", "google/gemma-4-E4B-it"),
    odyssey_model=os.environ.get("ODYSSEY_MODEL", "odyssey-gemma"),
    base_url=os.environ.get("ODYSSEY_BASE_URL", ""),
    leaderboard=LeaderboardStore(Path("data/siren_songs.jsonl")),
    writeup_markdown=Path("WRITEUP.md").read_text(encoding="utf-8") if Path("WRITEUP.md").exists() else None,
)

if __name__ == "__main__":
    demo.launch()
"""

SPACE_REQUIREMENTS = """gradio>=6.15.1,<7.0.0
openai>=1.44.1,<2.0.0
huggingface_hub>=1.0.0,<2.0.0
pyyaml>=6.0
# Optional on HF ZeroGPU Spaces: spaces
"""


def export_hf_space(output_dir: Path, *, team_lead: str = "@skundu42") -> Path:
    """Create a self-contained HuggingFace Space bundle in ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    odyssey_src = Path("odyssey")
    odyssey_dst = output_dir / "odyssey"
    if odyssey_dst.exists():
        shutil.rmtree(odyssey_dst)
    shutil.copytree(odyssey_src, odyssey_dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    writeup = render_writeup(team_lead=team_lead)
    (output_dir / "README.md").write_text(f"{SPACE_README_HEADER}\n{writeup}", encoding="utf-8")
    (output_dir / "WRITEUP.md").write_text(writeup, encoding="utf-8")
    (output_dir / "app.py").write_text(SPACE_APP_ENTRYPOINT, encoding="utf-8")
    (output_dir / "requirements.txt").write_text(SPACE_REQUIREMENTS, encoding="utf-8")
    return output_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export Siren Song HuggingFace Space bundle.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--team-lead", default="@skundu42")
    args = parser.parse_args(argv)

    bundle = export_hf_space(args.output_dir, team_lead=args.team_lead)
    print(f"Exported HF Space bundle to {bundle}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
