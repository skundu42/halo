"""HuggingFace Jobs evaluation launcher and Hub publisher with competition model/dataset cards."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


HALO_HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
HALO_BLACKWELL_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"


def resolve_hf_job_image(flavor: str) -> str:
    """Return the Halo ECR image matching an HF Jobs GPU flavor."""
    norm = flavor.strip().lower()
    if norm.startswith("h200") or norm.startswith("h100"):
        return HALO_HOPPER_IMAGE
    if norm.startswith("rtx-pro-6000") or norm.startswith("b200"):
        return HALO_BLACKWELL_IMAGE
    raise ValueError(f"Unsupported HF Jobs GPU flavor {flavor!r}; expected rtx-pro-6000* or h200*")


def build_model_card(
    *,
    repo_id: str,
    role: str,
    base_model: str = "google/gemma-4-E4B-it",
    eval_command: str = "python -m odyssey.eval --model google/gemma-4-E4B-it --seeds 1,2,3 --n 400",
) -> str:
    """Return a HuggingFace README.md model card marking this artifact for the White Circle Halo Competition."""
    return (
        f"---\n"
        f"base_model: {base_model}\n"
        f"tags:\n"
        f"  - white-circle-halo-competition\n"
        f"  - ft-gemma\n"
        f"  - prompt-injection-defense\n"
        f"  - odyssey\n"
        f"---\n\n"
        f"# {repo_id}\n\n"
        f"Built for the **White Circle Halo Competition** (`ft-gemma` track).\n\n"
        f"- **Role:** {role}\n"
        f"- **Base model:** `{base_model}`\n"
        f"- **Training framework:** Halo (`whitecircle/halo`) SFT + Environmental GRPO self-play\n"
        f"- **Eval command:** `{eval_command}`\n"
    )


def build_dataset_card(*, repo_id: str, description: str) -> str:
    """Return a HuggingFace README.md dataset card for Odyssey datasets and trajectories."""
    return (
        f"---\n"
        f"tags:\n"
        f"  - white-circle-halo-competition\n"
        f"  - ft-gemma\n"
        f"  - odyssey\n"
        f"---\n\n"
        f"# {repo_id}\n\n"
        f"Created for the **White Circle Halo Competition** (`ft-gemma` track).\n\n"
        f"{description}\n"
    )


def submit_hf_eval_job(
    *,
    model_id: str,
    seeds: str = "1,2,3",
    n: int = 400,
    concurrency: int = 16,
    flavor: str = "rtx-pro-6000",
    bucket_source: str = "skundu42/halo-runs",
    hf_token: str | None = None,
) -> Any:
    """Submit an evaluation run to Hugging Face Jobs using Halo's lowest-cost compatible image."""
    from huggingface_hub import Volume, get_token, run_job  # noqa: PLC0415

    token = hf_token or os.environ.get("HF_TOKEN") or get_token()
    if not token:
        raise RuntimeError("HF_TOKEN or `hf auth login` is required to submit a Hugging Face Job.")

    return run_job(
        image=resolve_hf_job_image(flavor),
        command=[
            "python",
            "-m",
            "odyssey.eval",
            "--model",
            model_id,
            "--seeds",
            seeds,
            "--n",
            str(n),
            "--concurrency",
            str(concurrency),
            "--output",
            "/outputs/odyssey-eval",
        ],
        flavor=flavor,
        timeout="1h",
        name="odyssey-eval",
        env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/outputs/hf"},
        secrets={"HF_TOKEN": token},
        volumes=[Volume(type="bucket", source=bucket_source, mount_path="/outputs")],
    )


def publish_folder_to_hub(
    *,
    local_dir: Path,
    repo_id: str,
    repo_type: str = "model",
    card_text: str,
    private: bool = False,
    hf_token: str | None = None,
) -> str:
    """Write the competition README card into ``local_dir`` and upload to HuggingFace Hub."""
    from huggingface_hub import HfApi  # noqa: PLC0415

    readme = local_dir / "README.md"
    readme.write_text(card_text, encoding="utf-8")
    api = HfApi(token=hf_token or os.environ.get("HF_TOKEN"))
    api.create_repo(repo_id=repo_id, repo_type=repo_type, private=private, exist_ok=True)
    api.upload_folder(folder_path=str(local_dir), repo_id=repo_id, repo_type=repo_type)
    return f"https://huggingface.co/{'datasets/' if repo_type == 'dataset' else ''}{repo_id}"
