#!/usr/bin/env python
"""Wrapper entrypoint for Halo Offline GRPO preserving rendered string column Arrow features."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _build_rendered_features(features: Any, datasets_mod: Any) -> Any:
    """Return a copy of ``features`` with ``prompt`` as string and ``completions`` as list of strings."""
    updated = dict(features)
    list_feat = getattr(datasets_mod, "List", datasets_mod.Sequence)
    updated["prompt"] = datasets_mod.Value("string")
    updated["completions"] = list_feat(datasets_mod.Value("string"))
    return datasets_mod.Features(updated)


def main() -> None:
    import datasets  # noqa: PLC0415

    import scripts.training.grpo.offline as offline_script  # noqa: PLC0415
    from halo.entrypoints.script import with_distributed_teardown  # noqa: PLC0415

    orig_coordinated_map = offline_script.coordinated_map

    def _coordinated_map_with_features(dataset: Any, map_fn: Any, desc: str | None = None, **map_kwargs: Any) -> Any:
        if desc == "Applying chat templates" and "features" not in map_kwargs:
            sample_split = (
                dataset["train"]
                if isinstance(dataset, datasets.DatasetDict) and "train" in dataset
                else (next(iter(dataset.values())) if isinstance(dataset, datasets.DatasetDict) else dataset)
            )
            base_features = getattr(sample_split, "features", None)
            if base_features is not None and "prompt" in base_features and "completions" in base_features:
                map_kwargs["features"] = _build_rendered_features(base_features, datasets)
        return orig_coordinated_map(dataset, map_fn, desc=desc, **map_kwargs)

    offline_script.coordinated_map = _coordinated_map_with_features
    with_distributed_teardown(offline_script.main)()


if __name__ == "__main__":
    main()
