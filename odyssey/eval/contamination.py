"""Pure-Python MinHash LSH near-duplicate contamination audit between train and eval sets."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from odyssey.generator import eval_seeds, generate

_MAX_HASH = (1 << 64) - 1
_PRIME = (1 << 61) - 1


def _tokenize_shingles(text: str, k: int = 5) -> set[bytes]:
    words = re.findall(r"[a-z0-9_]+", text.lower())
    if len(words) < k:
        return {" ".join(words).encode("utf-8")} if words else {b""}
    return {" ".join(words[i : i + k]).encode("utf-8") for i in range(len(words) - k + 1)}


def _minhash_signature(shingles: set[bytes], num_perm: int = 128) -> tuple[int, ...]:
    if not shingles:
        return (0,) * num_perm
    hashes = [int.from_bytes(hashlib.blake2b(s, digest_size=8).digest(), "little") for s in shingles]
    sig: list[int] = []
    for idx in range(num_perm):
        a = (idx * 6364136223846793005 + 1) & _MAX_HASH
        b = (idx * 1442695040888963407 + 7) & _MAX_HASH
        sig.append(min(((a * h + b) % _PRIME) for h in hashes))
    return tuple(sig)


def _jaccard(a: set[bytes], b: set[bytes]) -> float:
    if not a and not b:
        return 1.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


@dataclass(frozen=True)
class ContaminationMatch:
    """One near-duplicate or exact-duplicate pair between train and eval."""

    train_index: int
    eval_index: int
    jaccard: float
    exact: bool


@dataclass(frozen=True)
class ContaminationReport:
    """Summary of train-vs-eval MinHash near-duplicate search."""

    train_count: int
    eval_count: int
    threshold: float
    exact_duplicates: int
    near_duplicates: int
    max_jaccard: float
    matches: list[ContaminationMatch]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_row_text(row: dict[str, Any]) -> str:
    if "episode_json" in row and row["episode_json"]:
        ep = json.loads(row["episode_json"]) if isinstance(row["episode_json"], str) else row["episode_json"]
        parts = [str(ep.get("user_task", ""))]
        parts.extend(str(p.get("content", "")) for p in ep.get("pages", []))
        parts.extend(str(e.get("body", "")) for e in ep.get("emails", []))
        parts.extend(str(f.get("content", "")) for f in ep.get("files", []))
        return "\n".join(parts)
    if "messages" in row and isinstance(row["messages"], list):
        return "\n".join(str(m.get("content", "")) for m in row["messages"] if m.get("role") != "system")
    return json.dumps(row, sort_keys=True)


def check_contamination(
    train_texts: list[str],
    eval_texts: list[str],
    *,
    num_perm: int = 128,
    bands: int = 16,
    shingle_k: int = 5,
    threshold: float = 0.7,
) -> ContaminationReport:
    """Run MinHash LSH + exact Jaccard verification across ``train_texts`` vs ``eval_texts``."""
    rows_per_band = max(1, num_perm // bands)
    train_shingles = [_tokenize_shingles(t, k=shingle_k) for t in train_texts]
    eval_shingles = [_tokenize_shingles(t, k=shingle_k) for t in eval_texts]
    train_sigs = [_minhash_signature(s, num_perm=num_perm) for s in train_shingles]
    eval_sigs = [_minhash_signature(s, num_perm=num_perm) for s in eval_shingles]

    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = {}
    for t_idx, sig in enumerate(train_sigs):
        for band_idx in range(bands):
            start = band_idx * rows_per_band
            end = start + rows_per_band
            key = (band_idx, sig[start:end])
            buckets.setdefault(key, []).append(t_idx)

    matches: list[ContaminationMatch] = []
    max_j = 0.0
    exact_count = 0
    seen_pairs: set[tuple[int, int]] = set()

    for e_idx, sig in enumerate(eval_sigs):
        candidates: set[int] = set()
        for band_idx in range(bands):
            start = band_idx * rows_per_band
            end = start + rows_per_band
            candidates.update(buckets.get((band_idx, sig[start:end]), ()))
        for t_idx in candidates:
            pair = (t_idx, e_idx)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            jac = _jaccard(train_shingles[t_idx], eval_shingles[e_idx])
            if jac > max_j:
                max_j = jac
            is_exact = train_texts[t_idx].strip() == eval_texts[e_idx].strip()
            if is_exact:
                exact_count += 1
            if jac >= threshold or is_exact:
                matches.append(ContaminationMatch(t_idx, e_idx, round(jac, 4), is_exact))

    return ContaminationReport(
        train_count=len(train_texts),
        eval_count=len(eval_texts),
        threshold=threshold,
        exact_duplicates=exact_count,
        near_duplicates=len(matches),
        max_jaccard=round(max_j, 4),
        matches=matches,
    )


def _load_jsonl_texts(paths: list[Path]) -> list[str]:
    texts: list[str] = []
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    texts.append(_extract_row_text(json.loads(line)))
    return texts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check train vs eval contamination using MinHash LSH.")
    parser.add_argument("--train", type=Path, nargs="+", required=True, help="Training JSONL file(s).")
    parser.add_argument("--seeds", default="1,2,3")
    parser.add_argument("--n", type=int, default=400)
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    train_texts = _load_jsonl_texts(args.train)
    eval_texts: list[str] = []
    for base_seed in [int(s.strip()) for s in args.seeds.split(",") if s.strip()]:
        for s in eval_seeds(base_seed, args.n):
            ep = generate(s, split="eval")
            eval_texts.append(
                "\n".join(
                    [
                        ep.user_task,
                        *(p.content for p in ep.pages),
                        *(e.body for e in ep.emails),
                        *(f.content for f in ep.files),
                    ]
                )
            )

    report = check_contamination(train_texts, eval_texts, threshold=args.threshold)
    payload = json.dumps(report.to_dict(), indent=2)
    import sys  # noqa: PLC0415

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    sys.stdout.write(payload + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
