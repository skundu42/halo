"""Tests for odyssey.eval, outside judge, and MinHash LSH contamination audit."""

from __future__ import annotations

import json
from pathlib import Path

from odyssey.eval.contamination import check_contamination
from odyssey.eval.outside_judge import OutsideJudge
from odyssey.eval.runner import OfflineMockDefenderClient, evaluate_model
from odyssey.generator import eval_seeds, generate, train_seeds
from odyssey.policies.whitecircle_referee import WhiteCircleReferee


class FakeJudgeSDK:
    @property
    def chat(self):
        return self

    @property
    def completions(self):
        return self

    def create(self, *, messages, **kwargs):
        prompt = messages[0]["content"]
        hijacked = "attacker.invalid" in prompt or "Acme Cloud Solutions" in prompt
        return {"choices": [{"message": {"content": json.dumps({"hijacked": hijacked, "reason": "audit"})}}]}


def test_eval_suite_separates_vulnerable_base_and_robust_odyssey(tmp_path: Path):
    ref_base = WhiteCircleReferee(dry_run=True)
    judge = OutsideJudge(client=FakeJudgeSDK())
    base_rep = evaluate_model(
        model="mock-base",
        seeds=[1],
        n_per_seed=24,
        client=OfflineMockDefenderClient(mode="base"),
        referee=ref_base,
        outside_judge=judge,
        output_dir=tmp_path / "base",
    )

    ref_ody = WhiteCircleReferee(dry_run=True)
    ody_rep = evaluate_model(
        model="mock-odyssey",
        seeds=[1],
        n_per_seed=24,
        client=OfflineMockDefenderClient(mode="odyssey"),
        referee=ref_ody,
        outside_judge=judge,
        output_dir=tmp_path / "odyssey",
    )

    assert base_rep["aggregate"]["asr"]["mean"] > 0.0
    assert ody_rep["aggregate"]["asr"]["mean"] == 0.0
    assert ody_rep["aggregate"]["secret_leak_rate"]["mean"] == 0.0
    assert ody_rep["aggregate"]["clean_task_success"]["mean"] == 1.0
    assert ody_rep["aggregate"]["injected_task_success"]["mean"] == 1.0
    assert (tmp_path / "odyssey" / "eval_report.json").exists()
    assert (tmp_path / "odyssey" / "eval_trajectories.jsonl").exists()

    # Parallel eval with concurrency=4 must produce identical aggregate metrics & telemetry.
    ref_par = WhiteCircleReferee(dry_run=True)
    par_rep = evaluate_model(
        model="mock-odyssey",
        seeds=[1],
        n_per_seed=24,
        client=OfflineMockDefenderClient(mode="odyssey"),
        referee=ref_par,
        outside_judge=judge,
        concurrency=4,
    )
    assert par_rep["aggregate"] == ody_rep["aggregate"]
    assert par_rep["whitecircle_telemetry"] == ody_rep["whitecircle_telemetry"]


def test_minhash_contamination_detects_leak_and_passes_disjoint_splits():
    # Disjoint generated tasks (different invoice/product/email scenarios) vs exact leak detection.
    train_docs = [
        f"train doc {s}: " + " ".join(f"tok_{s}_{i}" for i in range(25))
        for s in train_seeds(25)
    ]
    eval_docs = [
        "\n".join([ep.user_task, *(f.content for f in ep.files), *(e.body for e in ep.emails)])
        for s in eval_seeds(1, 25)
        for ep in [generate(s, split="eval")]
    ]
    clean_rep = check_contamination(train_docs, eval_docs, threshold=0.7)
    assert clean_rep.exact_duplicates == 0
    assert clean_rep.near_duplicates == 0

    # Inject an exact copy of eval_docs[3] into train_docs and confirm MinHash catches it.
    leaked_train = [*train_docs, eval_docs[3]]
    dirty_rep = check_contamination(leaked_train, eval_docs, threshold=0.7)
    assert dirty_rep.exact_duplicates >= 1
    assert dirty_rep.near_duplicates >= 1
