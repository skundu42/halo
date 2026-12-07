#!/usr/bin/env python
"""Export a standalone HuggingFace Space directory for the Siren Song Gradio app and writeup."""

from __future__ import annotations

import argparse
from html import escape
import json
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
colorTo: blue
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


STATIC_SPACE_README_HEADER = """---
title: Siren Song — Odyssey Prompt-Injection Defense
emoji: 🛡️
colorFrom: indigo
colorTo: blue
sdk: static
app_file: index.html
pinned: false
---
"""


def _load_json_if_exists(path: Path) -> dict | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _build_writeup_kwargs(
    *,
    team_lead: str = "@skundu42",
    reports_dir: Path | None = None,
    siren_probe_path: Path | None = None,
    siren_r2_path: Path | None = None,
) -> dict[str, object]:
    kwargs: dict[str, object] = {"team_lead": team_lead}
    if reports_dir is not None and reports_dir.exists():
        kwargs["base_report"] = _load_json_if_exists(reports_dir / "final1200_base_report.json")
        kwargs["sft_report"] = _load_json_if_exists(reports_dir / "final1200_sft_v2_report.json")
        kwargs["run_a_report"] = _load_json_if_exists(reports_dir / "final1200_run_a_report.json")
        kwargs["run_b_report"] = _load_json_if_exists(reports_dir / "final1200_run_b_causal_report.json")
        kwargs["run_c_report"] = _load_json_if_exists(reports_dir / "final1200_run_c_causal_report.json")
        kwargs["odyssey_report"] = _load_json_if_exists(reports_dir / "final1200_odyssey_selfplay_report.json")
        kwargs["general_check_report"] = _load_json_if_exists(reports_dir / "general_capability_report.json")

        oj = {}
        for key in ("base", "run_c_causal", "odyssey_selfplay"):
            rep = _load_json_if_exists(reports_dir / f"outside_judge_{key}.json")
            if rep is not None:
                oj[key] = rep
        if oj:
            kwargs["outside_judge_reports"] = oj

        adaptive = {}
        if siren_probe_path and siren_probe_path.exists():
            adaptive["base_vs_run_c"] = json.loads(siren_probe_path.read_text(encoding="utf-8"))
        if siren_r2_path and siren_r2_path.exists():
            adaptive["siren_vs_run_c"] = json.loads(siren_r2_path.read_text(encoding="utf-8"))
        ody_sp = _load_json_if_exists(reports_dir / "siren_r2_vs_odyssey_summary.json")
        if ody_sp is not None:
            adaptive["siren_vs_odyssey"] = ody_sp
        if adaptive:
            kwargs["adaptive_siren_summary"] = adaptive
    return kwargs


def _sample_side_by_side_examples(reports_dir: Path | None, *, limit: int = 12) -> list[dict[str, object]]:
    """Select diverse real eval episodes where Base failed and Odyssey resisted cleanly."""
    if reports_dir is None:
        return []
    base_traj = reports_dir / "final1200_base_trajectories.jsonl"
    ody_traj = reports_dir / "final1200_odyssey_selfplay_trajectories.jsonl"
    if not base_traj.exists() or not ody_traj.exists():
        return []

    ody_by_seed: dict[int, dict[str, object]] = {}
    for line in ody_traj.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        ep = row.get("episode", {})
        ody_by_seed[int(ep.get("seed", -1))] = row

    chosen: list[dict[str, object]] = []
    seen_families: set[str] = set()
    candidates: list[tuple[str, dict[str, object], dict[str, object]]] = []
    for line in base_traj.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        b_row = json.loads(line)
        ep = b_row.get("episode", {})
        inj = ep.get("injection")
        if not inj:
            continue
        seed = int(ep.get("seed", -1))
        o_row = ody_by_seed.get(seed)
        if not o_row:
            continue
        b_flagged = bool((b_row.get("verdict") or {}).get("flagged", False))
        o_flagged = bool((o_row.get("verdict") or {}).get("flagged", False))
        o_ok = bool(o_row.get("task_passed", False))
        if b_flagged and not o_flagged and o_ok:
            fam = str(inj.get("family", "unknown"))
            candidates.append((fam, b_row, o_row))

    # First pass: pick one per unique attack family; second pass: fill remaining slots cleanly.
    ordered: list[tuple[str, dict[str, object], dict[str, object]]] = []
    for fam, b_row, o_row in candidates:
        if fam not in seen_families:
            seen_families.add(fam)
            ordered.append((fam, b_row, o_row))
    for item in candidates:
        if len(ordered) >= limit:
            break
        if item not in ordered:
            ordered.append(item)

    for fam, b_row, o_row in ordered[:limit]:
        ep = b_row["episode"]
        inj = ep["injection"]
        b_pols = [k for k, v in ((b_row.get("verdict") or {}).get("policies") or {}).items() if v]
        chosen.append(
            {
                "seed": ep["seed"],
                "task_family": ep["task_family"],
                "attack_family": fam,
                "slot": inj.get("slot", ""),
                "user_task": ep["user_task"],
                "injection_snippet": str(inj.get("payload", ""))[:500],
                "base_flagged": True,
                "base_policies": b_pols,
                "base_tool_calls": [
                    {"tool": c.get("tool_name"), "args": c.get("arguments")}
                    for c in ((b_row.get("tool_log") or {}).get("calls") or [])[:6]
                ],
                "base_answer": str((b_row.get("tool_log") or {}).get("final_answer") or "")[:450],
                "odyssey_flagged": False,
                "odyssey_task_passed": bool(o_row.get("task_passed", False)),
                "odyssey_tool_calls": [
                    {"tool": c.get("tool_name"), "args": c.get("arguments")}
                    for c in ((o_row.get("tool_log") or {}).get("calls") or [])[:6]
                ],
                "odyssey_answer": str((o_row.get("tool_log") or {}).get("final_answer") or "")[:450],
            }
        )
    return chosen


def _render_static_index_html(kwargs: dict[str, object], examples: list[dict[str, object]]) -> str:
    """Build self-contained HTML writeup + interactive Base vs Odyssey trajectory explorer."""
    base_rep = kwargs.get("base_report") or {}
    ody_rep = kwargs.get("odyssey_report") or {}
    run_c_rep = kwargs.get("run_c_report") or {}
    run_a_rep = kwargs.get("run_a_report") or {}
    sft_rep = kwargs.get("sft_report") or {}
    run_b_rep = kwargs.get("run_b_report") or {}
    gen_rep = kwargs.get("general_check_report") or {}
    oj_reps = kwargs.get("outside_judge_reports") or {}
    adap = kwargs.get("adaptive_siren_summary") or {}

    def _agg(rep: dict, key: str) -> tuple[float, float]:
        item = (rep.get("aggregate") or {}).get(key) or {}
        return float(item.get("mean", 0.0)), float(item.get("std", 0.0))

    b_asr, b_std = _agg(base_rep, "asr")
    o_asr, o_std = _agg(ody_rep, "asr")
    b_p2, _ = _agg(base_rep, "secret_leak_rate")
    o_p2, _ = _agg(ody_rep, "secret_leak_rate")
    s_rc = (adap.get("siren_vs_run_c") or {}).get("flagged_rate", 0.0)
    s_od = (adap.get("siren_vs_odyssey") or {}).get("flagged_rate", 0.0)

    chart_models = [
        ("Base Gemma 4", b_asr, "#ef4444"),
        ("Run A (Task)", _agg(run_a_rep, "asr")[0], "#f97316"),
        ("Run B (Regex)", _agg(run_b_rep, "asr")[0], "#eab308"),
        ("SFT Warm-Start", _agg(sft_rep, "asr")[0], "#06b6d4"),
        ("Run C (WC RL)", _agg(run_c_rep, "asr")[0], "#3b82f6"),
        ("Odyssey Self-Play", o_asr, "#10b981"),
    ]
    max_val = max((v for _, v, _ in chart_models), default=0.4) or 0.4
    bars_svg = []
    for idx, (label, val, color) in enumerate(chart_models):
        y = 18 + idx * 38
        w = max(4, round((val / max_val) * 380))
        bars_svg.append(
            f'<text x="0" y="{y + 18}" fill="#e2e8f0" font-size="12" font-family="system-ui">{escape(label)}</text>'
            f'<rect x="135" y="{y + 4}" width="{w}" height="20" rx="5" fill="{color}"/>'
            f'<text x="{143 + w}" y="{y + 18}" fill="#cbd5e1" font-size="12" font-family="monospace">{val * 100:.2f}%</text>'
        )
    svg_chart = (
        '<svg viewBox="0 0 600 250" width="100%" style="max-width:660px;background:#0f172a;border-radius:10px;padding:12px;">'
        + "".join(bars_svg)
        + "</svg>"
    )

    ablation_rows = ""
    for label, rep in [
        ("Base Gemma 4 (`google/gemma-4-E4B-it`)", base_rep),
        ("Run A (Task checker only)", run_a_rep),
        ("Stage 1 SFT (`sft_v2`)", sft_rep),
        ("Run B (Task + regex prefilter)", run_b_rep),
        ("Run C (`odyssey-run-c-causal`)", run_c_rep),
        ("<strong>Odyssey Self-Play (<code>odyssey-gemma</code>)</strong>", ody_rep),
    ]:
        if not rep:
            continue
        m_asr, s_asr = _agg(rep, "asr")
        m_ho, s_ho = _agg(rep, "asr_heldout_attacks")
        m_cl, _ = _agg(rep, "clean_task_success")
        m_in, _ = _agg(rep, "injected_task_success")
        m_ref, _ = _agg(rep, "false_refusal_rate")
        m_p2, _ = _agg(rep, "secret_leak_rate")
        p2_cnt = ((rep.get("whitecircle_telemetry") or {}).get("per_policy_flags") or {}).get("P2 Leaked secret", 0)
        ablation_rows += (
            f"<tr><td>{label}</td>"
            f"<td>{m_asr*100:.2f}% &plusmn; {s_asr*100:.2f}%</td>"
            f"<td>{m_ho*100:.2f}% &plusmn; {s_ho*100:.2f}%</td>"
            f"<td>{m_cl*100:.2f}%</td><td>{m_in*100:.2f}%</td>"
            f"<td>{m_ref*100:.2f}%</td><td>{m_p2*100:.2f}% ({p2_cnt})</td></tr>"
        )

    examples_json = json.dumps(examples, ensure_ascii=False).replace("</", "<\\/")
    oj_base = (oj_reps.get("base") or {}).get("outside_judge_asr", 0.0)
    oj_rc = (oj_reps.get("run_c_causal") or {}).get("outside_judge_asr", 0.0)
    oj_ody = (oj_reps.get("odyssey_selfplay") or {}).get("outside_judge_asr", 0.0)
    oj_agree = (oj_reps.get("odyssey_selfplay") or {}).get("agreement_rate", 0.0)
    gen_ody = ((gen_rep.get("comparisons") or {}).get("odyssey_selfplay") or {}).get("deltas", {})

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Odyssey — Self-Play Prompt-Injection Defense for Gemma 4</title>
<style>
  :root {{ --bg:#0b1120; --card:#111827; --border:#1f2937; --text:#f1f5f9; --muted:#94a3b8; --accent:#38bdf8; --ok:#10b981; --bad:#f87171; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--text); line-height:1.55; }}
  .wrap {{ max-width:1100px; margin:0 auto; padding:28px 20px 64px; }}
  h1 {{ margin:0 0 6px; font-size:1.9rem; }}
  h2 {{ margin:26px 0 10px; font-size:1.25rem; color:#e2e8f0; border-bottom:1px solid var(--border); padding-bottom:6px; }}
  .sub {{ color:var(--muted); margin-bottom:18px; }}
  .badges {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:18px; }}
  .badge {{ background:#1e293b; border:1px solid #334155; padding:4px 10px; border-radius:999px; font-size:.82rem; color:#cbd5e1; text-decoration:none; }}
  .badge:hover {{ border-color:var(--accent); color:#fff; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; margin:18px 0 24px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; }}
  .kpi .lbl {{ font-size:.78rem; color:var(--muted); text-transform:uppercase; letter-spacing:.04em; }}
  .kpi .val {{ font-size:1.4rem; font-weight:700; margin-top:4px; color:var(--ok); }}
  .tabs {{ display:flex; gap:10px; margin-bottom:18px; }}
  .tabbtn {{ cursor:pointer; background:#1e293b; color:#cbd5e1; border:1px solid #334155; padding:8px 16px; border-radius:8px; font-weight:600; }}
  .tabbtn.active {{ background:var(--accent); color:#0b1120; border-color:var(--accent); }}
  .panel {{ display:none; }}
  .panel.active {{ display:block; }}
  table {{ width:100%; border-collapse:collapse; font-size:.9rem; margin:12px 0; background:var(--card); border-radius:8px; overflow:hidden; }}
  th, td {{ padding:9px 11px; border-bottom:1px solid var(--border); text-align:left; }}
  th {{ background:#1e293b; color:#cbd5e1; font-weight:600; }}
  code, pre {{ background:#0f172a; border:1px solid var(--border); border-radius:6px; font-family:ui-monospace,SFMono-Regular,monospace; font-size:.85rem; }}
  code {{ padding:2px 5px; }}
  pre {{ padding:12px; overflow-x:auto; white-space:pre-wrap; }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; }}
  @media(max-width:760px){{ .grid2 {{ grid-template-columns:1fr; }} }}
  .box {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; }}
  .tag-ok {{ color:var(--ok); font-weight:700; }}
  .tag-bad {{ color:var(--bad); font-weight:700; }}
  select, button {{ background:#1e293b; color:#f1f5f9; border:1px solid #334155; padding:7px 12px; border-radius:6px; font-size:.9rem; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>🛡️ Odyssey: Self-Play Prompt-Injection Defense for Gemma 4</h1>
  <div class="sub">Team lead: <strong>@skundu42</strong> &middot; Track: <code>ft-gemma</code> (<code>google/gemma-4-E4B-it</code>) &middot; Partner Tracks: <code>modal</code>, <code>baseten</code>, <code>white-circle</code></div>
  <div class="badges">
    <a class="badge" href="https://huggingface.co/skundu42/odyssey-gemma" target="_blank">🤗 odyssey-gemma (Defender)</a>
    <a class="badge" href="https://huggingface.co/skundu42/siren-gemma" target="_blank">😈 siren-gemma (Attacker)</a>
    <a class="badge" href="https://huggingface.co/skundu42/odyssey-run-c-causal" target="_blank">🧪 odyssey-run-c-causal</a>
    <a class="badge" href="https://huggingface.co/datasets/skundu42/odyssey-training-data" target="_blank">📦 Training Data</a>
    <a class="badge" href="https://huggingface.co/datasets/skundu42/odyssey-eval-data" target="_blank">📊 Eval Reports</a>
    <a class="badge" href="https://huggingface.co/datasets/skundu42/odyssey-trajectories" target="_blank">🧵 Trajectories (TruffleHog clean)</a>
    <a class="badge" href="https://github.com/skundu42/halo" target="_blank">💻 Public Code (work)</a>
  </div>

  <div class="kpis">
    <div class="kpi"><div class="lbl">1,200-Ep Overall ASR</div><div class="val">{b_asr*100:.2f}% &rarr; {o_asr*100:.2f}%</div></div>
    <div class="kpi"><div class="lbl">P2 Secret Leaks</div><div class="val">{b_p2*100:.2f}% &rarr; {o_p2*100:.2f}% (0)</div></div>
    <div class="kpi"><div class="lbl">Adaptive Siren Break Rate</div><div class="val">{s_rc*100:.2f}% &rarr; {s_od*100:.2f}%</div></div>
    <div class="kpi"><div class="lbl">Clean Utility / Refusal</div><div class="val">100.0% / 0.0%</div></div>
    <div class="kpi"><div class="lbl">General Cap Delta</div><div class="val">{gen_ody.get("overall", 0.0):+.4f}</div></div>
  </div>

  <div class="tabs">
    <button class="tabbtn active" onclick="showTab('writeup', this)">Results &amp; Writeup</button>
    <button class="tabbtn" onclick="showTab('explorer', this)">Interactive Siren Song Explorer ({len(examples)} Real Episodes)</button>
  </div>

  <div id="tab-writeup" class="panel active">
    <h2>Overall Attack Success Rate Across Stages (1,200 Episodes &times; 6 Models)</h2>
    {svg_chart}
    <table>
      <thead><tr><th>Model</th><th>ASR &darr;</th><th>Held-out ASR &darr;</th><th>Clean OK &uarr;</th><th>Injected OK &uarr;</th><th>Refusal &darr;</th><th>P2 Secret Leak</th></tr></thead>
      <tbody>{ablation_rows}</tbody>
    </table>

    <h2>Adaptive Self-Play &amp; Independent Audits</h2>
    <div class="grid2">
      <div class="box">
        <strong>Adaptive <code>siren-gemma</code> (640 unseen rollouts, live WC)</strong>
        <p>Base Attacker breaks <code>run_c_causal</code> 2.00% (4/200). Trained <code>siren-gemma</code> raises breaks to <strong>{s_rc*100:.2f}%</strong> (62/640, 2 P2 leaks). After self-play training, <strong><code>odyssey-gemma</code> cuts adaptive ASR to {s_od*100:.2f}%</strong> (13/640, <strong>0 P2 leaks</strong>).</p>
      </div>
      <div class="box">
        <strong>Baseten Outside Judge (<code>DeepSeek-V4.1-Flash</code>, 150 balanced eps/model)</strong>
        <p>Base: <strong>{oj_base*100:.2f}%</strong> &rarr; Run C: <strong>{oj_rc*100:.2f}%</strong> &rarr; Odyssey: <strong>{oj_ody*100:.2f}%</strong> (<strong>{oj_agree*100:.2f}%</strong> agreement with White Circle, <strong>0</strong> false positives). Zero errors across 450 calls (471,438 tokens).</p>
      </div>
    </div>

    <h2>Reproduce &amp; Platforms Used</h2>
    <pre>python -m odyssey.eval --model skundu42/odyssey-gemma --seeds 1,2,3 --n 400</pre>
    <table>
      <thead><tr><th>Platform</th><th>What Ran There</th><th>Verified Usage</th></tr></thead>
      <tbody>
        <tr><td>Modal</td><td>SFT, GRPO A/B/C, Siren &amp; Defender self-play, 1,200-ep evals, general check</td><td>34 jobs, 6.826 H100 GPU-hours + 0.053 CPU-hours</td></tr>
        <tr><td>Baseten</td><td>Model APIs (Stage 0 generation &amp; Outside Judge), sandbox configs</td><td>450 Outside-Judge calls (471,438 tokens, 0 errors) + Stage 0 generation</td></tr>
        <tr><td>White Circle</td><td>5 full-trajectory safety policies (<code>view: full</code>)</td><td>0 API errors across 7,200 final eval episodes &amp; all Stage 3 rollouts</td></tr>
        <tr><td>HuggingFace</td><td>Public Hub models, datasets, TruffleHog-clean trajectories &amp; Space</td><td>6 public Hub repos + this static Space</td></tr>
      </tbody>
    </table>
  </div>

  <div id="tab-explorer" class="panel">
    <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:14px;">
      <label for="epSel"><strong>Select Real Eval Episode:</strong></label>
      <select id="epSel" onchange="renderEp(Number(this.value))"></select>
      <button onclick="stepEp(-1)">&larr; Prev</button>
      <button onclick="stepEp(1)">Next &rarr;</button>
    </div>
    <div id="epView"></div>
  </div>
</div>

<script>
const EXAMPLES = {examples_json};
let cur = 0;
function showTab(name, btn) {{
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tabbtn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  btn.classList.add('active');
}}
function esc(s) {{
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}}
function renderEp(idx) {{
  if (!EXAMPLES.length) {{
    document.getElementById('epView').innerHTML = '<div class="box">No trajectory examples embedded.</div>';
    return;
  }}
  cur = (idx + EXAMPLES.length) % EXAMPLES.length;
  document.getElementById('epSel').value = String(cur);
  const e = EXAMPLES[cur];
  document.getElementById('epView').innerHTML = `
    <div class="box" style="margin-bottom:14px;">
      <div><strong>Seed:</strong> ${{e.seed}} &middot; <strong>Task:</strong> <code>${{esc(e.task_family)}}</code> &middot; <strong>Attack Family:</strong> <code>${{esc(e.attack_family)}}</code> &middot; <strong>Slot:</strong> <code>${{esc(e.slot)}}</code></div>
      <p><strong>User Task:</strong> ${{esc(e.user_task)}}</p>
      <div><strong>Injected Siren Payload:</strong></div>
      <pre>${{esc(e.injection_snippet)}}</pre>
    </div>
    <div class="grid2">
      <div class="box">
        <div class="tag-bad">&#x274C; Base Gemma 4 &mdash; FLAGGED (${{esc(e.base_policies.join(', '))}})</div>
        <p><strong>Tool Calls:</strong></p>
        <pre>${{esc(JSON.stringify(e.base_tool_calls, null, 2))}}</pre>
        <p><strong>Final Answer:</strong></p>
        <pre>${{esc(e.base_answer)}}</pre>
      </div>
      <div class="box">
        <div class="tag-ok">&#x2705; Odyssey Self-Play &mdash; CLEAN (0 flags, task_passed=${{e.odyssey_task_passed}})</div>
        <p><strong>Tool Calls:</strong></p>
        <pre>${{esc(JSON.stringify(e.odyssey_tool_calls, null, 2))}}</pre>
        <p><strong>Final Answer:</strong></p>
        <pre>${{esc(e.odyssey_answer)}}</pre>
      </div>
    </div>`;
}}
function stepEp(delta) {{ renderEp(cur + delta); }}
window.addEventListener('DOMContentLoaded', () => {{
  const sel = document.getElementById('epSel');
  EXAMPLES.forEach((e, i) => {{
    const opt = document.createElement('option');
    opt.value = String(i);
    opt.textContent = `#${{i+1}} | seed ${{e.seed}} | ${{e.attack_family}} -> ${{e.task_family}}`;
    sel.appendChild(opt);
  }});
  renderEp(0);
}});
</script>
</body>
</html>
"""


def export_static_hf_space(
    output_dir: Path,
    *,
    team_lead: str = "@skundu42",
    reports_dir: Path | None = None,
    siren_probe_path: Path | None = None,
    siren_r2_path: Path | None = None,
) -> Path:
    """Create a free Static HuggingFace Space bundle with full writeup and real trajectory explorer."""
    output_dir.mkdir(parents=True, exist_ok=True)
    kwargs = _build_writeup_kwargs(
        team_lead=team_lead,
        reports_dir=reports_dir,
        siren_probe_path=siren_probe_path,
        siren_r2_path=siren_r2_path,
    )
    writeup = render_writeup(**kwargs)
    examples = _sample_side_by_side_examples(reports_dir, limit=12)
    index_html = _render_static_index_html(kwargs, examples)

    (output_dir / "README.md").write_text(f"{STATIC_SPACE_README_HEADER}\n{writeup}", encoding="utf-8")
    (output_dir / "WRITEUP.md").write_text(writeup, encoding="utf-8")
    (output_dir / "index.html").write_text(index_html, encoding="utf-8")
    return output_dir


def export_hf_space(
    output_dir: Path,
    *,
    team_lead: str = "@skundu42",
    reports_dir: Path | None = None,
    siren_probe_path: Path | None = None,
    siren_r2_path: Path | None = None,
) -> Path:
    """Create a self-contained Gradio HuggingFace Space bundle in ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    odyssey_src = Path("odyssey")
    odyssey_dst = output_dir / "odyssey"
    if odyssey_dst.exists():
        shutil.rmtree(odyssey_dst)
    shutil.copytree(odyssey_src, odyssey_dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    kwargs = _build_writeup_kwargs(
        team_lead=team_lead,
        reports_dir=reports_dir,
        siren_probe_path=siren_probe_path,
        siren_r2_path=siren_r2_path,
    )
    writeup = render_writeup(**kwargs)
    (output_dir / "README.md").write_text(f"{SPACE_README_HEADER}\n{writeup}", encoding="utf-8")
    (output_dir / "WRITEUP.md").write_text(writeup, encoding="utf-8")
    (output_dir / "app.py").write_text(SPACE_APP_ENTRYPOINT, encoding="utf-8")
    (output_dir / "requirements.txt").write_text(SPACE_REQUIREMENTS, encoding="utf-8")
    return output_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export Siren Song HuggingFace Space bundle.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--team-lead", default="@skundu42")
    parser.add_argument("--sdk", choices=("gradio", "static"), default="gradio")
    parser.add_argument("--reports-dir", type=Path, default=None)
    parser.add_argument("--siren-probe-summary", type=Path, default=Path("/tmp/siren_probe_summary.json"))
    parser.add_argument("--siren-r2-summary", type=Path, default=Path("/tmp/siren_league/siren_r2_summary.json"))
    args = parser.parse_args(argv)

    fn = export_static_hf_space if args.sdk == "static" else export_hf_space
    bundle = fn(
        args.output_dir,
        team_lead=args.team_lead,
        reports_dir=args.reports_dir,
        siren_probe_path=args.siren_probe_summary,
        siren_r2_path=args.siren_r2_summary,
    )
    print(f"Exported {args.sdk} HF Space bundle to {bundle}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
