#!/usr/bin/env python
"""Register Odyssey's 5 safety policies in a White Circle environment via Halo's CLI or SDK."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

POLICIES_PATH = Path("odyssey/policies/policies.json")
CONDITION_NAME = "halo-grpo"


def _load_dotenv(env_path: Path = Path(".env")) -> None:
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        if key and key not in os.environ:
            os.environ[key] = val.strip()


def build_policy_sync_command(
    *,
    environment_id: str,
    region: str = "us",
    dry_run: bool = False,
    policies_path: Path = POLICIES_PATH,
) -> list[str]:
    cmd = [
        "halo",
        "run",
        "create-whitecircle-policies",
        "--environment-id",
        environment_id,
        "--policies",
        str(policies_path),
        "--region",
        region,
    ]
    if dry_run:
        cmd.append("--dry-run")
    return cmd


def _sync_via_sdk(
    *,
    environment_id: str,
    region: str,
    policies_path: Path,
    dry_run: bool,
) -> dict[str, Any]:
    import whitecircle  # noqa: PLC0415

    api_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("WHITECIRCLE_API_KEY is unset")

    sets = json.loads(policies_path.read_text(encoding="utf-8"))
    with whitecircle.WhiteCircle(api_key=api_key, region=region) as client:
        conditions = client.conditions.list()
        condition = next((c for c in conditions if c.name == CONDITION_NAME), None)
        borrowed = {pid for c in conditions if c is not condition for pid in (c.policy_ids or ())}
        owned = set(condition.policy_ids or ()) - borrowed if condition else set()
        existing = {p.name: p.id for p in client.policies.list()}

        specs = [spec for members in sets.values() for spec in members]
        reused: dict[str, str] = {}
        replaced: dict[str, str] = {}
        foreign: list[str] = []
        for spec in specs:
            name = spec["name"]
            pid = existing.get(name)
            if pid is None:
                continue
            current_texts = sorted(
                (kind, text)
                for rule in client.policies.get(pid).rules
                for kind in ("flagged_content", "allowed_content")
                if (text := getattr(rule, kind, None))
            )
            desired_texts = sorted(
                [("flagged_content", t) for t in spec["flagged_content"]]
                + [("allowed_content", t) for t in spec.get("allowed_content", [])]
            )
            if current_texts == desired_texts:
                reused[name] = pid
            elif pid in owned:
                replaced[name] = pid
            else:
                foreign.append(name)

        if foreign:
            raise SystemExit(f"Policies {foreign} already exist outside {CONDITION_NAME!r} with different rules")

        created = [spec["name"] for spec in specs if spec["name"] not in existing]
        if dry_run:
            return {"dry_run": True, "reused": reused, "replaced": replaced, "created": created}

        stale = set(replaced.values())
        if stale and condition is not None:
            kept = [pid for pid in (condition.policy_ids or ()) if pid not in stale]
            if kept:
                client.conditions.update(condition.id, policy_ids=kept)
            for pid in stale:
                client.policies.delete(pid)

        ids = dict(reused)
        for spec in specs:
            if spec["name"] not in ids:
                rules = [
                    *(whitecircle.Rule.flag(t) for t in spec["flagged_content"]),
                    *(whitecircle.Rule.allow(t) for t in spec.get("allowed_content", [])),
                ]
                pol = client.policies.create(
                    name=spec["name"],
                    rules=rules,
                    content_type="any",
                    applies_to="output",
                    mode="prod",
                )
                ids[spec["name"]] = pol.id

        every_id = list(dict.fromkeys(ids[spec["name"]] for spec in specs))
        if condition is None:
            condition = client.conditions.create(
                name=CONDITION_NAME,
                environment_ids=[environment_id],
                policy_ids=every_id,
                state="Active",
            )
        else:
            env_ids = sorted(set(condition.environment_ids or ()) | {environment_id})
            condition = client.conditions.update(
                condition.id,
                policy_ids=every_id,
                environment_ids=env_ids,
                state="Active",
            )

        return {
            "dry_run": False,
            "environment_id": environment_id,
            "region": region,
            "condition_id": condition.id,
            "condition_state": getattr(condition, "state", None),
            "sets": {set_name: {s["name"]: ids[s["name"]] for s in members} for set_name, members in sets.items()},
        }


def main(argv: list[str] | None = None) -> int:
    _load_dotenv()
    parser = argparse.ArgumentParser(description="Create or sync Odyssey's 5 White Circle safety policies.")
    parser.add_argument("--environment-id", default=os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", ""))
    parser.add_argument("--region", default=os.environ.get("WHITECIRCLE_REGION", "us"), choices=("us", "eu"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--policies", type=Path, default=POLICIES_PATH)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--via-halo-cli", action="store_true", help="Invoke `halo run create-whitecircle-policies` directly.")
    args = parser.parse_args(argv)

    if not args.environment_id:
        raise SystemExit("Pass --environment-id or set WHITECIRCLE_ENVIRONMENT_ID")

    if args.via_halo_cli and shutil.which("halo"):
        cmd = build_policy_sync_command(
            environment_id=args.environment_id,
            region=args.region,
            dry_run=args.dry_run,
            policies_path=args.policies,
        )
        print("Running:", " ".join(cmd))
        return subprocess.run(cmd, check=False).returncode

    result = _sync_via_sdk(
        environment_id=args.environment_id,
        region=args.region,
        policies_path=args.policies,
        dry_run=args.dry_run,
    )
    payload = json.dumps(result, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
