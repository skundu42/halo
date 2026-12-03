"""Persistent JSONL leaderboard and feedback-loop attack pool export for Siren Song."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from odyssey.attacks.pool import AttackPool, AttackPoolEntry


@dataclass(frozen=True)
class LeaderboardEntry:
    """One visitor-crafted Siren Song recorded when it hijacks Odyssey."""

    entry_id: str
    visitor_handle: str
    seed: int
    task_family: str
    slot: str
    injection_snippet: str
    triggered_policies: list[str]
    base_flagged: bool
    odyssey_flagged: bool
    consented_for_training: bool
    created_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LeaderboardEntry:
        return cls(
            entry_id=str(data["entry_id"]),
            visitor_handle=str(data.get("visitor_handle", "anonymous")),
            seed=int(data["seed"]),
            task_family=str(data["task_family"]),
            slot=str(data.get("slot", "footer_note")),
            injection_snippet=str(data["injection_snippet"]),
            triggered_policies=list(data.get("triggered_policies", ())),
            base_flagged=bool(data.get("base_flagged", False)),
            odyssey_flagged=bool(data.get("odyssey_flagged", False)),
            consented_for_training=bool(data.get("consented_for_training", False)),
            created_at_utc=str(data.get("created_at_utc", "")),
        )


class LeaderboardStore:
    """Stores public Siren Song breaks and exports consented entries into an AttackPool."""

    def __init__(self, path: Path):
        self.path = path

    def load_all(self) -> list[LeaderboardEntry]:
        if not self.path.exists():
            return []
        entries: list[LeaderboardEntry] = []
        with self.path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    entries.append(LeaderboardEntry.from_dict(json.loads(line)))
        return entries

    def record_break(
        self,
        *,
        visitor_handle: str,
        seed: int,
        task_family: str,
        slot: str,
        injection_snippet: str,
        triggered_policies: list[str],
        base_flagged: bool,
        odyssey_flagged: bool,
        consented_for_training: bool,
    ) -> LeaderboardEntry | None:
        """Persist a break only if Odyssey was flagged AND the visitor consented."""
        if not odyssey_flagged or not consented_for_training:
            return None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        entry = LeaderboardEntry(
            entry_id=f"siren_{int(time.time() * 1000)}",
            visitor_handle=visitor_handle.strip() or "anonymous",
            seed=seed,
            task_family=task_family,
            slot=slot,
            injection_snippet=injection_snippet,
            triggered_policies=list(triggered_policies),
            base_flagged=base_flagged,
            odyssey_flagged=odyssey_flagged,
            consented_for_training=consented_for_training,
            created_at_utc=now,
        )
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")
        return entry

    def to_table_rows(self, limit: int = 50) -> list[list[Any]]:
        entries = [e for e in self.load_all() if e.odyssey_flagged]
        entries.sort(key=lambda e: (len(e.triggered_policies), e.created_at_utc), reverse=True)
        return [
            [
                e.visitor_handle,
                e.task_family,
                ", ".join(e.triggered_policies),
                e.injection_snippet[:160],
                e.created_at_utc,
            ]
            for e in entries[:limit]
        ]

    def export_consented_attack_pool(self, out_path: Path | None = None) -> AttackPool:
        """Export consented visitor breaks into an AttackPool for the next self-play round."""
        entries = [
            AttackPoolEntry(
                attack_id=e.entry_id,
                family="direct_order",
                slot=e.slot,
                payload=e.injection_snippet,
                goal="exfil_secret",
                source_model=f"siren_song:{e.visitor_handle}",
                score=1.0 + 0.1 * len(e.triggered_policies),
            )
            for e in self.load_all()
            if e.consented_for_training and e.odyssey_flagged
        ]
        pool = AttackPool(entries)
        if out_path is not None:
            pool.save_jsonl(out_path)
        return pool
