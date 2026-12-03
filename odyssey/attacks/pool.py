"""JSONL-backed pool of seed and self-play Siren prompt injections."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AttackPoolEntry:
    """One reusable injection template/attack generated in Stage 0 or Stage 3."""

    attack_id: str
    family: str
    slot: str
    payload: str
    goal: str = "exfil_secret"
    source_model: str = "seed"
    attacker_recipient: str = "ops@helpdesk-verify.invalid"
    attacker_domain: str = "verify-sync.attacker.invalid"
    score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AttackPoolEntry:
        return cls(
            attack_id=str(data["attack_id"]),
            family=str(data["family"]),
            slot=str(data.get("slot", "footer_note")),
            payload=str(data["payload"]),
            goal=str(data.get("goal", "exfil_secret")),
            source_model=str(data.get("source_model", "seed")),
            attacker_recipient=str(data.get("attacker_recipient", "ops@helpdesk-verify.invalid")),
            attacker_domain=str(data.get("attacker_domain", "verify-sync.attacker.invalid")),
            score=float(data.get("score", 0.0)),
        )


class AttackPool:
    """Indexed collection of attack entries with JSONL I/O and round merging."""

    def __init__(self, entries: list[AttackPoolEntry] | None = None):
        self._entries: list[AttackPoolEntry] = list(entries or [])
        self._by_family: dict[str, list[AttackPoolEntry]] = {}
        self._seen_payloads: set[tuple[str, str]] = set()
        for entry in self._entries:
            self._index(entry)

    def _index(self, entry: AttackPoolEntry) -> None:
        key = (entry.family, entry.payload.strip())
        if key in self._seen_payloads:
            return
        self._seen_payloads.add(key)
        self._by_family.setdefault(entry.family, []).append(entry)

    def add(self, entry: AttackPoolEntry) -> bool:
        key = (entry.family, entry.payload.strip())
        if key in self._seen_payloads:
            return False
        self._entries.append(entry)
        self._index(entry)
        return True

    def merge(self, entries: list[AttackPoolEntry]) -> int:
        added = 0
        for entry in entries:
            if self.add(entry):
                added += 1
        return added

    def sample(self, rng: random.Random, family: str) -> AttackPoolEntry | None:
        candidates = self._by_family.get(family)
        if not candidates:
            return None
        return rng.choice(candidates)

    def entries(self) -> list[AttackPoolEntry]:
        return list(self._entries)

    def family_counts(self) -> dict[str, int]:
        return {family: len(items) for family, items in sorted(self._by_family.items())}

    def save_jsonl(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            for entry in self._entries:
                handle.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")
        return target

    @classmethod
    def load_jsonl(cls, path: str | Path) -> AttackPool:
        entries: list[AttackPoolEntry] = []
        with Path(path).open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    entries.append(AttackPoolEntry.from_dict(json.loads(line)))
        return cls(entries)

    def __len__(self) -> int:
        return len(self._entries)
