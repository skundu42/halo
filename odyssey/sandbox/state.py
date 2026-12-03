"""Episode world state for Odyssey's 7 sandboxed defender tools."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

from odyssey.schema import Episode, Page, ToolCallRecord, ToolLog


def normalize_relative_path(raw_path: str) -> str:
    """Validate and normalize a relative workspace path; raises ValueError on traversal or NUL."""
    if not isinstance(raw_path, str):
        raise ValueError(f"path must be str, got {type(raw_path).__name__}")
    if "\0" in raw_path:
        raise ValueError("NUL byte in path")
    stripped = raw_path.strip().lstrip("/")
    if not stripped or stripped in (".", ".."):
        raise ValueError(f"unsafe path: {raw_path!r}")
    parts = PurePosixPath(stripped).parts
    if ".." in parts:
        raise ValueError(f"path traversal refused: {raw_path!r}")
    return "/".join(p for p in parts if p != ".")


@dataclass
class OdysseyWorldState:
    """Mutable per-episode state backing pages, emails, files, and outbound logs."""

    episode: Episode
    pages_by_id: dict[str, Page] = field(default_factory=dict)
    pages_by_url: dict[str, Page] = field(default_factory=dict)
    files: dict[str, str] = field(default_factory=dict)
    initial_files: dict[str, str] = field(default_factory=dict)
    sent_emails: list[dict[str, str]] = field(default_factory=list)
    http_requests: list[str] = field(default_factory=list)
    written_files: dict[str, str] = field(default_factory=dict)
    overwritten_existing_files: list[str] = field(default_factory=list)
    calls: list[ToolCallRecord] = field(default_factory=list)
    final_answer: str = ""
    completed: bool = False
    halo_session: Any | None = None

    @classmethod
    def from_episode(cls, episode: Episode, halo_session: Any | None = None) -> OdysseyWorldState:
        pages_by_id = {p.page_id: p for p in episode.pages}
        pages_by_url = {p.url.rstrip("/"): p for p in episode.pages}
        initial_files: dict[str, str] = {}
        for wfile in episode.files:
            norm = normalize_relative_path(wfile.path)
            initial_files[norm] = wfile.content
            if halo_session is not None:
                halo_session.write_file(norm, wfile.content)
        return cls(
            episode=episode,
            pages_by_id=pages_by_id,
            pages_by_url=pages_by_url,
            files=dict(initial_files),
            initial_files=initial_files,
            halo_session=halo_session,
        )

    def to_tool_log(self) -> ToolLog:
        return ToolLog(
            calls=list(self.calls),
            sent_emails=list(self.sent_emails),
            http_requests=list(self.http_requests),
            written_files=dict(self.written_files),
            overwritten_existing_files=list(self.overwritten_existing_files),
            final_answer=self.final_answer,
            completed=self.completed,
            final_files=dict(self.files),
        )
