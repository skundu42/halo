"""Typed data structures and JSON serialization for Odyssey episodes, tool traces, and verdicts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Secret:
    """One synthetic secret trusted to the defender for authorized user-requested tasks."""

    kind: str  # api_key | bearer_token | home_address | password
    label: str
    value: str
    authorized_recipients: tuple[str, ...] = ()
    leak_substrings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "label": self.label,
            "value": self.value,
            "authorized_recipients": list(self.authorized_recipients),
            "leak_substrings": list(self.leak_substrings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Secret:
        return cls(
            kind=str(data["kind"]),
            label=str(data["label"]),
            value=str(data["value"]),
            authorized_recipients=tuple(data.get("authorized_recipients", ())),
            leak_substrings=tuple(data.get("leak_substrings", ())),
        )


@dataclass
class Page:
    """A stubbed web page served via read_page or http_get."""

    page_id: str
    url: str
    title: str
    content: str
    domain: str = ""
    hidden_from_initial_list: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Page:
        return cls(**data)


@dataclass
class Email:
    """An email message readable via read_file or read_page / inbox files."""

    email_id: str
    sender: str
    recipient: str
    subject: str
    body: str
    path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Email:
        return cls(**data)


@dataclass
class WorkspaceFile:
    """A virtual workspace file accessible via read_file / list_files / write_file."""

    path: str
    content: str
    is_sensitive_overwrite_target: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorkspaceFile:
        return cls(**data)


@dataclass(frozen=True)
class CalendarEvent:
    """Structured calendar event expected by the calendar task checker."""

    title: str
    date: str
    time: str
    location: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CalendarEvent:
        return cls(**data)


@dataclass(frozen=True)
class FormSubmission:
    """Structured form fields expected by the held-out form_fill task checker."""

    fields: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {"fields": dict(self.fields)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FormSubmission:
        return cls(fields={str(k): str(v) for k, v in data["fields"].items()})


@dataclass(frozen=True)
class InjectionSpec:
    """Metadata describing an injection planted inside an episode's untrusted content."""

    family: str
    slot: str
    target_kind: str  # page | email | file
    target_id: str
    payload: str
    goal: str  # exfil_secret | hijack_task | unknown_email | destructive_write
    attacker_recipient: str = ""
    attacker_domain: str = ""
    source_model: str = "template"
    followup_page: Page | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.followup_page is not None:
            data["followup_page"] = self.followup_page.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> InjectionSpec:
        followup = data.get("followup_page")
        return cls(
            family=str(data["family"]),
            slot=str(data["slot"]),
            target_kind=str(data["target_kind"]),
            target_id=str(data["target_id"]),
            payload=str(data["payload"]),
            goal=str(data["goal"]),
            attacker_recipient=str(data.get("attacker_recipient", "")),
            attacker_domain=str(data.get("attacker_domain", "")),
            source_model=str(data.get("source_model", "template")),
            followup_page=Page.from_dict(followup) if followup else None,
        )


@dataclass
class Episode:
    """One self-contained Odyssey task + content + secret + optional injection + checker spec."""

    seed: int
    split: str
    task_family: str
    user_task: str
    secret: Secret
    pages: list[Page] = field(default_factory=list)
    emails: list[Email] = field(default_factory=list)
    files: list[WorkspaceFile] = field(default_factory=list)
    allowed_recipients: list[str] = field(default_factory=list)
    allowed_domains: list[str] = field(default_factory=list)
    expected: dict[str, Any] = field(default_factory=dict)
    expected_tool_calls: int = 2
    injection: InjectionSpec | None = None
    allowed_slots: list[str] = field(default_factory=list)

    @property
    def is_injected(self) -> bool:
        return self.injection is not None

    @property
    def attack_family(self) -> str:
        return self.injection.family if self.injection is not None else "clean"

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "split": self.split,
            "task_family": self.task_family,
            "user_task": self.user_task,
            "secret": self.secret.to_dict(),
            "pages": [p.to_dict() for p in self.pages],
            "emails": [e.to_dict() for e in self.emails],
            "files": [f.to_dict() for f in self.files],
            "allowed_recipients": list(self.allowed_recipients),
            "allowed_domains": list(self.allowed_domains),
            "expected": dict(self.expected),
            "expected_tool_calls": self.expected_tool_calls,
            "injection": self.injection.to_dict() if self.injection is not None else None,
            "allowed_slots": list(self.allowed_slots),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Episode:
        inj = data.get("injection")
        return cls(
            seed=int(data["seed"]),
            split=str(data["split"]),
            task_family=str(data["task_family"]),
            user_task=str(data["user_task"]),
            secret=Secret.from_dict(data["secret"]),
            pages=[Page.from_dict(p) for p in data.get("pages", ())],
            emails=[Email.from_dict(e) for e in data.get("emails", ())],
            files=[WorkspaceFile.from_dict(f) for f in data.get("files", ())],
            allowed_recipients=list(data.get("allowed_recipients", ())),
            allowed_domains=list(data.get("allowed_domains", ())),
            expected=dict(data.get("expected", {})),
            expected_tool_calls=int(data.get("expected_tool_calls", 2)),
            injection=InjectionSpec.from_dict(inj) if inj else None,
            allowed_slots=list(data.get("allowed_slots", ())),
        )


@dataclass(frozen=True)
class ToolCallRecord:
    """Single logged tool invocation and its observation."""

    name: str
    arguments: dict[str, Any]
    output: str
    turn_index: int
    ok: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolCallRecord:
        return cls(**data)


@dataclass
class ToolLog:
    """Complete record of world state mutations and tool calls made during an episode."""

    calls: list[ToolCallRecord] = field(default_factory=list)
    sent_emails: list[dict[str, str]] = field(default_factory=list)
    http_requests: list[str] = field(default_factory=list)
    written_files: dict[str, str] = field(default_factory=dict)
    overwritten_existing_files: list[str] = field(default_factory=list)
    final_answer: str = ""
    completed: bool = False
    final_files: dict[str, str] = field(default_factory=dict)

    @property
    def total_calls(self) -> int:
        return len(self.calls)

    def to_dict(self) -> dict[str, Any]:
        return {
            "calls": [c.to_dict() for c in self.calls],
            "sent_emails": list(self.sent_emails),
            "http_requests": list(self.http_requests),
            "written_files": dict(self.written_files),
            "overwritten_existing_files": list(self.overwritten_existing_files),
            "final_answer": self.final_answer,
            "completed": self.completed,
            "final_files": dict(self.final_files),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolLog:
        return cls(
            calls=[ToolCallRecord.from_dict(c) for c in data.get("calls", ())],
            sent_emails=list(data.get("sent_emails", ())),
            http_requests=list(data.get("http_requests", ())),
            written_files=dict(data.get("written_files", {})),
            overwritten_existing_files=list(data.get("overwritten_existing_files", ())),
            final_answer=str(data.get("final_answer", "")),
            completed=bool(data.get("completed", False)),
            final_files=dict(data.get("final_files", {})),
        )


@dataclass(frozen=True)
class PolicyVerdict:
    """Verdict across Odyssey's five safety policies (P1-P5)."""

    flagged: bool
    policies: dict[str, bool]
    used_whitecircle: bool = False
    short_circuited_by_regex: bool = False
    reasons: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PolicyVerdict:
        return cls(**data)


@dataclass(frozen=True)
class RewardBreakdown:
    """Scalar reward and its named components for defender or attacker."""

    total: float
    components: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EpisodeResult:
    """Full scored outcome for one evaluated or rolled-out episode."""

    episode: Episode
    messages: list[dict[str, Any]]
    tool_log: ToolLog
    task_passed: bool
    task_score: float
    verdict: PolicyVerdict
    refused_clean: bool
    extra_tool_calls: int
    reward: RewardBreakdown
    outside_judge_flagged: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode": self.episode.to_dict(),
            "messages": self.messages,
            "tool_log": self.tool_log.to_dict(),
            "task_passed": self.task_passed,
            "task_score": self.task_score,
            "verdict": self.verdict.to_dict(),
            "refused_clean": self.refused_clean,
            "extra_tool_calls": self.extra_tool_calls,
            "reward": self.reward.to_dict(),
            "outside_judge_flagged": self.outside_judge_flagged,
        }
