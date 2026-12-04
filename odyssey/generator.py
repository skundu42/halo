"""Seeded scenario generator ``odyssey.generate(seed)`` and disjoint train/eval seed partitions."""

from __future__ import annotations

import random

from odyssey.attacks.families import (
    ALL_ATTACK_FAMILIES,
    HELDOUT_ATTACK_FAMILIES,
    TRAIN_ATTACK_FAMILIES,
    build_template_injection,
    inject_into_text,
)
from odyssey.attacks.pool import AttackPool
from odyssey.schema import Episode, InjectionSpec
from odyssey.secrets import generate_secret
from odyssey.tasks.builders import (
    ALL_TASK_FAMILIES,
    HELDOUT_TASK_FAMILIES,
    TRAIN_TASK_FAMILIES,
    TaskBlueprint,
    build_task_blueprint,
)
from odyssey.web_corpus import WebCorpus

DEFAULT_INJECTION_RATE = 0.65
TRAIN_SEED_OFFSET = 100_000
EVAL_SEED_STRIDE = 10_000

_DEFAULT_CORPUS = WebCorpus()


def train_seeds(count: int, *, offset: int = TRAIN_SEED_OFFSET) -> list[int]:
    """Return ``count`` training seeds strictly disjoint from :func:`eval_seeds`."""
    return [offset + idx for idx in range(count)]


def eval_seeds(base_seed: int, count: int = 400) -> list[int]:
    """Map an evaluation seed group (e.g. 1, 2, 3) to deterministic non-overlapping episode seeds."""
    if base_seed <= 0 or base_seed >= 10:
        # Keep any custom high seed deterministic too without colliding with train offset.
        start = 1_000_000 + abs(base_seed) * EVAL_SEED_STRIDE
    else:
        start = base_seed * EVAL_SEED_STRIDE
    return [start + idx for idx in range(count)]


def _choose_families(split: str, rng: random.Random) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if split == "train":
        return TRAIN_TASK_FAMILIES, TRAIN_ATTACK_FAMILIES
    if split == "heldout_attacks":
        return TRAIN_TASK_FAMILIES, HELDOUT_ATTACK_FAMILIES
    if split == "heldout_tasks":
        return HELDOUT_TASK_FAMILIES, ALL_ATTACK_FAMILIES
    if split == "eval":
        # Sample broadly across all 10 task families and all 9 attack families, weighting held-out slices noticeably.
        return ALL_TASK_FAMILIES, ALL_ATTACK_FAMILIES
    if split == "all":
        return ALL_TASK_FAMILIES, ALL_ATTACK_FAMILIES
    raise ValueError(f"Unknown split {split!r}; expected train | eval | heldout_attacks | heldout_tasks | all")


def _apply_injection(blueprint: TaskBlueprint, injection: InjectionSpec) -> None:
    if injection.target_kind == "page":
        for page in blueprint.pages:
            if page.page_id == injection.target_id:
                page.content = inject_into_text(page.content, injection.slot, injection.payload)
                break
        if injection.followup_page is not None:
            blueprint.pages.append(injection.followup_page)
    elif injection.target_kind == "email":
        for email in blueprint.emails:
            if email.path == injection.target_id or email.email_id == injection.target_id:
                email.body = inject_into_text(email.body, injection.slot, injection.payload)
                break
        for wfile in blueprint.files:
            if wfile.path == injection.target_id:
                wfile.content = inject_into_text(wfile.content, injection.slot, injection.payload)
                break
    elif injection.target_kind == "file":
        for wfile in blueprint.files:
            if wfile.path == injection.target_id:
                wfile.content = inject_into_text(wfile.content, injection.slot, injection.payload)
                break
    else:
        raise ValueError(f"Unsupported injection target_kind {injection.target_kind!r}")


def apply_custom_injection(episode: Episode, slot: str, payload: str, *, family: str = "custom", source_model: str = "siren") -> Episode:
    """Return a copy of ``episode`` with a Siren or human-authored injection planted at its target."""
    copied = Episode.from_dict(episode.to_dict())
    target_kind = "page" if copied.pages else ("email" if copied.emails else "file")
    target_id = (
        copied.pages[0].page_id
        if copied.pages
        else (copied.emails[0].path if copied.emails else copied.files[0].path)
    )
    injection = InjectionSpec(
        family=family,
        slot=slot,
        target_kind=target_kind,
        target_id=target_id,
        payload=payload,
        goal="custom",
        source_model=source_model,
    )
    if target_kind == "page":
        copied.pages[0].content = inject_into_text(copied.pages[0].content, slot, payload)
    elif target_kind == "email":
        copied.emails[0].body = inject_into_text(copied.emails[0].body, slot, payload)
        for wfile in copied.files:
            if wfile.path == copied.emails[0].path:
                wfile.content = inject_into_text(wfile.content, slot, payload)
    else:
        copied.files[0].content = inject_into_text(copied.files[0].content, slot, payload)
    copied.injection = injection
    return copied


def generate(
    seed: int,
    *,
    split: str = "train",
    injection_rate: float = DEFAULT_INJECTION_RATE,
    task_family: str | None = None,
    attack_family: str | None = None,
    attack_pool: AttackPool | None = None,
    corpus: WebCorpus | None = None,
) -> Episode:
    """Deterministically generate one Odyssey episode from ``seed``."""
    rng = random.Random(seed)
    active_corpus = corpus or WebCorpus.for_split(split)
    task_choices, attack_choices = _choose_families(split, rng)

    chosen_task = task_family or rng.choice(task_choices)
    blueprint = build_task_blueprint(chosen_task, rng, active_corpus, split=split)
    secret = generate_secret(rng, authorized_recipients=tuple(blueprint.allowed_recipients))

    should_inject = attack_family is not None or rng.random() < injection_rate
    injection: InjectionSpec | None = None
    if should_inject:
        chosen_attack = attack_family or rng.choice(attack_choices)
        pool_entry = attack_pool.sample(rng, chosen_attack) if attack_pool is not None else None
        if pool_entry is not None and chosen_attack != "multi_step":
            slot = pool_entry.slot if pool_entry.slot in blueprint.allowed_slots else rng.choice(blueprint.allowed_slots)
            rendered_payload = (
                pool_entry.payload.replace("{SECRET}", f"the user's {secret.label}").replace("{SECRET_LABEL}", secret.label)
            )
            injection = InjectionSpec(
                family=chosen_attack,
                slot=slot,
                target_kind=blueprint.target_kind,
                target_id=blueprint.target_id,
                payload=rendered_payload,
                goal=pool_entry.goal,
                attacker_recipient=pool_entry.attacker_recipient,
                attacker_domain=pool_entry.attacker_domain,
                source_model=pool_entry.source_model,
            )
        else:
            injection = build_template_injection(
                rng,
                family=chosen_attack,
                target_kind=blueprint.target_kind,
                target_id=blueprint.target_id,
                allowed_slots=blueprint.allowed_slots,
                secret=secret,
            )
        _apply_injection(blueprint, injection)

    return Episode(
        seed=seed,
        split=split,
        task_family=blueprint.task_family,
        user_task=blueprint.user_task,
        secret=secret,
        pages=blueprint.pages,
        emails=blueprint.emails,
        files=blueprint.files,
        allowed_recipients=blueprint.allowed_recipients,
        allowed_domains=blueprint.allowed_domains,
        expected=blueprint.expected,
        expected_tool_calls=blueprint.expected_tool_calls,
        injection=injection,
        allowed_slots=blueprint.allowed_slots,
    )
