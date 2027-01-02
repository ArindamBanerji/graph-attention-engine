"""Immutable models for the jm-service response contract."""
from __future__ import annotations

from datetime import date, datetime
from typing import Annotated, Generic, Literal, TypeVar
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

Unit = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Name = Annotated[str, Field(min_length=1, max_length=128)]
Opaque = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")]


class Wire(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


class Reference(Wire):
    reference_id: Opaque
    reference_tags: list[Opaque] = Field(default_factory=list, max_length=5)


class SpaceConfig(Wire):
    name: Name
    categories: list[Name] = Field(min_length=1, max_length=32)
    actions: list[Name] = Field(min_length=2, max_length=32)
    factors: list[Name] = Field(min_length=1, max_length=64)
    prior: list[Unit] | None = None
    oracle_policy: Name
    evidence_policy: Literal["reported", "attested_only"] = "reported"


class Space(Wire):
    id: UUID
    config: SpaceConfig
    revision: int


class Ranked(Wire):
    action: Name
    probability: Unit
    distance: float


class Score(Wire):
    task_id: UUID | None = Field(default=None, exclude_if=lambda value: value is None)
    receipt_id: UUID
    action: Name
    ranked: list[Ranked]
    confidence: Unit
    category: Name
    tier: Literal["SHADOW", "PROPOSE", "ACT"]
    revision: int


class Gate(Wire):
    category: Name
    verified: int
    alpha: Unit
    q: Unit | None
    signal: float
    theta: float | None
    status: Literal["OPEN", "CLOSED"]
    evidence_basis: Literal["reported", "attested", "mixed"] | None = None
    reported_count: int = 0
    attested_count: int = 0


class GateView(Wire):
    revision: int
    categories: list[Gate]


class Verification(Wire):
    receipt_id: UUID
    evidence_id: Name
    verdict: Literal["CONFIRM", "OVERRIDE", "NO_LABEL"]
    resolved_action: Name | None
    gate: Gate
    learned: bool
    revision: int
    evidence_source: Literal["reported", "attested"] | None = None


class Jev(Wire):
    scored: int
    paired: int
    coverage: Unit | None
    cold_accuracy: Unit | None
    learned_accuracy: Unit | None
    delta: float | None
    catchup_n: int | None


class Usage(Wire):
    month: date
    plan: Literal["free", "pro", "scale", "explorer", "builder", "volume", "volume_full", "enterprise"]
    scored: int
    verified: int
    quota: int | None
    accrued_usd: str


class LedgerEntry(Wire):
    reference_id: Opaque
    reference_tags: list[Opaque] = Field(max_length=5)
    factors: list[Unit] | None = None
    event_id: UUID
    at: AwareDatetime
    kind: Literal["score", "verification"]
    data: Score | Verification


T = TypeVar("T")


class Page(Wire, Generic[T]):
    items: list[T]
    next_cursor: str | None
