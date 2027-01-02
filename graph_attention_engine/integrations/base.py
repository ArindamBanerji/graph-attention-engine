"""Hosted callbacks for framework adapters.

LangChain also supports local scoring, offline persistence, and caller-owned
clients. A future adapter can delegate its hosted lifecycle to this class
while keeping those public construction and verification contracts.
"""
from __future__ import annotations

import logging
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Lock
from typing import Any, TypeVar
from uuid import UUID, uuid4

from graph_attention_engine.hosted import JMClient
from graph_attention_engine.hosted.errors import JMRateLimitError
from graph_attention_engine.hosted.models import Score

T = TypeVar("T")
log = logging.getLogger(__name__)


@dataclass
class _PendingReview:
    event: Any
    space: UUID
    receipt: UUID
    factors: dict[str, float]
    task_id: UUID | None
    observed_at: datetime | None = None


def _retry(call: Callable[[], T]) -> T:
    try:
        return call()
    except JMRateLimitError:
        time.sleep(2)
        return call()


class JMAgentCallback(ABC):
    """Pass the same event object to score and verify. Calls fail open on JM errors."""

    def __init__(self, api_key: str, base_url: str, agent_id: str | UUID | None = None,
                 space_id: str | UUID | None = None, task_prefix: str | None = None):
        if (agent_id is None) == (space_id is None):
            raise ValueError("Supply exactly one agent_id or space_id")
        if task_prefix is not None and not re.fullmatch(r"[A-Za-z0-9_-]{1,31}", task_prefix):
            raise ValueError("task_prefix must be a 1-31 character opaque identifier")
        self.agent_id = UUID(str(agent_id)) if agent_id is not None else None
        self.space_id = UUID(str(space_id)) if space_id is not None else None
        self.task_prefix = task_prefix
        self.jm = JMClient(api_key=api_key, base_url=base_url, timeout=2, max_retries=0)
        self._lock = Lock()
        self._pending: dict[int, _PendingReview] = {}
        self._invocation: ContextVar[tuple[UUID, UUID] | None] = ContextVar("jm_invocation")

    @abstractmethod
    def extract_category(self, event: Any) -> str: ...

    @abstractmethod
    def extract_factors(self, event: Any) -> dict[str, float]: ...

    @abstractmethod
    def extract_action(self, event: Any) -> str: ...

    def _start_task(self, name: str, expected_steps: int | None) -> tuple[UUID, UUID]:
        agent = self.agent_id
        assert agent is not None
        space = _retry(lambda: self.jm.resolve_agent_space(agent))
        key = uuid4()
        task = _retry(lambda: self.jm.create_task(space, name, agent_id=agent, task_id=key,
                                                  expected_steps=expected_steps))
        return space, task

    @contextmanager
    def invocation(self, name: str, *, expected_steps: int | None = None) -> Iterator[UUID | None]:
        """Group tool events from one agent run. Reviews may arrive after the context exits."""
        try:
            group = self._start_task(name, expected_steps) if self.agent_id else None
        except Exception as error:
            self.on_error(error, name)
            group = None
        token = self._invocation.set(group)
        try:
            yield group[1] if group else None
        finally:
            self._invocation.reset(token)

    def score_event(self, event: Any) -> Score | None:
        try:
            category = self.extract_category(event)
            factors = dict(self.extract_factors(event))
            action = self.extract_action(event)
            if not action:
                raise ValueError("Missing event action")
            key = uuid4()
            # The hosted score request carries the invocation ID in its opaque reference field.
            reference = f"{self.task_prefix}-{key.hex}" if self.task_prefix else key.hex
            task = None
            if self.agent_id is not None:
                try:
                    group = self._invocation.get()
                except LookupError:
                    group = self._start_task(reference, 1)
                if group is None:
                    return None
                space, task = group
            else:
                assert self.space_id is not None
                space = self.space_id
            result = _retry(lambda: self.jm.score(space, category, factors,
                            {"reference_id": reference}, idempotency_key=key, task_id=task))
            with self._lock:
                self._pending[id(event)] = _PendingReview(event, space, result.receipt_id, factors, task)
            return result
        except Exception as error:
            self.on_error(error, event)
            return None

    def verify_event(self, event: Any, executed_action: str, evidence_id: str) -> None:
        try:
            with self._lock:
                pending = self._pending[id(event)]
                if pending.observed_at is None:
                    pending.observed_at = datetime.now(timezone.utc)
                observed_at = pending.observed_at
            _retry(lambda: self.jm.verify(pending.space, pending.receipt, evidence_id, observed_at,
                                          executed_action, factors=pending.factors, task_id=pending.task_id))
            with self._lock:
                if self._pending.get(id(event)) is pending:
                    del self._pending[id(event)]
        except Exception as error:
            self.on_error(error, event)

    def on_error(self, error: Exception, event: Any) -> None:
        log.warning("JM callback skipped an operation (%s)", type(error).__name__)

    def close(self) -> None:
        with self._lock:
            self._pending.clear()
        self.jm.close()

    def __enter__(self) -> JMAgentCallback:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
