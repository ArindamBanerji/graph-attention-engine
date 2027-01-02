"""Synchronous client for the seven core jm-service operations."""
from __future__ import annotations

from datetime import datetime
from math import isfinite
from typing import Any, Mapping
from uuid import UUID, uuid4

from pydantic import ValidationError

from ._http import _HTTP
from .errors import JMForbiddenError, JMValidationError
from .models import GateView, Jev, Page, Reference, Score, Space, SpaceConfig, Usage, Verification


def _invalid(message: str) -> JMValidationError:
    return JMValidationError(422, {"detail": message})


def _uuid(value: UUID | str, field: str) -> str:
    try:
        return str(UUID(str(value)))
    except (ValueError, AttributeError, TypeError) as exc:
        raise _invalid(f"{field} must be a UUID") from exc


def _limit(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 100:
        raise _invalid("limit must be an integer from 1 to 100")
    return value


def _factors(value: Mapping[str, float]) -> dict[str, float]:
    if not isinstance(value, Mapping) or not value:
        raise _invalid("factors must be a nonempty mapping")
    result: dict[str, float] = {}
    for name, number in value.items():
        if not isinstance(name, str) or not 1 <= len(name) <= 128 or not name.strip():
            raise _invalid("factor names must be nonblank strings of at most 128 characters")
        if isinstance(number, bool) or not isinstance(number, (int, float)) or not isfinite(number) or not 0 <= number <= 1:
            raise _invalid("factor values must be finite numbers from 0 to 1")
        result[name] = float(number)
    return result


def _name(value: str, field: str) -> str:
    if not isinstance(value, str) or not 1 <= len(value) <= 128 or not value.strip():
        raise _invalid(f"{field} must be a nonblank string of at most 128 characters")
    return value


class JMClient:
    """Typed, synchronous access to the hosted scoring API.

    Keep the same idempotency key when retrying a score after an uncertain result.
    """

    def __init__(self, api_key: str | None = None, base_url: str | None = None,
                 timeout: float = 10.0, max_retries: int = 2) -> None:
        self._http = _HTTP(api_key, base_url, timeout, max_retries)

    def close(self) -> None:
        self._http.close()

    def resolve_agent_space(self, agent_id: UUID | str) -> UUID:
        """Resolve the active space before scoring a versioned eval agent."""
        agent = _uuid(agent_id, "agent_id")
        return UUID(self._http.request("GET", f"/v1/eval-agents/{agent}/space")["space_id"])

    def create_task(self, space_id: UUID | str, name: str, *, agent_id: UUID | str | None = None,
                    task_id: UUID | str | None = None, expected_steps: int | None = None) -> UUID:
        space = _uuid(space_id, "space_id")
        body: dict[str, Any] = {"name": _name(name, "name"), "task_id": _uuid(task_id or uuid4(), "task_id")}
        if agent_id is not None:
            body["agent_id"] = _uuid(agent_id, "agent_id")
        if expected_steps is not None:
            body["expected_steps"] = expected_steps
        return UUID(self._http.request("POST", f"/v1/spaces/{space}/tasks", json=body)["id"])

    def __enter__(self) -> JMClient:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def create_space(self, name: str, categories: list[str], actions: list[str],
                     factors: list[str], oracle_policy: str = "default",
                     prior: list[float] | None = None) -> Space:
        try:
            config = SpaceConfig(name=name, categories=categories, actions=actions,
                                 factors=factors, prior=prior, oracle_policy=oracle_policy)
        except ValidationError as exc:
            raise _invalid("invalid space configuration") from exc
        for axis in (config.categories, config.actions, config.factors):
            if any(not item.strip() for item in axis) or len(set(axis)) != len(axis):
                raise _invalid("space axes must have distinct, nonblank names")
        if not config.name.strip() or not config.oracle_policy.strip():
            raise _invalid("space name and oracle_policy must be nonblank")
        if config.prior is not None and len(config.prior) != (
            len(config.categories) * len(config.actions) * len(config.factors)
        ):
            raise _invalid("prior length must match the space axes")
        return Space.model_validate(self._http.request("POST", "/v1/spaces",
                                                      json=config.model_dump(mode="json", exclude_unset=True)))

    def list_spaces(self, limit: int = 50, cursor: str | None = None) -> Page[Space]:
        params: dict[str, str | int] = {"limit": _limit(limit)}
        if cursor is not None:
            if not isinstance(cursor, str) or not cursor:
                raise _invalid("cursor must be a nonempty string")
            params["cursor"] = cursor
        return Page[Space].model_validate(self._http.request("GET", "/v1/spaces", params=params))

    def score(self, space_id: UUID | str, category: str, factors: Mapping[str, float],
              reference: Reference | Mapping[str, Any], *,
              idempotency_key: UUID | str | None = None, task_id: UUID | str | None = None) -> Score:
        space = _uuid(space_id, "space_id")
        try:
            ref = Reference.model_validate(reference)
        except ValidationError as exc:
            raise _invalid("invalid reference") from exc
        key = str(uuid4()) if idempotency_key is None else _uuid(idempotency_key, "idempotency_key")
        body = {"reference": ref.model_dump(mode="json"), "category": _name(category, "category"),
                "factors": _factors(factors)}
        if task_id is not None:
            body["task_id"] = _uuid(task_id, "task_id")
        return Score.model_validate(self._http.request("POST", f"/v1/spaces/{space}/score",
                                                     json=body, idempotency_key=key))

    def verify(self, space_id: UUID | str, receipt_id: UUID | str, evidence_id: str,
               observed_at: datetime, executed_action: str, *,
               signed_evidence: Mapping[str, Any] | None = None,
               factors: Mapping[str, float] | None = None, task_id: UUID | str | None = None) -> Verification:
        space = _uuid(space_id, "space_id")
        receipt = _uuid(receipt_id, "receipt_id")
        if not isinstance(observed_at, datetime) or observed_at.tzinfo is None or observed_at.utcoffset() is None:
            raise _invalid("observed_at must be a timezone-aware datetime")
        body: dict[str, Any] = {"receipt_id": receipt, "evidence_id": _name(evidence_id, "evidence_id"),
                                "observed_at": observed_at.isoformat(),
                                "executed_action": _name(executed_action, "executed_action")}
        if task_id is not None:
            body["task_id"] = _uuid(task_id, "task_id")
        if signed_evidence is not None:
            if not isinstance(signed_evidence, Mapping):
                raise _invalid("signed_evidence must be a mapping")
            if set(signed_evidence) != {"key_id", "state", "successful_action", "signature"}:
                raise _invalid("signed_evidence has missing or unknown fields")
            key_id = signed_evidence["key_id"]
            state = signed_evidence["state"]
            successful_action = signed_evidence["successful_action"]
            signature = signed_evidence["signature"]
            if (not isinstance(key_id, str) or not 1 <= len(key_id) <= 64
                    or any(c not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-" for c in key_id)):
                raise _invalid("signed_evidence key_id is invalid")
            if not isinstance(state, str) or state not in {"pending", "review", "immature", "ambiguous", "success"}:
                raise _invalid("signed_evidence state is invalid")
            if state == "success":
                _name(successful_action, "successful_action")
            elif successful_action is not None:
                raise _invalid("successful_action must be null unless state is success")
            if (not isinstance(signature, str) or len(signature) != 128
                    or any(c not in "0123456789abcdef" for c in signature)):
                raise _invalid("signed_evidence signature must be 128 lowercase hex characters")
            body["signed_evidence"] = dict(signed_evidence)
        if factors is not None:
            body["factors"] = _factors(factors)
        return Verification.model_validate(self._http.request("POST", f"/v1/spaces/{space}/verify", json=body))

    def gate(self, space_id: UUID | str) -> GateView:
        space = _uuid(space_id, "space_id")
        return GateView.model_validate(self._http.request("GET", f"/v1/spaces/{space}/gate"))

    def jev(self, space_id: UUID | str) -> Jev:
        space = _uuid(space_id, "space_id")
        try:
            response = self._http.request("GET", f"/v1/spaces/{space}/jev")
        except JMForbiddenError:
            response = self._http.request("GET", f"/v1/spaces/{space}/jev/report")
        return Jev.model_validate(response)

    def usage(self) -> Usage:
        return Usage.model_validate(self._http.request("GET", "/v1/usage"))
