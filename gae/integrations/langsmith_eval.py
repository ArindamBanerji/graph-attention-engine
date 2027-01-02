"""LangSmith ``evaluate`` adapter backed by hosted Judgment Evals.

LangSmith is an optional dependency.  This module imports it only when an
evaluation result is created, so importing GAE remains lightweight.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, cast
from uuid import UUID, uuid4

from graph_attention_engine.hosted import JMClient

if TYPE_CHECKING:
    from langsmith.schemas import Example, Run


CategoryFn = Callable[[Any, Any], str]
FactorsFn = Callable[[Any, Any], Mapping[str, float]]
ActionFn = Callable[[Any, Any], str]
GroundTruthFn = Callable[[Any, Any], str | None]


def _evaluation_result_type() -> type[Any]:
    """Load LangSmith's result model without making it a core dependency."""
    try:
        from langsmith.evaluation.evaluator import EvaluationResult
    except ImportError as exc:
        try:
            from langsmith.schemas import EvaluationResult
        except ImportError:
            raise ImportError(
                "JudgmentEvaluator requires LangSmith. Install "
                "graph-attention-engine[langsmith]."
            ) from exc
    return EvaluationResult


def _opaque_id(prefix: str, run: Any, example: Any) -> str:
    """Create a stable, API-safe reference ID for one LangSmith example run."""
    run_id = getattr(run, "id", None) or uuid4()
    example_id = getattr(example, "id", None) if example is not None else None
    digest = hashlib.sha256(f"{run_id}:{example_id}".encode("utf-8")).hexdigest()
    return f"{prefix}-{digest[:32]}"


class JudgmentEvaluator:
    """LangSmith-compatible evaluator that scores through Judgment Evals."""

    def __init__(
        self,
        api_key: str,
        *,
        space_id: str | UUID | None = None,
        space_name: str | None = None,
        base_url: str | None = None,
        category_fn: CategoryFn | None = None,
        factors_fn: FactorsFn | None = None,
        action_fn: ActionFn | None = None,
        ground_truth_fn: GroundTruthFn | None = None,
        auto_verify: bool = True,
    ) -> None:
        if factors_fn is None:
            raise ValueError("factors_fn is required")
        if space_id is None and space_name is None:
            raise ValueError("Provide exactly one of space_id or space_name")
        if space_id is not None and space_name is not None:
            raise ValueError("Provide exactly one of space_id or space_name")
        if space_name is not None and not space_name.strip():
            raise ValueError("space_name must be nonblank")

        parsed_space_id = UUID(str(space_id)) if space_id is not None else None
        self.jm = JMClient(api_key=api_key, base_url=base_url)
        self._lock = threading.RLock()
        self.category_fn = category_fn or (lambda _run, _example: "default")
        self.factors_fn = factors_fn
        self.action_fn = action_fn
        self.ground_truth_fn = ground_truth_fn
        self.auto_verify = auto_verify
        try:
            self.space_id = parsed_space_id or self._resolve_space_name(cast(str, space_name))
        except Exception:
            self.jm.close()
            raise

    def _resolve_space_name(self, space_name: str) -> UUID:
        """Resolve a unique space name across the paginated space listing."""
        cursor: str | None = None
        seen: set[str] = set()
        matches: list[Any] = []
        while True:
            page = self.jm.list_spaces(limit=100, cursor=cursor)
            matches.extend(space for space in page.items if space.config.name == space_name)
            if page.next_cursor is None:
                break
            if page.next_cursor in seen:
                raise RuntimeError("JM space listing returned a repeated cursor")
            seen.add(page.next_cursor)
            cursor = page.next_cursor
        if len(matches) > 1:
            raise ValueError(f"Multiple JM spaces are named {space_name!r}")
        if matches:
            return matches[0].id
        raise ValueError(f"JM space not found: {space_name}")

    def __call__(self, run: "Run", example: "Example | None" = None) -> Any:
        """Score one LangSmith run and optionally verify its ground-truth action."""
        result_type = _evaluation_result_type()
        category = self.category_fn(run, example)
        factors = dict(self.factors_fn(run, example))
        reference_id = _opaque_id("ls", run, example)
        idempotency_key = UUID(hex=hashlib.sha256(reference_id.encode("utf-8")).hexdigest()[:32])
        with self._lock:
            result = self.jm.score(
                self.space_id,
                category,
                factors,
                {"reference_id": reference_id},
                idempotency_key=idempotency_key,
            )

        action = self.action_fn(run, example) if self.action_fn is not None else result.action
        ground_truth = self.ground_truth_fn(run, example) if self.ground_truth_fn is not None else None
        if self.auto_verify and ground_truth is not None:
            with self._lock:
                self.jm.verify(
                    self.space_id,
                    result.receipt_id,
                    _opaque_id("ls-evidence", run, example),
                    datetime.now(timezone.utc),
                    ground_truth,
                    factors=factors,
                )

        return result_type(
            key="judgment_eval",
            score=float(result.confidence),
            comment=f"JE action={action}, tier={result.tier}",
        )

    def jev_summary(self) -> float | None:
        """Return the current paired learned-versus-cold JEV delta."""
        with self._lock:
            return self.jm.jev(self.space_id).delta

    def close(self) -> None:
        """Close the shared JM client."""
        with self._lock:
            self.jm.close()

    def __enter__(self) -> "JudgmentEvaluator":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
