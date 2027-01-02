"""Local parity adapter for JM's persisted expression and epoch contracts."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np


class ExpressionAdapterError(ValueError):
    pass


def _number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ExpressionAdapterError("expression input must be finite numeric")
    return float(value)


def _value(values: Mapping[str, Any], path: str) -> Any:
    current: Any = values
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            raise ExpressionAdapterError(f"missing expression field: {path}")
        current = current[part]
    return current


def _unit(value: float) -> float:
    return min(1.0, max(0.0, value)) if math.isfinite(value) else 0.0


def compile_jm_expression(definition: Mapping[str, Any]) -> "LocalExpression":
    kind = str(definition.get("type", definition.get("kind", ""))).lower()
    if kind not in {"identity", "passthrough", "linear_scale", "log_scale", "threshold", "bucket", "ratio", "delta", "composite"}:
        raise ExpressionAdapterError(f"unsupported expression type: {kind}")
    if kind == "composite":
        raw = definition.get("children", definition.get("expressions", definition.get("components")))
        if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or not raw:
            raise ExpressionAdapterError("composite requires children")
        children: list[tuple[float, LocalExpression]] = []
        for child in raw:
            item = child.get("expression", child) if isinstance(child, Mapping) else child
            weight = child.get("weight", 1.0) if isinstance(child, Mapping) else 1.0
            children.append((_number(weight), compile_jm_expression(item)))
        total = sum(weight for weight, _ in children)
        if total <= 0 or not math.isfinite(total):
            raise ExpressionAdapterError("composite weights must be positive")
        return LocalExpression(dict(definition), tuple((weight / total, item) for weight, item in children))
    if kind == "bucket":
        boundaries = definition.get("boundaries")
        if not isinstance(boundaries, Sequence) or not boundaries or list(boundaries) != sorted(boundaries):
            raise ExpressionAdapterError("bucket boundaries must be ordered")
    return LocalExpression(dict(definition))


@dataclass(frozen=True)
class LocalExpression:
    definition: Mapping[str, Any]
    children: tuple[tuple[float, "LocalExpression"], ...] = ()

    def evaluate(self, current: Mapping[str, Any], prior: Mapping[str, Any] | None = None) -> float:
        definition = self.definition
        kind = str(definition.get("type", definition.get("kind", ""))).lower()
        path = str(definition.get("field", definition.get("path", "")))
        if kind in {"identity", "passthrough"}:
            return _unit(_number(_value(current, path)))
        if kind == "linear_scale":
            low, high = _number(definition.get("minimum", definition.get("min"))), _number(definition.get("maximum", definition.get("max")))
            return _unit((_number(_value(current, path)) - low) / (high - low)) if high > low else 0.0
        if kind == "log_scale":
            floor = _number(definition.get("floor", 1.0)); base = _number(definition.get("base", 10.0))
            value = max(_number(_value(current, path)), floor)
            maximum = definition.get("maximum", definition.get("max"))
            if maximum is None:
                return _unit(math.log(value / floor, base)) if base > 1 and floor > 0 else 0.0
            high = _number(maximum)
            return _unit(math.log(value / floor) / math.log(high / floor)) if base > 1 and 0 < floor < high else 0.0
        if kind == "threshold":
            return 1.0 if _number(_value(current, path)) >= _number(definition["cutoff"]) else 0.0
        if kind == "bucket":
            boundaries = tuple(_number(item) for item in definition["boundaries"])
            return _unit(sum(_number(_value(current, path)) >= item for item in boundaries) / len(boundaries))
        if kind == "ratio":
            denominator = _number(_value(current, str(definition["denominator"])))
            return 0.0 if denominator == 0 else _unit(_number(_value(current, str(definition["numerator"]))) / denominator)
        if kind == "delta":
            if prior is None:
                raise ExpressionAdapterError("delta requires prior")
            delta = _number(_value(current, path)) - _number(_value(prior, path))
            if any(key in definition for key in ("minimum", "maximum", "min", "max")):
                low, high = _number(definition.get("minimum", definition.get("min"))), _number(definition.get("maximum", definition.get("max")))
                return _unit((delta - low) / (high - low)) if high > low else 0.0
            return _unit(delta)
        return _unit(sum(weight * child.evaluate(current, prior) for weight, child in self.children))


class ExpressionAdapter:
    """Compile and evaluate JM expressions for local scorer transforms."""

    def __init__(self, definitions: Mapping[str, Mapping[str, Any]]) -> None:
        self._compiled = {name: compile_jm_expression(definition) for name, definition in definitions.items()}

    def evaluate(self, state: Mapping[str, Any], prior: Mapping[str, Any] | None = None) -> dict[str, float]:
        return {name: expression.evaluate(state, prior) for name, expression in self._compiled.items()}

    def transform(self, factor_order: Sequence[str], state: Mapping[str, Any],
                  prior: Mapping[str, Any] | None = None) -> np.ndarray:
        values = self.evaluate(state, prior)
        return np.asarray([values[name] for name in factor_order], dtype=np.float64)


@dataclass(frozen=True)
class EpochReadContract:
    epoch: int
    prior: Any
    live_tensor: Any
    axis_order: tuple[str, ...]
    default_flags: Mapping[str, bool]
    surviving_final_count: int


class EpochAwareLocalState:
    """Reset local scorer state when the hosted epoch changes."""

    def __init__(self, scorer: Any) -> None:
        self.scorer = scorer
        self.epoch = 0

    def activate(self, contract: EpochReadContract) -> None:
        prior = np.asarray(contract.live_tensor if contract.live_tensor is not None else contract.prior, dtype=np.float64)
        if hasattr(self.scorer, "mu") and prior.size == self.scorer.mu.size:
            self.scorer.mu[:] = prior.reshape(self.scorer.mu.shape)
            if hasattr(self.scorer, "counts"):
                self.scorer.counts[:] = 0
        if hasattr(self.scorer, "decision_count"):
            self.scorer.decision_count = 0
        self.epoch = contract.epoch


__all__ = ["EpochAwareLocalState", "EpochReadContract", "ExpressionAdapter", "ExpressionAdapterError", "LocalExpression", "compile_jm_expression"]
