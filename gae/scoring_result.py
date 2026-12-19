"""Result types for marginal Mahalanobis scoring."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MarginalScoringResult:
    """The result of one marginal Mahalanobis scoring call."""

    action_index: int
    action_name: str
    distances: dict[int, float]
    margin: float
    n_observed: int
    n_missing: int
    prior_weight: float
