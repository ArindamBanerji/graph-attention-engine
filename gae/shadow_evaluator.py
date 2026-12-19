"""Chronological qualification of a whole category against observed-coordinate skip (§5).

Example: ShadowEvaluator(3, 2, ["accept", "review"], {}).evaluate(rows, masks, labels).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, TypedDict

import numpy as np

from gae.marginal_scorer import MarginalMahalanobisScorer
from gae.missing_data_policy import Backend, MissingDataPolicy
from gae.safety_contract import wilson_lower


class Metrics(TypedDict):
    """All labeled rows enter recall denominators, including abstentions (§5)."""

    acc: float
    macro: float
    per_class: dict[int, float]
    support: dict[int, int]
    wilson_lower: dict[int, float]


@dataclass(frozen=True)
class ShadowReport:
    """Confirmation metrics; absent candidate metrics mean no candidate reached confirmation."""

    candidate_name: str
    skip_metrics: Metrics | None
    candidate_metrics: Metrics | None
    recommendation: Literal["promote", "keep_skip"]
    reason: str
    selected_lambda: float | None
    coverage: float
    abstentions: int
    fit_complete: int
    fit_total: int


class ShadowEvaluator:
    """Fit once on complete early records, select on the next quarter, then confirm once."""

    def __init__(self, n_factors: int, n_actions: int, action_names: list[str],
                 protected_actions: dict[str, float], lambda_candidates: list[float] | None = None,
                 min_support_per_class: int = 30) -> None:
        if type(n_factors) is not int or n_factors < 3:
            raise ValueError("the shipping policy requires at least three factors")
        if type(n_actions) is not int or n_actions < 2 or len(action_names) != n_actions:
            raise ValueError("invalid action schema")
        if len(set(action_names)) != n_actions or any(not name for name in action_names):
            raise ValueError("action names must be nonempty and unique")
        if any(name not in action_names or not 0 <= floor <= 1 for name, floor in protected_actions.items()):
            raise ValueError("unknown protected action or invalid recall floor")
        if type(min_support_per_class) is not int or min_support_per_class < 1:
            raise ValueError("minimum class support must be a positive integer")
        grid = [0., .1, .25, .5] if lambda_candidates is None else lambda_candidates
        if not grid or any(not 0 <= weight <= 1 for weight in grid):
            raise ValueError("supply at least one finite lambda in [0, 1]")
        self.n_factors = n_factors
        self.n_actions = n_actions
        self.action_names = list(action_names)
        self.protected = {action_names.index(name): floor for name, floor in protected_actions.items()}
        self.lambdas = sorted(set(grid))
        self.min_support = min_support_per_class

    def _compute_metrics(self, true: np.ndarray[Any, np.dtype[Any]], pred: np.ndarray[Any, np.dtype[Any]]) -> Metrics:
        """Form the §5 confusion matrix with a separate abstention column."""
        if true.shape != pred.shape or true.ndim != 1 or len(true) == 0:
            raise ValueError("expected aligned, nonempty label vectors")
        matrix = np.zeros((self.n_actions, self.n_actions + 1), dtype=np.int64)
        np.add.at(matrix, (true, pred), 1)  # -1 indexes the abstention column.
        support = matrix.sum(axis=1)
        hits = matrix.diagonal()
        recalls = np.divide(hits, support, out=np.zeros(self.n_actions), where=support > 0)
        return {
            "acc": float(hits.sum() / len(true)), "macro": float(recalls.mean()),
            "per_class": {i: float(r) for i, r in enumerate(recalls)},
            "support": {i: int(n) for i, n in enumerate(support)},
            "wilson_lower": {i: wilson_lower(int(hits[i]), int(n)) for i, n in enumerate(support)},
        }

    def _measure(self, scorer: MarginalMahalanobisScorer, x: np.ndarray[Any, np.dtype[Any]],
                 masks: np.ndarray[Any, np.dtype[Any]], labels: np.ndarray[Any, np.dtype[Any]]) -> Metrics:
        """Score frozen §3 parameters; abstentions retain their verified labels."""
        predictions = np.full(len(labels), -1, dtype=np.int64)
        for i in np.flatnonzero(masks.sum(axis=1) >= scorer.min_observed):
            predictions[i] = scorer.score(x[i], masks[i]).action_index
        return self._compute_metrics(labels, predictions)

    def _failure(self, baseline: Metrics, candidate: Metrics,
                 runtime_floors: dict[int, float] | None = None) -> str:
        """Apply §5 point comparisons and §6 confirmation floors."""
        for i in range(self.n_actions):
            if candidate["support"][i] < self.min_support:
                return f"Insufficient support for {self.action_names[i]}"
        for i in range(self.n_actions):
            recall = candidate["per_class"][i]
            floor = max(self.protected.get(i, 0.), baseline["per_class"][i] - .02)
            if recall < floor:
                return f"Recall floor breached for {self.action_names[i]}"
            if runtime_floors is not None and candidate["wilson_lower"][i] < runtime_floors[i]:
                return f"Wilson lower bound below runtime floor for {self.action_names[i]}"
        if candidate["macro"] < baseline["macro"] - .01:
            return "Macro recall below baseline tolerance"
        if candidate["acc"] <= baseline["acc"]:
            return "No strict accuracy gain over skip"
        return ""

    def evaluate(self, factor_vectors: np.ndarray[Any, np.dtype[Any]], masks: np.ndarray[Any, np.dtype[Any]],
                 true_actions: np.ndarray[Any, np.dtype[Any]]) -> ShadowReport:
        """Use chronological 50/25/25 blocks; smaller λ wins an eligible tuning tie."""
        x, observed, labels = np.asarray(factor_vectors), np.asarray(masks), np.asarray(true_actions)
        if x.ndim != 2 or x.shape[1] != self.n_factors or x.shape != observed.shape:
            raise ValueError("factor and mask matrices must match the schema")
        if observed.dtype != np.bool_ or not np.all(np.isfinite(x[observed])):
            raise ValueError("expected boolean masks and finite observed values")
        if labels.shape != (len(x),) or labels.dtype.kind not in "iu" or np.any(labels >= self.n_actions) or np.any(labels < 0):
            raise ValueError("invalid verified action vector")
        end_fit, end_tune = len(x) // 2, 3 * len(x) // 4
        if not 0 < end_fit < end_tune < len(x):
            raise ValueError("each chronological block requires at least one record")
        complete = observed[:end_fit].all(axis=1)
        train_x, train_labels = x[:end_fit][complete], labels[:end_fit][complete]
        support = np.bincount(train_labels.astype(np.intp), minlength=self.n_actions)
        eligible = observed[end_tune:].sum(axis=1) >= 3
        abstained = int((~eligible).sum())
        common = (len(train_labels), end_fit)
        if len(train_labels) < 5 * self.n_factors or np.any(support < 5):
            return ShadowReport("gaussian", None, None, "keep_skip", "Insufficient complete fit support",
                                None, float(eligible.mean()), abstained, *common)

        skip, gaussian = [MissingDataPolicy(backend=b).build_scorer(
            self.n_factors, self.n_actions, self.action_names) for b in (Backend.SKIP, Backend.GAUSSIAN)]
        for scorer in (skip, gaussian):
            scorer.fit(train_x, train_labels, observed[:end_fit][complete])
        tune = (x[end_fit:end_tune], observed[end_fit:end_tune], labels[end_fit:end_tune])
        baseline = self._measure(skip, *tune)
        selected = None
        best_acc = -1.
        reason = ""
        for weight in self.lambdas:
            gaussian.prior_weight = weight
            metrics = self._measure(gaussian, *tune)
            failure = self._failure(baseline, metrics)
            if failure:
                reason = failure
            elif metrics["acc"] > best_acc:
                selected, best_acc = weight, metrics["acc"]

        holdout = (x[end_tune:], observed[end_tune:], labels[end_tune:])
        reference = self._measure(skip, *holdout)
        coverage = float(eligible.mean())
        if selected is None:
            return ShadowReport("gaussian", reference, None, "keep_skip", "Selection: " + reason,
                                None, coverage, abstained, *common)

        gaussian.prior_weight = selected
        confirmed = self._measure(gaussian, *holdout)
        # Freeze deployment floors from tuning before comparing confirmation outcomes.
        runtime = {i: max(self.protected.get(i, 0.), r - (.02 if i in self.protected else .05))
                   for i, r in baseline["per_class"].items()}
        reason = self._failure(reference, confirmed, runtime)
        if not reason and confirmed["macro"] < baseline["macro"] - .01:
            reason = "Macro recall below runtime floor"
        return ShadowReport("gaussian", reference, confirmed, "keep_skip" if reason else "promote",
                            "Confirmation: " + (reason or "all checks passed"), None if reason else selected,
                            coverage, abstained, *common)
