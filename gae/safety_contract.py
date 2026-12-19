"""Category-scoped monitoring and verified evidence for the conservation law (§§6–8).

Example: SafetyContract({0: 0.8, 1: 0.9}).check(1, 1, receipt_id="case-1", weight=1.0).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from math import fsum, isfinite, sqrt
from numbers import Integral
from typing import Any, TypeAlias

import numpy as np

from gae.marginal_scorer import MarginalMahalanobisScorer

Separations: TypeAlias = Sequence[float] | np.ndarray[Any, np.dtype[Any]] | float


def wilson_lower(hits: int, total: int) -> float:
    """Lower endpoint of the two-sided 95% Wilson interval for recall (§6)."""
    if any(isinstance(v, bool) or not isinstance(v, Integral) for v in (hits, total)) or not 0 <= hits <= total:
        raise ValueError("expected integer counts with 0 <= hits <= total")
    if total == 0:
        return 0.0
    z = 1.959963984540054
    p = hits / total
    correction = z * z / total
    return max(0.0, (p + correction / 2 - z * sqrt((p * (1 - p) + correction / 4) / total))
               / (1 + correction))


class SafetyContract:
    """Monitor one category. Supply n_actions if the floor map omits trailing classes.

    check(..., receipt_id=..., weight=...) consumes a verified observation once.
    The caller persists the decision-time weight with its receipt. This instance
    owns the rolling q/V_eff window and replay IDs for its lifetime. Durable or
    concurrent consumers must serialize/persist verification in their own store.
    """

    def __init__(self, protected_actions: dict[int, float], macro_floor: float = 0.0,
                 window_size: int = 200, min_positives_per_action: int = 30, *,
                 n_actions: int | None = None) -> None:
        if any(type(i) is not int or i < 0 for i in protected_actions):
            raise ValueError("protected actions must be nonnegative integer indices")
        count = n_actions if n_actions is not None else max(protected_actions, default=-1) + 1
        if type(count) is not int or count < 1 or any(i >= count for i in protected_actions):
            raise ValueError("invalid action schema")
        if type(min_positives_per_action) is not int or min_positives_per_action < 1:
            raise ValueError("minimum support must be a positive integer")
        if type(window_size) is not int or window_size < count * min_positives_per_action:
            raise ValueError("window cannot support every configured class")
        if any(not 0 <= floor <= 1 for floor in [*protected_actions.values(), macro_floor]):
            raise ValueError("recall floors must be finite and in [0, 1]")
        self.n_actions = count
        self.protected = dict(protected_actions)
        self.macro_floor = macro_floor
        self.min_positives = min_positives_per_action
        self._window: deque[tuple[int, int, float]] = deque(maxlen=window_size)
        self._seen: set[str] = set()
        self._reason = ""

    @property
    def is_reverted(self) -> bool:
        """A §6 breach is sticky until requalification."""
        return bool(self._reason)

    @property
    def revert_reason(self) -> str:
        """First breached floor in the current qualification period (§6)."""
        return self._reason

    @property
    def effective_volume(self) -> float:
        """Sum decision-time weights in the verified recall window (§8.2)."""
        return fsum(weight for _, _, weight in self._window)

    def check(self, true_action: int, predicted_action: int, *, receipt_id: str | None = None,
              weight: float = 0.0) -> tuple[str, str]:
        """Count actual positives, including misses and abstentions (prediction -1)."""
        if self.is_reverted:
            return "revert_to_skip", self._reason
        for action, minimum in ((true_action, 0), (predicted_action, -1)):
            if isinstance(action, bool) or not isinstance(action, Integral) or not minimum <= action < self.n_actions:
                raise ValueError("action outside the configured schema")
        if not isfinite(weight) or not 0 <= weight <= 1 or (weight and receipt_id is None):
            raise ValueError("evidence credit requires a receipt and a weight in [0, 1]")
        if receipt_id is not None:
            if not isinstance(receipt_id, str) or not receipt_id:
                raise ValueError("invalid receipt ID")
            if receipt_id in self._seen:
                return "continue", ""
            self._seen.add(receipt_id)
        self._window.append((true_action, predicted_action, weight))
        totals = [0] * self.n_actions
        hits = [0] * self.n_actions
        for actual, prediction, _ in self._window:
            totals[actual] += 1
            hits[actual] += int(actual == prediction)
        for action, floor in self.protected.items():
            if totals[action] >= self.min_positives:
                lower = wilson_lower(hits[action], totals[action])
                if lower < floor:
                    self._reason = f"Action {action} Wilson lower bound {lower:.4f} below {floor:.4f}"
                    return "revert_to_skip", self._reason
        if min(totals) >= self.min_positives:
            macro = fsum(h / n for h, n in zip(hits, totals)) / self.n_actions
            if macro < self.macro_floor:
                self._reason = f"Macro recall {macro:.4f} below {self.macro_floor:.4f}"
                return "revert_to_skip", self._reason
        return "continue", ""

    def requalify(self) -> None:
        """Begin a fresh §6 window after an explicit successful shadow pass."""
        self._reason = ""
        self._window.clear()

    @staticmethod
    def default_floors(skip_per_class: Mapping[int, float], skip_macro: float,
                       escalate_action: int | None = None) -> SafetyContract:
        """Derive §6 per-class and macro floors from the skip reference."""
        if not skip_per_class or any(not 0 <= r <= 1 for r in [*skip_per_class.values(), skip_macro]):
            raise ValueError("invalid skip recalls")
        if escalate_action is not None and escalate_action not in skip_per_class:
            raise ValueError("escalation action must belong to the schema")
        floors = {i: max(.90, r - .02) if i == escalate_action else max(0., r - .05)
                  for i, r in skip_per_class.items()}
        return SafetyContract(floors, max(0., skip_macro - .01))

    @staticmethod
    def effective_weight(pair_separation_full: Separations, pair_separation_obs: Separations) -> float:
        """Minimum §8.2 separation ratio over aligned unordered pairs; fail closed."""
        full = np.atleast_1d(np.asarray(pair_separation_full, dtype=float))
        obs = np.atleast_1d(np.asarray(pair_separation_obs, dtype=float))
        if full.shape != obs.shape or full.ndim != 1:
            raise ValueError("supply aligned vectors of pairwise squared separations")
        if not full.size or not np.isfinite(full).all() or not np.isfinite(obs).all() or np.any(full < 0):
            return 0.0
        separated = full > 0
        if not np.any(separated) or np.any(obs[~separated] != 0):
            return 0.0
        with np.errstate(over="ignore"):
            ratios = obs[separated] / full[separated]
        if np.any(ratios < -1e-12) or np.any(ratios > 1 + 1e-12):
            return 0.0
        return float(np.clip(ratios.min(), 0., 1.))

    @classmethod
    def decision_weight(cls, scorer: MarginalMahalanobisScorer, mask: np.ndarray[Any, np.dtype[Any]]) -> float:
        """Freeze §8.2 evidence at scoring time, using the same model for both masks."""
        observed = np.asarray(mask)
        if observed.dtype != np.bool_ or observed.shape != (scorer.n_factors,):
            raise ValueError("invalid observation mask")
        if not scorer.is_ready or observed.sum() < scorer.min_observed:
            return 0.0
        complete = np.ones_like(observed)
        pairs = [(a, b) for a in range(scorer.n_actions) for b in range(a)]
        full = [scorer.pair_separation(a, b, complete) for a, b in pairs]
        partial = [scorer.pair_separation(a, b, observed) for a, b in pairs]
        return cls.effective_weight(full, partial)
