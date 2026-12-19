"""User-facing configuration for missing-data scoring backends.

Example: MissingDataPolicy(Backend.SKIP).build_scorer(3, 2).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from gae.marginal_scorer import MarginalMahalanobisScorer


class Backend(Enum):
    """Supported missing-data scoring backends."""

    SKIP = "skip"
    GAUSSIAN = "gaussian"


@dataclass
class MissingDataPolicy:
    """Configure Gaussian marginalization or identity-metric skip scoring."""

    backend: Backend = Backend.GAUSSIAN
    prior_weight: float = 0.0
    protected_actions: dict[str, float] | None = None
    min_observed: int = 3
    regularization: float = 1e-6

    def __post_init__(self) -> None:
        if not isinstance(self.backend, Backend):
            raise ValueError("backend must be a Backend value")
        if not 0.0 <= self.prior_weight <= 1.0:
            raise ValueError("prior_weight must be in [0, 1]")
        if type(self.min_observed) is not int or self.min_observed < 1:
            raise ValueError("min_observed must be a positive integer")
        if self.protected_actions is not None:
            self.protected_actions = self.protected_actions.copy()
            for name, floor in self.protected_actions.items():
                if not name or not 0.0 <= floor <= 1.0:
                    raise ValueError("protected action floors must be in [0, 1]")

    def build_scorer(
        self,
        n_factors: int,
        n_actions: int,
        action_names: list[str] | None = None,
    ) -> MarginalMahalanobisScorer:
        """Build a scorer configured for the selected backend."""

        scorer = MarginalMahalanobisScorer(
            n_factors=n_factors,
            n_actions=n_actions,
            action_names=action_names,
            prior_weight=0.0 if self.backend is Backend.SKIP else self.prior_weight,
            regularization=self.regularization,
            min_observed=self.min_observed,
        )
        if self.protected_actions and self.protected_actions.keys() - scorer.action_names:
            raise ValueError('unknown protected action')
        scorer._use_identity_covariance = self.backend is Backend.SKIP
        return scorer
