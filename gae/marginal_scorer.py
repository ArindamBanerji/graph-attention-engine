"""Closed-form Mahalanobis scoring with observed-dimension marginalization.

Example:
    model = MarginalMahalanobisScorer(3, 2)
    model.fit(np.array([[0., 0., 0.], [1., 1., 1.]]), np.array([0, 1]))
    result = model.score(np.array([0., 0., 0.]))
"""

from __future__ import annotations

from copy import copy
from typing import Any, Mapping, TypeVar, cast

import numpy as np

from gae.scoring_result import MarginalScoringResult


Array = np.ndarray[Any, np.dtype[Any]]
_ScorerT = TypeVar("_ScorerT", bound="MarginalMahalanobisScorer")


class MarginalMahalanobisScorer:
    """Score actions with a pooled within-class covariance matrix.

    Missing dimensions are omitted from scoring.  The incremental state keeps
    per-class, per-dimension means and per-class, per-pair Welford statistics,
    so partially observed records never contribute fabricated values.
    """

    def __init__(
        self,
        n_factors: int,
        n_actions: int,
        action_names: list[str] | None = None,
        prior_weight: float = 0.0,
        regularization: float = 1e-6,
        min_observed: int = 3,
        *, schema_scales: Array | None = None,
    ) -> None:
        if type(n_factors) is not int or n_factors < 1:
            raise ValueError("n_factors must be a positive integer")
        if type(n_actions) is not int or n_actions < 2:
            raise ValueError("n_actions must be at least 2")
        if action_names is None:
            action_names = [f"action_{index}" for index in range(n_actions)]
        if len(action_names) != n_actions or any(not isinstance(n, str) or not n for n in action_names) or len(set(action_names)) != n_actions:
            raise ValueError("action_names must contain one unique name per action")
        if not np.isfinite(prior_weight) or not 0.0 <= prior_weight <= 1.0:
            raise ValueError("prior_weight must be finite and in [0, 1]")
        if not np.isfinite(regularization) or regularization <= 0.0:
            raise ValueError("regularization must be positive and finite")
        if type(min_observed) is not int or not 1 <= min_observed <= n_factors:
            raise ValueError("min_observed must be between 1 and n_factors")

        scales = np.ones(n_factors) if schema_scales is None else np.asarray(schema_scales, dtype=float)
        if scales.shape != (n_factors,) or not np.all(np.isfinite(scales) & (scales > 0)):
            raise ValueError('schema scales must be positive finite units per factor')
        self._scales = scales.copy()
        self.n_factors = n_factors
        self.n_actions = n_actions
        self.action_names = list(action_names)
        self.prior_weight = float(prior_weight)
        self.regularization = float(regularization)
        self.reg = self.regularization
        self.min_observed = min_observed
        self._use_identity_covariance = False
        self._n_total = 0
        self._action_support = np.zeros(n_actions, dtype=np.int64)
        self._dim_counts = np.zeros((n_actions, n_factors), dtype=np.int64)
        self._dim_means = np.zeros((n_actions, n_factors), dtype=np.float64)
        self._pair_counts = np.zeros(
            (n_actions, n_factors, n_factors), dtype=np.int64
        )
        self._pair_means_left = np.zeros(
            (n_actions, n_factors, n_factors), dtype=np.float64
        )
        self._pair_means_right = np.zeros(
            (n_actions, n_factors, n_factors), dtype=np.float64
        )
        self._pair_m2 = np.zeros(
            (n_actions, n_factors, n_factors), dtype=np.float64
        )
        self.centroids: dict[int, Array] = {}
        self.priors: dict[int, float] = {}
        self.within_cov = np.eye(n_factors, dtype=np.float64) * self.regularization
        self._is_ready = False

    @property
    def is_ready(self) -> bool:
        """Whether every action and factor has enough state to score."""

        return self._is_ready

    @property
    def n_total(self) -> int:
        """Total number of records incorporated into the scorer."""

        return self._n_total

    @property
    def action_support(self) -> dict[int, int]:
        """Record count for each action, returned as a defensive copy."""

        return {
            action: int(self._action_support[action])
            for action in range(self.n_actions)
        }

    @property
    def counts(self) -> dict[int, int]:
        """Backward-compatible alias for per-action support counts."""

        return self.action_support

    def fit(
        self,
        factor_vectors: Array,
        actions: Array,
        masks: Array | None = None,
    ) -> None:
        """Fit from verified factor rows, optionally containing missing values."""

        vectors = np.asarray(factor_vectors, dtype=np.float64)
        labels = np.asarray(actions)
        if vectors.ndim != 2 or vectors.shape[1] != self.n_factors:
            raise ValueError(
                f"factor_vectors must have shape (N, {self.n_factors})"
            )
        if vectors.shape[0] == 0:
            raise ValueError("fit requires at least one row")
        if labels.ndim != 1 or labels.shape[0] != vectors.shape[0]:
            raise ValueError("actions must be a one-dimensional array aligned with rows")
        labels = self._validate_labels(labels)
        row_masks = self._prepare_fit_masks(vectors, masks)
        if np.any(np.bincount(labels, minlength=self.n_actions) == 0):
            raise ValueError("fit requires at least one sample for every action")

        candidate = self._candidate(reset=True)
        with np.errstate(over="raise", invalid="raise"):
            for row, label, row_mask in zip(vectors, labels, row_masks):
                values, observed = self._validate_vector_and_mask(row, row_mask, 1)
                candidate._accumulate(values, observed, int(label))
            candidate._rebuild_state()
        candidate._is_ready = candidate._ready_from_statistics()
        if not candidate.is_ready:
            raise ValueError("fit requires observed support for every class centroid dimension")
        self.__dict__.update(candidate.__dict__)

    def score(
        self,
        factors: Array,
        mask: Array | None = None,
    ) -> MarginalScoringResult:
        """Return action distances on the observed subset of ``factors``."""

        self._require_ready()
        values, observed = self._validate_vector_and_mask(
            factors, mask, self.min_observed
        )
        covariance = self.within_cov[np.ix_(observed, observed)]
        try:
            factor = np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError as exc:
            raise ValueError("observed covariance is not positive definite") from exc

        residuals = np.stack([values[observed] - self.centroids[a][observed]
                              for a in range(self.n_actions)], axis=1)
        whitened = np.linalg.solve(factor, residuals)
        squared = np.sum(whitened * whitened, axis=0)
        distances = {a: float(squared[a] - 2 * self.prior_weight * np.log(self.priors[a]))
                     for a in range(self.n_actions)}
        if not all(np.isfinite(v) for v in distances.values()):
            raise ValueError("non-finite action distance")
        ordered = sorted(distances, key=lambda action: (distances[action], action))
        best = ordered[0]
        margin = distances[ordered[1]] - distances[best]
        return MarginalScoringResult(
            action_index=best,
            action_name=self.action_names[best],
            distances=distances,
            margin=float(margin),
            n_observed=int(observed.size),
            n_missing=self.n_factors - int(observed.size),
            prior_weight=self.prior_weight,
        )

    def update(
        self,
        factors: Array,
        mask: Array,
        verified_action: int,
    ) -> None:
        """Incorporate one verified row using observed values only."""

        values, observed = self._validate_vector_and_mask(factors, mask, 1)
        if (
            isinstance(verified_action, bool)
            or not isinstance(verified_action, (int, np.integer))
            or not 0 <= int(verified_action) < self.n_actions
        ):
            raise ValueError("verified_action is outside the configured action range")
        candidate = self._candidate(reset=False)
        with np.errstate(over="raise", invalid="raise"):
            candidate._accumulate(values, observed, int(verified_action))
            candidate._rebuild_state()
        candidate._is_ready = candidate._ready_from_statistics()
        self.__dict__.update(candidate.__dict__)

    def impute(
        self,
        factors: Array,
        mask: Array,
        action_hypothesis: int,
    ) -> tuple[Array, Array]:
        """Return conditional means and variances for display only."""

        self._require_ready()
        values, observed = self._validate_vector_and_mask(factors, mask, 0)
        self._validate_action(action_hypothesis)
        missing = np.setdiff1d(
            np.arange(self.n_factors, dtype=np.int64), observed, assume_unique=True
        )
        mean = self.centroids[action_hypothesis]
        completed = values.copy()
        variance = np.zeros(self.n_factors, dtype=np.float64)
        if missing.size == 0:
            return completed, variance
        if observed.size == 0:
            completed[:] = mean
            variance[:] = np.diag(self.within_cov)
            return completed, variance

        covariance = self.within_cov
        observed_cov = covariance[np.ix_(observed, observed)]
        cross_cov = covariance[np.ix_(missing, observed)]
        missing_cov = covariance[np.ix_(missing, missing)]
        residual = values[observed] - mean[observed]
        solved = np.linalg.solve(observed_cov, np.column_stack((residual, cross_cov.T)))
        conditional_mean = mean[missing] + cross_cov @ solved[:, 0]
        conditional_covariance = missing_cov - cross_cov @ solved[:, 1:]
        diagonal = np.diag(conditional_covariance)
        tolerance = self._roundoff_tolerance(missing_cov)
        if np.any(diagonal < -tolerance):
            raise ValueError("conditional covariance is not positive semidefinite")
        completed[missing] = conditional_mean
        variance[missing] = np.maximum(diagonal, 0.0)
        return completed, variance

    def pair_separation(
        self,
        action_a: int,
        action_b: int,
        mask: Array,
    ) -> float:
        """Return squared centroid separation on the observed dimensions."""

        self._require_ready()
        self._validate_action(action_a)
        self._validate_action(action_b)
        dummy = np.zeros(self.n_factors, dtype=np.float64)
        _, observed = self._validate_vector_and_mask(dummy, mask, 0)
        if observed.size == 0:
            return 0.0
        covariance = self.within_cov[np.ix_(observed, observed)]
        difference = (
            self.centroids[action_a][observed] - self.centroids[action_b][observed]
        )
        factor = np.linalg.cholesky(covariance)
        whitened = np.linalg.solve(factor, difference)
        return float(whitened @ whitened)

    def state_dict(self) -> dict[str, Any]:
        """Serialize parameters and all incremental sufficient statistics."""

        return {
            "n_factors": self.n_factors,
            "n_actions": self.n_actions,
            "action_names": list(self.action_names),
            "prior_weight": self.prior_weight,
            "schema_scales": self._scales.tolist(),
            "regularization": self.regularization,
            "min_observed": self.min_observed,
            "use_identity_covariance": self._use_identity_covariance,
            "n_total": self._n_total,
            "action_support": self._action_support.tolist(),
            "dim_counts": self._dim_counts.tolist(),
            "dim_means": self._dim_means.tolist(),
            "pair_counts": self._pair_counts.tolist(),
            "pair_means_left": self._pair_means_left.tolist(),
            "pair_means_right": self._pair_means_right.tolist(),
            "pair_m2": self._pair_m2.tolist(),
            "within_cov": self.within_cov.tolist(),
            "is_ready": self._is_ready,
        }

    @classmethod
    def from_state_dict(cls: type[_ScorerT], state: Mapping[str, Any]) -> _ScorerT:
        """Restore a scorer from :meth:`state_dict` output."""

        scorer = cls(
            int(state["n_factors"]),
            int(state["n_actions"]),
            [str(name) for name in state["action_names"]],
            float(state["prior_weight"]),
            float(state["regularization"]),
            int(state["min_observed"]),
            schema_scales=state.get("schema_scales"),
        )
        scorer._use_identity_covariance = bool(state.get("use_identity_covariance", False))
        scorer._n_total = int(state["n_total"])
        scorer._action_support = scorer._state_array(
            state["action_support"], (scorer.n_actions,), np.int64
        )
        scorer._dim_counts = scorer._state_array(
            state["dim_counts"], (scorer.n_actions, scorer.n_factors), np.int64
        )
        scorer._dim_means = scorer._state_array(
            state["dim_means"], (scorer.n_actions, scorer.n_factors), np.float64
        )
        scorer._pair_counts = scorer._state_array(
            state["pair_counts"],
            (scorer.n_actions, scorer.n_factors, scorer.n_factors),
            np.int64,
        )
        scorer._pair_means_left = scorer._state_array(
            state["pair_means_left"],
            (scorer.n_actions, scorer.n_factors, scorer.n_factors),
            np.float64,
        )
        scorer._pair_means_right = scorer._state_array(
            state["pair_means_right"],
            (scorer.n_actions, scorer.n_factors, scorer.n_factors),
            np.float64,
        )
        scorer._pair_m2 = scorer._state_array(
            state["pair_m2"],
            (scorer.n_actions, scorer.n_factors, scorer.n_factors),
            np.float64,
        )
        scorer.within_cov = scorer._state_array(
            state["within_cov"], (scorer.n_factors, scorer.n_factors), np.float64
        )
        if (np.any(scorer._action_support < 0) or scorer._action_support.sum() != scorer._n_total
                or np.any(scorer._dim_counts < 0) or np.any(scorer._dim_counts > scorer._action_support[:, None])
                or np.any(scorer._pair_counts < 0)
                or np.any(scorer._pair_counts > scorer._dim_counts[:, :, None])
                or not np.array_equal(scorer._pair_counts, scorer._pair_counts.transpose(0, 2, 1))
                or not np.array_equal(scorer._pair_counts.diagonal(axis1=1, axis2=2), scorer._dim_counts)):
            raise ValueError("inconsistent serialized observation counts")
        if not np.allclose(scorer.within_cov, scorer.within_cov.T):
            raise ValueError("serialized covariance must be symmetric")
        np.linalg.cholesky(scorer.within_cov)
        scorer._rebuild_centroids_and_priors()
        scorer._is_ready = bool(state.get("is_ready", False))
        if scorer._is_ready and not scorer._ready_from_statistics():
            raise ValueError("serialized scorer is not internally consistent")
        return scorer

    def _candidate(self, reset: bool) -> MarginalMahalanobisScorer:
        """Stage sufficient statistics until the derived model is valid."""
        candidate = copy(self)
        for name in ("_action_support", "_dim_counts", "_dim_means", "_pair_counts",
                     "_pair_means_left", "_pair_means_right", "_pair_m2"):
            array = getattr(self, name)
            setattr(candidate, name, np.zeros_like(array) if reset else array.copy())
        if reset:
            candidate._n_total = 0
        return candidate

    def _accumulate(self, values: Array, observed: Array, action: int) -> None:
        self._n_total += 1
        self._action_support[action] += 1
        sample = values[observed]
        self._dim_counts[action, observed] += 1
        self._dim_means[action, observed] += (
            sample - self._dim_means[action, observed]
        ) / self._dim_counts[action, observed]

        block: tuple[Array, ...] = np.ix_(observed, observed)
        counts = self._pair_counts[action]
        left = self._pair_means_left[action]
        right = self._pair_means_right[action]
        counts[block] += 1
        delta = sample[:, None] - left[block]
        left[block] += delta / counts[block]
        right[block] = left[block].T
        increment = delta * (sample[None, :] - right[block])
        self._pair_m2[action][block] += (increment + increment.T) * 0.5

    def _rebuild_state(self) -> None:
        self._rebuild_centroids_and_priors()
        support = self._pair_counts.sum(axis=0)
        scatter = self._pair_m2.sum(axis=0)
        raw_covariance = np.zeros((self.n_factors, self.n_factors), dtype=np.float64)
        np.divide(scatter, support, out=raw_covariance, where=support > 0)
        raw_covariance = (raw_covariance + raw_covariance.T) / 2.0
        if self._use_identity_covariance:
            self.within_cov = np.eye(self.n_factors, dtype=np.float64)
        else:
            if not np.all(np.isfinite(raw_covariance)):
                raise ValueError("covariance statistics are not finite")
            eigenvalues, eigenvectors = np.linalg.eigh(raw_covariance / self._scales[:, None] / self._scales)
            eigenvalues = np.maximum(eigenvalues, self.regularization)
            self.within_cov = (
                (eigenvectors * eigenvalues) @ eigenvectors.T
            )
            self.within_cov *= self._scales[:, None] * self._scales
            self.within_cov = (self.within_cov + self.within_cov.T) / 2.0
            np.linalg.cholesky(self.within_cov)

    def _rebuild_centroids_and_priors(self) -> None:
        self.centroids = {a: self._dim_means[a].copy() for a in range(self.n_actions)}
        self.priors = {
            action: float(self._action_support[action] / self._n_total)
            for action in range(self.n_actions)
            if self._n_total > 0 and self._action_support[action] > 0
        }

    def _ready_from_statistics(self) -> bool:
        return bool(
            self._n_total > 0
            and np.all(self._action_support > 0)
            and np.all(self._dim_counts > 0)
            and len(self.priors) == self.n_actions
            and np.all(np.isfinite(self.within_cov))
        )

    def _require_ready(self) -> None:
        if not self._is_ready:
            raise ValueError("scorer is not ready; fit all actions before scoring")

    def _validate_labels(self, labels: Array) -> Array:
        if labels.dtype.kind not in "iu":
            raise ValueError("actions must contain integer action indices")
        labels = labels.astype(np.int64, copy=False)
        if np.any(labels < 0) or np.any(labels >= self.n_actions):
            raise ValueError("actions contain an index outside the configured range")
        return labels

    def _prepare_fit_masks(
        self, vectors: Array, masks: Array | None
    ) -> Array:
        if masks is None:
            return cast(Array, ~np.isnan(vectors))
        prepared = np.asarray(masks)
        if prepared.shape != vectors.shape or prepared.dtype != np.bool_:
            raise ValueError("masks must be a boolean array matching factor_vectors")
        return cast(Array, prepared)

    def _validate_vector_and_mask(
        self,
        factors: Array,
        mask: Array | None,
        minimum: int,
    ) -> tuple[Array, Array]:
        values = np.asarray(factors, dtype=np.float64)
        if values.ndim != 1 or values.shape[0] != self.n_factors:
            raise ValueError(f"factors must have shape ({self.n_factors},)")
        if mask is None:
            observed_mask = ~np.isnan(values)
        else:
            observed_mask = np.asarray(mask)
            if observed_mask.shape != (self.n_factors,) or observed_mask.dtype != np.bool_:
                raise ValueError("mask must be a boolean array matching factors")
        observed = np.flatnonzero(observed_mask)
        if observed.size < minimum:
            raise ValueError(
                f"need at least {minimum} observed dimensions, got {observed.size}"
            )
        if not np.all(np.isfinite(values[observed])):
            raise ValueError("observed factor values must be finite")
        return values, observed

    def _validate_action(self, action: int) -> None:
        if (
            isinstance(action, bool)
            or not isinstance(action, (int, np.integer))
            or not 0 <= int(action) < self.n_actions
        ):
            raise ValueError("action index is outside the configured range")
        if self._action_support[int(action)] == 0:
            raise ValueError("action has no training support")

    def _state_array(
        self, value: Any, shape: tuple[int, ...], dtype: Any
    ) -> Array:
        if dtype == np.int64 and np.asarray(value).dtype.kind not in "iu":
            raise ValueError("serialized counts must be integers")
        array = np.asarray(value, dtype=dtype)
        if array.shape != shape or not np.all(np.isfinite(array)):
            raise ValueError("serialized scorer state has an invalid array")
        return cast(Array, np.array(array, dtype=dtype, copy=True))

    @staticmethod
    def _roundoff_tolerance(matrix: Array) -> float:
        scale = max(1.0, float(np.max(np.abs(matrix))))
        return float(1_000.0 * np.finfo(np.float64).eps * scale)
