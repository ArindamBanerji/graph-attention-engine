"""Closed-form Mahalanobis scoring with observed-dimension marginalization."""

from __future__ import annotations

from typing import Any, Mapping, TypeVar

import numpy as np

from gae.scoring_result import MarginalScoringResult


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
    ) -> None:
        if type(n_factors) is not int or n_factors < 1:
            raise ValueError("n_factors must be a positive integer")
        if type(n_actions) is not int or n_actions < 2:
            raise ValueError("n_actions must be at least 2")
        if action_names is None:
            action_names = [f"action_{index}" for index in range(n_actions)]
        if len(action_names) != n_actions or len(set(action_names)) != n_actions:
            raise ValueError("action_names must contain one unique name per action")
        if not np.isfinite(prior_weight) or not 0.0 <= prior_weight <= 1.0:
            raise ValueError("prior_weight must be finite and in [0, 1]")
        if not np.isfinite(regularization) or regularization <= 0.0:
            raise ValueError("regularization must be positive and finite")
        if type(min_observed) is not int or not 1 <= min_observed <= n_factors:
            raise ValueError("min_observed must be between 1 and n_factors")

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
        self.centroids: dict[int, np.ndarray] = {}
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
        factor_vectors: np.ndarray,
        actions: np.ndarray,
        masks: np.ndarray | None = None,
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

        validated_rows: list[tuple[np.ndarray, np.ndarray, int]] = []
        for row, label, row_mask in zip(vectors, labels, row_masks):
            values, observed = self._validate_vector_and_mask(row, row_mask, 1)
            validated_rows.append((values, observed, int(label)))

        self._reset_statistics()
        for values, observed, label in validated_rows:
            self._accumulate(values, observed, label)
        self._rebuild_state()
        self._is_ready = self._ready_from_statistics()
        if not self._is_ready:
            raise ValueError("fit has no observed support for one or more factor dimensions")

    def score(
        self,
        factors: np.ndarray,
        mask: np.ndarray | None = None,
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

        distances: dict[int, float] = {}
        for action in range(self.n_actions):
            centroid = self.centroids[action][observed]
            if not np.all(np.isfinite(centroid)):
                raise ValueError("an observed dimension has no centroid support")
            residual = values[observed] - centroid
            whitened = np.linalg.solve(factor, residual)
            distance = float(whitened @ whitened)
            prior_term = -2.0 * self.prior_weight * np.log(self.priors[action])
            distances[action] = distance + prior_term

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
        factors: np.ndarray,
        mask: np.ndarray,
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
        self._accumulate(values, observed, int(verified_action))
        self._rebuild_state()
        self._is_ready = self._ready_from_statistics()

    def impute(
        self,
        factors: np.ndarray,
        mask: np.ndarray,
        action_hypothesis: int,
    ) -> tuple[np.ndarray, np.ndarray]:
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
        conditional_mean = mean[missing] + cross_cov @ np.linalg.solve(
            observed_cov, residual
        )
        conditional_covariance = missing_cov - cross_cov @ np.linalg.solve(
            observed_cov, cross_cov.T
        )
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
        mask: np.ndarray,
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
        scorer._rebuild_centroids_and_priors()
        scorer._is_ready = bool(state.get("is_ready", False))
        if scorer._is_ready and not scorer._ready_from_statistics():
            raise ValueError("serialized scorer is not internally consistent")
        return scorer

    def _reset_statistics(self) -> None:
        self._n_total = 0
        self._action_support.fill(0)
        self._dim_counts.fill(0)
        self._dim_means.fill(0.0)
        self._pair_counts.fill(0)
        self._pair_means_left.fill(0.0)
        self._pair_means_right.fill(0.0)
        self._pair_m2.fill(0.0)
        self.centroids = {}
        self.priors = {}
        self._is_ready = False

    def _accumulate(self, values: np.ndarray, observed: np.ndarray, action: int) -> None:
        self._n_total += 1
        self._action_support[action] += 1
        old_dim_counts = self._dim_counts[action, observed].copy()
        for index, old_count in zip(observed, old_dim_counts):
            new_count = int(old_count) + 1
            old_mean = self._dim_means[action, index]
            self._dim_means[action, index] = old_mean + (
                values[index] - old_mean
            ) / new_count
            self._dim_counts[action, index] = new_count

        for left_position, left in enumerate(observed):
            left_value = values[left]
            for right in observed[left_position:]:
                right_value = values[right]
                old_count = int(self._pair_counts[action, left, right])
                new_count = old_count + 1
                old_left_mean = self._pair_means_left[action, left, right]
                old_right_mean = self._pair_means_right[action, left, right]
                new_left_mean = old_left_mean + (left_value - old_left_mean) / new_count
                new_right_mean = old_right_mean + (
                    right_value - old_right_mean
                ) / new_count
                increment = (left_value - old_left_mean) * (
                    right_value - new_right_mean
                )
                self._pair_counts[action, left, right] = new_count
                self._pair_means_left[action, left, right] = new_left_mean
                self._pair_means_right[action, left, right] = new_right_mean
                self._pair_m2[action, left, right] += increment
                if left != right:
                    self._pair_counts[action, right, left] = new_count
                    self._pair_means_left[action, right, left] = new_right_mean
                    self._pair_means_right[action, right, left] = new_left_mean
                    self._pair_m2[action, right, left] = self._pair_m2[
                        action, left, right
                    ]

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
            eigenvalues, eigenvectors = np.linalg.eigh(raw_covariance)
            eigenvalues = np.maximum(eigenvalues, self.regularization)
            self.within_cov = (
                eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
            )
            self.within_cov = (self.within_cov + self.within_cov.T) / 2.0

    def _rebuild_centroids_and_priors(self) -> None:
        total_dim_counts = self._dim_counts.sum(axis=0)
        global_means = np.full(self.n_factors, np.nan, dtype=np.float64)
        weighted_sums = (self._dim_means * self._dim_counts).sum(axis=0)
        np.divide(
            weighted_sums,
            total_dim_counts,
            out=global_means,
            where=total_dim_counts > 0,
        )
        self.centroids = {}
        for action in range(self.n_actions):
            centroid = self._dim_means[action].copy()
            missing = self._dim_counts[action] == 0
            centroid[missing] = global_means[missing]
            self.centroids[action] = centroid
        self.priors = {
            action: float(self._action_support[action] / self._n_total)
            for action in range(self.n_actions)
            if self._n_total > 0 and self._action_support[action] > 0
        }

    def _ready_from_statistics(self) -> bool:
        return bool(
            self._n_total > 0
            and np.all(self._action_support > 0)
            and np.all(self._dim_counts.sum(axis=0) > 0)
            and len(self.priors) == self.n_actions
            and np.all(np.isfinite(self.within_cov))
        )

    def _require_ready(self) -> None:
        if not self._is_ready:
            raise ValueError("scorer is not ready; fit all actions before scoring")

    def _validate_labels(self, labels: np.ndarray) -> np.ndarray:
        if not np.issubdtype(labels.dtype, np.integer):
            try:
                finite = np.isfinite(labels)
                integer_valued = labels == labels.astype(int)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("actions must contain integer action indices") from exc
            if not np.all(finite) or not np.all(integer_valued):
                raise ValueError("actions must contain integer action indices")
            labels = labels.astype(np.int64)
        else:
            labels = labels.astype(np.int64, copy=False)
        if np.any(labels < 0) or np.any(labels >= self.n_actions):
            raise ValueError("actions contain an index outside the configured range")
        return labels

    def _prepare_fit_masks(
        self, vectors: np.ndarray, masks: np.ndarray | None
    ) -> np.ndarray:
        if masks is None:
            return ~np.isnan(vectors)
        prepared = np.asarray(masks)
        if prepared.shape != vectors.shape or prepared.dtype != np.bool_:
            raise ValueError("masks must be a boolean array matching factor_vectors")
        return prepared

    def _validate_vector_and_mask(
        self,
        factors: np.ndarray,
        mask: np.ndarray | None,
        minimum: int,
    ) -> tuple[np.ndarray, np.ndarray]:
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
    ) -> np.ndarray:
        array = np.asarray(value, dtype=dtype)
        if array.shape != shape or not np.all(np.isfinite(array)):
            raise ValueError("serialized scorer state has an invalid array")
        return np.array(array, dtype=dtype, copy=True)

    @staticmethod
    def _roundoff_tolerance(matrix: np.ndarray) -> float:
        scale = max(1.0, float(np.max(np.abs(matrix))))
        return float(1_000.0 * np.finfo(np.float64).eps * scale)
