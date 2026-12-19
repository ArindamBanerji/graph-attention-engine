"""Proof groups and unit tests for marginal Mahalanobis scoring."""

from __future__ import annotations

import numpy as np
import pytest

from gae import (
    Backend,
    MarginalMahalanobisScorer,
    MarginalScoringResult,
    MissingDataPolicy,
    ScoringResult,
)


def make_data(n_per_action: int = 8, n_factors: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Create a deterministic, non-collinear two-action data set."""

    rng = np.random.default_rng(41)
    rows = []
    labels = []
    for action, center in enumerate((0.2, 0.8)):
        rows.extend(center + rng.normal(0.0, 0.08, (n_per_action, n_factors)))
        labels.extend([action] * n_per_action)
    return np.asarray(rows), np.asarray(labels, dtype=np.int64)


def make_scorer(
    *, min_observed: int = 2, prior_weight: float = 0.0
) -> MarginalMahalanobisScorer:
    factors, actions = make_data()
    scorer = MarginalMahalanobisScorer(
        6, 2, prior_weight=prior_weight, min_observed=min_observed
    )
    scorer.fit(factors, actions)
    return scorer


def manual_distance(scorer: MarginalMahalanobisScorer, row: np.ndarray, mask: np.ndarray, action: int) -> float:
    observed = np.flatnonzero(mask)
    residual = row[observed] - scorer.centroids[action][observed]
    covariance = scorer.within_cov[np.ix_(observed, observed)]
    return float(residual @ np.linalg.inv(covariance) @ residual)


# Proof group 1 — skip parity

def test_skip_matches_euclidean_complete() -> None:
    factors, actions = make_data()
    scorer = MissingDataPolicy(Backend.SKIP, min_observed=2).build_scorer(6, 2)
    scorer.fit(factors, actions)
    row = factors[0]
    result = scorer.score(row)
    for action in range(2):
        expected = float(np.sum((row - scorer.centroids[action]) ** 2))
        assert result.distances[action] == pytest.approx(expected)


def test_skip_matches_euclidean_partial() -> None:
    factors, actions = make_data()
    scorer = MissingDataPolicy(Backend.SKIP, min_observed=2).build_scorer(6, 2)
    scorer.fit(factors, actions)
    mask = np.array([True, False, True, False, True, False])
    row = factors[0].copy()
    row[~mask] = np.nan
    result = scorer.score(row, mask)
    for action in range(2):
        assert result.distances[action] == pytest.approx(
            float(np.sum((row[mask] - scorer.centroids[action][mask]) ** 2))
        )


def test_skip_update_parity() -> None:
    factors, actions = make_data()
    batch = MissingDataPolicy(Backend.SKIP, min_observed=2).build_scorer(6, 2)
    batch.fit(factors, actions)
    stream = MissingDataPolicy(Backend.SKIP, min_observed=2).build_scorer(6, 2)
    for row, action in zip(factors, actions):
        stream.update(row, np.ones(6, dtype=bool), int(action))
    assert np.allclose(batch.within_cov, stream.within_cov)
    assert batch.action_support == stream.action_support
    assert batch.score(factors[0]).distances == pytest.approx(
        stream.score(factors[0]).distances
    )


# Proof group 4 — affine invariance

def test_affine_diagonal_rescale() -> None:
    factors, actions = make_data()
    scales = np.array([0.2, 2.0, 5.0, 0.7, 3.0, 1.4])
    original = MarginalMahalanobisScorer(6, 2, min_observed=2, regularization=1e-12)
    transformed = MarginalMahalanobisScorer(6, 2, min_observed=2, regularization=1e-12)
    original.fit(factors, actions)
    transformed.fit(factors * scales, actions)
    mask = np.array([True, False, True, True, False, True])
    row = factors[3]
    assert transformed.score(row * scales, mask).distances == pytest.approx(
        original.score(row, mask).distances, rel=1e-6, abs=1e-6
    )


def test_affine_translation() -> None:
    factors, actions = make_data()
    shift = np.array([2.0, -1.0, 0.3, 4.0, -2.0, 1.5])
    original = MarginalMahalanobisScorer(6, 2, min_observed=2)
    transformed = MarginalMahalanobisScorer(6, 2, min_observed=2)
    original.fit(factors, actions)
    transformed.fit(factors + shift, actions)
    row = factors[2]
    assert transformed.score(row + shift).distances == pytest.approx(
        original.score(row).distances
    )


def test_affine_partial_mask() -> None:
    factors, actions = make_data()
    scales = np.array([3.0, 0.5, 2.0, 1.5, 4.0, 0.8])
    shift = np.arange(6, dtype=float)
    first = make_scorer()
    second = MarginalMahalanobisScorer(6, 2, min_observed=2)
    second.fit(factors * scales + shift, actions)
    mask = np.array([True, False, True, True, True, False])
    row = factors[4]
    assert second.score(row * scales + shift, mask).action_index == first.score(
        row, mask
    ).action_index


# Proof group 6 — information monotonicity

def test_monotone_distance_grows() -> None:
    scorer = make_scorer()
    row = np.array([0.3, 0.25, 0.35, 0.4, 0.2, 0.32])
    masks = [
        np.array([True, True, False, False, False, False]),
        np.array([True, True, True, True, False, False]),
        np.ones(6, dtype=bool),
    ]
    distances = [scorer.score(row, mask).distances[0] for mask in masks]
    assert distances == pytest.approx([manual_distance(scorer, row, mask, 0) for mask in masks])
    assert distances[0] <= distances[1] + 1e-8 <= distances[2] + 1e-8


def test_monotone_separation_grows() -> None:
    scorer = make_scorer()
    masks = [
        np.array([True, True, False, False, False, False]),
        np.array([True, True, True, True, False, False]),
        np.ones(6, dtype=bool),
    ]
    values = [scorer.pair_separation(0, 1, mask) for mask in masks]
    assert values[0] <= values[1] + 1e-8 <= values[2] + 1e-8


def test_monotone_nested_masks() -> None:
    scorer = make_scorer()
    row = np.array([0.25, 0.22, 0.28, 0.3, 0.24, 0.27])
    masks = [
        np.array([True, True, False, False, False, False]),
        np.array([True, True, True, True, False, False]),
        np.ones(6, dtype=bool),
    ]
    values = [manual_distance(scorer, row, mask, 1) for mask in masks]
    assert all(left <= right + 1e-8 for left, right in zip(values, values[1:]))


# Proof group 7 — complete-data identity

def test_complete_matches_full_mahalanobis() -> None:
    scorer = make_scorer()
    row = make_data()[0][2]
    result = scorer.score(row)
    for action in range(2):
        assert result.distances[action] == pytest.approx(
            manual_distance(scorer, row, np.ones(6, dtype=bool), action)
        )


def test_complete_with_prior() -> None:
    factors, actions = make_data()
    scorer = MarginalMahalanobisScorer(6, 2, prior_weight=0.5, min_observed=2)
    scorer.fit(factors, actions)
    row = factors[0]
    result = scorer.score(row)
    for action in range(2):
        expected = manual_distance(scorer, row, np.ones(6, dtype=bool), action)
        expected -= 2.0 * 0.5 * np.log(scorer.priors[action])
        assert result.distances[action] == pytest.approx(expected)


# Proof group 8 — non-contamination

def test_update_ignores_masked_values() -> None:
    factors, actions = make_data()
    mask = np.array([True, False, True, False, True, True])
    left = MarginalMahalanobisScorer(6, 2, min_observed=2)
    right = MarginalMahalanobisScorer(6, 2, min_observed=2)
    for row, action in zip(factors, actions):
        changed = row.copy()
        changed[~mask] = 999.0
        left.update(row, mask, int(action))
        right.update(changed, mask, int(action))
    assert left.state_dict() == pytest.approx(right.state_dict(), nan_ok=True)


def test_masked_payload_irrelevant() -> None:
    scorer = make_scorer()
    mask = np.array([True, False, True, False, True, False])
    row = make_data()[0][0]
    changed = row.copy()
    changed[~mask] = -1234.0
    assert scorer.score(row, mask).distances == pytest.approx(
        scorer.score(changed, mask).distances
    )


def test_no_imputed_in_state() -> None:
    scorer = MarginalMahalanobisScorer(6, 2, min_observed=2)
    mask = np.array([True, False, True, False, True, True])
    row = make_data()[0][0].copy()
    row[~mask] = 999999.0
    scorer.update(row, mask, 0)
    state = scorer.state_dict()
    np.testing.assert_array_equal(state["dim_counts"][0], mask.astype(int))
    np.testing.assert_array_equal(state["pair_counts"][0], np.outer(mask, mask))
    assert "999999" not in repr(state)


# Unit tests — numerical correctness

def test_partial_count_oracle() -> None:
    scorer = MarginalMahalanobisScorer(4, 2, min_observed=2)
    masks = [
        np.array([True, False, True, False]),
        np.array([True, True, False, False]),
        np.array([False, True, True, False]),
    ]
    for index, mask in enumerate(masks):
        scorer.update(np.arange(4, dtype=float) + index, mask, index % 2)
    assert scorer._dim_counts[0].tolist() == [1, 1, 2, 0]
    assert scorer._dim_counts[1].tolist() == [1, 1, 0, 0]
    assert scorer._pair_counts[0, 0, 2] == 1


def test_complete_fit_stream_parity() -> None:
    factors, actions = make_data()
    batch = MarginalMahalanobisScorer(6, 2, min_observed=2)
    stream = MarginalMahalanobisScorer(6, 2, min_observed=2)
    batch.fit(factors, actions)
    for row, action in zip(factors, actions):
        stream.update(row, np.ones(6, dtype=bool), int(action))
    assert np.allclose(batch.within_cov, stream.within_cov, atol=1e-10)
    assert np.allclose(batch._dim_means, stream._dim_means, atol=1e-10)
    assert np.allclose(batch._pair_m2, stream._pair_m2, atol=1e-10)


def test_correlated_conditional_mean() -> None:
    scorer = make_scorer()
    scorer.within_cov = np.array(
        [[1.0, 0.8, 0.1, 0, 0, 0], [0.8, 1.0, 0, 0, 0, 0],
         [0.1, 0, 1.0, 0, 0, 0], [0, 0, 0, 1, 0, 0],
         [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1]], dtype=float
    )
    mean = scorer.centroids[0].copy()
    row = mean.copy()
    row[0] += 0.5
    mask = np.array([True, False, False, True, True, True])
    completed, _ = scorer.impute(row, mask, 0)
    expected = mean[1] + 0.8 * 0.5
    assert completed[1] == pytest.approx(expected)


def test_correlated_conditional_variance() -> None:
    scorer = make_scorer()
    scorer.within_cov = np.eye(6)
    scorer.within_cov[0, 1] = scorer.within_cov[1, 0] = 0.6
    row = scorer.centroids[0].copy()
    mask = np.array([True, False, True, True, True, True])
    _, variance = scorer.impute(row, mask, 0)
    assert variance[1] == pytest.approx(1.0 - 0.6**2)


def test_all_missing_impute() -> None:
    scorer = make_scorer()
    completed, variance = scorer.impute(
        np.full(6, np.nan), np.zeros(6, dtype=bool), 0
    )
    assert np.allclose(completed, scorer.centroids[0])
    assert np.allclose(variance, np.diag(scorer.within_cov))


def test_all_observed_impute() -> None:
    scorer = make_scorer()
    row = make_data()[0][1]
    completed, variance = scorer.impute(row, np.ones(6, dtype=bool), 1)
    assert np.array_equal(completed, row)
    assert np.array_equal(variance, np.zeros(6))


def test_collinear_data() -> None:
    rows = np.array([[value] * 4 for value in [0.1, 0.2, 0.8, 0.9]])
    scorer = MarginalMahalanobisScorer(4, 2, min_observed=2)
    scorer.fit(rows, np.array([0, 0, 1, 1]))
    assert np.all(
        np.linalg.eigvalsh(scorer.within_cov) >= scorer.regularization - 1e-12
    )
    assert scorer.score(rows[0], np.ones(4, dtype=bool)).action_index == 0


def test_indefinite_pair_estimates() -> None:
    scorer = MarginalMahalanobisScorer(3, 2, min_observed=2)
    rows = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 0.0, 1.0]])
    masks = np.array([
        [True, True, False], [True, False, True],
        [False, True, True], [True, True, True],
    ], dtype=bool)
    scorer.fit(rows, np.array([0, 0, 1, 1]), masks)
    assert np.all(np.linalg.eigvalsh(scorer.within_cov) > 0.0)


def test_minimum_observations_reject() -> None:
    scorer = make_scorer(min_observed=3)
    with pytest.raises(ValueError, match="at least 3"):
        scorer.score(np.array([0.2, 0.3, np.nan, np.nan, np.nan, np.nan]))


def test_unsupported_class_reject() -> None:
    scorer = MarginalMahalanobisScorer(3, 3, min_observed=2)
    with pytest.raises(ValueError, match="every action"):
        scorer.fit(np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]), np.array([0, 1]))


def test_nonfinite_reject() -> None:
    scorer = make_scorer()
    with pytest.raises(ValueError, match="finite"):
        scorer.score(np.array([0.1, np.inf, 0.2, 0.3, 0.4, 0.5]))
    with pytest.raises(ValueError, match="finite"):
        scorer.score(np.array([0.1, 0.2, 0.3, 0.4, 0.5, np.inf]), np.ones(6, dtype=bool))


def test_shape_mismatch_reject() -> None:
    scorer = make_scorer()
    with pytest.raises(ValueError, match="shape"):
        scorer.score(np.zeros(5))
    with pytest.raises(ValueError, match="boolean"):
        scorer.score(np.zeros(6), np.ones(6, dtype=int))


def test_prior_driven_tie_reversal() -> None:
    rows = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
    actions = np.array([1, 1, 0])
    scorer = MarginalMahalanobisScorer(2, 2, min_observed=2, prior_weight=1.0)
    scorer.fit(rows, actions)
    assert scorer.score(np.array([0.5, 0.5])).action_index == 1


def test_lambda_zero_no_prior() -> None:
    rows = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
    actions = np.array([0, 0, 1])
    scorer = MarginalMahalanobisScorer(2, 2, min_observed=2, prior_weight=0.0)
    scorer.fit(rows, actions)
    result = scorer.score(np.array([0.5, 0.5]))
    assert result.action_index == 0
    assert result.distances[0] == pytest.approx(result.distances[1])


def test_empty_fit_reject() -> None:
    scorer = MarginalMahalanobisScorer(3, 2)
    with pytest.raises(ValueError, match="at least one"):
        scorer.fit(np.empty((0, 3)), np.empty((0,), dtype=np.int64))


def test_pair_separation_symmetric() -> None:
    scorer = make_scorer()
    mask = np.ones(6, dtype=bool)
    assert scorer.pair_separation(0, 1, mask) == pytest.approx(
        scorer.pair_separation(1, 0, mask)
    )


# Unit tests — edge cases

def test_single_class_fit() -> None:
    scorer = MarginalMahalanobisScorer(3, 2, min_observed=2)
    with pytest.raises(ValueError, match="every action"):
        scorer.fit(np.ones((4, 3)), np.zeros(4, dtype=np.int64))


def test_two_dims_minimum() -> None:
    scorer = make_scorer(min_observed=2)
    result = scorer.score(np.array([0.2, 0.2, np.nan, np.nan, np.nan, np.nan]))
    assert result.n_observed == 2


def test_large_lambda() -> None:
    rows = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
    scorer = MarginalMahalanobisScorer(2, 2, min_observed=2, prior_weight=1.0)
    scorer.fit(rows, np.array([0, 0, 1]))
    assert scorer.score(np.array([0.5, 0.5])).action_index == 0


def test_state_dict_roundtrip() -> None:
    scorer = make_scorer(prior_weight=0.25)
    restored = MarginalMahalanobisScorer.from_state_dict(scorer.state_dict())
    row = make_data()[0][4]
    assert restored.score(row).distances == pytest.approx(scorer.score(row).distances)
    assert restored.action_support == scorer.action_support


def test_concurrent_update_deterministic() -> None:
    factors, actions = make_data()
    first = MarginalMahalanobisScorer(6, 2, min_observed=2)
    second = MarginalMahalanobisScorer(6, 2, min_observed=2)
    for row, action in zip(factors, actions):
        first.update(row, np.ones(6, dtype=bool), int(action))
        second.update(row, np.ones(6, dtype=bool), int(action))
    assert first.state_dict() == second.state_dict()


def test_one_sample_per_class() -> None:
    scorer = MarginalMahalanobisScorer(3, 2, min_observed=2)
    scorer.fit(np.array([[0.1, 0.2, 0.3], [0.8, 0.7, 0.9]]), np.array([0, 1]))
    assert scorer.is_ready
    assert scorer.score(np.array([0.1, 0.2, 0.3])).action_index == 0


def test_masked_inf_is_ignored_when_explicit_mask_is_present() -> None:
    scorer = make_scorer()
    row = make_data()[0][0].copy()
    mask = np.array([True, True, False, True, False, True])
    row[~mask] = np.inf
    assert scorer.score(row, mask).action_index == scorer.score(
        make_data()[0][0], mask
    ).action_index


def test_fit_masks_track_partial_support() -> None:
    factors, actions = make_data()
    masks = np.ones_like(factors, dtype=bool)
    masks[0, 0] = False
    scorer = MarginalMahalanobisScorer(6, 2, min_observed=2)
    scorer.fit(factors, actions, masks)
    assert scorer._dim_counts[0, 0] == len(factors) // 2 - 1


def test_update_rejects_invalid_action() -> None:
    scorer = make_scorer()
    with pytest.raises(ValueError, match="range"):
        scorer.update(np.zeros(6), np.ones(6, dtype=bool), 3)


def test_update_counts_priors_once_per_record() -> None:
    scorer = MarginalMahalanobisScorer(4, 2, min_observed=2)
    mask = np.array([True, True, False, False])
    scorer.update(np.array([0.1, 0.2, 999.0, 999.0]), mask, 0)
    scorer.update(np.array([0.8, 0.9, -999.0, -999.0]), mask, 1)
    assert scorer.n_total == 2
    assert scorer.priors == {0: 0.5, 1: 0.5}


def test_public_result_types_do_not_collide() -> None:
    assert MarginalScoringResult is not ScoringResult


def test_failed_mutations_preserve_verified_state() -> None:
    scorer = make_scorer()
    before = scorer.state_dict()
    factors, labels = make_data()
    masks = np.ones_like(factors, dtype=bool)
    masks[labels == 1, -1] = False
    with pytest.raises(ValueError):
        scorer.fit(factors, labels, masks)
    assert scorer.state_dict() == before
    with pytest.raises(FloatingPointError):
        scorer.update(np.full(6, 1e308), np.ones(6, dtype=bool), 1)
    assert scorer.state_dict() == before


def test_regularization_transforms_with_schema_units() -> None:
    rows = np.tile(np.arange(4.)[:, None], (1, 3))
    labels = np.array([0, 0, 1, 1])
    scales = np.array([0.01, 3., 100.])
    first = MarginalMahalanobisScorer(3, 2)
    second = MarginalMahalanobisScorer(3, 2, schema_scales=scales)
    first.fit(rows, labels)
    second.fit(rows * scales, labels)
    query = np.array([.1, .3, .4])
    assert second.score(query * scales).distances == pytest.approx(first.score(query).distances)


def test_corrupt_checkpoint_support_rejected() -> None:
    state = make_scorer().state_dict()
    state["n_total"] += 1
    with pytest.raises(ValueError, match="counts"):
        MarginalMahalanobisScorer.from_state_dict(state)
