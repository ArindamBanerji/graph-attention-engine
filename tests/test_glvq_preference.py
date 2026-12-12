"""Tests for the geometry-only GLVQ preference update."""

import numpy as np
import pytest

from gae import build_glvq_scorer


def make_scorer(*, tau=0.1, auto_pause_on_amber=False):
    return build_glvq_scorer(
        ["c0", "c1"], ["a0", "a1", "a2"], n_factors=2, n_prototypes=2,
        tau=tau, auto_pause_on_amber=auto_pause_on_amber,
    )


def configured_scorer(*, tau=0.1):
    return build_glvq_scorer(
        ["c0"], ["winner", "loser"],
        {"c0": {"winner": [[0.8, 0.8], [0.9, 0.9]],
                 "loser": [[0.2, 0.2], [0.3, 0.3]]}},
        n_factors=2, n_prototypes=2, tau=tau,
    )


def test_wrong_factor_length_raises_value_error():
    with pytest.raises(ValueError, match="must be"):
        make_scorer().update_preference(np.zeros(3), 0, 0, 1)


def test_non_finite_factor_raises_value_error():
    with pytest.raises(ValueError, match="NaN or Inf"):
        make_scorer().update_preference(np.array([np.nan, 0.5]), 0, 0, 1)


def test_category_index_out_of_range_raises_value_error():
    with pytest.raises(ValueError, match="category_index"):
        make_scorer().update_preference(np.zeros(2), 2, 0, 1)


def test_equal_actions_raise_value_error():
    with pytest.raises(ValueError, match="must differ"):
        make_scorer().update_preference(np.zeros(2), 0, 1, 1)


def test_action_index_out_of_range_raises_value_error():
    with pytest.raises(ValueError, match="winner_action_index"):
        make_scorer().update_preference(np.zeros(2), 0, 3, 1)


def test_margin_outside_unit_interval_raises_value_error():
    with pytest.raises(ValueError, match="margin"):
        make_scorer().update_preference(np.zeros(2), 0, 0, 1, margin=1.01)
    with pytest.raises(ValueError, match="margin"):
        make_scorer().update_preference(np.zeros(2), 0, 0, 1, margin=-0.01)


def test_frozen_scorer_skips_without_mutation():
    scorer = configured_scorer()
    before = scorer.prototypes.copy()
    scorer.freeze()
    result = scorer.update_preference(np.array([0.0, 0.0]), 0, 0, 1)
    assert result["skipped"] is True
    assert result["skip_reason"] == "frozen"
    np.testing.assert_array_equal(scorer.prototypes, before)


def test_paused_scorer_skips_without_mutation():
    scorer = make_scorer(auto_pause_on_amber=True)
    before = scorer.prototypes.copy()
    scorer.set_conservation_status("AMBER")
    result = scorer.update_preference(np.array([0.0, 0.0]), 0, 0, 1)
    assert result["skipped"] is True
    assert result["skip_reason"] == "paused"
    np.testing.assert_array_equal(scorer.prototypes, before)


def test_unfrozen_unpaused_scorer_updates():
    result = configured_scorer().update_preference(np.array([0.0, 0.0]), 0, 0, 1)
    assert result["skipped"] is False
    assert result["skip_reason"] is None


def test_winner_moves_toward_factor_vector():
    scorer = configured_scorer()
    f = np.array([0.0, 0.0])
    before = np.linalg.norm(scorer.prototypes[0, 0, 0] - f)
    scorer.update_preference(f, 0, 0, 1)
    assert np.linalg.norm(scorer.prototypes[0, 0, 0] - f) < before


def test_loser_moves_away_from_factor_vector():
    scorer = configured_scorer()
    f = np.array([0.0, 0.0])
    before = np.linalg.norm(scorer.prototypes[0, 1, 0] - f)
    scorer.update_preference(f, 0, 0, 1)
    assert np.linalg.norm(scorer.prototypes[0, 1, 0] - f) > before


def test_displacement_uses_one_common_scale_factor():
    scorer = configured_scorer()
    f = np.array([0.0, 0.0])
    winner = scorer.prototypes[0, 0, 0].copy()
    loser = scorer.prototypes[0, 1, 0].copy()
    result = scorer.update_preference(f, 0, 0, 1)
    winner_scale = result["winner_displacement"] / np.linalg.norm(f - winner)
    loser_scale = result["loser_displacement"] / np.linalg.norm(f - loser)
    np.testing.assert_allclose(winner_scale, loser_scale, rtol=1e-12)


def test_satisfied_preference_is_skipped():
    scorer = build_glvq_scorer(
        ["c0"], ["winner", "loser"],
        {"c0": {"winner": [[0.1, 0.1]], "loser": [[0.9, 0.9]]}},
        n_factors=2, n_prototypes=1,
    )
    result = scorer.update_preference(np.array([0.1, 0.1]), 0, 0, 1, margin=0.0)
    assert result["skipped"] is True
    assert result["skip_reason"] == "preference_satisfied"
    assert result["weight"] == 0.0


def test_unsatisfied_preference_has_positive_weight():
    result = configured_scorer().update_preference(np.array([0.0, 0.0]), 0, 0, 1)
    assert result["weight"] > 0.0
    assert result["skipped"] is False


def test_margin_zero_is_smaller_than_margin_one():
    first = configured_scorer().update_preference(np.array([0.0, 0.0]), 0, 0, 1, margin=0.0)
    second = configured_scorer().update_preference(np.array([0.0, 0.0]), 0, 0, 1, margin=1.0)
    assert second["weight"] > first["weight"]
    assert second["winner_displacement"] > first["winner_displacement"]


def test_eta_scales_displacement_linearly():
    first = configured_scorer().update_preference(np.array([0.0, 0.0]), 0, 0, 1, eta_pref=0.001)
    second = configured_scorer().update_preference(np.array([0.0, 0.0]), 0, 0, 1, eta_pref=0.002)
    np.testing.assert_allclose(second["winner_displacement"], 2 * first["winner_displacement"], rtol=1e-12)
    np.testing.assert_allclose(second["loser_displacement"], 2 * first["loser_displacement"], rtol=1e-12)


def test_large_temperature_reduces_update():
    small = configured_scorer(tau=0.1).update_preference(np.array([0.1, 0.1]), 0, 0, 1)
    large = configured_scorer(tau=1.0).update_preference(np.array([0.1, 0.1]), 0, 0, 1)
    assert large["winner_displacement"] < small["winner_displacement"]


def test_projection_keeps_winner_in_bounds_for_extreme_factor():
    scorer = configured_scorer()
    scorer.update_preference(np.array([-10.0, 10.0]), 0, 0, 1, eta_pref=100.0)
    assert np.all((scorer.prototypes >= 0.0) & (scorer.prototypes <= 1.0))


def test_projection_keeps_repulsion_in_bounds_at_boundary():
    scorer = build_glvq_scorer(
        ["c0"], ["winner", "loser"],
        {"c0": {"winner": [[0.9, 0.9]], "loser": [[0.99, 0.99]]}},
        n_factors=2, n_prototypes=1,
    )
    scorer.update_preference(np.array([0.0, 0.0]), 0, 0, 1, eta_pref=100.0)
    assert np.all((scorer.prototypes >= 0.0) & (scorer.prototypes <= 1.0))


def test_projection_matches_explicit_update_clip():
    scorer = configured_scorer()
    f = np.array([0.0, 0.0])
    winner = scorer.prototypes[0, 0, 0].copy()
    loser = scorer.prototypes[0, 1, 0].copy()
    d_winner = np.sum((f - winner) ** 2)
    d_loser = np.sum((f - loser) ** 2)
    sigma = 1.0 / (1.0 + np.exp(-np.clip((d_loser - d_winner) / scorer.tau, -500.0, 500.0)))
    weight = max(0.0, 1.0 - sigma)
    scale = 0.005 * weight * (2.0 / scorer.tau)
    expected_winner = np.clip(winner + scale * (f - winner), 0.0, 1.0)
    expected_loser = np.clip(loser - scale * (f - loser), 0.0, 1.0)
    scorer.update_preference(f, 0, 0, 1)
    np.testing.assert_allclose(scorer.prototypes[0, 0, 0], expected_winner)
    np.testing.assert_allclose(scorer.prototypes[0, 1, 0], expected_loser)


def test_verified_count_is_unchanged():
    scorer = configured_scorer()
    before = scorer.verified_count(0)
    scorer.update_preference(np.array([0.0, 0.0]), 0, 0, 1)
    assert scorer.verified_count(0) == before


def test_correct_count_is_unchanged():
    scorer = configured_scorer()
    before = scorer.gate_status(0)["correct"]
    scorer.update_preference(np.array([0.0, 0.0]), 0, 0, 1)
    assert scorer.gate_status(0)["correct"] == before


def test_decision_count_is_unchanged():
    scorer = configured_scorer()
    before = scorer.decision_count
    scorer.update_preference(np.array([0.0, 0.0]), 0, 0, 1)
    assert scorer.decision_count == before


def test_gate_status_is_unchanged():
    scorer = configured_scorer()
    before = scorer.gate_status(0).copy()
    scorer.update_preference(np.array([0.0, 0.0]), 0, 0, 1)
    assert scorer.gate_status(0) == before
    assert scorer.update_gate_stats == {"gated": 0, "applied": 0, "total": 0, "gate_rate": 0.0}


def test_serialization_round_trip_preserves_preference_geometry():
    scorer = configured_scorer()
    scorer.update_preference(np.array([0.0, 0.0]), 0, 0, 1)
    restored = type(scorer).from_config_dict(scorer.to_config_dict())
    np.testing.assert_array_equal(restored.prototypes, scorer.prototypes)


def test_serialization_preserves_all_prototypes_exactly():
    scorer = make_scorer()
    scorer.update_preference(np.array([0.1, 0.9]), 1, 2, 0)
    restored = type(scorer).from_config_dict(scorer.to_config_dict())
    np.testing.assert_allclose(restored.prototypes, scorer.prototypes, rtol=0.0, atol=0.0)


def test_preference_update_followed_by_score_is_valid():
    scorer = configured_scorer()
    scorer.update_preference(np.array([0.0, 0.0]), 0, 0, 1)
    result = scorer.score(np.array([0.0, 0.0]), 0)
    assert result.action_name in scorer.actions
    assert np.isclose(result.probabilities.sum(), 1.0)


def test_interleaved_verified_and_preference_updates_are_valid():
    scorer = configured_scorer()
    scorer.update(np.array([0.0, 0.0]), 0, 0, True)
    scorer.update_preference(np.array([0.2, 0.2]), 0, 0, 1)
    scorer.update(np.array([1.0, 1.0]), 0, 1, False, gt_action_index=0)
    assert np.all(np.isfinite(scorer.prototypes))
    assert scorer.decision_count == 2


def test_repeated_preference_updates_make_winner_closest():
    scorer = build_glvq_scorer(
        ["c0"], ["winner", "loser"],
        {"c0": {"winner": [[0.9, 0.9]], "loser": [[0.2, 0.2]]}},
        n_factors=2, n_prototypes=1,
    )
    f = np.array([0.0, 0.0])
    for _ in range(100):
        scorer.update_preference(f, 0, 0, 1)
    assert scorer.score(f, 0).action_index == 0


def test_existing_update_formula_remains_available():
    scorer = configured_scorer()
    before = scorer.decision_count
    result = scorer.update(np.array([0.0, 0.0]), 0, 0, True)
    assert result.outcome == "applied"
    assert scorer.decision_count == before + 1
    assert scorer.verified_count(0) == 1


def test_score_remains_finite_after_preference_only_learning():
    scorer = configured_scorer()
    for _ in range(8):
        scorer.update_preference(np.array([0.0, 0.0]), 0, 0, 1)
    result = scorer.score(np.array([0.3, 0.7]), 0)
    assert np.all(np.isfinite(result.probabilities))
    assert np.all(np.isfinite(result.distances))
    assert np.isclose(result.probabilities.sum(), 1.0)

