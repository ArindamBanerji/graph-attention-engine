"""Contract tests for the production GLVQ scorer."""

from types import SimpleNamespace

import numpy as np
import pytest

from gae import GLVQScorer, ScoringResult, build_glvq_scorer, build_hybrid_scorer
from gae.profile_scorer import build_profile_scorer


def make_scorer(categories=None, actions=None, factors=4, prototypes=5, tau=0.1, auto_pause_on_amber=False):
    return build_glvq_scorer(
        categories or ["c0", "c1"], actions or ["a0", "a1", "a2"],
        n_factors=factors, n_prototypes=prototypes, tau=tau,
        auto_pause_on_amber=auto_pause_on_amber,
    )


def test_cold_start_result_shape_and_probability_mass():
    result = make_scorer().score(np.full(4, 0.5), 0)
    assert isinstance(result, ScoringResult)
    assert 0 <= result.action_index < 3
    assert result.probabilities.shape == (3,)
    assert np.isclose(result.probabilities.sum(), 1.0)


def test_exact_prototype_scores_its_action():
    values = {"c0": {"a0": [[0.9, 0.9]] * 5, "a1": [[0.1, 0.1]] * 5}}
    result = build_glvq_scorer(["c0"], ["a0", "a1"], values, n_factors=2, n_prototypes=5).score(np.array([0.9, 0.9]))
    assert result.action_index == 0
    assert result.confidence > 0.99


def test_nearest_of_multiple_prototypes_controls_distance():
    values = {"c0": {"a0": [[0.0, 0.0], [0.2, 0.2], [1.0, 1.0]], "a1": [[0.8, 0.8]] * 3}}
    result = build_glvq_scorer(["c0"], ["a0", "a1"], values, n_factors=2, n_prototypes=3).score(np.array([0.2, 0.2]))
    assert result.action_index == 0
    assert result.distances[0] < result.distances[1]


def test_temperature_changes_sharpness():
    values = {"c0": {"a0": [[0.9, 0.9]], "a1": [[0.1, 0.1]]}}
    sharp = build_glvq_scorer(["c0"], ["a0", "a1"], values, n_factors=2, n_prototypes=1, tau=0.01)
    flat = build_glvq_scorer(["c0"], ["a0", "a1"], values, n_factors=2, n_prototypes=1, tau=1.0)
    f = np.array([0.9, 0.9])
    assert sharp.score(f).confidence > flat.score(f).confidence
    assert flat.score(f).confidence < 0.9


def test_neutral_cold_start_is_valid():
    result = make_scorer().score(np.full(4, 0.5), 0)
    assert np.isfinite(result.entropy)
    assert result.confidence < 0.9


def test_confirm_moves_nearest_positive_toward_input():
    scorer = make_scorer(categories=["c"], actions=["a", "b"], factors=2, prototypes=2)
    scorer.prototypes[0, 0] = [[0.1, 0.1], [0.2, 0.2]]
    scorer.prototypes[0, 1] = [[0.9, 0.9], [0.8, 0.8]]
    f = np.array([0.0, 0.0])
    before = np.linalg.norm(scorer.prototypes[0, 0, 0] - f)
    scorer.update(f, 0, 0, correct=True)
    assert np.linalg.norm(scorer.prototypes[0, 0, 0] - f) < before


def test_confirm_repels_runner_up():
    scorer = make_scorer(categories=["c"], actions=["a", "b"], factors=2, prototypes=1)
    scorer.prototypes[0, 0, 0] = [0.1, 0.1]
    scorer.prototypes[0, 1, 0] = [0.3, 0.3]
    f = np.array([0.0, 0.0])
    before = np.linalg.norm(scorer.prototypes[0, 1, 0] - f)
    scorer.update(f, 0, 0, correct=True)
    assert np.linalg.norm(scorer.prototypes[0, 1, 0] - f) > before


def test_override_attracts_ground_truth_and_repels_prediction():
    scorer = make_scorer(categories=["c"], actions=["a", "b"], factors=2, prototypes=1)
    scorer.prototypes[0, 0, 0] = [0.2, 0.2]
    scorer.prototypes[0, 1, 0] = [0.8, 0.8]
    f = np.array([0.0, 0.0])
    pred_before = np.linalg.norm(scorer.prototypes[0, 1, 0] - f)
    gt_before = np.linalg.norm(scorer.prototypes[0, 0, 0] - f)
    scorer.update(f, 0, 1, correct=False, gt_action_index=0)
    assert np.linalg.norm(scorer.prototypes[0, 1, 0] - f) > pred_before
    assert np.linalg.norm(scorer.prototypes[0, 0, 0] - f) < gt_before


def test_separable_learning_exceeds_ninety_percent():
    scorer = make_scorer(categories=["c"], actions=["low", "high"], factors=2, prototypes=3)
    rng = np.random.default_rng(2)
    for _ in range(100):
        action = int(rng.integers(0, 2))
        f = np.array([0.2, 0.2]) if action == 0 else np.array([0.8, 0.8])
        f = np.clip(f + rng.normal(0, 0.03, 2), 0, 1)
        predicted = scorer.score(f).action_index
        scorer.update(f, 0, predicted, correct=predicted == action, gt_action_index=action)
    correct = sum(scorer.score(np.array([x, x])).action_index == (x > 0.5) for x in np.linspace(0.1, 0.9, 40))
    assert correct / 40 > 0.9


def test_penalty_ratio_increases_repulsion():
    def run(ratio):
        s = make_scorer(categories=["c"], actions=["a", "b"], factors=2, prototypes=1)
        s.prototypes[0, 0, 0] = [0.2, 0.2]
        s.prototypes[0, 1, 0] = [0.8, 0.8]
        before = s.prototypes[0, 1, 0].copy()
        s.penalty_ratio = ratio
        s.update(np.array([0.0, 0.0]), 0, 1, False, gt_action_index=0)
        return np.linalg.norm(s.prototypes[0, 1, 0] - before)
    assert run(20.0) > run(1.0)


def test_fresh_gate_is_closed():
    status = make_scorer(categories=["c"], actions=["a", "b"]).gate_status(0)
    assert status["status"] == "CLOSED"
    assert status["verified"] == 0


def test_gate_opens_after_sufficient_correct_confirms():
    scorer = make_scorer(categories=["c"], actions=["a", "b"], factors=2)
    for _ in range(20):
        scorer.update(np.array([0.5, 0.5]), 0, 0, True)
    assert scorer.gate_status(0)["status"] == "OPEN"


def test_gate_closes_when_accuracy_drops():
    scorer = make_scorer(categories=["c"], actions=["a", "b"], factors=2)
    for _ in range(20):
        scorer.update(np.array([0.5, 0.5]), 0, 0, True)
    for _ in range(20):
        scorer.update(np.array([0.5, 0.5]), 0, 1, False, gt_action_index=0)
    assert scorer.gate_status(0)["status"] == "CLOSED"


def test_gate_status_reports_counts():
    scorer = make_scorer(categories=["c"], actions=["a", "b"])
    scorer.update(np.full(4, 0.5), 0, 0, True)
    status = scorer.gate_status()
    assert status[0]["verified"] == 1
    assert status[0]["correct"] == 1


def test_serialization_round_trip_is_lossless():
    scorer = make_scorer(categories=["c"], actions=["a", "b"], factors=3, prototypes=2)
    f = np.array([0.2, 0.4, 0.6])
    for _ in range(5):
        scorer.update(f, 0, 0, True)
    restored = GLVQScorer.from_config_dict(scorer.to_config_dict())
    left, right = scorer.score(f), restored.score(f)
    np.testing.assert_allclose(left.probabilities, right.probabilities)
    np.testing.assert_allclose(left.distances, right.distances)


def test_serialization_preserves_prototype_shape():
    scorer = make_scorer(categories=["a", "b"], actions=["x", "y"], factors=3, prototypes=4)
    restored = GLVQScorer.from_config_dict(scorer.to_config_dict())
    assert restored.prototypes.shape == (2, 2, 4, 3)


def test_serialization_preserves_gate_counts():
    scorer = make_scorer(categories=["c"], actions=["a", "b"])
    scorer.update(np.full(4, 0.5), 0, 0, True)
    restored = GLVQScorer.from_config_dict(scorer.to_config_dict())
    assert restored.verified_count(0) == 1
    assert restored.accuracy(0) == 1.0


def test_factory_none_initializes_half():
    scorer = build_glvq_scorer(["c"], ["a"], None, n_factors=3, n_prototypes=2)
    assert np.all(scorer.prototypes == 0.5)


def test_factory_uses_explicit_prototypes():
    scorer = build_glvq_scorer(["c"], ["a"], {"c": {"a": [[0.1, 0.2], [0.3, 0.4]]}}, n_factors=2, n_prototypes=2)
    assert scorer.prototypes[0, 0, 0, 0] == 0.1


def test_hybrid_starts_with_profile():
    profile = build_profile_scorer(["c"], ["a", "b"], n_factors=2)
    hybrid = build_hybrid_scorer(["c"], ["a", "b"], profile, build_glvq_scorer(["c"], ["a", "b"], n_factors=2), switchover=2)
    assert hybrid.active_scorer is profile


def test_hybrid_switches_after_switchover():
    profile = build_profile_scorer(["c"], ["a", "b"], n_factors=2)
    glvq = build_glvq_scorer(["c"], ["a", "b"], n_factors=2)
    hybrid = build_hybrid_scorer(["c"], ["a", "b"], profile, glvq, switchover=1)
    hybrid.update(np.array([0.5, 0.5]), 0, 0, True)
    assert hybrid.active_scorer is glvq


def test_hybrid_updates_both_scorers():
    profile = build_profile_scorer(["c"], ["a", "b"], n_factors=2)
    glvq = build_glvq_scorer(["c"], ["a", "b"], n_factors=2)
    hybrid = build_hybrid_scorer(["c"], ["a", "b"], profile, glvq, switchover=10)
    hybrid.update(np.array([0.1, 0.1]), 0, 0, True)
    assert profile.verified_count(0) == 1
    assert glvq.verified_count(0) == 1


def test_one_prototype_matches_profile_top_action():
    rng = np.random.default_rng(4)
    centroids = {"c": {"a": [0.1, 0.1], "b": [0.9, 0.9]}}
    profile = build_profile_scorer(["c"], ["a", "b"], centroids=centroids)
    glvq = build_glvq_scorer(["c"], ["a", "b"], {"c": {"a": [[0.1, 0.1]], "b": [[0.9, 0.9]]}}, n_factors=2, n_prototypes=1)
    for _ in range(10):
        f = rng.random(2)
        assert profile.score(f, 0).action_index == glvq.score(f, 0).action_index


def test_scoring_result_fields_match_profile():
    profile = build_profile_scorer(["c"], ["a", "b"], n_factors=2)
    glvq = build_glvq_scorer(["c"], ["a", "b"], n_factors=2)
    assert set(vars(profile.score(np.ones(2), 0))) == set(vars(glvq.score(np.ones(2), 0)))


def test_stress_multicategory_learning():
    rng = np.random.default_rng(42)
    anchors = np.array([[0.1] * 6, [0.35] * 6, [0.65] * 6, [0.9] * 6])
    initial = {f"c{i}": {f"a{j}": (anchors[j] + np.linspace(-0.01, 0.01, 5)[:, None]).tolist() for j in range(4)} for i in range(4)}
    scorer = build_glvq_scorer(
        [f"c{i}" for i in range(4)], [f"a{i}" for i in range(4)],
        initial, n_factors=6, n_prototypes=5,
    )
    cases = [(int(rng.integers(0, 4)), int(rng.integers(0, 4))) for _ in range(200)]
    for category, action in cases[:140]:
        f = np.clip(anchors[action] + rng.normal(0, 0.03, 6), 0, 1)
        predicted = scorer.score(f, category).action_index
        scorer.update(f, category, predicted, predicted == action, gt_action_index=action)
    correct = 0
    for category, action in cases[140:]:
        f = np.clip(anchors[action] + rng.normal(0, 0.03, 6), 0, 1)
        correct += scorer.score(f, category).action_index == action
    assert correct / 60 > 0.65


def test_invalid_shape_rejected():
    with pytest.raises(ValueError):
        make_scorer().score(np.ones(3), 0)


def test_invalid_prototype_values_rejected():
    with pytest.raises(ValueError):
        build_glvq_scorer(["c"], ["a"], {"c": {"a": [[1.1, 0.0]]}}, n_factors=2, n_prototypes=1)


def test_pause_and_resume_match_profile_protocol():
    scorer = make_scorer(categories=["c"], actions=["a", "b"], factors=2, auto_pause_on_amber=True)
    before = scorer.prototypes.copy()
    scorer.set_conservation_status("AMBER")
    scorer.update(np.zeros(2), 0, 0, True)
    np.testing.assert_array_equal(before, scorer.prototypes)
    scorer.set_conservation_status("GREEN")
    scorer.update(np.zeros(2), 0, 0, True)
    assert scorer.decision_count == 2

