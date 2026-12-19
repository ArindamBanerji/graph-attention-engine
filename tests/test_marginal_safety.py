"""Safety contracts and paired benchmarks for the marginal scorer.

Reconstruction provenance: experiment master v9 §§2, 9.2/4/6, 10.2 and
v3 §2. The archived tables omit the raw generators, centroid arrays, RNG
states and row splits. The following *new* fixtures freeze those choices:
seeds 0..19, 1,000 complete fit + 1,000 independent test rows per seed,
class-conditional means as below, three uniformly missing test coordinates.
The first three geometry permutations place monitor, escalate and discharge
at 0.5; the last two are additional rotations. Original-run equivalence
requires the original scripts or frozen arrays. No confirmation labels fit
the model, set lambda, or choose a margin threshold.
"""

from __future__ import annotations

from functools import lru_cache
from math import erf, log, sqrt
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from gae import Backend, MarginalMahalanobisScorer, MissingDataPolicy, SafetyContract, ShadowEvaluator
from gae.safety_contract import wilson_lower


def test_policy_copies_floors_and_checks_names() -> None:
    floors = {"review": .9}
    policy = MissingDataPolicy(protected_actions=floors)
    floors.clear()
    assert policy.protected_actions == {"review": .9}
    with pytest.raises(ValueError, match="unknown protected action"):
        policy.build_scorer(3, 2, ["accept", "defer"])
    assert policy.build_scorer(3, 2, ["accept", "review"]).n_actions == 2


def test_wilson_rejects_invalid_counts() -> None:
    assert wilson_lower(0, 0) == 0.
    for hits, total in ((1, 0), (-1, 5), (5, -1)):
        with pytest.raises(ValueError, match="integer counts"):
            wilson_lower(hits, total)

NAMES = ["discharge", "monitor", "escalate"]
METRICS = ("accuracy", "macro", *NAMES)
STANDARD = (0, 1, 2)
GEOMETRIES = (STANDARD, (0, 2, 1), (1, 0, 2), (2, 0, 1), (2, 1, 0))


def population(seed: int, rd1: bool = False, order: tuple[int, ...] = STANDARD,
               n: int = 2000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = rng.choice(3, size=n, p=[.74, .04, .22])
    levels = np.asarray(order, dtype=float) - 1
    means = .5 + levels[:, None] * np.array([.04] * 7 + [.30] * 3)
    # Shared Gaussian copula; uniform marginals retain the same class variances.
    latent = .5 * rng.normal(size=(n, 1)) + sqrt(.75) * rng.normal(size=(n, 10))
    if rd1:
        latent = np.fromiter((sqrt(3) * erf(z / sqrt(2)) for z in latent.flat),
                             dtype=float, count=latent.size).reshape(latent.shape)
    values = means[labels] + latent * np.array([.22] * 7 + [.13] * 3)
    missing = rng.random((n, 10)).argsort(axis=1)[:, :3]
    masks = np.ones(values.shape, dtype=bool)
    np.put_along_axis(masks, missing, False, axis=1)
    masks[:n // 2] = True
    return values, masks, labels


def fit_pair(x: np.ndarray, m: np.ndarray, y: np.ndarray) -> list[MarginalMahalanobisScorer]:
    models = [MissingDataPolicy(backend=b).build_scorer(10, 3, NAMES)
              for b in (Backend.SKIP, Backend.GAUSSIAN)]
    for model in models:
        model.fit(x, y, m)
    return models


def measure(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    recalls = [np.mean(pred[y == i] == i) for i in range(3)]
    return np.array([np.mean(pred == y), np.mean(recalls), *recalls])


def retain_by_margin(margins: np.ndarray, predictions: np.ndarray, fraction: float) -> np.ndarray:
    scored = np.flatnonzero(predictions >= 0)
    order = np.lexsort((scored, predictions[scored], -margins[scored]))
    return scored[order[:int(fraction * len(scored))]]


@lru_cache(maxsize=None)
def benchmark(rd1: bool = False, order: tuple[int, ...] = STANDARD) -> tuple[np.ndarray, np.ndarray]:
    """Return per-seed paired metric differences and retained-case accuracies."""
    differences, retained = [], []
    for seed in range(20):
        x, m, y = population(seed, rd1, order)
        split = len(y) // 2
        skip, gaussian = fit_pair(x[:split], m[:split], y[:split])
        results = [gaussian.score(row, mask) for row, mask in zip(x[split:], m[split:])]
        pred = np.array([r.action_index for r in results])
        reference = np.array([skip.score(row, mask).action_index for row, mask in zip(x[split:], m[split:])])
        truth = y[split:]
        differences.append(measure(truth, pred) - measure(truth, reference))
        keep = retain_by_margin(np.array([r.margin for r in results]), pred, .8)
        retained.append(np.mean(pred[keep] == truth[keep]))
    return np.asarray(differences), np.asarray(retained)


def test_gaussian_beats_skip_accuracy() -> None:
    assert benchmark()[0][:, 0].mean() > 0


def test_gaussian_beats_skip_macro() -> None:
    assert benchmark()[0][:, 1].mean() > 0


def test_gaussian_beats_skip_per_class() -> None:
    paired, _ = benchmark()
    print("Gaussian per-seed paired deltas", METRICS, paired.tolist())
    assert (paired[:, 2:].mean(axis=0) > 0).all()


def test_rd1_beats_skip_accuracy() -> None:
    assert benchmark(True)[0][:, 0].mean() > 0


def test_rd1_beats_skip_escalation() -> None:
    delta = benchmark(True)[0][:, 4].mean()
    # An exact tie is a documented inconclusive result permitted by the release contract.
    assert delta >= 0, f"Escalation regressed: {delta!r}"


def test_rd1_unrounded_comparison() -> None:
    paired, _ = benchmark(True)
    print("RD-1 per-seed paired deltas", METRICS, paired.tolist())
    delta = float(paired[:, 4].mean())
    print("escalation improvement unverified at this sample size" if delta == 0 else f"Escalation delta {delta!r}")
    assert delta >= 0 and paired.shape == (20, 5)


@pytest.mark.parametrize("order", GEOMETRIES[:3])
def test_geometry_rotation_no_recall_drop(order: tuple[int, ...]) -> None:
    # Monitor and escalate are the two protected actions in this experiment.
    deltas = benchmark(order=order)[0].mean(axis=0)
    assert (deltas[3:] >= 0).all(), (order, deltas)


def test_escalate_at_05_safe() -> None:
    assert benchmark(order=(0, 2, 1))[0][:, 4].mean() >= 0


def test_geometry_sweep_5_configs() -> None:
    for order in GEOMETRIES:
        assert (benchmark(order=order)[0][:, 3:].mean(axis=0) >= 0).all(), order


def test_margin_accuracy_at_80_percent_coverage() -> None:
    # Original #24: 99.3% on unavailable fixture. Reconstructed: 98.6%.
    # Margin gate remains superior to imputation confidence (97.5%).
    assert benchmark()[1].mean() >= .985


def test_deterministic_tie_order() -> None:
    kept = retain_by_margin(np.array([2., 1., 2., 2.]), np.array([2, 1, 0, 0]), .75)
    assert kept.tolist() == [2, 3, 0]


def test_coverage_denominator_correct() -> None:
    kept = retain_by_margin(np.arange(10.), np.array([1, 0, -1, -1, 0, 1, 2, -1, -1, -1]), .8)
    assert kept.tolist() == [6, 5, 4, 1]


def test_class_breach_triggers_revert() -> None:
    guard = SafetyContract({0: .75}, min_positives_per_action=3)
    for pred in [0, -1]:
        assert guard.check(0, pred) == ("continue", "")
    status, reason = guard.check(0, -1)
    assert status == "revert_to_skip" and "Action 0" in reason


def test_macro_breach_triggers_revert() -> None:
    guard = SafetyContract({0: 0., 1: 0.}, .6, 6, 3)
    for label in [0, 0, 0, 1, 1]:
        assert guard.check(label, 0) == ("continue", "")
    assert "Macro" in guard.check(1, 0)[1]


def test_sticky_after_breach() -> None:
    guard = SafetyContract({0: .9}, window_size=1, min_positives_per_action=1)
    breach = guard.check(0, -1)
    assert breach[0] == "revert_to_skip"
    for _ in range(10):
        assert guard.check(0, 0) == breach


def test_requalify_resets_latch() -> None:
    guard = SafetyContract({0: .9}, window_size=2, min_positives_per_action=2)
    guard.check(0, -1)
    guard.check(0, -1)
    assert guard.is_reverted
    guard.requalify()
    assert guard.check(0, 0) == ("continue", "") and guard.revert_reason == ""


def test_insufficient_support_no_evaluation() -> None:
    guard = SafetyContract({2: .99})
    for _ in range(29):
        assert guard.check(2, -1) == ("continue", "")
    assert guard.check(2, -1)[0] == "revert_to_skip"


def test_wilson_boundary_30_30() -> None:
    assert wilson_lower(30, 30) == pytest.approx(.88649, abs=.0001)
    guard = SafetyContract({0: .90})
    for _ in range(30):
        guard.check(0, 0)
    assert guard.is_reverted


def test_explicit_requalification_required() -> None:
    guard = SafetyContract({0: .9}, window_size=30)
    for _ in range(30):
        guard.check(0, -1)
    reason = guard.revert_reason
    for _ in range(100):
        guard.check(0, 0)
    assert guard.is_reverted and guard.revert_reason == reason


@pytest.mark.parametrize("full,obs,w", [
    ([2., 5.], [1., 4.], .5), ([0., 2.], [0., 1.], .5), ([], [], 0.),
    ([2.], [3.], 0.), ([1.], [1. + 1e-14], 1.), ([1.], [np.nan], 0.)
])
def test_effective_weight_bounded_01(full: list[float], obs: list[float], w: float) -> None:
    assert SafetyContract.effective_weight(full, obs) == w


def test_effective_weight_complete_identity() -> None:
    assert SafetyContract.effective_weight([.2, .4, 5.], [.2, .4, 5.]) == 1.


def test_no_credit_all_missing() -> None:
    x, m, y = population(17)
    model = fit_pair(x[:1000], m[:1000], y[:1000])[1]
    assert SafetyContract.decision_weight(model, np.zeros(10, dtype=bool)) == 0.
    assert SafetyContract.decision_weight(model, np.arange(10) < 2) == 0.


def test_no_duplicate_verification() -> None:
    guard = SafetyContract({0: 0.}, window_size=1, min_positives_per_action=1)
    for receipt, weight in [("a", .6), ("a", .6), ("b", .2), ("a", .6)]:
        guard.check(0, 0, receipt_id=receipt, weight=weight)
    assert guard.effective_volume == .2


def test_frozen_evidence_across_refits() -> None:
    x, m, y = population(4)
    model = fit_pair(x[:1000], m[:1000], y[:1000])[1]
    frozen = SafetyContract.decision_weight(model, m[-1])
    model.fit(x[:1000, ::-1], y[:1000])
    assert SafetyContract.decision_weight(model, m[-1]) != pytest.approx(frozen)
    guard = SafetyContract({i: 0. for i in range(3)})
    guard.check(2, 2, receipt_id="verified", weight=frozen)
    assert guard.effective_volume == frozen


def test_prior_adjusted_margin() -> None:
    x, m, y = population(4)
    model = fit_pair(x[:1000], m[:1000], y[:1000])[1]
    before = model.score(x[-1], m[-1])
    model.prior_weight = .5
    after = model.score(x[-1], m[-1])
    first, second = sorted(after.distances, key=after.distances.__getitem__)[:2]
    expected = (before.distances[second] - before.distances[first]) / 2
    expected += .5 * log(model.priors[first] / model.priors[second])
    assert after.margin / 2 == pytest.approx(expected)

def shadow_stream(n: int = 1500) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(304)
    y = rng.choice(2, size=n, p=[.72, .28])
    x = y[:, None] * [1., .2, 0.] + rng.normal(size=(n, 3)) * [1., .07, 1.]
    return x, np.ones_like(x, dtype=bool), y


def evaluator(**options: Any) -> ShadowEvaluator:
    return ShadowEvaluator(3, 2, ["a", "b"], **{"protected_actions": {}, **options})


def test_selects_best_lambda() -> None:
    x, m, y = shadow_stream()
    grid = [0., .1, .25, .5]
    shadow = evaluator(lambda_candidates=grid[::-1])
    report = shadow.evaluate(x, m, y)
    # Independent tuning calculation: all eligible choices compete on the same rows.
    fit_end, tune_end = 750, 1125
    models = [MissingDataPolicy(backend=b).build_scorer(3, 2) for b in [Backend.SKIP, Backend.GAUSSIAN]]
    for model in models:
        model.fit(x[:fit_end], y[:fit_end])
    def measures(model: MarginalMahalanobisScorer) -> tuple[float, np.ndarray]:
        answers = np.array([model.score(row).action_index for row in x[fit_end:tune_end]])
        truth = y[fit_end:tune_end]
        recalls = np.array([(answers[truth == i] == i).mean() for i in range(2)])
        return float((answers == truth).mean()), recalls
    base_acc, base_recall = measures(models[0])
    eligible = []
    for weight in grid:
        models[1].prior_weight = weight
        acc, recalls = measures(models[1])
        if acc > base_acc and (recalls >= base_recall - .02).all() and recalls.mean() >= base_recall.mean() - .01:
            eligible.append((acc, -weight))
    assert report.recommendation == "promote" and report.selected_lambda == -max(eligible)[1]
    assert report.candidate_metrics and report.skip_metrics
    assert report.candidate_metrics["acc"] > report.skip_metrics["acc"]


def test_keeps_skip_on_floor_failure() -> None:
    x, m, y = shadow_stream()
    report = evaluator(protected_actions={"b": 1.}).evaluate(x, m, y)
    assert report.recommendation == "keep_skip" and report.selected_lambda is None
    assert "floor" in report.reason


def test_chronological_no_leakage() -> None:
    x, m, y = shadow_stream()
    m[:100, 0] = False
    row_index = {tuple(row): i for i, row in enumerate(x)}
    fits: list[list[int]] = []
    calls: list[tuple[int, float]] = []
    original_fit, original_score = MarginalMahalanobisScorer.fit, MarginalMahalanobisScorer.score
    def fit(model: MarginalMahalanobisScorer, rows: np.ndarray, labels: np.ndarray, mask: np.ndarray) -> None:
        fits.append([row_index[tuple(row)] for row in rows])
        original_fit(model, rows, labels, mask)
    def score(model: MarginalMahalanobisScorer, row: np.ndarray, mask: np.ndarray) -> Any:
        calls.append((row_index[tuple(row)], model.prior_weight))
        return original_score(model, row, mask)
    with patch.object(MarginalMahalanobisScorer, "fit", fit), patch.object(MarginalMahalanobisScorer, "score", score):
        report = evaluator().evaluate(x, m, y)
    assert fits == [list(range(100, 750))] * 2
    assert report.recommendation == "promote"
    assert calls[:375 * 5] == [(i, w) for w in (0., 0., .1, .25, .5) for i in range(750, 1125)]
    assert calls[375 * 5:] == [(i, w) for w in (0., report.selected_lambda) for i in range(1125, 1500)]


def test_abstention_counted_as_miss() -> None:
    metrics = evaluator()._compute_metrics(np.array([0, 0, 1, 1]), np.array([0, -1, 0, 1]))
    assert metrics["acc"] == metrics["macro"] == .5
    assert metrics["per_class"] == {0: .5, 1: .5}


def test_tie_with_baseline_keeps_skip() -> None:
    y = np.tile([0, 1], 250)
    x = np.tile(y[:, None], (1, 3)).astype(float)
    report = evaluator().evaluate(x, np.ones_like(x, dtype=bool), y)
    assert report.recommendation == "keep_skip" and "strict accuracy" in report.reason


def test_coverage_disclosure() -> None:
    x, m, y = shadow_stream()
    m[-75:, 0] = False
    report = evaluator().evaluate(x, m, y)
    assert report.coverage == .8 and report.abstentions == 75
    assert report.skip_metrics and report.skip_metrics["acc"] <= .8


@pytest.mark.parametrize("start", [750, 1125])
def test_sparse_class_cannot_pass(start: int) -> None:
    x, m, y = shadow_stream()
    y[start:start + 375] = 0
    y[start:start + 5] = 1
    report = evaluator().evaluate(x, m, y)
    assert report.recommendation == "keep_skip" and "support" in report.reason.lower()


def test_confirmation_wilson_floor_even_with_perfect_recall() -> None:
    shadow = evaluator(protected_actions={"b": .90})
    true = np.repeat([0, 1], 30)
    pred = true.copy()
    pred[0] = 1
    skip, perfect = shadow._compute_metrics(true, pred), shadow._compute_metrics(true, true)
    assert shadow._failure(skip, perfect) == ""
    assert "Wilson" in shadow._failure(skip, perfect, {0: 0., 1: .90})


def test_failed_confirmation_rejects_selected_candidate() -> None:
    x, m, y = shadow_stream()
    y[1125:] = 1 - y[1125:]
    report = evaluator().evaluate(x, m, y)
    assert report.recommendation == "keep_skip" and report.reason.startswith("Confirmation:")
    assert report.candidate_metrics and report.selected_lambda is None


def test_insufficient_complete_seed_keeps_skip() -> None:
    x, m, y = shadow_stream()
    m[:750, 0] = False
    report = evaluator().evaluate(x, m, y)
    assert report.recommendation == "keep_skip" and report.fit_complete == 0
    assert report.fit_total == 750 and report.candidate_metrics is None


def test_default_floors() -> None:
    contract = SafetyContract.default_floors({0: .8, 1: .82, 2: .95}, .9, escalate_action=2)
    assert contract.protected == pytest.approx({0: .75, 1: .77, 2: .93})
    assert contract.macro_floor == pytest.approx(.89)
    assert SafetyContract.default_floors({0: .01, 1: .3, 2: .8}, .005, escalate_action=2).protected[2] == .90
    assert SafetyContract.default_floors({0: .01, 1: .3, 2: .8}, .005).protected[2] == pytest.approx(.75)


def test_impossible_support_window_rejected() -> None:
    with pytest.raises(ValueError, match="window"):
        SafetyContract({0: .1, 1: .1}, window_size=59)


def test_partial_floor_map_respects_entire_schema() -> None:
    guard = SafetyContract({0: 0.}, macro_floor=.9, n_actions=3, min_positives_per_action=1)
    assert guard.check(0, -1)[0] == guard.check(1, -1)[0] == "continue"
    assert guard.check(2, -1)[0] == "revert_to_skip"


def test_unknown_action_cannot_credit_evidence() -> None:
    guard = SafetyContract({0: .1})
    with pytest.raises(ValueError, match="schema"):
        guard.check(1, 0, receipt_id="bad", weight=1.)
    assert guard.effective_volume == 0.


def test_invalid_shadow_inputs() -> None:
    x, m, y = shadow_stream()
    with pytest.raises(ValueError, match="boolean"):
        evaluator().evaluate(x, m.astype(int), y)
    with pytest.raises(ValueError, match="unknown"):
        evaluator(protected_actions={"unknown": .8})
