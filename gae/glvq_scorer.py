"""Generalized Learning Vector Quantization scorer.

This module is intentionally parallel to :mod:`gae.profile_scorer`.  It
shares the public result and learning-update types, but keeps a separate
storage shape: every category/action pair owns several prototypes.  The
implementation is dependency-light so it can be enabled without changing
the established ProfileScorer persistence format or behaviour.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from gae.convergence import ConservationStateMachine
from gae.primitives import compute_entropy
from gae.profile_scorer import CentroidUpdate, ScoringResult


class GLVQScorer:
    """Multi-prototype competitive scorer with ProfileScorer-compatible API."""

    GATE_MIN_VERIFIED = 20
    GATE_ACCURACY = 0.80

    def __init__(
        self,
        prototypes: np.ndarray,
        actions: List[str],
        categories: Optional[List[str]] = None,
        n_prototypes: Optional[int] = None,
        tau: float = 0.1,
        eta: float = 0.05,
        eta_neg: float = 0.05,
        decay: float = 0.001,
        penalty_ratio: float = 20.0,
        factors: Optional[List[str]] = None,
        min_confidence: float = 0.0,
        auto_pause_on_amber: bool = False,
    ) -> None:
        values = np.asarray(prototypes, dtype=np.float64)
        if values.ndim != 4:
            raise ValueError("prototypes must have shape (categories, actions, prototypes, factors)")
        if not actions or len(set(actions)) != len(actions):
            raise ValueError("actions must be a non-empty list of unique names")
        if n_prototypes is not None and values.shape[2] != n_prototypes:
            raise ValueError("n_prototypes does not match prototypes.shape[2]")
        if not np.all(np.isfinite(values)):
            raise ValueError("prototypes must contain only finite values")
        if np.any(values < 0.0) or np.any(values > 1.0):
            raise ValueError("All prototype values must be in [0.0, 1.0]")
        if tau <= 0:
            raise ValueError("tau must be positive")
        if eta < 0 or eta_neg < 0:
            raise ValueError("learning rates must be non-negative")
        if eta_neg >= 1.0:
            raise ValueError("eta_neg >= 1.0 is forbidden")
        if decay < 0:
            raise ValueError("decay must be non-negative")
        if penalty_ratio <= 0:
            raise ValueError("penalty_ratio must be positive")
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be in [0, 1]")

        self.prototypes = values.copy()
        self.actions = list(actions)
        self.n_categories, self.n_actions, self.n_prototypes, self.n_factors = values.shape
        self.categories = list(categories) if categories is not None else [
            f"category_{i}" for i in range(self.n_categories)
        ]
        if len(self.categories) != self.n_categories:
            raise ValueError("categories length must match prototypes.shape[0]")
        self.factors = list(factors) if factors is not None else [
            f"factor_{i}" for i in range(self.n_factors)
        ]
        if len(self.factors) != self.n_factors:
            raise ValueError("factors length must match prototypes.shape[3]")

        self.tau = float(tau)
        self.eta = float(eta)
        self.eta_neg = float(eta_neg)
        self.decay = float(decay)
        self.penalty_ratio = float(penalty_ratio)
        self.min_confidence = float(min_confidence)
        self.auto_pause_on_amber = bool(auto_pause_on_amber)
        self.counts = np.zeros((self.n_categories, self.n_actions), dtype=np.int64)
        self.decision_count = 0
        self._verified_count = {i: 0 for i in range(self.n_categories)}
        self._correct_count = {i: 0 for i in range(self.n_categories)}
        self._centroid_drift = {i: 0.0 for i in range(self.n_categories)}
        self._gated_count = 0
        self._applied_count = 0
        self._frozen = False
        self._conservation_status = "GREEN"
        self._paused_by_conservation = False
        self._conservation_sm = ConservationStateMachine(initial_state="CALIBRATING")
        self._conservation_sm.register_handler("*", "AMBER", self._on_conservation_pause)
        self._conservation_sm.register_handler("*", "RED", self._on_conservation_pause)
        self._conservation_sm.register_handler("*", "GREEN", self._on_conservation_resume)

    @property
    def centroids(self) -> np.ndarray:
        """Compatibility view exposing the first prototype in each cell."""
        return self.prototypes[:, :, 0, :]

    def _validate_input(self, f: np.ndarray, category_index: int) -> np.ndarray:
        vector = np.asarray(f, dtype=np.float64)
        if vector.shape != (self.n_factors,):
            raise ValueError(f"f.shape={vector.shape} must be ({self.n_factors},)")
        if not np.all(np.isfinite(vector)):
            raise ValueError("Factor vector contains NaN or Inf values")
        if not 0 <= category_index < self.n_categories:
            raise ValueError(f"category_index {category_index} out of range")
        return vector

    def _distances(self, vector: np.ndarray, category_index: int) -> np.ndarray:
        delta = self.prototypes[category_index] - vector[None, None, :]
        per_prototype = np.sum(delta * delta, axis=2)
        return np.min(per_prototype, axis=1)

    def score(self, f: np.ndarray, category_index: int = 0) -> ScoringResult:
        """Score a factor vector using the closest prototype per action."""
        vector = self._validate_input(f, category_index)
        distances = self._distances(vector, category_index)
        logits = -distances / self.tau
        shifted = logits - np.max(logits)
        probabilities = np.exp(shifted)
        probabilities /= np.sum(probabilities)
        action_index = int(np.argmax(probabilities))
        ordered = np.sort(probabilities)
        gap = float(ordered[-1] - ordered[-2]) if len(ordered) > 1 else float(ordered[-1])
        return ScoringResult(
            action_index=action_index,
            action_name=self.actions[action_index],
            probabilities=probabilities,
            distances=distances,
            confidence=float(np.max(probabilities)),
            entropy=float(compute_entropy(probabilities)),
            confidence_gap=gap,
        )

    def _category_name(self, category_index: int) -> str:
        return self.categories[category_index]

    def _action_name(self, action_index: int) -> str:
        return self.actions[action_index]

    def _record_verification(self, category_index: int, correct: bool, drift: float) -> None:
        self._verified_count[category_index] += 1
        if correct:
            self._correct_count[category_index] += 1
        self._centroid_drift[category_index] = float(drift)

    def update(
        self,
        f: np.ndarray,
        category_index: int,
        action_index: int,
        correct: bool,
        gt_action_index: Optional[int] = None,
        confidence: Optional[float] = None,
    ) -> CentroidUpdate:
        """Apply one verified GLVQ update.

        ``action_index`` is the executed action.  For an override,
        ``gt_action_index`` identifies the action that should have won.
        Correct confirmations attract the winning prototype and repel the
        nearest competing prototype.  Overrides use ``penalty_ratio`` only
        on the repulsion term, preserving a clean positive learning signal.
        """
        vector = self._validate_input(f, category_index)
        if not 0 <= action_index < self.n_actions:
            raise ValueError(f"action_index {action_index} out of range")
        if gt_action_index is not None and not 0 <= gt_action_index < self.n_actions:
            raise ValueError(f"gt_action_index {gt_action_index} out of range")
        self.decision_count += 1

        if self._paused_by_conservation:
            self._gated_count += 1
            self._record_verification(category_index, correct, 0.0)
            return self._result_update(category_index, action_index, 0.0, 0.0, "paused_conservation")
        if confidence is not None and confidence < self.min_confidence:
            self._gated_count += 1
            self._record_verification(category_index, correct, 0.0)
            return self._result_update(category_index, action_index, 0.0, 0.0, "gated_low_confidence")
        if self._frozen:
            self._record_verification(category_index, correct, 0.0)
            return self._result_update(category_index, action_index, 0.0, 0.0, "frozen")

        distances = self._distances(vector, category_index)
        if correct:
            positive_action = action_index
            candidates = [i for i in range(self.n_actions) if i != positive_action]
            negative_action = min(candidates, key=lambda i: distances[i]) if candidates else None
        else:
            positive_action = gt_action_index if gt_action_index is not None else action_index
            if gt_action_index is None:
                candidates = [i for i in range(self.n_actions) if i != action_index]
                positive_action = min(candidates, key=lambda i: distances[i]) if candidates else action_index
            negative_action = action_index
        if negative_action is None:
            self.counts[category_index, action_index] += 1
            self._applied_count += 1
            self._record_verification(category_index, correct, 0.0)
            return self._result_update(category_index, action_index, 0.0, 0.0, "applied")

        positive_proto = int(np.argmin(np.sum((self.prototypes[category_index, positive_action] - vector) ** 2, axis=1)))
        negative_proto = int(np.argmin(np.sum((self.prototypes[category_index, negative_action] - vector) ** 2, axis=1)))
        positive = self.prototypes[category_index, positive_action, positive_proto]
        negative = self.prototypes[category_index, negative_action, negative_proto]
        d_positive = float(np.sum((vector - positive) ** 2))
        d_negative = float(np.sum((vector - negative) ** 2))
        denominator = (d_positive + d_negative) ** 2
        if denominator <= np.finfo(np.float64).eps:
            self.counts[category_index, action_index] += 1
            self._applied_count += 1
            self._record_verification(category_index, correct, 0.0)
            return self._result_update(category_index, action_index, 0.0, 0.0, "applied")

        count = self.counts[category_index, action_index]
        eta_eff = self.eta / (1.0 + self.decay * count)
        repel_eff = self.eta_neg / (1.0 + self.decay * count)
        if not correct:
            # Apply the safety penalty only to the repulsive term.  The
            # attractive correction remains the clean, standard GLVQ signal.
            repel_eff *= self.penalty_ratio
        positive_delta = eta_eff * (d_negative / denominator) * (vector - positive)
        negative_delta = -repel_eff * (d_positive / denominator) * (vector - negative)
        self.prototypes[category_index, positive_action, positive_proto] = np.clip(
            positive + positive_delta, 0.0, 1.0
        )
        self.prototypes[category_index, negative_action, negative_proto] = np.clip(
            negative + negative_delta, 0.0, 1.0
        )
        positive_norm = float(np.linalg.norm(positive_delta))
        negative_norm = float(np.linalg.norm(negative_delta))
        self.counts[category_index, action_index] += 1
        self._applied_count += 1
        self._record_verification(category_index, correct, positive_norm + negative_norm)
        if correct:
            return self._result_update(category_index, action_index, positive_norm, 0.0, "applied")
        return self._result_update(category_index, action_index, negative_norm, positive_norm, "applied")

    def update_preference(
        self,
        f: np.ndarray,
        category_index: int,
        winner_action_index: int,
        loser_action_index: int,
        margin: float = 1.0,
        eta_pref: float = 0.005,
    ) -> Dict[str, Any]:
        """Apply a Bradley-Terry geometry-only preference update.

        This method moves the closest winner prototype toward the factor
        vector and the closest loser prototype away from it. It records no
        decision or verification, so it cannot provide gate evidence.
        """
        vector = self._validate_input(f, category_index)
        if not 0 <= winner_action_index < self.n_actions:
            raise ValueError(f"winner_action_index {winner_action_index} out of range")
        if not 0 <= loser_action_index < self.n_actions:
            raise ValueError(f"loser_action_index {loser_action_index} out of range")
        if winner_action_index == loser_action_index:
            raise ValueError("winner_action_index and loser_action_index must differ")
        if not np.isfinite(margin) or not 0.0 <= margin <= 1.0:
            raise ValueError("margin must be finite and in [0, 1]")
        if not np.isfinite(eta_pref) or eta_pref <= 0.0:
            raise ValueError("eta_pref must be finite and positive")

        if self._frozen:
            return {
                "weight": 0.0, "winner_displacement": 0.0,
                "loser_displacement": 0.0, "sigma_bt": 0.0,
                "delta_d": 0.0, "skipped": True, "skip_reason": "frozen",
            }
        if self._paused_by_conservation:
            return {
                "weight": 0.0, "winner_displacement": 0.0,
                "loser_displacement": 0.0, "sigma_bt": 0.0,
                "delta_d": 0.0, "skipped": True, "skip_reason": "paused",
            }

        winner_distances = np.sum(
            (self.prototypes[category_index, winner_action_index] - vector) ** 2,
            axis=1,
        )
        loser_distances = np.sum(
            (self.prototypes[category_index, loser_action_index] - vector) ** 2,
            axis=1,
        )
        winner_proto = int(np.argmin(winner_distances))
        loser_proto = int(np.argmin(loser_distances))
        winner = self.prototypes[category_index, winner_action_index, winner_proto].copy()
        loser = self.prototypes[category_index, loser_action_index, loser_proto].copy()
        d_winner_sq = float(winner_distances[winner_proto])
        d_loser_sq = float(loser_distances[loser_proto])
        delta_d = d_loser_sq - d_winner_sq
        sigmoid_argument = float(np.clip(delta_d / self.tau, -500.0, 500.0))
        sigma_bt = float(1.0 / (1.0 + np.exp(-sigmoid_argument)))
        weight = float(max(0.0, (1.0 + margin) / 2.0 - sigma_bt))
        if weight == 0.0:
            return {
                "weight": weight, "winner_displacement": 0.0,
                "loser_displacement": 0.0, "sigma_bt": sigma_bt,
                "delta_d": delta_d, "skipped": True,
                "skip_reason": "preference_satisfied",
            }

        scale = float(eta_pref * weight * (2.0 / self.tau))
        winner_updated = np.clip(winner + scale * (vector - winner), 0.0, 1.0)
        loser_updated = np.clip(loser - scale * (vector - loser), 0.0, 1.0)
        self.prototypes[category_index, winner_action_index, winner_proto] = winner_updated
        self.prototypes[category_index, loser_action_index, loser_proto] = loser_updated
        return {
            "weight": weight,
            "winner_displacement": float(np.linalg.norm(winner_updated - winner)),
            "loser_displacement": float(np.linalg.norm(loser_updated - loser)),
            "sigma_bt": sigma_bt,
            "delta_d": delta_d,
            "skipped": False,
            "skip_reason": None,
        }

    def _result_update(
        self, category_index: int, action_index: int, delta: float, gt_delta: float,
        outcome: str,
    ) -> CentroidUpdate:
        return CentroidUpdate(
            centroid_delta_norm=delta,
            category_index=category_index,
            action_index=action_index,
            category_name=self._category_name(category_index),
            action_name=self._action_name(action_index),
            decision_count=self.decision_count,
            gt_delta_norm=gt_delta,
            outcome=outcome,
        )

    def verified_count(self, category_index: int) -> int:
        if not 0 <= category_index < self.n_categories:
            raise ValueError("category_index out of range")
        return self._verified_count[category_index]

    def accuracy(self, category_index: int) -> float:
        verified = self.verified_count(category_index)
        return self._correct_count[category_index] / verified if verified else 0.0

    def centroid_drift(self, category_index: int) -> float:
        if not 0 <= category_index < self.n_categories:
            raise ValueError("category_index out of range")
        return self._centroid_drift[category_index]

    @property
    def update_gate_stats(self) -> Dict[str, float]:
        total = self._gated_count + self._applied_count
        return {"gated": self._gated_count, "applied": self._applied_count,
                "total": total, "gate_rate": self._gated_count / max(total, 1)}

    def gate_status(self, category_index: Optional[int] = None) -> Any:
        """Return readiness status while retaining ProfileScorer's counters."""
        indices = range(self.n_categories) if category_index is None else [category_index]
        result: Dict[Any, Dict[str, Any]] = {}
        for index in indices:
            verified = self.verified_count(index)
            accuracy = self.accuracy(index)
            result[index] = {
                "status": "OPEN" if verified >= self.GATE_MIN_VERIFIED and accuracy >= self.GATE_ACCURACY else "CLOSED",
                "verified": verified, "correct": self._correct_count[index],
                "accuracy": accuracy, "theta_min": self.GATE_ACCURACY,
            }
        return result[category_index] if category_index is not None else result

    def is_gate_open(self, category_index: int) -> bool:
        """Boolean readiness helper for integrations that use Profile-style gates."""
        return self.gate_status(category_index)["status"] == "OPEN"

    def set_conservation_status(self, status: str) -> None:
        if status not in {"GREEN", "AMBER", "RED", "CALIBRATING"}:
            raise ValueError(f"invalid conservation status: {status}")
        self._conservation_status = status
        self._paused_by_conservation = self.auto_pause_on_amber and status in {"AMBER", "RED"}

    @property
    def conservation_status(self) -> str:
        return self._conservation_status

    @property
    def is_paused(self) -> bool:
        return self._paused_by_conservation

    def freeze(self) -> None:
        self._frozen = True

    def unfreeze(self) -> None:
        self._frozen = False

    def _on_conservation_pause(self, old_state: str, new_state: str) -> None:
        if self.auto_pause_on_amber:
            self._paused_by_conservation = True

    def _on_conservation_resume(self, old_state: str, new_state: str) -> None:
        self._paused_by_conservation = False

    def to_config_dict(self) -> Dict[str, Any]:
        """Return a JSON-serialisable, lossless scorer configuration."""
        return {
            "categories": list(self.categories), "actions": list(self.actions),
            "factors": list(self.factors), "n_prototypes": self.n_prototypes,
            "n_factors": self.n_factors,
            "prototypes": self.prototypes.reshape(-1, order="C").tolist(),
            "prototype_shape": list(self.prototypes.shape),
            "tau": self.tau, "eta": self.eta, "eta_neg": self.eta_neg,
            "decay": self.decay, "penalty_ratio": self.penalty_ratio,
            "min_confidence": self.min_confidence,
            "auto_pause_on_amber": self.auto_pause_on_amber,
            "counts": self.counts.reshape(-1, order="C").tolist(),
            "verified_counts": {str(k): v for k, v in self._verified_count.items()},
            "correct_counts": {str(k): v for k, v in self._correct_count.items()},
            "centroid_drift": {str(k): v for k, v in self._centroid_drift.items()},
            "decision_count": self.decision_count,
            "conservation_status": self._conservation_status,
        }

    @classmethod
    def from_config_dict(cls, config_dict: Dict[str, Any]) -> "GLVQScorer":
        shape = tuple(int(x) for x in config_dict["prototype_shape"])
        prototypes = np.asarray(config_dict["prototypes"], dtype=np.float64).reshape(shape, order="C")
        scorer = cls(
            prototypes=prototypes, actions=list(config_dict["actions"]),
            categories=list(config_dict["categories"]), factors=list(config_dict.get("factors", [])) or None,
            n_prototypes=int(config_dict.get("n_prototypes", shape[2])),
            tau=float(config_dict.get("tau", 0.1)), eta=float(config_dict.get("eta", 0.05)),
            eta_neg=float(config_dict.get("eta_neg", 0.05)), decay=float(config_dict.get("decay", 0.001)),
            penalty_ratio=float(config_dict.get("penalty_ratio", 20.0)),
            min_confidence=float(config_dict.get("min_confidence", 0.0)),
            auto_pause_on_amber=bool(config_dict.get("auto_pause_on_amber", False)),
        )
        counts = np.asarray(config_dict.get("counts", scorer.counts.ravel()), dtype=np.int64)
        scorer.counts = counts.reshape((scorer.n_categories, scorer.n_actions), order="C").copy()
        scorer._verified_count = {int(k): int(v) for k, v in config_dict.get("verified_counts", {}).items()}
        scorer._correct_count = {int(k): int(v) for k, v in config_dict.get("correct_counts", {}).items()}
        scorer._centroid_drift = {int(k): float(v) for k, v in config_dict.get("centroid_drift", {}).items()}
        for i in range(scorer.n_categories):
            scorer._verified_count.setdefault(i, 0)
            scorer._correct_count.setdefault(i, 0)
            scorer._centroid_drift.setdefault(i, 0.0)
        scorer.decision_count = int(config_dict.get("decision_count", sum(scorer._verified_count.values())))
        scorer.set_conservation_status(str(config_dict.get("conservation_status", "GREEN")))
        return scorer

    @classmethod
    def init_from_config(cls, config_dict: Dict[str, Any], **kwargs: Any) -> "GLVQScorer":
        """Alias matching ProfileScorer's configuration entry point."""
        if "prototype_shape" in config_dict and "prototypes" in config_dict:
            return cls.from_config_dict(config_dict)
        categories = list(config_dict["categories"])
        actions = list(kwargs.pop("actions", config_dict.get("actions", [])))
        return build_glvq_scorer(categories, actions, config_dict.get("prototypes_by_name"),
                                 n_factors=int(config_dict["n_factors"]), **kwargs)


class HybridScorer:
    """Warm-up wrapper that learns with both scorers and switches by count."""

    def __init__(self, categories: List[str], actions: List[str], profile_scorer: Any,
                 glvq_scorer: GLVQScorer, switchover: int = 100) -> None:
        if switchover < 0:
            raise ValueError("switchover must be non-negative")
        self.categories = list(categories)
        self.actions = list(actions)
        self.profile_scorer = profile_scorer
        self.glvq_scorer = glvq_scorer
        self.switchover = int(switchover)
        self.verified_count_total = 0

    @property
    def active_scorer(self) -> Any:
        return self.profile_scorer if self.verified_count_total < self.switchover else self.glvq_scorer

    def score(self, f: np.ndarray, category_index: int = 0) -> ScoringResult:
        return self.active_scorer.score(f, category_index)

    def update(self, f: np.ndarray, category_index: int, action_index: int, correct: bool,
               gt_action_index: Optional[int] = None, confidence: Optional[float] = None) -> Any:
        active_result = self.active_scorer.update(f, category_index, action_index, correct,
                                                  gt_action_index, confidence)
        other = self.glvq_scorer if self.active_scorer is self.profile_scorer else self.profile_scorer
        other.update(f, category_index, action_index, correct, gt_action_index, confidence)
        self.verified_count_total += 1
        return active_result

    def gate_status(self, category_index: Optional[int] = None) -> Any:
        return self.active_scorer.gate_status(category_index) if hasattr(self.active_scorer, "gate_status") else {
            "status": "OPEN" if self.active_scorer.conservation_status == "GREEN" else "CLOSED"
        }

    def to_config_dict(self) -> Dict[str, Any]:
        profile_config = self.profile_scorer.to_config_dict() if hasattr(self.profile_scorer, "to_config_dict") else None
        if profile_config is None:
            profile_config = {
                "categories": list(getattr(self.profile_scorer, "categories", self.categories)),
                "actions": list(getattr(self.profile_scorer, "actions", self.actions)),
                "centroids": np.asarray(self.profile_scorer.centroids).tolist(),
                "tau": float(getattr(self.profile_scorer, "tau", 0.1)),
            }
        return {"categories": self.categories, "actions": self.actions, "switchover": self.switchover,
                "verified_count_total": self.verified_count_total, "profile_scorer": profile_config,
                "glvq_scorer": self.glvq_scorer.to_config_dict()}


def build_glvq_scorer(
    categories: List[str], actions: List[str], initial_prototypes: Optional[Dict[str, Dict[str, Sequence[Sequence[float]]]]] = None,
    n_factors: Optional[int] = None, n_prototypes: int = 5, penalty_ratio: float = 20.0,
    tau: float = 0.1, eta: float = 0.05, eta_neg: float = 0.05, decay: float = 0.001,
    profile: Optional[Any] = None,
    factors: Optional[List[str]] = None, min_confidence: float = 0.0,
    auto_pause_on_amber: bool = False,
) -> GLVQScorer:
    """Construct a GLVQ scorer from named prototypes or a neutral prior."""
    if n_prototypes <= 0:
        raise ValueError("n_prototypes must be positive")
    inferred = len(factors) if factors is not None else n_factors
    if inferred is None or inferred <= 0:
        raise ValueError("provide n_factors or factors")
    if profile is not None:
        tau = float(getattr(profile, "temperature", tau))
        extensions = getattr(profile, "extensions", {})
        eta = float(extensions.get("eta", eta))
        eta_neg = float(extensions.get("eta_neg", eta_neg))
        decay = float(extensions.get("count_decay", decay))
    tensor = np.full((len(categories), len(actions), n_prototypes, inferred), 0.5, dtype=np.float64)
    if initial_prototypes is not None:
        for c, category in enumerate(categories):
            for a, action in enumerate(actions):
                values = initial_prototypes.get(category, {}).get(action)
                if values is None:
                    continue
                arr = np.asarray(values, dtype=np.float64)
                if arr.shape != (n_prototypes, inferred):
                    raise ValueError(f"{category}/{action} prototypes must have shape {(n_prototypes, inferred)}")
                tensor[c, a] = arr
    return GLVQScorer(tensor, actions, categories=categories, n_prototypes=n_prototypes,
                      tau=tau, eta=eta, eta_neg=eta_neg, decay=decay,
                      penalty_ratio=penalty_ratio, factors=factors,
                      min_confidence=min_confidence, auto_pause_on_amber=auto_pause_on_amber)


def build_hybrid_scorer(categories: List[str], actions: List[str], profile_scorer: Any,
                        glvq_scorer: GLVQScorer, switchover: int = 100) -> HybridScorer:
    return HybridScorer(categories, actions, profile_scorer, glvq_scorer, switchover)


__all__ = ["GLVQScorer", "HybridScorer", "build_glvq_scorer", "build_hybrid_scorer"]
