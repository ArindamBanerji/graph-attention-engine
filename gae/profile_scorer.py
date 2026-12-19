"""
GAE ProfileScorer — centroid-proximity scoring for v5.0.

Replaces ScoringMatrix (deprecated, TD-029). Architecture settled by 14
experiments. Key validated numbers:
  - L2 kernel: 97.89% oracle accuracy (EXP-C1), 98.2% with learning (EXP-B1)
  - τ=0.1: ECE=0.036 (V3B). τ=0.25 was wrong (ECE=0.19).
  - Centroid clipping [0,1]: required (V2: escape at dec 6-12 without it)
  - Global Mahalanobis: harmful on multi-category data (FX-1-CORRECTED)
  - DOT product: 61% on [0,1] factors (EXP-C1)

Reference: docs/gae_design_v10_7.md §9; blog Eq. 4-final, 4b-final.
"""

from __future__ import annotations

import warnings
import pickle
from pathlib import Path

import numpy as np
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from gae.calibration import CalibrationProfile

from gae.dk_estimator import CoordinateDescentEstimator, DKEstimator
from gae.convergence import ConservationStateMachine
from gae.primitives import compute_entropy
from gae.shrinkage import FixedAlpha, ShrinkageSchedule, compute_effective_weights
from gae.state.protocol import StateBackend, VersionConflictError
from gae.two_phase import (
    CategoryState,
    DecisionCountPolicy,
    MEAN_CONVERGENCE,
    PhasePolicy,
    VARIANCE_LEARNING,
)

# V-STABILITY F=8.14 — η change-rate cap (UNCONDITIONAL).
# No single η × gradient step may move any centroid coordinate by more than
# ±MAX_ETA_DELTA, regardless of η value or gradient magnitude.
MAX_ETA_DELTA: float = 0.005


@dataclass
class CentroidUpdate:
    """
    Return value from ProfileScorer.update().

    Captures the magnitude of centroid movement for a single learning step.
    Used for visualization, AGE persistence, and drift monitoring.

    Reference: docs/gae_design_v10_6.md §9.5; IKS pipeline.
    """

    centroid_delta_norm: float   # ‖η*(f - μ[c,a,:])‖₂ before in-place update (predicted push)
    category_index: int          # c — the alert category updated
    action_index: int            # a — the verified action updated
    category_name: str           # human-readable, for logging
    action_name: str             # human-readable, for logging
    decision_count: int          # total decisions in this ProfileScorer instance
    gt_delta_norm: float = 0.0   # ‖η*(f - μ[c,gt,:])‖₂ for gt pull (0.0 if correct=True or no gt)
    outcome: str = 'applied'     # 'applied', 'gated_low_confidence', or 'frozen'


@dataclass
class LearningStrategy:
    """Configuration for two-phase learning."""

    phase_policy: PhasePolicy
    dk_estimator: DKEstimator
    shrinkage_schedule: ShrinkageSchedule


class KernelType(Enum):
    """
    Distance kernel for profile scoring.

    Validated by EXP-E1 (kernel generalization experiment):
      L2:          97.9% on [0,1] factors — DEFAULT
      MAHALANOBIS: 97.7% on [0,1], 92.9% on mixed-scale
                   WARNING: per-category covariance REQUIRED
                   Global covariance: ECE degrades 10.8x (FX-1-CORRECTED)
      COSINE:      96.4% on [0,1], 61.2% on mixed-scale
      DOT:         61.0% on [0,1] — WARNING emitted at init

    Reference: docs/gae_design_v10_6.md §9.1; EXP-E1.
    """

    L2 = "l2"
    DIAGONAL = "diagonal"
    MAHALANOBIS = "mahalanobis"
    COSINE = "cosine"
    DOT = "dot"


@dataclass
class ScoringResult:
    """
    Result of ProfileScorer.score().

    Reference: docs/gae_design_v10_6.md §9.2; blog Eq. 4-final.

    Attributes
    ----------
    action_index : int
        Index of recommended action (argmax of probabilities).
    action_name : str
        Name of recommended action.
    probabilities : np.ndarray, shape (n_actions,)
        Softmax distribution over all actions. Sums to 1.0.
    distances : np.ndarray, shape (n_actions,)
        Raw L2/kernel distances. Lower = more similar for L2.
    confidence : float
        Probability of recommended action (max of probabilities).
    entropy : float
        Shannon entropy of probabilities in nats. 0.0 default.
    confidence_gap : float
        top_p - second_p. 0.0 if n_actions < 2. 0.0 default.
    """

    action_index: int
    action_name: str
    probabilities: np.ndarray   # shape (n_actions,)
    distances: np.ndarray       # shape (n_actions,)
    confidence: float
    entropy: float = 0.0
    confidence_gap: float = 0.0


class ProfileScorer:
    """
    Profile-based scoring using centroid proximity.

    Implements Eq. 4-final (validated):
      P(a|f,c) = softmax( -‖f - μ[c,a,:]‖² / τ )

    And Eq. 4b-final (centroid pull/push learning):
      On correct:   μ[c,a,:] += η     * (f - μ[c,a,:])   [pull toward f]
      On incorrect: μ[c,b,:] -= η_neg * (f - μ[c,b,:])   [push away, all b]
      All updates clip to [0.0, 1.0] — V2 requirement.

    Profile centroids μ[c, a, :] represent:
      "What action a looks like for category c"
      Shape: (n_categories, n_actions, n_factors)

    Experimental validation:
      EXP-C1: 97.89% zero-learning accuracy (centroidal synthetic)
      EXP-B1: 98.2% with online learning
      V3B:    ECE=0.036 at τ=0.1
      V2:     Clipping prevents centroid escape under adversarial updates

    Reference: docs/gae_design_v10_6.md §9; blog Eq. 4-final, 4b-final.
    """

    def __init__(
        self,
        mu: np.ndarray,
        actions: List[str],
        kernel: KernelType = KernelType.L2,
        profile: Optional["CalibrationProfile"] = None,
        categories: Optional[List[str]] = None,
        min_confidence: float = 0.0,
        eta_override: Optional[float] = None,
        factor_mask: Optional[np.ndarray] = None,
        scoring_kernel=None,
        auto_pause_on_amber: bool = False,
        *,
        learning_strategy: Optional[LearningStrategy] = None,
        backend: Optional[StateBackend] = None,
        scorer_id: str = "default",
        factors: Optional[List[str]] = None,
        load_backend: bool = True,
    ) -> None:
        """
        Args:
          mu:             Initial profile centroids, shape (n_categories, n_actions, n_factors).
                          Values should be in [0.0, 1.0]. Copied — caller's array not mutated.
          actions:        Ordered action names. len(actions) == mu.shape[1].
          kernel:         Distance kernel. L2 is validated default.
          profile:        CalibrationProfile for hyperparameters. If None, uses validated
                          defaults: τ=0.1, η=0.05, η_neg=0.05, decay=0.001.
          min_confidence: Minimum system confidence for centroid update. If the system's
                          confidence in its original decision was below this threshold,
                          the update is skipped (gated). Prevents noisy corrections from
                          low-confidence decisions degrading centroids.

                          Default: 0.0 (all updates fire — backward compatible).
                          Recommended production value: 0.30–0.50.

                          Source: Block 5B Proxy persona testing. 9 LLM-judge personas
                          showed 13–27pp accuracy degradation over 60 days without gate.
          scoring_kernel: ScoringKernel instance (L2Kernel, DiagonalKernel, …).
                          If None, defaults to L2Kernel (identical v5.5 behavior).
                          Only active when the KernelType is L2 (the validated path).
                          COSINE/DOT/MAHALANOBIS still use _compute_distances().

                          v6.0: L2Kernel (default) + DiagonalKernel.
                          v7.0 research (not committed): ShrinkageKernel (auto from CovarianceEstimator).
                          Source: v6.0 kernel roadmap.
          factor_mask:    np.ndarray of shape (n_factors,) with 1.0 (include) and 0.0
                          (exclude). If None, all factors are active (backward compatible).
                          When set, score() uses only unmasked dimensions for distance,
                          and update() only modifies unmasked centroid dimensions.

                          v6.0: binary mask. v6.5: continuous W weighting (Adjustment A).
                          Source: Three-judge consensus.
          eta_override:   Learning rate for analyst overrides (correct=False path).
                          If None, uses eta_neg for push and eta for GT pull (backward
                          compatible — same as before). When set, both the push-away and
                          GT-pull operations use eta_override, applying an attenuated
                          rate that reflects the lower signal quality of overrides.

                          Recommended production value: 0.01 (Q5 validated).
                          Source: Q5 sweep (9 personas × 6 η values). +2–6pp improvement
                          for high-quality teams, zero regression for low-quality teams.
          auto_pause_on_amber: If True, centroid updates are blocked whenever the
                          conservation monitor reports AMBER or RED status. Learning
                          resumes automatically when status returns to GREEN.
                          Default: False (backward compatible).
                          Call set_conservation_status() to update.
                          Source: G6a three-judge consensus (v6.0 blunt freeze).

        Reference: docs/gae_design_v10_6.md §9.3; V3B (τ), V2 (clipping).
        """
        if isinstance(kernel, LearningStrategy):
            raise TypeError(
                "learning_strategy must be passed by keyword after "
                "auto_pause_on_amber"
            )
        assert mu.ndim == 3, (
            f"mu must be shape (n_cat, n_act, n_fac), got {mu.shape}"
        )
        assert mu.shape[1] == len(actions), (
            f"mu.shape[1]={mu.shape[1]} must equal len(actions)={len(actions)}"
        )

        self.mu = mu.copy().astype(np.float64)
        self.actions = list(actions)
        self.categories: Optional[List[str]] = list(categories) if categories is not None else None
        self.kernel = kernel
        self.n_categories: int = mu.shape[0]
        self.n_actions: int = mu.shape[1]
        self.n_factors: int = mu.shape[2]
        self.factors = list(factors) if factors is not None else [
            f"factor_{i}" for i in range(self.n_factors)
        ]
        if len(self.factors) != self.n_factors or len(set(self.factors)) != self.n_factors:
            raise ValueError("factors must contain one unique name per factor")
        self._backend_versions: Dict[str, str] = {}
        if backend is not None:
            if not isinstance(scorer_id, str) or not scorer_id.strip():
                raise ValueError("scorer_id must be a non-empty string when backend is set")
            backend_categories = [
                self._category_name(category_index)
                for category_index in range(self.n_categories)
            ]
            if any(not category.strip() for category in backend_categories):
                raise ValueError("backend category names must be non-empty")
            if len(set(backend_categories)) != len(backend_categories):
                raise ValueError("backend category names must be unique")
        self._backend = backend
        self._scorer_id = scorer_id
        self.decision_count: int = 0
        # Per-category verified-outcome observability. These counters are
        # independent of per-(category, action) learning-rate counts, so
        # monitoring can report quality without changing Eq. 4b learning.
        self._verified_count: Dict[int, int] = {
            category_index: 0 for category_index in range(self.n_categories)
        }
        self._correct_count: Dict[int, int] = {
            category_index: 0 for category_index in range(self.n_categories)
        }
        self._centroid_drift: Dict[int, float] = {
            category_index: 0.0 for category_index in range(self.n_categories)
        }

        # Hyperparameters — from CalibrationProfile or validated defaults
        if profile is not None:
            self.tau     = float(profile.temperature)
            self.eta     = float(profile.extensions.get("eta", 0.05))
            self.eta_neg = float(profile.extensions.get("eta_neg", 0.05))
            self.decay   = float(profile.extensions.get("count_decay", 0.001))
        else:
            self.tau     = 0.1    # V3B validated: ECE=0.036
            self.eta     = 0.05
            self.eta_neg = 0.05
            self.decay   = 0.001

        # INV-4: eta_neg >= 1.0 destroys calibration (ECE=0.49). Hard guard.
        if self.eta_neg >= 1.0:
            raise ValueError(
                f"eta_neg={self.eta_neg} is forbidden. "
                f"eta_neg >= 1.0 destroys calibration (ECE=0.49). "
                f"Canonical value is 0.05."
            )
        if self.eta < 0:
            raise ValueError(
                f"eta must be non-negative, got {self.eta}")
        if self.eta_neg < 0:
            raise ValueError(
                f"eta_neg must be non-negative, got {self.eta_neg}")
        if eta_override is not None and eta_override < 0:
            raise ValueError(
                f"eta_override must be non-negative, "
                f"got {eta_override}")

        self.min_confidence: float = min_confidence
        self.eta_override: Optional[float] = eta_override  # None = use eta/eta_neg

        # v6.0 pluggable scoring kernel (L2 path only; COSINE/DOT/MAH use _compute_distances)
        from gae.kernels import L2Kernel as _L2Kernel
        self.scoring_kernel = scoring_kernel if scoring_kernel is not None else _L2Kernel()

        # Factor quarantine mask (v6.0 binary; None = all active)
        if factor_mask is not None:
            factor_mask_array = np.asarray(factor_mask, dtype=np.float64)
            assert factor_mask_array.shape == (self.n_factors,), (
                f"factor_mask.shape={factor_mask_array.shape} must be ({self.n_factors},)"
            )
            self.factor_mask: Optional[np.ndarray] = factor_mask_array
        else:
            self.factor_mask = None

        # AMBER auto-pause (G6a three-judge consensus — v6.0 blunt freeze)
        self.auto_pause_on_amber: bool = auto_pause_on_amber
        self._conservation_status: str = 'GREEN'
        self._paused_by_conservation: bool = False
        self._conservation_sm = ConservationStateMachine(initial_state="CALIBRATING")
        self._conservation_sm.register_handler("*", "AMBER", self._on_conservation_pause)
        self._conservation_sm.register_handler("*", "RED", self._on_conservation_pause)
        self._conservation_sm.register_handler("*", "GREEN", self._on_conservation_resume)

        self._learning_strategy = learning_strategy
        self._category_states: Optional[List[CategoryState]]
        self._dk_weights: Optional[np.ndarray]
        self._decision_buffer: Optional[List[tuple[np.ndarray, int, int, bool]]]
        if learning_strategy is not None:
            C = self.centroids.shape[0]
            self._category_states = [CategoryState() for _ in range(C)]
            self._dk_weights = None
            self._decision_buffer = []
        else:
            self._category_states = None
            self._dk_weights = None
            self._decision_buffer = None

        # Gate statistics (Block 5B Proxy — min_confidence gate)
        self._gated_count: int = 0
        self._applied_count: int = 0

        # Per-(category, action) observation counts for learning rate decay
        self.counts = np.zeros((self.n_categories, self.n_actions), dtype=np.int64)
        self._frozen: bool = False
        self._eta_override_warned: bool = False
        self._cov_inv: Optional[np.ndarray] = None
        assert self.counts.shape == (self.n_categories, self.n_actions), (
            f"counts shape {self.counts.shape} != ({self.n_categories}, {self.n_actions})"
        )

        # Kernel-specific setup and warnings
        if kernel == KernelType.DOT:
            warnings.warn(
                "KernelType.DOT is magnitude-confounded on non-normalized [0,1] data. "
                "EXP-C1: 61.0% (DOT) vs 97.89% (L2) on identical data. "
                "Use KernelType.L2 or normalize factor vectors first.",
                UserWarning,
                stacklevel=2,
            )

        if kernel == KernelType.MAHALANOBIS:
            warnings.warn(
                "KernelType.MAHALANOBIS requires per-category covariance matrices. "
                "Global covariance degrades ECE 10.8x on multi-category data "
                "(FX-1-CORRECTED: ECE 0.0255 L2 vs 0.2750 global Mahalanobis). "
                "Provide per_category_cov via set_covariance() or use KernelType.L2.",
                UserWarning,
                stacklevel=2,
            )
            # Per-category covariance inverses — None until set_covariance() called

        if backend is not None and load_backend:
            self.load()

    @classmethod
    def for_soc(cls, mu, actions=None, **kwargs):
        """[DEPRECATED] Factory: ProfileScorer with SOC defaults.

        This method will move to consumer code in a future release.
        New domains should use the constructor directly or
        build_profile_scorer().

        Sets eta_override=0.01 (P0 fix), auto_pause_on_amber=True,
        and SOC canonical actions if not provided.

        Usage:
            scorer = ProfileScorer.for_soc(mu=centroids)
        """
        import warnings
        warnings.warn(
            "ProfileScorer.for_soc() is deprecated and will move to consumer "
            "code in a future release. Use the constructor directly.",
            DeprecationWarning,
            stacklevel=2,
        )
        if actions is None:
            actions = ["escalate", "investigate", "suppress", "monitor"]
        return cls(
            mu=mu,
            actions=actions,
            eta_override=kwargs.pop('eta_override', 0.01),
            auto_pause_on_amber=kwargs.pop('auto_pause_on_amber', True),
            **kwargs,
        )

    @classmethod
    def for_soc_twophase(
        cls,
        mu,
        actions=None,
        phase_policy: Optional[PhasePolicy] = None,
        dk_estimator: Optional[DKEstimator] = None,
        shrinkage_schedule: Optional[ShrinkageSchedule] = None,
        **kwargs,
    ):
        """Factory: ProfileScorer with two-phase learning defaults."""
        if actions is None:
            actions = ["escalate", "investigate", "suppress", "monitor"]
        strategy = LearningStrategy(
            phase_policy=phase_policy if phase_policy is not None else DecisionCountPolicy(n=200),
            dk_estimator=dk_estimator if dk_estimator is not None else CoordinateDescentEstimator(),
            shrinkage_schedule=(
                shrinkage_schedule
                if shrinkage_schedule is not None
                else FixedAlpha(0.5)
            ),
        )
        return cls(
            mu=mu,
            actions=actions,
            eta_override=kwargs.pop('eta_override', 0.01),
            auto_pause_on_amber=kwargs.pop('auto_pause_on_amber', True),
            learning_strategy=strategy,
            **kwargs,
        )

    # ------------------------------------------------------------------ #
    # Scoring                                                             #
    # ------------------------------------------------------------------ #

    def score(self, f: np.ndarray, category_index: int) -> ScoringResult:
        """
        Score factor vector f for category c. Returns action recommendation.

        Implements Eq. 4-final:
          P(a|f,c) = softmax( -dist(f, μ[c,a,:]) / τ )

        Args:
          f:              Factor vector, shape (n_factors,). Values in [0,1].
          category_index: Category index c ∈ [0, n_categories).

        Returns:
          ScoringResult with recommended action and full probability distribution.

        Reference: docs/gae_design_v10_6.md §9.4; blog Eq. 4-final.
        """
        assert 0 <= category_index < self.n_categories, (
            f"category_index {category_index} out of range [0, {self.n_categories})"
        )
        f = np.asarray(f, dtype=np.float64)
        assert f.shape == (self.n_factors,), (
            f"f.shape={f.shape} must be ({self.n_factors},)"
        )
        if not np.all(np.isfinite(f)):
            raise ValueError("Factor vector contains NaN or Inf values")
        if self.tau <= 0:
            raise ValueError(
                f"Temperature tau must be positive, got {self.tau}"
            )

        mu_c = self.mu[category_index]  # shape (n_actions, n_factors)
        assert mu_c.shape == (self.n_actions, self.n_factors), (
            f"mu_c.shape={mu_c.shape} != ({self.n_actions}, {self.n_factors})"
        )
        if not np.all(np.isfinite(mu_c)):
            raise ValueError(
                f"Centroids for category {category_index} "
                f"contain NaN or Inf values")

        # Factor quarantine mask: zero out excluded dimensions in both f and mu_c
        # so masked dimensions contribute 0 to distance regardless of their values.
        f_work = f
        mu_c_work = mu_c
        if self.factor_mask is not None:
            f_work = f_work * self.factor_mask             # (n_factors,)
            mu_c_work = mu_c_work * self.factor_mask       # (n_actions, n_factors) broadcast

        # v6.0 kernel dispatch: scoring_kernel active on L2 and DIAGONAL paths.
        # COSINE/DOT/MAHALANOBIS still go through _compute_distances.
        phase2_override = False
        if (self._learning_strategy is not None
                and self._category_states is not None
                and self._category_states[category_index].phase == VARIANCE_LEARNING
                and self._dk_weights is not None):
            alpha = self._learning_strategy.shrinkage_schedule.compute_alpha(
                self._category_states[category_index]
            )
            w_tilde = compute_effective_weights(
                self._dk_weights[category_index], alpha
            )
            from gae.kernels import DiagonalKernel
            _phase2_kernel = DiagonalKernel.from_effective(w_tilde)
            phase2_mu = self.centroids[category_index]
            if self.factor_mask is not None:
                phase2_mu = phase2_mu * self.factor_mask
            distances = _phase2_kernel.compute_distance(
                f_work, phase2_mu
            )
            phase2_override = True

        if not phase2_override:
            if self.kernel in (KernelType.L2, KernelType.DIAGONAL):
                distances = self.scoring_kernel.compute_distance(f_work, mu_c_work)
            else:
                distances = self._compute_distances(f_work, mu_c_work, category_index)
        assert distances.shape == (self.n_actions,), (
            f"distances.shape={distances.shape} != ({self.n_actions},)"
        )

        # Eq. 4-final: softmax over negative distances scaled by τ
        logits = -distances / self.tau
        logits -= logits.max()   # numerical stability
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum()
        assert probs.shape == (self.n_actions,), (
            f"probs.shape={probs.shape} != ({self.n_actions},)"
        )

        action_idx = int(np.argmax(probs))
        entropy_val = compute_entropy(probs)
        if len(probs) >= 2:
            sorted_p = np.sort(probs)[::-1]
            gap_val = float(sorted_p[0] - sorted_p[1])
        else:
            gap_val = 0.0
        return ScoringResult(
            action_index=action_idx,
            action_name=self.actions[action_idx],
            probabilities=probs,
            distances=distances,
            confidence=float(probs[action_idx]),
            entropy=entropy_val,
            confidence_gap=gap_val,
        )

    def _compute_distances(
        self,
        f: np.ndarray,
        mu_c: np.ndarray,
        category_index: int,
    ) -> np.ndarray:
        """
        Compute distances between f and each action centroid in category c.

        Returns shape (n_actions,). Lower = more similar (for L2/Mahalanobis).

        Reference: docs/gae_design_v10_6.md §9.1; EXP-E1 (kernel comparison).
        """
        if self.kernel == KernelType.L2:
            diff = f - mu_c                          # (n_actions, n_factors)
            assert diff.shape == (self.n_actions, self.n_factors), (
                f"diff.shape={diff.shape} != ({self.n_actions}, {self.n_factors})"
            )
            return np.sum(diff ** 2, axis=1)         # squared L2, (n_actions,)

        elif self.kernel == KernelType.COSINE:
            # Cosine distance: 1 - cosine_similarity
            f_norm   = np.linalg.norm(f)
            mu_norms = np.linalg.norm(mu_c, axis=1)  # (n_actions,)
            denom    = (f_norm * mu_norms) + 1e-10
            sims     = (mu_c @ f) / denom             # (n_actions,)
            return 1.0 - sims

        elif self.kernel == KernelType.DOT:
            # Dot product: negate so that higher dot = lower "distance"
            return -(mu_c @ f)                        # (n_actions,)

        elif self.kernel == KernelType.MAHALANOBIS:
            if self._cov_inv is None:
                # Fall back to L2 with warning if covariance not set
                warnings.warn(
                    "Mahalanobis kernel: no covariance set for category "
                    f"{category_index}. Falling back to L2.",
                    UserWarning,
                    stacklevel=3,
                )
                diff = f - mu_c
                return np.sum(diff ** 2, axis=1)
            # Per-category Mahalanobis: (f-μ)^T Σ^-1 (f-μ) per action
            cov_inv_c = self._cov_inv[category_index]  # (n_actions, n_fac, n_fac)
            assert cov_inv_c.shape == (self.n_actions, self.n_factors, self.n_factors), (
                f"cov_inv_c.shape={cov_inv_c.shape} != "
                f"({self.n_actions}, {self.n_factors}, {self.n_factors})"
            )
            diff = f - mu_c                            # (n_actions, n_factors)
            distances = np.array([
                diff[a] @ cov_inv_c[a] @ diff[a]
                for a in range(self.n_actions)
            ])
            assert distances.shape == (self.n_actions,), (
                f"distances.shape={distances.shape} != ({self.n_actions},)"
            )
            return distances

        else:
            raise ValueError(f"Unknown kernel: {self.kernel}")

    # ------------------------------------------------------------------ #
    # Name lookup helpers                                                 #
    # ------------------------------------------------------------------ #

    def _category_name(self, c: int) -> str:
        """Return human-readable category name for index c."""
        if self.categories is not None and c < len(self.categories):
            return self.categories[c]
        return f"cat_{c}"

    def _action_name(self, a: int) -> str:
        """Return human-readable action name for index a."""
        if a < len(self.actions):
            return self.actions[a]
        return f"action_{a}"

    def freeze(self) -> None:
        """
        Freeze all centroid learning. Subsequent update() calls return a
        CentroidUpdate with centroid_delta_norm=0.0 and do not mutate mu.

        Reference: docs/gae_design_v10_6.md §9.5.
        """
        self._frozen = True

    def unfreeze(self) -> None:
        """Re-enable centroid learning after a freeze() call."""
        self._frozen = False

    def set_kernel(self, kernel) -> None:
        """
        Replace the active scoring kernel.

        Safe to call at any time, including during a frozen window. Only
        affects the scoring_kernel used on the L2 path (KernelType.L2).
        The centroid tensor μ is never modified.

        Parameters
        ----------
        kernel : ScoringKernel
            New kernel instance (L2Kernel, DiagonalKernel, …).

        Reference: docs/gae_design_v10_6.md §9; V-CGA-FROZEN gap closure.
        """
        self.scoring_kernel = kernel

    def kernel_weight_refresh(self, covariance_estimator) -> bool:
        """
        Refresh DiagonalKernel weights from accumulated CovarianceEstimator data.

        Safe to call during a frozen window (learning_enabled=False / _frozen=True).
        The centroid tensor μ is never modified — only the scoring kernel's weights
        are updated. This closes the gap identified in V-CGA-FROZEN: sigma reduction
        from graph enrichment now flows into the kernel geometry even during frozen
        periods.

        Parameters
        ----------
        covariance_estimator : CovarianceEstimator
            Estimator with accumulated factor observations.

        Returns
        -------
        bool — True if weights were updated, False if:
            - current scoring_kernel is not a DiagonalKernel (L2 has no weights), or
            - covariance_estimator has fewer than MIN_SAMPLES_FOR_SIGMA observations.

        Reference: V-CGA-FROZEN gap closure; docs/gae_design_v10_6.md §9.
        """
        from gae.kernels import DiagonalKernel as _DiagonalKernel
        if not isinstance(self.scoring_kernel, _DiagonalKernel):
            return False

        sigma = covariance_estimator.get_per_factor_sigma()
        if sigma is None:
            return False

        updated_kernel = self.scoring_kernel.refresh_weights(sigma)
        self.set_kernel(updated_kernel)
        return True

    @property
    def centroids(self) -> np.ndarray:
        """
        Profile centroid tensor, shape (n_categories, n_actions, n_factors).

        Alias for self.mu — use for read access and diagnostics.
        """
        return self.mu

    @centroids.setter
    def centroids(self, value: np.ndarray) -> None:
        """
        Set centroid tensor. Validates shape matches current mu.

        This is the public write API for centroids. Internal code
        uses self.mu directly. Consumer code should use
        scorer.centroids = new_value.
        """
        value = np.array(value, dtype=np.float64, copy=True)
        if not np.all(np.isfinite(value)):
            raise ValueError("centroids contain NaN or Inf values")
        if value.shape != self.mu.shape:
            raise ValueError(
                f"centroids shape {value.shape} != expected {self.mu.shape}"
            )
        self.mu = value

    @property
    def update_gate_stats(self) -> Dict:
        """
        Gate statistics for the min_confidence filter.

        Returns counts of applied vs gated updates and the overall gate rate.
        Source: Block 5B Proxy persona testing (min_confidence gate).

        Returns
        -------
        dict with keys: gated, applied, total, gate_rate
        """
        total = self._gated_count + self._applied_count
        return {
            'gated': self._gated_count,
            'applied': self._applied_count,
            'total': total,
            'gate_rate': self._gated_count / max(total, 1),
        }

    def _on_conservation_pause(self, old_state: str, new_state: str) -> None:
        """Pause centroid learning after AMBER/RED conservation transitions."""
        if self.auto_pause_on_amber:
            self._paused_by_conservation = True

    def _on_conservation_resume(self, old_state: str, new_state: str) -> None:
        """Resume centroid learning after GREEN conservation recovery."""
        self._paused_by_conservation = False

    def set_conservation_status(self, status: str) -> None:
        """
        Update conservation monitor status and adjust learning pause state.

        Called by the ConservationMonitor when the signal crosses a threshold.
        Only has effect when auto_pause_on_amber=True.

        Parameters
        ----------
        status : str
            One of 'GREEN', 'AMBER', 'RED', 'CALIBRATING'.
            AMBER/RED → freeze learning. GREEN → resume learning.

        Reference: G6a three-judge consensus; docs/gae_design_v10_6.md §9.6.
        """
        transitioned = self._conservation_sm.transition(status)
        if not transitioned:
            return
        self._conservation_status = status
        if status in ('AMBER', 'RED'):
            self._on_conservation_pause(self._conservation_sm.state, status)
        elif status == 'GREEN':
            self._on_conservation_resume(self._conservation_sm.state, status)

    @property
    def conservation_status(self) -> str:
        """Current conservation monitor status string ('GREEN', 'AMBER', 'RED', …)."""
        return self._conservation_status

    def _record_verification(
        self, category_index: int, correct: bool, centroid_drift: float
    ) -> None:
        """Record one verified outcome for observability metrics (Eq. 4b)."""
        if not 0 <= category_index < self.n_categories:
            return
        self._verified_count[category_index] += 1
        if correct:
            self._correct_count[category_index] += 1
        self._centroid_drift[category_index] = float(centroid_drift)

    def verified_count(self, category_index: int) -> int:
        """Return verified outcomes for one category (Eq. 4b observability)."""
        if not 0 <= category_index < self.n_categories:
            raise ValueError(f"category_index {category_index} out of range")
        return self._verified_count[category_index]

    def accuracy(self, category_index: int) -> float:
        """Return verified-outcome accuracy for one category (Eq. 4b observability)."""
        verified = self.verified_count(category_index)
        if verified == 0:
            return 0.0
        return self._correct_count[category_index] / verified

    def centroid_drift(self, category_index: int) -> float:
        """Return the latest centroid-update magnitude for one category (Eq. 4b)."""
        if not 0 <= category_index < self.n_categories:
            raise ValueError(f"category_index {category_index} out of range")
        return self._centroid_drift[category_index]

    def _extract_category_state(self, category_index: int) -> Dict:
        """Return the complete durable learning state for one category."""
        state: Dict = {
            "_schema": {
                "actions": list(self.actions),
                "factors": list(self.factors),
                "categories": [
                    self._category_name(i) for i in range(self.n_categories)
                ],
            },
            "centroids": self.mu[category_index].tolist(),
            "counts": self.counts[category_index].tolist(),
            "verified_count": self._verified_count[category_index],
            "correct_count": self._correct_count[category_index],
            "centroid_drift": self._centroid_drift[category_index],
        }
        if self._category_states is not None:
            category_state = self._category_states[category_index]
            state["category_state"] = {
                "phase": category_state.phase,
                "n_decisions": category_state.n_decisions,
                "freeze_point": category_state.freeze_point,
            }
        if self._dk_weights is not None:
            state["dk_weights"] = self._dk_weights[category_index].tolist()
        covariance = self._cov_inv
        if covariance is not None:
            state["cov_inv"] = covariance[category_index].tolist()
        return state

    def _apply_category_state(self, category_index: int, state: Dict) -> None:
        """Restore one durable backend category slice after validating shapes."""
        schema = state.get("_schema")
        if schema is not None:
            for key, current, label in (
                ("actions", self.actions, "Action"),
                ("factors", self.factors, "Factor"),
            ):
                if schema.get(key) != list(current):
                    raise ValueError(
                        f"{label} axis mismatch for category {category_index}: "
                        f"stored={schema.get(key)}, current={list(current)}"
                    )
        if "centroids" in state:
            centroids = np.asarray(state["centroids"], dtype=np.float64)
            expected_centroids = (self.n_actions, self.n_factors)
            if centroids.shape != expected_centroids:
                raise ValueError(
                    f"backend centroid shape {centroids.shape} != {expected_centroids}"
                )
            if not np.all(np.isfinite(centroids)):
                raise ValueError("backend centroids contain NaN or Inf values")
            self.mu[category_index] = centroids
        if "counts" in state:
            counts = np.asarray(state["counts"], dtype=np.int64)
            if counts.shape != (self.n_actions,):
                raise ValueError(
                    f"backend counts shape {counts.shape} != {(self.n_actions,)}"
                )
            self.counts[category_index] = counts
        if "verified_count" in state:
            self._verified_count[category_index] = int(state["verified_count"])
        if "correct_count" in state:
            self._correct_count[category_index] = int(state["correct_count"])
        if "centroid_drift" in state:
            self._centroid_drift[category_index] = float(state["centroid_drift"])

        if self._category_states is not None and "category_state" in state:
            persisted = state["category_state"]
            if not isinstance(persisted, dict):
                raise ValueError("backend category_state must be a dictionary")
            category_state = self._category_states[category_index]
            category_state.phase = str(persisted.get("phase", category_state.phase))
            category_state.n_decisions = int(
                persisted.get("n_decisions", category_state.n_decisions)
            )
            freeze_point = persisted.get("freeze_point", category_state.freeze_point)
            category_state.freeze_point = None if freeze_point is None else int(freeze_point)

        if "dk_weights" in state:
            weights = np.asarray(state["dk_weights"], dtype=np.float64)
            if weights.shape != (self.n_factors,):
                raise ValueError(
                    f"backend dk_weights shape {weights.shape} != {(self.n_factors,)}"
                )
            if self._dk_weights is None:
                self._dk_weights = np.ones(
                    (self.n_categories, self.n_factors), dtype=np.float64
                )
            assert self._dk_weights is not None
            self._dk_weights[category_index] = weights

        if "cov_inv" in state:
            category_covariance = np.asarray(state["cov_inv"], dtype=np.float64)
            expected_covariance = (self.n_actions, self.n_factors, self.n_factors)
            if category_covariance.shape != expected_covariance:
                raise ValueError(
                    f"backend cov_inv shape {category_covariance.shape} != {expected_covariance}"
                )
            all_covariances = self._cov_inv
            if all_covariances is None:
                all_covariances = np.zeros(
                    (self.n_categories, *expected_covariance), dtype=np.float64
                )
                self._cov_inv = all_covariances
            all_covariances[category_index] = category_covariance

    def _runtime_state_for_retry(self) -> Dict:
        """Capture mutable non-category state that update retries must not duplicate."""
        return {
            "decision_count": self.decision_count,
            "gated_count": self._gated_count,
            "applied_count": self._applied_count,
            "decision_buffer": (
                None if self._decision_buffer is None else list(self._decision_buffer)
            ),
        }

    def _restore_runtime_state_for_retry(self, state: Dict) -> None:
        """Restore retry-sensitive runtime counters before replaying one outcome."""
        self.decision_count = int(state["decision_count"])
        self._gated_count = int(state["gated_count"])
        self._applied_count = int(state["applied_count"])
        if self._decision_buffer is not None:
            saved_buffer = state["decision_buffer"]
            self._decision_buffer = [] if saved_buffer is None else list(saved_buffer)

    @property
    def is_paused(self) -> bool:
        """True when learning is paused due to conservation AMBER/RED signal."""
        return self._paused_by_conservation

    @property
    def conservation_state_machine(self) -> ConservationStateMachine:
        """Access conservation state machine for handler registration."""
        return self._conservation_sm

    def register_ols_monitor(self, ols_monitor) -> None:
        """Register OLSMonitor for alarm reset on GREEN recovery."""
        self._conservation_sm.register_handler("AMBER", "GREEN", ols_monitor.reset_alarm)
        self._conservation_sm.register_handler("RED", "GREEN", ols_monitor.reset_alarm)

    # ------------------------------------------------------------------ #
    # Learning                                                            #
    # ------------------------------------------------------------------ #

    def _compute_gradient(self, f: np.ndarray, mu_single: np.ndarray) -> np.ndarray:
        """
        Gradient direction for centroid update.

        Uses scoring_kernel on the L2 path; falls back to (f − μ) for
        COSINE/DOT/MAHALANOBIS (those kernels are not differentiable here).

        Parameters
        ----------
        f : shape (n_factors,)
        mu_single : shape (n_factors,)

        Returns
        -------
        shape (n_factors,)
        """
        if self.kernel in (KernelType.L2, KernelType.DIAGONAL):
            return self.scoring_kernel.compute_gradient(f, mu_single)
        return f - mu_single

    def update(
        self,
        f: np.ndarray,
        category_index: int,
        action_index: int,
        correct: bool,
        gt_action_index: Optional[int] = None,
        confidence: Optional[float] = None,
    ) -> CentroidUpdate:
        """Apply one verified outcome, using backend CAS when configured.

        A backend conflict is resolved by loading the fresh category slice and
        replaying this exact verification.  Centroid updates are count-decayed
        and clipped, so merging a stale local delta would be incorrect.
        """
        if self._backend is None or not 0 <= category_index < self.n_categories:
            return self._update_local(
                f, category_index, action_index, correct, gt_action_index, confidence
            )

        original_category_state = self._extract_category_state(category_index)
        original_runtime_state = self._runtime_state_for_retry()
        category_name = self._category_name(category_index)
        last_conflict: Optional[VersionConflictError] = None

        # Initial attempt plus three reload-and-replay retries.
        for _attempt in range(4):
            self._restore_runtime_state_for_retry(original_runtime_state)
            state, version = self._backend.load_category(self._scorer_id, category_name)
            if state:
                self._apply_category_state(category_index, state)
            else:
                self._apply_category_state(category_index, original_category_state)
            self._backend_versions[category_name] = version
            snapshot = self._extract_category_state(category_index)
            try:
                update = self._update_local(
                    f, category_index, action_index, correct, gt_action_index, confidence
                )
                new_version = self._backend.save_category(
                    self._scorer_id,
                    category_name,
                    self._extract_category_state(category_index),
                    version,
                )
            except VersionConflictError as exc:
                self._apply_category_state(category_index, snapshot)
                self._restore_runtime_state_for_retry(original_runtime_state)
                last_conflict = exc
                continue
            except Exception:
                self._apply_category_state(category_index, snapshot)
                self._restore_runtime_state_for_retry(original_runtime_state)
                raise
            self._backend_versions[category_name] = new_version
            return update

        # A failed final CAS must not leave this process with an unpersisted
        # replay result or inflated counters from retry attempts. Reloading is
        # also essential here: the latest persisted category may be newer than
        # this process's original local snapshot.
        self._restore_runtime_state_for_retry(original_runtime_state)
        persisted_state, _version = self._backend.load_category(
            self._scorer_id, category_name
        )
        self._apply_category_state(
            category_index,
            persisted_state if persisted_state else original_category_state,
        )
        self._backend_versions[category_name] = _version
        assert last_conflict is not None
        raise last_conflict

    def _update_local(
        self,
        f: np.ndarray,
        category_index: int,
        action_index: int,
        correct: bool,
        gt_action_index: Optional[int] = None,
        confidence: Optional[float] = None,
    ) -> CentroidUpdate:
        """
        Update profile centroids from observed outcome.

        Implements Eq. 4b-final (pull/push centroid update):
          Correct:   μ[c,a,:]  += η_eff     * (f - μ[c,a,:])   [pull toward f]
          Incorrect: μ[c,a,:]  -= η_neg_eff * (f - μ[c,a,:])   [push predicted away]
                     μ[c,gt,:] += η_eff     * (f - μ[c,gt,:])  [pull GT toward f]
          All values clipped to [0.0, 1.0] after update (V2 requirement).

        Learning rate decays with experience:
          η_eff = η / (1 + decay * count[c, a])

        Args:
          f:               Factor vector, shape (n_factors,).
          category_index:  Category index c.
          action_index:    The predicted (recommended) action index a.
          correct:         Whether the action was correct (matched GT).
          gt_action_index: Ground-truth action index. Required when correct=False
                           to enable GT-pull learning. If omitted, falls back to
                           push-predicted-only with a DeprecationWarning.
          confidence:      System's confidence in its original decision (0–1).
                           If provided and below min_confidence, update is skipped
                           (gated) and centroids are not modified. If None, the
                           gate is bypassed entirely (backward compatible).

        Note:
          When ProfileScorer is constructed with eta_override, the override path
          (correct=False) uses eta_override for both push-away and GT-pull operations.
          The confirm path (correct=True) always uses self.eta unchanged (Q5 validated).

        Returns:
          CentroidUpdate capturing the magnitude of centroid movement.
          outcome='gated_low_confidence' when the gate fires (centroid_delta_norm=0.0).

        Reference: docs/gae_design_v10_6.md §9.5; blog Eq. 4b-final; V2 (clipping).
        """
        f = np.asarray(f, dtype=np.float64)
        assert f.shape == (self.n_factors,), (
            f"f.shape={f.shape} must be ({self.n_factors},)"
        )
        if not np.all(np.isfinite(f)):
            raise ValueError("Factor vector contains NaN or Inf values")
        if self.tau <= 0:
            raise ValueError(
                f"Temperature tau must be positive, got {self.tau}"
            )
        c = category_index
        a = action_index

        # Conservation auto-pause (G6a — AMBER/RED blocks all centroid updates)
        if self._paused_by_conservation:
            self._gated_count += 1
            self.decision_count += 1
            self._record_verification(c, correct, 0.0)
            return CentroidUpdate(
                centroid_delta_norm=0.0,
                category_index=c,
                action_index=a,
                category_name=self._category_name(c),
                action_name=self._action_name(a),
                decision_count=self.decision_count,
                gt_delta_norm=0.0,
                outcome='paused_conservation',
            )

        # Min-confidence gate (Block 5B Proxy — bypassed when confidence=None)
        if confidence is not None and confidence < self.min_confidence:
            self._gated_count += 1
            self.decision_count += 1
            self._record_verification(c, correct, 0.0)
            return CentroidUpdate(
                centroid_delta_norm=0.0,
                category_index=c,
                action_index=a,
                category_name=self._category_name(c),
                action_name=self._action_name(a),
                decision_count=self.decision_count,
                gt_delta_norm=0.0,
                outcome='gated_low_confidence',
            )

        if self._frozen:
            self.decision_count += 1
            self._record_verification(c, correct, 0.0)
            return CentroidUpdate(
                centroid_delta_norm=0.0,
                category_index=c,
                action_index=a,
                category_name=self._category_name(c),
                action_name=self._action_name(a),
                decision_count=self.decision_count,
                gt_delta_norm=0.0,
                outcome='frozen',
            )

        if not (0 <= category_index < self.n_categories):
            raise ValueError(
                f"category_index {category_index} out of range "
                f"[0, {self.n_categories})")
        if not (0 <= action_index < self.n_actions):
            raise ValueError(
                f"action_index {action_index} out of range "
                f"[0, {self.n_actions})")
        if gt_action_index is not None:
            if not (0 <= gt_action_index < self.n_actions):
                raise ValueError(
                    f"gt_action_index {gt_action_index} out of "
                    f"range [0, {self.n_actions})")

        if (self._learning_strategy is not None
                and self._category_states is not None
                and self._category_states[category_index].phase == VARIANCE_LEARNING):
            self._category_states[category_index].record_decision()
            if self._decision_buffer is not None:
                self._decision_buffer.append(
                    (f.copy(), category_index, action_index, correct)
                )
            self.decision_count += 1
            self._record_verification(c, correct, 0.0)
            return CentroidUpdate(
                centroid_delta_norm=0.0,
                category_index=c,
                action_index=a,
                category_name=self._category_name(c),
                action_name=self._action_name(a),
                decision_count=self.decision_count,
                gt_delta_norm=0.0,
                outcome='phase2_buffered',
            )

        count = self.counts[c, a]
        eta_eff     = self.eta     / (1.0 + self.decay * count)
        eta_neg_eff = self.eta_neg / (1.0 + self.decay * count)

        if (self.eta_override is None
                and self.eta != self.eta_neg
                and not getattr(self, '_eta_override_warned', False)):
            warnings.warn(
                "ProfileScorer constructed with eta_override=None and "
                f"asymmetric rates (eta={self.eta}, eta_neg={self.eta_neg}). "
                "On future override calls, the override path will use "
                "eta_neg, not the validated P0 attenuation. "
                "Pass eta_override=0.01 (SOC default) or "
                "call compute_eta_override() for your domain.",
                RuntimeWarning,
                stacklevel=2,
            )
            self._eta_override_warned = True

        # Asymmetric η (Q5 validated): override path uses attenuated rate
        # for both push-away and GT-pull. None = backward compatible.
        if not correct and self.eta_override is not None:
            eta_override_eff = self.eta_override / (1.0 + self.decay * count)
        else:
            eta_override_eff = None

        gt_delta_norm = 0.0

        if correct:
            # Confirmation path — clean signal, full learning rate (unchanged)
            delta_vector = eta_eff * self._compute_gradient(f, self.mu[c, a, :])
            if self.factor_mask is not None:
                delta_vector = delta_vector * self.factor_mask
            delta_vector = np.clip(delta_vector, -MAX_ETA_DELTA, MAX_ETA_DELTA)  # V-STABILITY F=8.14
            centroid_delta_norm = float(np.linalg.norm(delta_vector))
            self.mu[c, a, :] += delta_vector
        else:
            # Override path — select attenuated rate when eta_override is set
            push_rate = eta_override_eff if eta_override_eff is not None else eta_neg_eff
            pull_rate = eta_override_eff if eta_override_eff is not None else eta_eff

            if gt_action_index is None:
                # Backward-compat: push predicted centroid only, no GT pull.
                # Callers should provide gt_action_index for correct learning.
                warnings.warn(
                    "ProfileScorer.update() called with correct=False but no "
                    "gt_action_index. Falling back to push-predicted-only. "
                    "Pass gt_action_index for full push-predicted + pull-GT "
                    "learning (Eq. 4b-final).",
                    DeprecationWarning,
                    stacklevel=2,
                )
                delta_vector = -push_rate * self._compute_gradient(f, self.mu[c, a, :])
                if self.factor_mask is not None:
                    delta_vector = delta_vector * self.factor_mask
                delta_vector = np.clip(delta_vector, -MAX_ETA_DELTA, MAX_ETA_DELTA)  # V-STABILITY F=8.14
                centroid_delta_norm = float(np.linalg.norm(delta_vector))
                self.mu[c, a, :] += delta_vector
            else:
                gt = gt_action_index
                # Push predicted (wrong) centroid away from f
                delta_vector = -push_rate * self._compute_gradient(f, self.mu[c, a, :])
                if self.factor_mask is not None:
                    delta_vector = delta_vector * self.factor_mask
                delta_vector = np.clip(delta_vector, -MAX_ETA_DELTA, MAX_ETA_DELTA)  # V-STABILITY F=8.14
                centroid_delta_norm = float(np.linalg.norm(delta_vector))
                self.mu[c, a, :] += delta_vector
                # Pull ground-truth centroid toward f
                gt_delta_vector = pull_rate * self._compute_gradient(f, self.mu[c, gt, :])
                if self.factor_mask is not None:
                    gt_delta_vector = gt_delta_vector * self.factor_mask
                gt_delta_vector = np.clip(gt_delta_vector, -MAX_ETA_DELTA, MAX_ETA_DELTA)  # V-STABILITY F=8.14
                gt_delta_norm = float(np.linalg.norm(gt_delta_vector))
                self.mu[c, gt, :] += gt_delta_vector

        # V2 requirement: clip ALL centroids after update to prevent escape
        self.mu[c, :, :] = np.clip(self.mu[c, :, :], 0.0, 1.0)

        if (self._learning_strategy is not None
                and self._category_states is not None):
            self._category_states[category_index].record_decision()
            if self._learning_strategy.phase_policy.should_freeze(
                    self._category_states[category_index]
            ):
                self._category_states[category_index].freeze()

        # Increment observation count for this (category, action) pair
        self.counts[c, a] += 1
        self.decision_count += 1
        self._applied_count += 1
        self._record_verification(c, correct, centroid_delta_norm)

        return CentroidUpdate(
            centroid_delta_norm=centroid_delta_norm,
            category_index=c,
            action_index=a,
            category_name=self._category_name(c),
            action_name=self._action_name(a),
            decision_count=self.decision_count,
            gt_delta_norm=gt_delta_norm,
        )

    def get_phase(self, category_index: int) -> str:
        """Return the current two-phase state for a category."""
        if self._category_states is None:
            return MEAN_CONVERGENCE
        return self._category_states[category_index].phase

    def get_alpha(self, category_index: int) -> float:
        """Return the current shrinkage alpha for a category."""
        if self._learning_strategy is None or self._category_states is None:
            return 0.0
        return self._learning_strategy.shrinkage_schedule.compute_alpha(
            self._category_states[category_index]
        )

    def get_dk_weights(self, category_index: int) -> Optional[np.ndarray]:
        """Return a copy of learned DK weights for one category, if available."""
        if self._dk_weights is None:
            return None
        return self._dk_weights[category_index].copy()

    def get_dk_weights_normalized(self, category_index: int) -> Optional[np.ndarray]:
        """Max-normalized [0,1] learned DK weights for display.

        Use for Tab 3/4 visualization, UI charts, and logging.
        For scoring, use get_dk_weights() (raw).
        """
        weights = self.get_dk_weights(category_index)
        if weights is None:
            return None
        w_max = float(weights.max()) if weights.size else 0.0
        if w_max > 0:
            return weights / w_max
        return weights.copy()

    def reestimate_dk(self) -> None:
        """Re-estimate per-category DK weights from buffered correct decisions."""
        if self._learning_strategy is None or not self._decision_buffer:
            return
        decisions = [
            (factor_vector, category_index, action_index)
            for factor_vector, category_index, action_index, correct in self._decision_buffer
            if correct
        ]
        if len(decisions) < 2:
            return
        C = self.centroids.shape[0]
        D = self.centroids.shape[2] if self.centroids.ndim == 3 else self.centroids.shape[1]
        self._dk_weights = self._learning_strategy.dk_estimator.estimate(
            decisions, self.centroids, C, D
        )

    # ------------------------------------------------------------------ #
    # Diagnostics                                                         #
    # ------------------------------------------------------------------ #

    def diagnostics(self) -> Dict:
        """
        Return per-category centroid separation diagnostics.

        Centroid separation = mean pairwise L2 distance between action
        centroids within a category. Higher = more discriminative profiles.

        Rule of thumb:
          separation > 0.5:   well-separated, high accuracy expected
          separation 0.2–0.5: moderate, may need more data
          separation < 0.2:   poorly discriminative — review profile design

        Returns dict with:
          per_category: {category_idx: {"separation": float, "min_dist": float}}
          overall_mean_separation: float
          decisions_per_category: list of per-action counts summed per category

        Reference: docs/gae_design_v10_6.md §9.6.
        """
        per_category: Dict = {}
        separations: List[float] = []

        for c in range(self.n_categories):
            mu_c = self.mu[c]  # (n_actions, n_factors)
            assert mu_c.shape == (self.n_actions, self.n_factors), (
                f"mu_c.shape={mu_c.shape} != ({self.n_actions}, {self.n_factors})"
            )
            dists = []
            for a1 in range(self.n_actions):
                for a2 in range(a1 + 1, self.n_actions):
                    d = float(np.sqrt(np.sum((mu_c[a1] - mu_c[a2]) ** 2)))
                    dists.append(d)
            mean_sep = float(np.mean(dists)) if dists else 0.0
            min_dist = float(np.min(dists)) if dists else 0.0
            per_category[c] = {
                "separation": mean_sep,
                "min_dist": min_dist,
            }
            separations.append(mean_sep)

        return {
            "per_category": per_category,
            "overall_mean_separation": float(np.mean(separations)),
            "decisions_per_category": [
                int(self.counts[c].sum()) for c in range(self.n_categories)
            ],
        }

    def set_covariance(self, cov_inv: np.ndarray) -> None:
        """
        Set per-category covariance inverse matrices for Mahalanobis kernel.

        Args:
          cov_inv: shape (n_categories, n_actions, n_factors, n_factors).
                   Pre-inverted per-category-action covariance matrices.
                   Compute from category-filtered training data only.
                   Global covariance is harmful — FX-1-CORRECTED.

        Reference: docs/gae_design_v10_6.md §9.1; FX-1-CORRECTED.
        """
        assert self.kernel == KernelType.MAHALANOBIS, (
            "set_covariance() is only for KernelType.MAHALANOBIS"
        )
        expected = (self.n_categories, self.n_actions, self.n_factors, self.n_factors)
        assert cov_inv.shape == expected, (
            f"cov_inv.shape={cov_inv.shape} must be {expected}"
        )
        self._cov_inv = cov_inv.astype(np.float64)

    def _save_all_categories_to_backend(self) -> None:
        """CAS-save category snapshots; on conflict adopt authoritative state."""
        assert self._backend is not None
        for category_index in range(self.n_categories):
            category_name = self._category_name(category_index)
            for attempt in range(4):
                version = self._backend_versions.get(category_name, "0")
                try:
                    new_version = self._backend.save_category(
                        self._scorer_id, category_name,
                        self._extract_category_state(category_index), version,
                    )
                except VersionConflictError:
                    state, version = self._backend.load_category(
                        self._scorer_id, category_name
                    )
                    self._apply_category_state(category_index, state)
                    self._backend_versions[category_name] = version
                    self.decision_count = sum(self._verified_count.values())
                    if attempt == 3:
                        raise
                else:
                    self._backend_versions[category_name] = new_version
                    break

    def _load_all_categories_from_backend(self) -> None:
        """Restore available category slices from the configured backend."""
        assert self._backend is not None
        stored_categories = self._backend.load_all(self._scorer_id)
        by_name = {
            self._category_name(category_index): category_index
            for category_index in range(self.n_categories)
        }
        for category_name, (state, version) in stored_categories.items():
            category_index = by_name.get(category_name)
            if category_index is not None:
                self._apply_category_state(category_index, state)
                self._backend_versions[category_name] = version
        self.decision_count = sum(self._verified_count.values())

    def save(self, path=None) -> Optional[Path]:
        """Persist backend category slices and optionally write a local pickle copy.

        Backend state remains category-scoped and CAS-protected.  A requested
        local path is a migration/backup copy and deliberately excludes the
        backend object itself, which may hold unpicklable client resources.
        """
        if self._backend is not None:
            self._save_all_categories_to_backend()
        if path is None:
            return None
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(pickle.dumps(self))
        return target

    def load(self, path=None) -> None:
        """Restore a trusted local pickle, then overlay configured backend state.

        Only pass checkpoints from a trusted writer. Loading pickle can execute
        Python code. Use the JSON state backend for externally supplied data."""
        backend = self._backend
        scorer_id = self._scorer_id
        if path is not None:
            restored = pickle.loads(Path(path).read_bytes())
            if not isinstance(restored, ProfileScorer):
                raise ValueError("saved scorer state is not a ProfileScorer")
            self.__setstate__(restored.__getstate__())
            self._backend = backend
            self._scorer_id = scorer_id
        if self._backend is not None:
            self._load_all_categories_from_backend()

    def __getstate__(self):
        """Return full pickle state for Eq. 4 profile scoring objects."""
        state = self.__dict__.copy()
        state.pop("_backend", None)
        state.pop("_backend_versions", None)
        return state

    def get_checkpoint_state(self) -> Dict:
        """
        Return compact checkpoint state for Eq. 4 profile scoring.

        The phase-two decision buffer is reported by size only. It is transient
        and intentionally excluded from restore checkpoints.
        """
        if self._category_states is None:
            category_phases = None
            freeze_points = None
            decision_counts = None
        else:
            category_phases = [state.phase for state in self._category_states]
            freeze_points = [state.freeze_point for state in self._category_states]
            decision_counts = [state.n_decisions for state in self._category_states]

        return {
            "centroids": self.centroids.copy(),
            "verified_counts": self._verified_count.copy(),
            "correct_counts": self._correct_count.copy(),
            "centroid_drift": self._centroid_drift.copy(),
            "category_phases": category_phases,
            "dk_weights": None if self._dk_weights is None else self._dk_weights.copy(),
            "decision_buffer_size": (
                0 if self._decision_buffer is None else len(self._decision_buffer)
            ),
            "freeze_points": freeze_points,
            "decision_counts": decision_counts,
        }

    def restore_checkpoint_state(self, state: Dict) -> None:
        """
        Restore compact checkpoint state for Eq. 4 profile scoring.

        Extra keys are ignored and missing keys preserve current values. The
        phase-two decision buffer is transient and is not restored.
        """
        if "centroids" in state:
            self.centroids = np.array(state["centroids"], dtype=np.float64, copy=True)

        if "dk_weights" in state:
            dk_weights = state["dk_weights"]
            self._dk_weights = (
                None
                if dk_weights is None
                else np.array(dk_weights, dtype=np.float64, copy=True)
            )

        for key, attribute, value_type in (
            ("verified_counts", "_verified_count", int),
            ("correct_counts", "_correct_count", int),
            ("centroid_drift", "_centroid_drift", float),
        ):
            if key in state:
                values = state[key]
                setattr(
                    self,
                    attribute,
                    {int(index): value_type(value) for index, value in values.items()},
                )

        if self._category_states is None:
            return

        category_phases = state.get("category_phases")
        freeze_points = state.get("freeze_points")
        decision_counts = state.get("decision_counts")

        for index, category_state in enumerate(self._category_states):
            if category_phases is not None and index < len(category_phases):
                category_state.phase = category_phases[index]
            if freeze_points is not None and index < len(freeze_points):
                category_state.freeze_point = freeze_points[index]
            if decision_counts is not None and index < len(decision_counts):
                category_state.n_decisions = int(decision_counts[index])

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._backend_versions = {}
        if "factors" not in state:
            self.factors = [f"factor_{i}" for i in range(self.n_factors)]
        if "_backend" not in state:
            self._backend = None
        if "_scorer_id" not in state:
            self._scorer_id = "default"
        for attr in ('_learning_strategy', '_category_states', '_dk_weights', '_decision_buffer'):
            if attr not in state:
                setattr(self, attr, None)
        for attr, default in (
            ('_verified_count', 0),
            ('_correct_count', 0),
            ('_centroid_drift', 0.0),
        ):
            if attr not in state:
                setattr(
                    self,
                    attr,
                    {category_index: default for category_index in range(self.n_categories)},
                )
        if '_conservation_sm' not in state:
            self._conservation_sm = ConservationStateMachine(
                initial_state=getattr(self, '_conservation_status', 'CALIBRATING')
                if getattr(self, '_conservation_status', 'CALIBRATING')
                in ConservationStateMachine.VALID_STATES
                else 'CALIBRATING'
            )
            self._conservation_sm.register_handler("*", "AMBER", self._on_conservation_pause)
            self._conservation_sm.register_handler("*", "RED", self._on_conservation_pause)
            self._conservation_sm.register_handler("*", "GREEN", self._on_conservation_resume)

    # ------------------------------------------------------------------ #
    # Factory                                                             #
    # ------------------------------------------------------------------ #

    @classmethod
    def init_from_config(
        cls,
        config_dict: Dict,
        actions: List[str],
        profile: Optional["CalibrationProfile"] = None,
        learning_strategy: Optional[LearningStrategy] = None,
        backend: Optional[StateBackend] = None,
        scorer_id: str = "default",
        factors: Optional[List[str]] = None,
        load_backend: bool = True,
    ) -> "ProfileScorer":
        """
        Build ProfileScorer from a nested config dictionary.

        config_dict format:
          {
            "categories": ["cat_0", "cat_1", ...],
            "centroids": {
              "cat_0": {
                "action_0": [f0, f1, f2, ...],
                "action_1": [f0, f1, f2, ...],
              },
              ...
            },
            "kernel": "l2",   # optional, default "l2"
          }

        Missing category/action combinations default to 0.5 (uniform prior).

        Reference: docs/gae_design_v10_6.md §9.7.
        """
        categories = config_dict["categories"]
        centroids  = config_dict["centroids"]

        # Infer n_factors from first defined centroid
        n_fac: Optional[int] = None
        for cat_name in categories:
            if cat_name in centroids:
                for act_name in actions:
                    if act_name in centroids[cat_name]:
                        n_fac = len(centroids[cat_name][act_name])
                        break
            if n_fac is not None:
                break
        if n_fac is None:
            raise ValueError(
                "config_dict contains no centroid values — "
                "cannot infer n_factors."
            )

        n_cat = len(categories)
        n_act = len(actions)

        # Build mu tensor, defaulting to 0.5 for missing entries
        mu = np.full((n_cat, n_act, n_fac), 0.5, dtype=np.float64)
        assert mu.shape == (n_cat, n_act, n_fac), (
            f"mu.shape={mu.shape} != ({n_cat}, {n_act}, {n_fac})"
        )

        for c, cat_name in enumerate(categories):
            if cat_name in centroids:
                for a, act_name in enumerate(actions):
                    if act_name in centroids[cat_name]:
                        values = centroids[cat_name][act_name]
                        if len(values) != n_fac:
                            raise ValueError(
                                f"Centroid [{cat_name}][{act_name}] has "
                                f"{len(values)} factors, expected {n_fac}."
                            )
                        mu[c, a, :] = np.array(values, dtype=np.float64)

        # Validate all values in [0, 1]
        if np.any(mu < 0.0) or np.any(mu > 1.0):
            raise ValueError(
                "All centroid values must be in [0.0, 1.0]. "
                "Check your config_dict."
            )

        kernel_str = config_dict.get("kernel", "l2").lower()
        kernel = KernelType(kernel_str)

        return cls(
            mu=mu,
            actions=actions,
            kernel=kernel,
            profile=profile,
            categories=categories,
            learning_strategy=learning_strategy,
            backend=backend,
            scorer_id=scorer_id,
            factors=factors,
            load_backend=load_backend,
        )


def build_profile_scorer(
    categories: List[str],
    actions: List[str],
    centroids: Optional[Dict] = None,
    n_factors: Optional[int] = None,
    kernel: KernelType = KernelType.L2,
    profile: Optional["CalibrationProfile"] = None,
    learning_strategy: Optional[LearningStrategy] = None,
    backend: Optional[StateBackend] = None,
    scorer_id: str = "default",
    factors: Optional[List[str]] = None,
    load_backend: bool = True,
) -> ProfileScorer:
    """
    Convenience factory for building a ProfileScorer from explicit arguments.

    Args:
      categories: List of category names.
      actions:    List of action names.
      centroids:  Nested dict {cat_name: {act_name: [factor_values]}}.
                  Missing entries default to 0.5. If omitted, neutral 0.5
                  centroids are created from ``factors`` or ``n_factors``.
      n_factors:  Number of factors per centroid (used for validation only;
                  actual n_factors inferred from centroids dict).
      kernel:     Distance kernel (default L2).
      profile:    CalibrationProfile for hyperparameters.
      backend:    Optional category store; restored automatically on construction.
      scorer_id:  Namespace for persisted categories.
      factors:    Ordered factor names persisted for axis validation. If omitted,
                  positional names are used; supply names for semantic checks.
      load_backend: Set False to defer backend restoration until load().

    Reference: docs/gae_design_v10_6.md §9.7.
    """
    if centroids is None:
        inferred_factors = len(factors) if factors is not None else n_factors
        if inferred_factors is None or inferred_factors <= 0:
            raise ValueError("provide centroids, factors, or a positive n_factors")
        centroids = {
            category: {action: [0.5] * inferred_factors for action in actions}
            for category in categories
        }
    config_dict = {
        "categories": categories,
        "centroids": centroids,
        "kernel": kernel.value,
    }
    return ProfileScorer.init_from_config(
        config_dict,
        actions,
        profile,
        learning_strategy=learning_strategy,
        backend=backend,
        scorer_id=scorer_id,
        factors=factors,
        load_backend=load_backend,
    )
