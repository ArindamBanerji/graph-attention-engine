"""
Graph Attention Engine (GAE) v0.11.3
Public API surface.

Core scoring:
  ProfileScorer, ScoringResult, KernelType, build_profile_scorer

Oracle:
  OracleProvider, GTAlignedOracle, BernoulliOracle, OracleResult

Evaluation:
  EvaluationScenario, EvaluationReport, compute_ece, run_evaluation

Judgment:
  JudgmentResult, compute_judgment, CONFIDENCE_HIGH, CONFIDENCE_MEDIUM

Ablation:
  AblationResult, AblationReport, run_ablation

Calibration:
  CalibrationProfile, soc_calibration_profile, s2p_calibration_profile

Primitives (Tier 1):
  scaled_dot_product_attention, softmax

Learning:
  LearningState, DimensionMetadata, PendingValidation, WeightUpdate,
  ALPHA, EPSILON, LAMBDA_NEG, W_CLAMP

Convergence:
  get_convergence_metrics

Infrastructure:
  FactorComputedEvent, WeightsUpdatedEvent, ConvergenceEvent,
  PropertySpec, EmbeddingContract, SchemaContract,
  FactorComputer, assemble_factor_vector,
  save_state, load_state

Kernels:
  L2Kernel, DiagonalKernel, MahalanobisKernel, LearnedMetricKernel,
  CovarianceEstimator, KernelSelector

Referral:
  ReferralEngine, ReferralRule, ReferralDecision, ReferralReason, OverrideDetector

Deprecated (TD-029 — remove in a future release):
  score_entity, score_alert, score_with_profile, ProfileScoringResult

For LangChain integration, see gae.integrations.langchain.
For MCP integration, see gae.integrations.mcp.
"""

from __future__ import annotations

__version__ = "0.11.3"

# ── Core Scoring ─────────────────────────────────────────────────────
from gae.dk_estimator import DKEstimator, CoordinateDescentEstimator
from gae.shrinkage import (
    ShrinkageSchedule,
    FixedAlpha,
    LinearRampAlpha,
    compute_effective_weights,
)
from gae.kernels import (
    DiagonalKernel,
    L2Kernel,
    LearnedMetricKernel,
    MahalanobisKernel,
)
from gae.covariance import CovarianceEstimator
from gae.kernel_selector import KernelSelector, KernelRecommendation
from gae.novelty import NoveltyTracker, NearestNeighborNovelty
from gae.batch_pipeline import (
    BatchCompositionPolicy,
    NoveltyThresholdPolicy,
    FixedIntervalPolicy,
    PromotionGate,
    DefaultPromotionGate,
    GateVerdict,
    BatchRecord,
    BatchHistory,
)
from gae.referral import (
    ReferralEngine,
    ReferralRule,
    ReferralDecision,
    ReferralReason,
    OverrideDetector,
)
from gae.profile_scorer import (
    CentroidUpdate,
    LearningStrategy,
    ProfileScorer,
    ScoringResult,
    KernelType,
    build_profile_scorer,
)
from gae.glvq_scorer import GLVQScorer, build_glvq_scorer, build_hybrid_scorer
from gae.marginal_scorer import MarginalMahalanobisScorer
from gae.missing_data_policy import Backend, MissingDataPolicy
from gae.scoring_result import MarginalScoringResult
from gae.safety_contract import SafetyContract
from gae.shadow_evaluator import ShadowEvaluator, ShadowReport
from gae.expression_adapter import EpochAwareLocalState, EpochReadContract, ExpressionAdapter, compile_jm_expression
from gae.agentevolver import AgentEvolver, ComparisonMode, EvaluationResult
from gae.state import InMemoryStateBackend, StateBackend, VersionConflictError

try:
    from gae.state import RedisStateBackend
except ImportError:
    pass

try:
    from gae.state import PostgresStateBackend
except ImportError:
    pass

try:
    from gae.metrics import RGIMetrics
except ImportError:
    pass
# Backward-compatible alias — ProfileScoringResult was the v4.x name
ProfileScoringResult = ScoringResult

# ── Oracle ───────────────────────────────────────────────────────────
from gae.oracle import (
    OracleProvider,
    OracleResult,
    GTAlignedOracle,
    BernoulliOracle,
)

# ── Evaluation ───────────────────────────────────────────────────────
from gae.evaluation import (
    EvaluationScenario,
    EvaluationReport,
    compute_ece,
    run_evaluation,
)

# ── Judgment ─────────────────────────────────────────────────────────
from gae.judgment import (
    JudgmentResult,
    compute_judgment,
    CONFIDENCE_HIGH,
    CONFIDENCE_MEDIUM,
)

# ── Ablation ─────────────────────────────────────────────────────────
from gae.ablation import (
    AblationResult,
    AblationReport,
    run_ablation,
)

# ── Bootstrap ────────────────────────────────────────────────────────
from gae.bootstrap import (
    BootstrapResult,
    bootstrap_calibration,
)

# ── Calibration ──────────────────────────────────────────────────────
from gae.calibration import (
    CalibrationProfile,
    soc_calibration_profile,
    s2p_calibration_profile,
    # Conservation law primitives
    ConservationCheck,
    check_conservation,
    compute_theta_min,
    conservation_status,
)

# ── Primitives (Tier 1, Eq. 1) ───────────────────────────────────────
from gae.primitives import scaled_dot_product_attention, softmax

# ── Learning (Eq. 4b / 4c) ───────────────────────────────────────────
from gae.learning import (
    ALPHA,
    EPSILON,
    LAMBDA_NEG,
    W_CLAMP,
    DimensionMetadata,
    LearningState,
    PendingValidation,
    WeightUpdate,
)

# ── Convergence ──────────────────────────────────────────────────────
from gae.convergence import get_convergence_metrics
from gae.convergence import (
    centroid_distance_to_canonical,
    gamma_threshold,
    phase2_effective_threshold,
    ConvergenceTrace,
    compute_reconvergence_ratio,
)

# ── Monitoring (observability only — no gating side-effects) ─────────
from gae.convergence import (
    ConservationMonitor,
    OLSMonitor,
    VarQMonitor,
)

# ── Oracle separation / EXP-G1 experiment framework ──────────────────
from gae.synthetic import (
    FactorVectorSample,
    FactorVectorSampler,
    CanonicalCentroid,
    OracleSeparationExperiment,
    GammaResult,
    Phase1Result,
    Phase2Result,
)

# ── Infrastructure — events, contracts, factors ──────────────────────
from gae.events import (
    FactorComputedEvent,
    WeightsUpdatedEvent,
    ConvergenceEvent,
)
from gae.contracts import (
    PropertySpec,
    EmbeddingContract,
    SchemaContract,
)
from gae.factors import FactorComputer, assemble_factor_vector

# ── Persistence ──────────────────────────────────────────────────────
from gae.store import save_state, load_state

# ── Evolution ledger (domain-agnostic variant lifecycle tracking) ────
from gae.evolution import (
    VARIANT_CREATED,
    SHADOW_STARTED,
    SHADOW_RESULT,
    PROMOTION_APPROVED,
    PROMOTION_REJECTED,
    ROLLBACK,
    VALID_EVENT_TYPES,
    ARTIFACT_ROUTING_RULE,
    ARTIFACT_CONTEXT_POLICY,
    ARTIFACT_EVIDENCE_ORDER,
    ARTIFACT_SCORING_THRESHOLD,
    ARTIFACT_PROMPT_MODULE,
    VALID_ARTIFACT_TYPES,
    record_evolution_event,
    rebuild_shadow_index,
    get_shadow_summary,
    get_variant_history,
    get_recent_events,
    get_evolution_summary,
    reset_evolution_ledger,
)

# ── Deprecated (TD-029 — remove in a future release) ────────────────
from gae.scoring import score_entity, score_alert, score_with_profile

__all__ = [
    "__version__",
    # Core scoring
    "CentroidUpdate",
    "LearningStrategy",
    "ProfileScorer",
    "ScoringResult",
    "MarginalMahalanobisScorer",
    "MarginalScoringResult",
    "SafetyContract",
    "ShadowEvaluator",
    "ShadowReport",
    "MissingDataPolicy",
    "Backend",
    "KernelType",
    "build_profile_scorer",
    "GLVQScorer",
    "ExpressionAdapter", "compile_jm_expression", "EpochAwareLocalState", "EpochReadContract",
    "build_glvq_scorer",
    "build_hybrid_scorer",
    "AgentEvolver",
    "ComparisonMode",
    "EvaluationResult",
    "StateBackend",
    "VersionConflictError",
    "InMemoryStateBackend",
    "ProfileScoringResult",       # backward-compat alias
    "DKEstimator",
    "CoordinateDescentEstimator",
    "ShrinkageSchedule",
    "FixedAlpha",
    "LinearRampAlpha",
    "compute_effective_weights",
    # Oracle
    "OracleProvider",
    "OracleResult",
    "GTAlignedOracle",
    "BernoulliOracle",
    # Evaluation
    "EvaluationScenario",
    "EvaluationReport",
    "compute_ece",
    "run_evaluation",
    # Judgment
    "JudgmentResult",
    "compute_judgment",
    "CONFIDENCE_HIGH",
    "CONFIDENCE_MEDIUM",
    # Ablation
    "AblationResult",
    "AblationReport",
    "run_ablation",
    # Calibration
    "CalibrationProfile",
    "soc_calibration_profile",
    "s2p_calibration_profile",
    # Conservation law primitives
    "ConservationCheck",
    "check_conservation",
    "compute_theta_min",
    "conservation_status",
    # Primitives
    "scaled_dot_product_attention",
    "softmax",
    # Learning
    "ALPHA",
    "EPSILON",
    "LAMBDA_NEG",
    "W_CLAMP",
    "DimensionMetadata",
    "LearningState",
    "PendingValidation",
    "WeightUpdate",
    # Convergence
    "get_convergence_metrics",
    "centroid_distance_to_canonical",
    "gamma_threshold",
    "phase2_effective_threshold",
    "ConvergenceTrace",
    "compute_reconvergence_ratio",
    # Oracle separation / EXP-G1 experiment framework
    "FactorVectorSample",
    "FactorVectorSampler",
    "CanonicalCentroid",
    "OracleSeparationExperiment",
    "GammaResult",
    "Phase1Result",
    "Phase2Result",
    # Monitoring (observability only — no gating side-effects)
    "ConservationMonitor",
    "OLSMonitor",
    "VarQMonitor",
    # Events
    "FactorComputedEvent",
    "WeightsUpdatedEvent",
    "ConvergenceEvent",
    # Contracts
    "PropertySpec",
    "EmbeddingContract",
    "SchemaContract",
    # Factors
    "FactorComputer",
    "assemble_factor_vector",
    # Persistence
    "save_state",
    "load_state",
    # Bootstrap
    "BootstrapResult",
    "bootstrap_calibration",
    # Kernels
    "L2Kernel",
    "DiagonalKernel",
    "MahalanobisKernel",
    "LearnedMetricKernel",
    "CovarianceEstimator",
    "KernelSelector",
    "KernelRecommendation",
    "NoveltyTracker",
    "NearestNeighborNovelty",
    "BatchCompositionPolicy",
    "NoveltyThresholdPolicy",
    "FixedIntervalPolicy",
    "PromotionGate",
    "DefaultPromotionGate",
    "GateVerdict",
    "BatchRecord",
    "BatchHistory",
    # Referral
    "ReferralEngine",
    "ReferralRule",
    "ReferralDecision",
    "ReferralReason",
    "OverrideDetector",
    # Evolution ledger
    "VARIANT_CREATED",
    "SHADOW_STARTED",
    "SHADOW_RESULT",
    "PROMOTION_APPROVED",
    "PROMOTION_REJECTED",
    "ROLLBACK",
    "VALID_EVENT_TYPES",
    "ARTIFACT_ROUTING_RULE",
    "ARTIFACT_CONTEXT_POLICY",
    "ARTIFACT_EVIDENCE_ORDER",
    "ARTIFACT_SCORING_THRESHOLD",
    "ARTIFACT_PROMPT_MODULE",
    "VALID_ARTIFACT_TYPES",
    "record_evolution_event",
    "rebuild_shadow_index",
    "get_shadow_summary",
    "get_variant_history",
    "get_recent_events",
    "get_evolution_summary",
    "reset_evolution_ledger",
    # Deprecated (TD-029 — remove in a future release)
    "score_entity",
    "score_alert",
    "score_with_profile",
]

if "RedisStateBackend" in globals():
    __all__.append("RedisStateBackend")
if "PostgresStateBackend" in globals():
    __all__.append("PostgresStateBackend")
if "RGIMetrics" in globals():
    __all__.append("RGIMetrics")
