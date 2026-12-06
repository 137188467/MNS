from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Literal, Optional, Tuple

TaskId = Literal["multiply", "quadratic_mix", "sin_cos_wave"]
OldTaskId = Literal["linear_affine", "radial_norm"]
TransferOutcome = Literal["ACCEPTED", "REJECTED_VALIDATION", "ROLLED_BACK"]
LrDecayMode = Literal["cosine", "constant"]
InferenceStrategy = Literal[
    "best_single",
    "fixed_weight",
    "soft_gating",
    "top1_gating",
    "top2_gating",
]
RejectionCode = Literal[
    "RECIPIENT_MISMATCH",
    "INVALID_TYPE_OR_TASK",
    "INVALID_STRUCTURE",
    "INVALID_NUMERIC_OR_RANGE",
    "EXCESSIVE_DUPLICATES",
    "CHECKSUM_MISMATCH",
    "HOP_LIMIT_EXCEEDED",
    "ROUTING_CYCLE",
    "DUPLICATE_PACKET",
    "INVALID_PROVENANCE",
    "INVALID_REASONING_TRACE",
]


@dataclass(frozen=True)
class Sample:
    x: Tuple[float, ...]
    y: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "x", tuple(float(v) for v in self.x))
        object.__setattr__(self, "y", float(self.y))


@dataclass(frozen=True)
class ProvenanceEntry:
    expert_id: str
    packet_id: str
    model_version: str
    hop: int
    task_label: str
    created_at: str
    checksum: str


@dataclass(frozen=True)
class SequenceKnowledgeSample:
    text: str
    tokens: Tuple[str, ...]
    token_tags: Tuple[str, ...]
    token_probs: Optional[Tuple[Tuple[float, ...], ...]] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "tokens", tuple(self.tokens))
        object.__setattr__(self, "token_tags", tuple(self.token_tags))
        if self.token_probs is not None:
            object.__setattr__(
                self,
                "token_probs",
                tuple(tuple(float(v) for v in row) for row in self.token_probs),
            )


@dataclass(frozen=True)
class KnowledgePacket:
    packet_id: str
    source_expert_id: str
    target_expert_id: str
    model_version: str
    parent_knowledge_id: Optional[str]
    provenance_chain: Tuple[ProvenanceEntry, ...]
    knowledge_type: Literal[
        "pseudo_labels",
        "supervised_samples",
        "reasoning_trace",
        "sequence_pseudo_labels",
    ]
    task_label: str
    created_at: str
    hop_count: int
    max_hops: int
    visited_experts: Tuple[str, ...]
    samples: Tuple[Sample, ...]
    checksum: str
    reasoning_traces: Optional[Tuple[ReasoningTrace, ...]] = None
    sequence_samples: Optional[Tuple[SequenceKnowledgeSample, ...]] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "provenance_chain", tuple(self.provenance_chain))
        object.__setattr__(self, "visited_experts", tuple(self.visited_experts))
        object.__setattr__(self, "samples", tuple(self.samples))
        if self.reasoning_traces is not None:
            object.__setattr__(self, "reasoning_traces", tuple(self.reasoning_traces))
        if self.sequence_samples is not None:
            object.__setattr__(self, "sequence_samples", tuple(self.sequence_samples))


@dataclass
class ValidationCheck:
    name: str
    passed: bool
    detail: str
    code: Optional[RejectionCode] = None


@dataclass
class PacketValidationResult:
    valid: bool
    checks: List[ValidationCheck]
    rejection_reason: Optional[str] = None
    rejection_code: Optional[RejectionCode] = None


@dataclass
class TransactionStats:
    committed: int = 0
    rolled_back: int = 0
    rejected: int = 0
    aborted_exceptions: int = 0


@dataclass
class ModelSnapshot:
    weights: List[List[List[float]]]
    biases: List[List[float]]
    model_version: str
    known_tasks: List[str]
    created_at: str


@dataclass
class EpochMetric:
    epoch: int
    train_loss: float
    new_task_mse: Optional[float] = None
    old_task_mse: Optional[float] = None


@dataclass
class TransferReport:
    id: str
    timestamp: str
    packet_id: str
    parent_knowledge_id: Optional[str]
    source_expert_id: str
    target_expert_id: str
    task_label: TaskId
    hop_count: int
    max_hops: int
    provenance_chain: List[ProvenanceEntry]
    sample_count: int
    replay_sample_count: int
    replay_ratio: float
    outcome: TransferOutcome
    validation: PacketValidationResult
    new_task_mse_before: float
    new_task_mse_after: float
    new_task_improvement_pct: float
    old_task_mse_before: Optional[float]
    old_task_mse_after: Optional[float]
    old_task_drift_ratio: Optional[float]
    rollback_reason: Optional[str]
    epoch_curve: List[EpochMetric] = field(default_factory=list)
    duration_ms: int = 0


@dataclass
class ConnectionEdge:
    from_expert: str
    to_expert: str
    weight: float
    active: bool = True
    avg_utility: float = 0.5
    pruned_reason: Optional[str] = None
    transfers_attempted: int = 0
    transfers_accepted: int = 0
    transfers_rolled_back: int = 0
    transfers_rejected: int = 0
    last_updated: str = ""


@dataclass
class CandidateRouteScore:
    source_id: str
    edge_weight: float
    avg_utility: float
    score: float
    active: bool
    pruned_reason: Optional[str] = None


@dataclass
class DynamicRouteDecision:
    timestamp: str
    target_expert_id: str
    selected_source_id: str
    outcome: TransferOutcome
    pruned_edges: List[str]
    candidate_scores: List[CandidateRouteScore]
    summary: str


@dataclass
class ExpertContribution:
    expert_id: str
    single_holdout_mse: float
    avg_gating_weight: float
    dominant_regimes: int


@dataclass
class RegimeBreakdown:
    regime_label: str
    assigned_expert_id: str
    assigned_weight: float
    composed_mse: float
    best_single_mse: float
    sample_count: int


@dataclass
class CompositionReport:
    timestamp: str
    evaluation_samples: int
    best_single_expert_id: str
    best_single_mse: float
    composed_mse: float
    collaboration_gain_pct: float
    positive_gain: bool
    contributions: List[ExpertContribution]
    regime_breakdown: List[RegimeBreakdown]


@dataclass(frozen=True)
class ExpertOutputContract:
    contract_id: str
    task_label: TaskId
    input_dim: int = 2
    output_dim: int = 1
    target_range: Tuple[float, float] = (-2.5, 2.5)
    max_abs_output: float = 10.0
    scale_unit: str = "raw_scalar"


@dataclass
class ContractValidationResult:
    valid: bool
    checked_experts: List[str]
    issues: List[str] = field(default_factory=list)


@dataclass
class InferencePrediction:
    y_pred: float
    strategy: InferenceStrategy
    selected_experts: List[str]
    weights: List[float]
    expert_calls: int
    cluster_index: Optional[int] = None


@dataclass
class StrategyRegimeMetric:
    regime_label: str
    mse: float
    best_single_mse: float
    dominant_expert_id: str
    avg_expert_calls: float
    sample_count: int


@dataclass
class StrategyEvaluation:
    strategy: InferenceStrategy
    holdout_mse: float
    rmse: float
    mae: float
    gain_vs_best_single_pct: float
    avg_expert_calls: float
    total_expert_calls: int
    latency_ms: float
    us_per_sample: float
    selected_temperature: Optional[float]
    regime_metrics: List[StrategyRegimeMetric] = field(default_factory=list)


@dataclass
class JointInferenceReport:
    timestamp: str
    task_label: TaskId
    seed: int
    benchmark_mode: str
    contract: ExpertOutputContract
    calibration_samples: int
    holdout_samples: int
    calibrated_best_single_expert_id: str
    oracle_best_single_expert_id: str
    oracle_best_single_mse: float
    selected_soft_temperature: float
    selected_fixed_temperature: float
    strategies: List[StrategyEvaluation]
    expert_ids: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class StepContract:
    step_id: str
    description: str
    input_keys: Tuple[str, ...]
    output_key: str
    value_range: Tuple[float, float] = (-3.0, 3.0)
    combine_with_key: Optional[str] = None


@dataclass
class ReasoningStep:
    step_index: int
    step_id: str
    description: str
    input_keys: List[str]
    input_values: List[float]
    output_key: str
    raw_output: float
    final_value: float
    expert_id: str
    expert_calls: int
    verified: bool
    backtracked: bool
    fallback_reason: Optional[str]
    latency_us: float
    failed_candidates: List[str] = field(default_factory=list)


@dataclass
class ReasoningTrace:
    chain_id: str
    initial_inputs: Dict[str, float]
    steps: List[ReasoningStep]
    scratchpad: Dict[str, float]
    final_output: float
    total_expert_calls: int
    backtrack_count: int
    all_steps_verified: bool
    total_latency_us: float


@dataclass
class CotMethodResult:
    method: str
    holdout_mse: float
    rmse: float
    mae: float
    gain_vs_direct_pct: float
    avg_expert_calls: float
    avg_steps: float
    backtrack_rate_pct: float
    latency_ms: float
    us_per_sample: float
    parameter_count: int


@dataclass
class CotAblationReport:
    timestamp: str
    benchmark_name: str
    seed: int
    train_samples: int
    holdout_samples: int
    methods: List[CotMethodResult]
    sample_traces: List[ReasoningTrace] = field(default_factory=list)


@dataclass
class CotDistillationMethodResult:
    method: str
    knowledge_type: str
    packet_valid: bool
    outcome: TransferOutcome
    holdout_mse: float
    rmse: float
    gain_vs_pseudo_pct: float
    old_task_mse_before: Optional[float]
    old_task_mse_after: Optional[float]
    old_task_protected: bool
    avg_steps: float
    parameter_count: int
    checksum_prefix: str


@dataclass
class CotDistillationReport:
    timestamp: str
    seed: int
    query_samples: int
    holdout_samples: int
    teacher_chain_mse: float
    methods: List[CotDistillationMethodResult]
    tampered_packet_rejected: bool
    tampered_rejection_reason: Optional[str] = None


@dataclass
class CotEdgeFeedbackReport:
    timestamp: str
    seed: int
    probe_samples: int
    steady_samples: int
    pruned_edges: List[str]
    probe_backtrack_rate_pct: float
    steady_backtrack_rate_pct: float
    probe_avg_calls: float
    steady_avg_calls: float
    probe_mse: float
    steady_mse: float
    final_edges: List[ConnectionEdge] = field(default_factory=list)


@dataclass
class DatasetBundle:
    task_label: TaskId
    seed: int
    teacher_train: List[Sample]
    transfer_query_ab: List[Tuple[float, float]]
    transfer_query_bc: List[Tuple[float, float]]
    student_b_warm_start: List[Sample]
    student_c_warm_start: List[Sample]
    student_b_old_train: List[Sample]
    student_b_old_holdout: List[Sample]
    student_c_old_train: List[Sample]
    student_c_old_holdout: List[Sample]
    independent_holdout: List[Sample]


@dataclass
class MnsConfig:
    task_label: TaskId = "multiply"
    seed: int = 202603
    teacher_epochs: int = 75
    student_transfer_epochs: int = 60
    replay_enabled: bool = True
    replay_ratio: float = 0.30
    max_forgetting_ratio: float = 0.60
    forgetting_abs_tolerance: float = 0.008
    min_improvement_ratio: float = 0.10
    max_hops: int = 3
    ema_alpha: float = 0.35
    prune_threshold: float = 0.25
    lr_decay: LrDecayMode = "cosine"
