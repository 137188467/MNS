from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple

TaskId = Literal["multiply", "quadratic_mix", "sin_cos_wave"]
OldTaskId = Literal["linear_affine", "radial_norm"]
TransferOutcome = Literal["ACCEPTED", "REJECTED_VALIDATION", "ROLLED_BACK"]


@dataclass
class Sample:
    x: Tuple[float, float]
    y: float


@dataclass
class ProvenanceEntry:
    expert_id: str
    packet_id: str
    model_version: str
    hop: int
    task_label: str
    created_at: str
    checksum: str


@dataclass
class KnowledgePacket:
    packet_id: str
    source_expert_id: str
    target_expert_id: str
    model_version: str
    parent_knowledge_id: Optional[str]
    provenance_chain: List[ProvenanceEntry]
    knowledge_type: Literal["pseudo_labels", "supervised_samples"]
    task_label: TaskId
    created_at: str
    hop_count: int
    max_hops: int
    visited_experts: List[str]
    samples: List[Sample]
    checksum: str


@dataclass
class ValidationCheck:
    name: str
    passed: bool
    detail: str


@dataclass
class PacketValidationResult:
    valid: bool
    checks: List[ValidationCheck]
    rejection_reason: Optional[str] = None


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
    transfers_attempted: int = 0
    transfers_accepted: int = 0
    transfers_rolled_back: int = 0
    transfers_rejected: int = 0
    last_updated: str = ""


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
    teacher_epochs: int = 80
    student_transfer_epochs: int = 60
    replay_enabled: bool = True
    replay_ratio: float = 0.30
    max_forgetting_ratio: float = 0.60
    forgetting_abs_tolerance: float = 0.008
    min_improvement_ratio: float = 0.10
    max_hops: int = 3
    ema_alpha: float = 0.35
