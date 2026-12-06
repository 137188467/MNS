from __future__ import annotations

import csv
import math
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

from .crypto import compute_packet_checksum
from .types import DatasetBundle, KnowledgePacket, OldTaskId, ProvenanceEntry, Sample, TaskId

TASK_METADATA: Dict[TaskId, Dict[str, object]] = {
    "multiply": {
        "label": "双线性乘法任务",
        "formula": "f(x1, x2) = x1 * x2",
        "target_range": (-1.1, 1.1),
    },
    "quadratic_mix": {
        "label": "二次混合函数",
        "formula": "f(x1, x2) = 0.7 * x1^2 - 0.5 * x2^2 + 0.3 * x1 * x2",
        "target_range": (-1.2, 1.2),
    },
    "sin_cos_wave": {
        "label": "正余弦调和曲面",
        "formula": "f(x1, x2) = 0.6 * sin(pi * x1) * cos(0.5 * pi * x2)",
        "target_range": (-0.8, 0.8),
    },
}

OLD_TASK_METADATA: Dict[OldTaskId, Dict[str, str]] = {
    "linear_affine": {
        "label": "学生 B 历史仿射任务",
        "formula": "gB(x1, x2) = 0.5 * x1 - 0.4 * x2 + 0.2",
        "domain": "x1 ∈ [-2.0, -1.1], x2 ∈ [-1.0, 1.0]",
    },
    "radial_norm": {
        "label": "学生 C 历史二次任务",
        "formula": "gC(x1, x2) = 0.35 * x1^2 - 0.45 * x2 - 0.3",
        "domain": "x1 ∈ [1.1, 2.0], x2 ∈ [-1.0, 1.0]",
    },
}


def evaluate_target_task(task_label: TaskId, x: Tuple[float, float]) -> float:
    x1, x2 = x
    if task_label == "multiply":
        return x1 * x2
    if task_label == "quadratic_mix":
        return 0.7 * x1 * x1 - 0.5 * x2 * x2 + 0.3 * x1 * x2
    return 0.6 * math.sin(math.pi * x1) * math.cos(0.5 * math.pi * x2)


def evaluate_old_task(old_task: OldTaskId, x: Tuple[float, float]) -> float:
    x1, x2 = x
    if old_task == "linear_affine":
        return 0.5 * x1 - 0.4 * x2 + 0.2
    return 0.35 * x1 * x1 - 0.45 * x2 - 0.3


def _sample_range(rng: random.Random, lo: float, hi: float) -> float:
    return lo + rng.random() * (hi - lo)


def _generate_task_samples(
    task_label: TaskId,
    count: int,
    seed: int,
    domain: Tuple[float, float] = (-1.0, 1.0),
) -> List[Sample]:
    rng = random.Random(seed)
    samples: List[Sample] = []
    for _ in range(count):
        x = (_sample_range(rng, domain[0], domain[1]), _sample_range(rng, domain[0], domain[1]))
        samples.append(Sample(x=x, y=evaluate_target_task(task_label, x)))
    return samples


def _generate_unlabeled_inputs(
    count: int,
    seed: int,
    domain: Tuple[float, float] = (-1.0, 1.0),
) -> List[Tuple[float, float]]:
    rng = random.Random(seed)
    return [
        (_sample_range(rng, domain[0], domain[1]), _sample_range(rng, domain[0], domain[1]))
        for _ in range(count)
    ]


def _generate_old_task_samples(old_task: OldTaskId, count: int, seed: int) -> List[Sample]:
    rng = random.Random(seed)
    x1_range = (-2.0, -1.1) if old_task == "linear_affine" else (1.1, 2.0)
    samples: List[Sample] = []
    for _ in range(count):
        x = (_sample_range(rng, x1_range[0], x1_range[1]), _sample_range(rng, -1.0, 1.0))
        samples.append(Sample(x=x, y=evaluate_old_task(old_task, x)))
    return samples


def build_dataset_bundle(task_label: TaskId = "multiply", base_seed: int = 202603) -> DatasetBundle:
    return DatasetBundle(
        task_label=task_label,
        seed=base_seed,
        teacher_train=_generate_task_samples(task_label, 1600, base_seed + 1),
        transfer_query_ab=_generate_unlabeled_inputs(1200, base_seed + 2),
        transfer_query_bc=_generate_unlabeled_inputs(1200, base_seed + 3),
        student_b_warm_start=_generate_task_samples(task_label, 24, base_seed + 4),
        student_c_warm_start=_generate_task_samples(task_label, 20, base_seed + 5),
        student_b_old_train=_generate_old_task_samples("linear_affine", 600, base_seed + 6),
        student_b_old_holdout=_generate_old_task_samples("linear_affine", 500, base_seed + 7),
        student_c_old_train=_generate_old_task_samples("radial_norm", 600, base_seed + 8),
        student_c_old_holdout=_generate_old_task_samples("radial_norm", 500, base_seed + 9),
        independent_holdout=_generate_task_samples(task_label, 1500, base_seed + 10),
    )


def load_csv_samples(csv_path: str | Path) -> List[Sample]:
    """Loads x1,x2,y CSV exported from the MNS web workbench."""
    samples: List[Sample] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            samples.append(Sample(x=(float(row["x1"]), float(row["x2"])), y=float(row["y"])))
    return samples


def build_poisoned_packet(
    source_expert_id: str,
    target_expert_id: str,
    task_label: TaskId,
    inputs: List[Tuple[float, float]],
    max_hops: int = 3,
) -> KnowledgePacket:
    """
    Constructs a syntactically valid poisoned KnowledgePacket (inverted + biased labels)
    that passes schema/checksum checks but degrades holdout accuracy to verify rollback.
    """
    created_at = datetime.now(timezone.utc).isoformat()
    packet_id = f"pkt_poison_{int(datetime.now(timezone.utc).timestamp() * 1000)}"
    samples = [
        Sample(
            x=pt,
            y=-evaluate_target_task(task_label, pt) + (0.45 if idx % 2 == 0 else -0.45),
        )
        for idx, pt in enumerate(inputs[:800])
    ]

    checksum = compute_packet_checksum(
        packet_id=packet_id,
        source_expert_id=source_expert_id,
        target_expert_id=target_expert_id,
        model_version="v0.9.9-corrupt",
        parent_knowledge_id=None,
        knowledge_type="pseudo_labels",
        task_label=task_label,
        created_at=created_at,
        hop_count=1,
        max_hops=max_hops,
        visited_experts=[source_expert_id],
        samples=samples,
    )

    return KnowledgePacket(
        packet_id=packet_id,
        source_expert_id=source_expert_id,
        target_expert_id=target_expert_id,
        model_version="v0.9.9-corrupt",
        parent_knowledge_id=None,
        provenance_chain=[
            ProvenanceEntry(
                expert_id=source_expert_id,
                packet_id=packet_id,
                model_version="v0.9.9-corrupt",
                hop=1,
                task_label=task_label,
                created_at=created_at,
                checksum=checksum,
            )
        ],
        knowledge_type="pseudo_labels",
        task_label=task_label,
        created_at=created_at,
        hop_count=1,
        max_hops=max_hops,
        visited_experts=[source_expert_id],
        samples=samples,
        checksum=checksum,
    )


class CompositeBenchmark:
    def __init__(
        self,
        calibration: List[Sample],
        holdout: List[Sample],
        regimes: List[Tuple[str, List[Sample]]],
    ) -> None:
        self.calibration = calibration
        self.holdout = holdout
        self.regimes = regimes


def build_composite_benchmark(
    task_label: TaskId = "multiply", base_seed: int = 202603
) -> CompositeBenchmark:
    cal_shared = _generate_task_samples(task_label, 60, base_seed + 501)
    cal_b_old = _generate_old_task_samples("linear_affine", 60, base_seed + 502)
    cal_c_old = _generate_old_task_samples("radial_norm", 60, base_seed + 503)

    hold_shared = _generate_task_samples(task_label, 300, base_seed + 601)
    hold_b_old = _generate_old_task_samples("linear_affine", 300, base_seed + 602)
    hold_c_old = _generate_old_task_samples("radial_norm", 300, base_seed + 603)

    return CompositeBenchmark(
        calibration=[*cal_shared, *cal_b_old, *cal_c_old],
        holdout=[*hold_shared, *hold_b_old, *hold_c_old],
        regimes=[
            (f"主任务域 ({task_label})", hold_shared),
            ("左区仿射域 (linear_affine)", hold_b_old),
            ("右区二次域 (radial_norm)", hold_c_old),
        ],
    )


def _generate_boundary_blend_samples(
    task_label: TaskId, count: int, seed: int
) -> List[Sample]:
    """
    Generates smooth transition samples across the two domain boundaries
    x1 in [-1.15, -0.85] (left affine <-> main task) and
    x1 in [0.85, 1.15] (main task <-> right quadratic) so gating strategies
    are tested on non-disjoint boundary regimes as well.
    """
    rng = random.Random(seed)
    samples: List[Sample] = []
    for i in range(count):
        x2 = _sample_range(rng, -1.0, 1.0)
        if i % 2 == 0:
            x1 = _sample_range(rng, -1.15, -0.85)
            # alpha goes 0 at x1=-1.15 (pure linear_affine) -> 1 at x1=-0.85 (pure main task)
            alpha = (x1 - (-1.15)) / 0.30
            y = (1.0 - alpha) * evaluate_old_task("linear_affine", (x1, x2)) + alpha * evaluate_target_task(
                task_label, (x1, x2)
            )
        else:
            x1 = _sample_range(rng, 0.85, 1.15)
            # alpha goes 0 at x1=0.85 (pure main task) -> 1 at x1=1.15 (pure radial_norm)
            alpha = (x1 - 0.85) / 0.30
            y = (1.0 - alpha) * evaluate_target_task(task_label, (x1, x2)) + alpha * evaluate_old_task(
                "radial_norm", (x1, x2)
            )
        samples.append(Sample(x=(x1, x2), y=y))
    return samples


def build_overlapping_composite_benchmark(
    task_label: TaskId = "multiply", base_seed: int = 202603
) -> CompositeBenchmark:
    cal_shared = _generate_task_samples(task_label, 60, base_seed + 801, domain=(-0.85, 0.85))
    cal_b_old = _generate_old_task_samples("linear_affine", 60, base_seed + 802)
    cal_c_old = _generate_old_task_samples("radial_norm", 60, base_seed + 803)
    cal_blend = _generate_boundary_blend_samples(task_label, 60, base_seed + 804)

    hold_shared = _generate_task_samples(task_label, 250, base_seed + 901, domain=(-0.85, 0.85))
    hold_b_old = _generate_old_task_samples("linear_affine", 250, base_seed + 902)
    hold_c_old = _generate_old_task_samples("radial_norm", 250, base_seed + 903)
    hold_blend = _generate_boundary_blend_samples(task_label, 250, base_seed + 904)

    return CompositeBenchmark(
        calibration=[*cal_shared, *cal_b_old, *cal_c_old, *cal_blend],
        holdout=[*hold_shared, *hold_b_old, *hold_c_old, *hold_blend],
        regimes=[
            (f"主任务核心域 ({task_label})", hold_shared),
            ("左区仿射域 (linear_affine)", hold_b_old),
            ("右区二次域 (radial_norm)", hold_c_old),
            ("边界过渡混合域 (boundary_blend)", hold_blend),
        ],
    )


def build_noisy_candidate_samples(
    task_label: TaskId = "multiply", base_seed: int = 202603
) -> List[Sample]:
    rng = random.Random(base_seed + 701)
    samples: List[Sample] = []
    for _ in range(400):
        x = (-1.0 + rng.random() * 2.0, -1.0 + rng.random() * 2.0)
        noisy_y = -0.8 * evaluate_target_task(task_label, x) + (rng.random() - 0.5) * 0.9
        samples.append(Sample(x=x, y=noisy_y))
    return samples

