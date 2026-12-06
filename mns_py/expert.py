from __future__ import annotations

import math
import random
import threading
import time
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from .crypto import compute_packet_checksum
from .mlp import CpuMlp
from .types import (
    EpochMetric,
    KnowledgePacket,
    ModelSnapshot,
    OldTaskId,
    PacketValidationResult,
    ProvenanceEntry,
    RejectionCode,
    Sample,
    TaskId,
    TransactionStats,
    TransferReport,
    ValidationCheck,
)


class ExpertNetwork:
    """
    Parameter-isolated neural expert for MNS 0.3.
    Peers never read or mutate internal model weights directly.
    """

    def __init__(
        self,
        *,
        expert_id: str,
        role: str,
        primary_task: str,
        old_task: Optional[OldTaskId] = None,
        layer_sizes: Sequence[int] = (2, 32, 32, 1),
        seed: int = 42,
    ) -> None:
        self.expert_id = expert_id
        self.role = role
        self.primary_task = primary_task
        self.old_task = old_task

        self._mlp = CpuMlp(layer_sizes=layer_sizes, seed=seed)
        self._model_version = "v1.0.0"
        self._version_minor = 0
        self._known_tasks: Set[str] = {old_task} if old_task else set()
        self._replay_buffer: List[Sample] = []
        self._accepted_packet_ids: List[str] = []
        self._packet_counter = 0
        self._tx_lock = threading.RLock()
        self._tx_stats = TransactionStats()

    @property
    def model_version(self) -> str:
        return self._model_version

    def get_transaction_stats(self) -> TransactionStats:
        with self._tx_lock:
            return TransactionStats(
                committed=self._tx_stats.committed,
                rolled_back=self._tx_stats.rolled_back,
                rejected=self._tx_stats.rejected,
                aborted_exceptions=self._tx_stats.aborted_exceptions,
            )

    @property
    def parameter_count(self) -> int:
        return self._mlp.parameter_count

    @property
    def input_dim(self) -> int:
        return self._mlp.layer_sizes[0]

    @property
    def output_dim(self) -> int:
        return self._mlp.layer_sizes[-1]

    @property
    def replay_buffer_size(self) -> int:
        return len(self._replay_buffer)

    @property
    def accepted_packet_ids(self) -> List[str]:
        return list(self._accepted_packet_ids)

    def load_old_task_memory(self, samples: Sequence[Sample]) -> None:
        self._replay_buffer = [Sample(x=(s.x[0], s.x[1]), y=s.y) for s in samples]

    def train_local(
        self,
        samples: Sequence[Sample],
        epochs: int,
        learning_rate: float = 0.014,
        seed: int = 1001,
        holdout_for_curve: Optional[Sequence[Sample]] = None,
        lr_decay: str = "cosine",
    ) -> List[EpochMetric]:
        def _eval_cb(epoch: int, _loss: float) -> Optional[Dict[str, float]]:
            if holdout_for_curve and (epoch == 1 or epoch == epochs or epoch % 10 == 0):
                return {"new_task_mse": self._mlp.evaluate_mse(holdout_for_curve)}
            return None

        return self._mlp.fit(
            samples,
            epochs=epochs,
            batch_size=64,
            learning_rate=learning_rate,
            seed=seed,
            on_evaluate_epoch=_eval_cb if holdout_for_curve else None,
            lr_decay=lr_decay,
        )

    def predict(self, x: Sequence[float]) -> float:
        # Lock-free read of the atomically-swapped live MLP reference
        live_mlp = self._mlp
        return live_mlp.predict(x)

    def evaluate_mse(self, samples: Sequence[Sample]) -> float:
        live_mlp = self._mlp
        return live_mlp.evaluate_mse(samples)

    def create_snapshot(self) -> ModelSnapshot:
        weights, biases = self._mlp.export_parameters()
        return ModelSnapshot(
            weights=weights,
            biases=biases,
            model_version=self._model_version,
            known_tasks=sorted(self._known_tasks),
            created_at=datetime.now(timezone.utc).isoformat(),
        )

    def restore_snapshot(self, snapshot: ModelSnapshot) -> None:
        self._mlp.import_parameters(snapshot.weights, snapshot.biases)
        self._model_version = snapshot.model_version
        self._known_tasks = set(snapshot.known_tasks)

    def emit_knowledge_packet(
        self,
        *,
        target_expert_id: str,
        task_label: TaskId,
        query_inputs: Sequence[Tuple[float, float]],
        max_hops: int,
        parent_packet: Optional[KnowledgePacket] = None,
    ) -> KnowledgePacket:
        self._packet_counter += 1
        created_at = datetime.now(timezone.utc).isoformat()
        packet_id = f"pkt_{self.expert_id}_to_{target_expert_id}_{self._packet_counter}"

        hop_count = parent_packet.hop_count + 1 if parent_packet else 1
        if parent_packet:
            visited = list(dict.fromkeys([*parent_packet.visited_experts, self.expert_id]))
            eff_max_hops = min(parent_packet.max_hops, max_hops)
            parent_id: Optional[str] = parent_packet.packet_id
        else:
            visited = [self.expert_id]
            eff_max_hops = max_hops
            parent_id = None

        preds = self._mlp.predict_batch(query_inputs)
        samples = [Sample(x=(pt[0], pt[1]), y=y_hat) for pt, y_hat in zip(query_inputs, preds)]

        checksum = compute_packet_checksum(
            packet_id=packet_id,
            source_expert_id=self.expert_id,
            target_expert_id=target_expert_id,
            model_version=self._model_version,
            parent_knowledge_id=parent_id,
            knowledge_type="pseudo_labels",
            task_label=task_label,
            created_at=created_at,
            hop_count=hop_count,
            max_hops=eff_max_hops,
            visited_experts=visited,
            samples=samples,
        )

        entry = ProvenanceEntry(
            expert_id=self.expert_id,
            packet_id=packet_id,
            model_version=self._model_version,
            hop=hop_count,
            task_label=task_label,
            created_at=created_at,
            checksum=checksum,
        )
        chain = [*parent_packet.provenance_chain, entry] if parent_packet else [entry]

        return KnowledgePacket(
            packet_id=packet_id,
            source_expert_id=self.expert_id,
            target_expert_id=target_expert_id,
            model_version=self._model_version,
            parent_knowledge_id=parent_id,
            provenance_chain=chain,
            knowledge_type="pseudo_labels",
            task_label=task_label,
            created_at=created_at,
            hop_count=hop_count,
            max_hops=eff_max_hops,
            visited_experts=visited,
            samples=samples,
            checksum=checksum,
        )

    def validate_knowledge_packet(
        self,
        packet: KnowledgePacket,
        expected_task: Optional[TaskId] = None,
    ) -> PacketValidationResult:
        checks: List[ValidationCheck] = []

        # 1. 收件人匹配
        recipient_ok = packet.target_expert_id == self.expert_id
        checks.append(
            ValidationCheck(
                name="收件人匹配",
                passed=recipient_ok,
                detail=(
                    f"目标专家匹配 {self.expert_id}"
                    if recipient_ok
                    else f"预期收件人 {self.expert_id}，实际为 {packet.target_expert_id}"
                ),
                code=None if recipient_ok else "RECIPIENT_MISMATCH",
            )
        )

        # 2. 知识类型与任务匹配
        type_ok = packet.knowledge_type in (
            "pseudo_labels",
            "supervised_samples",
            "reasoning_trace",
        )
        task_ok = (packet.task_label == expected_task) if expected_task else bool(packet.task_label)
        checks.append(
            ValidationCheck(
                name="知识类型与任务匹配",
                passed=type_ok and task_ok,
                detail=(
                    f"{packet.knowledge_type} · 任务 {packet.task_label}"
                    if (type_ok and task_ok)
                    else f"非法类型 ({packet.knowledge_type}) 或任务 ({packet.task_label})"
                ),
                code=None if (type_ok and task_ok) else "INVALID_TYPE_OR_TASK",
            )
        )

        # 3. 输入结构与样本数量
        count_ok = isinstance(packet.samples, (list, tuple)) and 20 <= len(packet.samples) <= 10000
        dim_ok = count_ok and all(
            len(s.x) == 2 and isinstance(s.y, (int, float)) for s in packet.samples
        )
        checks.append(
            ValidationCheck(
                name="输入结构与样本数",
                passed=count_ok and dim_ok,
                detail=(
                    f"{len(packet.samples)} 条有效二维样本"
                    if (count_ok and dim_ok)
                    else f"样本数量 ({len(packet.samples) if packet.samples else 0}) 或向量维度不合法"
                ),
                code=None if (count_ok and dim_ok) else "INVALID_STRUCTURE",
            )
        )

        # 4. 数值有效性及范围
        finite_ok = dim_ok
        range_ok = dim_ok
        if dim_ok:
            for s in packet.samples:
                if not (math.isfinite(s.x[0]) and math.isfinite(s.x[1]) and math.isfinite(s.y)):
                    finite_ok = False
                    break
                if abs(s.x[0]) > 1.25 or abs(s.x[1]) > 1.25 or abs(s.y) > 3.0:
                    range_ok = False
                    break
        checks.append(
            ValidationCheck(
                name="数值有效性及范围",
                passed=finite_ok and range_ok,
                detail=(
                    "输入均在 [-1.25, 1.25]，目标均在 [-3.0, 3.0]"
                    if (finite_ok and range_ok)
                    else ("包含 NaN 或 Infinity 非法数值" if not finite_ok else "样本数值超出允许作用域边界")
                ),
                code=None if (finite_ok and range_ok) else "INVALID_NUMERIC_OR_RANGE",
            )
        )

        # 5. 样本重复率检查
        dup_ok = False
        dup_ratio = 1.0
        if dim_ok and len(packet.samples) > 0:
            seen = {f"{s.x[0]:.5f}_{s.x[1]:.5f}" for s in packet.samples}
            dup_ratio = 1.0 - len(seen) / len(packet.samples)
            dup_ok = dup_ratio <= 0.15
        checks.append(
            ValidationCheck(
                name="样本重复率检查",
                passed=dup_ok,
                detail=f"重复率 {dup_ratio * 100:.2f}%（阈值 ≤ 15.00%）",
                code=None if dup_ok else "EXCESSIVE_DUPLICATES",
            )
        )

        # 6. SHA-256 内容校验和完整性
        recomputed = (
            compute_packet_checksum(
                packet_id=packet.packet_id,
                source_expert_id=packet.source_expert_id,
                target_expert_id=packet.target_expert_id,
                model_version=packet.model_version,
                parent_knowledge_id=packet.parent_knowledge_id,
                knowledge_type=packet.knowledge_type,
                task_label=packet.task_label,
                created_at=packet.created_at,
                hop_count=packet.hop_count,
                max_hops=packet.max_hops,
                visited_experts=packet.visited_experts,
                samples=packet.samples,
                reasoning_traces=packet.reasoning_traces,
            )
            if dim_ok
            else ""
        )
        checksum_ok = bool(recomputed) and recomputed == packet.checksum
        checks.append(
            ValidationCheck(
                name="内容校验和完整性",
                passed=checksum_ok,
                detail=(
                    f"SHA-256 校验通过 ({packet.checksum[:12]}...)"
                    if checksum_ok
                    else "校验和不匹配 — 知识包内容已被修改或损坏"
                ),
                code=None if checksum_ok else "CHECKSUM_MISMATCH",
            )
        )

        # 7. 跳数限制与环路保护
        hop_limit_ok = 1 <= packet.hop_count <= packet.max_hops
        no_cycle_ok = self.expert_id not in packet.visited_experts
        not_dup_pkt = packet.packet_id not in self._accepted_packet_ids
        provenance_ok = (
            isinstance(packet.provenance_chain, (list, tuple))
            and len(packet.provenance_chain) == packet.hop_count
            and (
                packet.parent_knowledge_id is None
                if packet.hop_count == 1
                else bool(packet.parent_knowledge_id)
            )
        )
        guard_ok = hop_limit_ok and no_cycle_ok and not_dup_pkt and provenance_ok
        guard_code: Optional[RejectionCode] = None
        if guard_ok:
            guard_detail = (
                f"第 {packet.hop_count}/{packet.max_hops} 跳，"
                f"无环路径 [{' -> '.join(packet.visited_experts)}]"
            )
        elif not hop_limit_ok:
            guard_detail = f"跳数 {packet.hop_count} 超过上限 maxHops {packet.max_hops}"
            guard_code = "HOP_LIMIT_EXCEEDED"
        elif not no_cycle_ok:
            guard_detail = f"检测到路由环路：{self.expert_id} 已在 visitedExperts 中"
            guard_code = "ROUTING_CYCLE"
        elif not not_dup_pkt:
            guard_detail = f"知识包 {packet.packet_id} 已处理过"
            guard_code = "DUPLICATE_PACKET"
        else:
            guard_detail = "来源链元数据不完整"
            guard_code = "INVALID_PROVENANCE"

        checks.append(
            ValidationCheck(
                name="跳数限制与环路保护",
                passed=guard_ok,
                detail=guard_detail,
                code=guard_code,
            )
        )

        # 8. 思维链轨迹完整性（仅 knowledge_type == "reasoning_trace" 时强制校验）
        if packet.knowledge_type == "reasoning_trace":
            traces = packet.reasoning_traces
            traces_aligned = (
                isinstance(traces, (list, tuple))
                and len(traces) == len(packet.samples)
                and len(traces) > 0
            )
            steps_ok = traces_aligned
            consistency_ok = traces_aligned
            if traces_aligned and traces is not None:
                for tr, samp in zip(traces, packet.samples):
                    if len(tr.steps) < 2 or not tr.all_steps_verified:
                        steps_ok = False
                        break
                    for st in tr.steps:
                        if not (math.isfinite(st.final_value) and abs(st.final_value) <= 3.0):
                            steps_ok = False
                            break
                    if not steps_ok:
                        break
                    if abs(tr.final_output - samp.y) > 1e-4:
                        consistency_ok = False
                        break

            trace_ok = traces_aligned and steps_ok and consistency_ok
            if trace_ok:
                trace_detail = (
                    f"{len(traces or [])} 条已校验思维链轨迹"
                    f"（每条 {len(traces[0].steps) if traces else 0} 步，终值与样本一致）"
                )
            elif not traces_aligned:
                trace_detail = "思维链轨迹缺失或数量与样本数不匹配"
            elif not steps_ok:
                trace_detail = "存在未通过步级契约校验或数值越界的中间步骤"
            else:
                trace_detail = "思维链终值与样本标签 y 不一致"

            checks.append(
                ValidationCheck(
                    name="思维链轨迹完整性",
                    passed=trace_ok,
                    detail=trace_detail,
                    code=None if trace_ok else "INVALID_REASONING_TRACE",
                )
            )

        failed = next((c for c in checks if not c.passed), None)
        return PacketValidationResult(
            valid=failed is None,
            checks=checks,
            rejection_reason=f"{failed.name}：{failed.detail}" if failed else None,
            rejection_code=failed.code if failed else None,
        )

    def receive_and_learn(
        self,
        packet: KnowledgePacket,
        *,
        new_task_holdout: Sequence[Sample],
        old_task_holdout: Optional[Sequence[Sample]],
        epochs: int,
        replay_enabled: bool,
        replay_ratio: float,
        max_forgetting_ratio: float,
        forgetting_abs_tolerance: float,
        min_improvement_ratio: float,
        lr_decay: str = "cosine",
        seed: int = 4242,
        on_epoch_hook: Optional[Callable[[int, float], None]] = None,
    ) -> TransferReport:
        """
        MNS 0.6 Transactional Copy-on-Write Knowledge Assimilation:
        - Serializes concurrent updates via self._tx_lock while keeping predict() lock-free.
        - Trains exclusively on an isolated staging replica (staging_mlp = self._mlp.clone());
          the live model is never mutated mid-training.
        - Atomically swaps self._mlp = staging_mlp only after holdout & forgetting checks pass.
        - Any validation failure, holdout regression, or mid-training exception discards the
          staging replica and leaves live weights & version untouched.
        """
        t0 = time.perf_counter()
        with self._tx_lock:
            validation = self.validate_knowledge_packet(packet)
            live_mlp = self._mlp

            new_mse_before = live_mlp.evaluate_mse(new_task_holdout)
            old_mse_before = (
                live_mlp.evaluate_mse(old_task_holdout)
                if old_task_holdout and len(old_task_holdout) > 0
                else None
            )

            now_iso = datetime.now(timezone.utc).isoformat()
            rep_id = f"rep_{int(time.time() * 1000)}_{random.randint(1000, 9999)}"

            if not validation.valid:
                self._tx_stats.rejected += 1
                return TransferReport(
                    id=rep_id,
                    timestamp=now_iso,
                    packet_id=packet.packet_id,
                    parent_knowledge_id=packet.parent_knowledge_id,
                    source_expert_id=packet.source_expert_id,
                    target_expert_id=packet.target_expert_id,
                    task_label=packet.task_label,
                    hop_count=packet.hop_count,
                    max_hops=packet.max_hops,
                    provenance_chain=list(packet.provenance_chain),
                    sample_count=len(packet.samples) if packet.samples else 0,
                    replay_sample_count=0,
                    replay_ratio=replay_ratio if replay_enabled else 0.0,
                    outcome="REJECTED_VALIDATION",
                    validation=validation,
                    new_task_mse_before=new_mse_before,
                    new_task_mse_after=new_mse_before,
                    new_task_improvement_pct=0.0,
                    old_task_mse_before=old_mse_before,
                    old_task_mse_after=old_mse_before,
                    old_task_drift_ratio=0.0,
                    rollback_reason=validation.rejection_reason,
                    epoch_curve=[],
                    duration_ms=int((time.perf_counter() - t0) * 1000),
                )

            # 2. Create isolated staging replica (never mutates live self._mlp during training)
            staging_mlp = live_mlp.clone()

            # 3. Replay mixed training batch
            rng = random.Random(seed)
            replay_samples: List[Sample] = []
            if replay_enabled and len(self._replay_buffer) > 0 and replay_ratio > 0:
                target_replay = max(
                    1,
                    round((len(packet.samples) * replay_ratio) / max(0.05, 1.0 - replay_ratio)),
                )
                replay_samples = [rng.choice(self._replay_buffer) for _ in range(target_replay)]

            mixed_train = [*packet.samples, *replay_samples]

            def _eval_cb(epoch: int, loss: float) -> Optional[Dict[str, float]]:
                if on_epoch_hook is not None:
                    on_epoch_hook(epoch, loss)
                if epoch == 1 or epoch == epochs or epoch % 8 == 0:
                    extra: Dict[str, float] = {
                        "new_task_mse": staging_mlp.evaluate_mse(new_task_holdout)
                    }
                    if old_task_holdout and len(old_task_holdout) > 0:
                        extra["old_task_mse"] = staging_mlp.evaluate_mse(old_task_holdout)
                    return extra
                return None

            try:
                epoch_curve = staging_mlp.fit(
                    mixed_train,
                    epochs=epochs,
                    batch_size=64,
                    learning_rate=0.012,
                    seed=seed + 7,
                    on_evaluate_epoch=_eval_cb,
                    lr_decay=lr_decay,
                )
            except Exception as exc:
                # Staging replica discarded; live self._mlp & version remain completely untouched
                self._tx_stats.aborted_exceptions += 1
                self._tx_stats.rolled_back += 1
                return TransferReport(
                    id=rep_id,
                    timestamp=now_iso,
                    packet_id=packet.packet_id,
                    parent_knowledge_id=packet.parent_knowledge_id,
                    source_expert_id=packet.source_expert_id,
                    target_expert_id=packet.target_expert_id,
                    task_label=packet.task_label,
                    hop_count=packet.hop_count,
                    max_hops=packet.max_hops,
                    provenance_chain=list(packet.provenance_chain),
                    sample_count=len(packet.samples),
                    replay_sample_count=len(replay_samples),
                    replay_ratio=replay_ratio if replay_enabled else 0.0,
                    outcome="ROLLED_BACK",
                    validation=validation,
                    new_task_mse_before=new_mse_before,
                    new_task_mse_after=new_mse_before,
                    new_task_improvement_pct=0.0,
                    old_task_mse_before=old_mse_before,
                    old_task_mse_after=old_mse_before,
                    old_task_drift_ratio=0.0,
                    rollback_reason=f"训练中途异常中止（事务已回滚，主模型未受影响）：{exc}",
                    epoch_curve=[],
                    duration_ms=int((time.perf_counter() - t0) * 1000),
                )

            # 4. Evaluate staging replica on independent holdouts
            new_mse_after = staging_mlp.evaluate_mse(new_task_holdout)
            old_mse_after = (
                staging_mlp.evaluate_mse(old_task_holdout)
                if old_task_holdout and len(old_task_holdout) > 0
                else None
            )
            new_improvement_pct = (
                ((new_mse_before - new_mse_after) / new_mse_before) * 100.0
                if new_mse_before > 0
                else 0.0
            )

            improved_enough = new_mse_after <= new_mse_before * (1.0 - min_improvement_ratio)
            old_within_threshold = True
            old_drift_ratio: Optional[float] = None
            if old_mse_before is not None and old_mse_after is not None:
                old_drift_ratio = (
                    (old_mse_after - old_mse_before) / old_mse_before
                    if old_mse_before > 1e-9
                    else 0.0
                )
                allowed_old = (
                    old_mse_before * (1.0 + max_forgetting_ratio) + forgetting_abs_tolerance
                )
                old_within_threshold = old_mse_after <= allowed_old

            # 5. Atomic Commit or Discard Staging Replica
            if not improved_enough or not old_within_threshold:
                self._tx_stats.rolled_back += 1
                reasons: List[str] = []
                if not improved_enough:
                    reasons.append(
                        f"新任务 MSE 未达改善阈值 ({new_mse_before:.5f} -> {new_mse_after:.5f})"
                    )
                if (
                    not old_within_threshold
                    and old_mse_before is not None
                    and old_mse_after is not None
                ):
                    reasons.append(
                        f"旧任务遗忘幅度超过阈值 ({old_mse_before:.5f} -> {old_mse_after:.5f})"
                    )

                return TransferReport(
                    id=rep_id,
                    timestamp=now_iso,
                    packet_id=packet.packet_id,
                    parent_knowledge_id=packet.parent_knowledge_id,
                    source_expert_id=packet.source_expert_id,
                    target_expert_id=packet.target_expert_id,
                    task_label=packet.task_label,
                    hop_count=packet.hop_count,
                    max_hops=packet.max_hops,
                    provenance_chain=list(packet.provenance_chain),
                    sample_count=len(packet.samples),
                    replay_sample_count=len(replay_samples),
                    replay_ratio=replay_ratio if replay_enabled else 0.0,
                    outcome="ROLLED_BACK",
                    validation=validation,
                    new_task_mse_before=new_mse_before,
                    new_task_mse_after=new_mse_after,
                    new_task_improvement_pct=new_improvement_pct,
                    old_task_mse_before=old_mse_before,
                    old_task_mse_after=old_mse_after,
                    old_task_drift_ratio=old_drift_ratio,
                    rollback_reason="; ".join(reasons),
                    epoch_curve=epoch_curve,
                    duration_ms=int((time.perf_counter() - t0) * 1000),
                )

            # Atomic commit of verified staging replica
            self._mlp = staging_mlp
            self._version_minor += 1
            self._model_version = f"v1.{self._version_minor}.0"
            self._known_tasks.add(packet.task_label)
            self._accepted_packet_ids.append(packet.packet_id)
            self._tx_stats.committed += 1

            return TransferReport(
                id=rep_id,
                timestamp=now_iso,
                packet_id=packet.packet_id,
                parent_knowledge_id=packet.parent_knowledge_id,
                source_expert_id=packet.source_expert_id,
                target_expert_id=packet.target_expert_id,
                task_label=packet.task_label,
                hop_count=packet.hop_count,
                max_hops=packet.max_hops,
                provenance_chain=list(packet.provenance_chain),
                sample_count=len(packet.samples),
                replay_sample_count=len(replay_samples),
                replay_ratio=replay_ratio if replay_enabled else 0.0,
                outcome="ACCEPTED",
                validation=validation,
                new_task_mse_before=new_mse_before,
                new_task_mse_after=new_mse_after,
                new_task_improvement_pct=new_improvement_pct,
                old_task_mse_before=old_mse_before,
                old_task_mse_after=old_mse_after,
                old_task_drift_ratio=old_drift_ratio,
                rollback_reason=None,
                epoch_curve=epoch_curve,
                duration_ms=int((time.perf_counter() - t0) * 1000),
            )
