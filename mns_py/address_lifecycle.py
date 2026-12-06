from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .address_cot import AddressCotExecutor, AddressCotResult
from .address_dataset import (
    AddressDatasetRecord,
    PoisonedAddressRecord,
    evaluate_m2_by_group,
    has_illegal_bioes_sequence,
)
from .address_ensemble import AddressInferenceStrategy, AddressMultiExpertEngine
from .address_gazetteer import AddressGazetteer, load_address_gazetteer
from .address_schema import (
    BIOES_TAGS,
    TAG_TO_ID,
    AddressEvalReport,
    AddressExample,
    AddressSpan,
    ScriptLabel,
    bioes_to_spans,
    spans_to_bioes,
    tokenize_address,
)
from .address_tagger import AddressSequenceTagger, emit_sequence_knowledge_packet
from .crypto import compute_packet_checksum
from .ed25519_auth import (
    PacketSignatureEnvelope,
    TrustedKeyRegistry,
    verify_knowledge_packet_signature,
)
from .types import (
    KnowledgePacket,
    PacketValidationResult,
    ProvenanceEntry,
    RejectionCode,
    SequenceKnowledgeSample,
    ValidationCheck,
)


@dataclass
class AddressTransferResult:
    packet_id: str
    source_expert_id: str
    target_expert_id: str
    status: str  # "ACCEPTED" | "REJECTED_VALIDATION" | "ROLLED_BACK"
    rejection_code: Optional[RejectionCode]
    validation_passed: bool
    pre_target_f1: float
    post_target_f1: float
    pre_old_f1: float
    post_old_f1: float
    old_forgetting: float
    probe_max_diff: float
    replay_used: bool
    replay_count: int
    version_before: str
    version_after: str
    reason: str
    duration_ms: float


@dataclass
class AddressEdgeState:
    edge_id: str
    expert_id: str
    script: ScriptLabel
    weight: float = 0.60
    active: bool = True
    total_calls: int = 0
    success_count: int = 0
    failure_count: int = 0
    pruned_at_step: Optional[int] = None


@dataclass
class AddressEmaFeedbackReport:
    probe_count: int
    steady_count: int
    probe_backtrack_rate: float
    steady_backtrack_rate: float
    probe_avg_calls: float
    steady_avg_calls: float
    probe_macro_f1: float
    steady_macro_f1: float
    pruned_edges: List[str]
    edges: Dict[str, AddressEdgeState]


def build_poisoned_sequence_packet(
    *,
    source_expert_id: str,
    target_expert_id: str,
    poisoned_records: Sequence[PoisonedAddressRecord],
    contract_id: str = "mns.address_bioes.v2",
    packet_id: Optional[str] = None,
    tamper_checksum: bool = False,
) -> KnowledgePacket:
    """
    Wraps M2 adversarial poisoned annotations into an immutable `KnowledgePacket`
    (`sequence_pseudo_labels`) to test M5 validation rejection & Copy-on-Write rollback.
    """
    created_at = datetime.now(timezone.utc).isoformat()
    pid = packet_id or f"pkt_poison_{source_expert_id}_to_{target_expert_id}"
    seq_samples = tuple(
        SequenceKnowledgeSample(
            text=rec.text,
            tokens=tuple(rec.tokens),
            token_tags=tuple(rec.poisoned_tags),
            token_probs=None,
        )
        for rec in poisoned_records
    )
    checksum = compute_packet_checksum(
        packet_id=pid,
        source_expert_id=source_expert_id,
        target_expert_id=target_expert_id,
        model_version="v1.0.0-poison",
        parent_knowledge_id=None,
        knowledge_type="sequence_pseudo_labels",
        task_label=contract_id,
        created_at=created_at,
        hop_count=1,
        max_hops=3,
        visited_experts=[source_expert_id],
        samples=[],
        sequence_samples=seq_samples,
    )
    if tamper_checksum:
        checksum = ("0" if checksum[0] != "0" else "1") + checksum[1:]

    return KnowledgePacket(
        packet_id=pid,
        source_expert_id=source_expert_id,
        target_expert_id=target_expert_id,
        model_version="v1.0.0-poison",
        parent_knowledge_id=None,
        provenance_chain=(
            ProvenanceEntry(
                expert_id=source_expert_id,
                packet_id=pid,
                model_version="v1.0.0-poison",
                hop=1,
                task_label=contract_id,
                created_at=created_at,
                checksum=checksum,
            ),
        ),
        knowledge_type="sequence_pseudo_labels",
        task_label=contract_id,
        created_at=created_at,
        hop_count=1,
        max_hops=3,
        visited_experts=(source_expert_id,),
        samples=(),
        checksum=checksum,
        sequence_samples=seq_samples,
    )


def emit_cot_sequence_knowledge_packet(
    *,
    cot_teacher: AddressCotExecutor,
    source_expert_id: str,
    target_expert_id: str,
    query_texts: Sequence[str],
    packet_id: Optional[str] = None,
    max_hops: int = 3,
    soft_label_smoothing: float = 0.04,
) -> KnowledgePacket:
    """
    Runs the 4-step Address CoT Teacher on unlabeled `query_texts` and packages the
    repaired, hierarchy-verified BIOES trajectories into an immutable SHA-256
    `KnowledgePacket(knowledge_type="sequence_pseudo_labels")` for edge student distillation.
    """
    created_at = datetime.now(timezone.utc).isoformat()
    pid = packet_id or f"pkt_cot_addr_{source_expert_id}_to_{target_expert_id}_1"
    num_classes = len(BIOES_TAGS)
    eps = max(0.0, min(0.15, soft_label_smoothing))

    seq_samples: List[SequenceKnowledgeSample] = []
    for raw_text in query_texts:
        res = cot_teacher.parse(raw_text)
        # Convert CoT-verified hard tags into label-smoothed probability targets so the
        # lightweight student benefits from calibrated cross-entropy distillation
        probs_rows: List[Tuple[float, ...]] = []
        off = eps / max(1, num_classes - 1)
        on = 1.0 - eps
        for tag in res.tags:
            tid = TAG_TO_ID[tag]
            row = [off] * num_classes
            row[tid] = on
            probs_rows.append(tuple(row))
        seq_samples.append(
            SequenceKnowledgeSample(
                text=res.raw_text,
                tokens=tuple(t.text for t in res.tokens),
                token_tags=tuple(res.tags),
                token_probs=tuple(probs_rows),
            )
        )

    contract_id = cot_teacher.engine.contract.contract_id
    checksum = compute_packet_checksum(
        packet_id=pid,
        source_expert_id=source_expert_id,
        target_expert_id=target_expert_id,
        model_version="v4.0.0-cot",
        parent_knowledge_id=None,
        knowledge_type="sequence_pseudo_labels",
        task_label=contract_id,
        created_at=created_at,
        hop_count=1,
        max_hops=max_hops,
        visited_experts=[source_expert_id],
        samples=[],
        sequence_samples=seq_samples,
    )
    return KnowledgePacket(
        packet_id=pid,
        source_expert_id=source_expert_id,
        target_expert_id=target_expert_id,
        model_version="v4.0.0-cot",
        parent_knowledge_id=None,
        provenance_chain=(
            ProvenanceEntry(
                expert_id=source_expert_id,
                packet_id=pid,
                model_version="v4.0.0-cot",
                hop=1,
                task_label=contract_id,
                created_at=created_at,
                checksum=checksum,
            ),
        ),
        knowledge_type="sequence_pseudo_labels",
        task_label=contract_id,
        created_at=created_at,
        hop_count=1,
        max_hops=max_hops,
        visited_experts=(source_expert_id,),
        samples=(),
        checksum=checksum,
        sequence_samples=tuple(seq_samples),
    )


class AddressTransferGuard:
    """
    M5 Controlled Transactional Receiver for `AddressSequenceTagger` students:
      - 7-item immutable packet verification (recipient, type, contract, hop/cycle,
        idempotency, SHA-256 checksum, and BIOES transition legality);
      - Copy-on-Write staging replica training with Replay memory mixing;
      - Dual holdout gate (target gain + old-task retention) with atomic commit or
        bit-exact rollback (zero mutation on poisoned or forgetting updates).
    """

    def __init__(
        self,
        *,
        min_target_gain: float = 0.02,
        max_old_forgetting: float = 0.05,
        max_slot_drop: float = 0.15,
        min_core_slot_f1: float = 0.15,
        min_acceptable_target_f1: float = 0.70,
        trusted_keys: Optional[TrustedKeyRegistry] = None,
        require_signature: bool = False,
    ) -> None:
        self.min_target_gain = min_target_gain
        self.max_old_forgetting = max_old_forgetting
        self.max_slot_drop = max_slot_drop
        self.min_core_slot_f1 = min_core_slot_f1
        self.min_acceptable_target_f1 = min_acceptable_target_f1
        self.trusted_keys = trusted_keys
        self.require_signature = require_signature
        self._accepted_ids: Dict[str, Set[str]] = {}

    def validate_sequence_packet(
        self,
        student: AddressSequenceTagger,
        packet: KnowledgePacket,
        signature_envelope: Optional[PacketSignatureEnvelope] = None,
    ) -> PacketValidationResult:
        checks: List[ValidationCheck] = []
        accepted = self._accepted_ids.setdefault(student.expert_id, set())

        if packet.packet_id in accepted:
            return PacketValidationResult(
                valid=False,
                checks=[ValidationCheck("幂等重放防护", False, f"重复包 {packet.packet_id}", "DUPLICATE_PACKET")],
                rejection_reason=f"重复知识包: {packet.packet_id}",
                rejection_code="DUPLICATE_PACKET",
            )

        if packet.target_expert_id != student.expert_id:
            return PacketValidationResult(
                valid=False,
                checks=[ValidationCheck("收件人匹配", False, f"expected={student.expert_id}, got={packet.target_expert_id}", "RECIPIENT_MISMATCH")],
                rejection_reason="收件人不匹配",
                rejection_code="RECIPIENT_MISMATCH",
            )
        checks.append(ValidationCheck("收件人匹配", True, student.expert_id))

        if packet.knowledge_type != "sequence_pseudo_labels":
            return PacketValidationResult(
                valid=False,
                checks=checks + [ValidationCheck("知识类型", False, f"unsupported={packet.knowledge_type}", "INVALID_TYPE_OR_TASK")],
                rejection_reason="知识包类型不支持序列标注迁移",
                rejection_code="INVALID_TYPE_OR_TASK",
            )
        checks.append(ValidationCheck("知识类型", True, packet.knowledge_type))

        if packet.task_label != student.contract.contract_id:
            return PacketValidationResult(
                valid=False,
                checks=checks + [ValidationCheck("契约匹配", False, f"expected={student.contract.contract_id}, got={packet.task_label}", "INVALID_TYPE_OR_TASK")],
                rejection_reason="地址契约不匹配",
                rejection_code="INVALID_TYPE_OR_TASK",
            )
        checks.append(ValidationCheck("契约匹配", True, packet.task_label))

        if packet.hop_count > packet.max_hops:
            return PacketValidationResult(
                valid=False,
                checks=checks + [ValidationCheck("跳数限制", False, f"hop={packet.hop_count}/{packet.max_hops}", "HOP_LIMIT_EXCEEDED")],
                rejection_reason="跳数超限",
                rejection_code="HOP_LIMIT_EXCEEDED",
            )
        if student.expert_id in packet.visited_experts:
            return PacketValidationResult(
                valid=False,
                checks=checks + [ValidationCheck("路由环路", False, f"{student.expert_id} already visited", "ROUTING_CYCLE")],
                rejection_reason="检测到路由环路",
                rejection_code="ROUTING_CYCLE",
            )
        checks.append(ValidationCheck("跳数与环路", True, f"hop={packet.hop_count}/{packet.max_hops}"))

        expected_cs = compute_packet_checksum(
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
            sequence_samples=packet.sequence_samples,
        )
        if expected_cs != packet.checksum:
            return PacketValidationResult(
                valid=False,
                checks=checks + [ValidationCheck("SHA-256 校验和", False, "校验和不匹配", "CHECKSUM_MISMATCH")],
                rejection_reason="知识包校验和被篡改",
                rejection_code="CHECKSUM_MISMATCH",
            )
        checks.append(ValidationCheck("SHA-256 校验和", True, packet.checksum[:12]))

        seq_samples = packet.sequence_samples or ()
        if len(seq_samples) == 0:
            return PacketValidationResult(
                valid=False,
                checks=checks + [ValidationCheck("序列样本非空", False, "empty", "INVALID_STRUCTURE")],
                rejection_reason="序列样本为空",
                rejection_code="INVALID_STRUCTURE",
            )

        for s in seq_samples:
            if len(s.tokens) == 0 or len(s.tokens) != len(s.token_tags):
                return PacketValidationResult(
                    valid=False,
                    checks=checks + [ValidationCheck("词元/标签对齐", False, "length mismatch", "INVALID_STRUCTURE")],
                    rejection_reason="词元与标签长度不一致",
                    rejection_code="INVALID_STRUCTURE",
                )
            if any(t not in TAG_TO_ID for t in s.token_tags) or has_illegal_bioes_sequence(s.token_tags):
                return PacketValidationResult(
                    valid=False,
                    checks=checks + [ValidationCheck("BIOES 合法转移校验", False, f"illegal BIOES in '{s.text[:20]}'", "INVALID_STRUCTURE")],
                    rejection_reason="检测到非法 BIOES 标签转移（投毒拦截）",
                    rejection_code="INVALID_STRUCTURE",
                )
        checks.append(ValidationCheck("BIOES 合法转移校验", True, f"{len(seq_samples)} 条全部合法"))

        # Optional MNS 1.0 Ed25519 sender identity authentication (distinct from SHA-256 integrity)
        if self.require_signature or signature_envelope is not None:
            if self.trusted_keys is None:
                return PacketValidationResult(
                    valid=False,
                    checks=checks + [ValidationCheck("Ed25519 发送者验签", False, "未配置受信公钥表", "INVALID_PROVENANCE")],
                    rejection_reason="未配置 TrustedKeyRegistry",
                    rejection_code="INVALID_PROVENANCE",
                )
            sig_res = verify_knowledge_packet_signature(packet, signature_envelope, self.trusted_keys)
            if not sig_res.valid:
                return PacketValidationResult(
                    valid=False,
                    checks=checks + [ValidationCheck("Ed25519 发送者验签", False, sig_res.reason, "INVALID_PROVENANCE")],
                    rejection_reason=f"[{sig_res.code}] {sig_res.reason}",
                    rejection_code="INVALID_PROVENANCE",
                )
            checks.append(ValidationCheck("Ed25519 发送者验签", True, f"signer={packet.source_expert_id}"))

        return PacketValidationResult(valid=True, checks=checks, rejection_reason=None, rejection_code=None)

    def _eval_report(
        self, tagger: AddressSequenceTagger, records: Sequence[AddressDatasetRecord]
    ) -> Optional[AddressEvalReport]:
        if not records:
            return None
        preds = [tagger.parse(r.example.text, use_viterbi=True).tags for r in records]
        ov: AddressEvalReport = evaluate_m2_by_group(records, preds)["overall"]  # type: ignore[assignment]
        return ov

    def _probe_max_diff(
        self,
        before_probs: Sequence[Sequence[Sequence[float]]],
        tagger: AddressSequenceTagger,
        probe_texts: Sequence[str],
    ) -> float:
        max_d = 0.0
        for p_before, text in zip(before_probs, probe_texts):
            _, p_after = tagger.predict_token_probs(text)
            for r1, r2 in zip(p_before, p_after):
                for a, b in zip(r1, r2):
                    d = abs(a - b)
                    if d > max_d:
                        max_d = d
        return max_d

    def _bump_version(self, ver: str) -> str:
        parts = ver.lstrip("v").split(".")
        if len(parts) == 3 and all(p.isdigit() for p in parts):
            return f"v{parts[0]}.{int(parts[1]) + 1}.0"
        return f"{ver}+1"

    def receive_and_learn(
        self,
        *,
        student: AddressSequenceTagger,
        packet: KnowledgePacket,
        target_eval_records: Sequence[AddressDatasetRecord],
        old_eval_records: Sequence[AddressDatasetRecord] = (),
        replay_examples: Sequence[AddressExample] = (),
        enable_replay: bool = True,
        replay_oversample: int = 2,
        epochs: int = 16,
        batch_size: int = 48,
        learning_rate: float = 0.008,
        seed: int = 202605,
        signature_envelope: Optional[PacketSignatureEnvelope] = None,
    ) -> AddressTransferResult:
        t0 = time.perf_counter()
        ver_before = student.model_version
        probe_texts = [r.example.text for r in (list(old_eval_records[:3]) + list(target_eval_records[:3]))]
        pre_probe_probs = [student.predict_token_probs(txt)[1] for txt in probe_texts]

        pre_target_rep = self._eval_report(student, target_eval_records)
        pre_old_rep = self._eval_report(student, old_eval_records)
        pre_target_f1 = pre_target_rep.macro_f1 if pre_target_rep else 1.0
        pre_old_f1 = pre_old_rep.macro_f1 if pre_old_rep else 1.0

        val = self.validate_sequence_packet(student, packet, signature_envelope=signature_envelope)
        if not val.valid:
            return AddressTransferResult(
                packet_id=packet.packet_id,
                source_expert_id=packet.source_expert_id,
                target_expert_id=student.expert_id,
                status="REJECTED_VALIDATION",
                rejection_code=val.rejection_code,
                validation_passed=False,
                pre_target_f1=pre_target_f1,
                post_target_f1=pre_target_f1,
                pre_old_f1=pre_old_f1,
                post_old_f1=pre_old_f1,
                old_forgetting=0.0,
                probe_max_diff=self._probe_max_diff(pre_probe_probs, student, probe_texts),
                replay_used=False,
                replay_count=0,
                version_before=ver_before,
                version_after=ver_before,
                reason=val.rejection_reason or "校验失败",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Copy-on-Write staging replica training (live student remains untouched!)
        staging = student.clone()
        num_classes = len(BIOES_TAGS)
        train_texts: List[str] = []
        train_soft: List[List[List[float]]] = []

        for s in packet.sequence_samples or ():
            train_texts.append(s.text)
            if s.token_probs is not None:
                train_soft.append([list(row) for row in s.token_probs])
            else:
                one_hot: List[List[float]] = []
                for tag in s.token_tags:
                    row = [0.0] * num_classes
                    row[TAG_TO_ID[tag]] = 1.0
                    one_hot.append(row)
                train_soft.append(one_hot)

        replay_count = 0
        if enable_replay and replay_examples:
            # Functional Replay (LwF): blend 50% gold one-hot + 50% pre-transfer student probs
            # to preserve unseen-city generalization without overfitting seen replay cities.
            pre_replay_targets: List[Tuple[str, List[List[float]]]] = []
            for ex in replay_examples:
                toks, pre_probs = student.predict_token_probs(ex.text)
                gold = spans_to_bioes(toks, ex.spans)
                blended: List[List[float]] = []
                for tag, p_row in zip(gold, pre_probs):
                    tid = TAG_TO_ID[tag]
                    row = [0.5 * float(v) for v in p_row]
                    row[tid] += 0.5
                    blended.append(row)
                pre_replay_targets.append((ex.text, blended))

            reps = max(1, replay_oversample)
            for _ in range(reps):
                for txt, b_soft in pre_replay_targets:
                    train_texts.append(txt)
                    train_soft.append(b_soft)
                    replay_count += 1

        staging.train_from_soft_sequences(
            train_texts,
            train_soft,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            seed=seed,
        )

        # Evaluate Copy-on-Write staging replica; when Replay is enabled alongside an old-task
        # retention gate, evaluate WiSE-FT weight-space consolidation alphas (1.0, 0.70, 0.55)
        # to maximize new-task gain while keeping old-task forgetting within threshold.
        pre_snap = student.export_snapshot()
        post_snap = staging.export_snapshot()
        candidate_alphas: Tuple[float, ...] = (
            (1.0, 0.70, 0.55, 0.45, 0.35) if (enable_replay and len(old_eval_records) > 0) else (1.0,)
        )

        chosen_alpha = 1.0
        post_target_rep = None
        post_old_rep = None
        post_target_f1 = pre_target_f1
        post_old_f1 = pre_old_f1
        old_forgetting = 0.0
        collapsed_slots: List[str] = []
        target_improved = False
        old_protected = False
        slots_healthy = False

        for alpha in candidate_alphas:
            if alpha < 1.0:
                w_blend = [
                    [
                        [(1.0 - alpha) * a + alpha * b for a, b in zip(r0, r1)]
                        for r0, r1 in zip(l0, l1)
                    ]
                    for l0, l1 in zip(pre_snap.weights, post_snap.weights)
                ]
                b_blend = [
                    [(1.0 - alpha) * a + alpha * b for a, b in zip(l0, l1)]
                    for l0, l1 in zip(pre_snap.biases, post_snap.biases)
                ]
                staging._mlp.import_parameters(w_blend, b_blend)
            else:
                staging.restore_snapshot(post_snap)

            cand_t_rep = self._eval_report(staging, target_eval_records)
            cand_o_rep = self._eval_report(staging, old_eval_records)
            cand_t_f1 = cand_t_rep.macro_f1 if cand_t_rep else 1.0
            cand_o_f1 = cand_o_rep.macro_f1 if cand_o_rep else 1.0
            cand_forg = pre_old_f1 - cand_o_f1

            cand_collapsed: List[str] = []
            if cand_t_rep is not None:
                post_t_map = {m.slot: m for m in cand_t_rep.per_slot}
                for core_sl in ("ROAD", "HOUSE_NO", "UNIT", "POSTCODE"):
                    m = post_t_map.get(core_sl)
                    if m is not None and m.support >= 3 and m.f1 < self.min_core_slot_f1:
                        cand_collapsed.append(f"target.{core_sl}={m.f1*100:.1f}%")
            if pre_old_rep is not None and cand_o_rep is not None:
                post_o_map = {m.slot: m for m in cand_o_rep.per_slot}
                for pre_m in pre_old_rep.per_slot:
                    post_m = post_o_map.get(pre_m.slot)
                    if (
                        post_m is not None
                        and pre_m.support >= 3
                        and pre_m.f1 >= 0.60
                        and (pre_m.f1 - post_m.f1) > self.max_slot_drop
                    ):
                        cand_collapsed.append(f"old.{pre_m.slot}:{pre_m.f1*100:.1f}%->{post_m.f1*100:.1f}%")

            cand_target_ok = (
                (cand_t_f1 >= pre_target_f1 + self.min_target_gain)
                or (pre_target_f1 >= self.min_acceptable_target_f1 and cand_t_f1 >= pre_target_f1 - 0.005)
            )
            cand_old_ok = (len(old_eval_records) == 0) or (cand_forg <= self.max_old_forgetting)
            cand_slots_ok = len(cand_collapsed) == 0

            # Keep latest/best stats
            if alpha == 1.0 or (cand_target_ok and cand_old_ok and cand_slots_ok):
                chosen_alpha = alpha
                post_target_rep = cand_t_rep
                post_old_rep = cand_o_rep
                post_target_f1 = cand_t_f1
                post_old_f1 = cand_o_f1
                old_forgetting = cand_forg
                collapsed_slots = cand_collapsed
                target_improved = cand_target_ok
                old_protected = cand_old_ok
                slots_healthy = cand_slots_ok
            if cand_target_ok and cand_old_ok and cand_slots_ok:
                break

        if target_improved and old_protected and slots_healthy:
            # Atomic commit of consolidated staging replica into live student
            student.restore_snapshot(staging.export_snapshot())
            student._model_version = self._bump_version(ver_before)
            self._accepted_ids.setdefault(student.expert_id, set()).add(packet.packet_id)
            return AddressTransferResult(
                packet_id=packet.packet_id,
                source_expert_id=packet.source_expert_id,
                target_expert_id=student.expert_id,
                status="ACCEPTED",
                rejection_code=None,
                validation_passed=True,
                pre_target_f1=pre_target_f1,
                post_target_f1=post_target_f1,
                pre_old_f1=pre_old_f1,
                post_old_f1=post_old_f1,
                old_forgetting=old_forgetting,
                probe_max_diff=self._probe_max_diff(pre_probe_probs, student, probe_texts),
                replay_used=(enable_replay and replay_count > 0),
                replay_count=replay_count,
                version_before=ver_before,
                version_after=student.model_version,
                reason=f"目标指标达标且旧任务防遗忘通过，副本原子提交(WiSE alpha={chosen_alpha:.2f})",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Rollback: discard staging replica -> live student is bit-identical
        reasons: List[str] = []
        if not target_improved:
            reasons.append(f"目标任务未达标({pre_target_f1*100:.2f}%->{post_target_f1*100:.2f}%)")
        if not old_protected:
            reasons.append(f"旧任务遗忘超限({pre_old_f1*100:.2f}%->{post_old_f1*100:.2f}%, drop={old_forgetting*100:.2f}pp)")
        if not slots_healthy:
            reasons.append("关键槽位退化/截断(" + ", ".join(collapsed_slots) + ")")
        return AddressTransferResult(
            packet_id=packet.packet_id,
            source_expert_id=packet.source_expert_id,
            target_expert_id=student.expert_id,
            status="ROLLED_BACK",
            rejection_code=None,
            validation_passed=True,
            pre_target_f1=pre_target_f1,
            post_target_f1=post_target_f1,
            pre_old_f1=pre_old_f1,
            post_old_f1=post_old_f1,
            old_forgetting=old_forgetting,
            probe_max_diff=self._probe_max_diff(pre_probe_probs, student, probe_texts),
            replay_used=(enable_replay and replay_count > 0),
            replay_count=replay_count,
            version_before=ver_before,
            version_after=ver_before,
            reason="; ".join(reasons),
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )


class AddressCotEmaOrchestrator:
    """
    M5 Closed-Loop EMA Edge-Weight Orchestrator for 4-Step Address CoT:
      Links Step-3 backtracking & hierarchy conflict feedback directly into
      expert->script routing edge EMA weights, automatically pruning degraded/faulty
      experts so steady-state backtracking drops to 0%.
    """

    def __init__(
        self,
        engine: AddressMultiExpertEngine,
        gazetteer: Optional[AddressGazetteer] = None,
        *,
        ema_alpha: float = 0.35,
        prune_threshold: float = 0.35,
        min_calls_before_prune: int = 3,
        confidence_threshold: float = 0.62,
    ) -> None:
        self.engine = engine
        self.gazetteer = gazetteer or load_address_gazetteer()
        self.ema_alpha = ema_alpha
        self.prune_threshold = prune_threshold
        self.min_calls_before_prune = min_calls_before_prune
        self.cot = AddressCotExecutor(
            engine,
            self.gazetteer,
            draft_strategy="top2_gating",
            confidence_threshold=confidence_threshold,
        )
        self.edges: Dict[str, AddressEdgeState] = {}
        self.step_counter = 0
        self.pruned_edges: List[str] = []

        for eid, exp in engine.experts.items():
            edge_id = f"{eid}->{exp.script_specialty}"
            self.edges[edge_id] = AddressEdgeState(
                edge_id=edge_id,
                expert_id=eid,
                script=exp.script_specialty,
                weight=0.60,
                active=True,
            )

    def _deactivate_expert_in_engine(self, expert_id: str) -> None:
        cal = self.engine.calibration
        if cal is None:
            return
        if expert_id in cal.expert_ids and len(cal.expert_ids) > 1:
            cal.expert_ids = [eid for eid in cal.expert_ids if eid != expert_id]
            for sc, loss_map in cal.script_losses.items():
                loss_map.pop(expert_id, None)
            cal.fixed_weights.pop(expert_id, None)
            s_w = sum(cal.fixed_weights.values())
            if s_w > 0:
                cal.fixed_weights = {k: v / s_w for k, v in cal.fixed_weights.items()}
            self.engine.experts.pop(expert_id, None)

    def parse_and_update(self, raw_text: str) -> AddressCotResult:
        self.step_counter += 1
        res = self.cot.parse(raw_text)
        failed_set = set(res.trace.failed_experts)
        step2_exec = res.trace.steps[1].executor_id.split("+")

        # Update EMA weights for experts invoked at Step 2
        for eid in step2_exec:
            edge = next((e for e in self.edges.values() if e.expert_id == eid and e.active), None)
            if edge is None:
                continue
            edge.total_calls += 1
            if eid in failed_set or not res.hierarchy_verification.valid:
                edge.failure_count += 1
                edge.weight = (1.0 - self.ema_alpha) * edge.weight
            else:
                edge.success_count += 1
                edge.weight = (1.0 - self.ema_alpha) * edge.weight + self.ema_alpha * 1.0

            if (
                edge.total_calls >= self.min_calls_before_prune
                and edge.weight < self.prune_threshold
            ):
                edge.active = False
                edge.pruned_at_step = self.step_counter
                self.pruned_edges.append(edge.edge_id)
                self._deactivate_expert_in_engine(eid)

        # Also reward winning fallback expert if Step 3 backtracked
        if res.trace.backtrack_count > 0 and res.trace.steps[2].executor_id.startswith("backtrack->"):
            winner = res.trace.steps[2].executor_id.split("backtrack->", 1)[1]
            win_edge = next((e for e in self.edges.values() if e.expert_id == winner and e.active), None)
            if win_edge is not None:
                win_edge.total_calls += 1
                win_edge.success_count += 1
                win_edge.weight = (1.0 - self.ema_alpha) * win_edge.weight + self.ema_alpha * 1.0

        return res

    def run_probe_and_steady_eval(
        self,
        probe_records: Sequence[AddressDatasetRecord],
        steady_records: Sequence[AddressDatasetRecord],
    ) -> AddressEmaFeedbackReport:
        probe_res = [self.parse_and_update(r.example.text) for r in probe_records]
        steady_res = [self.parse_and_update(r.example.text) for r in steady_records]

        p_ov: AddressEvalReport = evaluate_m2_by_group(
            probe_records, [x.tags for x in probe_res]
        )["overall"]  # type: ignore[assignment]
        s_ov: AddressEvalReport = evaluate_m2_by_group(
            steady_records, [x.tags for x in steady_res]
        )["overall"]  # type: ignore[assignment]

        return AddressEmaFeedbackReport(
            probe_count=len(probe_records),
            steady_count=len(steady_records),
            probe_backtrack_rate=sum(1 for x in probe_res if x.trace.backtrack_count > 0) / max(1, len(probe_res)),
            steady_backtrack_rate=sum(1 for x in steady_res if x.trace.backtrack_count > 0) / max(1, len(steady_res)),
            probe_avg_calls=sum(x.trace.total_expert_calls for x in probe_res) / max(1, len(probe_res)),
            steady_avg_calls=sum(x.trace.total_expert_calls for x in steady_res) / max(1, len(steady_res)),
            probe_macro_f1=p_ov.macro_f1,
            steady_macro_f1=s_ov.macro_f1,
            pruned_edges=list(self.pruned_edges),
            edges=dict(self.edges),
        )
