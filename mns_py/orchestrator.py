from __future__ import annotations

import json
import math
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .datasets import (
    build_composite_benchmark,
    build_dataset_bundle,
    build_noisy_candidate_samples,
    build_overlapping_composite_benchmark,
    build_poisoned_packet,
)
from .expert import ExpertNetwork
from .inference import (
    ALL_INFERENCE_STRATEGIES,
    MultiExpertInferenceEngine,
    default_output_contract,
)
from .types import (
    CandidateRouteScore,
    CompositionReport,
    ConnectionEdge,
    DynamicRouteDecision,
    ExpertContribution,
    InferencePrediction,
    InferenceStrategy,
    JointInferenceReport,
    KnowledgePacket,
    MnsConfig,
    ReasoningTrace,
    RegimeBreakdown,
    Sample,
    TransferReport,
)

DEFAULT_MNS_CONFIG = MnsConfig()


class CentralOrchestrator:
    """
    Mode A Controlled Collaboration Orchestrator for MNS 0.4.
    Manages expert registry, sparse EMA connection graph with low-utility pruning,
    dynamic routing, controlled multi-hop propagation (A -> B -> C),
    and automatic multi-regime expert composition.
    """

    def __init__(self, config: Optional[MnsConfig] = None) -> None:
        self.config = config or MnsConfig()
        self.datasets = build_dataset_bundle(self.config.task_label, self.config.seed)
        self._experts: Dict[str, ExpertNetwork] = {}
        self._edges: Dict[str, ConnectionEdge] = {}
        self._packets: List[KnowledgePacket] = []
        self._reports: List[TransferReport] = []
        self._route_decisions: List[DynamicRouteDecision] = []
        self._last_composition: Optional[CompositionReport] = None
        self._inference_engine: Optional[MultiExpertInferenceEngine] = None
        self._last_joint_inference: Optional[JointInferenceReport] = None
        self.baseline_trained = False
        self.baseline_summary: Optional[Dict[str, object]] = None
        self._initialize_network()

    def _initialize_network(self) -> None:
        self._experts.clear()
        self._edges.clear()
        self._packets.clear()
        self._reports.clear()
        self._route_decisions.clear()
        self._last_composition = None
        self._inference_engine = None
        self._last_joint_inference = None
        self.baseline_trained = False
        self.baseline_summary = None

        expert_a = ExpertNetwork(
            expert_id="network_A",
            role="teacher",
            primary_task=self.config.task_label,
            old_task=None,
            layer_sizes=(2, 32, 32, 1),
            seed=self.config.seed + 101,
        )
        expert_b = ExpertNetwork(
            expert_id="network_B",
            role="student_relay",
            primary_task=self.config.task_label,
            old_task="linear_affine",
            layer_sizes=(2, 32, 32, 1),
            seed=self.config.seed + 202,
        )
        expert_b.load_old_task_memory(self.datasets.student_b_old_train)

        expert_c = ExpertNetwork(
            expert_id="network_C",
            role="student_leaf",
            primary_task=self.config.task_label,
            old_task="radial_norm",
            layer_sizes=(2, 32, 32, 1),
            seed=self.config.seed + 303,
        )
        expert_c.load_old_task_memory(self.datasets.student_c_old_train)

        self._experts["network_A"] = expert_a
        self._experts["network_B"] = expert_b
        self._experts["network_C"] = expert_c

        self.register_edge("network_A", "network_B", 0.5)
        self.register_edge("network_B", "network_C", 0.4)

    def register_edge(self, from_expert: str, to_expert: str, initial_weight: float = 0.5) -> None:
        key = f"{from_expert}->{to_expert}"
        if key not in self._edges:
            self._edges[key] = ConnectionEdge(
                from_expert=from_expert,
                to_expert=to_expert,
                weight=initial_weight,
                active=True,
                avg_utility=initial_weight,
                pruned_reason=None,
                last_updated=datetime.now(timezone.utc).isoformat(),
            )

    def has_expert(self, expert_id: str) -> bool:
        return expert_id in self._experts

    def get_expert(self, expert_id: str) -> ExpertNetwork:
        if expert_id not in self._experts:
            raise KeyError(f"Unknown expert: {expert_id}")
        return self._experts[expert_id]

    def get_connections(self) -> List[ConnectionEdge]:
        return list(self._edges.values())

    def get_packets(self) -> List[KnowledgePacket]:
        return list(self._packets)

    def get_reports(self) -> List[TransferReport]:
        return list(self._reports)

    def get_route_decisions(self) -> List[DynamicRouteDecision]:
        return list(self._route_decisions)

    def get_last_composition_report(self) -> Optional[CompositionReport]:
        return self._last_composition

    def get_last_joint_inference_report(self) -> Optional[JointInferenceReport]:
        return self._last_joint_inference

    def get_inference_engine(self) -> Optional[MultiExpertInferenceEngine]:
        return self._inference_engine

    def _old_holdout_for(self, expert_id: str) -> Optional[List[Sample]]:
        if expert_id == "network_B":
            return self.datasets.student_b_old_holdout
        if expert_id == "network_C":
            return self.datasets.student_c_old_holdout
        return None

    def train_baselines(self) -> Dict[str, object]:
        t0 = time.perf_counter()
        expert_a = self.get_expert("network_A")
        expert_b = self.get_expert("network_B")
        expert_c = self.get_expert("network_C")

        teacher_curve = expert_a.train_local(
            self.datasets.teacher_train,
            epochs=self.config.teacher_epochs,
            learning_rate=0.015,
            seed=self.config.seed + 11,
            holdout_for_curve=self.datasets.independent_holdout,
            lr_decay=self.config.lr_decay,
        )

        expert_b.train_local(
            [*self.datasets.student_b_old_train, *self.datasets.student_b_warm_start],
            epochs=50,
            learning_rate=0.014,
            seed=self.config.seed + 22,
            lr_decay=self.config.lr_decay,
        )
        expert_c.train_local(
            [*self.datasets.student_c_old_train, *self.datasets.student_c_warm_start],
            epochs=50,
            learning_rate=0.014,
            seed=self.config.seed + 33,
            lr_decay=self.config.lr_decay,
        )

        summary = {
            "teacher_curve": [asdict(m) for m in teacher_curve],
            "teacher_holdout_mse": expert_a.evaluate_mse(self.datasets.independent_holdout),
            "student_b_new_before_mse": expert_b.evaluate_mse(self.datasets.independent_holdout),
            "student_b_old_before_mse": expert_b.evaluate_mse(self.datasets.student_b_old_holdout),
            "student_c_new_before_mse": expert_c.evaluate_mse(self.datasets.independent_holdout),
            "student_c_old_before_mse": expert_c.evaluate_mse(self.datasets.student_c_old_holdout),
            "duration_ms": int((time.perf_counter() - t0) * 1000),
        }
        self.baseline_trained = True
        self.baseline_summary = summary
        return summary

    def _update_edge_ema(self, from_expert: str, to_expert: str, report: TransferReport) -> None:
        self.register_edge(from_expert, to_expert, 0.5)
        edge = self._edges[f"{from_expert}->{to_expert}"]
        edge.transfers_attempted += 1

        if report.outcome == "ACCEPTED":
            edge.transfers_accepted += 1
            reward = max(0.2, min(1.0, report.new_task_improvement_pct / 100.0))
        elif report.outcome == "ROLLED_BACK":
            edge.transfers_rolled_back += 1
            reward = 0.02
        else:
            edge.transfers_rejected += 1
            reward = 0.0

        alpha = self.config.ema_alpha
        edge.weight = round((1.0 - alpha) * edge.weight + alpha * reward, 4)
        edge.avg_utility = round(
            (edge.avg_utility * (edge.transfers_attempted - 1) + reward) / edge.transfers_attempted,
            4,
        )
        edge.last_updated = datetime.now(timezone.utc).isoformat()

        if (
            edge.transfers_attempted >= 1
            and report.outcome != "ACCEPTED"
            and edge.weight < self.config.prune_threshold
        ):
            edge.active = False
            edge.pruned_reason = (
                f"边权 {edge.weight:.3f} 低于剪枝阈值 {self.config.prune_threshold:.2f}（{report.outcome}）"
            )

    def is_edge_active(self, from_expert: str, to_expert: str) -> bool:
        edge = self._edges.get(f"{from_expert}->{to_expert}")
        return True if edge is None else edge.active

    def record_cot_step_feedback(self, trace: ReasoningTrace) -> List[str]:
        """
        Phase 3 Closed-Loop CoT Feedback:
        Updates EMA edge weights from step-level verification / backtracking outcomes.
        Failed step candidates are penalized and pruned when weight < prune_threshold;
        verified step winners gain reliability weight.
        """
        newly_pruned: List[str] = []
        alpha = self.config.ema_alpha
        now_iso = datetime.now(timezone.utc).isoformat()

        for step in trace.steps:
            target_node = step.step_id

            for failed_id in step.failed_candidates:
                key = f"{failed_id}->{target_node}"
                self.register_edge(failed_id, target_node, 0.35)
                edge = self._edges[key]
                was_active = edge.active
                edge.transfers_attempted += 1
                edge.transfers_rolled_back += 1
                reward = 0.02
                # Asymmetric trust decay: hard StepContract violations penalize weight faster
                # than normal successes boost it, preventing intermittent faults from masking failures.
                fail_alpha = max(alpha, 0.55)
                edge.weight = round((1.0 - fail_alpha) * edge.weight + fail_alpha * reward, 4)
                edge.avg_utility = round(
                    (edge.avg_utility * (edge.transfers_attempted - 1) + reward)
                    / edge.transfers_attempted,
                    4,
                )
                edge.last_updated = now_iso
                if edge.weight < self.config.prune_threshold:
                    edge.active = False
                    edge.pruned_reason = (
                        f"思维链步级回溯惩罚：边权 {edge.weight:.3f} 低于剪枝阈值 "
                        f"{self.config.prune_threshold:.2f}（{step.fallback_reason or '步级契约失败'}）"
                    )
                    if was_active:
                        newly_pruned.append(key)

            if step.verified:
                win_key = f"{step.expert_id}->{target_node}"
                self.register_edge(step.expert_id, target_node, 0.5)
                win_edge = self._edges[win_key]
                win_edge.transfers_attempted += 1
                win_edge.transfers_accepted += 1
                reward = 0.88
                pos_alpha = min(alpha, 0.20)
                win_edge.weight = round((1.0 - pos_alpha) * win_edge.weight + pos_alpha * reward, 4)
                win_edge.avg_utility = round(
                    (win_edge.avg_utility * (win_edge.transfers_attempted - 1) + reward)
                    / win_edge.transfers_attempted,
                    4,
                )
                win_edge.last_updated = now_iso

        return newly_pruned

    def apply_cot_traces_to_graph(self, traces: Sequence[ReasoningTrace]) -> List[str]:
        pruned: List[str] = []
        for tr in traces:
            pruned.extend(self.record_cot_step_feedback(tr))
        return pruned

    def transfer_knowledge(
        self,
        *,
        source_expert_id: str,
        target_expert_id: str,
        query_inputs: Optional[Sequence[Tuple[float, float]]] = None,
        parent_packet: Optional[KnowledgePacket] = None,
        custom_packet: Optional[KnowledgePacket] = None,
    ) -> Tuple[KnowledgePacket, TransferReport]:
        source = self.get_expert(source_expert_id)
        target = self.get_expert(target_expert_id)

        packet = custom_packet or source.emit_knowledge_packet(
            target_expert_id=target.expert_id,
            task_label=self.config.task_label,
            query_inputs=query_inputs or self.datasets.transfer_query_ab,
            max_hops=self.config.max_hops,
            parent_packet=parent_packet,
        )
        self._packets.append(packet)

        report = target.receive_and_learn(
            packet,
            new_task_holdout=self.datasets.independent_holdout,
            old_task_holdout=self._old_holdout_for(target.expert_id),
            epochs=self.config.student_transfer_epochs,
            replay_enabled=self.config.replay_enabled,
            replay_ratio=self.config.replay_ratio,
            max_forgetting_ratio=self.config.max_forgetting_ratio,
            forgetting_abs_tolerance=self.config.forgetting_abs_tolerance,
            min_improvement_ratio=self.config.min_improvement_ratio,
            lr_decay=self.config.lr_decay,
            seed=self.config.seed + len(self._reports) * 19 + 77,
        )
        self._reports.append(report)
        self._update_edge_ema(packet.source_expert_id, target.expert_id, report)
        return packet, report

    def run_multi_hop_propagation(
        self,
    ) -> Tuple[Tuple[KnowledgePacket, TransferReport], Optional[Tuple[KnowledgePacket, TransferReport]]]:
        if not self.baseline_trained:
            self.train_baselines()

        hop1 = self.transfer_knowledge(
            source_expert_id="network_A",
            target_expert_id="network_B",
            query_inputs=self.datasets.transfer_query_ab,
            parent_packet=None,
        )
        if hop1[1].outcome != "ACCEPTED":
            return hop1, None

        hop2 = self.transfer_knowledge(
            source_expert_id="network_B",
            target_expert_id="network_C",
            query_inputs=self.datasets.transfer_query_bc,
            parent_packet=hop1[0],
        )
        return hop1, hop2

    def inject_poisoned_transfer(
        self, target_expert_id: str = "network_B"
    ) -> Tuple[KnowledgePacket, TransferReport]:
        if not self.baseline_trained:
            self.train_baselines()
        poisoned = build_poisoned_packet(
            "network_A",
            target_expert_id,
            self.config.task_label,
            self.datasets.transfer_query_ab,
            self.config.max_hops,
        )
        return self.transfer_knowledge(
            source_expert_id="network_A",
            target_expert_id=target_expert_id,
            custom_packet=poisoned,
        )

    def register_dynamic_candidate_and_route(
        self, target_expert_id: str = "network_C"
    ) -> DynamicRouteDecision:
        if not self.baseline_trained:
            self.train_baselines()

        if "network_D" not in self._experts:
            noisy_d = ExpertNetwork(
                expert_id="network_D",
                role="candidate_unreliable",
                primary_task=self.config.task_label,
                old_task=None,
                layer_sizes=(2, 32, 32, 1),
                seed=self.config.seed + 404,
            )
            noisy_samples = build_noisy_candidate_samples(
                self.config.task_label, self.config.seed
            )
            noisy_d.train_local(
                noisy_samples,
                epochs=30,
                learning_rate=0.014,
                seed=self.config.seed + 44,
                lr_decay=self.config.lr_decay,
            )
            self._experts["network_D"] = noisy_d

        self.register_edge("network_D", target_expert_id, 0.32)
        self.register_edge("network_A", target_expert_id, 0.48)

        pruned_edges: List[str] = []
        d_edge = self._edges.get(f"network_D->{target_expert_id}")
        if d_edge is not None and d_edge.active and d_edge.transfers_attempted == 0:
            _, probe_rep = self.transfer_knowledge(
                source_expert_id="network_D",
                target_expert_id=target_expert_id,
                query_inputs=self.datasets.transfer_query_bc,
            )
            if probe_rep.outcome != "ACCEPTED" and not d_edge.active:
                pruned_edges.append(f"network_D->{target_expert_id}")

        incoming = [e for e in self._edges.values() if e.to_expert == target_expert_id]
        candidate_scores: List[CandidateRouteScore] = []
        for edge in incoming:
            reliability = (
                0.85
                if edge.transfers_attempted == 0
                else (edge.transfers_accepted + 0.5) / (edge.transfers_attempted + 1)
            )
            score = round(edge.weight * reliability, 4) if edge.active else 0.0
            candidate_scores.append(
                CandidateRouteScore(
                    source_id=edge.from_expert,
                    edge_weight=edge.weight,
                    avg_utility=edge.avg_utility,
                    score=score,
                    active=edge.active,
                    pruned_reason=edge.pruned_reason,
                )
            )

        candidate_scores.sort(key=lambda c: c.score, reverse=True)
        winner = next((c for c in candidate_scores if c.active), None)
        selected_source_id = winner.source_id if winner else "network_A"

        latest_parent = next(
            (p for p in reversed(self._packets) if p.target_expert_id == selected_source_id),
            None,
        )
        _, route_rep = self.transfer_knowledge(
            source_expert_id=selected_source_id,
            target_expert_id=target_expert_id,
            query_inputs=self.datasets.transfer_query_bc,
            parent_packet=latest_parent,
        )

        pruned_str = ", ".join(pruned_edges) if pruned_edges else "无新增"
        decision = DynamicRouteDecision(
            timestamp=datetime.now(timezone.utc).isoformat(),
            target_expert_id=target_expert_id,
            selected_source_id=selected_source_id,
            outcome=route_rep.outcome,
            pruned_edges=pruned_edges,
            candidate_scores=candidate_scores,
            summary=(
                f"已剪枝低效边 [{pruned_str}]，动态选择最优教师 "
                f"{selected_source_id} → {target_expert_id}（结果：{route_rep.outcome}）"
            ),
        )
        self._route_decisions.append(decision)
        return decision

    def evaluate_collaboration_composition(self) -> CompositionReport:
        if not self.baseline_trained:
            self.train_baselines()

        benchmark = build_composite_benchmark(self.config.task_label, self.config.seed)
        active_experts = [
            eid for eid in ("network_A", "network_B", "network_C") if eid in self._experts
        ]

        # Partition calibration samples into 3 spatial clusters along x1
        sorted_cal = sorted(benchmark.calibration, key=lambda s: s.x[0])
        chunk_size = math.ceil(len(sorted_cal) / 3)
        clusters: List[Tuple[Tuple[float, float], List[Sample]]] = []
        for c in range(3):
            slc = sorted_cal[c * chunk_size : (c + 1) * chunk_size]
            if slc:
                mean_x1 = sum(s.x[0] for s in slc) / len(slc)
                mean_x2 = sum(s.x[1] for s in slc) / len(slc)
                clusters.append(((mean_x1, mean_x2), slc))
            else:
                clusters.append(((0.0, 0.0), []))

        temperature = 0.04
        cluster_gating_weights: List[List[float]] = []
        for _, cal_samples in clusters:
            mses = [self.get_expert(eid).evaluate_mse(cal_samples) for eid in active_experts]
            min_mse = min(mses)
            exps = [math.exp(-(m - min_mse) / temperature) for m in mses]
            sum_exp = max(1e-12, sum(exps))
            cluster_gating_weights.append([v / sum_exp for v in exps])

        def assign_cluster(x: Tuple[float, float]) -> int:
            best_idx = 0
            best_dist = float("inf")
            for idx, (centroid, _) in enumerate(clusters):
                dx = x[0] - centroid[0]
                dy = x[1] - centroid[1]
                dist = dx * dx + dy * dy
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx
            return best_idx

        single_mses = [
            (eid, self.get_expert(eid).evaluate_mse(benchmark.holdout))
            for eid in active_experts
        ]
        single_mses.sort(key=lambda item: item[1])
        best_single_expert_id, best_single_mse = single_mses[0]

        total_composed_sq_err = 0.0
        weight_sums = [0.0 for _ in active_experts]
        for s in benchmark.holdout:
            c_idx = assign_cluster(s.x)
            weights = cluster_gating_weights[c_idx]
            y_comp = 0.0
            for i, eid in enumerate(active_experts):
                y_comp += weights[i] * self.get_expert(eid).predict(s.x)
                weight_sums[i] += weights[i]
            err = y_comp - s.y
            total_composed_sq_err += err * err

        composed_mse = total_composed_sq_err / len(benchmark.holdout)
        collaboration_gain_pct = (
            ((best_single_mse - composed_mse) / best_single_mse) * 100.0
            if best_single_mse > 0
            else 0.0
        )

        regime_breakdown: List[RegimeBreakdown] = []
        for label, reg_samples in benchmark.regimes:
            reg_sq_err = 0.0
            reg_w_sums = [0.0 for _ in active_experts]
            for s in reg_samples:
                c_idx = assign_cluster(s.x)
                weights = cluster_gating_weights[c_idx]
                y_comp = 0.0
                for i, eid in enumerate(active_experts):
                    y_comp += weights[i] * self.get_expert(eid).predict(s.x)
                    reg_w_sums[i] += weights[i]
                err = y_comp - s.y
                reg_sq_err += err * err

            max_idx = max(range(len(active_experts)), key=lambda i: reg_w_sums[i])
            reg_single_best = min(
                self.get_expert(eid).evaluate_mse(reg_samples) for eid in active_experts
            )
            regime_breakdown.append(
                RegimeBreakdown(
                    regime_label=label,
                    assigned_expert_id=active_experts[max_idx],
                    assigned_weight=reg_w_sums[max_idx] / max(1, len(reg_samples)),
                    composed_mse=reg_sq_err / max(1, len(reg_samples)),
                    best_single_mse=reg_single_best,
                    sample_count=len(reg_samples),
                )
            )

        contributions = [
            ExpertContribution(
                expert_id=eid,
                single_holdout_mse=self.get_expert(eid).evaluate_mse(benchmark.holdout),
                avg_gating_weight=weight_sums[i] / len(benchmark.holdout),
                dominant_regimes=sum(
                    1 for r in regime_breakdown if r.assigned_expert_id == eid
                ),
            )
            for i, eid in enumerate(active_experts)
        ]

        report = CompositionReport(
            timestamp=datetime.now(timezone.utc).isoformat(),
            evaluation_samples=len(benchmark.holdout),
            best_single_expert_id=best_single_expert_id,
            best_single_mse=best_single_mse,
            composed_mse=composed_mse,
            collaboration_gain_pct=collaboration_gain_pct,
            positive_gain=composed_mse < best_single_mse,
            contributions=contributions,
            regime_breakdown=regime_breakdown,
        )
        self._last_composition = report
        return report

    def build_inference_engine(
        self,
        calibration_samples: Optional[Sequence[Sample]] = None,
        *,
        num_clusters: int = 3,
        expert_ids: Optional[Sequence[str]] = None,
    ) -> MultiExpertInferenceEngine:
        if not self.baseline_trained:
            self.train_baselines()

        selected_ids = (
            list(expert_ids)
            if expert_ids is not None
            else [
                eid
                for eid in ("network_A", "network_B", "network_C")
                if eid in self._experts
            ]
        )
        experts = [self.get_expert(eid) for eid in selected_ids]
        contract = default_output_contract(self.config.task_label)
        engine = MultiExpertInferenceEngine(
            experts,
            contract,
            num_clusters=num_clusters,
            seed=self.config.seed,
        )
        cal_data = (
            list(calibration_samples)
            if calibration_samples is not None
            else build_composite_benchmark(
                self.config.task_label, self.config.seed
            ).calibration
        )
        engine.calibrate(cal_data)
        self._inference_engine = engine
        return engine

    def predict_joint(
        self,
        x: Tuple[float, float],
        strategy: InferenceStrategy = "soft_gating",
    ) -> InferencePrediction:
        if self._inference_engine is None or not self._inference_engine.is_calibrated:
            self.build_inference_engine()
        assert self._inference_engine is not None
        return self._inference_engine.predict(x, strategy=strategy)

    def evaluate_joint_inference(
        self,
        *,
        benchmark_mode: str = "disjoint_3regime",
        num_clusters: Optional[int] = None,
        strategies: Sequence[InferenceStrategy] = ALL_INFERENCE_STRATEGIES,
    ) -> JointInferenceReport:
        if not self.baseline_trained:
            self.train_baselines()

        if benchmark_mode == "boundary_blend":
            benchmark = build_overlapping_composite_benchmark(
                self.config.task_label, self.config.seed
            )
            k = num_clusters if num_clusters is not None else 5
        else:
            benchmark = build_composite_benchmark(
                self.config.task_label, self.config.seed
            )
            k = num_clusters if num_clusters is not None else 3

        engine = self.build_inference_engine(
            benchmark.calibration,
            num_clusters=k,
        )
        report = engine.evaluate_all_strategies(
            benchmark.holdout,
            benchmark.regimes,
            benchmark_mode=benchmark_mode,
            strategies=strategies,
        )
        self._last_joint_inference = report
        return report

    def export_connections_json(self) -> str:
        return json.dumps([asdict(e) for e in self.get_connections()], indent=2, ensure_ascii=False)

    def save_artifacts(self, output_dir: str | Path = "artifacts") -> Dict[str, str]:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        conn_path = out / "connections.json"
        conn_path.write_text(self.export_connections_json(), encoding="utf-8")

        reports_path = out / "transfer_reports.json"
        reports_path.write_text(
            json.dumps([asdict(r) for r in self._reports], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        snapshots = {
            eid: asdict(expert.create_snapshot())
            for eid, expert in self._experts.items()
        }
        snap_path = out / "expert_snapshots.json"
        snap_path.write_text(json.dumps(snapshots, indent=2, ensure_ascii=False), encoding="utf-8")

        result: Dict[str, str] = {
            "connections": str(conn_path),
            "reports": str(reports_path),
            "snapshots": str(snap_path),
        }

        if self._route_decisions:
            routes_path = out / "dynamic_routes.json"
            routes_path.write_text(
                json.dumps([asdict(d) for d in self._route_decisions], indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            result["routes"] = str(routes_path)

        if self._last_composition is not None:
            comp_path = out / "composition_report.json"
            comp_path.write_text(
                json.dumps(asdict(self._last_composition), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            result["composition"] = str(comp_path)

        if self._last_joint_inference is not None:
            joint_path = out / "joint_inference_report.json"
            joint_path.write_text(
                json.dumps(asdict(self._last_joint_inference), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            result["joint_inference"] = str(joint_path)

        return result
