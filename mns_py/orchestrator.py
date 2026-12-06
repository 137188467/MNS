from __future__ import annotations

import json
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .datasets import build_dataset_bundle, build_poisoned_packet
from .expert import ExpertNetwork
from .types import ConnectionEdge, KnowledgePacket, MnsConfig, Sample, TransferReport

DEFAULT_MNS_CONFIG = MnsConfig()


class CentralOrchestrator:
    """
    Mode A Controlled Collaboration Orchestrator for MNS 0.3.
    Manages expert registry, sparse EMA connection graph, task/knowledge routing,
    and controlled multi-hop propagation (A -> B -> C).
    """

    def __init__(self, config: Optional[MnsConfig] = None) -> None:
        self.config = config or MnsConfig()
        self.datasets = build_dataset_bundle(self.config.task_label, self.config.seed)
        self._experts: Dict[str, ExpertNetwork] = {}
        self._edges: Dict[str, ConnectionEdge] = {}
        self._packets: List[KnowledgePacket] = []
        self._reports: List[TransferReport] = []
        self.baseline_trained = False
        self.baseline_summary: Optional[Dict[str, object]] = None
        self._initialize_network()

    def _initialize_network(self) -> None:
        self._experts.clear()
        self._edges.clear()
        self._packets.clear()
        self._reports.clear()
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
                last_updated=datetime.now(timezone.utc).isoformat(),
            )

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
        )

        expert_b.train_local(
            [*self.datasets.student_b_old_train, *self.datasets.student_b_warm_start],
            epochs=50,
            learning_rate=0.014,
            seed=self.config.seed + 22,
        )
        expert_c.train_local(
            [*self.datasets.student_c_old_train, *self.datasets.student_c_warm_start],
            epochs=50,
            learning_rate=0.014,
            seed=self.config.seed + 33,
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
            reward = 0.05
        else:
            edge.transfers_rejected += 1
            reward = 0.0

        alpha = self.config.ema_alpha
        edge.weight = round((1.0 - alpha) * edge.weight + alpha * reward, 4)
        edge.last_updated = datetime.now(timezone.utc).isoformat()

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
            eid: asdict(self.get_expert(eid).create_snapshot())
            for eid in ("network_A", "network_B", "network_C")
        }
        snap_path = out / "expert_snapshots.json"
        snap_path.write_text(json.dumps(snapshots, indent=2, ensure_ascii=False), encoding="utf-8")

        return {
            "connections": str(conn_path),
            "reports": str(reports_path),
            "snapshots": str(snap_path),
        }
