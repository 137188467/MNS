from __future__ import annotations

import copy
import dataclasses
import json
import math
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

from mns_py.cot import (
    ChainExecutor,
    ChainStepNode,
    StepCandidate,
    emit_cot_knowledge_packet,
)
from mns_py.crypto import (
    compute_packet_checksum,
    packet_from_canonical_dict,
    packet_to_canonical_dict,
)
from mns_py.datasets import build_dataset_bundle
from mns_py.expert import ExpertNetwork
from mns_py.types import KnowledgePacket, Sample, StepContract


def _sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, float):
        if math.isnan(obj):
            return "__NaN__"
        if math.isinf(obj):
            return "__Infinity__"
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    return obj


class TestCrossImplementationParity(unittest.TestCase):
    """
    MNS 0.6 Cross-Implementation Consistency Suite (Python <-> TypeScript):
    Verifies exact parity between `mns_py` and `src/mns` across:
      1. Canonical KnowledgePacket JSON serialization roundtrip
      2. 64-char SHA-256 checksums for both pseudo_labels and reasoning_trace packets
      3. Validation outcomes & canonical RejectionCode across 13 valid/invalid cases
      4. Shared ModelSnapshot forward-pass predictions & holdout MSE (< 1e-12 diff)
    """

    def _build_parity_cases(self) -> List[Dict[str, Any]]:
        bundle = build_dataset_bundle("multiply", 202603)
        expert_a = ExpertNetwork(
            expert_id="network_A",
            role="teacher",
            primary_task="multiply",
            layer_sizes=(2, 32, 32, 1),
            seed=202603 + 101,
        )
        valid_pseudo = expert_a.emit_knowledge_packet(
            target_expert_id="network_B",
            task_label="multiply",
            query_inputs=bundle.transfer_query_ab[:40],
            max_hops=3,
        )

        # Build a valid 2-step CoT reasoning_trace packet
        chain = ChainExecutor(
            "parity_cot_chain",
            [
                ChainStepNode(
                    StepContract("step_1", "s1", ("x1", "x2"), "s1", (-2.0, 2.0)),
                    [StepCandidate("c1", lambda v: 0.5 * v[0] * v[1])],
                ),
                ChainStepNode(
                    StepContract("step_2", "y", ("x1", "s1"), "y", (-2.0, 2.0)),
                    [StepCandidate("c2", lambda v: v[1] + 0.2 * v[0])],
                ),
            ],
        )
        valid_cot = emit_cot_knowledge_packet(
            teacher_chain=chain,
            source_expert_id="network_A",
            target_expert_id="network_B",
            task_label="multiply",
            query_inputs=bundle.transfer_query_ab[:30],
            include_traces=True,
        )

        def _rehash(pkt: KnowledgePacket) -> KnowledgePacket:
            h = compute_packet_checksum(
                packet_id=pkt.packet_id,
                source_expert_id=pkt.source_expert_id,
                target_expert_id=pkt.target_expert_id,
                model_version=pkt.model_version,
                parent_knowledge_id=pkt.parent_knowledge_id,
                knowledge_type=pkt.knowledge_type,
                task_label=pkt.task_label,
                created_at=pkt.created_at,
                hop_count=pkt.hop_count,
                max_hops=pkt.max_hops,
                visited_experts=pkt.visited_experts,
                samples=pkt.samples,
                reasoning_traces=pkt.reasoning_traces,
            )
            return dataclasses.replace(pkt, checksum=h)

        # Construct canonical invalid cases covering every RejectionCode
        wrong_recipient = dataclasses.replace(valid_pseudo, target_expert_id="network_C")
        wrong_task = _rehash(dataclasses.replace(valid_pseudo, task_label="sin_cos_wave"))
        too_few = _rehash(dataclasses.replace(valid_pseudo, samples=valid_pseudo.samples[:5]))

        nan_samples = list(valid_pseudo.samples)
        nan_samples[0] = Sample(x=nan_samples[0].x, y=math.nan)
        nan_pkt = dataclasses.replace(valid_pseudo, samples=tuple(nan_samples))

        range_samples = list(valid_pseudo.samples)
        range_samples[0] = Sample(x=(4.2, 0.1), y=range_samples[0].y)
        range_pkt = _rehash(dataclasses.replace(valid_pseudo, samples=tuple(range_samples)))

        dup_samples = list(valid_pseudo.samples)
        for i in range(1, 20):
            dup_samples[i] = dup_samples[0]
        dup_pkt = _rehash(dataclasses.replace(valid_pseudo, samples=tuple(dup_samples)))

        tampered_samples = list(valid_pseudo.samples)
        tampered_samples[2] = Sample(x=tampered_samples[2].x, y=tampered_samples[2].y + 0.15)
        tampered_pseudo = dataclasses.replace(valid_pseudo, samples=tuple(tampered_samples))

        tampered_cot = copy.deepcopy(valid_cot)
        assert tampered_cot.reasoning_traces is not None
        tampered_cot.reasoning_traces[0].steps[0].final_value += 0.3

        unverified_cot = copy.deepcopy(valid_cot)
        assert unverified_cot.reasoning_traces is not None
        unverified_cot.reasoning_traces[0].all_steps_verified = False
        unverified_cot = _rehash(unverified_cot)

        cycle_pkt = _rehash(
            dataclasses.replace(valid_pseudo, visited_experts=("network_A", "network_B"))
        )
        hop_overflow = _rehash(dataclasses.replace(valid_pseudo, hop_count=4, max_hops=3))

        return [
            {"caseId": "valid_pseudo", "targetExpertId": "network_B", "expectedTask": "multiply", "packet": valid_pseudo},
            {"caseId": "valid_cot_trace", "targetExpertId": "network_B", "expectedTask": "multiply", "packet": valid_cot},
            {"caseId": "wrong_recipient", "targetExpertId": "network_B", "expectedTask": "multiply", "packet": wrong_recipient},
            {"caseId": "wrong_task", "targetExpertId": "network_B", "expectedTask": "multiply", "packet": wrong_task},
            {"caseId": "too_few_samples", "targetExpertId": "network_B", "expectedTask": "multiply", "packet": too_few},
            {"caseId": "nan_sample", "targetExpertId": "network_B", "expectedTask": "multiply", "packet": nan_pkt},
            {"caseId": "out_of_range", "targetExpertId": "network_B", "expectedTask": "multiply", "packet": range_pkt},
            {"caseId": "excessive_duplicates", "targetExpertId": "network_B", "expectedTask": "multiply", "packet": dup_pkt},
            {"caseId": "tampered_pseudo", "targetExpertId": "network_B", "expectedTask": "multiply", "packet": tampered_pseudo},
            {"caseId": "tampered_cot_step", "targetExpertId": "network_B", "expectedTask": "multiply", "packet": tampered_cot},
            {"caseId": "unverified_cot_trace", "targetExpertId": "network_B", "expectedTask": "multiply", "packet": unverified_cot},
            {"caseId": "routing_cycle", "targetExpertId": "network_B", "expectedTask": "multiply", "packet": cycle_pkt},
            {"caseId": "hop_overflow", "targetExpertId": "network_B", "expectedTask": "multiply", "packet": hop_overflow},
            {
                "caseId": "duplicate_packet_id",
                "targetExpertId": "network_B",
                "expectedTask": "multiply",
                "preAcceptedPacketIds": [valid_pseudo.packet_id],
                "packet": valid_pseudo,
            },
        ]

    def test_canonical_json_roundtrip_and_python_ts_parity(self) -> None:
        tsx_bin = shutil.which("npx") or shutil.which("npx.cmd")
        if tsx_bin is None:
            self.skipTest("npx not available in PATH")

        cases = self._build_parity_cases()

        # 1) Verify Python canonical roundtrip preserves checksum & immutability
        for c in cases[:2]:
            pkt: KnowledgePacket = c["packet"]
            rt = packet_from_canonical_dict(packet_to_canonical_dict(pkt))
            self.assertEqual(rt.checksum, pkt.checksum)
            self.assertEqual(rt.knowledge_type, pkt.knowledge_type)
            self.assertEqual(len(rt.samples), len(pkt.samples))

        # 2) Compute Python reference results
        py_results: Dict[str, Dict[str, Any]] = {}
        cli_cases: List[Dict[str, Any]] = []
        for c in cases:
            pkt = c["packet"]
            expert = ExpertNetwork(
                expert_id=c["targetExpertId"],
                role="student_relay",
                primary_task=c["expectedTask"],
                layer_sizes=(2, 32, 32, 1),
                seed=42,
            )
            if c.get("preAcceptedPacketIds"):
                expert._accepted_packet_ids.extend(c["preAcceptedPacketIds"])  # noqa: SLF001

            can_hash = all(
                math.isfinite(s.x[0]) and math.isfinite(s.x[1]) and math.isfinite(s.y)
                for s in pkt.samples
            )
            recomputed = (
                compute_packet_checksum(
                    packet_id=pkt.packet_id,
                    source_expert_id=pkt.source_expert_id,
                    target_expert_id=pkt.target_expert_id,
                    model_version=pkt.model_version,
                    parent_knowledge_id=pkt.parent_knowledge_id,
                    knowledge_type=pkt.knowledge_type,
                    task_label=pkt.task_label,
                    created_at=pkt.created_at,
                    hop_count=pkt.hop_count,
                    max_hops=pkt.max_hops,
                    visited_experts=pkt.visited_experts,
                    samples=pkt.samples,
                    reasoning_traces=pkt.reasoning_traces,
                )
                if can_hash
                else ""
            )
            val = expert.validate_knowledge_packet(pkt, expected_task=c["expectedTask"])
            py_results[c["caseId"]] = {
                "recomputedChecksum": recomputed,
                "valid": val.valid,
                "rejectionCode": val.rejection_code,
            }
            cli_cases.append(
                {
                    "caseId": c["caseId"],
                    "targetExpertId": c["targetExpertId"],
                    "expectedTask": c["expectedTask"],
                    "preAcceptedPacketIds": c.get("preAcceptedPacketIds", []),
                    "packet": _sanitize_for_json(packet_to_canonical_dict(pkt)),
                }
            )

        # 3) Shared ModelSnapshot forward-pass parity
        bundle = build_dataset_bundle("multiply", 202603)
        eval_expert = ExpertNetwork(
            expert_id="parity_eval_expert",
            role="teacher",
            primary_task="multiply",
            layer_sizes=(2, 32, 32, 1),
            seed=202603,
        )
        eval_expert.train_local(bundle.teacher_train[:120], epochs=10, learning_rate=0.015, seed=77)
        snap = eval_expert.create_snapshot()
        probe_samples = bundle.independent_holdout[:50]
        py_preds = [eval_expert.predict(s.x) for s in probe_samples]
        py_mse = eval_expert.evaluate_mse(probe_samples)

        payload = {
            "packetCases": cli_cases,
            "snapshotParity": {
                "snapshot": {
                    "weights": snap.weights,
                    "biases": snap.biases,
                    "modelVersion": snap.model_version,
                    "knownTasks": snap.known_tasks,
                    "createdAt": snap.created_at,
                },
                "samples": [{"x": [s.x[0], s.x[1]], "y": s.y} for s in probe_samples],
            },
        }

        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
            json.dump(payload, tmp, ensure_ascii=False)
            tmp_path = Path(tmp.name)

        try:
            proc = subprocess.run(
                [tsx_bin, "tsx", "src/mns/crossImplCli.ts", str(tmp_path)],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=True,
            )
        finally:
            tmp_path.unlink(missing_ok=True)

        ts_out = json.loads(proc.stdout)

        # Assert 100% exact checksum, valid flag, and rejectionCode parity across all 14 cases
        ts_by_id = {r["caseId"]: r for r in ts_out["packetResults"]}
        self.assertEqual(set(ts_by_id.keys()), set(py_results.keys()))
        for case_id, py_res in py_results.items():
            ts_res = ts_by_id[case_id]
            self.assertEqual(
                ts_res["recomputedChecksum"],
                py_res["recomputedChecksum"],
                f"SHA-256 mismatch on case {case_id}",
            )
            self.assertEqual(
                ts_res["valid"],
                py_res["valid"],
                f"Validation boolean mismatch on case {case_id}",
            )
            self.assertEqual(
                ts_res["rejectionCode"],
                py_res["rejectionCode"],
                f"RejectionCode mismatch on case {case_id}: py={py_res['rejectionCode']} ts={ts_res['rejectionCode']}",
            )

        # Assert bit-close forward-pass prediction & MSE parity on shared ModelSnapshot (< 1e-12)
        ts_snap = ts_out["snapshotResult"]
        self.assertEqual(len(ts_snap["predictions"]), len(py_preds))
        for idx, (p_py, p_ts) in enumerate(zip(py_preds, ts_snap["predictions"])):
            self.assertLess(
                abs(p_py - p_ts),
                1e-12,
                f"Forward-pass mismatch at sample {idx}: py={p_py} ts={p_ts}",
            )
        self.assertLess(abs(py_mse - ts_snap["mse"]), 1e-12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
