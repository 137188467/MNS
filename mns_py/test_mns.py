from __future__ import annotations

import copy
import dataclasses
import math
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

from mns_py.cot import (
    ChainExecutor,
    ChainStepNode,
    StepCandidate,
    run_cot_distillation_ablation,
    run_cot_edge_feedback_ablation,
    run_hierarchical_cot_ablation,
    run_self_refine_cot_ablation,
)
from mns_py.crypto import compute_packet_checksum
from mns_py.datasets import (
    build_composite_benchmark,
    build_dataset_bundle,
    build_overlapping_composite_benchmark,
    build_poisoned_packet,
)
from mns_py.expert import ExpertNetwork
from mns_py.inference import (
    MultiExpertInferenceEngine,
    count_coordinate_overlap,
    default_output_contract,
)
from mns_py.mlp import HAS_NUMPY
from mns_py.orchestrator import CentralOrchestrator
from mns_py.types import MnsConfig, Sample, StepContract


class TestMns04Suite(unittest.TestCase):
    """
    MNS 0.4 自动化测试套件：同时兼容 `pytest -v mns_py/test_mns.py` 与 `python3 -m unittest`。
    在 Google Colab (NumPy 开启) 环境下运行全量 1600/1200/1500 样本与 75/60 轮训练；
    在无 NumPy 的纯 Python 环境下自动缩减局部测试样本规模并保持充足收敛轮次，确保快速精确验证。
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.teacher_epochs = 75 if HAS_NUMPY else 42
        cls.student_epochs = 60 if HAS_NUMPY else 44

    def _make_orch(
        self,
        *,
        replay_enabled: bool = True,
        replay_ratio: float = 0.30,
        max_hops: int = 3,
        prune_threshold: float = 0.25,
        lr_decay: str = "cosine",
    ) -> CentralOrchestrator:
        orch = CentralOrchestrator(
            MnsConfig(
                task_label="multiply",
                seed=202603,
                teacher_epochs=self.teacher_epochs,
                student_transfer_epochs=self.student_epochs,
                replay_enabled=replay_enabled,
                replay_ratio=replay_ratio,
                max_hops=max_hops,
                prune_threshold=prune_threshold,
                lr_decay=lr_decay,  # type: ignore[arg-type]
            )
        )
        if not HAS_NUMPY:
            orch.datasets.teacher_train = orch.datasets.teacher_train[:400]
            orch.datasets.transfer_query_ab = orch.datasets.transfer_query_ab[:300]
            orch.datasets.transfer_query_bc = orch.datasets.transfer_query_bc[:300]
            orch.datasets.student_b_old_train = orch.datasets.student_b_old_train[:250]
            orch.datasets.student_c_old_train = orch.datasets.student_c_old_train[:250]
            orch.datasets.independent_holdout = orch.datasets.independent_holdout[:400]
            orch.get_expert("network_B").load_old_task_memory(orch.datasets.student_b_old_train)
            orch.get_expert("network_C").load_old_task_memory(orch.datasets.student_c_old_train)
        return orch

    def test_01_valid_packet_accepted_and_improves_student_b(self) -> None:
        orch = self._make_orch(replay_enabled=True, replay_ratio=0.30)
        orch.train_baselines()
        pkt, rep = orch.transfer_knowledge(
            source_expert_id="network_A",
            target_expert_id="network_B",
            query_inputs=orch.datasets.transfer_query_ab,
        )
        self.assertTrue(rep.validation.valid)
        self.assertEqual(rep.outcome, "ACCEPTED")
        self.assertEqual(len(pkt.checksum), 64)
        self.assertGreater(rep.new_task_improvement_pct, 80.0 if not HAS_NUMPY else 90.0)
        self.assertLess(rep.new_task_mse_after, 0.015 if not HAS_NUMPY else 0.005)

    def test_02_wrong_recipient_rejected_without_mutation(self) -> None:
        orch = self._make_orch()
        orch.train_baselines()
        expert_a = orch.get_expert("network_A")
        expert_b = orch.get_expert("network_B")
        mse_before = expert_b.evaluate_mse(orch.datasets.independent_holdout)

        wrong_pkt = expert_a.emit_knowledge_packet(
            target_expert_id="network_C",
            task_label="multiply",
            query_inputs=orch.datasets.transfer_query_ab[:100],
            max_hops=3,
        )
        rep = expert_b.receive_and_learn(
            wrong_pkt,
            new_task_holdout=orch.datasets.independent_holdout,
            old_task_holdout=orch.datasets.student_b_old_holdout,
            epochs=10,
            replay_enabled=True,
            replay_ratio=0.30,
            max_forgetting_ratio=0.60,
            forgetting_abs_tolerance=0.008,
            min_improvement_ratio=0.10,
        )
        mse_after = expert_b.evaluate_mse(orch.datasets.independent_holdout)
        self.assertEqual(rep.outcome, "REJECTED_VALIDATION")
        self.assertFalse(rep.validation.valid)
        self.assertLess(abs(mse_before - mse_after), 1e-12)

    def test_03_corrupted_nan_range_duplicate_tampered_rejected(self) -> None:
        orch = self._make_orch()
        expert_a = orch.get_expert("network_A")
        expert_b = orch.get_expert("network_B")
        base_pkt = expert_a.emit_knowledge_packet(
            target_expert_id="network_B",
            task_label="multiply",
            query_inputs=orch.datasets.transfer_query_ab[:80],
            max_hops=3,
        )

        def _with_samples(pkt, new_samples, rehash: bool):
            updated = dataclasses.replace(pkt, samples=tuple(new_samples))
            if rehash:
                new_sum = compute_packet_checksum(
                    packet_id=updated.packet_id,
                    source_expert_id=updated.source_expert_id,
                    target_expert_id=updated.target_expert_id,
                    model_version=updated.model_version,
                    parent_knowledge_id=updated.parent_knowledge_id,
                    knowledge_type=updated.knowledge_type,
                    task_label=updated.task_label,
                    created_at=updated.created_at,
                    hop_count=updated.hop_count,
                    max_hops=updated.max_hops,
                    visited_experts=updated.visited_experts,
                    samples=updated.samples,
                )
                updated = dataclasses.replace(updated, checksum=new_sum)
            return updated

        nan_samples = list(base_pkt.samples)
        nan_samples[0] = Sample(x=nan_samples[0].x, y=math.nan)
        nan_pkt = _with_samples(base_pkt, nan_samples, rehash=False)

        range_samples = list(base_pkt.samples)
        range_samples[0] = Sample(x=(9.5, 0.2), y=range_samples[0].y)
        range_pkt = _with_samples(base_pkt, range_samples, rehash=True)

        dup_samples = list(base_pkt.samples)
        for i in range(1, 40):
            dup_samples[i] = Sample(x=dup_samples[0].x, y=dup_samples[0].y)
        dup_pkt = _with_samples(base_pkt, dup_samples, rehash=True)

        tampered_samples = list(base_pkt.samples)
        tampered_samples[5] = Sample(
            x=tampered_samples[5].x, y=tampered_samples[5].y + 0.25
        )
        tampered_pkt = _with_samples(base_pkt, tampered_samples, rehash=False)

        for bad_pkt in (nan_pkt, range_pkt, dup_pkt, tampered_pkt):
            res = expert_b.validate_knowledge_packet(bad_pkt)
            self.assertFalse(res.valid)
            self.assertIsNotNone(res.rejection_code)

    def test_04_poisoned_packet_triggers_snapshot_rollback(self) -> None:
        orch = self._make_orch()
        orch.train_baselines()
        expert_b = orch.get_expert("network_B")
        ver_before = expert_b.model_version
        probe_before = expert_b.predict((0.45, -0.65))

        poisoned = build_poisoned_packet(
            "network_A",
            "network_B",
            "multiply",
            orch.datasets.transfer_query_ab,
            3,
        )
        _, rep = orch.transfer_knowledge(
            source_expert_id="network_A",
            target_expert_id="network_B",
            custom_packet=poisoned,
        )
        ver_after = expert_b.model_version
        probe_after = expert_b.predict((0.45, -0.65))

        self.assertEqual(rep.outcome, "ROLLED_BACK")
        self.assertEqual(ver_before, ver_after)
        self.assertLess(abs(probe_before - probe_after), 1e-12)

    def test_05_replay_protects_old_task_within_threshold(self) -> None:
        no_replay_orch = self._make_orch(replay_enabled=False, replay_ratio=0.0)
        no_replay_orch.train_baselines()
        _, no_replay_rep = no_replay_orch.transfer_knowledge(
            source_expert_id="network_A",
            target_expert_id="network_B",
            query_inputs=no_replay_orch.datasets.transfer_query_ab,
        )

        replay_orch = self._make_orch(replay_enabled=True, replay_ratio=0.30)
        replay_orch.train_baselines()
        _, replay_rep = replay_orch.transfer_knowledge(
            source_expert_id="network_A",
            target_expert_id="network_B",
            query_inputs=replay_orch.datasets.transfer_query_ab,
        )

        self.assertEqual(no_replay_rep.outcome, "ROLLED_BACK")
        self.assertEqual(replay_rep.outcome, "ACCEPTED")
        self.assertIsNotNone(replay_rep.old_task_mse_before)
        self.assertIsNotNone(replay_rep.old_task_mse_after)
        assert (
            replay_rep.old_task_mse_before is not None
            and replay_rep.old_task_mse_after is not None
        )
        self.assertLessEqual(
            replay_rep.old_task_mse_after,
            replay_rep.old_task_mse_before * 1.6 + 0.008,
        )

    def test_06_multihop_provenance_chain_a_to_b_to_c(self) -> None:
        orch = self._make_orch(replay_enabled=True, replay_ratio=0.30, max_hops=3)
        orch.train_baselines()
        hop1, hop2 = orch.run_multi_hop_propagation()

        self.assertEqual(hop1[1].outcome, "ACCEPTED")
        self.assertIsNotNone(hop2)
        assert hop2 is not None
        p1, _r1 = hop1
        p2, r2 = hop2

        self.assertEqual(r2.outcome, "ACCEPTED")
        self.assertEqual(p1.hop_count, 1)
        self.assertIsNone(p1.parent_knowledge_id)
        self.assertEqual(p2.hop_count, 2)
        self.assertEqual(p2.parent_knowledge_id, p1.packet_id)
        self.assertEqual(len(p2.provenance_chain), 2)
        self.assertEqual(p2.provenance_chain[0].expert_id, "network_A")
        self.assertEqual(p2.provenance_chain[1].expert_id, "network_B")
        self.assertLess(r2.new_task_mse_after, 0.03 if not HAS_NUMPY else 0.008)

    def test_07_cycle_and_max_hop_guard(self) -> None:
        orch = self._make_orch(max_hops=2)
        expert_a = orch.get_expert("network_A")
        expert_b = orch.get_expert("network_B")
        expert_c = orch.get_expert("network_C")

        p1 = expert_a.emit_knowledge_packet(
            target_expert_id="network_B",
            task_label="multiply",
            query_inputs=orch.datasets.transfer_query_ab[:60],
            max_hops=2,
        )
        cycle_pkt = expert_b.emit_knowledge_packet(
            target_expert_id="network_A",
            task_label="multiply",
            query_inputs=orch.datasets.transfer_query_bc[:60],
            max_hops=2,
            parent_packet=p1,
        )
        self.assertFalse(expert_a.validate_knowledge_packet(cycle_pkt).valid)

        overflow_pkt = expert_b.emit_knowledge_packet(
            target_expert_id="network_C",
            task_label="multiply",
            query_inputs=orch.datasets.transfer_query_bc[:60],
            max_hops=2,
            parent_packet=cycle_pkt,
        )
        self.assertFalse(expert_c.validate_knowledge_packet(overflow_pkt).valid)

    def test_08_holdout_disjoint_and_ema_updates(self) -> None:
        bundle = build_dataset_bundle("multiply", 202603)
        train_keys = {f"{s.x[0]:.6f},{s.x[1]:.6f}" for s in bundle.teacher_train}
        overlap = sum(
            1 for s in bundle.independent_holdout if f"{s.x[0]:.6f},{s.x[1]:.6f}" in train_keys
        )
        self.assertEqual(overlap, 0)

        orch = self._make_orch()
        orch.train_baselines()
        w_before = next(
            e.weight
            for e in orch.get_connections()
            if e.from_expert == "network_A" and e.to_expert == "network_B"
        )
        orch.run_multi_hop_propagation()
        w_after = next(
            e.weight
            for e in orch.get_connections()
            if e.from_expert == "network_A" and e.to_expert == "network_B"
        )
        self.assertGreater(w_after, w_before)
        self.assertIn("network_A", orch.export_connections_json())

    def test_09_cosine_lr_improves_convergence(self) -> None:
        orch = self._make_orch(lr_decay="cosine")
        base = orch.train_baselines()
        teacher_curve = base["teacher_curve"]
        assert isinstance(teacher_curve, list)
        tail_losses = [float(m["train_loss"]) for m in teacher_curve[-10:]]
        max_tail = max(tail_losses)

        self.assertLess(float(base["teacher_holdout_mse"]), 0.004 if not HAS_NUMPY else 0.0005)
        self.assertLess(max_tail, 0.004 if not HAS_NUMPY else 0.0004)

    def test_10_dynamic_routing_and_pruning(self) -> None:
        orch = self._make_orch(prune_threshold=0.25)
        orch.train_baselines()
        orch.run_multi_hop_propagation()
        decision = orch.register_dynamic_candidate_and_route("network_C")

        pruned_d = next(
            (
                e
                for e in orch.get_connections()
                if e.from_expert == "network_D" and e.to_expert == "network_C"
            ),
            None,
        )
        self.assertIsNotNone(pruned_d)
        assert pruned_d is not None
        self.assertFalse(pruned_d.active)
        self.assertLess(pruned_d.weight, 0.25)
        self.assertIn("network_D->network_C", decision.pruned_edges)
        self.assertNotEqual(decision.selected_source_id, "network_D")
        self.assertEqual(decision.outcome, "ACCEPTED")

    def test_11_expert_composition_collaboration_gain(self) -> None:
        orch = self._make_orch()
        orch.train_baselines()
        orch.run_multi_hop_propagation()
        comp = orch.evaluate_collaboration_composition()

        self.assertTrue(comp.positive_gain)
        self.assertEqual(len(comp.regime_breakdown), 3)
        self.assertLess(comp.composed_mse, 0.025 if not HAS_NUMPY else 0.015)
        self.assertGreater(comp.collaboration_gain_pct, 70.0 if not HAS_NUMPY else 80.0)

    def test_12_output_contract_verification_and_violation(self) -> None:
        orch = self._make_orch()
        bm = build_composite_benchmark("multiply", 202603)
        contract = default_output_contract("multiply")

        experts = [
            orch.get_expert("network_A"),
            orch.get_expert("network_B"),
            orch.get_expert("network_C"),
        ]
        engine = MultiExpertInferenceEngine(experts, contract, seed=202603)
        res = engine.verify_output_contract(bm.calibration)
        self.assertTrue(res.valid)
        self.assertEqual(res.issues, [])

        mismatched_expert = ExpertNetwork(
            expert_id="network_bad_contract",
            role="student_leaf",
            primary_task="sin_cos_wave",
            layer_sizes=(2, 16, 1),
            seed=999,
        )
        bad_engine = MultiExpertInferenceEngine(
            [orch.get_expert("network_A"), mismatched_expert], contract, seed=202603
        )
        bad_res = bad_engine.verify_output_contract(bm.calibration)
        self.assertFalse(bad_res.valid)
        with self.assertRaises(ValueError):
            bad_engine.calibrate(bm.calibration)

    def test_13_joint_inference_strategies_and_sparse_calls(self) -> None:
        orch = self._make_orch()
        orch.train_baselines()
        orch.run_multi_hop_propagation()

        bm = build_composite_benchmark("multiply", 202603)
        self.assertEqual(count_coordinate_overlap(bm.calibration, bm.holdout), 0)

        report = orch.evaluate_joint_inference(benchmark_mode="disjoint_3regime")
        by_strat = {s.strategy: s for s in report.strategies}

        self.assertEqual(set(by_strat.keys()), {
            "best_single",
            "fixed_weight",
            "soft_gating",
            "top1_gating",
            "top2_gating",
        })
        self.assertAlmostEqual(by_strat["best_single"].avg_expert_calls, 1.0, places=6)
        self.assertAlmostEqual(by_strat["fixed_weight"].avg_expert_calls, 3.0, places=6)
        self.assertAlmostEqual(by_strat["soft_gating"].avg_expert_calls, 3.0, places=6)
        self.assertAlmostEqual(by_strat["top1_gating"].avg_expert_calls, 1.0, places=6)
        self.assertAlmostEqual(by_strat["top2_gating"].avg_expert_calls, 2.0, places=6)

        for strat in ("soft_gating", "top1_gating", "top2_gating"):
            self.assertGreater(
                by_strat[strat].gain_vs_best_single_pct, 75.0 if not HAS_NUMPY else 85.0
            )
            self.assertLess(
                by_strat[strat].holdout_mse, 0.025 if not HAS_NUMPY else 0.010
            )

        # Single-sample and batch reusable inference API check
        pred_top1 = orch.predict_joint((0.5, -0.5), strategy="top1_gating")
        self.assertEqual(pred_top1.expert_calls, 1)
        self.assertEqual(len(pred_top1.selected_experts), 1)
        pred_top2 = orch.predict_joint((0.5, -0.5), strategy="top2_gating")
        self.assertEqual(pred_top2.expert_calls, 2)
        self.assertAlmostEqual(sum(pred_top2.weights), 1.0, places=6)

    def test_14_boundary_blend_joint_inference(self) -> None:
        orch = self._make_orch()
        orch.train_baselines()
        orch.run_multi_hop_propagation()

        bm = build_overlapping_composite_benchmark("multiply", 202603)
        self.assertEqual(count_coordinate_overlap(bm.calibration, bm.holdout), 0)

        report = orch.evaluate_joint_inference(benchmark_mode="boundary_blend")
        by_strat = {s.strategy: s for s in report.strategies}
        self.assertEqual(len(by_strat["soft_gating"].regime_metrics), 4)
        self.assertGreater(
            by_strat["soft_gating"].gain_vs_best_single_pct,
            60.0 if not HAS_NUMPY else 70.0,
        )
        self.assertGreater(
            by_strat["top2_gating"].gain_vs_best_single_pct,
            60.0 if not HAS_NUMPY else 70.0,
        )

    def test_15_cot_step_contract_verification_and_backtracking(self) -> None:
        c1 = StepContract(
            step_id="step_1",
            description="produce s1",
            input_keys=("x1", "x2"),
            output_key="s1",
            value_range=(-2.0, 2.0),
        )
        c2 = StepContract(
            step_id="step_2",
            description="residual add",
            input_keys=("x1", "s1"),
            output_key="y",
            value_range=(-4.0, 4.0),
            combine_with_key="s1",
        )
        executor = ChainExecutor(
            "unit_test_chain",
            [
                ChainStepNode(
                    c1,
                    [
                        StepCandidate("bad_primary", lambda v: 9.9 if v[0] > 0 else v[0] * v[1]),
                        StepCandidate("safe_fallback", lambda v: v[0] * v[1]),
                    ],
                ),
                ChainStepNode(c2, [StepCandidate("delta_expert", lambda v: 0.5 * v[0])]),
            ],
        )
        trace_ok = executor.run({"x1": -0.5, "x2": 0.4})
        self.assertTrue(trace_ok.all_steps_verified)
        self.assertEqual(trace_ok.backtrack_count, 0)
        self.assertEqual(trace_ok.total_expert_calls, 2)
        self.assertAlmostEqual(trace_ok.final_output, (-0.5 * 0.4) + 0.5 * (-0.5), places=6)

        trace_bt = executor.run({"x1": 0.6, "x2": 0.5})
        self.assertTrue(trace_bt.all_steps_verified)
        self.assertEqual(trace_bt.backtrack_count, 1)
        self.assertEqual(trace_bt.total_expert_calls, 3)
        self.assertTrue(trace_bt.steps[0].backtracked)
        self.assertEqual(trace_bt.steps[0].expert_id, "safe_fallback")
        self.assertAlmostEqual(trace_bt.final_output, (0.6 * 0.5) + 0.5 * 0.6, places=6)

    def test_16_hierarchical_cot_beats_direct_baselines(self) -> None:
        report = run_hierarchical_cot_ablation(
            seed=202603,
            e2e_train_count=120 if not HAS_NUMPY else 200,
            holdout_count=250 if not HAS_NUMPY else 800,
            specialist_train_count=350 if not HAS_NUMPY else 900,
            epochs=45 if not HAS_NUMPY else 85,
        )
        by_m = {m.method: m for m in report.methods}
        self.assertLess(by_m["cot_scheduled"].holdout_mse, by_m["direct_mlp"].holdout_mse)
        self.assertLess(by_m["cot_scheduled"].holdout_mse, by_m["direct_deep_mlp"].holdout_mse)
        self.assertGreater(by_m["cot_scheduled"].gain_vs_direct_pct, 50.0)
        self.assertGreater(by_m["cot_verified_fallback"].backtrack_rate_pct, 10.0)
        self.assertAlmostEqual(
            by_m["cot_verified_fallback"].holdout_mse,
            by_m["cot_scheduled"].holdout_mse,
            places=5,
        )

    def test_17_self_refine_cot_improves_over_draft_and_direct(self) -> None:
        report = run_self_refine_cot_ablation(
            seed=202603,
            train_count=180 if not HAS_NUMPY else 360,
            holdout_count=250 if not HAS_NUMPY else 800,
            epochs=45 if not HAS_NUMPY else 80,
        )
        by_m = {m.method: m for m in report.methods}
        self.assertLess(by_m["cot_self_refine"].holdout_mse, by_m["step2_draft_only"].holdout_mse)
        self.assertLess(by_m["cot_self_refine"].holdout_mse, by_m["direct_mlp"].holdout_mse)
        self.assertGreater(len(report.sample_traces), 0)
        self.assertEqual(len(report.sample_traces[0].steps), 3)

    def test_18_cot_trace_packet_distillation_and_tamper_guard(self) -> None:
        report = run_cot_distillation_ablation(
            seed=202603,
            query_count=200 if not HAS_NUMPY else 450,
            holdout_count=250 if not HAS_NUMPY else 800,
            epochs=45 if not HAS_NUMPY else 80,
        )
        by_m = {m.method: m for m in report.methods}
        st_pseudo = by_m["student_pseudo_mlp"]
        st_deep = by_m["student_pseudo_deep"]
        st_cot = by_m["student_cot_distill"]

        self.assertTrue(report.tampered_packet_rejected)
        self.assertTrue(st_cot.packet_valid)
        self.assertEqual(st_cot.outcome, "ACCEPTED")
        self.assertTrue(st_cot.old_task_protected)
        self.assertLess(st_cot.holdout_mse, st_pseudo.holdout_mse)
        self.assertLess(st_cot.holdout_mse, st_deep.holdout_mse)
        self.assertGreater(st_cot.gain_vs_pseudo_pct, 50.0)

    def test_19_cot_backtrack_feeds_ema_and_prunes_faulty_step_edge(self) -> None:
        report = run_cot_edge_feedback_ablation(
            seed=202603,
            probe_count=30,
            steady_count=120 if not HAS_NUMPY else 470,
            epochs=40 if not HAS_NUMPY else 75,
        )
        self.assertIn("expert_wave_faulty_primary->step_1_wave", report.pruned_edges)
        self.assertGreater(report.probe_backtrack_rate_pct, 0.0)
        self.assertEqual(report.steady_backtrack_rate_pct, 0.0)
        self.assertAlmostEqual(report.steady_avg_calls, 3.0, places=4)
        self.assertLess(report.steady_mse, 0.015 if not HAS_NUMPY else 0.005)

    def test_20_knowledge_packet_immutability(self) -> None:
        orch = self._make_orch()
        expert_a = orch.get_expert("network_A")
        pkt = expert_a.emit_knowledge_packet(
            target_expert_id="network_B",
            task_label="multiply",
            query_inputs=orch.datasets.transfer_query_ab[:40],
            max_hops=3,
        )
        self.assertIsInstance(pkt.samples, tuple)
        self.assertIsInstance(pkt.visited_experts, tuple)
        self.assertIsInstance(pkt.provenance_chain, tuple)

        with self.assertRaises(dataclasses.FrozenInstanceError):
            pkt.checksum = "0" * 64  # type: ignore[misc]
        with self.assertRaises(TypeError):
            pkt.samples[0] = Sample(x=(0.0, 0.0), y=0.0)  # type: ignore[index]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            pkt.samples[0].y = 9.9  # type: ignore[misc]

    def test_21_duplicate_packet_idempotency_and_mid_training_exception_abort(self) -> None:
        orch = self._make_orch()
        orch.train_baselines()
        expert_a = orch.get_expert("network_A")
        expert_b = orch.get_expert("network_B")

        pkt = expert_a.emit_knowledge_packet(
            target_expert_id="network_B",
            task_label="multiply",
            query_inputs=orch.datasets.transfer_query_ab,
            max_hops=3,
        )

        # 1) Mid-training exception must abort transaction without mutating live weights or version
        ver_before = expert_b.model_version
        probe_before = expert_b.predict((0.42, -0.57))

        def _crash_at_epoch_3(epoch: int, _loss: float) -> None:
            if epoch == 3:
                raise RuntimeError("simulated mid-training crash")

        aborted_rep = expert_b.receive_and_learn(
            pkt,
            new_task_holdout=orch.datasets.independent_holdout,
            old_task_holdout=orch.datasets.student_b_old_holdout,
            epochs=20,
            replay_enabled=True,
            replay_ratio=0.30,
            max_forgetting_ratio=0.60,
            forgetting_abs_tolerance=0.008,
            min_improvement_ratio=0.10,
            on_epoch_hook=_crash_at_epoch_3,
        )
        self.assertEqual(aborted_rep.outcome, "ROLLED_BACK")
        self.assertIn("simulated mid-training crash", aborted_rep.rollback_reason or "")
        self.assertEqual(expert_b.model_version, ver_before)
        self.assertLess(abs(expert_b.predict((0.42, -0.57)) - probe_before), 1e-12)
        self.assertEqual(expert_b.get_transaction_stats().aborted_exceptions, 1)

        # 2) Same packet can now succeed cleanly after aborted transaction
        ok_rep = expert_b.receive_and_learn(
            pkt,
            new_task_holdout=orch.datasets.independent_holdout,
            old_task_holdout=orch.datasets.student_b_old_holdout,
            epochs=self.student_epochs,
            replay_enabled=True,
            replay_ratio=0.30,
            max_forgetting_ratio=0.60,
            forgetting_abs_tolerance=0.008,
            min_improvement_ratio=0.10,
        )
        self.assertEqual(ok_rep.outcome, "ACCEPTED")
        ver_committed = expert_b.model_version
        probe_committed = expert_b.predict((0.42, -0.57))

        # 3) Duplicate replay of the exact same packet_id must be rejected without mutation
        dup_rep = expert_b.receive_and_learn(
            pkt,
            new_task_holdout=orch.datasets.independent_holdout,
            old_task_holdout=orch.datasets.student_b_old_holdout,
            epochs=10,
            replay_enabled=True,
            replay_ratio=0.30,
            max_forgetting_ratio=0.60,
            forgetting_abs_tolerance=0.008,
            min_improvement_ratio=0.10,
        )
        self.assertEqual(dup_rep.outcome, "REJECTED_VALIDATION")
        self.assertEqual(dup_rep.validation.rejection_code, "DUPLICATE_PACKET")
        self.assertEqual(expert_b.model_version, ver_committed)
        self.assertLess(abs(expert_b.predict((0.42, -0.57)) - probe_committed), 1e-12)

    def test_22_concurrent_updates_and_lockfree_readers_consistency(self) -> None:
        orch = self._make_orch()
        orch.train_baselines()
        expert_a = orch.get_expert("network_A")
        expert_b = orch.get_expert("network_B")

        valid_pkt = expert_a.emit_knowledge_packet(
            target_expert_id="network_B",
            task_label="multiply",
            query_inputs=orch.datasets.transfer_query_ab,
            max_hops=3,
        )
        poison_pkt = build_poisoned_packet(
            "network_A",
            "network_B",
            "multiply",
            orch.datasets.transfer_query_ab,
            3,
        )

        # Capture exact pre-commit baseline prediction; readers must only ever observe
        # either pre-commit or post-commit finite predictions (never poisoned/partial state)
        probe_x = (0.6, -0.5)
        pre_val = expert_b.predict(probe_x)
        stop_readers = threading.Event()
        observed_values: list[float] = []

        def _reader_loop() -> None:
            while not stop_readers.is_set():
                val = expert_b.predict(probe_x)
                observed_values.append(val)
                time.sleep(0.0005)

        reader_thread = threading.Thread(target=_reader_loop)
        reader_thread.start()

        def _submit(pkt):
            return expert_b.receive_and_learn(
                pkt,
                new_task_holdout=orch.datasets.independent_holdout,
                old_task_holdout=orch.datasets.student_b_old_holdout,
                epochs=self.student_epochs,
                replay_enabled=True,
                replay_ratio=0.30,
                max_forgetting_ratio=0.60,
                forgetting_abs_tolerance=0.008,
                min_improvement_ratio=0.10,
            )

        try:
            # Concurrently submit 2 identical valid packets + 1 poisoned packet
            with ThreadPoolExecutor(max_workers=3) as pool:
                futs = [
                    pool.submit(_submit, valid_pkt),
                    pool.submit(_submit, valid_pkt),
                    pool.submit(_submit, poison_pkt),
                ]
                reports = [f.result() for f in futs]
        finally:
            stop_readers.set()
            reader_thread.join(timeout=5.0)

        post_val = expert_b.predict(probe_x)
        outcomes = [r.outcome for r in reports]
        self.assertEqual(outcomes.count("ACCEPTED"), 1)
        self.assertEqual(outcomes.count("REJECTED_VALIDATION"), 1)
        self.assertEqual(outcomes.count("ROLLED_BACK"), 1)

        # Every concurrent reader observation must match EITHER pre_val OR post_val (atomic swap!)
        self.assertGreater(len(observed_values), 0)
        for v in observed_values:
            self.assertTrue(
                abs(v - pre_val) < 1e-12 or abs(v - post_val) < 1e-12,
                f"Reader observed non-atomic intermediate/poisoned prediction {v} (pre={pre_val}, post={post_val})",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
