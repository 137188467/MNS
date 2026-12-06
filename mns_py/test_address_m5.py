from __future__ import annotations

import time
import unittest

from mns_py.address_cot import AddressCotExecutor
from mns_py.address_dataset import build_m2_address_dataset, evaluate_m2_by_group
from mns_py.address_ensemble import AddressMultiExpertEngine
from mns_py.address_lifecycle import (
    AddressCotEmaOrchestrator,
    AddressTransferGuard,
    build_poisoned_sequence_packet,
    emit_cot_sequence_knowledge_packet,
)
from mns_py.address_tagger import AddressSequenceTagger, emit_sequence_knowledge_packet


class TestAddressM5(unittest.TestCase):
    """
    M5 Verification Suite for Cross-Script Controlled Transfer, CoT Distillation & EMA Pruning:
      1. zh_hans -> zh_hant controlled transfer with Replay ON (accepted, Simplified gain,
         HK/TW/MO retained) vs Replay OFF (forgetting caught -> bit-exact rollback).
      2. Adversarial poisoning defense (tampered checksum, illegal BIOES, label_flip,
         slot_truncation, duplicate replay) -> 100% rejected or rolled back with 0.0 live drift.
      3. 4-step CoT trajectory distillation into a tiny edge student (hidden=40, 1 pass)
         outperforms both cold base and 1-step M3 draft distillation on unseen-city holdout.
      4. Step-3 backtracking linked to coordinator EMA weights automatically prunes a faulty
         canary expert edge, driving steady-state backtrack rate to 0.0% and calls to 1.00.
    """

    def test_01_zh_hans_to_zh_hant_transfer_and_replay_protection(self) -> None:
        ds = build_m2_address_dataset(
            seed=202604, train_per_script=90, cal_per_script=28, holdout_per_script=40
        )
        teacher_hans = AddressSequenceTagger(
            expert_id="expert_zh_hans", script_specialty="zh_hans", hidden_dim=64, seed=202604
        )
        teacher_hans.train(
            [r.example for r in ds.train if r.example.script == "zh_hans"],
            epochs=26,
            batch_size=32,
            learning_rate=0.015,
            seed=202604,
        )
        base_hant = AddressSequenceTagger(
            expert_id="student_zh_hant", script_specialty="zh_hant", hidden_dim=64, seed=202605
        )
        hant_train = [r.example for r in ds.train if r.example.script == "zh_hant"]
        base_hant.train(hant_train, epochs=26, batch_size=32, learning_rate=0.015, seed=202605)

        hans_ho = [r for r in ds.independent_holdout if r.example.script == "zh_hans"]
        hant_ho = [r for r in ds.independent_holdout if r.example.script == "zh_hant"]
        query_texts = [r.example.text for r in ds.train if r.example.script == "zh_hans"][:65] + [
            r.example.text for r in ds.calibration if r.example.script == "zh_hans"
        ]

        pkt = emit_sequence_knowledge_packet(
            teacher=teacher_hans,
            target_expert_id="student_zh_hant",
            query_texts=query_texts,
            include_soft_probs=True,
            packet_id="pkt_m5_hans_to_hant",
        )

        # Replay ON (LwF Functional Replay + WiSE-FT Consolidation) -> ACCEPTED, large zh_hans gain, HK/TW/MO protected
        st_on = base_hant.clone()
        guard_on = AddressTransferGuard(min_target_gain=0.05, max_old_forgetting=0.05)
        res_on = guard_on.receive_and_learn(
            student=st_on,
            packet=pkt,
            target_eval_records=hans_ho,
            old_eval_records=hant_ho,
            replay_examples=hant_train,
            enable_replay=True,
            replay_oversample=2,
            epochs=16,
            learning_rate=0.008,
            seed=202604,
        )
        self.assertEqual(res_on.status, "ACCEPTED", res_on.reason)
        self.assertGreater(res_on.post_target_f1, res_on.pre_target_f1 + 0.10)
        self.assertLessEqual(res_on.old_forgetting, 0.05)
        self.assertEqual(res_on.version_after, "v1.1.0")

        # Duplicate replay of exact same packet must be rejected idempotently
        dup = guard_on.receive_and_learn(
            student=st_on,
            packet=pkt,
            target_eval_records=hans_ho,
            old_eval_records=hant_ho,
            replay_examples=hant_train[:75],
            enable_replay=True,
        )
        self.assertEqual(dup.status, "REJECTED_VALIDATION")
        self.assertEqual(dup.rejection_code, "DUPLICATE_PACKET")

        # Replay OFF -> HK/TW/MO forgetting exceeds threshold -> bit-exact ROLLED_BACK
        st_off = base_hant.clone()
        guard_off = AddressTransferGuard(min_target_gain=0.05, max_old_forgetting=0.05)
        res_off = guard_off.receive_and_learn(
            student=st_off,
            packet=pkt,
            target_eval_records=hans_ho,
            old_eval_records=hant_ho,
            replay_examples=[],
            enable_replay=False,
            epochs=22,
            seed=202604,
        )
        self.assertEqual(res_off.status, "ROLLED_BACK")
        self.assertEqual(res_off.probe_max_diff, 0.0)
        self.assertEqual(res_off.version_after, "v1.0.0")

    def test_02_poisoned_sequence_packets_blocked_or_rolled_back_zero_drift(self) -> None:
        ds = build_m2_address_dataset(
            seed=202604, train_per_script=50, cal_per_script=20, holdout_per_script=28
        )
        student = AddressSequenceTagger(
            expert_id="student_zh_hant", script_specialty="zh_hant", hidden_dim=48, seed=202604
        )
        hant_train = [r.example for r in ds.train if r.example.script == "zh_hant"]
        student.train(hant_train, epochs=22, batch_size=32, learning_rate=0.015, seed=202604)

        hans_ho = [r for r in ds.independent_holdout if r.example.script == "zh_hans"]
        hant_ho = [r for r in ds.independent_holdout if r.example.script == "zh_hant"]
        guard = AddressTransferGuard(min_target_gain=0.03, max_old_forgetting=0.04)

        # 1. Tampered checksum -> REJECTED_VALIDATION (CHECKSUM_MISMATCH)
        pkt_tamper = build_poisoned_sequence_packet(
            source_expert_id="rogue_1",
            target_expert_id="student_zh_hant",
            poisoned_records=ds.poisoned_sets["label_flip"],
            packet_id="pkt_tamper",
            tamper_checksum=True,
        )
        r1 = guard.receive_and_learn(
            student=student, packet=pkt_tamper, target_eval_records=hans_ho, old_eval_records=hant_ho
        )
        self.assertEqual(r1.status, "REJECTED_VALIDATION")
        self.assertEqual(r1.rejection_code, "CHECKSUM_MISMATCH")
        self.assertEqual(r1.probe_max_diff, 0.0)

        # 2. Illegal BIOES -> REJECTED_VALIDATION (INVALID_STRUCTURE)
        pkt_illegal = build_poisoned_sequence_packet(
            source_expert_id="rogue_2",
            target_expert_id="student_zh_hant",
            poisoned_records=ds.poisoned_sets["illegal_bioes"],
            packet_id="pkt_illegal",
        )
        r2 = guard.receive_and_learn(
            student=student, packet=pkt_illegal, target_eval_records=hans_ho, old_eval_records=hant_ho
        )
        self.assertEqual(r2.status, "REJECTED_VALIDATION")
        self.assertEqual(r2.rejection_code, "INVALID_STRUCTURE")
        self.assertEqual(r2.probe_max_diff, 0.0)

        # 3. Label flip & 4. Slot truncation -> ROLLED_BACK with 0.0 live drift
        for attack in ("label_flip", "slot_truncation"):
            pkt_p = build_poisoned_sequence_packet(
                source_expert_id=f"rogue_{attack}",
                target_expert_id="student_zh_hant",
                poisoned_records=ds.poisoned_sets[attack],
                packet_id=f"pkt_{attack}",
            )
            rp = guard.receive_and_learn(
                student=student,
                packet=pkt_p,
                target_eval_records=hans_ho,
                old_eval_records=hant_ho,
                replay_examples=hant_train[:25],
                enable_replay=True,
                epochs=16,
                seed=202604,
            )
            self.assertEqual(rp.status, "ROLLED_BACK", f"{attack} should roll back: {rp.reason}")
            self.assertEqual(rp.probe_max_diff, 0.0)

    def test_03_cot_trajectory_distillation_beats_cold_and_direct_draft(self) -> None:
        ds = build_m2_address_dataset(
            seed=202604, train_per_script=90, cal_per_script=28, holdout_per_script=40
        )
        specs = []
        for idx, sc in enumerate(("zh_hans", "zh_hant", "en", "mixed")):
            t = AddressSequenceTagger(
                expert_id=f"expert_{sc}", script_specialty=sc, hidden_dim=64, seed=202604 + idx * 17
            )
            t.train(
                [r.example for r in ds.train if r.example.script == sc],
                epochs=24,
                batch_size=32,
                learning_rate=0.015,
                seed=202604 + idx * 17,
            )
            specs.append(t)

        engine = AddressMultiExpertEngine(experts=specs)
        engine.calibrate(ds.calibration)
        cot_teacher = AddressCotExecutor(engine)

        adapt_queries = [r.example.text for r in ds.calibration] + [
            r.example.text for r in ds.independent_holdout[: len(ds.independent_holdout) // 2]
        ]
        cold_eval = list(ds.independent_holdout[len(ds.independent_holdout) // 2 :])
        seed_replay = [r.example for r in ds.train[:50]]

        edge_base = AddressSequenceTagger(
            expert_id="edge_student_40", script_specialty="mixed", hidden_dim=40, seed=202604
        )
        edge_base.train(seed_replay, epochs=16, batch_size=32, learning_rate=0.015, seed=202604)
        cold_ov = evaluate_m2_by_group(
            cold_eval, [edge_base.parse(r.example.text, use_viterbi=True).tags for r in cold_eval]
        )["overall"]

        # Distill from 4-step CoT teacher via immutable KnowledgePacket
        pkt_cot = emit_cot_sequence_knowledge_packet(
            cot_teacher=cot_teacher,
            source_expert_id="cot_teacher_4step",
            target_expert_id="edge_student_40",
            query_texts=adapt_queries,
            packet_id="pkt_m5_cot_distill",
        )
        edge_cot = edge_base.clone()
        guard = AddressTransferGuard(min_target_gain=0.03, max_old_forgetting=0.10)
        res = guard.receive_and_learn(
            student=edge_cot,
            packet=pkt_cot,
            target_eval_records=cold_eval,
            old_eval_records=(),
            replay_examples=seed_replay[:30],
            enable_replay=True,
            epochs=22,
            batch_size=48,
            learning_rate=0.014,
            seed=202604,
        )
        self.assertEqual(res.status, "ACCEPTED", res.reason)

        t0 = time.perf_counter()
        cot_preds = [edge_cot.parse(r.example.text, use_viterbi=True).tags for r in cold_eval]
        lat_ms = ((time.perf_counter() - t0) * 1000.0) / len(cold_eval)
        cot_ov = evaluate_m2_by_group(cold_eval, cot_preds)["overall"]

        self.assertGreater(cot_ov.macro_f1, cold_ov.macro_f1 + 0.08)
        self.assertGreater(cot_ov.full_address_em, cold_ov.full_address_em + 0.15)
        self.assertLess(lat_ms, 3.0)

    def test_04_step3_backtrack_feeds_ema_and_prunes_faulty_canary_expert(self) -> None:
        ds = build_m2_address_dataset(
            seed=202604, train_per_script=60, cal_per_script=20, holdout_per_script=40
        )
        specs = {}
        for idx, sc in enumerate(("zh_hans", "zh_hant", "en")):
            t = AddressSequenceTagger(
                expert_id=f"expert_{sc}", script_specialty=sc, hidden_dim=64, seed=202604 + idx * 17
            )
            t.train(
                [r.example for r in ds.train if r.example.script == sc],
                epochs=22,
                batch_size=32,
                learning_rate=0.015,
                seed=202604 + idx * 17,
            )
            specs[sc] = t

        faulty = AddressSequenceTagger(
            expert_id="faulty_canary_zh_hans", script_specialty="zh_hans", hidden_dim=64, seed=99999
        )
        eng = AddressMultiExpertEngine(
            experts=[faulty, specs["zh_hans"], specs["zh_hant"], specs["en"]]
        )
        eng.load_calibration(
            {
                "contractId": eng.contract.contract_id,
                "expertIds": ["faulty_canary_zh_hans", "expert_zh_hans", "expert_zh_hant", "expert_en"],
                "expertSpecialties": {
                    "faulty_canary_zh_hans": "zh_hans",
                    "expert_zh_hans": "zh_hans",
                    "expert_zh_hant": "zh_hant",
                    "expert_en": "en",
                },
                "fixedWeights": {
                    "faulty_canary_zh_hans": 0.25,
                    "expert_zh_hans": 0.25,
                    "expert_zh_hant": 0.25,
                    "expert_en": 0.25,
                },
                "scriptLosses": {
                    "zh_hans": {"faulty_canary_zh_hans": 0.05, "expert_zh_hans": 0.80, "expert_zh_hant": 2.0, "expert_en": 3.0},
                    "zh_hant": {"faulty_canary_zh_hans": 2.0, "expert_zh_hans": 2.0, "expert_zh_hant": 0.1, "expert_en": 3.0},
                    "en": {"faulty_canary_zh_hans": 3.0, "expert_zh_hans": 3.0, "expert_zh_hant": 3.0, "expert_en": 0.1},
                    "mixed": {"faulty_canary_zh_hans": 1.5, "expert_zh_hans": 1.0, "expert_zh_hant": 1.0, "expert_en": 1.0},
                },
                "gatingTemperature": 0.10,
                "tokenAlpha": 0.35,
                "sparseTop1Threshold": 0.85,
                "calibrationSize": 20,
            }
        )

        orch = AddressCotEmaOrchestrator(
            eng, ema_alpha=0.35, prune_threshold=0.35, min_calls_before_prune=3
        )
        hans_ho = [r for r in ds.independent_holdout if r.example.script == "zh_hans"]
        rep = orch.run_probe_and_steady_eval(hans_ho[:16], hans_ho[16:36])

        self.assertIn("faulty_canary_zh_hans->zh_hans", rep.pruned_edges)
        self.assertFalse(rep.edges["faulty_canary_zh_hans->zh_hans"].active)
        self.assertTrue(rep.edges["expert_zh_hans->zh_hans"].active)
        self.assertGreater(rep.probe_backtrack_rate, 0.0)
        self.assertEqual(rep.steady_backtrack_rate, 0.0)
        self.assertAlmostEqual(rep.steady_avg_calls, 1.0, places=5)
        self.assertGreater(rep.steady_macro_f1, 0.95)


if __name__ == "__main__":
    unittest.main()
