from __future__ import annotations

import dataclasses
import json
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

from mns_py.address_schema import (
    BIOES_TAGS,
    TAG_TO_ID,
    bioes_to_spans,
    detect_script_profile,
    evaluate_address_predictions,
    spans_to_bioes,
    tokenize_address,
)
from mns_py.address_tagger import (
    ADDRESS_FEATURE_DIM,
    AddressSequenceTagger,
    build_m1_starter_address_corpus,
    emit_sequence_knowledge_packet,
    extract_address_token_features,
    is_legal_bioes_end,
    is_legal_bioes_start,
    is_legal_bioes_transition,
    viterbi_decode_bioes,
)


class TestAddressM0M1(unittest.TestCase):
    """
    M0 + M1 Verification Suite for Multilingual Address Recognition:
      - M0: AddressContract, 41 BIOES tags, lossless zh_hans/zh_hant/en/mixed tokenizer,
            script detection, span<->BIOES roundtrip, and KPI metrics
      - M1: Multi-class Softmax/Cross-Entropy CpuMlp, 96-dim FNV-1a/keyword features,
            constrained Viterbi BIOES decoder, immutable sequence_pseudo_labels distillation,
            and Python <-> TypeScript shared-snapshot exact parity (< 1e-12)
    """

    def test_01_m0_tokenizer_script_and_bioes_roundtrip(self) -> None:
        self.assertEqual(len(BIOES_TAGS), 41)

        self.assertEqual(detect_script_profile("广东省深圳市南山区粤海街道高新南一道9号").dominant, "zh_hans")
        self.assertEqual(detect_script_profile("臺灣臺北市信義區市府路1號3樓").dominant, "zh_hant")
        self.assertEqual(detect_script_profile("Apt 4B, 350 Fifth Ave, New York, NY 10118, USA").dominant, "en")
        self.assertEqual(detect_script_profile("HK 九龍 Nathan Rd 688號 Flat 12A").dominant, "mixed")

        train, holdout = build_m1_starter_address_corpus(seed=202603)
        train_texts = {ex.text for ex in train}
        holdout_texts = {ex.text for ex in holdout}
        self.assertEqual(len(train_texts & holdout_texts), 0)

        # Verify 100% lossless span -> BIOES -> span roundtrip across all 4 script categories
        for ex in [*train[:40], *holdout[:40]]:
            tokens = tokenize_address(ex.text)
            tags = spans_to_bioes(tokens, ex.spans)
            reconstructed = bioes_to_spans(ex.text, tokens, tags)
            self.assertEqual(
                [(s.slot, s.start, s.end, s.text) for s in reconstructed],
                [(s.slot, s.start, s.end, s.text) for s in ex.spans],
                f"Roundtrip mismatch for: {ex.text}",
            )

    def test_02_m1_viterbi_enforces_legal_bioes_transitions(self) -> None:
        num_tags = len(BIOES_TAGS)
        # Craft adversarial probabilities where greedy argmax picks ILLEGAL transitions:
        #   t=0: prefers I-ROAD (illegal start!)
        #   t=1: prefers B-ADMIN1
        #   t=2: prefers E-ROAD (mismatched slot with B-ADMIN1!)
        #   t=3: prefers B-UNIT (illegal dangling B- at end!)
        adv_probs = []
        forced_bad = ["I-ROAD", "B-ADMIN1", "E-ROAD", "B-UNIT"]
        for bad_tag in forced_bad:
            row = [0.005] * num_tags
            row[TAG_TO_ID[bad_tag]] = 0.80
            s = sum(row)
            adv_probs.append([v / s for v in row])

        decoded = viterbi_decode_bioes(adv_probs)
        self.assertEqual(len(decoded), 4)
        self.assertTrue(is_legal_bioes_start(decoded[0]))
        self.assertTrue(is_legal_bioes_end(decoded[-1]))
        for i in range(len(decoded) - 1):
            self.assertTrue(
                is_legal_bioes_transition(decoded[i], decoded[i + 1]),
                f"Illegal transition in Viterbi output: {decoded[i]} -> {decoded[i + 1]}",
            )

    def test_03_m1_tagger_training_eval_and_sequence_packet_distillation(self) -> None:
        train, holdout = build_m1_starter_address_corpus(seed=202603)
        teacher = AddressSequenceTagger(
            expert_id="addr_teacher_m1",
            script_specialty="mixed",
            hidden_dim=64,
            seed=202603,
        )
        curve = teacher.train(train, epochs=35, batch_size=64, learning_rate=0.015, seed=202603)
        self.assertGreater(len(curve), 0)
        self.assertLess(curve[-1].train_loss, curve[0].train_loss)

        t0 = time.perf_counter()
        pred_tags = [teacher.parse(ex.text, use_viterbi=True).tags for ex in holdout]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        report = evaluate_address_predictions(holdout, pred_tags, total_latency_ms=elapsed_ms)

        self.assertGreater(report.macro_f1, 0.90)
        self.assertGreater(report.full_address_em, 0.80)
        self.assertLess(report.avg_latency_ms, 5.0)

        # Verify immutable KnowledgePacket(knowledge_type="sequence_pseudo_labels") + soft distillation
        query_texts = [ex.text for ex in train[:120]]
        seq_pkt = emit_sequence_knowledge_packet(
            teacher=teacher,
            target_expert_id="addr_student_m1",
            query_texts=query_texts,
            include_soft_probs=True,
        )
        self.assertEqual(seq_pkt.knowledge_type, "sequence_pseudo_labels")
        self.assertEqual(len(seq_pkt.checksum), 64)
        self.assertIsNotNone(seq_pkt.sequence_samples)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            seq_pkt.checksum = "0" * 64  # type: ignore[misc]

        # Distill fresh student from soft token probabilities inside sequence KnowledgePacket
        student = AddressSequenceTagger(
            expert_id="addr_student_m1",
            script_specialty="mixed",
            hidden_dim=48,
            seed=202699,
        )
        assert seq_pkt.sequence_samples is not None
        student.train_from_soft_sequences(
            [s.text for s in seq_pkt.sequence_samples],
            [s.token_probs for s in seq_pkt.sequence_samples if s.token_probs is not None],
            epochs=35,
            batch_size=64,
            learning_rate=0.015,
            seed=202699,
        )
        st_preds = [student.parse(ex.text, use_viterbi=True).tags for ex in holdout]
        st_report = evaluate_address_predictions(holdout, st_preds)
        self.assertGreater(st_report.macro_f1, 0.85)

    def test_04_m1_python_ts_address_shared_snapshot_parity(self) -> None:
        tsx_bin = shutil.which("npx") or shutil.which("npx.cmd")
        if tsx_bin is None:
            self.skipTest("npx not available in PATH")

        train, _ = build_m1_starter_address_corpus(seed=202603)
        tagger = AddressSequenceTagger(
            expert_id="addr_parity_teacher",
            script_specialty="mixed",
            hidden_dim=48,
            seed=202603,
        )
        tagger.train(train[:80], epochs=12, batch_size=64, learning_rate=0.015, seed=202603)
        snap = tagger.export_snapshot()

        probe_texts = [
            "广东省深圳市南山区粤海街道高新南一道9号3栋502室518057",
            "110臺灣臺北市信義區市府路1號3樓",
            "Apt 4B , 350 Fifth Ave , New York , NY 10118 , USA",
            "HK 九龍 Nathan Rd 688號 Flat 12A",
        ]

        payload = {
            "addressParity": {
                "snapshot": {
                    "weights": snap.weights,
                    "biases": snap.biases,
                    "modelVersion": snap.model_version,
                    "knownTasks": snap.known_tasks,
                    "createdAt": snap.created_at,
                },
                "texts": probe_texts,
            }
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

        ts_results = json.loads(proc.stdout)["addressResult"]
        self.assertEqual(len(ts_results), len(probe_texts))

        for text, ts_item in zip(probe_texts, ts_results):
            py_tokens, py_probs = tagger.predict_token_probs(text)
            py_parsed = tagger.parse(text, use_viterbi=True)
            py_f0 = extract_address_token_features(py_tokens, 0)

            self.assertEqual(ts_item["tokens"], [t.text for t in py_tokens])
            self.assertEqual(len(ts_item["firstTokenFeatures"]), ADDRESS_FEATURE_DIM)
            for a, b in zip(py_f0, ts_item["firstTokenFeatures"]):
                self.assertLess(abs(a - b), 1e-12)

            for row_py, row_ts in zip(py_probs, ts_item["probs"]):
                for p1, p2 in zip(row_py, row_ts):
                    self.assertLess(abs(p1 - p2), 1e-12)

            self.assertEqual(ts_item["tags"], py_parsed.tags)
            self.assertEqual(
                ts_item["spans"],
                [
                    {"slot": s.slot, "start": s.start, "end": s.end, "text": s.text}
                    for s in py_parsed.spans
                ],
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
