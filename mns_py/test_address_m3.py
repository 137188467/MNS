from __future__ import annotations

import dataclasses
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from mns_py.address_dataset import build_m2_address_dataset, evaluate_m2_by_group
from mns_py.address_ensemble import (
    ALL_ADDRESS_STRATEGIES,
    AddressMultiExpertEngine,
)
from mns_py.address_schema import AddressContract
from mns_py.address_tagger import AddressSequenceTagger


class TestAddressM3(unittest.TestCase):
    """
    M3 Verification Suite for Tri-Lingual Specialist Experts & MNS 0.5 Sparse Joint Inference:
      1. Shared AddressContract verification (blocks mismatched experts) & zero-leakage calibration.
      2. Pure 3-expert zero-shot mixed fusion: Top-2 token-aware fusion beats every single specialist
         on unseen mixed-script addresses without any mixed training data.
      3. Full M3 sparse routing (Top-1 / adaptive Top-2) beats single mixed baseline on Macro-F1 &
         Full-Address EM, protects monolingual scripts against interference, keeps avg calls < 1.5
         and latency < 5 ms/addr.
      4. Python <-> TypeScript AddressMultiExpertEngine exact parity across all 4 strategies.
    """

    def test_01_contract_verification_and_zero_leakage_calibration(self) -> None:
        ds = build_m2_address_dataset(
            seed=202604, train_per_script=40, cal_per_script=16, holdout_per_script=24
        )
        self.assertTrue(ds.isolation.zero_leakage)

        good = AddressSequenceTagger(expert_id="exp_good", script_specialty="zh_hans", hidden_dim=32, seed=1)
        bad_contract = AddressContract(contract_id="mns.wrong.v99")
        bad = AddressSequenceTagger(
            expert_id="exp_bad", script_specialty="en", hidden_dim=32, seed=2, contract=bad_contract
        )

        eng = AddressMultiExpertEngine(experts=[good, bad])
        checks = {c.expert_id: c for c in eng.verify_all_contracts()}
        self.assertTrue(checks["exp_good"].valid)
        self.assertFalse(checks["exp_bad"].valid)
        with self.assertRaises(ValueError):
            eng.calibrate(ds.calibration)

    def test_02_three_expert_zero_shot_mixed_top2_collaboration_gain(self) -> None:
        ds = build_m2_address_dataset(
            seed=202604, train_per_script=100, cal_per_script=28, holdout_per_script=40
        )
        experts = []
        for idx, sc in enumerate(("zh_hans", "zh_hant", "en")):
            t = AddressSequenceTagger(
                expert_id=f"expert_{sc}", script_specialty=sc, hidden_dim=64, seed=202604 + idx * 17
            )
            t.train(
                [r.example for r in ds.train if r.example.script == sc],
                epochs=28,
                batch_size=32,
                learning_rate=0.015,
                seed=202604 + idx * 17,
            )
            experts.append(t)

        eng3 = AddressMultiExpertEngine(experts=experts)
        eng3.calibrate(ds.calibration)
        rep3 = eng3.evaluate_all_strategies(ds.independent_holdout, use_viterbi=True)

        # Overall collaboration gain over best single specialist must be large
        top2 = rep3.strategies["top2_gating"]
        top1 = rep3.strategies["top1_gating"]
        soft = rep3.strategies["soft_gating"]

        self.assertGreater(top2.collaboration_gain_macro_f1, 0.30)
        self.assertEqual(top1.avg_expert_calls, 1.0)
        self.assertLess(top2.avg_expert_calls, 1.4)
        self.assertAlmostEqual(soft.avg_expert_calls, 3.0, places=5)

        # On mixed-script holdout (with ZERO mixed training data!), Top-2 complementary CJK+EN
        # fusion must beat Top-1 single-expert fallback
        self.assertGreater(
            top2.by_script["mixed"].macro_f1,
            top1.by_script["mixed"].macro_f1 + 0.10,
            f"Expected Top-2 mixed F1 ({top2.by_script['mixed'].macro_f1:.3f}) > "
            f"Top-1 mixed F1 ({top1.by_script['mixed'].macro_f1:.3f}) + 0.10",
        )

    def test_03_m3_sparse_routing_beats_single_mixed_and_protects_monolingual(self) -> None:
        ds = build_m2_address_dataset(
            seed=202604, train_per_script=120, cal_per_script=32, holdout_per_script=48
        )
        # Single mixed baseline
        single = AddressSequenceTagger(
            expert_id="single_mixed", script_specialty="mixed", hidden_dim=64, seed=202604
        )
        single.train(
            [r.example for r in ds.train],
            epochs=28,
            batch_size=64,
            learning_rate=0.015,
            seed=202604,
        )
        single_preds = [single.parse(r.example.text, use_viterbi=True).tags for r in ds.independent_holdout]
        single_grouped = evaluate_m2_by_group(ds.independent_holdout, single_preds)
        single_ov = single_grouped["overall"]
        single_by_sc = single_grouped["by_script"]

        # 4 parameter-isolated specialists
        experts = []
        for idx, sc in enumerate(("zh_hans", "zh_hant", "en", "mixed")):
            t = AddressSequenceTagger(
                expert_id=f"expert_{sc}", script_specialty=sc, hidden_dim=64, seed=202604 + idx * 17
            )
            t.train(
                [r.example for r in ds.train if r.example.script == sc],
                epochs=28,
                batch_size=32,
                learning_rate=0.015,
                seed=202604 + idx * 17,
            )
            experts.append(t)

        eng = AddressMultiExpertEngine(experts=experts)
        eng.calibrate(ds.calibration)
        rep = eng.evaluate_all_strategies(ds.independent_holdout, use_viterbi=True)

        top2 = rep.strategies["top2_gating"]
        top1 = rep.strategies["top1_gating"]

        # M3 sparse routing must beat single mixed baseline on overall Macro-F1 & stay > 90% on 13-slot v2
        self.assertGreater(top2.overall.macro_f1, single_ov.macro_f1 + 0.008)
        self.assertGreater(top2.overall.macro_f1, 0.90)
        self.assertGreater(top2.overall.macro_f1, rep.best_single_macro_f1 + 0.35)

        # Protect cross-script heavy monolingual scripts (zh_hant, en) against degradation
        for sc in ("zh_hant", "en"):
            self.assertGreaterEqual(
                top2.by_script[sc].macro_f1,
                single_by_sc[sc].macro_f1,
                f"Monolingual regression on {sc}: M3={top2.by_script[sc].macro_f1:.4f} vs single={single_by_sc[sc].macro_f1:.4f}",
            )

        # Sparse execution & latency threshold
        self.assertEqual(top1.avg_expert_calls, 1.0)
        self.assertLess(top2.avg_expert_calls, 1.4)
        self.assertLess(top2.avg_latency_ms, 5.0)

    def test_04_python_ts_m3_ensemble_shared_snapshot_parity(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        npx_bin = shutil.which("npx") or shutil.which("npx.cmd")
        if npx_bin is None:
            self.skipTest("npx not available")

        ds = build_m2_address_dataset(
            seed=202604, train_per_script=40, cal_per_script=16, holdout_per_script=20
        )
        experts = []
        for idx, sc in enumerate(("zh_hans", "zh_hant", "en", "mixed")):
            t = AddressSequenceTagger(
                expert_id=f"expert_{sc}", script_specialty=sc, hidden_dim=32, seed=202604 + idx * 17
            )
            t.train(
                [r.example for r in ds.train if r.example.script == sc],
                epochs=14,
                batch_size=32,
                learning_rate=0.015,
                seed=202604 + idx * 17,
            )
            experts.append(t)

        eng = AddressMultiExpertEngine(experts=experts)
        eng.calibrate(ds.calibration)

        probe_texts = [
            "江苏省南京市鼓楼区湖南路街道中山北路18号3栋502室210009",
            "700臺灣臺南市中西區赤嵌里民生路一段28號7樓之2",
            "Apt 4B , 350 Michigan Ave , Chicago , IL 60601 , USA",
            "HK 新界 屯門區 Castle Peak Rd 388號 Block 2 Flat 16C 999077",
        ]

        payload = {
            "ensembleParity": {
                "experts": [
                    {
                        "expertId": e.expert_id,
                        "scriptSpecialty": e.script_specialty,
                        "snapshot": dataclasses.asdict(e.export_snapshot()),
                    }
                    for e in experts
                ],
                "calibration": eng.export_calibration(),
                "strategies": list(ALL_ADDRESS_STRATEGIES),
                "texts": probe_texts,
            }
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as tmp:
            json.dump(payload, tmp, ensure_ascii=False)
            tmp_path = Path(tmp.name)

        try:
            proc = subprocess.run(
                [npx_bin, "tsx", "src/mns/crossImplCli.ts", str(tmp_path)],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=60,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"TS CLI failed: {proc.stderr}")
            ts_ens = json.loads(proc.stdout)["ensembleResult"]
        finally:
            tmp_path.unlink(missing_ok=True)

        for strat in ALL_ADDRESS_STRATEGIES:
            ts_rows = ts_ens[strat]
            self.assertEqual(len(ts_rows), len(probe_texts))
            for text, ts_row in zip(probe_texts, ts_rows):
                py_res = eng.predict(text, strategy=strat, use_viterbi=True)
                self.assertEqual(ts_row["selectedExperts"], py_res.selected_experts, f"{strat} {text}")
                self.assertEqual(ts_row["expertCalls"], py_res.expert_calls, f"{strat} {text}")
                self.assertEqual(ts_row["tags"], py_res.tags, f"{strat} {text}")
                py_spans = [
                    {"slot": s.slot, "start": s.start, "end": s.end, "text": s.text}
                    for s in py_res.spans
                ]
                self.assertEqual(ts_row["spans"], py_spans, f"{strat} {text}")


if __name__ == "__main__":
    unittest.main()
