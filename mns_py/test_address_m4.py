from __future__ import annotations

import dataclasses
import json
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

from mns_py.address_cot import AddressCotExecutor
from mns_py.address_dataset import build_m2_address_dataset, evaluate_m2_by_group, has_illegal_bioes_sequence
from mns_py.address_ensemble import AddressMultiExpertEngine
from mns_py.address_tagger import AddressSequenceTagger


class TestAddressM4(unittest.TestCase):
    """
    M4 Verification Suite for 4-Step Structured Address Chain-of-Thought (CoT):
      1. Step 1 full-width/typo/case normalization & trailing noise isolation with lossless offsets.
      2. Step 3 faulty primary expert detection -> automatic step-level backtracking -> recovery.
      3. Full 4-step CoT ablation gain over 1-step M3 direct tagging on unseen-city holdout
         (including missing-admin parent completion, HK/Macau boundary repair, noisy EN & mixed).
      4. Python <-> TypeScript 4-step CoT shared-snapshot exact parity.
    """

    def _build_trained_m3_engine(self, seed: int = 202604, train_per: int = 100, epochs: int = 26):
        ds = build_m2_address_dataset(
            seed=seed,
            train_per_script=train_per,
            cal_per_script=28,
            holdout_per_script=40,
        )
        experts = []
        for idx, sc in enumerate(("zh_hans", "zh_hant", "en", "mixed")):
            t = AddressSequenceTagger(
                expert_id=f"expert_{sc}",
                script_specialty=sc,
                hidden_dim=64,
                seed=seed + idx * 17,
            )
            t.train(
                [r.example for r in ds.train if r.example.script == sc],
                epochs=epochs,
                batch_size=32,
                learning_rate=0.015,
                seed=seed + idx * 17,
            )
            experts.append(t)
        engine = AddressMultiExpertEngine(experts=experts)
        engine.calibrate(ds.calibration)
        return ds, experts, engine

    def test_01_step1_normalization_typos_and_parent_inference(self) -> None:
        _, _, engine = self._build_trained_m3_engine(train_per=50, epochs=18)
        cot = AddressCotExecutor(engine)

        # Full-width digits + typo (街到/冻) + omitted province & city + trailing remark
        raw = "南山区粤海街到高新南一道９号３冻502室518057（放丰巢快递柜）"
        res = cot.parse(raw)
        self.assertEqual(len(res.trace.steps), 4)
        self.assertEqual(
            [s.step_id for s in res.trace.steps],
            [
                "step_1_normalize_denoise",
                "step_2_draft_tagging",
                "step_3_verify_repair_backtrack",
                "step_4_standardize_output",
            ],
        )
        self.assertFalse(has_illegal_bioes_sequence(res.tags))
        self.assertIn("粤海街道", res.normalized_text)
        self.assertIn("3栋", res.normalized_text)
        self.assertEqual(res.standardized_fields.get("ADMIN1"), "广东省")
        self.assertEqual(res.standardized_fields.get("ADMIN2"), "深圳市")
        self.assertEqual(res.standardized_fields.get("COUNTRY"), "中国")
        self.assertEqual(res.fields.get("POI_NOISE"), ["（放丰巢快递柜）"])

        # HK bilingual road lookup in Step 4
        hk_res = cot.parse("HK 九龍 旺角區 Nathan Rd 688號 Flat 12A")
        self.assertEqual(hk_res.bilingual_road_alt, "彌敦道")

        # Unseen prefecture + county-level city + post-town development zone (must NOT split or overwrite ADMIN3/ROAD)
        gz_res = cot.parse("广东省茂名市高州市金山街道金山开发区金辉路29号")
        self.assertFalse(has_illegal_bioes_sequence(gz_res.tags))
        self.assertEqual(gz_res.standardized_fields.get("ADMIN1"), "广东省")
        self.assertEqual(gz_res.standardized_fields.get("ADMIN2"), "茂名市")
        self.assertEqual(gz_res.standardized_fields.get("ADMIN3"), "高州市")
        self.assertEqual(gz_res.standardized_fields.get("TOWN"), "金山街道")
        self.assertEqual(gz_res.standardized_fields.get("POI_NOISE"), "金山开发区")
        self.assertEqual(gz_res.standardized_fields.get("ROAD"), "金辉路")
        self.assertEqual(gz_res.standardized_fields.get("HOUSE_NO"), "29号")

        # District-level zone BEFORE town (e.g. 工业园区 before 娄葑街道) must remain ADMIN3
        sz_res = cot.parse("江苏省苏州市工业园区娄葑街道星湖街18号")
        self.assertEqual(sz_res.standardized_fields.get("ADMIN2"), "苏州市")
        self.assertEqual(sz_res.standardized_fields.get("ADMIN3"), "工业园区")
        self.assertEqual(sz_res.standardized_fields.get("TOWN"), "娄葑街道")
        self.assertEqual(sz_res.standardized_fields.get("ROAD"), "星湖街")

    def test_02_step3_faulty_primary_expert_backtracking_and_recovery(self) -> None:
        _, experts, engine = self._build_trained_m3_engine(train_per=50, epochs=18)

        # Inject an untrained / random-weight faulty expert rigged to be selected first for zh_hans
        faulty = AddressSequenceTagger(
            expert_id="faulty_primary_hans",
            script_specialty="zh_hans",
            hidden_dim=64,
            seed=99999,
        )
        bt_engine = AddressMultiExpertEngine(
            experts=[faulty, experts[0], experts[1], experts[2]]
        )
        bt_engine.load_calibration(
            {
                "contractId": engine.contract.contract_id,
                "expertIds": ["faulty_primary_hans", "expert_zh_hans", "expert_zh_hant", "expert_en"],
                "expertSpecialties": {
                    "faulty_primary_hans": "zh_hans",
                    "expert_zh_hans": "zh_hans",
                    "expert_zh_hant": "zh_hant",
                    "expert_en": "en",
                },
                "fixedWeights": {
                    "faulty_primary_hans": 0.25,
                    "expert_zh_hans": 0.25,
                    "expert_zh_hant": 0.25,
                    "expert_en": 0.25,
                },
                "scriptLosses": {
                    "zh_hans": {"faulty_primary_hans": 0.05, "expert_zh_hans": 1.5, "expert_zh_hant": 2.0, "expert_en": 3.0},
                    "zh_hant": {"faulty_primary_hans": 2.0, "expert_zh_hans": 2.0, "expert_zh_hant": 0.1, "expert_en": 3.0},
                    "en": {"faulty_primary_hans": 3.0, "expert_zh_hans": 3.0, "expert_zh_hant": 3.0, "expert_en": 0.1},
                    "mixed": {"faulty_primary_hans": 1.5, "expert_zh_hans": 1.0, "expert_zh_hant": 1.0, "expert_en": 1.0},
                },
                "gatingTemperature": 0.1,
                "tokenAlpha": 0.35,
                "sparseTop1Threshold": 0.85,
                "calibrationSize": 16,
            }
        )

        cot = AddressCotExecutor(bt_engine)
        res = cot.parse("江苏省南京市鼓楼区湖南路街道中山北路18号3栋502室210009")
        self.assertEqual(res.trace.backtrack_count, 1)
        self.assertIn("faulty_primary_hans", res.trace.failed_experts)
        self.assertTrue(res.trace.steps[2].backtracked)
        self.assertEqual(res.fields.get("ADMIN2"), ["南京市"])
        self.assertEqual(res.fields.get("POSTCODE"), ["210009"])
        self.assertTrue(res.hierarchy_verification.valid)

    def test_03_m4_four_step_cot_beats_direct_m3_on_unseen_holdout(self) -> None:
        ds, _, engine = self._build_trained_m3_engine(train_per=100, epochs=26)

        m3_eval = engine.evaluate_strategy(ds.independent_holdout, strategy="top2_gating", use_viterbi=True)
        cot = AddressCotExecutor(engine)

        t0 = time.perf_counter()
        cot_results = [cot.parse(r.example.text) for r in ds.independent_holdout]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        cot_grp = evaluate_m2_by_group(
            ds.independent_holdout, [x.tags for x in cot_results], elapsed_ms=elapsed_ms
        )
        cot_ov = cot_grp["overall"]

        # Every output tag sequence must remain 100% legal BIOES
        for x in cot_results:
            self.assertFalse(has_illegal_bioes_sequence(x.tags))

        # Full 4-step CoT must significantly improve Macro-F1 and Full-Address EM over direct M3
        self.assertGreater(cot_ov.macro_f1, m3_eval.overall.macro_f1 + 0.03)
        self.assertGreater(cot_ov.full_address_em, m3_eval.overall.full_address_em + 0.15)
        self.assertGreater(cot_ov.macro_f1, 0.94)
        self.assertGreater(cot_ov.full_address_em, 0.80)
        self.assertLess(cot_ov.avg_latency_ms, 5.0)

    def test_04_python_ts_m4_cot_shared_snapshot_parity(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        npx_bin = shutil.which("npx") or shutil.which("npx.cmd")
        if npx_bin is None:
            self.skipTest("npx not available")

        _, experts, engine = self._build_trained_m3_engine(train_per=40, epochs=14)
        cot = AddressCotExecutor(engine)

        probe_texts = [
            "南山区粤海街到高新南一道9号3冻502室518057（放丰巢快递柜）",
            "广东省茂名市高州市金山街道金山开发区金辉路29号",
            "香港新界荃灣區青山公路68號嘉湖山莊翠湖居3座11樓E室林先生轉交 +852 9234 5678",
            "澳門氹仔嘉模堂區地堡街45號3樓A座",
            "FL 8 RM 804 221B WACKER DR MELBOURNE VIC 3000 AUSTRALIA Tel: (415) 555-0192",
            "HK 新界 屯門區 Castle Peak Rd 388號 Block 2 Flat 16C 999077",
        ]

        payload = {
            "cotParity": {
                "experts": [
                    {
                        "expertId": e.expert_id,
                        "scriptSpecialty": e.script_specialty,
                        "snapshot": dataclasses.asdict(e.export_snapshot()),
                    }
                    for e in experts
                ],
                "calibration": engine.export_calibration(),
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
            ts_rows = json.loads(proc.stdout)["cotResult"]
        finally:
            tmp_path.unlink(missing_ok=True)

        self.assertEqual(len(ts_rows), len(probe_texts))
        for text, ts_row in zip(probe_texts, ts_rows):
            py_res = cot.parse(text)
            self.assertEqual(ts_row["normalizedText"], py_res.normalized_text, text)
            self.assertEqual(ts_row["tags"], py_res.tags, text)
            py_spans = [
                {"slot": s.slot, "start": s.start, "end": s.end, "text": s.text}
                for s in py_res.spans
            ]
            self.assertEqual(ts_row["spans"], py_spans, text)
            self.assertEqual(ts_row["standardizedFields"], py_res.standardized_fields, text)
            self.assertEqual(ts_row["inferredFields"], py_res.inferred_fields, text)
            self.assertEqual(ts_row["bilingualRoadAlt"], py_res.bilingual_road_alt, text)
            self.assertEqual(ts_row["hierarchyValid"], py_res.hierarchy_verification.valid, text)
            self.assertEqual(ts_row["stepIds"], [s.step_id for s in py_res.trace.steps], text)
            self.assertEqual(ts_row["backtrackCount"], py_res.trace.backtrack_count, text)


if __name__ == "__main__":
    unittest.main()
