from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

from mns_py.address_dataset import (
    build_m2_address_dataset,
    evaluate_m2_by_group,
    has_illegal_bioes_sequence,
)
from mns_py.address_gazetteer import load_address_gazetteer
from mns_py.address_schema import (
    AddressSpan,
    bioes_to_spans,
    spans_to_bioes,
    tokenize_address,
)
from mns_py.address_tagger import AddressSequenceTagger


class TestAddressM2(unittest.TestCase):
    """
    M2 Verification Suite for Multilingual Address Gazetteer & Zero-Leakage Dataset:
      1. Gazetteer coverage (Mainland CN, TW, HK, MO, US, UK, CA, AU), postcode validation,
         bilingual HK street mapping, abbreviation normalization, and hierarchy conflict/inference.
      2. Strict 3-layer zero-leakage dataset isolation (0 text, 0 road, 0 city-district overlap
         across train / calibration / independent_holdout) + lossless BIOES roundtrip across all
         4 scripts and 14 sub-regimes.
      3. Adversarial poisoned annotation sets (label_flip, illegal_bioes, slot_truncation).
      4. Python <-> TypeScript Gazetteer & Hierarchy Verification 100% parity.
      5. M1 single-model baseline diagnostic evaluation on M2 unseen-city holdout.
    """

    def test_01_gazetteer_coverage_postcode_bilingual_and_hierarchy(self) -> None:
        gaz = load_address_gazetteer()
        summary = gaz.summary()
        self.assertGreaterEqual(summary["zh_hans_cities"], 12)
        self.assertGreaterEqual(summary["zh_hant_regions"], 10)
        self.assertGreaterEqual(summary["en_cities"], 12)
        self.assertGreaterEqual(summary["total_roads"], 80)
        self.assertGreaterEqual(summary["hk_bilingual_roads"], 10)

        # Multi-country postcode validation
        self.assertTrue(gaz.validate_postcode("518057", "中国"))
        self.assertTrue(gaz.validate_postcode("110", "臺灣"))
        self.assertTrue(gaz.validate_postcode("11051", "TW"))
        self.assertTrue(gaz.validate_postcode("999077", "香港"))
        self.assertTrue(gaz.validate_postcode("999078", "澳門"))
        self.assertTrue(gaz.validate_postcode("10118", "USA"))
        self.assertTrue(gaz.validate_postcode("10016-2401", "US"))
        self.assertTrue(gaz.validate_postcode("SW1A 1AA", "UK"))
        self.assertTrue(gaz.validate_postcode("M5V 2T6", "Canada"))
        self.assertTrue(gaz.validate_postcode("2000", "Australia"))
        self.assertFalse(gaz.validate_postcode("9999999", "USA"))
        self.assertFalse(gaz.validate_postcode("ABCDE", "中国"))

        # Bilingual HK street lookup
        self.assertEqual(gaz.lookup_bilingual_road("彌敦道"), "Nathan Rd")
        self.assertEqual(gaz.lookup_bilingual_road("Nathan Rd"), "彌敦道")
        self.assertEqual(gaz.lookup_bilingual_road("軒尼詩道"), "Hennessy Rd")

        # Abbreviation normalization
        self.assertEqual(gaz.normalize_slot_value("ADMIN1", "粤"), "广东省")
        self.assertEqual(gaz.normalize_slot_value("ADMIN1", "NY"), "New York")
        self.assertEqual(gaz.normalize_slot_value("ROAD", "Fifth Ave."), "Fifth Avenue")
        self.assertEqual(gaz.normalize_slot_value("UNIT", "Apt. 4B"), "Apartment 4B")

        # Hierarchy inference when ADMIN1/COUNTRY omitted
        infer_res = gaz.verify_admin_hierarchy([
            AddressSpan(slot="ADMIN2", start=0, end=3, text="深圳市"),
            AddressSpan(slot="ADMIN3", start=3, end=6, text="南山区"),
            AddressSpan(slot="POSTCODE", start=6, end=12, text="518057"),
        ])
        self.assertTrue(infer_res.valid)
        self.assertEqual(infer_res.inferred_missing.get("ADMIN1"), "广东省")
        self.assertEqual(infer_res.inferred_missing.get("COUNTRY"), "中国")

        # Hierarchy conflict detection (wrong province + wrong postcode + wrong district)
        conflict_res = gaz.verify_admin_hierarchy([
            AddressSpan(slot="ADMIN1", start=0, end=3, text="浙江省"),
            AddressSpan(slot="ADMIN2", start=3, end=6, text="深圳市"),
            AddressSpan(slot="ADMIN3", start=6, end=9, text="西湖区"),
            AddressSpan(slot="POSTCODE", start=9, end=15, text="310012"),
        ])
        self.assertFalse(conflict_res.valid)
        self.assertGreaterEqual(len(conflict_res.conflicts), 3)

    def test_02_m2_dataset_strict_zero_leakage_and_all_regimes(self) -> None:
        ds = build_m2_address_dataset(
            seed=202604,
            train_per_script=100,
            cal_per_script=28,
            holdout_per_script=40,
        )
        iso = ds.isolation
        self.assertTrue(iso.zero_leakage, f"Leakage detected: {iso}")
        self.assertEqual(iso.text_overlap_train_cal, 0)
        self.assertEqual(iso.text_overlap_train_holdout, 0)
        self.assertEqual(iso.text_overlap_cal_holdout, 0)
        self.assertEqual(iso.road_overlap_train_cal, 0)
        self.assertEqual(iso.road_overlap_train_holdout, 0)
        self.assertEqual(iso.road_overlap_cal_holdout, 0)
        self.assertEqual(iso.city_district_overlap_train_cal, 0)
        self.assertEqual(iso.city_district_overlap_train_holdout, 0)
        self.assertEqual(iso.city_district_overlap_cal_holdout, 0)

        # Verify all 4 scripts exist in every split
        for split_name in ("train", "calibration", "holdout"):
            for sc in ("zh_hans", "zh_hant", "en", "mixed"):
                self.assertGreater(iso.script_counts[split_name][sc], 0)

        # Verify rich regime coverage across holdout (typos, abbr/missing admin, HK/TW/MO, UK/CA/AU, mixed)
        holdout_regimes = {r.regime for r in ds.independent_holdout}
        expected_regimes = {
            "zh_hans_standard",
            "zh_hans_abbr_missing_admin",
            "zh_hans_nospace_long",
            "zh_hans_typo",
            "zh_hant_tw_lane_alley",
            "zh_hant_hk_estate",
            "zh_hant_mo_parish",
            "en_us_standard",
            "en_uk_postcode",
            "en_ca_au_abbr",
            "en_noisy_nocomma_mixedcase",
            "mixed_hk_bilingual",
            "mixed_cn_en_office",
            "mixed_hans_hant",
        }
        self.assertTrue(
            expected_regimes.issubset(holdout_regimes),
            f"Missing holdout regimes: {expected_regimes - holdout_regimes}",
        )

        # Verify lossless BIOES roundtrip on every single record in all 3 splits
        for rec in list(ds.train) + list(ds.calibration) + list(ds.independent_holdout):
            toks = tokenize_address(rec.example.text)
            tags = spans_to_bioes(toks, rec.example.spans)
            self.assertFalse(
                has_illegal_bioes_sequence(tags),
                f"Illegal BIOES in generated dataset: {rec.example.text} -> {tags}",
            )
            recon = bioes_to_spans(rec.example.text, toks, tags)
            self.assertEqual(len(recon), len(rec.example.spans), f"Span mismatch for {rec.example.text}")
            for a, b in zip(rec.example.spans, recon):
                self.assertEqual((a.slot, a.text), (b.slot, b.text))

    def test_03_m2_adversarial_poisoned_sets(self) -> None:
        ds = build_m2_address_dataset(
            seed=202604,
            train_per_script=40,
            cal_per_script=16,
            holdout_per_script=24,
        )
        self.assertEqual(set(ds.poisoned_sets.keys()), {"label_flip", "illegal_bioes", "slot_truncation"})

        # 1. illegal_bioes: 100% caught as structurally illegal
        for p in ds.poisoned_sets["illegal_bioes"]:
            self.assertTrue(has_illegal_bioes_sequence(p.poisoned_tags))
            self.assertFalse(has_illegal_bioes_sequence(p.clean_tags))

        # 2. label_flip: alters tags on every example
        for p in ds.poisoned_sets["label_flip"]:
            self.assertNotEqual(p.poisoned_tags, p.clean_tags)

        # 3. slot_truncation: removes UNIT/POSTCODE labels
        truncated_any = False
        for p in ds.poisoned_sets["slot_truncation"]:
            self.assertFalse(any(t.endswith("-UNIT") or t.endswith("-POSTCODE") for t in p.poisoned_tags))
            if p.poisoned_tags != p.clean_tags:
                truncated_any = True
        self.assertTrue(truncated_any)

    def test_04_python_ts_gazetteer_parity(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        npx_bin = shutil.which("npx") or shutil.which("npx.cmd")
        if npx_bin is None:
            self.skipTest("npx not available")

        gaz = load_address_gazetteer()
        postcodes = [
            {"postcode": "518057", "countryHint": "中国"},
            {"postcode": "110", "countryHint": "臺灣"},
            {"postcode": "SW1A 1AA", "countryHint": "UK"},
            {"postcode": "M5V 2T6", "countryHint": "Canada"},
            {"postcode": "2000", "countryHint": "Australia"},
            {"postcode": "INVALID", "countryHint": "USA"},
        ]
        bilingual = ["彌敦道", "Nathan Rd", "軒尼詩道", "Unknown St"]
        hierarchy_cases = [
            {
                "caseId": "infer_shenzhen",
                "spans": [
                    {"slot": "ADMIN2", "start": 0, "end": 3, "text": "深圳市"},
                    {"slot": "ADMIN3", "start": 3, "end": 6, "text": "南山区"},
                ],
            },
            {
                "caseId": "conflict_prov_city_pc",
                "spans": [
                    {"slot": "ADMIN1", "start": 0, "end": 3, "text": "浙江省"},
                    {"slot": "ADMIN2", "start": 3, "end": 6, "text": "深圳市"},
                    {"slot": "POSTCODE", "start": 6, "end": 12, "text": "310012"},
                ],
            },
            {
                "caseId": "en_us_abbr_norm",
                "spans": [
                    {"slot": "UNIT", "start": 0, "end": 6, "text": "Apt 4B"},
                    {"slot": "ROAD", "start": 7, "end": 16, "text": "Fifth Ave"},
                    {"slot": "ADMIN2", "start": 17, "end": 25, "text": "New York"},
                    {"slot": "ADMIN1", "start": 26, "end": 28, "text": "NY"},
                    {"slot": "POSTCODE", "start": 29, "end": 34, "text": "10118"},
                    {"slot": "COUNTRY", "start": 35, "end": 38, "text": "USA"},
                ],
            },
        ]

        payload = {
            "gazetteerParity": {
                "postcodes": postcodes,
                "bilingualRoads": bilingual,
                "hierarchyCases": hierarchy_cases,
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
            ts_out = json.loads(proc.stdout)["gazetteerResult"]
        finally:
            tmp_path.unlink(missing_ok=True)

        self.assertEqual(ts_out["version"], gaz.version)
        py_sum = gaz.summary()
        self.assertEqual(ts_out["summary"]["zhHansCities"], py_sum["zh_hans_cities"])
        self.assertEqual(ts_out["summary"]["zhHantRegions"], py_sum["zh_hant_regions"])
        self.assertEqual(ts_out["summary"]["enCities"], py_sum["en_cities"])
        self.assertEqual(ts_out["summary"]["totalRoads"], py_sum["total_roads"])
        self.assertEqual(ts_out["summary"]["postcodeEntries"], py_sum["postcode_entries"])

        py_pc = [gaz.validate_postcode(p["postcode"], p["countryHint"]) for p in postcodes]
        self.assertEqual(ts_out["postcodeResults"], py_pc)

        py_bi = [gaz.lookup_bilingual_road(r) for r in bilingual]
        self.assertEqual(ts_out["bilingualResults"], py_bi)

        for hc, ts_h in zip(hierarchy_cases, ts_out["hierarchyResults"]):
            spans = [AddressSpan(**s) for s in hc["spans"]]
            py_h = gaz.verify_admin_hierarchy(spans)
            self.assertEqual(ts_h["valid"], py_h.valid)
            self.assertEqual(ts_h["conflictCount"], len(py_h.conflicts))
            self.assertEqual(ts_h["inferredMissing"], py_h.inferred_missing)
            self.assertEqual(ts_h["normalizedSlots"], py_h.normalized_slots)

    def test_05_m1_single_model_baseline_on_m2_unseen_city_holdout(self) -> None:
        """
        Establishes the honest M2 baseline (single mixed M1 tagger evaluated on
        strictly unseen-city / unseen-road holdout) before M3 specialist routing & M4 CoT.
        """
        ds = build_m2_address_dataset(
            seed=202604,
            train_per_script=120,
            cal_per_script=32,
            holdout_per_script=48,
        )
        tagger = AddressSequenceTagger(
            expert_id="m1_single_baseline_on_m2",
            script_specialty="mixed",
            hidden_dim=64,
            seed=202604,
        )
        tagger.train(
            [r.example for r in ds.train],
            epochs=28,
            batch_size=64,
            learning_rate=0.015,
            seed=202604,
        )
        t0 = time.perf_counter()
        preds = [tagger.parse(r.example.text, use_viterbi=True).tags for r in ds.independent_holdout]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        grouped = evaluate_m2_by_group(ds.independent_holdout, preds, elapsed_ms)
        overall = grouped["overall"]

        # On completely unseen cities + unseen roads + typos + noise, single M1 baseline
        # should be clearly non-trivial (> 0.65 Macro-F1, < 5ms/addr) while leaving clear
        # headroom for M3 specialist routing & M4 CoT verification!
        self.assertGreater(overall.macro_f1, 0.65)
        self.assertGreater(overall.token_accuracy, 0.80)
        self.assertLess(overall.avg_latency_ms, 5.0)


if __name__ == "__main__":
    unittest.main()
