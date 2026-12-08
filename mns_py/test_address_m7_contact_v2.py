from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from mns_py.address_bundle import load_address_bundle
from mns_py.address_dataset import (
    DEFAULT_DATASET_DIR,
    has_illegal_bioes_sequence,
    load_address_dataset_dir,
)
from mns_py.address_schema import (
    ADDRESS_SLOTS,
    BIOES_TAGS,
    DEFAULT_ADDRESS_CONTRACT,
    bioes_to_spans,
    spans_to_bioes,
    tokenize_address,
)
from mns_py.address_server import DEFAULT_BUNDLE_PATH
from mns_py.ed25519_auth import Ed25519KeyPair


class TestAddressM7ContactV2(unittest.TestCase):
    """
    M7 (MNS 2.0) Verification Suite for 13-Slot End-to-End Neural Contract:
      1. 13-slot v2 contract (53 BIOES tags), `mask` tokenizer, and persisted JSONL dataset
         (`data/address_dataset/`) zero-leakage & lossless roundtrip + granular `subParts`.
      2. Contact extraction (`RECIPIENT`, `MOBILE`, `LANDLINE`), e-commerce virtual+ext,
         MIIT 700 privacy numbers, 95013 relay numbers, 400/800 hotlines, CN landline+ext,
         overseas US default -> LANDLINE, full 4-field `*` masking, and anti-false-positive
         guards (`700号`, `400号`, `林和街道`, `高州市`, `10016-2401`).
      3. Python <-> TypeScript 100% parity on the signed v2 bundle across all M7 probes.
    """

    def test_01_13_slot_contract_mask_tokenizer_and_persisted_jsonl_dataset(self) -> None:
        self.assertEqual(DEFAULT_ADDRESS_CONTRACT.contract_id, "mns.address_bioes.v2")
        self.assertEqual(len(ADDRESS_SLOTS), 13)
        self.assertEqual(len(BIOES_TAGS), 53)
        for s in ("RECIPIENT", "MOBILE", "LANDLINE"):
            self.assertIn(s, ADDRESS_SLOTS)

        # Mask tokenizer preserves exact character offsets
        toks = tokenize_address("张*明 138****5678 高新南一道**号")
        mask_toks = [t for t in toks if t.kind == "mask"]
        self.assertEqual([t.text for t in mask_toks], ["*", "****", "**"])

        # Persisted JSONL dataset directory exists, is zero-leakage, and roundtrips 100%
        self.assertTrue((DEFAULT_DATASET_DIR / "manifest.json").exists())
        self.assertTrue((DEFAULT_DATASET_DIR / "train.jsonl").exists())
        self.assertTrue((DEFAULT_DATASET_DIR / "calibration.jsonl").exists())
        self.assertTrue((DEFAULT_DATASET_DIR / "holdout.jsonl").exists())
        self.assertTrue((DEFAULT_DATASET_DIR / "custom_train.jsonl").exists())

        ds = load_address_dataset_dir(DEFAULT_DATASET_DIR, include_custom=True)
        self.assertTrue(ds.isolation.zero_leakage, f"Persisted dataset leakage: {ds.isolation}")
        self.assertGreaterEqual(len(ds.train), 800)

        # Verify granular subParts & lossless BIOES roundtrip across all persisted rows
        has_sub_parts = False
        for rec in list(ds.train) + list(ds.calibration) + list(ds.independent_holdout):
            tks = tokenize_address(rec.example.text)
            tags = spans_to_bioes(tks, rec.example.spans)
            self.assertFalse(has_illegal_bioes_sequence(tags), rec.example.text)
            recon = bioes_to_spans(rec.example.text, tks, tags)
            self.assertEqual(
                [(s.slot, s.text) for s in recon],
                [(s.slot, s.text) for s in rec.example.spans],
                rec.example.text,
            )
            if dict(rec.sub_parts).get("room") or dict(rec.sub_parts).get("mobileType"):
                has_sub_parts = True
        self.assertTrue(has_sub_parts)

    def test_02_contact_virtual_700_95013_landline_and_full_masking(self) -> None:
        coord_kp = Ed25519KeyPair.from_deterministic_label("coordinator_mns")
        rt = load_address_bundle(
            DEFAULT_BUNDLE_PATH,
            require_signature=True,
            trusted_coordinator_pub_hex=coord_kp.public_key_hex,
        )
        self.assertEqual(rt.bundle_version, "v2.0.0")
        self.assertTrue(rt.signature_verified)

        # 1. Head masked recipient + masked mobile + unseen county city + post-town dev zone
        r1 = rt.cot.parse("张*明 138****5678 广东省茂名市高州市金山街道金山开发区金辉路29号")
        self.assertEqual(r1.standardized_fields.get("RECIPIENT"), "张*明")
        self.assertEqual(r1.standardized_fields.get("MOBILE"), "138****5678")
        self.assertEqual(r1.standardized_fields.get("ADMIN1"), "广东省")
        self.assertEqual(r1.standardized_fields.get("ADMIN2"), "茂名市")
        self.assertEqual(r1.standardized_fields.get("ADMIN3"), "高州市")
        self.assertEqual(r1.standardized_fields.get("TOWN"), "金山街道")
        self.assertEqual(r1.standardized_fields.get("POI_NOISE"), "金山开发区")
        self.assertEqual(r1.standardized_fields.get("ROAD"), "金辉路")
        self.assertEqual(r1.standardized_fields.get("HOUSE_NO"), "29号")

        # 2. Labelled e-commerce virtual+ext + landline+ext + masked house & unit
        r2 = rt.cot.parse(
            "收件人:陈小明 手机:13987654321转8821 固话:0755-86661234转801 地址:广东省深圳市南山区粤海街道高新南一道**号3栋***室"
        )
        self.assertEqual(r2.standardized_fields.get("RECIPIENT"), "陈小明")
        self.assertEqual(r2.standardized_fields.get("MOBILE"), "13987654321-8821")
        self.assertEqual(r2.standardized_fields.get("LANDLINE"), "0755-86661234-801")
        self.assertEqual(r2.standardized_fields.get("HOUSE_NO"), "**号")
        self.assertEqual(r2.standardized_fields.get("UNIT"), "3栋***室")

        # 3. MIIT 700 privacy number (15-digit & segmented/ext) + hard negative `700号`
        r3a = rt.cot.parse("王强 700123456789012 江苏省苏州市姑苏区平江街道中山大道18号")
        self.assertEqual(r3a.standardized_fields.get("RECIPIENT"), "王强")
        self.assertEqual(r3a.standardized_fields.get("MOBILE"), "700123456789012")

        r3b = rt.cot.parse("李女士 700-12345678-4521 浙江省杭州市西湖区文新街道文三西路700号")
        self.assertEqual(r3b.standardized_fields.get("RECIPIENT"), "李女士")
        self.assertEqual(r3b.standardized_fields.get("MOBILE"), "70012345678-4521")
        self.assertEqual(r3b.standardized_fields.get("HOUSE_NO"), "700号")

        # 4. 95013 privacy relay number + hard negative `400号`
        r4 = rt.cot.parse("周杰 95013-8888-1234 四川省成都市武侯区玉林街道天府大道400号")
        self.assertEqual(r4.standardized_fields.get("RECIPIENT"), "周杰")
        self.assertEqual(r4.standardized_fields.get("MOBILE"), "95013-8888-1234")
        self.assertEqual(r4.standardized_fields.get("HOUSE_NO"), "400号")

        # 5. 400 hotline + surname-containing street `林和街道` anti-false-positive
        r5 = rt.cot.parse("广东省广州市天河区林和街道天河路108号 400-888-6688")
        self.assertIsNone(r5.standardized_fields.get("RECIPIENT"))
        self.assertEqual(r5.standardized_fields.get("TOWN"), "林和街道")
        self.assertEqual(r5.standardized_fields.get("LANDLINE"), "400-888-6688")

        # 6. HK Traditional + masked mobile
        r6 = rt.cot.parse("香港新界荃灣區青山公路68號嘉湖山莊翠湖居3座11樓E室 林先生收 +852 9*** 5678")
        self.assertEqual(r6.standardized_fields.get("RECIPIENT"), "林先生")
        self.assertEqual(r6.standardized_fields.get("MOBILE"), "+852 9*** 5678")

        # 7. English masked recipient + masked unit + US ZIP+4 anti-false-positive + US phone -> LANDLINE
        r7 = rt.cot.parse(
            "Attn: John S***, Suite ***, 350 Fifth Ave., New York, NY 10016-2401, USA Tel: (415) ***-0192"
        )
        self.assertEqual(r7.standardized_fields.get("RECIPIENT"), "John S***")
        self.assertEqual(r7.standardized_fields.get("UNIT"), "Suite ***")
        self.assertEqual(r7.standardized_fields.get("POSTCODE"), "10016-2401")
        self.assertEqual(r7.standardized_fields.get("LANDLINE"), "(415) ***-0192")

    def test_03_python_ts_m7_v2_signed_bundle_100_percent_parity(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        npx_bin = shutil.which("npx") or shutil.which("npx.cmd")
        if npx_bin is None:
            self.skipTest("npx not available")

        coord_kp = Ed25519KeyPair.from_deterministic_label("coordinator_mns")
        rt = load_address_bundle(
            DEFAULT_BUNDLE_PATH,
            require_signature=True,
            trusted_coordinator_pub_hex=coord_kp.public_key_hex,
        )

        probe_texts = [
            "张*明 138****5678 广东省茂名市高州市金山街道金山开发区金辉路29号",
            "收件人:陈小明 手机:13987654321转8821 固话:0755-86661234转801 地址:广东省深圳市南山区粤海街道高新南一道**号3栋***室",
            "李女士 700-12345678-4521 浙江省杭州市西湖区文新街道文三西路700号",
            "周杰 95013-8888-1234 四川省成都市武侯区玉林街道天府大道400号",
            "广东省广州市天河区林和街道天河路108号 400-888-6688",
            "香港新界荃灣區青山公路68號嘉湖山莊翠湖居3座11樓E室 林先生收 +852 9*** 5678",
            "Attn: John S***, Suite ***, 350 Fifth Ave., New York, NY 10016-2401, USA Tel: (415) ***-0192",
            "收件人：杨志勇\n手机号码：18318957688\n所在地区：广东省中山市小榄镇\n详细地址：文田蔬菜批发市场A棚16号",
            "朝阳区建外街道知春路18号 010-62345678",
            "朝阳区红旗街88号 130012",
            "鼓楼区五四路66号 0591-87654321",
            "朝阳区建外街道知春路18号",
        ]

        payload = {
            "bundleParity": {
                "bundlePath": str(DEFAULT_BUNDLE_PATH),
                "trustedCoordinatorPubHex": coord_kp.public_key_hex,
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
            ts_b = json.loads(proc.stdout)["bundleResult"]
        finally:
            tmp_path.unlink(missing_ok=True)

        self.assertTrue(ts_b["signatureVerified"])
        self.assertEqual(ts_b["bundleChecksum"], rt.bundle_checksum)
        for text, ts_pred in zip(probe_texts, ts_b["predictions"]):
            py_res = rt.cot.parse(text)
            self.assertEqual(ts_pred["tags"], py_res.tags, text)
            self.assertEqual(ts_pred["standardizedFields"], py_res.standardized_fields, text)
            self.assertEqual(ts_pred["adcode"], py_res.hierarchy_verification.adcode, text)
            self.assertEqual(ts_pred["adcodeLevel"], py_res.hierarchy_verification.adcode_level, text)
            self.assertEqual(
                ts_pred["disambiguationSource"],
                py_res.hierarchy_verification.disambiguation_source,
                text,
            )
            self.assertEqual(
                ts_pred["adcodeCandidates"],
                list(py_res.hierarchy_verification.adcode_candidates),
                text,
            )

    def test_04_m77_multiline_market_direct_town_and_p01_adcode_disambiguation(self) -> None:
        coord_kp = Ed25519KeyPair.from_deterministic_label("coordinator_mns")
        rt = load_address_bundle(
            DEFAULT_BUNDLE_PATH,
            require_signature=True,
            trusted_coordinator_pub_hex=coord_kp.public_key_hex,
        )

        # 1) M7.7: Multi-line e-commerce form + direct-town city (中山市->小榄镇) + market booth (文田蔬菜批发市场A棚16号)
        r_zs = rt.cot.parse(
            "收件人：杨志勇\n手机号码：18318957688\n所在地区：广东省中山市小榄镇\n详细地址：文田蔬菜批发市场A棚16号"
        )
        self.assertFalse(has_illegal_bioes_sequence(r_zs.tags))
        self.assertEqual(r_zs.standardized_fields.get("RECIPIENT"), "杨志勇")
        self.assertEqual(r_zs.standardized_fields.get("MOBILE"), "18318957688")
        self.assertEqual(r_zs.standardized_fields.get("COUNTRY"), "中国")
        self.assertEqual(r_zs.standardized_fields.get("ADMIN1"), "广东省")
        self.assertEqual(r_zs.standardized_fields.get("ADMIN2"), "中山市")
        self.assertEqual(r_zs.standardized_fields.get("TOWN"), "小榄镇")
        self.assertEqual(r_zs.standardized_fields.get("POI_NOISE"), "文田蔬菜批发市场")
        self.assertEqual(r_zs.standardized_fields.get("UNIT"), "A棚")
        self.assertEqual(r_zs.standardized_fields.get("HOUSE_NO"), "16号")
        self.assertNotIn("POSTCODE", r_zs.standardized_fields)
        self.assertEqual(r_zs.hierarchy_verification.adcode, "442000")
        self.assertEqual(r_zs.hierarchy_verification.adcode_level, "ADMIN2")
        self.assertTrue(r_zs.hierarchy_verification.valid)

        # 2) P0.1: Homonym district disambiguated by landline area code (朝阳区 + 010 -> 北京 110105)
        r_cy_bj = rt.cot.parse("朝阳区建外街道知春路18号 010-62345678")
        self.assertEqual(r_cy_bj.hierarchy_verification.adcode, "110105")
        self.assertEqual(r_cy_bj.hierarchy_verification.disambiguation_source, "landline_area_code")
        self.assertEqual(r_cy_bj.standardized_fields.get("ADMIN1"), "北京市")
        self.assertEqual(r_cy_bj.standardized_fields.get("ADMIN2"), "北京市")

        # 3) P0.1: Homonym district disambiguated by postcode prefix (朝阳区 + 130012 -> 长春 220104)
        r_cy_cc = rt.cot.parse("朝阳区红旗街88号 130012")
        self.assertEqual(r_cy_cc.hierarchy_verification.adcode, "220104")
        self.assertEqual(r_cy_cc.hierarchy_verification.disambiguation_source, "postcode")
        self.assertEqual(r_cy_cc.standardized_fields.get("ADMIN1"), "吉林省")
        self.assertEqual(r_cy_cc.standardized_fields.get("ADMIN2"), "长春市")

        # 4) P0.1: Homonym district disambiguated by landline area code (鼓楼区 + 0591 -> 福州 350102)
        r_gl_fz = rt.cot.parse("鼓楼区五四路66号 0591-87654321")
        self.assertEqual(r_gl_fz.hierarchy_verification.adcode, "350102")
        self.assertEqual(r_gl_fz.hierarchy_verification.disambiguation_source, "landline_area_code")
        self.assertEqual(r_gl_fz.standardized_fields.get("ADMIN1"), "福建省")
        self.assertEqual(r_gl_fz.standardized_fields.get("ADMIN2"), "福州市")

        # 5) P0.1: Honest ambiguous reporting when no province/city/postcode/area-code cues exist
        r_cy_amb = rt.cot.parse("朝阳区建外街道知春路18号")
        self.assertIsNone(r_cy_amb.hierarchy_verification.adcode)
        self.assertEqual(r_cy_amb.hierarchy_verification.disambiguation_source, "ambiguous")
        self.assertEqual(len(r_cy_amb.hierarchy_verification.adcode_candidates), 2)
        self.assertNotIn("ADMIN2", r_cy_amb.standardized_fields)

        # 6) P0.1: Exact hierarchy county-level city adcode (茂名市高州市 -> 440981)
        r_gz = rt.cot.parse("张*明 138****5678 广东省茂名市高州市金山街道金山开发区金辉路29号")
        self.assertEqual(r_gz.hierarchy_verification.adcode, "440981")
        self.assertEqual(r_gz.hierarchy_verification.adcode_level, "ADMIN3")
        self.assertEqual(r_gz.hierarchy_verification.disambiguation_source, "exact_hierarchy")


if __name__ == "__main__":
    unittest.main()
