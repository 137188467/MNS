from __future__ import annotations

import json
import random
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import List, Tuple

from .address_bundle import load_address_bundle
from .address_cot import (
    AddressCotExecutor,
    _mask_form_keys_1to1,
    _normalize_separators_1to1,
    _to_halfwidth_1to1,
)
from .address_schema import BIOES_TAGS, TAG_TO_ID, tokenize_address
from .address_server import DEFAULT_BUNDLE_PATH
from .address_tagger import compute_decode_constraints, viterbi_decode_bioes
from .ed25519_auth import Ed25519KeyPair
from .eval_robustness import (
    DEFAULT_GOLDEN_PATH,
    SEPARATOR_SPECS,
    evaluate_golden_dataset,
)


class TestAddressCommercialRobustness(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.coord_kp = Ed25519KeyPair.from_deterministic_label("coordinator_mns")
        cls.rt = load_address_bundle(
            DEFAULT_BUNDLE_PATH,
            require_signature=True,
            trusted_coordinator_pub_hex=cls.coord_kp.public_key_hex,
        )
        cls.cot: AddressCotExecutor = cls.rt.cot

    def test_01_form_key_and_separator_normalization_40plus_cases(self) -> None:
        # 1-to-1 length preservation and connector protection + counterexamples (>= 40 checks)
        form_key_cases: List[Tuple[str, str, List[str]]] = [
            ("收件人：张三", "    张三", ["RECIPIENT"]),
            ("收货人:李四", "    李四", ["RECIPIENT"]),
            ("联系人：王五", "    王五", ["RECIPIENT"]),
            ("姓名：赵六", "   赵六", ["RECIPIENT"]),
            ("联系电话：13800138000", "     13800138000", ["PHONE"]),
            ("手机号：13912345678", "    13912345678", ["PHONE"]),
            ("固话：021-50123456", "   021-50123456", ["PHONE"]),
            ("所在地区：广东省深圳市南山区", "     广东省深圳市南山区", ["REGION"]),
            ("省市区：北京市海淀区", "    北京市海淀区", ["REGION"]),
            ("详细地址：粤海街道高新南一道18号", "     粤海街道高新南一道18号", ["ADDRESS"]),
            ("邮编：518057", "   518057", ["POSTCODE"]),
            # Tightly adhered form keys (no space before next key)
            (
                "收件人：叶知秋联系电话：13922223333省市区：江苏省南京市建邺区详细地址：江东中路100号",
                "    叶知秋     13922223333    江苏省南京市建邺区     江东中路100号",
                ["RECIPIENT", "PHONE", "REGION", "ADDRESS"],
            ),
            # Bracketed form keys
            ("【收件人】周杰【电话】13700001111", "     周杰    13700001111", ["RECIPIENT", "PHONE"]),
            ("[地址]上海市浦东新区碧波路690号", "    上海市浦东新区碧波路690号", ["ADDRESS"]),
        ]
        for raw, expected_masked, expected_types in form_key_cases:
            masked, hints, bounds = _mask_form_keys_1to1(raw)
            self.assertEqual(len(masked), len(raw), f"1-to-1 length broken on {raw!r}")
            self.assertEqual(len(bounds), len(raw))
            self.assertEqual(masked, expected_masked)
            self.assertEqual([h[0] for h in hints], expected_types)

        # Separator normalization connector preservation vs field separator replacement
        sep_cases: List[Tuple[str, bool, str, bool]] = [
            # Protected connectors (must NOT be turned into space)
            ("021-50123456", False, "021-50123456", False),
            ("3-502室", False, "3-502室", False),
            ("138-0000-1111", False, "138-0000-1111", False),
            ("700-12345678-4521", False, "700-12345678-4521", False),
            ("13987654321,8821", False, "13987654321,8821", False),
            ("13812345678#4321", False, "13812345678#4321", False),
            ("3/502室", False, "3/502室", False),
            ("350 Fifth Ave.", True, "350 Fifth Ave.", False),
            ("NY 10016-2401", True, "NY 10016-2401", False),
            ("Tel: (415) ***-0192", True, "Tel: (415) ***-0192", False),
            ("12.5号", False, "12.5号", False),
            ("备注:到前致电", False, "备注:到前致电", False),
            ("备注：放门口", False, "备注：放门口", False),
            ("【工作日送达】", False, "【工作日送达】", False),
            ("(Ring bell twice)", True, "(Ring bell twice)", False),
            # Field separators (must become space and mark boundary_after)
            ("张三，13800138000", False, "张三 13800138000", True),
            ("张三,13800138000", False, "张三 13800138000", True),
            ("张三；13800138000", False, "张三 13800138000", True),
            ("张三;13800138000", False, "张三 13800138000", True),
            ("张三|13800138000", False, "张三 13800138000", True),
            ("张三、13800138000", False, "张三 13800138000", True),
            ("张三/13800138000", False, "张三 13800138000", True),
            ("张三 - 13800138000", False, "张三   13800138000", True),
            ("张三—13800138000", False, "张三 13800138000", True),
            ("张三~13800138000", False, "张三 13800138000", True),
            ("张三_13800138000", False, "张三 13800138000", True),
            ("张三\u200b13800138000", False, "张三 13800138000", True),
            ("张三\ufeff13800138000", False, "张三 13800138000", True),
            ("📍上海市浦东新区", False, " 上海市浦东新区", True),
            ("📞13800138000", False, " 13800138000", True),
            ("张三#北京市", False, "张三 北京市", True),
            ("张三.北京市", False, "张三 北京市", True),
            # English comma kept in text for expert_en, but still marks boundary_after
            ("350 Fifth Ave., New York, NY", True, "350 Fifth Ave., New York, NY", True),
            # Halfwidth conversion preserves length 1-to-1
            (_to_halfwidth_1to1("１３８００１３８０００，上海市"), False, "13800138000 上海市", True),
        ]
        for raw, is_en, expected_norm, expect_bound in sep_cases:
            norm, bounds = _normalize_separators_1to1(raw, is_english=is_en)
            self.assertEqual(len(norm), len(raw), f"1-to-1 length broken on {raw!r}")
            self.assertEqual(len(bounds), len(raw))
            self.assertEqual(norm, expected_norm, f"Unexpected norm for {raw!r}")
            self.assertEqual(any(bounds), expect_bound, f"Unexpected boundary flag for {raw!r}")

    def test_02_constrained_viterbi_force_o_and_hard_boundary(self) -> None:
        # Build synthetic probability sequence where Viterbi would normally merge across a separator
        num_tags = len(BIOES_TAGS)
        b_road = TAG_TO_ID["B-ROAD"]
        i_road = TAG_TO_ID["I-ROAD"]
        e_road = TAG_TO_ID["E-ROAD"]
        s_road = TAG_TO_ID["S-ROAD"]
        o_id = TAG_TO_ID["O"]

        def _row(high: Tuple[Tuple[int, float], ...]) -> List[float]:
            probs = [1e-4] * num_tags
            for idx, val in high:
                probs[idx] = val
            return probs

        # 3 tokens: tok0(B/S-ROAD), tok1(punct: I-ROAD high, O medium), tok2(E/S-ROAD)
        probs_seq = [
            _row(((b_road, 0.7), (s_road, 0.25), (o_id, 0.05))),
            _row(((i_road, 0.8), (o_id, 0.15))),
            _row(((e_road, 0.7), (s_road, 0.25), (o_id, 0.05))),
        ]
        unconstrained = viterbi_decode_bioes(probs_seq)
        self.assertEqual(unconstrained, ["B-ROAD", "I-ROAD", "E-ROAD"])

        forced = viterbi_decode_bioes(probs_seq, force_o_mask=[False, True, False])
        self.assertEqual(forced[1], "O")
        self.assertEqual(forced, ["S-ROAD", "O", "S-ROAD"])

        # Hard boundary between tok0 and tok1 must forbid I-ROAD / E-ROAD at tok1
        probs_2 = [
            _row(((b_road, 0.75), (s_road, 0.20))),
            _row(((e_road, 0.80), (s_road, 0.15))),
        ]
        self.assertEqual(viterbi_decode_bioes(probs_2), ["B-ROAD", "E-ROAD"])
        self.assertEqual(
            viterbi_decode_bioes(probs_2, hard_boundary_before=[False, True]),
            ["S-ROAD", "S-ROAD"],
        )

        # Verify compute_decode_constraints protects connectors while forcing stray punct to O
        toks = tokenize_address("3-502室 | 138-0000-1111")
        force_o, _ = compute_decode_constraints(toks)
        tok_map = {t.text: force_o[i] for i, t in enumerate(toks) if t.kind == "punct"}
        self.assertFalse(tok_map["-"])
        self.assertTrue(tok_map["|"])

    def test_03_step3_bug_fixes_municipality_zone_and_postcode_form_key(self) -> None:
        # Bug #1: Municipality must NOT be demoted to ADMIN3; county-level city MUST still demote
        r_bj = self.cot.parse("王刚，13811112222，北京市海淀区中关村街道中关村大街27号")
        self.assertEqual(r_bj.standardized_fields.get("ADMIN2"), "北京市")
        self.assertEqual(r_bj.standardized_fields.get("ADMIN3"), "海淀区")

        r_yw = self.cot.parse("浙江省金华市义乌市稠城街道工人北路108号")
        self.assertEqual(r_yw.standardized_fields.get("ADMIN2"), "金华市")
        self.assertEqual(r_yw.standardized_fields.get("ADMIN3"), "义乌市")

        # Bug #2: Postcode-only form key works cleanly without hurting recipient/admin
        r_pc = self.cot.parse("邮编：200120 上海市浦东新区陆家嘴街道世纪大道88号3201室")
        self.assertEqual(r_pc.standardized_fields.get("POSTCODE"), "200120")
        self.assertEqual(r_pc.standardized_fields.get("ADMIN2"), "上海市")
        self.assertEqual(r_pc.standardized_fields.get("ADMIN3"), "浦东新区")

        # Bug #3: Post-ADMIN3 development zone (`张江高科技园区`) -> POI_NOISE, `碧波路` -> ROAD
        r_zj = self.cot.parse("沈逸飞，13816162727，上海市浦东新区张江高科技园区碧波路690号2栋301室")
        self.assertEqual(r_zj.standardized_fields.get("RECIPIENT"), "沈逸飞")
        self.assertEqual(r_zj.standardized_fields.get("MOBILE"), "13816162727")
        self.assertEqual(r_zj.standardized_fields.get("ADMIN2"), "上海市")
        self.assertEqual(r_zj.standardized_fields.get("ADMIN3"), "浦东新区")
        self.assertEqual(r_zj.standardized_fields.get("ROAD"), "碧波路")
        self.assertEqual(r_zj.standardized_fields.get("HOUSE_NO"), "690号")
        self.assertEqual(r_zj.standardized_fields.get("UNIT"), "2栋301室")
        self.assertIn("张江高科技园区", r_zj.fields.get("POI_NOISE", []))

    def test_04_phase2_offset_roundtrip_property_across_random_permutations(self) -> None:
        rng = random.Random(202612)
        block_sets = [
            ["张三", "13800138000", "广东省深圳市南山区", "粤海街道高新南一道18号A座302室", "518057"],
            ["李娜", "13912345678", "北京市海淀区", "中关村街道中关村大街27号3-502室"],
            ["沈逸飞", "13816162727", "上海市浦东新区", "张江高科技园区碧波路690号2栋301室"],
            ["林婉儿", "021-50123456", "浙江省杭州市西湖区", "文新街道文三西路700号1栋2单元601室", "备注:放丰巢"],
            ["彭万里", "13788990011", "江苏省南京市建邺区", "莫愁湖街道江东中路100号B座908室", "（工作日送达）"],
        ]
        seps = [s for name, s in SEPARATOR_SPECS if name != "tight"]
        for blocks in block_sets:
            for _ in range(12):
                perm = list(blocks)
                rng.shuffle(perm)
                sep = rng.choice(seps)
                text = sep.join(perm)
                res = self.cot.parse(text)
                prev_end = -1
                for sp in res.spans:
                    self.assertGreaterEqual(sp.start, 0)
                    self.assertLessEqual(sp.end, len(text))
                    self.assertLess(sp.start, sp.end)
                    self.assertEqual(
                        text[sp.start : sp.end],
                        sp.text,
                        f"Offset mismatch on {text!r}: span={sp}",
                    )
                    self.assertGreaterEqual(sp.start, prev_end, f"Overlapping spans on {text!r}: {res.spans}")
                    prev_end = sp.end

    def test_05_real_golden_v0_and_separator_order_regression_gates(self) -> None:
        # Gate 1: Real-world paste golden set v0 (baseline was 12.5% four-element / 14.58% Full-EM)
        golden = evaluate_golden_dataset(self.cot, DEFAULT_GOLDEN_PATH)
        self.assertTrue(golden["available"])
        self.assertGreaterEqual(golden["sampleCount"], 45)
        self.assertGreaterEqual(golden["fourElementAccuracy"], 0.97, f"Golden failures: {golden['sampleFailures']}")
        self.assertGreaterEqual(golden["fullEm"], 0.95)

        # Gate 2: All 10 non-tight separators + reversed order + form keys produce identical structured output
        blocks = ["林晓明", "13812345678", "广东省深圳市南山区", "粤海街道高新南一道18号A座302室"]
        base_res = self.cot.parse(" ".join(blocks))
        base_sig = (
            base_res.standardized_fields.get("RECIPIENT"),
            base_res.standardized_fields.get("MOBILE"),
            base_res.standardized_fields.get("ADMIN1"),
            base_res.standardized_fields.get("ADMIN2"),
            base_res.standardized_fields.get("ADMIN3"),
            base_res.standardized_fields.get("ROAD"),
            base_res.standardized_fields.get("HOUSE_NO"),
            base_res.standardized_fields.get("UNIT"),
        )
        for name, sep in SEPARATOR_SPECS:
            if name == "tight":
                continue
            for ordered in (blocks, list(reversed(blocks))):
                res = self.cot.parse(sep.join(ordered))
                sig = (
                    res.standardized_fields.get("RECIPIENT"),
                    res.standardized_fields.get("MOBILE"),
                    res.standardized_fields.get("ADMIN1"),
                    res.standardized_fields.get("ADMIN2"),
                    res.standardized_fields.get("ADMIN3"),
                    res.standardized_fields.get("ROAD"),
                    res.standardized_fields.get("HOUSE_NO"),
                    res.standardized_fields.get("UNIT"),
                )
                self.assertEqual(sig, base_sig, f"Mismatch on sep={name}, ordered={ordered}")

        # Tightly adhered form keys must also match base_sig
        tight_fk = (
            "收件人：林晓明联系电话：13812345678所在地区：广东省深圳市南山区"
            "详细地址：粤海街道高新南一道18号A座302室"
        )
        res_fk = self.cot.parse(tight_fk)
        fk_sig = (
            res_fk.standardized_fields.get("RECIPIENT"),
            res_fk.standardized_fields.get("MOBILE"),
            res_fk.standardized_fields.get("ADMIN1"),
            res_fk.standardized_fields.get("ADMIN2"),
            res_fk.standardized_fields.get("ADMIN3"),
            res_fk.standardized_fields.get("ROAD"),
            res_fk.standardized_fields.get("HOUSE_NO"),
            res_fk.standardized_fields.get("UNIT"),
        )
        self.assertEqual(fk_sig, base_sig)

    def test_06_python_ts_100_percent_parity_on_commercial_robustness_probes(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        npx_bin = shutil.which("npx") or shutil.which("npx.cmd")
        if npx_bin is None:
            self.skipTest("npx not available")

        probes = [
            "张三，13800138000，广东省深圳市南山区粤海街道高新南一道18号A座302室",
            "张三|13800138000|广东省深圳市南山区|粤海街道高新南一道18号A座302室",
            "张三 - 13800138000 - 广东省深圳市南山区 - 粤海街道高新南一道18号A座302室",
            "收件人：叶知秋联系电话：13922223333省市区：江苏省南京市建邺区详细地址：江东中路100号3-502室",
            "【收件人】周杰【手机】13700001111【地址】北京市海淀区中关村街道中关村大街27号3/502室",
            "粤海街道高新南一道18号A座302室 广东省深圳市南山区 13800138000 张三",
            "备注:到前致电 粤海街道高新南一道18号A座302室 广东省深圳市南山区",
            "沈逸飞，13816162727，上海市浦东新区张江高科技园区碧波路690号2栋301室",
            "彭万里，13788990011，南山区粤海街道高新南一道18号A座302室",
            "邮编：200120 上海市浦东新区陆家嘴街道世纪大道88号3201室",
            "浙江省金华市义乌市稠城街道工人北路108号 13987654321,8821 陈先生",
            "１３８００１３８０００；陈伟；四川省成都市武侯区玉林街道天府大道400号",
            "📍上海市浦东新区陆家嘴街道世纪大道88号 📞13816162727 沈逸飞",
            "福建省厦门市湖里区禾山街道建新南路18号3栋***室何俊139-****-4321",
            "香港新界荃灣區青山公路68號嘉湖山莊翠湖居3座11樓E室 林先生收 +852 9*** 5678",
            "Attn: John S***, Suite ***, 350 Fifth Ave., New York, NY 10016-2401, USA Tel: (415) ***-0192",
        ]

        payload = {
            "bundleParity": {
                "bundlePath": str(DEFAULT_BUNDLE_PATH),
                "trustedCoordinatorPubHex": self.coord_kp.public_key_hex,
                "texts": probes,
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
            ts_out = json.loads(proc.stdout)["bundleResult"]
            self.assertTrue(ts_out["signatureVerified"])
            self.assertEqual(ts_out["bundleChecksum"], self.rt.bundle_checksum)
            ts_results = ts_out["predictions"]
            self.assertEqual(len(ts_results), len(probes))

            for probe, ts_item in zip(probes, ts_results):
                py_res = self.cot.parse(probe)
                has_non_bmp = any(ord(ch) > 0xFFFF for ch in probe)
                if has_non_bmp:
                    self.assertEqual(
                        [t for t in py_res.tags if t != "O"],
                        [t for t in ts_item["tags"] if t != "O"],
                        f"Py vs TS entity tags mismatch on {probe!r}",
                    )
                else:
                    self.assertEqual(
                        py_res.tags,
                        ts_item["tags"],
                        f"Py vs TS tags mismatch on {probe!r}:\n  PY={py_res.tags}\n  TS={ts_item['tags']}",
                    )
                self.assertEqual(
                    py_res.standardized_fields,
                    ts_item["standardizedFields"],
                    f"Py vs TS standardizedFields mismatch on {probe!r}",
                )
        finally:
            tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
