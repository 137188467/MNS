from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .address_bundle import load_address_bundle
from .address_cot import AddressCotExecutor
from .address_dataset import DEFAULT_DATASET_DIR, load_address_dataset_dir
from .address_schema import AddressSpan, evaluate_address_predictions
from .address_server import DEFAULT_BUNDLE_PATH
from .ed25519_auth import Ed25519KeyPair

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GOLDEN_PATH = REPO_ROOT / "data" / "eval" / "real_golden_v0.jsonl"
DEFAULT_REPORTS_DIR = REPO_ROOT / "reports" / "robustness"

_STRIP_SEPS = " \t\r\n,，;；|、/~—–_【】[]()（）“”\"':："

SEPARATOR_SPECS: Tuple[Tuple[str, str], ...] = (
    ("space", " "),
    ("newline", "\n"),
    ("tab", "\t"),
    ("zh_comma", "，"),
    ("en_comma", ","),
    ("semicolon", "；"),
    ("pipe", "|"),
    ("dunhao", "、"),
    ("slash", "/"),
    ("spaced_hyphen", " - "),
    ("tight", ""),
)

_FORM_KEY_LABELS: Dict[str, str] = {
    "RECIPIENT": "收件人：",
    "MOBILE": "联系电话：",
    "LANDLINE": "固话：",
    "REGION": "所在地区：",
    "DETAIL": "详细地址：",
    "POSTCODE": "邮编：",
}

_REGION_SLOTS = frozenset({"COUNTRY", "ADMIN1", "ADMIN2", "ADMIN3"})
_DETAIL_SLOTS = frozenset({"TOWN", "ROAD", "HOUSE_NO", "UNIT"})


def _normalize_span_pair(slot: str, text: str) -> Tuple[str, str]:
    return (slot, text.strip(_STRIP_SEPS))


def _spans_multiset(spans: Sequence[AddressSpan]) -> Counter[Tuple[str, str]]:
    c: Counter[Tuple[str, str]] = Counter()
    for sp in spans:
        norm_txt = sp.text.strip(_STRIP_SEPS)
        if norm_txt:
            c[(sp.slot, norm_txt)] += 1
    return c


def _spans_exact_match(gold_spans: Sequence[AddressSpan], pred_spans: Sequence[AddressSpan]) -> bool:
    return _spans_multiset(gold_spans) == _spans_multiset(pred_spans)


def _to_fullwidth_partial(text: str) -> str:
    out: List[str] = []
    for idx, ch in enumerate(text):
        code = ord(ch)
        if idx % 2 == 0 and 0x21 <= code <= 0x7E and ch not in ("*", "-"):
            out.append(chr(code + 0xFEE0))
        else:
            out.append(ch)
    return "".join(out)


def _group_spans_into_blocks(
    raw_text: str,
    spans: Sequence[AddressSpan],
) -> List[Tuple[str, str, List[AddressSpan]]]:
    """
    Groups contiguous spans of a sample into logical field blocks:
      RECIPIENT / MOBILE / LANDLINE / REGION / DETAIL / POSTCODE / POI_NOISE
    Returns [(block_kind, block_text, [relative_spans...]), ...].
    """
    ordered = sorted(spans, key=lambda s: (s.start, s.end))
    blocks: List[Tuple[str, List[AddressSpan]]] = []

    def _kind_for(slot: str) -> str:
        if slot in _REGION_SLOTS:
            return "REGION"
        if slot in _DETAIL_SLOTS:
            return "DETAIL"
        return slot

    for sp in ordered:
        k = _kind_for(sp.slot)
        if blocks and blocks[-1][0] == k:
            prev_last = blocks[-1][1][-1]
            gap = raw_text[prev_last.end : sp.start]
            if k in ("REGION", "DETAIL") and (gap == "" or gap.isspace()):
                blocks[-1][1].append(sp)
                continue
        blocks.append((k, [sp]))

    out: List[Tuple[str, str, List[AddressSpan]]] = []
    for k, sp_list in blocks:
        b_start = sp_list[0].start
        b_end = sp_list[-1].end
        b_text = raw_text[b_start:b_end]
        rel_spans = [
            AddressSpan(s.slot, s.start - b_start, s.end - b_start, s.text)
            for s in sp_list
        ]
        out.append((k, b_text, rel_spans))
    return out


def _join_blocks(
    blocks: Sequence[Tuple[str, str, List[AddressSpan]]],
    sep: str,
    *,
    with_form_keys: bool = False,
    mixed_seps: Optional[Sequence[str]] = None,
    fullwidth_mix: bool = False,
) -> Tuple[str, List[AddressSpan]]:
    chunks: List[str] = []
    spans: List[AddressSpan] = []
    cursor = 0
    for idx, (kind, b_text, rel_spans) in enumerate(blocks):
        if idx > 0:
            cur_sep = mixed_seps[(idx - 1) % len(mixed_seps)] if mixed_seps else sep
            chunks.append(cur_sep)
            cursor += len(cur_sep)
        if with_form_keys and kind in _FORM_KEY_LABELS:
            fk = _FORM_KEY_LABELS[kind]
            chunks.append(fk)
            cursor += len(fk)
        chunk_txt = _to_fullwidth_partial(b_text) if (fullwidth_mix and kind in ("POSTCODE", "DETAIL")) else b_text
        base = cursor
        chunks.append(chunk_txt)
        cursor += len(chunk_txt)
        for rs in rel_spans:
            st = base + rs.start
            ed = base + rs.end
            spans.append(AddressSpan(rs.slot, st, ed, chunk_txt[rs.start : rs.end]))
    return "".join(chunks), spans


def _normalize_phone_cmp(val: str) -> str:
    return (
        val.strip()
        .replace(" ", "")
        .replace("转", "-")
        .replace("轉", "-")
        .replace("#", "-")
        .replace(",", "-")
        .replace("分机", "-")
        .replace("分機", "-")
    )


def evaluate_golden_dataset(
    cot: AddressCotExecutor,
    golden_path: Path = DEFAULT_GOLDEN_PATH,
) -> Dict[str, Any]:
    """
    Evaluates the real-world paste-style golden set (`data/eval/real_golden_v0.jsonl`)
    on both 13-slot Full-EM and e-commerce/logistics Four-Element Accuracy:
      1. recipient (收件人)
      2. phone (手机或固话)
      3. admin (省/市/区三要素标准化)
      4. detail (乡镇/道路/门牌/单元拼接)
    """
    if not golden_path.exists():
        return {"available": False, "path": str(golden_path)}

    rows: List[Dict[str, Any]] = []
    with golden_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))

    full_em_hits = 0
    four_all_hits = 0
    elem_hits = {"recipient": 0, "phone": 0, "admin": 0, "detail": 0}
    latencies: List[float] = []
    failures: List[Dict[str, Any]] = []

    for row in rows:
        text = row["text"]
        gold_spans = [
            AddressSpan(s["slot"], int(s["start"]), int(s["end"]), s["text"])
            for s in row["spans"]
        ]
        t0 = time.perf_counter()
        res = cot.parse(text)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        em_ok = _spans_exact_match(gold_spans, res.spans)
        if em_ok:
            full_em_hits += 1

        fe = row["fourElements"]
        sf = res.standardized_fields

        pred_rec = (sf.get("RECIPIENT") or "").strip()
        gold_rec = (fe.get("recipient") or "").strip()
        ok_rec = pred_rec == gold_rec

        pred_phone = _normalize_phone_cmp(sf.get("MOBILE") or sf.get("LANDLINE") or "")
        gold_phone = _normalize_phone_cmp(fe.get("phone") or "")
        ok_phone = pred_phone == gold_phone

        pred_admin = "|".join(
            (sf.get(k) or "").strip()
            for k in ("ADMIN1", "ADMIN2", "ADMIN3")
            if (sf.get(k) or "").strip()
        )
        gold_admin = (fe.get("admin") or "").strip()
        ok_admin = pred_admin == gold_admin

        pred_detail = "".join(
            (sf.get(k) or "").strip()
            for k in ("TOWN", "ROAD", "HOUSE_NO", "UNIT")
            if (sf.get(k) or "").strip()
        ).replace(" ", "")
        gold_detail = (fe.get("detail") or "").strip().replace(" ", "")
        ok_detail = pred_detail == gold_detail

        if ok_rec:
            elem_hits["recipient"] += 1
        if ok_phone:
            elem_hits["phone"] += 1
        if ok_admin:
            elem_hits["admin"] += 1
        if ok_detail:
            elem_hits["detail"] += 1

        all_four = ok_rec and ok_phone and ok_admin and ok_detail
        if all_four:
            four_all_hits += 1
        elif len(failures) < 15:
            failures.append(
                {
                    "id": row["id"],
                    "category": row.get("category", ""),
                    "text": text,
                    "goldFour": fe,
                    "predFour": {
                        "recipient": pred_rec,
                        "phone": pred_phone,
                        "admin": pred_admin,
                        "detail": pred_detail,
                    },
                    "predSpans": [(s.slot, s.text) for s in res.spans],
                }
            )

    n = max(1, len(rows))
    sorted_lat = sorted(latencies)
    p99_idx = min(len(sorted_lat) - 1, int(0.99 * len(sorted_lat))) if sorted_lat else 0
    return {
        "available": True,
        "path": str(golden_path),
        "sampleCount": len(rows),
        "fullEm": round(full_em_hits / n, 4),
        "fourElementAccuracy": round(four_all_hits / n, 4),
        "perElementAccuracy": {k: round(v / n, 4) for k, v in elem_hits.items()},
        "avgLatencyMs": round(statistics.mean(latencies), 4) if latencies else 0.0,
        "p99LatencyMs": round(sorted_lat[p99_idx], 4) if sorted_lat else 0.0,
        "sampleFailures": failures,
    }


def _load_external_bench_samples(path: Path, sample_limit: int, seed: int) -> List[Tuple[str, List[Tuple[str, str, List[AddressSpan]]]]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            if row.get("split", "holdout") != "holdout":
                continue
            rows.append(row)
    eligible: List[Tuple[str, List[Tuple[str, str, List[AddressSpan]]]]] = []
    for row in rows:
        text = row["text"]
        spans = [AddressSpan(s["slot"], int(s["start"]), int(s["end"]), s["text"]) for s in row["spans"]]
        blocks = _group_spans_into_blocks(text, spans)
        if len(blocks) >= 2:
            eligible.append((row.get("id", ""), blocks))
    rng = random.Random(seed)
    if len(eligible) > sample_limit:
        eligible = rng.sample(eligible, sample_limit)
    return eligible


def run_robustness_evaluation(
    cot: AddressCotExecutor,
    *,
    dataset_path: Optional[Path] = None,
    golden_path: Path = DEFAULT_GOLDEN_PATH,
    seed: int = 7,
    sample_limit: int = 400,
    tag: str = "latest",
    save_report: bool = True,
) -> Dict[str, Any]:
    """
    Phase 0 Robustness Evaluation Suite (`COMMERCIAL_ACCURACY_PLAN.md`):
      1. Synthetic holdout Full-EM & Macro-F1 (unperturbed baseline)
      2. 11 Separator styles (space, newline, tab, ，, ,, ；, |, 、, /, ' - ', tight) + mixed + fullwidth
      3. Field order permutations (original, reversed, 3x random permutations)
      4. Form-key templates (spaced form keys & tight-adhesion form keys)
      5. Real-world paste-style golden set (`data/eval/real_golden_v0.jsonl`) four-element accuracy & Full-EM
      6. CPU single-item latency (avg, P50, P95, P99)
    """
    ds = load_address_dataset_dir(DEFAULT_DATASET_DIR, include_custom=True)
    holdout_records = list(ds.independent_holdout)

    # 1. Unperturbed synthetic holdout evaluation + latency profiling
    holdout_pred_tags: List[List[str]] = []
    holdout_latencies: List[float] = []
    for rec in holdout_records:
        t0 = time.perf_counter()
        res = cot.parse(rec.example.text)
        holdout_latencies.append((time.perf_counter() - t0) * 1000.0)
        holdout_pred_tags.append(res.tags)

    holdout_eval = evaluate_address_predictions(
        [r.example for r in holdout_records],
        holdout_pred_tags,
        total_latency_ms=sum(holdout_latencies),
    )

    # 2. Build multi-block zh_hans perturbation pool (from external bench if provided, else holdout zh_hans)
    if dataset_path is not None and dataset_path.exists():
        block_pool = _load_external_bench_samples(dataset_path, sample_limit=sample_limit, seed=seed)
        pool_source = str(dataset_path)
    else:
        block_pool = []
        for idx_r, rec in enumerate(holdout_records):
            if rec.example.script != "zh_hans":
                continue
            blocks = _group_spans_into_blocks(rec.example.text, rec.example.spans)
            if len(blocks) >= 2:
                block_pool.append((f"holdout_{idx_r}", blocks))
        pool_source = str(DEFAULT_DATASET_DIR / "holdout.jsonl")

    # 3. Separator robustness across 11 styles (original order)
    sep_metrics: Dict[str, float] = {}
    sep_reversed_metrics: Dict[str, float] = {}
    for sep_name, sep_str in SEPARATOR_SPECS:
        orig_hits = 0
        rev_hits = 0
        for _, blocks in block_pool:
            # Tight concatenation between REGION and DETAIL keeps original CJK layout;
            # for separator perturbation we join all blocks with sep_str
            txt_orig, gold_orig = _join_blocks(blocks, sep_str)
            res_orig = cot.parse(txt_orig)
            if _spans_exact_match(gold_orig, res_orig.spans):
                orig_hits += 1

            rev_blocks = list(reversed(blocks))
            txt_rev, gold_rev = _join_blocks(rev_blocks, sep_str)
            res_rev = cot.parse(txt_rev)
            if _spans_exact_match(gold_rev, res_rev.spans):
                rev_hits += 1

        denom = max(1, len(block_pool))
        sep_metrics[sep_name] = round(orig_hits / denom, 4)
        sep_reversed_metrics[sep_name] = round(rev_hits / denom, 4)

    # Extra perturbations: mixed separators, fullwidth mix, spaced form keys, tight form keys
    mixed_seps = ["，", "；", "|", " - ", "/"]
    mixed_hits = 0
    fw_hits = 0
    fk_spaced_hits = 0
    fk_tight_hits = 0
    for _, blocks in block_pool:
        txt_m, gold_m = _join_blocks(blocks, " ", mixed_seps=mixed_seps)
        if _spans_exact_match(gold_m, cot.parse(txt_m).spans):
            mixed_hits += 1

        txt_fw, gold_fw = _join_blocks(blocks, "，", fullwidth_mix=True)
        # Compare ignoring fullwidth->halfwidth normalization differences on digits/ascii
        res_fw = cot.parse(txt_fw)
        gold_fw_hw = Counter(
            (s.slot, s.text.translate(str.maketrans({chr(c): chr(c - 0xFEE0) for c in range(0xFF01, 0xFF5F)})).strip(_STRIP_SEPS))
            for s in gold_fw
            if s.text.strip(_STRIP_SEPS)
        )
        pred_fw_hw = Counter(
            (s.slot, s.text.translate(str.maketrans({chr(c): chr(c - 0xFEE0) for c in range(0xFF01, 0xFF5F)})).strip(_STRIP_SEPS))
            for s in res_fw.spans
            if s.text.strip(_STRIP_SEPS)
        )
        if gold_fw_hw == pred_fw_hw:
            fw_hits += 1

        txt_fk, gold_fk = _join_blocks(blocks, " ", with_form_keys=True)
        if _spans_exact_match(gold_fk, cot.parse(txt_fk).spans):
            fk_spaced_hits += 1

        txt_fkt, gold_fkt = _join_blocks(blocks, "", with_form_keys=True)
        if _spans_exact_match(gold_fkt, cot.parse(txt_fkt).spans):
            fk_tight_hits += 1

    denom = max(1, len(block_pool))
    sep_metrics["mixed_sep"] = round(mixed_hits / denom, 4)
    sep_metrics["fullwidth_mix"] = round(fw_hits / denom, 4)

    # 4. Random field order permutations (3 trials, seed=7)
    rng = random.Random(seed)
    perm_ems: List[float] = []
    for _trial in range(3):
        hits = 0
        for _, blocks in block_pool:
            perm = list(blocks)
            if len(perm) >= 2:
                rng.shuffle(perm)
                if perm == list(blocks):
                    perm.reverse()
            txt_p, gold_p = _join_blocks(perm, " ")
            if _spans_exact_match(gold_p, cot.parse(txt_p).spans):
                hits += 1
        perm_ems.append(round(hits / denom, 4))

    # 5. Real golden dataset v0
    golden_report = evaluate_golden_dataset(cot, golden_path)

    # Summary aggregates matching COMMERCIAL_ACCURACY_PLAN.md gates
    base_11_names = [name for name, _ in SEPARATOR_SPECS]
    non_ws_names = [name for name, s in SEPARATOR_SPECS if s not in (" ", "\n", "\t")]
    sep_avg_all = round(sum(sep_metrics[k] for k in base_11_names) / len(base_11_names), 4)
    sep_avg_non_ws = round(sum(sep_metrics[k] for k in non_ws_names) / len(non_ws_names), 4)
    order_rev_avg = round(sum(sep_reversed_metrics[k] for k in base_11_names) / len(base_11_names), 4)
    order_random_avg = round(sum(perm_ems) / len(perm_ems), 4)

    sorted_lat = sorted(holdout_latencies)
    p50_idx = int(0.50 * (len(sorted_lat) - 1)) if sorted_lat else 0
    p95_idx = int(0.95 * (len(sorted_lat) - 1)) if sorted_lat else 0
    p99_idx = int(0.99 * (len(sorted_lat) - 1)) if sorted_lat else 0

    report: Dict[str, Any] = {
        "tag": tag,
        "seed": seed,
        "poolSource": pool_source,
        "poolSize": len(block_pool),
        "syntheticHoldout": {
            "sampleCount": holdout_eval.sample_count,
            "macroF1": round(holdout_eval.macro_f1, 4),
            "microF1": round(holdout_eval.micro_f1, 4),
            "fullAddressEm": round(holdout_eval.full_address_em, 4),
            "tokenAccuracy": round(holdout_eval.token_accuracy, 4),
        },
        "separatorRobustness": {
            "avg11Em": sep_avg_all,
            "avgNonWhitespace8Em": sep_avg_non_ws,
            "bySeparatorOriginal": sep_metrics,
            "bySeparatorReversed": sep_reversed_metrics,
        },
        "fieldOrderRobustness": {
            "originalSpaceEm": sep_metrics["space"],
            "reversedSpaceEm": sep_reversed_metrics["space"],
            "reversedAll11AvgEm": order_rev_avg,
            "randomPerm3Trials": perm_ems,
            "randomPermAvgEm": order_random_avg,
        },
        "formKeyRobustness": {
            "spacedFormKeysEm": round(fk_spaced_hits / denom, 4),
            "tightFormKeysEm": round(fk_tight_hits / denom, 4),
        },
        "realGoldenV0": golden_report,
        "latencyMs": {
            "avg": round(statistics.mean(sorted_lat), 4) if sorted_lat else 0.0,
            "p50": round(sorted_lat[p50_idx], 4) if sorted_lat else 0.0,
            "p95": round(sorted_lat[p95_idx], 4) if sorted_lat else 0.0,
            "p99": round(sorted_lat[p99_idx], 4) if sorted_lat else 0.0,
        },
    }

    if save_report:
        out_dir = DEFAULT_REPORTS_DIR / tag
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "metrics.json"
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="MNS Address Parser Robustness Benchmark (Phase 0)")
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE_PATH)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN_PATH)
    parser.add_argument("--tag", type=str, default="latest")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--limit", type=int, default=400)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    coord_kp = Ed25519KeyPair.from_deterministic_label("coordinator_mns")
    rt = load_address_bundle(
        args.bundle,
        require_signature=True,
        trusted_coordinator_pub_hex=coord_kp.public_key_hex,
    )
    report = run_robustness_evaluation(
        rt.cot,
        dataset_path=args.dataset,
        golden_path=args.golden,
        seed=args.seed,
        sample_limit=args.limit,
        tag=args.tag,
        save_report=not args.no_save,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
