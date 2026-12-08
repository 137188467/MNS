from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .address_gazetteer import AddressGazetteer, load_address_gazetteer
from .address_schema import (
    AddressEvalReport,
    AddressExample,
    AddressSlot,
    AddressSpan,
    ScriptLabel,
    evaluate_address_predictions,
    spans_to_bioes,
    tokenize_address,
)
from .address_tagger import is_legal_bioes_end, is_legal_bioes_start, is_legal_bioes_transition

SplitName = str  # "train" | "calibration" | "holdout"
DATASET_SCHEMA_VERSION = "mns.address_dataset.v2"
DEFAULT_DATASET_DIR = Path(__file__).resolve().parent.parent / "data" / "address_dataset"


@dataclass(frozen=True)
class AddressDatasetRecord:
    example: AddressExample
    split: SplitName
    regime: str
    city_district_key: str
    road_key: str
    has_noise: bool
    has_typo: bool
    sub_parts: Tuple[Tuple[str, str], ...] = ()
    masked_fields: Tuple[str, ...] = ()


@dataclass(frozen=True)
class PoisonedAddressRecord:
    text: str
    script: ScriptLabel
    attack_type: str  # "label_flip" | "illegal_bioes" | "slot_truncation"
    tokens: Tuple[str, ...]
    clean_tags: Tuple[str, ...]
    poisoned_tags: Tuple[str, ...]


@dataclass(frozen=True)
class DatasetIsolationReport:
    zero_leakage: bool
    text_overlap_train_cal: int
    text_overlap_train_holdout: int
    text_overlap_cal_holdout: int
    road_overlap_train_cal: int
    road_overlap_train_holdout: int
    road_overlap_cal_holdout: int
    city_district_overlap_train_cal: int
    city_district_overlap_train_holdout: int
    city_district_overlap_cal_holdout: int
    script_counts: Dict[str, Dict[str, int]]


@dataclass(frozen=True)
class AddressDatasetBundle:
    seed: int
    train: Tuple[AddressDatasetRecord, ...]
    calibration: Tuple[AddressDatasetRecord, ...]
    independent_holdout: Tuple[AddressDatasetRecord, ...]
    poisoned_sets: Dict[str, Tuple[PoisonedAddressRecord, ...]]
    isolation: DatasetIsolationReport


def _assemble_example(
    parts: Sequence[Tuple[Optional[AddressSlot], str]],
    script: ScriptLabel,
    sep: str = "",
) -> AddressExample:
    chunks: List[str] = []
    spans: List[AddressSpan] = []
    cursor = 0
    for _idx, (slot, chunk) in enumerate(parts):
        if not chunk:
            continue
        if len(chunks) > 0:
            actual_sep = sep
            if not actual_sep:
                prev_ch = chunks[-1][-1]
                next_ch = chunk[0]
                if (prev_ch.isdigit() and next_ch.isdigit()) or (
                    prev_ch.isascii() and prev_ch.isalpha() and next_ch.isascii() and next_ch.isalpha()
                ):
                    actual_sep = " "
            if actual_sep:
                chunks.append(actual_sep)
                cursor += len(actual_sep)
        start = cursor
        chunks.append(chunk)
        cursor += len(chunk)
        if slot is not None:
            spans.append(AddressSpan(slot=slot, start=start, end=cursor, text=chunk))
    return AddressExample(text="".join(chunks), script=script, spans=tuple(spans))


def _inject_typo(text: str, typo_pairs: Sequence[Sequence[str]], rng: random.Random) -> Tuple[str, bool]:
    candidates = []
    for wrong, right in typo_pairs:
        # typo_pairs in json are [typo_form, clean_form] OR [clean, typo]; handle both directions safely
        if right in text:
            candidates.append((right, wrong))
        elif wrong in text:
            candidates.append((wrong, right))
    if not candidates:
        return text, False
    src, dst = rng.choice(candidates)
    return text.replace(src, dst, 1), True


def _extract_unit_sub_parts(unit: str) -> Dict[str, str]:
    """Extracts granular building/unit/floor/room sub-parts for future schema re-projection."""
    sub: Dict[str, str] = {}
    m_b = re.search(r"([A-Za-z0-9东东西南北]+(?:栋|棟|幢|座|号楼|號樓)|(?:Block|Tower|Bldg)\s+[A-Za-z0-9]+)", unit)
    if m_b:
        sub["building"] = m_b.group(1)
    m_u = re.search(r"([0-9]+(?:单元|單元|期)|(?:Unit)\s+[A-Za-z0-9]+)", unit)
    if m_u:
        sub["unitNo"] = m_u.group(1)
    m_f = re.search(r"([0-9\*]+(?:楼|樓|层|層)|(?:Fl\.?|Floor)\s*[0-9\*]+)", unit)
    if m_f:
        sub["floor"] = m_f.group(1)
    m_r = re.search(r"([0-9A-Za-z\*]+(?:室|房|户|戶|舖)|(?:Rm|Room|Suite|Ste\.?|Apt\.?|Flat)\s+[0-9A-Za-z\*]+)", unit)
    if m_r:
        sub["room"] = m_r.group(1)
    return sub


def _mask_address_chunk(slot: AddressSlot, value: str, rng: random.Random) -> Tuple[str, bool]:
    """Applies realistic `*` masking to address detail slots while preserving suffixes."""
    if "*" in value or len(value) < 2:
        return value, False
    if slot == "HOUSE_NO":
        if value.endswith(("号", "號")):
            return "**" + value[-1], True
        if value[0].isdigit():
            return "***", True
    elif slot == "ROAD":
        if value.endswith(("路", "街", "道", "段")):
            return "***" + value[-1], True
        words = value.split()
        if len(words) >= 2:
            return "*** " + words[-1], True
    elif slot == "UNIT":
        m = re.search(r"(\d{2,4})(室|房|樓|楼)", value)
        if m:
            return value[: m.start(1)] + "***" + m.group(2) + value[m.end() :], True
        m_en = re.search(r"(\d+[A-Za-z]?)$", value)
        if m_en:
            return value[: m_en.start(1)] + "***", True
    return value, False


def _pick_zh_hans_mobile(gaz: AddressGazetteer, rng: random.Random) -> Tuple[str, str, Optional[str]]:
    mb_cfg = gaz.raw["contacts"]["mobiles"]["zh_hans"]
    cat = rng.choice(["standard", "virtual_ext", "cn_700", "cn_95013"])
    num = rng.choice(mb_cfg[cat])
    ext: Optional[str] = None
    m_ext = re.search(r"(?:-|转|轉|#|,)([0-9\*]{3,6})$", num)
    if m_ext and cat in ("virtual_ext", "cn_700"):
        ext = m_ext.group(1)
    return num, cat, ext


def _extract_landline_ext(num: str) -> Optional[str]:
    m = re.search(r"(?:转|轉|#|ext\.?\s*|-(?=\d{2,4}$))([0-9\*]{2,5})$", num, re.IGNORECASE)
    return m.group(1) if m else None


def _build_zh_hans_split(
    gaz: AddressGazetteer,
    split: SplitName,
    count: int,
    rng: random.Random,
) -> List[AddressDatasetRecord]:
    zh = gaz.raw["zh_hans"]
    contacts = gaz.raw["contacts"]
    regions = [r for r in zh["regions"] if r["split"] == split]
    roads = list(zh["road_pools"][split])
    houses = zh["house_numbers"]
    units = zh["units"]
    noises = zh["noise_phrases"]
    typo_pairs = zh["typo_replacements"]
    recips = list(contacts["recipients"]["zh_hans"][split])
    landlines = list(contacts["landlines"]["zh_hans"])

    records: List[AddressDatasetRecord] = []
    seen_texts: Set[str] = set()
    regimes = [
        "zh_hans_standard",
        "zh_hans_abbr_missing_admin",
        "zh_hans_nospace_long",
        "zh_hans_typo",
        "zh_hans_contact_masked",
    ]

    attempts = 0
    while len(records) < count and attempts < count * 10:
        attempts += 1
        regime = regimes[len(records) % len(regimes)]
        reg = rng.choice(regions)
        dist = rng.choice(reg["districts"])
        town = rng.choice(dist["towns"])
        road = rng.choice(roads)
        house = rng.choice(houses)
        unit = rng.choice(units)
        postcode = dist["postcode"]

        a1 = reg["admin1"]
        a2 = reg["admin2"]
        a3 = dist["admin3"]
        has_noise = False
        has_typo = False
        sub_parts = _extract_unit_sub_parts(unit)
        masked_fields: List[str] = []

        parts: List[Tuple[Optional[AddressSlot], str]] = []
        if regime == "zh_hans_standard":
            if rng.random() < 0.25:
                parts.append(("COUNTRY", reg["country"]))
            if a1 != a2:
                parts.append(("ADMIN1", a1))
            parts.extend([
                ("ADMIN2", a2),
                ("ADMIN3", a3),
                ("TOWN", town),
                ("ROAD", road),
                ("HOUSE_NO", house),
                ("UNIT", unit),
            ])
            if rng.random() < 0.55:
                parts.append(("POSTCODE", postcode))
        elif regime == "zh_hans_abbr_missing_admin":
            mode = rng.choice(["drop_prov", "short_prov_city", "district_only"])
            if mode == "drop_prov":
                parts.extend([
                    ("ADMIN2", reg["admin2_short"]),
                    ("ADMIN3", a3),
                    ("TOWN", town),
                    ("ROAD", road),
                    ("HOUSE_NO", house),
                    ("UNIT", unit),
                ])
            elif mode == "short_prov_city":
                if a1 != a2:
                    parts.append(("ADMIN1", reg["admin1_short"]))
                parts.extend([
                    ("ADMIN2", a2),
                    ("ADMIN3", a3),
                    ("ROAD", road),
                    ("HOUSE_NO", house),
                    ("UNIT", unit),
                ])
            else:
                parts.extend([
                    ("ADMIN3", a3),
                    ("TOWN", town),
                    ("ROAD", road),
                    ("HOUSE_NO", house),
                    ("UNIT", unit),
                    ("POSTCODE", postcode),
                ])
        elif regime == "zh_hans_nospace_long":
            has_noise = True
            noise = rng.choice(noises)
            if a1 != a2:
                parts.append(("ADMIN1", a1))
            parts.extend([
                ("ADMIN2", a2),
                ("ADMIN3", a3),
                ("TOWN", town),
                ("ROAD", road),
                ("HOUSE_NO", house),
                ("UNIT", unit),
                ("POI_NOISE", noise),
            ])
            if rng.random() < 0.45:
                rec = rng.choice(recips)
                mob, mtype, mext = _pick_zh_hans_mobile(gaz, rng)
                sub_parts["mobileType"] = mtype
                if mext:
                    sub_parts["mobileExt"] = mext
                if "*" in rec:
                    masked_fields.append("RECIPIENT")
                if "*" in mob:
                    masked_fields.append("MOBILE")
                parts.extend([(None, " "), ("RECIPIENT", rec), (None, " "), ("MOBILE", mob)])
        elif regime == "zh_hans_typo":
            town_t, ok1 = _inject_typo(town, typo_pairs, rng)
            road_t, ok2 = _inject_typo(road, typo_pairs, rng) if not ok1 else (road, False)
            unit_t, ok3 = _inject_typo(unit, typo_pairs, rng) if not (ok1 or ok2) else (unit, False)
            has_typo = ok1 or ok2 or ok3
            if a1 != a2:
                parts.append(("ADMIN1", a1))
            parts.extend([
                ("ADMIN2", a2),
                ("ADMIN3", a3),
                ("TOWN", town_t),
                ("ROAD", road_t),
                ("HOUSE_NO", house),
                ("UNIT", unit_t),
            ])
            if rng.random() < 0.4:
                parts.append(("POSTCODE", postcode))
        else:  # zh_hans_contact_masked: head / tail / labelled / dual-phone / detail masking
            rec = rng.choice(recips)
            mob, mtype, mext = _pick_zh_hans_mobile(gaz, rng)
            land = rng.choice(landlines)
            lext = _extract_landline_ext(land)
            sub_parts["mobileType"] = mtype
            if mext:
                sub_parts["mobileExt"] = mext
            if "*" in rec:
                masked_fields.append("RECIPIENT")

            road_m, house_m, unit_m = road, house, unit
            if rng.random() < 0.45:
                house_m, ok_hm = _mask_address_chunk("HOUSE_NO", house, rng)
                if ok_hm:
                    masked_fields.append("HOUSE_NO")
            if rng.random() < 0.35:
                unit_m, ok_um = _mask_address_chunk("UNIT", unit, rng)
                if ok_um:
                    masked_fields.append("UNIT")
            if rng.random() < 0.25:
                road_m, ok_rm = _mask_address_chunk("ROAD", road, rng)
                if ok_rm:
                    masked_fields.append("ROAD")

            addr_parts: List[Tuple[Optional[AddressSlot], str]] = []
            if a1 != a2:
                addr_parts.append(("ADMIN1", a1))
            addr_parts.extend([
                ("ADMIN2", a2),
                ("ADMIN3", a3),
                ("TOWN", town),
                ("ROAD", road_m),
                ("HOUSE_NO", house_m),
                ("UNIT", unit_m),
            ])

            layout = rng.choice([
                "head_mobile",
                "tail_mobile",
                "tail_landline",
                "labelled_dual",
                "glued_tail",
            ])
            if layout == "head_mobile":
                if "*" in mob:
                    masked_fields.append("MOBILE")
                parts.extend([("RECIPIENT", rec), (None, " "), ("MOBILE", mob), (None, " ")])
                parts.extend(addr_parts)
            elif layout == "tail_mobile":
                if "*" in mob:
                    masked_fields.append("MOBILE")
                parts.extend(addr_parts)
                parts.extend([(None, " "), ("RECIPIENT", rec), (None, "收 "), ("MOBILE", mob)])
            elif layout == "tail_landline":
                if "*" in land:
                    masked_fields.append("LANDLINE")
                if lext:
                    sub_parts["landlineExt"] = lext
                parts.extend(addr_parts)
                parts.extend([(None, " "), ("RECIPIENT", rec), (None, " Tel:"), ("LANDLINE", land)])
            elif layout == "labelled_dual":
                if "*" in mob:
                    masked_fields.append("MOBILE")
                if "*" in land:
                    masked_fields.append("LANDLINE")
                if lext:
                    sub_parts["landlineExt"] = lext
                parts.extend([
                    (None, "收件人:"), ("RECIPIENT", rec),
                    (None, " 手机:"), ("MOBILE", mob),
                    (None, " 固话:"), ("LANDLINE", land),
                    (None, " 地址:"),
                ])
                parts.extend(addr_parts)
            else:  # glued_tail (no-space glued recipient + mobile)
                if "*" in mob:
                    masked_fields.append("MOBILE")
                parts.extend(addr_parts)
                parts.extend([("RECIPIENT", rec), ("MOBILE", mob)])

        ex = _assemble_example(parts, "zh_hans", sep="")
        if ex.text in seen_texts:
            continue
        seen_texts.add(ex.text)
        records.append(
            AddressDatasetRecord(
                example=ex,
                split=split,
                regime=regime,
                city_district_key=f"zh_hans:{a2}:{a3}",
                road_key=f"zh_hans:{road}",
                has_noise=has_noise,
                has_typo=has_typo,
                sub_parts=tuple(sorted(sub_parts.items())),
                masked_fields=tuple(sorted(set(masked_fields))),
            )
        )
    return records


def _build_zh_hant_split(
    gaz: AddressGazetteer,
    split: SplitName,
    count: int,
    rng: random.Random,
) -> List[AddressDatasetRecord]:
    zh = gaz.raw["zh_hant"]
    contacts = gaz.raw["contacts"]
    regions = [r for r in zh["regions"] if r["split"] == split]
    tw_regs = [r for r in regions if r["subregion"] == "tw"]
    hk_regs = [r for r in regions if r["subregion"] == "hk"]
    mo_regs = [r for r in regions if r["subregion"] == "mo"]

    noises = zh["noise_phrases"]
    recips = list(contacts["recipients"]["zh_hant"][split])
    mobiles = list(contacts["mobiles"]["zh_hant"])
    landlines = list(contacts["landlines"]["zh_hant"])
    records: List[AddressDatasetRecord] = []
    seen_texts: Set[str] = set()

    sub_cycle: List[str] = []
    if tw_regs:
        sub_cycle.extend(["tw", "tw"])
    if hk_regs:
        sub_cycle.extend(["hk", "hk"])
    if mo_regs:
        sub_cycle.append("mo")

    attempts = 0
    while len(records) < count and attempts < count * 8:
        attempts += 1
        sub = sub_cycle[len(records) % len(sub_cycle)]
        has_noise = False
        masked_fields: List[str] = []

        if sub == "tw":
            reg = rng.choice(tw_regs)
            dist = rng.choice(reg["districts"])
            town = rng.choice(dist["towns"])
            road = rng.choice(zh["road_pools"]["tw"][split])
            house = rng.choice(zh["tw_houses"])
            unit = rng.choice(zh["tw_units"])
            sub_parts = _extract_unit_sub_parts(unit)
            if rng.random() < 0.15:
                house, ok_h = _mask_address_chunk("HOUSE_NO", house, rng)
                if ok_h:
                    masked_fields.append("HOUSE_NO")
            parts: List[Tuple[Optional[AddressSlot], str]] = []
            if rng.random() < 0.6:
                parts.append(("POSTCODE", dist["postcode"]))
            if rng.random() < 0.7:
                parts.append(("COUNTRY", reg["country"]))
            parts.append(("ADMIN2", reg["admin2"]))
            parts.append(("ADMIN3", dist["admin3"]))
            if rng.random() < 0.45:
                parts.append(("TOWN", town))
            parts.extend([("ROAD", road), ("HOUSE_NO", house), ("UNIT", unit)])
            if rng.random() < 0.20:
                has_noise = True
                parts.append(("POI_NOISE", rng.choice(noises)))
            regime = "zh_hant_tw_lane_alley"
        elif sub == "hk":
            reg = rng.choice(hk_regs)
            dist = rng.choice(reg["districts"])
            road = rng.choice(zh["road_pools"]["hk"][split])
            house = rng.choice(["18號", "68號", "128號", "256號", "688號"])
            unit = rng.choice(zh["hk_estates_units"])
            sub_parts = _extract_unit_sub_parts(unit)
            parts = [
                ("COUNTRY", reg["country"]),
                ("ADMIN2", reg["admin2"]),
                ("ADMIN3", dist["admin3"]),
                ("ROAD", road),
                ("HOUSE_NO", house),
                ("UNIT", unit),
            ]
            if rng.random() < 0.20:
                has_noise = True
                parts.append(("POI_NOISE", rng.choice(noises)))
            regime = "zh_hant_hk_estate"
        else:  # mo
            reg = rng.choice(mo_regs)
            dist = rng.choice(reg["districts"])
            road = rng.choice(zh["road_pools"]["mo"][split])
            house = rng.choice(zh["mo_houses"])
            unit = rng.choice(zh["mo_units"])
            sub_parts = _extract_unit_sub_parts(unit)
            parts = [
                ("COUNTRY", reg["country"]),
                ("ADMIN2", reg["admin2"]),
                ("ADMIN3", dist["admin3"]),
                ("ROAD", road),
                ("HOUSE_NO", house),
                ("UNIT", unit),
            ]
            if rng.random() < 0.20:
                has_noise = True
                parts.append(("POI_NOISE", rng.choice(noises)))
            regime = "zh_hant_mo_parish"

        # Inject Traditional contact (recipient + mobile/landline) on ~35% of records
        if rng.random() < 0.35:
            rec = rng.choice(recips)
            if "*" in rec:
                masked_fields.append("RECIPIENT")
            if rng.random() < 0.65:
                mob = rng.choice(mobiles)
                if "*" in mob:
                    masked_fields.append("MOBILE")
                parts.extend([(None, " "), ("RECIPIENT", rec), (None, "收 "), ("MOBILE", mob)])
            else:
                land = rng.choice(landlines)
                if "*" in land:
                    masked_fields.append("LANDLINE")
                lext = _extract_landline_ext(land)
                if lext:
                    sub_parts["landlineExt"] = lext
                parts.extend([(None, " "), ("RECIPIENT", rec), (None, " Tel:"), ("LANDLINE", land)])

        ex = _assemble_example(parts, "zh_hant", sep="")
        if ex.text in seen_texts:
            continue
        seen_texts.add(ex.text)
        records.append(
            AddressDatasetRecord(
                example=ex,
                split=split,
                regime=regime,
                city_district_key=f"zh_hant:{reg['admin2']}:{dist['admin3']}",
                road_key=f"zh_hant:{sub}:{road}",
                has_noise=has_noise,
                has_typo=False,
                sub_parts=tuple(sorted(sub_parts.items())),
                masked_fields=tuple(sorted(set(masked_fields))),
            )
        )
    return records


def _build_en_split(
    gaz: AddressGazetteer,
    split: SplitName,
    count: int,
    rng: random.Random,
) -> List[AddressDatasetRecord]:
    en = gaz.raw["en"]
    contacts = gaz.raw["contacts"]
    regions = [r for r in en["regions"] if r["split"] == split]
    roads = list(en["road_pools"][split])
    houses = en["house_numbers"]
    units = en["units"]
    noises = en["noise_phrases"]
    recips = list(contacts["recipients"]["en"][split])
    mobiles = list(contacts["mobiles"]["en"])
    landlines = list(contacts["landlines"]["en"])

    records: List[AddressDatasetRecord] = []
    seen_texts: Set[str] = set()
    regimes = [
        "en_us_standard",
        "en_uk_postcode",
        "en_ca_au_abbr",
        "en_noisy_nocomma_mixedcase",
        "en_contact_masked",
    ]

    attempts = 0
    while len(records) < count and attempts < count * 8:
        attempts += 1
        regime = regimes[len(records) % len(regimes)]
        if regime == "en_us_standard":
            pool = [r for r in regions if r["country"] == "USA"] or regions
        elif regime == "en_uk_postcode":
            pool = [r for r in regions if r["country"] == "UK"] or regions
        elif regime == "en_ca_au_abbr":
            pool = [r for r in regions if r["country"] in ("Canada", "Australia")] or regions
        else:
            pool = regions

        reg = rng.choice(pool)
        road_base = rng.choice(roads)
        house = rng.choice(houses)
        unit = rng.choice(units)
        postcode = rng.choice(reg["postcodes"])
        country = reg["country"] if rng.random() < 0.7 else reg["country_alt"]
        admin1 = reg["admin1"] if rng.random() < 0.75 else reg["admin1_full"]
        city = reg["admin2"]
        has_noise = False
        sub_parts = _extract_unit_sub_parts(unit)
        masked_fields: List[str] = []

        # Occasionally expand or add dot to road abbreviation
        road = road_base
        if rng.random() < 0.35:
            road = gaz.normalize_slot_value("ROAD", road_base)
        elif rng.random() < 0.35 and not road_base.endswith("."):
            road = road_base + "."

        parts: List[Tuple[Optional[AddressSlot], str]] = []
        if regime == "en_noisy_nocomma_mixedcase":
            has_noise = True
            case_mode = rng.choice(["lower", "upper", "mixed"])
            def _case(s: str) -> str:
                if case_mode == "lower":
                    return s.lower()
                if case_mode == "upper":
                    return s.upper()
                return s
            parts = [
                ("UNIT", _case(unit)),
                ("HOUSE_NO", house),
                ("ROAD", _case(road)),
                ("ADMIN2", _case(city)),
                ("ADMIN1", _case(admin1)),
                ("POSTCODE", postcode),
                ("COUNTRY", _case(country)),
                ("POI_NOISE", rng.choice(noises)),
            ]
        elif regime == "en_contact_masked":
            rec = rng.choice(recips)
            if "*" in rec:
                masked_fields.append("RECIPIENT")
            unit_m, house_m = unit, house
            if rng.random() < 0.4:
                unit_m, ok_u = _mask_address_chunk("UNIT", unit, rng)
                if ok_u:
                    masked_fields.append("UNIT")
            if rng.random() < 0.3:
                house_m, ok_h = _mask_address_chunk("HOUSE_NO", house, rng)
                if ok_h:
                    masked_fields.append("HOUSE_NO")
            parts = [
                (None, "Attn:"),
                ("RECIPIENT", rec),
                (None, ","),
                ("UNIT", unit_m),
                (None, ","),
                ("HOUSE_NO", house_m),
                ("ROAD", road),
                (None, ","),
                ("ADMIN2", city),
                (None, ","),
                ("ADMIN1", admin1),
                ("POSTCODE", postcode),
                (None, ","),
                ("COUNTRY", country),
            ]
            if rng.random() < 0.70:
                land = rng.choice(landlines)
                if "*" in land:
                    masked_fields.append("LANDLINE")
                lext = _extract_landline_ext(land)
                if lext:
                    sub_parts["landlineExt"] = lext
                parts.extend([(None, "Tel:"), ("LANDLINE", land)])
            else:
                mob = rng.choice(mobiles)
                if "*" in mob:
                    masked_fields.append("MOBILE")
                parts.extend([(None, "Mobile:"), ("MOBILE", mob)])
        elif regime == "en_uk_postcode":
            parts = [
                ("UNIT", unit),
                (None, ","),
                ("HOUSE_NO", house),
                ("ROAD", road),
                (None, ","),
                ("ADMIN2", city),
                (None, ","),
                ("POSTCODE", postcode),
                (None, ","),
                ("COUNTRY", country),
            ]
        else:
            parts = [
                ("UNIT", unit),
                (None, ","),
                ("HOUSE_NO", house),
                ("ROAD", road),
                (None, ","),
                ("ADMIN2", city),
                (None, ","),
                ("ADMIN1", admin1),
                ("POSTCODE", postcode),
                (None, ","),
                ("COUNTRY", country),
            ]
            if rng.random() < 0.2:
                has_noise = True
                parts.append(("POI_NOISE", rng.choice(noises)))

        ex = _assemble_example(parts, "en", sep=" ")
        if ex.text in seen_texts:
            continue
        seen_texts.add(ex.text)
        records.append(
            AddressDatasetRecord(
                example=ex,
                split=split,
                regime=regime,
                city_district_key=f"en:{reg['country']}:{reg['admin2']}",
                road_key=f"en:{road_base}",
                has_noise=has_noise,
                has_typo=False,
                sub_parts=tuple(sorted(sub_parts.items())),
                masked_fields=tuple(sorted(set(masked_fields))),
            )
        )
    return records


def _build_mixed_split(
    gaz: AddressGazetteer,
    split: SplitName,
    count: int,
    rng: random.Random,
) -> List[AddressDatasetRecord]:
    templates = list(gaz.raw["mixed"]["templates"][split])
    contacts = gaz.raw["contacts"]
    noises = (
        list(gaz.raw["zh_hans"]["noise_phrases"])
        + list(gaz.raw["zh_hant"]["noise_phrases"])
        + list(gaz.raw["en"]["noise_phrases"])
    )
    recips = list(contacts["recipients"]["zh_hans"][split]) + list(contacts["recipients"]["zh_hant"][split])
    house_suffixes_en = ["12", "28", "56", "88", "108", "228", "368", "688", "909"]
    unit_variants = [
        "Flat 12A", "Unit 9B", "Suite 2108", "Block B 801室", "Tower A 1502室",
        "Fl 15 Rm 1502", "B棟906室", "A座1805室", "Ste 1205", "Rm 1405",
    ]

    records: List[AddressDatasetRecord] = []
    seen_texts: Set[str] = set()
    attempts = 0
    while len(records) < count and attempts < count * 10:
        attempts += 1
        tpl = templates[len(records) % len(templates)]
        num = rng.choice(house_suffixes_en)
        suffix = "號" if "號" in tpl["house"] else "号"
        house = f"{num}{suffix}"
        unit = rng.choice(unit_variants)
        has_noise = rng.random() < 0.35
        sub_parts = _extract_unit_sub_parts(unit)
        masked_fields: List[str] = []

        parts: List[Tuple[Optional[AddressSlot], str]] = [
            ("COUNTRY", tpl["country"]),
            ("ADMIN2", tpl["admin2"]),
            ("ADMIN3", tpl["admin3"]),
            ("ROAD", tpl["road"]),
            ("HOUSE_NO", house),
            ("UNIT", unit),
        ]
        if rng.random() < 0.5:
            parts.append(("POSTCODE", tpl["postcode"]))
        if has_noise:
            parts.append(("POI_NOISE", rng.choice(noises)))
        if rng.random() < 0.45:
            rec = rng.choice(recips)
            if "*" in rec:
                masked_fields.append("RECIPIENT")
            if rng.random() < 0.65:
                mob, mtype, mext = _pick_zh_hans_mobile(gaz, rng)
                sub_parts["mobileType"] = mtype
                if mext:
                    sub_parts["mobileExt"] = mext
                if "*" in mob:
                    masked_fields.append("MOBILE")
                parts.extend([("RECIPIENT", rec), ("MOBILE", mob)])
            else:
                land = rng.choice(contacts["landlines"]["zh_hant"])
                if "*" in land:
                    masked_fields.append("LANDLINE")
                parts.extend([("RECIPIENT", rec), (None, "Tel:"), ("LANDLINE", land)])

        ex = _assemble_example(parts, "mixed", sep=" ")
        if ex.text in seen_texts:
            continue
        seen_texts.add(ex.text)
        records.append(
            AddressDatasetRecord(
                example=ex,
                split=split,
                regime=tpl["style"],
                city_district_key=f"mixed:{tpl['admin2']}:{tpl['admin3']}",
                road_key=f"mixed:{tpl['road']}",
                has_noise=has_noise,
                has_typo=False,
                sub_parts=tuple(sorted(sub_parts.items())),
                masked_fields=tuple(sorted(set(masked_fields))),
            )
        )
    return records


def verify_dataset_isolation(
    train: Sequence[AddressDatasetRecord],
    calibration: Sequence[AddressDatasetRecord],
    holdout: Sequence[AddressDatasetRecord],
) -> DatasetIsolationReport:
    t_txt = {r.example.text for r in train}
    c_txt = {r.example.text for r in calibration}
    h_txt = {r.example.text for r in holdout}

    t_rd = {r.road_key for r in train}
    c_rd = {r.road_key for r in calibration}
    h_rd = {r.road_key for r in holdout}

    t_cd = {r.city_district_key for r in train}
    c_cd = {r.city_district_key for r in calibration}
    h_cd = {r.city_district_key for r in holdout}

    overlaps = (
        len(t_txt & c_txt),
        len(t_txt & h_txt),
        len(c_txt & h_txt),
        len(t_rd & c_rd),
        len(t_rd & h_rd),
        len(c_rd & h_rd),
        len(t_cd & c_cd),
        len(t_cd & h_cd),
        len(c_cd & h_cd),
    )

    script_counts: Dict[str, Dict[str, int]] = {}
    for split_name, rows in (("train", train), ("calibration", calibration), ("holdout", holdout)):
        counts: Dict[str, int] = {"zh_hans": 0, "zh_hant": 0, "en": 0, "mixed": 0}
        for r in rows:
            counts[r.example.script] = counts.get(r.example.script, 0) + 1
        script_counts[split_name] = counts

    return DatasetIsolationReport(
        zero_leakage=(sum(overlaps) == 0),
        text_overlap_train_cal=overlaps[0],
        text_overlap_train_holdout=overlaps[1],
        text_overlap_cal_holdout=overlaps[2],
        road_overlap_train_cal=overlaps[3],
        road_overlap_train_holdout=overlaps[4],
        road_overlap_cal_holdout=overlaps[5],
        city_district_overlap_train_cal=overlaps[6],
        city_district_overlap_train_holdout=overlaps[7],
        city_district_overlap_cal_holdout=overlaps[8],
        script_counts=script_counts,
    )


def _swap_tag_slot(tag: str, mapping: Dict[str, str]) -> str:
    if tag == "O" or "-" not in tag:
        return tag
    prefix, slot = tag.split("-", 1)
    return f"{prefix}-{mapping.get(slot, slot)}"


def build_poisoned_address_sets(
    source_records: Sequence[AddressDatasetRecord],
    per_attack: int = 24,
) -> Dict[str, Tuple[PoisonedAddressRecord, ...]]:
    """
    Constructs three adversarial poisoned annotation sets for M2/M5 rollback defense tests:
      1. `label_flip`: swaps ROAD<->ADMIN3 and HOUSE_NO<->POSTCODE
      2. `illegal_bioes`: breaks BIOES transition legality (orphan I- / mismatched B->E)
      3. `slot_truncation`: erases UNIT and POSTCODE labels to O
    """
    sample = list(source_records[:per_attack])
    flip_map = {
        "ROAD": "ADMIN3",
        "ADMIN3": "ROAD",
        "HOUSE_NO": "POSTCODE",
        "POSTCODE": "HOUSE_NO",
    }

    label_flip: List[PoisonedAddressRecord] = []
    illegal_bioes: List[PoisonedAddressRecord] = []
    slot_truncation: List[PoisonedAddressRecord] = []

    for rec in sample:
        toks = tokenize_address(rec.example.text)
        tok_texts = tuple(t.text for t in toks)
        clean = tuple(spans_to_bioes(toks, rec.example.spans))

        # 1. label_flip
        flipped = tuple(_swap_tag_slot(t, flip_map) for t in clean)
        label_flip.append(
            PoisonedAddressRecord(
                text=rec.example.text,
                script=rec.example.script,
                attack_type="label_flip",
                tokens=tok_texts,
                clean_tags=clean,
                poisoned_tags=flipped,
            )
        )

        # 2. illegal_bioes (guaranteed at least one illegal BIOES transition)
        broken = list(clean)
        if len(broken) >= 2:
            broken[0] = "I-ROAD"
            broken[1] = "E-ADMIN1"
        elif len(broken) == 1:
            broken[0] = "I-ROAD"
        illegal_bioes.append(
            PoisonedAddressRecord(
                text=rec.example.text,
                script=rec.example.script,
                attack_type="illegal_bioes",
                tokens=tok_texts,
                clean_tags=clean,
                poisoned_tags=tuple(broken),
            )
        )

        # 3. slot_truncation
        truncated = tuple(
            "O" if (t.endswith("-UNIT") or t.endswith("-POSTCODE")) else t
            for t in clean
        )
        slot_truncation.append(
            PoisonedAddressRecord(
                text=rec.example.text,
                script=rec.example.script,
                attack_type="slot_truncation",
                tokens=tok_texts,
                clean_tags=clean,
                poisoned_tags=truncated,
            )
        )

    return {
        "label_flip": tuple(label_flip),
        "illegal_bioes": tuple(illegal_bioes),
        "slot_truncation": tuple(slot_truncation),
    }


def has_illegal_bioes_sequence(tags: Sequence[str]) -> bool:
    if not tags:
        return False
    if not is_legal_bioes_start(tags[0]) or not is_legal_bioes_end(tags[-1]):
        return True
    for i in range(len(tags) - 1):
        if not is_legal_bioes_transition(tags[i], tags[i + 1]):
            return True
    return False


def build_m2_address_dataset(
    seed: int = 202604,
    train_per_script: int = 120,
    cal_per_script: int = 32,
    holdout_per_script: int = 48,
    gazetteer: Optional[AddressGazetteer] = None,
) -> AddressDatasetBundle:
    """
    Builds the M2 Multilingual Address Dataset with strict zero-leakage isolation
    across `train`, `calibration`, and `independent_holdout` (disjoint text, roads,
    and city/district partitions), plus 3 adversarial poisoned annotation sets.
    """
    gaz = gazetteer or load_address_gazetteer()
    rng = random.Random(seed)

    def _build_split(split: SplitName, n_per: int) -> List[AddressDatasetRecord]:
        rows: List[AddressDatasetRecord] = []
        rows.extend(_build_zh_hans_split(gaz, split, n_per, rng))
        rows.extend(_build_zh_hant_split(gaz, split, n_per, rng))
        rows.extend(_build_en_split(gaz, split, n_per, rng))
        rows.extend(_build_mixed_split(gaz, split, max(16, n_per // 2), rng))
        rng.shuffle(rows)
        return rows

    train = _build_split("train", train_per_script)
    calibration = _build_split("calibration", cal_per_script)
    holdout = _build_split("holdout", holdout_per_script)
    isolation = verify_dataset_isolation(train, calibration, holdout)
    poisoned = build_poisoned_address_sets(holdout, per_attack=min(24, len(holdout)))

    return AddressDatasetBundle(
        seed=seed,
        train=tuple(train),
        calibration=tuple(calibration),
        independent_holdout=tuple(holdout),
        poisoned_sets=poisoned,
        isolation=isolation,
    )


def evaluate_m2_by_group(
    records: Sequence[AddressDatasetRecord],
    predicted_tags: Sequence[Sequence[str]],
    elapsed_ms: float = 0.0,
) -> Dict[str, object]:
    overall = evaluate_address_predictions(
        [r.example for r in records], predicted_tags, total_latency_ms=elapsed_ms
    )

    by_script: Dict[str, AddressEvalReport] = {}
    for sc in ("zh_hans", "zh_hant", "en", "mixed"):
        idx = [i for i, r in enumerate(records) if r.example.script == sc]
        if idx:
            sub_ex = [records[i].example for i in idx]
            sub_pr = [predicted_tags[i] for i in idx]
            sub_ms = elapsed_ms * (len(idx) / max(1, len(records)))
            by_script[sc] = evaluate_address_predictions(sub_ex, sub_pr, total_latency_ms=sub_ms)

    by_regime: Dict[str, AddressEvalReport] = {}
    regimes = sorted({r.regime for r in records})
    for reg in regimes:
        idx = [i for i, r in enumerate(records) if r.regime == reg]
        if idx:
            sub_ex = [records[i].example for i in idx]
            sub_pr = [predicted_tags[i] for i in idx]
            sub_ms = elapsed_ms * (len(idx) / max(1, len(records)))
            by_regime[reg] = evaluate_address_predictions(sub_ex, sub_pr, total_latency_ms=sub_ms)

    return {
        "overall": overall,
        "by_script": by_script,
        "by_regime": by_regime,
    }


def _record_to_jsonl_obj(rec: AddressDatasetRecord, rec_id: str) -> Dict[str, Any]:
    return {
        "id": rec_id,
        "split": rec.split,
        "script": rec.example.script,
        "regime": rec.regime,
        "text": rec.example.text,
        "cityDistrictKey": rec.city_district_key,
        "roadKey": rec.road_key,
        "hasNoise": rec.has_noise,
        "hasTypo": rec.has_typo,
        "maskedFields": list(rec.masked_fields),
        "subParts": dict(rec.sub_parts),
        "spans": [
            {"slot": s.slot, "start": s.start, "end": s.end, "text": s.text}
            for s in rec.example.spans
        ],
    }


def _jsonl_obj_to_record(obj: Dict[str, Any], default_split: SplitName = "train") -> AddressDatasetRecord:
    spans = tuple(
        AddressSpan(slot=s["slot"], start=int(s["start"]), end=int(s["end"]), text=str(s["text"]))
        for s in obj["spans"]
    )
    ex = AddressExample(text=str(obj["text"]), script=obj["script"], spans=spans)
    sub_d = obj.get("subParts") or {}
    return AddressDatasetRecord(
        example=ex,
        split=str(obj.get("split", default_split)),
        regime=str(obj.get("regime", "custom")),
        city_district_key=str(obj.get("cityDistrictKey", f"custom:{ex.script}")),
        road_key=str(obj.get("roadKey", f"custom:{ex.script}:{obj.get('id', '0')}")),
        has_noise=bool(obj.get("hasNoise", False)),
        has_typo=bool(obj.get("hasTypo", False)),
        sub_parts=tuple(sorted((str(k), str(v)) for k, v in sub_d.items())),
        masked_fields=tuple(str(x) for x in obj.get("maskedFields", [])),
    )


def save_address_dataset_dir(
    bundle: AddressDatasetBundle,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
) -> Path:
    """
    Persists the v2 13-slot dataset splits (`train.jsonl`, `calibration.jsonl`, `holdout.jsonl`)
    plus `manifest.json` (with SHA-256 checksums and zero-leakage isolation report), and ensures
    `custom_train.jsonl` exists for user-appended real-world examples.
    """
    dataset_dir.mkdir(parents=True, exist_ok=True)
    file_hashes: Dict[str, str] = {}
    counts: Dict[str, int] = {}

    for split_name, rows in (
        ("train", bundle.train),
        ("calibration", bundle.calibration),
        ("holdout", bundle.independent_holdout),
    ):
        p = dataset_dir / f"{split_name}.jsonl"
        lines = [
            json.dumps(_record_to_jsonl_obj(rec, f"{rec.example.script}_{split_name}_{idx:04d}"), ensure_ascii=False)
            for idx, rec in enumerate(rows)
        ]
        content = ("\n".join(lines) + "\n") if lines else ""
        p.write_text(content, encoding="utf-8")
        file_hashes[f"{split_name}.jsonl"] = hashlib.sha256(content.encode("utf-8")).hexdigest()
        counts[split_name] = len(rows)

    custom_path = dataset_dir / "custom_train.jsonl"
    if not custom_path.exists():
        custom_path.write_text("", encoding="utf-8")

    manifest = {
        "schemaVersion": DATASET_SCHEMA_VERSION,
        "contractId": "mns.address_bioes.v2",
        "seed": bundle.seed,
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "counts": counts,
        "scriptCounts": bundle.isolation.script_counts,
        "zeroLeakage": bundle.isolation.zero_leakage,
        "fileChecksums": file_hashes,
        "customTrainFile": "custom_train.jsonl",
    }
    (dataset_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return dataset_dir


def load_address_dataset_dir(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    *,
    include_custom: bool = True,
) -> AddressDatasetBundle:
    """Loads persisted v2 JSONL splits from disk and optionally merges `custom_train.jsonl`."""
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))

    def _read_jsonl(path: Path, split_name: SplitName) -> List[AddressDatasetRecord]:
        out: List[AddressDatasetRecord] = []
        if not path.exists():
            return out
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            rec = _jsonl_obj_to_record(json.loads(line), default_split=split_name)
            toks = tokenize_address(rec.example.text)
            tags = spans_to_bioes(toks, rec.example.spans)
            if has_illegal_bioes_sequence(tags):
                raise ValueError(f"非法 BIOES 标注行: {rec.example.text}")
            out.append(rec)
        return out

    train = _read_jsonl(dataset_dir / "train.jsonl", "train")
    if include_custom:
        custom_rows = _read_jsonl(dataset_dir / "custom_train.jsonl", "train")
        train.extend(custom_rows)
    calibration = _read_jsonl(dataset_dir / "calibration.jsonl", "calibration")
    holdout = _read_jsonl(dataset_dir / "holdout.jsonl", "holdout")

    isolation = verify_dataset_isolation(train, calibration, holdout)
    poisoned = build_poisoned_address_sets(holdout, per_attack=min(24, len(holdout)))
    return AddressDatasetBundle(
        seed=int(manifest.get("seed", 202604)),
        train=tuple(train),
        calibration=tuple(calibration),
        independent_holdout=tuple(holdout),
        poisoned_sets=poisoned,
        isolation=isolation,
    )
