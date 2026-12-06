from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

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


@dataclass(frozen=True)
class AddressDatasetRecord:
    example: AddressExample
    split: SplitName
    regime: str
    city_district_key: str
    road_key: str
    has_noise: bool
    has_typo: bool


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


def _build_zh_hans_split(
    gaz: AddressGazetteer,
    split: SplitName,
    count: int,
    rng: random.Random,
) -> List[AddressDatasetRecord]:
    zh = gaz.raw["zh_hans"]
    regions = [r for r in zh["regions"] if r["split"] == split]
    roads = list(zh["road_pools"][split])
    houses = zh["house_numbers"]
    units = zh["units"]
    noises = zh["noise_phrases"]
    typo_pairs = zh["typo_replacements"]

    records: List[AddressDatasetRecord] = []
    seen_texts: Set[str] = set()
    regimes = [
        "zh_hans_standard",
        "zh_hans_abbr_missing_admin",
        "zh_hans_nospace_long",
        "zh_hans_typo",
    ]

    attempts = 0
    while len(records) < count and attempts < count * 8:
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
        else:  # zh_hans_typo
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
    regions = [r for r in zh["regions"] if r["split"] == split]
    tw_regs = [r for r in regions if r["subregion"] == "tw"]
    hk_regs = [r for r in regions if r["subregion"] == "hk"]
    mo_regs = [r for r in regions if r["subregion"] == "mo"]

    noises = zh["noise_phrases"]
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

        if sub == "tw":
            reg = rng.choice(tw_regs)
            dist = rng.choice(reg["districts"])
            town = rng.choice(dist["towns"])
            road = rng.choice(zh["road_pools"]["tw"][split])
            house = rng.choice(zh["tw_houses"])
            unit = rng.choice(zh["tw_units"])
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
            if rng.random() < 0.25:
                has_noise = True
                parts.append(("POI_NOISE", rng.choice(noises)))
            regime = "zh_hant_tw_lane_alley"
        elif sub == "hk":
            reg = rng.choice(hk_regs)
            dist = rng.choice(reg["districts"])
            road = rng.choice(zh["road_pools"]["hk"][split])
            house = rng.choice(["18號", "68號", "128號", "256號", "688號"])
            unit = rng.choice(zh["hk_estates_units"])
            parts = [
                ("COUNTRY", reg["country"]),
                ("ADMIN2", reg["admin2"]),
                ("ADMIN3", dist["admin3"]),
                ("ROAD", road),
                ("HOUSE_NO", house),
                ("UNIT", unit),
            ]
            if rng.random() < 0.25:
                has_noise = True
                parts.append(("POI_NOISE", rng.choice(noises)))
            regime = "zh_hant_hk_estate"
        else:  # mo
            reg = rng.choice(mo_regs)
            dist = rng.choice(reg["districts"])
            road = rng.choice(zh["road_pools"]["mo"][split])
            house = rng.choice(zh["mo_houses"])
            unit = rng.choice(zh["mo_units"])
            parts = [
                ("COUNTRY", reg["country"]),
                ("ADMIN2", reg["admin2"]),
                ("ADMIN3", dist["admin3"]),
                ("ROAD", road),
                ("HOUSE_NO", house),
                ("UNIT", unit),
            ]
            if rng.random() < 0.25:
                has_noise = True
                parts.append(("POI_NOISE", rng.choice(noises)))
            regime = "zh_hant_mo_parish"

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
    regions = [r for r in en["regions"] if r["split"] == split]
    roads = list(en["road_pools"][split])
    houses = en["house_numbers"]
    units = en["units"]
    noises = en["noise_phrases"]

    records: List[AddressDatasetRecord] = []
    seen_texts: Set[str] = set()
    regimes = [
        "en_us_standard",
        "en_uk_postcode",
        "en_ca_au_abbr",
        "en_noisy_nocomma_mixedcase",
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

        # Occasionally expand or add dot to road abbreviation
        road = road_base
        if rng.random() < 0.35:
            road = gaz.normalize_slot_value("ROAD", road_base)
        elif rng.random() < 0.35 and not road_base.endswith("."):
            road = road_base + "."

        parts: List[Tuple[Optional[AddressSlot], str]] = []
        if regime == "en_noisy_nocomma_mixedcase":
            # Missing commas + mixed/upper/lower case + noise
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
    noises = (
        list(gaz.raw["zh_hans"]["noise_phrases"])
        + list(gaz.raw["zh_hant"]["noise_phrases"])
        + list(gaz.raw["en"]["noise_phrases"])
    )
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
        has_noise = rng.random() < 0.45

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
