from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import shutil
import statistics
import subprocess
import tempfile
import time
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .address_bundle import load_address_bundle
from .address_cot import AddressCotResult
from .address_dataset import DEFAULT_DATASET_DIR, has_illegal_bioes_sequence
from .address_schema import (
    ADDRESS_SLOTS,
    AddressSpan,
    bioes_to_spans,
    spans_to_bioes,
    tokenize_address,
)
from .address_server import DEFAULT_BUNDLE_PATH
from .ed25519_auth import Ed25519KeyPair

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCES_DIR = REPO_ROOT / "data" / "eval" / "sources"
EVAL_DIR = REPO_ROOT / "data" / "eval"
DEFAULT_BENCH_PATH = EVAL_DIR / "cn_all_regions_bench.jsonl"
DEFAULT_SPLIT_PATH = EVAL_DIR / "cn_district_split.json"
DEFAULT_REPORTS_DIR = REPO_ROOT / "reports" / "cn_all_regions"

MUNICIPALITIES = frozenset({"北京市", "天津市", "上海市", "重庆市"})
DIRECT_TOWN_CITIES = frozenset({"中山市", "东莞市", "儋州市", "嘉峪关市"})
PROV_COUNTY_HOLDERS = frozenset({"省直辖县级行政区划", "自治区直辖县级行政区划"})

PROVINCE_ABBR: Dict[str, str] = {
    "北京市": "京", "天津市": "津", "河北省": "冀", "山西省": "晋",
    "内蒙古自治区": "蒙", "辽宁省": "辽", "吉林省": "吉", "黑龙江省": "黑",
    "上海市": "沪", "江苏省": "苏", "浙江省": "浙", "安徽省": "皖",
    "福建省": "闽", "江西省": "赣", "山东省": "鲁", "河南省": "豫",
    "湖北省": "鄂", "湖南省": "湘", "广东省": "粤", "广西壮族自治区": "桂",
    "海南省": "琼", "重庆市": "渝", "四川省": "川", "贵州省": "贵",
    "云南省": "云", "西藏自治区": "藏", "陕西省": "陕", "甘肃省": "甘",
    "青海省": "青", "宁夏回族自治区": "宁", "新疆维吾尔自治区": "新",
    "台湾省": "台", "香港特别行政区": "港", "澳门特别行政区": "澳",
}

PROVINCE_SHORT: Dict[str, str] = {
    "北京市": "北京", "天津市": "天津", "河北省": "河北", "山西省": "山西",
    "内蒙古自治区": "内蒙古", "辽宁省": "辽宁", "吉林省": "吉林", "黑龙江省": "黑龙江",
    "上海市": "上海", "江苏省": "江苏", "浙江省": "浙江", "安徽省": "安徽",
    "福建省": "福建", "江西省": "江西", "山东省": "山东", "河南省": "河南",
    "湖北省": "湖北", "湖南省": "湖南", "广东省": "广东", "广西壮族自治区": "广西",
    "海南省": "海南", "重庆市": "重庆", "四川省": "四川", "贵州省": "贵州",
    "云南省": "云南", "西藏自治区": "西藏", "陕西省": "陕西", "甘肃省": "甘肃",
    "青海省": "青海", "宁夏回族自治区": "宁夏", "新疆维吾尔自治区": "新疆",
    "台湾省": "台湾", "香港特别行政区": "香港", "澳门特别行政区": "澳门",
}

# Zero-leakage evaluation-only lexical pools (strictly disjoint from data/address_dataset/)
EVAL_ROADS: Tuple[str, ...] = (
    "星河东路", "锦绣南街", "启明大道", "青云北路", "望江中路", "明德西街",
    "博爱大道", "翠竹东街", "永安北路", "兴业南路", "银杏西路", "海棠大街",
    "清风东路", "桂花南街", "玉兰北街", "瑞雪大道", "松涛西路", "枫林中路",
    "丹霞东街", "紫荆南路", "梧桐北路", "白桦大道", "云杉西街", "金桂中街",
    "碧水东路", "朝阳北街", "晨曦南路", "星海西街", "凤鸣大道", "鹤翔北路",
)
EVAL_HOUSE_NOS: Tuple[str, ...] = (
    "17号", "34号", "52号", "63号", "85号", "94号", "112号", "127号",
    "146号", "163号", "185号", "219号", "248号", "275号", "306号", "358号",
)
EVAL_UNITS: Tuple[str, ...] = (
    "2栋402室", "5栋1103室", "8栋601室", "3幢2单元502室", "6栋1单元904室",
    "A座1405室", "B座708室", "9号楼301室", "11栋203室", "4幢802室",
)
EVAL_RECIPIENTS: Tuple[str, ...] = (
    "韩明远", "邓秋实", "曹景行", "彭思齐", "曾书瑶", "肖泽宇",
    "田嘉禾", "董文博", "袁清欢", "潘子墨", "于静姝", "蒋承志",
    "蔡云舒", "余浩然", "杜若兰", "叶知秋", "程墨白", "苏晚晴",
    "魏长安", "吕沐风", "丁一诺", "任疏影", "沈星移", "姚景明",
)
EVAL_MASKED_RECIPIENTS: Tuple[str, ...] = (
    "韩*远", "邓*实", "曹*行", "彭*齐", "曾*瑶", "肖*宇",
    "田*禾", "董*博", "袁*欢", "潘*墨", "于*姝", "蒋*志",
)
EVAL_MARKETS: Tuple[str, ...] = (
    "丰盛果蔬批发市场", "宏达水产批发市场", "兴隆农贸市场", "安泰建材市场",
    "瑞丰综合市场", "顺达蔬菜批发市场", "金源商贸城", "汇通汽配城",
)
EVAL_DEV_ZONES: Tuple[str, ...] = (
    "星光经济开发区", "云谷高新区", "智汇产业园区", "滨海经开区",
    "科创工业园区", "绿洲物流园",
)
EVAL_VILLAGES: Tuple[str, ...] = (
    "青山村", "白石村", "红星村", "幸福村", "长寿村", "朝阳村",
    "大河村", "柳林村", "梅花村", "竹溪村",
)
EVAL_REMARKS: Tuple[str, ...] = (
    "（放驿站）", "（请放门卫）", "【周末派送】", "（到前联系）",
)

# HK / MO / TW dedicated zero-leakage evaluation entries (B8_HK_MO_TW)
HK_MO_TW_RECORDS: Tuple[Dict[str, Any], ...] = (
    {
        "province": "香港特别行政区", "adcode": "810000", "level": "ADMIN1",
        "text": "香港特別行政區九龍觀塘區開源道62號駱駝漆大廈2期8樓B室",
        "spans": [
            {"slot": "ADMIN1", "text": "香港特別行政區"},
            {"slot": "ADMIN2", "text": "九龍"},
            {"slot": "ADMIN3", "text": "觀塘區"},
            {"slot": "ROAD", "text": "開源道"},
            {"slot": "HOUSE_NO", "text": "62號"},
            {"slot": "UNIT", "text": "駱駝漆大廈2期8樓B室"},
        ],
    },
    {
        "province": "香港特别行政区", "adcode": "810000", "level": "ADMIN1",
        "text": "香港新界屯門區杯渡路85號錦暉花園3座15樓D室 蔡先生收 +852 6*** 4321",
        "spans": [
            {"slot": "ADMIN1", "text": "香港"},
            {"slot": "ADMIN2", "text": "新界"},
            {"slot": "ADMIN3", "text": "屯門區"},
            {"slot": "ROAD", "text": "杯渡路"},
            {"slot": "HOUSE_NO", "text": "85號"},
            {"slot": "UNIT", "text": "錦暉花園3座15樓D室"},
            {"slot": "RECIPIENT", "text": "蔡先生收"},
            {"slot": "MOBILE", "text": "+852 6*** 4321"},
        ],
    },
    {
        "province": "香港特别行政区", "adcode": "810000", "level": "ADMIN1",
        "text": "香港島灣仔區軒尼詩道288號英皇集團中心12樓A室",
        "spans": [
            {"slot": "ADMIN2", "text": "香港島"},
            {"slot": "ADMIN3", "text": "灣仔區"},
            {"slot": "ROAD", "text": "軒尼詩道"},
            {"slot": "HOUSE_NO", "text": "288號"},
            {"slot": "UNIT", "text": "英皇集團中心12樓A室"},
        ],
    },
    {
        "province": "澳门特别行政区", "adcode": "820000", "level": "ADMIN1",
        "text": "澳門特別行政區花地瑪堂區慕拉士大馬路185號5樓C室",
        "spans": [
            {"slot": "ADMIN1", "text": "澳門特別行政區"},
            {"slot": "TOWN", "text": "花地瑪堂區"},
            {"slot": "ROAD", "text": "慕拉士大馬路"},
            {"slot": "HOUSE_NO", "text": "185號"},
            {"slot": "UNIT", "text": "5樓C室"},
        ],
    },
    {
        "province": "澳门特别行政区", "adcode": "820000", "level": "ADMIN1",
        "text": "澳門氹仔嘉模堂區孫逸仙博士大馬路422號7樓A室 +853 6621 8899",
        "spans": [
            {"slot": "ADMIN1", "text": "澳門"},
            {"slot": "ADMIN2", "text": "氹仔"},
            {"slot": "TOWN", "text": "嘉模堂區"},
            {"slot": "ROAD", "text": "孫逸仙博士大馬路"},
            {"slot": "HOUSE_NO", "text": "422號"},
            {"slot": "UNIT", "text": "7樓A室"},
            {"slot": "MOBILE", "text": "+853 6621 8899"},
        ],
    },
    {
        "province": "台湾省", "adcode": "710000", "level": "ADMIN1",
        "text": "台灣省台中市西屯區市政北七路98號14樓之2 407",
        "spans": [
            {"slot": "ADMIN1", "text": "台灣省"},
            {"slot": "ADMIN2", "text": "台中市"},
            {"slot": "ADMIN3", "text": "西屯區"},
            {"slot": "ROAD", "text": "市政北七路"},
            {"slot": "HOUSE_NO", "text": "98號"},
            {"slot": "UNIT", "text": "14樓之2"},
            {"slot": "POSTCODE", "text": "407"},
        ],
    },
    {
        "province": "台湾省", "adcode": "710000", "level": "ADMIN1",
        "text": "台灣高雄市左營區博愛二路366號9樓 813 0928-456-789",
        "spans": [
            {"slot": "ADMIN1", "text": "台灣"},
            {"slot": "ADMIN2", "text": "高雄市"},
            {"slot": "ADMIN3", "text": "左營區"},
            {"slot": "ROAD", "text": "博愛二路"},
            {"slot": "HOUSE_NO", "text": "366號"},
            {"slot": "UNIT", "text": "9樓"},
            {"slot": "POSTCODE", "text": "813"},
            {"slot": "MOBILE", "text": "0928-456-789"},
        ],
    },
    {
        "province": "台湾省", "adcode": "710000", "level": "ADMIN1",
        "text": "台灣省新北市板橋區文化路一段188巷15號4樓 220",
        "spans": [
            {"slot": "ADMIN1", "text": "台灣省"},
            {"slot": "ADMIN2", "text": "新北市"},
            {"slot": "ADMIN3", "text": "板橋區"},
            {"slot": "ROAD", "text": "文化路一段"},
            {"slot": "HOUSE_NO", "text": "188巷15號"},
            {"slot": "UNIT", "text": "4樓"},
            {"slot": "POSTCODE", "text": "220"},
        ],
    },
)


def _load_training_vocab() -> Tuple[Set[str], Set[str], Set[str]]:
    roads: Set[str] = set()
    recips: Set[str] = set()
    pois: Set[str] = set()
    for fn in ("train.jsonl", "custom_train.jsonl", "calibration.jsonl"):
        p = DEFAULT_DATASET_DIR / fn
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                for sp in rec.get("spans", []):
                    sl = sp.get("slot")
                    tx = sp.get("text", "")
                    if sl == "ROAD":
                        roads.add(tx)
                    elif sl == "RECIPIENT":
                        recips.add(tx)
                    elif sl == "POI_NOISE":
                        pois.add(tx)
    return roads, recips, pois


def _assert_zero_leakage_pools() -> None:
    tr_roads, tr_recips, tr_pois = _load_training_vocab()
    overlap_r = tr_roads & set(EVAL_ROADS)
    overlap_p = tr_recips & (set(EVAL_RECIPIENTS) | set(EVAL_MASKED_RECIPIENTS))
    overlap_m = tr_pois & (set(EVAL_MARKETS) | set(EVAL_DEV_ZONES) | set(EVAL_REMARKS))
    if overlap_r or overlap_p or overlap_m:
        raise ValueError(
            f"Zero-leakage violation in eval pools! roads={overlap_r}, recips={overlap_p}, pois={overlap_m}"
        )


def _build_spans_from_parts(parts: Sequence[Tuple[Optional[str], str]]) -> Tuple[str, List[Dict[str, Any]]]:
    """Concatenates (slot_or_None, text) segments into exact lossless char-offset spans."""
    text_chunks: List[str] = []
    spans: List[Dict[str, Any]] = []
    pos = 0
    for slot, seg in parts:
        if not seg:
            continue
        start = pos
        end = pos + len(seg)
        text_chunks.append(seg)
        if slot is not None:
            spans.append({"slot": slot, "start": start, "end": end, "text": seg})
        pos = end
    return "".join(text_chunks), spans


def _is_minority_or_special(city_name: str, dist_name: str) -> bool:
    if any(city_name.endswith(s) for s in ("自治州", "盟", "地区")):
        return True
    if any(dist_name.endswith(s) for s in ("自治县", "自治旗", "旗", "特区", "林区")):
        return True
    return False


def _deterministic_district_split(adcode: str) -> str:
    """Deterministic 70% train / 10% cal / 20% permanent golden holdout split by district adcode."""
    h = int(hashlib.sha256(f"mns_cn_split_v1:{adcode}".encode("utf-8")).hexdigest()[:8], 16) % 100
    if h < 70:
        return "train_region"
    if h < 80:
        return "cal_region"
    return "holdout_region"


@dataclass
class DistrictEntry:
    adcode: str
    province: str
    city: str  # Empty string for provincial-administered counties (B4)
    district: str  # Empty string for direct-town cities (B3)
    bucket: str
    towns: List[str]
    postcode: Optional[str]
    area_code: Optional[str]
    split: str


def load_national_divisions() -> Tuple[List[DistrictEntry], Dict[str, List[DistrictEntry]]]:
    pcas_path = SOURCES_DIR / "pcas-code.json"
    pca_path = SOURCES_DIR / "pca-code.json"
    pc_ac_path = SOURCES_DIR / "cn_postcode_areacode.json"

    if pcas_path.exists():
        raw_div = json.loads(pcas_path.read_text(encoding="utf-8"))
        has_towns = True
    elif pca_path.exists():
        raw_div = json.loads(pca_path.read_text(encoding="utf-8"))
        has_towns = False
    else:
        raise FileNotFoundError(f"Missing {pcas_path} and {pca_path}")

    pc_ac = json.loads(pc_ac_path.read_text(encoding="utf-8")) if pc_ac_path.exists() else {}
    city_area_codes: Dict[str, Dict[str, Any]] = pc_ac.get("cityAreaCodes", {})
    district_zipcodes: Dict[str, str] = pc_ac.get("districtZipcodes", {})
    city_pc_prefixes: Dict[str, List[str]] = pc_ac.get("cityPostcodePrefixes4", {})

    entries: List[DistrictEntry] = []
    name_counter: Counter[str] = Counter()

    # First pass: collect raw district entries to identify true national homonyms
    raw_items: List[Tuple[str, str, str, str, str, List[str], Optional[str], Optional[str]]] = []

    for prov in raw_div:
        p_name = prov["name"]
        p_code = prov["code"].ljust(6, "0")
        for city in prov.get("children", []):
            c_name = city["name"]
            c_code = city["code"].ljust(6, "0")

            # Direct-town cities (B3): children in pca/pcas are towns/streets directly under city
            if c_name in DIRECT_TOWN_CITIES:
                towns = [t["name"] for t in city.get("children", []) if t.get("name")]
                ac = city_area_codes.get(c_code, {}).get("areaCode")
                zp_list = city_pc_prefixes.get(c_code, [])
                zp = (zp_list[0] + "00") if zp_list else None
                raw_items.append((c_code, p_name, c_name, "", "B3_DIRECT_TOWN", towns, zp, ac))
                continue

            # Municipalities (B2): city holder is '市辖区' or '县', real ADMIN2 == ADMIN1
            is_muni = p_name in MUNICIPALITIES
            # Provincial-administered counties (B4): no ADMIN2
            is_prov_county = c_name in PROV_COUNTY_HOLDERS

            for area in city.get("children", []):
                a_name = area["name"]
                a_code = area["code"].ljust(6, "0")
                if a_name in ("市辖区", "县"):
                    continue
                towns = (
                    [t["name"] for t in area.get("children", []) if t.get("name")]
                    if has_towns
                    else []
                )
                eff_city = p_name if is_muni else ("" if is_prov_county else c_name)
                zp = district_zipcodes.get(a_code)
                if not zp:
                    zp_list = city_pc_prefixes.get(c_code, [])
                    if zp_list:
                        zp = zp_list[0] + "00"
                ac = (
                    city_area_codes.get(a_code, {}).get("areaCode")
                    or city_area_codes.get(c_code, {}).get("areaCode")
                    or (city_area_codes.get(p_code, {}).get("areaCode") if is_muni else None)
                )

                if is_muni:
                    bucket = "B2_MUNICIPALITY"
                elif is_prov_county:
                    bucket = "B4_PROV_COUNTY"
                elif _is_minority_or_special(eff_city, a_name):
                    bucket = "B5_MINORITY_SPECIAL"
                elif a_name.endswith("市"):
                    bucket = "B6_COUNTY_CITY"
                else:
                    bucket = "B1_PREFECTURE"

                name_counter[a_name] += 1
                raw_items.append((a_code, p_name, eff_city, a_name, bucket, towns, zp, ac))

    homonym_map: Dict[str, List[DistrictEntry]] = defaultdict(list)
    for a_code, p_name, eff_city, a_name, bucket, towns, zp, ac in raw_items:
        split = _deterministic_district_split(a_code)
        ent = DistrictEntry(
            adcode=a_code,
            province=p_name,
            city=eff_city,
            district=a_name,
            bucket=bucket,
            towns=towns,
            postcode=zp,
            area_code=ac,
            split=split,
        )
        entries.append(ent)
        if a_name and name_counter[a_name] > 1:
            homonym_map[a_name].append(ent)

    return entries, dict(homonym_map)


def _pick_town(ent: DistrictEntry, rng: random.Random, prefer_rural: bool = False) -> str:
    cleaned: List[str] = []
    for raw_t in ent.towns:
        t = raw_t
        if ent.district and t.startswith(ent.district) and len(t) > len(ent.district) + 1:
            t = t[len(ent.district):]
        if (
            any(t.endswith(s) for s in ("街道", "镇", "乡", "苏木"))
            and "办事处" not in t
            and len(t) <= 8
        ):
            cleaned.append(t)
    if prefer_rural:
        rural = [t for t in cleaned if t.endswith(("乡", "镇", "苏木"))]
        if rural:
            return rng.choice(rural)
    if cleaned:
        return rng.choice(cleaned)
    return "兴华街道" if not prefer_rural else "青松镇"


def _make_record(
    rec_id: str,
    bucket: str,
    variant: str,
    province: str,
    split: str,
    expected_adcode: Optional[str],
    expected_level: Optional[str],
    expected_disambig: Optional[str],
    parts: Sequence[Tuple[Optional[str], str]],
) -> Dict[str, Any]:
    text, spans = _build_spans_from_parts(parts)
    # Verify lossless BIOES roundtrip on every generated benchmark record
    toks = tokenize_address(text)
    span_objs = [AddressSpan(s["slot"], s["start"], s["end"], s["text"]) for s in spans]
    tags = spans_to_bioes(toks, span_objs)
    if has_illegal_bioes_sequence(tags):
        raise ValueError(f"Illegal BIOES generated for {rec_id}: {text}")
    recon = bioes_to_spans(text, toks, tags)
    if [(s.slot, s.text) for s in recon] != [(s.slot, s.text) for s in span_objs]:
        raise ValueError(f"Non-lossless span roundtrip for {rec_id}: {text} -> {recon} vs {span_objs}")

    return {
        "id": rec_id,
        "bucket": bucket,
        "variant": variant,
        "province": province,
        "split": split,
        "expectedAdcode": expected_adcode,
        "expectedAdcodeLevel": expected_level,
        "expectedDisambig": expected_disambig,
        "text": text,
        "spans": spans,
    }


def generate_cn_all_regions_benchmark(
    output_path: Path = DEFAULT_BENCH_PATH,
    split_path: Path = DEFAULT_SPLIT_PATH,
    seed: int = 20261208,
    variants_per_district: int = 3,
) -> List[Dict[str, Any]]:
    """
    Generates the national all-regions benchmark covering all 34 provincial units,
    all 8 administrative buckets, and all 6 business variants with strict zero-leakage.
    """
    _assert_zero_leakage_pools()
    rng = random.Random(seed)
    entries, homonym_map = load_national_divisions()

    # Persist the deterministic 70/10/20 district split manifest
    split_manifest = {
        "version": "mns.cn_district_split.v1",
        "counts": dict(Counter(e.split for e in entries)),
        "holdout_adcodes": sorted(e.adcode for e in entries if e.split == "holdout_region"),
        "cal_adcodes": sorted(e.adcode for e in entries if e.split == "cal_region"),
        "train_adcodes": sorted(e.adcode for e in entries if e.split == "train_region"),
    }
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text(json.dumps(split_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    records: List[Dict[str, Any]] = []
    seq = 1

    def next_id() -> str:
        nonlocal seq
        rid = f"cn_bench_{seq:06d}"
        seq += 1
        return rid

    for ent in entries:
        road = rng.choice(EVAL_ROADS)
        hno = rng.choice(EVAL_HOUSE_NOS)
        unit = rng.choice(EVAL_UNITS)
        town = _pick_town(ent, rng, prefer_rural=False)
        rural_town = _pick_town(ent, rng, prefer_rural=True)
        recip = rng.choice(EVAL_RECIPIENTS)
        m_recip = rng.choice(EVAL_MASKED_RECIPIENTS)
        mob = f"1{rng.choice('35789')}{rng.randint(100000000, 999999999)}"
        exp_level = "ADMIN2" if ent.bucket == "B3_DIRECT_TOWN" else "ADMIN3"

        # Helper to assemble admin prefix parts
        def admin_parts(use_abbr: bool = False, omit_prov: bool = False) -> List[Tuple[Optional[str], str]]:
            ps: List[Tuple[Optional[str], str]] = []
            if ent.bucket == "B2_MUNICIPALITY":
                p_txt = PROVINCE_SHORT[ent.province] if use_abbr else ent.province
                # MNS 2.0 canonical schema: municipalities map to ADMIN2 (ADMIN1 is inferred)
                ps.append(("ADMIN2", p_txt))
                ps.append(("ADMIN3", ent.district))
            elif ent.bucket == "B3_DIRECT_TOWN":
                if not omit_prov:
                    p_txt = PROVINCE_ABBR[ent.province] if use_abbr else ent.province
                    ps.append(("ADMIN1", p_txt))
                ps.append(("ADMIN2", ent.city))
            elif ent.bucket == "B4_PROV_COUNTY":
                p_txt = PROVINCE_SHORT[ent.province] if use_abbr else ent.province
                ps.append(("ADMIN1", p_txt))
                ps.append(("ADMIN3", ent.district))
            else:
                if not omit_prov:
                    p_txt = PROVINCE_ABBR[ent.province] if use_abbr else ent.province
                    ps.append(("ADMIN1", p_txt))
                ps.append(("ADMIN2", ent.city))
                ps.append(("ADMIN3", ent.district))
            return ps

        # Variant 1: V1_STANDARD (every single district in China)
        v1_parts = admin_parts() + [
            ("TOWN", town),
            ("ROAD", road),
            ("HOUSE_NO", hno),
            ("UNIT", unit),
        ]
        if ent.postcode and rng.random() < 0.25:
            v1_parts.extend([(None, " "), ("POSTCODE", ent.postcode)])
        records.append(
            _make_record(
                next_id(), ent.bucket, "V1_STANDARD", ent.province, ent.split,
                ent.adcode, exp_level, "exact_hierarchy", v1_parts,
            )
        )

        if variants_per_district >= 2:
            # Rotate across V2_ABBR_OMIT, V4_MULTILINE_FORM, V5_MARKET_RURAL, V6_CONTACT_MASKED_NOISE
            # For special buckets (B3/B4/B5), always generate extra challenging variants!
            sec_choices = ["V2_ABBR_OMIT", "V4_MULTILINE_FORM", "V5_MARKET_RURAL", "V6_CONTACT_MASKED_NOISE"]
            picked_variants = (
                sec_choices
                if ent.bucket in ("B3_DIRECT_TOWN", "B4_PROV_COUNTY")
                else rng.sample(sec_choices, k=min(len(sec_choices), variants_per_district - 1))
            )

            for vname in picked_variants:
                if vname == "V2_ABBR_OMIT":
                    omit_p = ent.bucket in ("B1_PREFECTURE", "B3_DIRECT_TOWN", "B6_COUNTY_CITY") and rng.random() < 0.5
                    parts = admin_parts(use_abbr=not omit_p, omit_prov=omit_p) + [
                        ("ROAD", rng.choice(EVAL_ROADS)),
                        ("HOUSE_NO", rng.choice(EVAL_HOUSE_NOS)),
                    ]
                    if ent.postcode:
                        parts.extend([(None, " "), ("POSTCODE", ent.postcode)])
                    records.append(
                        _make_record(
                            next_id(), ent.bucket, "V2_ABBR_OMIT", ent.province, ent.split,
                            ent.adcode, exp_level, "exact_hierarchy", parts,
                        )
                    )

                elif vname == "V4_MULTILINE_FORM":
                    k_rec, k_mob, k_reg, k_det = rng.choice([
                        ("收件人：", "手机号码：", "所在地区：", "详细地址："),
                        ("联系人：", "联系电话：", "省市区：", "收货地址："),
                    ])
                    parts = [
                        (None, k_rec), ("RECIPIENT", recip), (None, "\n"),
                        (None, k_mob), ("MOBILE", mob), (None, "\n"),
                        (None, k_reg),
                    ] + admin_parts() + [
                        ("TOWN", town), (None, "\n"),
                        (None, k_det), ("ROAD", rng.choice(EVAL_ROADS)),
                        ("HOUSE_NO", rng.choice(EVAL_HOUSE_NOS)), ("UNIT", rng.choice(EVAL_UNITS)),
                    ]
                    records.append(
                        _make_record(
                            next_id(), ent.bucket, "V4_MULTILINE_FORM", ent.province, ent.split,
                            ent.adcode, exp_level, "exact_hierarchy", parts,
                        )
                    )

                elif vname == "V5_MARKET_RURAL":
                    mode = rng.choice(("market", "devzone", "rural"))
                    if mode == "market":
                        mkt = rng.choice(EVAL_MARKETS)
                        booth_unit = rng.choice(("A棚", "B区3排", "C棚", "东区2排"))
                        booth_no = rng.choice(("16号", "28号", "8号", "45号"))
                        parts = admin_parts() + [
                            ("TOWN", town),
                            ("POI_NOISE", mkt),
                            ("UNIT", booth_unit),
                            ("HOUSE_NO", booth_no),
                        ]
                    elif mode == "devzone":
                        dz = rng.choice(EVAL_DEV_ZONES)
                        parts = admin_parts() + [
                            ("TOWN", town),
                            ("POI_NOISE", dz),
                            ("ROAD", rng.choice(EVAL_ROADS)),
                            ("HOUSE_NO", rng.choice(EVAL_HOUSE_NOS)),
                        ]
                    else:
                        vil = rng.choice(EVAL_VILLAGES)
                        grp_no = f"{rng.randint(1, 9)}组{rng.randint(1, 88)}号"
                        parts = admin_parts() + [
                            ("TOWN", rural_town),
                            ("TOWN", vil),
                            ("HOUSE_NO", grp_no),
                        ]
                    records.append(
                        _make_record(
                            next_id(), ent.bucket, "V5_MARKET_RURAL", ent.province, ent.split,
                            ent.adcode, exp_level, "exact_hierarchy", parts,
                        )
                    )

                elif vname == "V6_CONTACT_MASKED_NOISE":
                    phone_style = rng.choice(("masked_mob", "virtual_ext", "p700", "p95013"))
                    if phone_style == "masked_mob":
                        ph = f"13{rng.randint(0,9)}****{rng.randint(1000,9999)}"
                    elif phone_style == "virtual_ext":
                        ph = f"18{rng.randint(0,9)}{rng.randint(10000000,99999999)}转{rng.randint(1000,9999)}"
                    elif phone_style == "p700":
                        ph = f"700-{rng.randint(10000000,99999999)}-{rng.randint(1000,9999)}"
                    else:
                        ph = f"95013-{rng.randint(1000,9999)}-{rng.randint(1000,9999)}"
                    remark = rng.choice(EVAL_REMARKS)
                    parts = [
                        ("RECIPIENT", m_recip), (None, " "),
                        ("MOBILE", ph), (None, " "),
                    ] + admin_parts() + [
                        ("TOWN", town),
                        ("ROAD", rng.choice(EVAL_ROADS)),
                        ("HOUSE_NO", "**号"),
                        ("UNIT", "3栋***室"),
                        ("POI_NOISE", remark),
                    ]
                    records.append(
                        _make_record(
                            next_id(), ent.bucket, "V6_CONTACT_MASKED_NOISE", ent.province, ent.split,
                            ent.adcode, exp_level, "exact_hierarchy", parts,
                        )
                    )

    # Bucket B7_HOMONYM: Dedicated V3_HOMONYM_DISAMBIG suite across national homonym districts
    for h_name, cands in sorted(homonym_map.items()):
        # Pick up to 3 candidates per homonym name (covers all major national homonyms)
        for ent in cands[:3]:
            road = rng.choice(EVAL_ROADS)
            hno = rng.choice(EVAL_HOUSE_NOS)
            # 1) Postcode disambiguation
            if ent.postcode:
                # Only expect unique postcode disambig if no other candidate shares the same 4-digit prefix
                same_pref = [c for c in cands if c.postcode and c.postcode[:4] == ent.postcode[:4]]
                if len(same_pref) == 1:
                    parts = [
                        ("ADMIN3", ent.district),
                        ("ROAD", road),
                        ("HOUSE_NO", hno),
                        (None, " "),
                        ("POSTCODE", ent.postcode),
                    ]
                    records.append(
                        _make_record(
                            next_id(), "B7_HOMONYM", "V3_HOMONYM_DISAMBIG", ent.province, ent.split,
                            ent.adcode, "ADMIN3", "postcode", parts,
                        )
                    )
            # 2) Landline area code disambiguation
            if ent.area_code:
                same_ac = [c for c in cands if c.area_code == ent.area_code]
                if len(same_ac) == 1:
                    ll = f"{ent.area_code}-{rng.randint(20000000, 89999999)}"
                    parts = [
                        ("ADMIN3", ent.district),
                        ("ROAD", road),
                        ("HOUSE_NO", hno),
                        (None, " "),
                        ("LANDLINE", ll),
                    ]
                    records.append(
                        _make_record(
                            next_id(), "B7_HOMONYM", "V3_HOMONYM_DISAMBIG", ent.province, ent.split,
                            ent.adcode, "ADMIN3", "landline_area_code", parts,
                        )
                    )
        # 3) No-cue bare homonym -> MUST honestly abstain (adcode=None, disambiguationSource='ambiguous')
        parts_amb = [
            ("ADMIN3", h_name),
            ("ROAD", rng.choice(EVAL_ROADS)),
            ("HOUSE_NO", rng.choice(EVAL_HOUSE_NOS)),
        ]
        records.append(
            _make_record(
                next_id(), "B7_HOMONYM", "V3_HOMONYM_DISAMBIG", "全国重名(无线索)", "holdout_region",
                None, None, "ambiguous", parts_amb,
            )
        )

    # Bucket B8_HK_MO_TW
    for item in HK_MO_TW_RECORDS:
        txt = item["text"]
        # Recompute exact char offsets sequentially
        parts_h: List[Tuple[Optional[str], str]] = []
        cursor = 0
        for sp in item["spans"]:
            idx = txt.find(sp["text"], cursor)
            if idx < 0:
                raise ValueError(f"Span '{sp['text']}' not found in '{txt}'")
            if idx > cursor:
                parts_h.append((None, txt[cursor:idx]))
            parts_h.append((sp["slot"], sp["text"]))
            cursor = idx + len(sp["text"])
        if cursor < len(txt):
            parts_h.append((None, txt[cursor:]))
        records.append(
            _make_record(
                next_id(), "B8_HK_MO_TW", "V1_STANDARD", item["province"], "holdout_region",
                item["adcode"], item["level"], "exact_hierarchy", parts_h,
            )
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return records


def _classify_failure(
    rec: Dict[str, Any],
    pred_spans: List[Tuple[str, str]],
    gold_spans: List[Tuple[str, str]],
    pred_adcode: Optional[str],
    pred_disambig: Optional[str],
    spans_exact: bool,
    adcode_ok: bool,
) -> str:
    bucket = rec["bucket"]
    variant = rec["variant"]
    gold_dict = defaultdict(list)
    pred_dict = defaultdict(list)
    for sl, tx in gold_spans:
        gold_dict[sl].append(tx)
    for sl, tx in pred_spans:
        pred_dict[sl].append(tx)

    if spans_exact and not adcode_ok:
        if variant == "V3_HOMONYM_DISAMBIG" or bucket == "B7_HOMONYM":
            return "HOMONYM_MISDISAMBIG"
        return "MISSING_ADCODE_IN_REGISTRY"

    if variant == "V3_HOMONYM_DISAMBIG" or bucket == "B7_HOMONYM":
        if not adcode_ok:
            return "HOMONYM_MISDISAMBIG"

    if bucket == "B4_PROV_COUNTY":
        g_a3 = set(gold_dict.get("ADMIN3", []))
        p_a2 = set(pred_dict.get("ADMIN2", []))
        if g_a3 and (g_a3 & p_a2 or not set(pred_dict.get("ADMIN3", []))):
            return "PROVINCIAL_COUNTY_MISTAG"

    if bucket == "B5_MINORITY_SPECIAL":
        if gold_dict.get("ADMIN2") != pred_dict.get("ADMIN2") or gold_dict.get("ADMIN3") != pred_dict.get("ADMIN3"):
            return "MINORITY_SUFFIX_SPLIT"

    if variant in ("V4_MULTILINE_FORM", "V6_CONTACT_MASKED_NOISE"):
        for c_sl in ("RECIPIENT", "MOBILE", "LANDLINE", "POI_NOISE"):
            if gold_dict.get(c_sl) != pred_dict.get(c_sl):
                return "CONTACT_OR_NOISE_LEAK"

    if gold_dict.get("TOWN") != pred_dict.get("TOWN"):
        return "TOWN_VILLAGE_BOUNDARY"

    if variant == "V5_MARKET_RURAL" and gold_dict.get("POI_NOISE") != pred_dict.get("POI_NOISE"):
        return "CONTACT_OR_NOISE_LEAK"

    return "OTHER_SPAN_MISMATCH"


def _run_ts_parity_check(
    bundle_path: Path,
    coord_pub_hex: str,
    sample_records: Sequence[Dict[str, Any]],
    py_results: Dict[str, AddressCotResult],
) -> Dict[str, Any]:
    npx_bin = shutil.which("npx") or shutil.which("npx.cmd")
    if not npx_bin:
        return {"ran": False, "reason": "npx not found"}

    texts = [r["text"] for r in sample_records]
    payload = {
        "bundleParity": {
            "bundlePath": str(bundle_path),
            "trustedCoordinatorPubHex": coord_pub_hex,
            "texts": texts,
        }
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as tmp:
        json.dump(payload, tmp, ensure_ascii=False)
        tmp_path = Path(tmp.name)

    try:
        t0 = time.perf_counter()
        proc = subprocess.run(
            [npx_bin, "tsx", "src/mns/crossImplCli.ts", str(tmp_path)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=180,
            check=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0:
            return {"ran": False, "reason": f"TS CLI exited {proc.returncode}: {proc.stderr[:300]}"}
        ts_b = json.loads(proc.stdout)["bundleResult"]
    finally:
        tmp_path.unlink(missing_ok=True)

    exact_matches = 0
    mismatches: List[Dict[str, Any]] = []
    for rec, ts_pred in zip(sample_records, ts_b["predictions"]):
        py_res = py_results[rec["id"]]
        ok = (
            ts_pred["tags"] == py_res.tags
            and ts_pred["standardizedFields"] == py_res.standardized_fields
            and ts_pred["adcode"] == py_res.hierarchy_verification.adcode
            and ts_pred["adcodeLevel"] == py_res.hierarchy_verification.adcode_level
            and ts_pred["disambiguationSource"] == py_res.hierarchy_verification.disambiguation_source
        )
        if ok:
            exact_matches += 1
        elif len(mismatches) < 10:
            mismatches.append({
                "id": rec["id"],
                "bucket": rec["bucket"],
                "text": rec["text"],
                "pyTags": py_res.tags,
                "tsTags": ts_pred["tags"],
                "pyAdcode": py_res.hierarchy_verification.adcode,
                "tsAdcode": ts_pred["adcode"],
                "pyDisambig": py_res.hierarchy_verification.disambiguation_source,
                "tsDisambig": ts_pred["disambiguationSource"],
            })

    total = len(sample_records)
    return {
        "ran": True,
        "total": total,
        "exactMatches": exact_matches,
        "parityRate": (exact_matches / total) if total else 1.0,
        "signatureVerified": bool(ts_b.get("signatureVerified")),
        "elapsedMs": round(elapsed_ms, 1),
        "mismatches": mismatches,
    }


def _percentile(sorted_vals: Sequence[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def evaluate_benchmark(
    bench_path: Path,
    bundle_path: Path = DEFAULT_BUNDLE_PATH,
    output_dir: Optional[Path] = None,
    split_filter: str = "all",
    mode: str = "direct",
    http_url: str = "http://127.0.0.1:8788",
    max_samples: int = 0,
    ts_parity_sample: int = 200,
    seed: int = 20261208,
) -> Dict[str, Any]:
    records: List[Dict[str, Any]] = []
    with bench_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if split_filter == "holdout" and r.get("split") != "holdout_region":
                continue
            records.append(r)

    if max_samples > 0 and len(records) > max_samples:
        rng = random.Random(seed)
        records = rng.sample(records, max_samples)

    coord_kp = Ed25519KeyPair.from_deterministic_label("coordinator_mns")
    rt = load_address_bundle(
        bundle_path,
        require_signature=True,
        trusted_coordinator_pub_hex=coord_kp.public_key_hex,
    )

    # Metrics accumulators
    tp_slot: Counter[str] = Counter()
    fp_slot: Counter[str] = Counter()
    fn_slot: Counter[str] = Counter()
    slot_em_hit: Counter[str] = Counter()
    slot_em_tot: Counter[str] = Counter()

    bucket_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    variant_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    prov_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    failure_buckets: Counter[str] = Counter()

    latencies_ms: List[float] = []
    bioes_legal_count = 0
    full_em_count = 0
    conflict_count = 0
    backtrack_count = 0

    adcode_eval_total = 0
    adcode_exact_hits = 0
    homonym_cued_total = 0
    homonym_cued_hits = 0
    homonym_amb_total = 0
    homonym_amb_hits = 0

    failures: List[Dict[str, Any]] = []
    py_results_for_parity: Dict[str, AddressCotResult] = {}

    # Select balanced sample for TS parity across all 8 buckets
    parity_ids: Set[str] = set()
    if ts_parity_sample > 0 and mode == "direct":
        by_b: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in records:
            by_b[r["bucket"]].append(r)
        rng_p = random.Random(seed + 99)
        per_b = max(1, ts_parity_sample // max(1, len(by_b)))
        picked: List[Dict[str, Any]] = []
        for b_name in sorted(by_b.keys()):
            pool = by_b[b_name]
            k = min(len(pool), per_b)
            picked.extend(rng_p.sample(pool, k))
        if len(picked) < ts_parity_sample:
            rem = [r for r in records if r["id"] not in {x["id"] for x in picked}]
            picked.extend(rng_p.sample(rem, min(len(rem), ts_parity_sample - len(picked))))
        parity_ids = {x["id"] for x in picked[:ts_parity_sample]}

    t_wall_start = time.perf_counter()
    for rec in records:
        text = rec["text"]
        t0 = time.perf_counter()
        if mode == "http":
            req = urllib.request.Request(
                f"{http_url.rstrip('/')}/parse",
                data=json.dumps({"text": text}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            lat_ms = (time.perf_counter() - t0) * 1000.0
            pred_spans = [(s["slot"], s["text"]) for s in body.get("spans", [])]
            pred_tags = body.get("tags", [])
            hv = body.get("hierarchyVerification", {})
            pred_adcode = hv.get("adcode")
            pred_disambig = hv.get("disambiguationSource")
            has_conflict = not bool(hv.get("valid", True))
            has_bt = int(body.get("trace", {}).get("backtrackCount", 0)) > 0
        else:
            res = rt.cot.parse(text)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            if rec["id"] in parity_ids:
                py_results_for_parity[rec["id"]] = res
            pred_spans = [(s.slot, s.text) for s in res.spans]
            pred_tags = res.tags
            pred_adcode = res.hierarchy_verification.adcode
            pred_disambig = res.hierarchy_verification.disambiguation_source
            has_conflict = not res.hierarchy_verification.valid
            has_bt = res.trace.backtrack_count > 0

        latencies_ms.append(lat_ms)
        if not has_illegal_bioes_sequence(pred_tags):
            bioes_legal_count += 1
        if has_conflict:
            conflict_count += 1
        if has_bt:
            backtrack_count += 1

        gold_spans = [(s["slot"], s["text"]) for s in rec["spans"]]
        gold_set = Counter(gold_spans)
        pred_set = Counter(pred_spans)

        # Span-level TP / FP / FN per slot
        for item, cnt in (gold_set & pred_set).items():
            tp_slot[item[0]] += cnt
        for item, cnt in (pred_set - gold_set).items():
            fp_slot[item[0]] += cnt
        for item, cnt in (gold_set - pred_set).items():
            fn_slot[item[0]] += cnt

        # Slot-level independent EM
        g_by_slot: Dict[str, List[str]] = defaultdict(list)
        p_by_slot: Dict[str, List[str]] = defaultdict(list)
        for sl, tx in gold_spans:
            g_by_slot[sl].append(tx)
        for sl, tx in pred_spans:
            p_by_slot[sl].append(tx)
        for sl in ADDRESS_SLOTS:
            if sl in g_by_slot:
                slot_em_tot[sl] += 1
                if g_by_slot[sl] == p_by_slot.get(sl, []):
                    slot_em_hit[sl] += 1

        spans_exact = pred_spans == gold_spans
        if spans_exact:
            full_em_count += 1

        # Adcode & disambiguation metrics
        exp_adcode = rec.get("expectedAdcode")
        exp_disambig = rec.get("expectedDisambig")
        adcode_ok = True
        if exp_disambig == "ambiguous":
            homonym_amb_total += 1
            adcode_ok = (pred_adcode is None and pred_disambig == "ambiguous")
            if adcode_ok:
                homonym_amb_hits += 1
        elif exp_adcode is not None:
            adcode_eval_total += 1
            adcode_ok = (pred_adcode == exp_adcode)
            if adcode_ok:
                adcode_exact_hits += 1
            if exp_disambig in ("postcode", "landline_area_code"):
                homonym_cued_total += 1
                if adcode_ok and pred_disambig == exp_disambig:
                    homonym_cued_hits += 1

        # Bucket / variant / province stats
        b, v, pr = rec["bucket"], rec["variant"], rec["province"]
        for store, key in ((bucket_stats, b), (variant_stats, v), (prov_stats, pr)):
            store[key]["total"] += 1
            if spans_exact:
                store[key]["em"] += 1
            if adcode_ok:
                store[key]["adcode_ok"] += 1
            if spans_exact and adcode_ok:
                store[key]["joint_ok"] += 1

        if not spans_exact or not adcode_ok:
            reason = _classify_failure(rec, pred_spans, gold_spans, pred_adcode, pred_disambig, spans_exact, adcode_ok)
            failure_buckets[reason] += 1
            failures.append({
                "id": rec["id"],
                "bucket": b,
                "variant": v,
                "province": pr,
                "split": rec.get("split", ""),
                "reason": reason,
                "spansExact": spans_exact,
                "adcodeOk": adcode_ok,
                "expectedAdcode": exp_adcode,
                "predAdcode": pred_adcode,
                "expectedDisambig": exp_disambig,
                "predDisambig": pred_disambig,
                "text": text,
                "goldSpans": gold_spans,
                "predSpans": pred_spans,
            })

    wall_s = max(1e-6, time.perf_counter() - t_wall_start)
    n_tot = len(records)

    # Slot F1 & Macro-F1
    slot_metrics: Dict[str, Dict[str, float]] = {}
    f1_list: List[float] = []
    for sl in ADDRESS_SLOTS:
        tp, fp, fn = tp_slot[sl], fp_slot[sl], fn_slot[sl]
        if tp + fp + fn == 0:
            continue
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec_v = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec_v / (prec + rec_v)) if (prec + rec_v) else 0.0
        em = (slot_em_hit[sl] / slot_em_tot[sl]) if slot_em_tot[sl] else 0.0
        slot_metrics[sl] = {
            "precision": round(prec, 4),
            "recall": round(rec_v, 4),
            "f1": round(f1, 4),
            "em": round(em, 4),
            "support": slot_em_tot[sl],
        }
        f1_list.append(f1)

    macro_f1 = sum(f1_list) / len(f1_list) if f1_list else 0.0
    lat_sorted = sorted(latencies_ms)

    # Run Py <-> TS parity check on sampled records
    parity_report: Dict[str, Any] = {"ran": False, "reason": "skipped"}
    if parity_ids:
        sample_recs = [r for r in records if r["id"] in parity_ids]
        parity_report = _run_ts_parity_check(
            bundle_path, coord_kp.public_key_hex, sample_recs, py_results_for_parity
        )

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "bundlePath": str(bundle_path),
        "bundleVersion": rt.bundle_version,
        "bundleChecksum": rt.bundle_checksum,
        "splitFilter": split_filter,
        "totalSamples": n_tot,
        "overall": {
            "macroF1": round(macro_f1, 4),
            "fullAddressEM": round(full_em_count / max(1, n_tot), 4),
            "bioesLegalRate": round(bioes_legal_count / max(1, n_tot), 4),
            "exactAdcodeAcc": round(adcode_exact_hits / max(1, adcode_eval_total), 4),
            "adcodeEvalTotal": adcode_eval_total,
            "homonymDisambigAcc": round(homonym_cued_hits / max(1, homonym_cued_total), 4),
            "homonymCuedTotal": homonym_cued_total,
            "ambiguousAbstentionRate": round(homonym_amb_hits / max(1, homonym_amb_total), 4),
            "ambiguousTotal": homonym_amb_total,
            "conflictRate": round(conflict_count / max(1, n_tot), 4),
            "backtrackRate": round(backtrack_count / max(1, n_tot), 4),
            "avgLatencyMs": round(statistics.mean(latencies_ms) if latencies_ms else 0.0, 3),
            "p50LatencyMs": round(_percentile(lat_sorted, 50), 3),
            "p95LatencyMs": round(_percentile(lat_sorted, 95), 3),
            "p99LatencyMs": round(_percentile(lat_sorted, 99), 3),
            "qps": round(n_tot / wall_s, 1),
        },
        "slots": slot_metrics,
        "buckets": {k: dict(v) for k, v in sorted(bucket_stats.items())},
        "variants": {k: dict(v) for k, v in sorted(variant_stats.items())},
        "provinces": {k: dict(v) for k, v in sorted(prov_stats.items())},
        "failureBuckets": dict(failure_buckets.most_common()),
        "tsParity": parity_report,
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "metrics.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        with (output_dir / "failures.jsonl").open("w", encoding="utf-8") as fh:
            for f in failures:
                fh.write(json.dumps(f, ensure_ascii=False) + "\n")
        with (output_dir / "failures.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow([
                "id", "bucket", "variant", "province", "split", "reason",
                "spansExact", "adcodeOk", "expectedAdcode", "predAdcode",
                "expectedDisambig", "predDisambig", "text", "goldSpans", "predSpans",
            ])
            for f in failures:
                writer.writerow([
                    f["id"], f["bucket"], f["variant"], f["province"], f["split"], f["reason"],
                    f["spansExact"], f["adcodeOk"], f["expectedAdcode"], f["predAdcode"],
                    f["expectedDisambig"], f["predDisambig"], f["text"],
                    json.dumps(f["goldSpans"], ensure_ascii=False),
                    json.dumps(f["predSpans"], ensure_ascii=False),
                ])
        md = _render_markdown_report(summary, failures)
        (output_dir / "summary_report.md").write_text(md, encoding="utf-8")

    return summary


def _pct(v: float) -> str:
    return f"{v * 100:.2f}%"


def _render_markdown_report(summary: Dict[str, Any], failures: Sequence[Dict[str, Any]]) -> str:
    ov = summary["overall"]
    lines: List[str] = [
        "# MNS 2.0 中国全量行政区划地址识别压测报告",
        "",
        f"- **评测时间**：`{summary['timestamp']}`",
        f"- **模型包版本**：`{summary['bundleVersion']}` (`{summary['bundleChecksum'][:16]}...`)",
        f"- **评测切片**：`{summary['splitFilter']}`（总样本 **{summary['totalSamples']:,}** 条）",
        "",
        "## 1. 核心总览指标",
        "",
        "| 指标 | 数值 |",
        "|---|---|",
        f"| Overall Span Macro-F1 | **{_pct(ov['macroF1'])}** |",
        f"| Full-Address EM | **{_pct(ov['fullAddressEM'])}** |",
        f"| BIOES Legal Rate | **{_pct(ov['bioesLegalRate'])}** |",
        f"| Exact Adcode Accuracy (`n={ov['adcodeEvalTotal']}`) | **{_pct(ov['exactAdcodeAcc'])}** |",
        f"| Homonym Disambiguation Accuracy (`n={ov['homonymCuedTotal']}`) | **{_pct(ov['homonymDisambigAcc'])}** |",
        f"| Ambiguous Honest Abstention Rate (`n={ov['ambiguousTotal']}`) | **{_pct(ov['ambiguousAbstentionRate'])}** |",
        f"| Step 3 Conflict Rate / Backtrack Rate | `{_pct(ov['conflictRate'])}` / `{_pct(ov['backtrackRate'])}` |",
        f"| Latency Avg / P50 / P95 / P99 (ms) | `{ov['avgLatencyMs']} / {ov['p50LatencyMs']} / {ov['p95LatencyMs']} / {ov['p99LatencyMs']} ms` (`{ov['qps']} QPS`) |",
    ]

    tp = summary.get("tsParity", {})
    if tp.get("ran"):
        lines.append(
            f"| Python ↔ TypeScript 跨端一致率 (`n={tp['total']}`) | **{_pct(tp['parityRate'])}** (`{tp['exactMatches']}/{tp['total']}`, sig={tp['signatureVerified']}) |"
        )

    lines.extend([
        "",
        "## 2. 8 类中国行政形态分桶表现",
        "",
        "| 分桶 | 样本数 | Full-EM | Adcode 精确率 | Joint EM+Adcode |",
        "|---|---:|---:|---:|---:|",
    ])
    for b, st in summary["buckets"].items():
        tot = max(1, st["total"])
        lines.append(
            f"| `{b}` | {st['total']} | {_pct(st.get('em', 0)/tot)} | {_pct(st.get('adcode_ok', 0)/tot)} | {_pct(st.get('joint_ok', 0)/tot)} |"
        )

    lines.extend([
        "",
        "## 3. 6 类真实业务变体表现",
        "",
        "| 变体 | 样本数 | Full-EM | Adcode 精确率 | Joint EM+Adcode |",
        "|---|---:|---:|---:|---:|",
    ])
    for v, st in summary["variants"].items():
        tot = max(1, st["total"])
        lines.append(
            f"| `{v}` | {st['total']} | {_pct(st.get('em', 0)/tot)} | {_pct(st.get('adcode_ok', 0)/tot)} | {_pct(st.get('joint_ok', 0)/tot)} |"
        )

    lines.extend([
        "",
        "## 4. 13 槽位独立 Precision / Recall / F1 / EM",
        "",
        "| 槽位 | Support | Precision | Recall | F1 | Slot EM |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for sl, m in summary["slots"].items():
        lines.append(
            f"| `{sl}` | {m['support']} | {_pct(m['precision'])} | {_pct(m['recall'])} | **{_pct(m['f1'])}** | {_pct(m['em'])} |"
        )

    lines.extend([
        "",
        "## 5. 自动错题归因分布（Failure Buckets）",
        "",
        "| 归因代码 | 错例数 | 占比 |",
        "|---|---:|---:|",
    ])
    tot_fail = max(1, sum(summary["failureBuckets"].values()))
    for code, cnt in summary["failureBuckets"].items():
        lines.append(f"| `{code}` | {cnt} | {_pct(cnt / tot_fail)} |")

    # Province ranking (Worst-10 first, then full table)
    prov_rows = []
    for pr, st in summary["provinces"].items():
        if pr.startswith("全国重名"):
            continue
        tot = max(1, st["total"])
        prov_rows.append((st.get("em", 0) / tot, st.get("adcode_ok", 0) / tot, st["total"], pr))
    prov_rows.sort(key=lambda x: (x[0], x[1]))

    lines.extend([
        "",
        "## 6. 分省准确率排名（Worst-10 短板榜）",
        "",
        "| 排名 | 省级行政区 | 样本数 | Full-EM | Adcode 精确率 |",
        "|---:|---|---:|---:|---:|",
    ])
    for idx, (em_r, ac_r, tot, pr) in enumerate(prov_rows[:10], start=1):
        lines.append(f"| {idx} | {pr} | {tot} | {_pct(em_r)} | {_pct(ac_r)} |")

    lines.extend([
        "",
        "### 全国 34 省完整表现",
        "",
        "| 省级行政区 | 样本数 | Full-EM | Adcode 精确率 |",
        "|---|---:|---:|---:|",
    ])
    for em_r, ac_r, tot, pr in prov_rows:
        lines.append(f"| {pr} | {tot} | {_pct(em_r)} | {_pct(ac_r)} |")

    lines.extend([
        "",
        "## 7. 典型错例抽样（每类归因前 3 例）",
        "",
    ])
    shown_per_reason: Counter[str] = Counter()
    for f in failures:
        r = f["reason"]
        if shown_per_reason[r] >= 3:
            continue
        shown_per_reason[r] += 1
        lines.append(f"- **`[{r}]` `{f['bucket']}/{f['variant']}`** (`{f['id']}`): `{f['text'].replace(chr(10), ' / ')}`")
        lines.append(f"  - Gold: `{f['goldSpans']}` | adcode=`{f['expectedAdcode']}` (`{f['expectedDisambig']}`)")
        lines.append(f"  - Pred: `{f['predSpans']}` | adcode=`{f['predAdcode']}` (`{f['predDisambig']}`)")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="MNS 2.0 China All-Regions Address Benchmark & Evaluator")
    parser.add_argument("--generate", action="store_true", help="(Re)generate cn_all_regions_bench.jsonl")
    parser.add_argument("--variants-per-district", type=int, default=3)
    parser.add_argument("--bench-path", type=Path, default=DEFAULT_BENCH_PATH)
    parser.add_argument("--bundle-path", type=Path, default=DEFAULT_BUNDLE_PATH)
    parser.add_argument("--split", choices=("all", "holdout"), default="all")
    parser.add_argument("--mode", choices=("direct", "http"), default="direct")
    parser.add_argument("--http-url", type=str, default="http://127.0.0.1:8788")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--ts-parity-sample", type=int, default=200)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--tag", type=str, default=None)
    args = parser.parse_args()

    if args.generate or not args.bench_path.exists():
        recs = generate_cn_all_regions_benchmark(
            output_path=args.bench_path,
            variants_per_district=args.variants_per_district,
        )
        print(f"[generate] Wrote {len(recs):,} benchmark records -> {args.bench_path}")

    tag = args.tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.output_dir or (DEFAULT_REPORTS_DIR / tag)
    summary = evaluate_benchmark(
        bench_path=args.bench_path,
        bundle_path=args.bundle_path,
        output_dir=out_dir,
        split_filter=args.split,
        mode=args.mode,
        http_url=args.http_url,
        max_samples=args.max_samples,
        ts_parity_sample=args.ts_parity_sample,
    )
    ov = summary["overall"]
    print(f"[eval] Report saved to {out_dir / 'summary_report.md'}")
    print(
        f"  Samples={summary['totalSamples']:,} | Macro-F1={ov['macroF1']:.4f} | "
        f"Full-EM={ov['fullAddressEM']:.4f} | BIOES={ov['bioesLegalRate']:.4f} | "
        f"Adcode={ov['exactAdcodeAcc']:.4f} | Homonym={ov['homonymDisambigAcc']:.4f} | "
        f"Abstain={ov['ambiguousAbstentionRate']:.4f} | P50={ov['p50LatencyMs']}ms ({ov['qps']} QPS)"
    )
    tp = summary.get("tsParity", {})
    if tp.get("ran"):
        print(f"  TS Parity: {tp['exactMatches']}/{tp['total']} ({tp['parityRate']*100:.2f}%)")
    print("  Failure Buckets:", summary["failureBuckets"])


if __name__ == "__main__":
    main()
