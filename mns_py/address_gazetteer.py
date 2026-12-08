from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .address_schema import AddressSlot, AddressSpan

GAZETTEER_PATH = Path(__file__).resolve().parent.parent / "data" / "address_gazetteer.json"
CN_ADCODE_PATH = Path(__file__).resolve().parent.parent / "data" / "cn_adcode_registry.json"

_POSTCODE_PATTERNS: Dict[str, re.Pattern[str]] = {
    "CN": re.compile(r"^\d{6}$"),
    "TW": re.compile(r"^\d{3}(\d{2,3})?$"),
    "HK": re.compile(r"^(999077)?$"),
    "MO": re.compile(r"^(999078)?$"),
    "US": re.compile(r"^\d{5}(-\d{4})?$"),
    "UK": re.compile(r"^[A-Z]{1,2}\d[A-Z\d]?\s?\d[A-Z]{2}$", re.IGNORECASE),
    "CA": re.compile(r"^[A-Z]\d[A-Z]\s?\d[A-Z]\d$", re.IGNORECASE),
    "AU": re.compile(r"^\d{4}$"),
}

_COUNTRY_CODE_MAP: Dict[str, str] = {
    "中国": "CN",
    "中國": "CN",
    "china": "CN",
    "cn": "CN",
    "台湾": "TW",
    "台灣": "TW",
    "臺灣": "TW",
    "taiwan": "TW",
    "tw": "TW",
    "香港": "HK",
    "hk": "HK",
    "hong kong": "HK",
    "澳门": "MO",
    "澳門": "MO",
    "mo": "MO",
    "macau": "MO",
    "usa": "US",
    "us": "US",
    "united states": "US",
    "uk": "UK",
    "united kingdom": "UK",
    "canada": "CA",
    "ca": "CA",
    "australia": "AU",
    "au": "AU",
}


@dataclass(frozen=True)
class HierarchyVerificationResult:
    valid: bool
    conflicts: Tuple[str, ...]
    inferred_missing: Dict[str, str]
    normalized_slots: Dict[str, str]
    adcode: Optional[str] = None
    adcode_level: Optional[str] = None
    disambiguation_source: Optional[str] = None
    adcode_candidates: Tuple[str, ...] = ()


class AddressGazetteer:
    """
    Multilingual Address Gazetteer & Administrative Hierarchy Verifier (M2).
    Backed by `data/address_gazetteer.json` (shared single-source-of-truth with TypeScript).
    """

    def __init__(self, raw: Dict[str, Any]) -> None:
        self.raw = raw
        self.version: str = str(raw.get("version", "mns.gazetteer.v1"))

        self.zh_hans_prov_abbr: Dict[str, str] = dict(raw["zh_hans"]["province_abbreviations"])
        self.en_state_abbr: Dict[str, str] = dict(raw["en"]["state_abbreviations"])
        self.en_road_abbr: Dict[str, str] = dict(raw["en"]["road_abbreviations"])
        self.en_unit_abbr: Dict[str, str] = dict(raw["en"]["unit_abbreviations"])

        # Bidirectional HK bilingual road map
        self.hk_zh_to_en_road: Dict[str, str] = dict(raw["zh_hant"]["hk_bilingual_roads"])
        self.hk_en_to_zh_road: Dict[str, str] = {
            v.lower(): k for k, v in self.hk_zh_to_en_road.items()
        }

        # Hierarchy indices:
        # city_to_parent[city_lower] -> (country, admin1, canonical_admin2)
        self.city_to_parent: Dict[str, Tuple[str, str, str]] = {}
        # district_to_parents[district_lower] -> list of (country, admin1, admin2, postcode)
        self.district_to_parents: Dict[str, List[Tuple[str, str, str, str]]] = {}
        # postcode_to_region[pc_upper] -> (country, admin1, admin2)
        self.postcode_to_region: Dict[str, Tuple[str, str, str]] = {}

        # P0.1 GB/T 2260 China adcode & homonym disambiguation indices
        self.cn_adcode_raw: Dict[str, Any] = self._load_cn_adcode_raw()
        self.direct_town_cities: set[str] = set(self.cn_adcode_raw.get("directTownCities", []))
        self.provincial_counties: set[str] = set(self.cn_adcode_raw.get("provincialCounties", []))
        self.cn_province_adcode: Dict[str, Tuple[str, str]] = {}
        self.cn_city_adcode: Dict[str, Tuple[str, str, str]] = {}
        # (prov, city, dist, adcode, postcode_prefix4, area_code)
        self.cn_district_adcodes: Dict[str, List[Tuple[str, str, str, str, str, str]]] = {}
        self.cn_area_code_to_cities: Dict[str, List[Tuple[str, str, str]]] = {}
        self.cn_postcode_prefix_to_cities: Dict[str, List[Tuple[str, str, str]]] = {}
        # Prefix-matching lookup sets for Step 3 CJK administrative boundary guard
        self.cn_prov_full_names: Tuple[str, ...] = ()
        self.cn_prov_short_names: Tuple[str, ...] = ()
        self.cn_prov_abbr_names: Tuple[str, ...] = ()
        self.cn_cities_by_prov: Dict[str, Tuple[str, ...]] = {}
        self.cn_all_city_names: Tuple[str, ...] = ()
        self.cn_dists_by_city: Dict[str, Tuple[str, ...]] = {}
        self.cn_prov_counties_by_prov: Dict[str, Tuple[str, ...]] = {}
        self.cn_all_dist_names: Tuple[str, ...] = ()

        self._build_indices()

    @staticmethod
    def _load_cn_adcode_raw() -> Dict[str, Any]:
        if CN_ADCODE_PATH.exists():
            with CN_ADCODE_PATH.open("r", encoding="utf-8") as fh:
                return json.load(fh)
        return {}

    def _build_indices(self) -> None:
        # 1. zh_hans
        for reg in self.raw["zh_hans"]["regions"]:
            c = reg["country"]
            a1 = reg["admin1"]
            a2 = reg["admin2"]
            self.city_to_parent[a2.lower()] = (c, a1, a2)
            if reg.get("admin2_short"):
                self.city_to_parent[reg["admin2_short"].lower()] = (c, a1, a2)
            for dist in reg["districts"]:
                a3 = dist["admin3"]
                pc = dist["postcode"]
                self.district_to_parents.setdefault(a3.lower(), []).append((c, a1, a2, pc))
                self.postcode_to_region[pc.upper()] = (c, a1, a2)

        # 2. zh_hant (TW / HK / MO)
        for reg in self.raw["zh_hant"]["regions"]:
            c = reg["country"]
            a1 = reg["admin1"]
            a2 = reg["admin2"]
            self.city_to_parent[a2.lower()] = (c, a1, a2)
            for dist in reg["districts"]:
                a3 = dist["admin3"]
                pc = dist["postcode"]
                self.district_to_parents.setdefault(a3.lower(), []).append((c, a1, a2, pc))
                if pc not in ("999077", "999078"):
                    self.postcode_to_region[pc.upper()] = (c, a1, a2)

        # 3. en (US / UK / CA / AU)
        for reg in self.raw["en"]["regions"]:
            c = reg["country"]
            a1 = reg["admin1"]
            a1_full = reg["admin1_full"]
            a2 = reg["admin2"]
            self.city_to_parent[a2.lower()] = (c, a1_full, a2)
            for pc in reg["postcodes"]:
                self.postcode_to_region[pc.upper()] = (c, a1_full, a2)
                # Also index 5-digit prefix for US ZIP+4
                if "-" in pc:
                    self.postcode_to_region[pc.split("-")[0].upper()] = (c, a1_full, a2)

        # 4. P0.1 GB/T 2260 China adcode & homonym disambiguation registry
        prov_full_list: List[str] = []
        prov_short_list: List[str] = []
        prov_abbr_list: List[str] = []
        for prov_name, pinfo in self.cn_adcode_raw.get("provinces", {}).items():
            code = str(pinfo["adcode"])
            self.cn_province_adcode[prov_name] = (prov_name, code)
            prov_full_list.append(prov_name)
            if pinfo.get("short"):
                self.cn_province_adcode[pinfo["short"]] = (prov_name, code)
                self.zh_hans_prov_abbr.setdefault(pinfo["short"], prov_name)
                prov_short_list.append(str(pinfo["short"]))
            if pinfo.get("abbr"):
                self.cn_province_adcode[pinfo["abbr"]] = (prov_name, code)
                self.zh_hans_prov_abbr.setdefault(pinfo["abbr"], prov_name)
                prov_abbr_list.append(str(pinfo["abbr"]))

        # Traditional Chinese aliases for HK / MO / TW
        for trad_k, simp_p, code in (
            ("香港特別行政區", "香港特别行政区", "810000"),
            ("香港島", "香港特别行政区", "810000"),
            ("九龍", "香港特别行政区", "810000"),
            ("新界", "香港特别行政区", "810000"),
            ("澳門特別行政區", "澳门特别行政区", "820000"),
            ("澳門", "澳门特别行政区", "820000"),
            ("台灣省", "台湾省", "710000"),
            ("台灣", "台湾省", "710000"),
            ("臺灣省", "台湾省", "710000"),
            ("臺灣", "台湾省", "710000"),
        ):
            self.cn_province_adcode.setdefault(trad_k, (simp_p, code))

        cities_by_prov_tmp: Dict[str, set[str]] = {}
        all_cities_tmp: set[str] = set()
        for cinfo in self.cn_adcode_raw.get("cities", []):
            prov = str(cinfo["province"])
            city = str(cinfo["city"])
            code = str(cinfo["adcode"])
            self.cn_city_adcode[city] = (prov, city, code)
            if city.endswith("市") and len(city) >= 3:
                self.cn_city_adcode.setdefault(city[:-1], (prov, city, code))
                self.city_to_parent.setdefault(city[:-1].lower(), ("中国", prov, city))
            self.city_to_parent.setdefault(city.lower(), ("中国", prov, city))
            cities_by_prov_tmp.setdefault(prov, set()).add(city)
            all_cities_tmp.add(city)
            for ac in cinfo.get("areaCodes", []):
                self.cn_area_code_to_cities.setdefault(str(ac), []).append((prov, city, code))
            for pref in cinfo.get("postcodePrefixes", []):
                self.cn_postcode_prefix_to_cities.setdefault(str(pref), []).append((prov, city, code))

        dists_by_city_tmp: Dict[str, set[str]] = {}
        prov_counties_by_prov_tmp: Dict[str, set[str]] = {}
        all_dists_tmp: set[str] = set()
        for dinfo in self.cn_adcode_raw.get("districts", []):
            prov = str(dinfo["province"])
            city = str(dinfo["city"])
            dist = str(dinfo["district"])
            code = str(dinfo["adcode"])
            pc_pref = str(dinfo.get("postcodePrefix", ""))
            ac_str = str(dinfo.get("areaCode", ""))
            self.cn_district_adcodes.setdefault(dist, []).append((prov, city, dist, code, pc_pref, ac_str))
            all_dists_tmp.add(dist)
            if city:
                dists_by_city_tmp.setdefault(f"{prov}|{city}", set()).add(dist)
                dists_by_city_tmp.setdefault(city, set()).add(dist)
            else:
                prov_counties_by_prov_tmp.setdefault(prov, set()).add(dist)

        self.cn_prov_full_names = tuple(sorted(set(prov_full_list), key=len, reverse=True))
        self.cn_prov_short_names = tuple(sorted(set(prov_short_list), key=len, reverse=True))
        self.cn_prov_abbr_names = tuple(sorted(set(prov_abbr_list), key=len, reverse=True))
        self.cn_cities_by_prov = {
            k: tuple(sorted(v, key=len, reverse=True)) for k, v in cities_by_prov_tmp.items()
        }
        self.cn_all_city_names = tuple(sorted(all_cities_tmp, key=len, reverse=True))
        self.cn_dists_by_city = {
            k: tuple(sorted(v, key=len, reverse=True)) for k, v in dists_by_city_tmp.items()
        }
        self.cn_prov_counties_by_prov = {
            k: tuple(sorted(v, key=len, reverse=True)) for k, v in prov_counties_by_prov_tmp.items()
        }
        self.cn_all_dist_names = tuple(sorted(all_dists_tmp, key=len, reverse=True))

    def match_cn_admin_prefix(self, text: str, start: int) -> List[Tuple[AddressSlot, int, int, str]]:
        """
        Deterministic longest-match of CN GB/T 2260 administrative prefix starting at `start`.
        Handles all 8 Chinese administrative forms:
          - Ordinary prefecture cities (ADMIN1 + ADMIN2 + ADMIN3)
          - 4 Municipalities (北京市/北京 -> ADMIN2 + ADMIN3)
          - 4 Direct-town cities (中山市/东莞市/儋州市/嘉峪关市 -> ADMIN1 + ADMIN2, no ADMIN3)
          - Provincial-administered counties (湖北省仙桃市/河南省济源市 -> ADMIN1 + ADMIN3, no ADMIN2)
          - Autonomous prefectures/leagues/regions/autonomous counties/flags/special/forestry districts
          - Province abbreviations (粤/苏/川/新) ONLY when immediately followed by a valid child city/county
        """
        n = len(text)
        if start >= n:
            return []
        pos = start
        muni_set = ("北京市", "天津市", "上海市", "重庆市")
        muni_short = {"北京": "北京市", "天津": "天津市", "上海": "上海市", "重庆": "重庆市"}
        matched: List[Tuple[AddressSlot, int, int, str]] = []
        matched_prov: Optional[str] = None
        matched_city: Optional[str] = None

        # 1. Check Municipality at pos (maps to ADMIN2 per MNS 2.0 canonical schema)
        for m_full in muni_set:
            if text.startswith(m_full, pos):
                matched.append(("ADMIN2", pos, pos + len(m_full), m_full))
                matched_prov = m_full
                matched_city = m_full
                pos += len(m_full)
                break
        if matched_city is None:
            for m_sh, m_full in muni_short.items():
                if text.startswith(m_sh, pos):
                    after = pos + len(m_sh)
                    # Only treat short municipality name if followed by one of its districts
                    cands = self.cn_dists_by_city.get(m_full, ())
                    if any(text.startswith(d, after) for d in cands):
                        matched.append(("ADMIN2", pos, after, m_sh))
                        matched_prov = m_full
                        matched_city = m_full
                        pos = after
                        break

        # 2. Check Province full / short / abbr name (excluding municipalities handled above)
        if matched_prov is None:
            for p_full in self.cn_prov_full_names:
                if p_full in muni_set or p_full in ("香港特别行政区", "澳门特别行政区", "台湾省"):
                    continue
                if text.startswith(p_full, pos):
                    matched.append(("ADMIN1", pos, pos + len(p_full), p_full))
                    matched_prov = p_full
                    pos += len(p_full)
                    break

        if matched_prov is None:
            for p_sh in self.cn_prov_short_names:
                if p_sh in muni_short or p_sh in ("香港", "澳门", "台湾"):
                    continue
                if text.startswith(p_sh, pos):
                    p_canon = self.cn_province_adcode[p_sh][0]
                    after = pos + len(p_sh)
                    # Require a valid child city or provincial county right after short province name
                    child_cities = self.cn_cities_by_prov.get(p_canon, ())
                    child_pcounties = self.cn_prov_counties_by_prov.get(p_canon, ())
                    if any(text.startswith(c, after) for c in child_cities) or any(
                        text.startswith(pc, after) for pc in child_pcounties
                    ):
                        matched.append(("ADMIN1", pos, after, p_sh))
                        matched_prov = p_canon
                        pos = after
                        break

        if matched_prov is None:
            for p_ab in self.cn_prov_abbr_names:
                if p_ab in ("京", "津", "沪", "渝", "港", "澳", "台"):
                    continue
                if text.startswith(p_ab, pos):
                    p_canon = self.cn_province_adcode[p_ab][0]
                    after = pos + len(p_ab)
                    child_cities = self.cn_cities_by_prov.get(p_canon, ())
                    child_pcounties = self.cn_prov_counties_by_prov.get(p_canon, ())
                    if any(text.startswith(c, after) for c in child_cities) or any(
                        text.startswith(pc, after) for pc in child_pcounties
                    ):
                        matched.append(("ADMIN1", pos, after, p_ab))
                        matched_prov = p_canon
                        pos = after
                        break

        # 3. Check Provincial-Administered County (B4: ADMIN1 + ADMIN3, NO ADMIN2)
        if matched_prov is not None and matched_city is None:
            pcounties = self.cn_prov_counties_by_prov.get(matched_prov, ())
            for pc in pcounties:
                if text.startswith(pc, pos):
                    matched.append(("ADMIN3", pos, pos + len(pc), pc))
                    return matched

        # 4. Check City / Autonomous Prefecture / League / Region (ADMIN2)
        if matched_city is None:
            city_pool = (
                self.cn_cities_by_prov.get(matched_prov, ())
                if matched_prov is not None
                else self.cn_all_city_names
            )
            for c_name in city_pool:
                if c_name in muni_set:
                    continue
                if text.startswith(c_name, pos):
                    matched.append(("ADMIN2", pos, pos + len(c_name), c_name))
                    matched_city = c_name
                    if matched_prov is None:
                        matched_prov = self.cn_city_adcode[c_name][0]
                    pos += len(c_name)
                    break

        # 5. Check District / County / County-level City / Flag / Special / Forestry District (ADMIN3)
        #    Skip ADMIN3 if matched_city is a direct-town city (中山/东莞/儋州/嘉峪关)
        if matched_city is not None and matched_city not in self.direct_town_cities:
            key = f"{matched_prov}|{matched_city}" if matched_prov else matched_city
            dist_pool = self.cn_dists_by_city.get(key) or self.cn_dists_by_city.get(matched_city, ())
            for d_name in dist_pool:
                if text.startswith(d_name, pos):
                    matched.append(("ADMIN3", pos, pos + len(d_name), d_name))
                    pos += len(d_name)
                    break
        elif matched_prov is None and matched_city is None:
            # Bare leading district (e.g. homonym disambiguation: 朝阳区建外街道...)
            for d_name in self.cn_all_dist_names:
                if len(d_name) >= 3 and text.startswith(d_name, pos):
                    matched.append(("ADMIN3", pos, pos + len(d_name), d_name))
                    break

        return matched

    def resolve_country_code(self, country_text: Optional[str]) -> Optional[str]:
        if not country_text:
            return None
        return _COUNTRY_CODE_MAP.get(country_text.strip().lower())

    def validate_postcode(self, postcode: str, country_hint: Optional[str] = None) -> bool:
        pc = postcode.strip()
        if not pc:
            return False
        code = self.resolve_country_code(country_hint) if country_hint else None
        if code and code in _POSTCODE_PATTERNS:
            return bool(_POSTCODE_PATTERNS[code].match(pc))
        return any(
            pat.match(pc)
            for k, pat in _POSTCODE_PATTERNS.items()
            if k not in ("HK", "MO")
        ) or pc in ("999077", "999078")

    def lookup_bilingual_road(self, road_name: str) -> Optional[str]:
        key = road_name.strip()
        if key in self.hk_zh_to_en_road:
            return self.hk_zh_to_en_road[key]
        return self.hk_en_to_zh_road.get(key.lower())

    def normalize_slot_value(self, slot: AddressSlot, value: str) -> str:
        val = value.strip()
        if not val:
            return val
        if slot == "ADMIN1":
            if val in self.zh_hans_prov_abbr:
                return self.zh_hans_prov_abbr[val]
            up = val.upper()
            if up in self.en_state_abbr:
                return self.en_state_abbr[up]
            return val
        if slot == "ADMIN2":
            parent = self.city_to_parent.get(val.lower())
            if parent:
                return parent[2]
            return val
        if slot == "ROAD":
            parts = val.split()
            if len(parts) >= 2:
                last = parts[-1]
                for abbr, full in self.en_road_abbr.items():
                    if last.lower() == abbr.lower():
                        return " ".join(parts[:-1] + [full])
            return val
        if slot == "UNIT":
            parts = val.split()
            if parts:
                out_parts = []
                for p in parts:
                    replaced = p
                    for abbr, full in self.en_unit_abbr.items():
                        if p.lower() == abbr.lower():
                            replaced = full
                            break
                    out_parts.append(replaced)
                return " ".join(out_parts)
            return val
        if slot == "POSTCODE":
            return val.upper()
        if slot == "RECIPIENT":
            val = re.sub(r"(?:转交|轉交|收)$", "", val).strip()
            return val
        if slot == "MOBILE":
            # Normalize extension connectors (转/轉/#/,/分机) to '-' and clean spaces around '-'
            norm = re.sub(r"\s*(?:分机|分機|转|轉|#|,)\s*", "-", val)
            norm = re.sub(r"\s*-\s*", "-", norm)
            norm = re.sub(r"^700-(\d|\*){8}-", lambda m: "700" + m.group(0)[4:], norm)
            return norm.strip()
        if slot == "LANDLINE":
            norm = re.sub(r"\s*(?:分机|分機|转|轉|#|ext\.?)\s*", "-", val, flags=re.IGNORECASE)
            norm = re.sub(r"\s*-\s*", "-", norm)
            return norm.strip()
        return val

    def verify_admin_hierarchy(self, spans: Sequence[AddressSpan]) -> HierarchyVerificationResult:
        """
        Verifies consistency across (COUNTRY, ADMIN1, ADMIN2, ADMIN3, POSTCODE) spans,
        detects administrative conflicts, infers missing parent slots, and normalizes values.
        """
        slot_map: Dict[str, str] = {}
        normalized: Dict[str, str] = {}
        for sp in spans:
            if sp.slot not in slot_map:
                slot_map[sp.slot] = sp.text.strip()
                normalized[sp.slot] = self.normalize_slot_value(sp.slot, sp.text)

        conflicts: List[str] = []
        inferred: Dict[str, str] = {}

        country_val = normalized.get("COUNTRY")
        admin1_val = normalized.get("ADMIN1")
        admin2_val = normalized.get("ADMIN2")
        admin3_val = normalized.get("ADMIN3")
        postcode_val = normalized.get("POSTCODE")

        # 1. Check postcode format
        if postcode_val and not self.validate_postcode(postcode_val, country_val):
            conflicts.append(
                f"POSTCODE 格式非法: '{postcode_val}' (country={country_val or 'auto'})"
            )

        # 2. Check ADMIN2 -> (COUNTRY, ADMIN1) consistency and infer missing parents
        if admin2_val and admin2_val.lower() in self.city_to_parent:
            exp_country, exp_a1, _ = self.city_to_parent[admin2_val.lower()]
            if admin1_val:
                norm_exp_a1 = self.normalize_slot_value("ADMIN1", exp_a1)
                if admin1_val.lower() != norm_exp_a1.lower():
                    conflicts.append(
                        f"ADMIN2/ADMIN1 冲突: '{admin2_val}' 属于 '{norm_exp_a1}'，而非 '{admin1_val}'"
                    )
            else:
                inferred["ADMIN1"] = exp_a1
            if country_val:
                c1 = self.resolve_country_code(country_val)
                c2 = self.resolve_country_code(exp_country)
                if c1 and c2 and c1 != c2:
                    conflicts.append(
                        f"ADMIN2/COUNTRY 冲突: '{admin2_val}' 属于 '{exp_country}'，而非 '{country_val}'"
                    )
            else:
                inferred["COUNTRY"] = exp_country

        # 3. Check ADMIN3 -> ADMIN2 consistency and infer missing parents when unambiguous
        cn_d_cands = self.cn_district_adcodes.get(admin3_val, []) if admin3_val else []
        is_cn_homonym = len(cn_d_cands) > 1
        if admin3_val and admin3_val.lower() in self.district_to_parents:
            candidates = self.district_to_parents[admin3_val.lower()]
            if admin2_val:
                matching = [c for c in candidates if c[2].lower() == admin2_val.lower()]
                if not matching and cn_d_cands:
                    matching = [c for c in cn_d_cands if c[1].lower() == admin2_val.lower()]
                if not matching:
                    valid_cities = sorted(
                        {c[2] for c in candidates} | {c[1] for c in cn_d_cands}
                    )
                    conflicts.append(
                        f"ADMIN3/ADMIN2 冲突: '{admin3_val}' 属于 {valid_cities}，而非 '{admin2_val}'"
                    )
            elif len(candidates) == 1 and not is_cn_homonym:
                c_exp, a1_exp, a2_exp, _ = candidates[0]
                inferred.setdefault("ADMIN2", a2_exp)
                if not admin1_val:
                    inferred.setdefault("ADMIN1", a1_exp)
                if not country_val:
                    inferred.setdefault("COUNTRY", c_exp)

        # 4. Check POSTCODE -> ADMIN2 consistency if postcode is known in gazetteer
        if postcode_val:
            pc_key = postcode_val.upper()
            if pc_key not in self.postcode_to_region and "-" in pc_key:
                pc_key = pc_key.split("-")[0]
            if pc_key in self.postcode_to_region:
                pc_c, pc_a1, pc_a2 = self.postcode_to_region[pc_key]
                if admin2_val and admin2_val.lower() != pc_a2.lower():
                    conflicts.append(
                        f"POSTCODE/ADMIN2 冲突: 邮编 '{postcode_val}' 对应 '{pc_a2}'，而非 '{admin2_val}'"
                    )
                if not admin2_val:
                    inferred.setdefault("ADMIN2", pc_a2)
                if not admin1_val:
                    inferred.setdefault("ADMIN1", pc_a1)
                if not country_val:
                    inferred.setdefault("COUNTRY", pc_c)

        # 5. P0.1 GB/T 2260 adcode resolution + homonym disambiguation (postcode prefix & landline area code)
        eff_a3 = admin3_val
        landline_val = normalized.get("LANDLINE")

        adcode: Optional[str] = None
        adcode_level: Optional[str] = None
        disambig_source: Optional[str] = None
        adcode_candidates: List[str] = []

        # Helper: lookup city candidates from 6-digit CN postcode prefix or CN landline area code
        pc_hint_cities: List[Tuple[str, str, str]] = []
        if postcode_val and re.match(r"^\d{6}$", postcode_val):
            pc_hint_cities = (
                self.cn_postcode_prefix_to_cities.get(postcode_val[:4])
                or self.cn_postcode_prefix_to_cities.get(postcode_val[:3])
                or []
            )
        area_hint_cities: List[Tuple[str, str, str]] = []
        if landline_val:
            m_ac = re.match(r"^(0\d{2,3})-", landline_val)
            if m_ac:
                area_hint_cities = self.cn_area_code_to_cities.get(m_ac.group(1), [])

        if eff_a3 and eff_a3 in self.cn_district_adcodes:
            d_cands = self.cn_district_adcodes[eff_a3]
            if admin2_val:
                hit = [c for c in d_cands if c[1] == admin2_val and (not admin1_val or c[0] == admin1_val)]
                if not hit:
                    hit = [c for c in d_cands if c[1] == admin2_val]
                if hit:
                    adcode = hit[0][3]
                    adcode_level = "ADMIN3"
                    disambig_source = "exact_hierarchy"
            else:
                filtered = d_cands
                if admin1_val:
                    by_p = [c for c in filtered if c[0] == admin1_val]
                    if len(by_p) == 1:
                        adcode, adcode_level, disambig_source = by_p[0][3], "ADMIN3", "exact_hierarchy"
                        if by_p[0][1]:
                            inferred.setdefault("ADMIN2", by_p[0][1])
                        inferred.setdefault("COUNTRY", "中国")
                if adcode is None and postcode_val and re.match(r"^\d{6}$", postcode_val):
                    pc4 = postcode_val[:4]
                    by_dpc = [c for c in filtered if c[4] and c[4] == pc4]
                    if len(by_dpc) == 1:
                        adcode, adcode_level, disambig_source = by_dpc[0][3], "ADMIN3", "postcode"
                        inferred["ADMIN1"] = by_dpc[0][0]
                        if by_dpc[0][1]:
                            inferred["ADMIN2"] = by_dpc[0][1]
                        inferred.setdefault("COUNTRY", "中国")
                if adcode is None and pc_hint_cities:
                    pc_city_names = {x[1] for x in pc_hint_cities}
                    by_pc = [c for c in filtered if c[1] in pc_city_names]
                    if len(by_pc) == 1:
                        adcode, adcode_level, disambig_source = by_pc[0][3], "ADMIN3", "postcode"
                        inferred["ADMIN1"] = by_pc[0][0]
                        if by_pc[0][1]:
                            inferred["ADMIN2"] = by_pc[0][1]
                        inferred.setdefault("COUNTRY", "中国")
                if adcode is None and landline_val:
                    m_ac_d = re.match(r"^(0\d{2,3})-", landline_val)
                    if m_ac_d:
                        by_dac = [c for c in filtered if c[5] and c[5] == m_ac_d.group(1)]
                        if len(by_dac) == 1:
                            adcode, adcode_level, disambig_source = by_dac[0][3], "ADMIN3", "landline_area_code"
                            inferred["ADMIN1"] = by_dac[0][0]
                            if by_dac[0][1]:
                                inferred["ADMIN2"] = by_dac[0][1]
                            inferred.setdefault("COUNTRY", "中国")
                if adcode is None and area_hint_cities:
                    ac_city_names = {x[1] for x in area_hint_cities}
                    by_ac = [c for c in filtered if c[1] in ac_city_names]
                    if len(by_ac) == 1:
                        adcode, adcode_level, disambig_source = by_ac[0][3], "ADMIN3", "landline_area_code"
                        inferred["ADMIN1"] = by_ac[0][0]
                        if by_ac[0][1]:
                            inferred["ADMIN2"] = by_ac[0][1]
                        inferred.setdefault("COUNTRY", "中国")
                if adcode is None:
                    if len(filtered) == 1:
                        adcode, adcode_level, disambig_source = filtered[0][3], "ADMIN3", "unique_district"
                        inferred.setdefault("ADMIN1", filtered[0][0])
                        if filtered[0][1]:
                            inferred.setdefault("ADMIN2", filtered[0][1])
                        inferred.setdefault("COUNTRY", "中国")
                    elif len(filtered) > 1:
                        disambig_source = "ambiguous"
                        adcode_candidates = [f"{c[3]}:{c[0]}/{c[1]}/{c[2]}" for c in filtered]

        if adcode is None and disambig_source != "ambiguous":
            eff_a2_final = admin2_val or inferred.get("ADMIN2")
            eff_a1_final = admin1_val or inferred.get("ADMIN1")
            if eff_a2_final and eff_a2_final in self.cn_city_adcode:
                prov_c, _city_c, code_c = self.cn_city_adcode[eff_a2_final]
                adcode = code_c
                adcode_level = "ADMIN2"
                disambig_source = "exact_hierarchy"
                if not admin1_val:
                    inferred.setdefault("ADMIN1", prov_c)
                if not country_val:
                    inferred.setdefault("COUNTRY", "中国")
            elif eff_a1_final and eff_a1_final in self.cn_province_adcode:
                _prov_p, code_p = self.cn_province_adcode[eff_a1_final]
                adcode = code_p
                adcode_level = "ADMIN1"
                disambig_source = "exact_hierarchy"
            elif eff_a2_final and eff_a2_final in self.cn_province_adcode:
                _prov_p, code_p = self.cn_province_adcode[eff_a2_final]
                adcode = code_p
                adcode_level = "ADMIN1"
                disambig_source = "exact_hierarchy"

        return HierarchyVerificationResult(
            valid=(len(conflicts) == 0),
            conflicts=tuple(conflicts),
            inferred_missing=inferred,
            normalized_slots=normalized,
            adcode=adcode,
            adcode_level=adcode_level,
            disambiguation_source=disambig_source,
            adcode_candidates=tuple(adcode_candidates),
        )

    def summary(self) -> Dict[str, int]:
        zh_hans_regions = self.raw["zh_hans"]["regions"]
        zh_hant_regions = self.raw["zh_hant"]["regions"]
        en_regions = self.raw["en"]["regions"]
        zh_hans_roads = sum(len(v) for v in self.raw["zh_hans"]["road_pools"].values())
        zh_hant_roads = sum(
            len(v)
            for sub in self.raw["zh_hant"]["road_pools"].values()
            for v in sub.values()
        )
        en_roads = sum(len(v) for v in self.raw["en"]["road_pools"].values())
        return {
            "zh_hans_cities": len(zh_hans_regions),
            "zh_hans_districts": sum(len(r["districts"]) for r in zh_hans_regions),
            "zh_hant_regions": len(zh_hant_regions),
            "zh_hant_districts": sum(len(r["districts"]) for r in zh_hant_regions),
            "en_cities": len(en_regions),
            "total_roads": zh_hans_roads + zh_hant_roads + en_roads,
            "hk_bilingual_roads": len(self.hk_zh_to_en_road),
            "postcode_entries": len(self.postcode_to_region),
        }


@lru_cache(maxsize=1)
def load_address_gazetteer() -> AddressGazetteer:
    with GAZETTEER_PATH.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return AddressGazetteer(raw)
