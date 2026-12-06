from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .address_schema import AddressSlot, AddressSpan

GAZETTEER_PATH = Path(__file__).resolve().parent.parent / "data" / "address_gazetteer.json"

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

        self._build_indices()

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
        if admin3_val and admin3_val.lower() in self.district_to_parents:
            candidates = self.district_to_parents[admin3_val.lower()]
            if admin2_val:
                matching = [c for c in candidates if c[2].lower() == admin2_val.lower()]
                if not matching:
                    valid_cities = sorted({c[2] for c in candidates})
                    conflicts.append(
                        f"ADMIN3/ADMIN2 冲突: '{admin3_val}' 属于 {valid_cities}，而非 '{admin2_val}'"
                    )
            elif len(candidates) == 1:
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

        return HierarchyVerificationResult(
            valid=(len(conflicts) == 0),
            conflicts=tuple(conflicts),
            inferred_missing=inferred,
            normalized_slots=normalized,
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
