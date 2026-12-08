from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .address_ensemble import AddressInferenceStrategy, AddressMultiExpertEngine
from .address_gazetteer import (
    AddressGazetteer,
    HierarchyVerificationResult,
    load_address_gazetteer,
)
from .address_schema import (
    ADDRESS_SLOTS,
    AddressSlot,
    AddressSpan,
    AddressToken,
    ScriptProfile,
    bioes_to_spans,
    detect_script_profile,
    spans_to_bioes,
    tokenize_address,
)
from .address_tagger import AddressSequenceTagger

# Pure trailing delivery remark patterns (contacts/phones are now first-class neural slots!)
_TRAILING_NOISE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:（[^）]{2,40}）|\((?!\d{3}\))[^)]{2,40}\)|【[^】]{2,40}】|\[[^\]]{2,40}\])$"),
    re.compile(r"(?:\s*(?:备注|備註)\s*[:：].*)$"),
)

# Pass 3 multilingual phone & privacy-number boundary guards (ordered most-specific first)
_MOBILE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    # MIIT 700 privacy numbers (15-digit continuous, segmented, or with ext; masked supported)
    re.compile(
        r"(?<![0-9\*])(?:\+?86[\s-]?)?700(?:"
        r"-(?:\d|\*){8}(?:-|转|轉|#|,)(?:\d|\*){3,6}"
        r"|[\s-](?:\d|\*){4}[\s-](?:\d|\*){4}[\s-](?:\d|\*){4}"
        r"|-(?:\d|\*){4}-(?:\d|\*){4}"
        r"|(?:\d|\*){8}(?:(?:-|转|轉|#|,)(?:\d|\*){3,6})"
        r"|(?:\d|\*){12}"
        r")(?![0-9\*号號室栋棟楼樓弄米])"
    ),
    # 95013 privacy relay numbers (masked supported)
    re.compile(
        r"(?<![0-9\*])95013(?:-(?:\d|\*){4}-(?:\d|\*){4}|(?:\d|\*){8})(?![0-9\*号號室栋棟楼樓])"
    ),
    # CN 11-digit mobile + optional e-commerce virtual extension (- / 转 / # / , / 分机 + 3..6 digits/*)
    re.compile(
        r"(?<![0-9\*])(?:\+?86[\s-]?)?1[3-9](?:\d|\*)(?:[\s-]?(?:\d|\*){4}[\s-]?(?:\d|\*){4})"
        r"(?:(?:(?:-|转|轉|#|,|\s*分机\s*|\s*分機\s*)(?:\d|\*){3,6})(?![号號室栋棟楼樓弄]))?"
        r"(?![0-9\*号號室栋棟楼樓弄])"
    ),
    # Taiwan mobile (09xx-xxx-xxx / +886-9xx...)
    re.compile(
        r"(?<![0-9\*])(?:\+?886[\s-]?)?0?9(?:\d|\*){2}[\s-]?(?:\d|\*){3}[\s-]?(?:\d|\*){3}(?![0-9\*号號室])"
    ),
    # HK & Macau explicit mobile (+852 5/6/8/9..., +853 6...)
    re.compile(
        r"(?<![0-9\*])(?:\+852[\s-]?[5689](?:\d|\*){3}[\s-]?(?:\d|\*){4}|\+853[\s-]?6(?:\d|\*){3}[\s-]?(?:\d|\*){4})(?![0-9\*])"
    ),
    # UK (+44 7...) & AU (+61 4...) explicit mobile
    re.compile(
        r"(?<![0-9\*])(?:\+44[\s-]?7(?:\d|\*){3}[\s-]?(?:\d|\*){6}|\+61[\s-]?4(?:\d|\*){2}[\s-]?(?:\d|\*){3}[\s-]?(?:\d|\*){3})(?![0-9\*])"
    ),
)

_LANDLINE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    # 400 / 800 corporate hotlines (masked supported)
    re.compile(r"(?<![0-9\*])[48]00[\s-]?(?:\d|\*){3}[\s-]?(?:\d|\*){4}(?![0-9\*号號室栋棟楼樓弄])"),
    # CN / TW area-code landline + optional ext (- / 转 / # / ext.)
    re.compile(
        r"(?<![0-9\*])0\d{1,3}-(?:\d|\*){7,8}"
        r"(?:(?:(?:-|转|轉|#|ext\.?\s*)(?:\d|\*){2,5})(?![号號室栋棟楼樓]))?"
        r"(?![0-9\*号號室栋棟楼樓])",
        re.IGNORECASE,
    ),
    # HK (+852 2/3...) & Macau (+853 28...) landline
    re.compile(
        r"(?<![0-9\*])(?:\+852[\s-]?[23](?:\d|\*){3}[\s-]?(?:\d|\*){4}|\+853[\s-]?28(?:\d|\*){2}[\s-]?(?:\d|\*){4})(?![0-9\*])"
    ),
    # US / CA parenthesized phone (default -> LANDLINE)
    re.compile(
        r"(?<![0-9\*])(?:\+1[\s-]?)?\(\d{3}\)[\s-]?(?:\d|\*){3}[\s-]?(?:\d|\*){4}"
        r"(?:\s*(?:ext\.?|x)\s*\d{1,5})?(?![0-9\*])",
        re.IGNORECASE,
    ),
    # International +1 / +44 20 / +61 2/3/7/8 (default -> LANDLINE)
    re.compile(
        r"(?<![0-9\*])\+(?:1[\s-]?\d{3}[\s-]?(?:\d|\*){3}[\s-]?(?:\d|\*){4}|44[\s-]?20[\s-]?(?:\d|\*){4}[\s-]?(?:\d|\*){4}|61[\s-]?[2378][\s-]?(?:\d|\*){4}[\s-]?(?:\d|\*){4})"
        r"(?:\s*(?:ext\.?|x)\s*\d{1,5})?(?![0-9\*])",
        re.IGNORECASE,
    ),
)

_RECIPIENT_GEO_SUFFIXES: Tuple[str, ...] = (
    "省", "市", "区", "區", "县", "縣", "街道", "镇", "鎮", "路", "街", "道", "号", "號", "室", "楼", "樓", "栋", "棟", "座", "开发区", "工业园", "高新区",
)
_LABEL_PREFIX_RE = re.compile(
    r"^(?:收件人|收货人|收貨人|联系人|聯絡人|收件姓名|姓名|手机号码|手機號碼|手机号|手機號|联系电话|聯繫電話|联系方式|聯繫方式|手机|手機|电话|電話|固话|固話|座机|座機|所在地区|所在地區|收货地区|收貨地區|省市区|省市區|地区|地區|详细地址|詳細地址|收货地址|收貨地址|街道地址|联系地址|地址|邮政编码|郵政編碼|邮编|郵編|Tel|Phone|Mobile|Attn|c/o)\s*[:：]?\s*",
    re.IGNORECASE,
)

# E-commerce multi-line / key-value form keys (requires explicit colon : / ：)
_FORM_KEY_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s,，;；]))"
    r"(收件人|收货人|收貨人|联系人|聯絡人|收件姓名|姓名|"
    r"手机号码|手機號碼|手机号|手機號|联系电话|聯繫電話|联系方式|聯繫方式|手机|手機|电话|電話|固话|固話|座机|座機|"
    r"所在地区|所在地區|收货地区|收貨地區|省市区|省市區|地区|地區|"
    r"详细地址|詳細地址|收货地址|收貨地址|街道地址|联系地址|地址|"
    r"邮政编码|郵政編碼|邮编|郵編)\s*[:：]"
)
_FORM_KEY_KIND_MAP: Dict[str, str] = {
    **{k: "RECIPIENT" for k in ("收件人", "收货人", "收貨人", "联系人", "聯絡人", "收件姓名", "姓名")},
    **{k: "PHONE" for k in ("手机号码", "手機號碼", "手机号", "手機號", "联系电话", "聯繫電話", "联系方式", "聯繫方式", "手机", "手機", "电话", "電話", "固话", "固話", "座机", "座機")},
    **{k: "REGION" for k in ("所在地区", "所在地區", "收货地区", "收貨地區", "省市区", "省市區", "地区", "地區")},
    **{k: "DETAIL" for k in ("详细地址", "詳細地址", "收货地址", "收貨地址", "街道地址", "联系地址", "地址")},
    **{k: "POSTCODE" for k in ("邮政编码", "郵政編碼", "邮编", "郵編")},
}


def _mask_form_keys_1to1(text: str) -> Tuple[str, List[Tuple[str, int, int]]]:
    """
    Replaces explicit e-commerce form keys (e.g. '收件人：', '手机号码：', '所在地区：', '详细地址：')
    with equal-length spaces (1:1 offset preservation) and returns semantic value-range hints.
    """
    matches = list(_FORM_KEY_RE.finditer(text))
    if not matches:
        return text, []
    chars = list(text)
    hints: List[Tuple[str, int, int]] = []
    for idx, m in enumerate(matches):
        ks, ke = m.span()
        for p in range(ks, ke):
            chars[p] = " "
        kind = _FORM_KEY_KIND_MAP.get(m.group(1), "DETAIL")
        next_limit = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        nl_pos = text.find("\n", ke, next_limit)
        ve = nl_pos if nl_pos != -1 else next_limit
        hints.append((kind, ke, ve))
    return "".join(chars), hints

_EN_UNIT_WORDS = frozenset({"apt", "apt.", "suite", "ste", "ste.", "unit", "flat", "fl", "fl.", "rm", "bldg", "block", "tower"})
_EN_ROAD_SUFFIXES = frozenset({"st", "st.", "street", "ave", "ave.", "avenue", "rd", "rd.", "road", "blvd", "blvd.", "boulevard", "dr", "dr.", "drive", "ln", "ln.", "lane", "pkwy", "parkway", "pl", "way"})
_EN_UPPER_KEEP = frozenset({
    "ny", "ca", "wa", "tx", "ma", "il", "fl", "co", "on", "bc", "qc", "nsw", "vic", "qld",
    "usa", "us", "uk", "au", "hk", "tw", "cn",
})

_CJK_ZONE_SUFFIXES: Tuple[str, ...] = (
    "经济技术开发区",
    "高新技术开发区",
    "高新产业开发区",
    "经济开发区",
    "蔬菜批发市场",
    "水产批发市场",
    "农贸批发市场",
    "工業園區",
    "產業園區",
    "科技園區",
    "工业园区",
    "产业园区",
    "科技园区",
    "批发市场",
    "批發市場",
    "农贸市场",
    "農貿市場",
    "蔬菜市场",
    "水产市场",
    "建材市场",
    "综合市场",
    "交易市场",
    "商业广场",
    "购物中心",
    "物流中心",
    "開發區",
    "高新區",
    "經開區",
    "保稅區",
    "自貿區",
    "示範區",
    "开发区",
    "高新区",
    "经开区",
    "保税区",
    "自贸区",
    "示范区",
    "工業園",
    "產業園",
    "科技園",
    "創業園",
    "物流園",
    "工业园",
    "产业园",
    "科技园",
    "创业园",
    "物流园",
    "商贸城",
    "装饰城",
    "建材城",
    "汽配城",
    "市场",
    "市場",
)
_CJK_ZONE_BARE_SET = frozenset(_CJK_ZONE_SUFFIXES)
_CJK_ROAD_SUFFIXES: Tuple[str, ...] = (
    "大道", "大街", "公路", "胡同", "路", "街", "道", "巷", "弄", "段",
)
_CJK_NON_ZONE_PREFIX_ENDINGS: Tuple[str, ...] = (
    "省", "市", "区", "區", "县", "縣", "镇", "鎮", "乡", "鄉",
    "道", "路", "街", "巷", "弄", "号", "號", "室", "楼", "樓", "栋", "棟", "座", "村",
)
_CJK_COUNTY_SUFFIXES: Tuple[str, ...] = ("市", "县", "縣", "区", "區", "旗")


@dataclass(frozen=True)
class AddressReasoningStep:
    step_id: str
    step_name: str
    executor_id: str
    passed: bool
    confidence: float
    backtracked: bool
    duration_ms: float
    summary: str
    warnings: Tuple[str, ...] = ()


@dataclass(frozen=True)
class AddressReasoningTrace:
    steps: Tuple[AddressReasoningStep, ...]
    backtrack_count: int
    failed_experts: Tuple[str, ...]
    total_expert_calls: int
    total_latency_ms: float


@dataclass
class AddressCotResult:
    raw_text: str
    normalized_text: str
    core_text: str
    script_profile: ScriptProfile
    tokens: List[AddressToken]
    tags: List[str]
    spans: List[AddressSpan]
    fields: Dict[str, List[str]]
    standardized_fields: Dict[str, str]
    inferred_fields: Dict[str, str]
    bilingual_road_alt: Optional[str]
    hierarchy_verification: HierarchyVerificationResult
    trace: AddressReasoningTrace


def _to_halfwidth_1to1(text: str) -> str:
    """Length-preserving full-width ASCII -> half-width normalization."""
    out: List[str] = []
    for ch in text:
        code = ord(ch)
        if code == 0x3000:
            out.append(" ")
        elif 0xFF01 <= code <= 0xFF5E:
            # Preserve Chinese full-width brackets （） used for noise detection
            if ch in ("（", "）"):
                out.append(ch)
            else:
                out.append(chr(code - 0xFEE0))
        else:
            out.append(ch)
    return "".join(out)


def _repair_typos_1to1(text: str) -> Tuple[str, List[str]]:
    """Length-preserving morphological typo canonicalization for Chinese address suffixes."""
    repaired = text
    fixes: List[str] = []
    for wrong, right in (("街到", "街道"), ("大到", "大道")):
        if wrong in repaired:
            repaired = repaired.replace(wrong, right)
            fixes.append(f"{wrong}->{right}")
    # Context-safe single-char suffix typos (after digit: 3冻 -> 3栋, 18豪 -> 18号; CJK+录+digit -> 路)
    new_repaired, n1 = re.subn(r"([0-9A-Za-z])冻", r"\1栋", repaired)
    if n1:
        fixes.append("冻->栋")
        repaired = new_repaired
    new_repaired, n2 = re.subn(r"([0-9])豪", r"\1号", repaired)
    if n2:
        fixes.append("豪->号")
        repaired = new_repaired
    new_repaired, n3 = re.subn(r"([\u4e00-\u9fff])录([0-9])", r"\1路\2", repaired)
    if n3:
        fixes.append("录->路")
        repaired = new_repaired
    return repaired, fixes


def _normalize_en_case_1to1(text: str) -> Tuple[str, bool]:
    """
    If an English-only segment is ALL-UPPER or all-lower, restores length-preserving
    canonical casing (keeping 2-3 letter state/country codes & postcode tokens uppercase,
    Title-casing other alpha words) so case-sensitive neural features stay aligned.
    """
    letters = [c for c in text if ("A" <= c <= "Z") or ("a" <= c <= "z")]
    if len(letters) < 6:
        return text, False
    all_upper = all("A" <= c <= "Z" for c in letters)
    all_lower = all("a" <= c <= "z" for c in letters)
    if not (all_upper or all_lower):
        return text, False

    def _repl(match: re.Match[str]) -> str:
        w = match.group(0)
        low = w.lower()
        if low in _EN_UPPER_KEEP:
            return w.upper()
        # Keep UK/CA postcode-like alphanumeric chunks uppercase (handled by surrounding digit check)
        start, end = match.span()
        prev_d = start > 0 and text[start - 1].isdigit()
        next_d = end < len(text) and text[end].isdigit()
        if prev_d or next_d:
            return w.upper()
        return w[0].upper() + w[1:].lower()

    fixed = re.sub(r"[A-Za-z]+", _repl, text)
    return fixed, True


def _extract_trailing_noise_span(text: str) -> Tuple[str, Optional[Tuple[int, int]]]:
    """Detects a trailing contact/phone/bracket remark while preserving exact raw offsets."""
    cur_end = len(text)
    found_start: Optional[int] = None
    # Iteratively peel trailing noise segments (usually 1)
    for _ in range(2):
        sub = text[:cur_end].rstrip()
        matched = False
        for pat in _TRAILING_NOISE_PATTERNS:
            m = pat.search(sub)
            if m and m.start() >= 4:
                # Trim leading whitespace from the noise span start
                ns = m.start()
                while ns < len(sub) and sub[ns].isspace():
                    ns += 1
                if ns < len(sub):
                    found_start = ns
                    cur_end = ns
                    matched = True
                    break
        if not matched:
            break
    if found_start is None:
        return text, None
    core_end = found_start
    while core_end > 0 and text[core_end - 1].isspace():
        core_end -= 1
    return text[:core_end], (found_start, len(text.rstrip()))


class AddressCotExecutor:
    """
    M4 4-Step Structured Chain-of-Thought Executor for Multilingual Address Parsing:
      - Step 1 (`step_1_normalize_denoise`): Full-width -> half-width, 1-to-1 typo repair,
        English ALL-CAPS/lower normalization, trailing noise isolation, and clean script profiling.
      - Step 2 (`step_2_draft_tagging`): Sparse multi-expert neural draft via M3 `AddressMultiExpertEngine`.
      - Step 3 (`step_3_verify_repair_backtrack`): Administrative hierarchy & postcode verification;
        automatic step-level backtracking to fallback expert on conflict/low-confidence;
        gazetteer-guided residual boundary & slot repair + missing parent inference.
      - Step 4 (`step_4_standardize_output`): Standardized JSON fields, bilingual road lookup,
        and complete auditable `AddressReasoningTrace`.
    """

    def __init__(
        self,
        engine: AddressMultiExpertEngine,
        gazetteer: Optional[AddressGazetteer] = None,
        *,
        draft_strategy: AddressInferenceStrategy = "top2_gating",
        confidence_threshold: float = 0.62,
        enable_step1_denoise: bool = True,
        enable_step3_repair: bool = True,
        enable_step3_backtrack: bool = True,
    ) -> None:
        self.engine = engine
        self.gazetteer = gazetteer or load_address_gazetteer()
        self.draft_strategy = draft_strategy
        self.confidence_threshold = confidence_threshold
        self.enable_step1_denoise = enable_step1_denoise
        self.enable_step3_repair = enable_step3_repair
        self.enable_step3_backtrack = enable_step3_backtrack

        # Build fast gazetteer token-match tables for Step 3 residual boundary repair
        self._known_admin1: Set[str] = set()
        self._known_admin2: Set[str] = set()
        self._known_admin3: Set[str] = set()
        self._known_countries: Set[str] = set()
        self._en_admin1_set: Set[str] = set()
        self._en_admin2_set: Set[str] = set()
        self._en_country_set: Set[str] = set()
        self._build_gazetteer_sets()

    def _build_gazetteer_sets(self) -> None:
        raw = self.gazetteer.raw
        for r in raw["zh_hans"]["regions"]:
            self._known_countries.add(r["country"])
            self._known_admin1.add(r["admin1"])
            self._known_admin1.add(r["admin1_short"])
            self._known_admin2.add(r["admin2"])
            self._known_admin2.add(r["admin2_short"])
            for d in r["districts"]:
                self._known_admin3.add(d["admin3"])
        for r in raw["zh_hant"]["regions"]:
            self._known_countries.add(r["country"])
            self._known_admin1.add(r["admin1"])
            self._known_admin2.add(r["admin2"])
            for d in r["districts"]:
                self._known_admin3.add(d["admin3"])
        for r in raw["en"]["regions"]:
            self._en_country_set.add(r["country"].lower())
            self._en_country_set.add(r["country_alt"].lower())
            self._en_admin1_set.add(r["admin1"].lower())
            self._en_admin1_set.add(r["admin1_full"].lower())
            self._en_admin2_set.add(r["admin2"].lower())
        for abbr in raw["en"]["state_abbreviations"]:
            self._en_admin1_set.add(abbr.lower())
        for full in raw["en"]["state_abbreviations"].values():
            self._en_admin1_set.add(full.lower())

    def _run_draft_on_core(
        self,
        raw_text: str,
        norm_text: str,
        core_text: str,
        noise_span: Optional[Tuple[int, int]],
        strategy: AddressInferenceStrategy,
        forced_expert_id: Optional[str] = None,
    ) -> Tuple[List[AddressToken], List[str], List[AddressSpan], float, List[str], int]:
        all_tokens = tokenize_address(raw_text)
        if forced_expert_id is not None:
            exp = self.engine.experts[forced_expert_id]
            core_res = exp.parse(core_text, use_viterbi=True)
            core_tags = core_res.tags
            core_conf = core_res.avg_confidence
            sel_experts = [forced_expert_id]
            calls = 1
        else:
            core_res = self.engine.predict(core_text, strategy=strategy, use_viterbi=True)
            core_tags = core_res.tags
            core_conf = core_res.avg_confidence
            sel_experts = core_res.selected_experts
            calls = core_res.expert_calls

        # Merge core tags + Step 1 noise tags aligned 1:1 by exact character offsets with raw_text tokens
        core_tokens = tokenize_address(core_text)
        if len(core_tags) == len(core_tokens):
            offset_to_tag = {
                (tk.start, tk.end): tg for tk, tg in zip(core_tokens, core_tags)
            }
            merged_tags = [offset_to_tag.get((tk.start, tk.end), "O") for tk in all_tokens]
            if noise_span is not None:
                ns_st, ns_ed = noise_span
                noise_idxs = [
                    i for i, tk in enumerate(all_tokens) if tk.start >= ns_st and tk.end <= ns_ed
                ]
                if len(noise_idxs) == 1:
                    merged_tags[noise_idxs[0]] = "S-POI_NOISE"
                elif len(noise_idxs) >= 2:
                    merged_tags[noise_idxs[0]] = "B-POI_NOISE"
                    for ni in noise_idxs[1:-1]:
                        merged_tags[ni] = "I-POI_NOISE"
                    merged_tags[noise_idxs[-1]] = "E-POI_NOISE"
        else:
            full_res = self.engine.predict(norm_text, strategy=strategy, use_viterbi=True)
            merged_tags = list(full_res.tags)
            core_conf = full_res.avg_confidence
            sel_experts = full_res.selected_experts
            calls = full_res.expert_calls

        spans = bioes_to_spans(raw_text, all_tokens, merged_tags)
        return all_tokens, merged_tags, spans, core_conf, sel_experts, calls

    def _repair_spans_with_gazetteer(
        self,
        raw_text: str,
        norm_text: str,
        tokens: Sequence[AddressToken],
        spans: Sequence[AddressSpan],
        profile: ScriptProfile,
        form_key_hints: Sequence[Tuple[str, int, int]] = (),
    ) -> Tuple[List[AddressSpan], List[str]]:
        """
        Gazetteer-guided residual boundary & slot repair (Step 3):
          1. Splits merged CJK `ADMIN2+ADMIN3` spans (e.g. `新界荃灣區` -> `ADMIN2: 新界` + `ADMIN3: 荃灣區`)
             and fixes mislabeled `ADMIN2` + `ADMIN3` boundaries (e.g. Macau `氹仔` + `嘉模堂區`).
          2. For `en` / `mixed` addresses, aligns misclassified known gazetteer `ADMIN2`, `ADMIN1`,
             `COUNTRY`, and valid multi-country `POSTCODE` spans (UK/CA/US/AU) without altering offsets.
        """
        repaired: List[AddressSpan] = []
        notes: List[str] = []

        # Pass 1: CJK merged/shifted ADMIN2 + ADMIN3 boundary repair
        if profile.dominant in ("zh_hans", "zh_hant", "mixed"):
            idx = 0
            spans_list = list(spans)
            while idx < len(spans_list):
                sp = spans_list[idx]
                # Case 1_phone_trim: Trim any stray trailing CJK/whitespace absorbed into MOBILE/LANDLINE
                if sp.slot in ("MOBILE", "LANDLINE"):
                    m_trim = re.search(r"[\d\*][^\d\*]*$", sp.text)
                    if m_trim and m_trim.start() + 1 < len(sp.text):
                        tail_extra = sp.text[m_trim.start() + 1 :]
                        if any("\u4e00" <= ch <= "\u9fff" for ch in tail_extra):
                            new_end = sp.start + m_trim.start() + 1
                            sp = AddressSpan(sp.slot, sp.start, new_end, raw_text[sp.start : new_end])
                            notes.append(f"号码尾部中文截断: {spans_list[idx].text}->{sp.text}")

                # Case 1_prefix: Recover 1-char truncated leading CJK character on known ADMIN1/ADMIN2/ADMIN3
                # (e.g. '建省' -> '福建省', '庆市' -> '重庆市' when leading char was dropped as O or spurious 1-char span)
                if sp.start > 0:
                    ext1 = raw_text[sp.start - 1 : sp.end]
                    is_known_ext1 = (
                        (sp.slot == "ADMIN1" and sp.text not in self._known_admin1 and ext1 in self._known_admin1)
                        or (sp.slot == "ADMIN2" and sp.text not in self._known_admin2 and ext1 in self._known_admin2)
                        or (sp.slot == "ADMIN3" and sp.text not in self._known_admin3 and ext1 in self._known_admin3)
                    )
                    if is_known_ext1:
                        prev_end = repaired[-1].end if repaired else 0
                        if sp.start > prev_end:
                            sp = AddressSpan(sp.slot, sp.start - 1, sp.end, ext1)
                            notes.append(f"区划首字补全: {spans_list[idx].text}->{ext1}")
                        elif (
                            repaired
                            and repaired[-1].start == sp.start - 1
                            and repaired[-1].end == sp.start
                            and repaired[-1].slot not in ("COUNTRY", "ADMIN1", "ADMIN2", "ADMIN3")
                        ):
                            repaired.pop()
                            sp = AddressSpan(sp.slot, sp.start - 1, sp.end, ext1)
                            notes.append(f"区划首字合并补全: {spans_list[idx].text}->{ext1}")

                # Case 1a: Merged ADMIN2+ADMIN3 inside a single ADMIN3 span (e.g. 新界荃灣區)
                if sp.slot == "ADMIN3" and sp.text not in self._known_admin3:
                    split_done = False
                    for cut in range(2, len(sp.text) - 1):
                        left = sp.text[:cut]
                        right = sp.text[cut:]
                        if left in self._known_admin2 and right in self._known_admin3:
                            repaired.append(AddressSpan("ADMIN2", sp.start, sp.start + cut, left))
                            repaired.append(AddressSpan("ADMIN3", sp.start + cut, sp.end, right))
                            notes.append(f"拆分合并区划: {sp.text}->{left}/{right}")
                            split_done = True
                            break
                    if split_done:
                        idx += 1
                        continue

                # Case 1b: Two adjacent spans whose raw slice is ADMIN2 + ADMIN3 (with optional space, e.g. '新界 荃'+'灣區' or '氹仔嘉'+'模堂區')
                if idx + 1 < len(spans_list):
                    sp_next = spans_list[idx + 1]
                    gap = raw_text[sp.end : sp_next.start]
                    if (sp.end == sp_next.start or gap.isspace()) and sp.slot != "COUNTRY":
                        combined = raw_text[sp.start : sp_next.end]
                        pair_done = False
                        for cut in range(2, len(combined) - 1):
                            left_raw = combined[:cut]
                            right_raw = combined[cut:]
                            left = left_raw.strip()
                            right = right_raw.strip()
                            if left in self._known_admin2 and right in self._known_admin3:
                                l_start = sp.start + (len(left_raw) - len(left_raw.lstrip()))
                                l_end = l_start + len(left)
                                r_start = sp.start + cut + (len(right_raw) - len(right_raw.lstrip()))
                                r_end = r_start + len(right)
                                if not (sp.slot == "ADMIN2" and sp_next.slot == "ADMIN3" and sp.text == left):
                                    repaired.append(AddressSpan("ADMIN2", l_start, l_end, raw_text[l_start:l_end]))
                                    repaired.append(AddressSpan("ADMIN3", r_start, r_end, raw_text[r_start:r_end]))
                                    notes.append(f"校正区划边界: {sp.text}+{sp_next.text}->{left}/{right}")
                                    pair_done = True
                                    break
                        if pair_done:
                            idx += 2
                            continue

                # Case 1c: Known ADMIN2 mistakenly tagged as something else (e.g. UNIT/ADMIN3/ADMIN1)
                if sp.slot not in ("ADMIN2", "COUNTRY", "POI_NOISE") and sp.text in self._known_admin2:
                    repaired.append(AddressSpan("ADMIN2", sp.start, sp.end, sp.text))
                    notes.append(f"槽位修正: {sp.slot}->{ 'ADMIN2' }({sp.text})")
                    idx += 1
                    continue

                # Case 1d: Known county-level ADMIN3 (e.g. 浏阳市/昆山市) tagged as ADMIN2 when omitted prefecture
                if (
                    sp.slot == "ADMIN2"
                    and sp.text in self._known_admin3
                    and sp.text not in self._known_admin2
                ):
                    repaired.append(AddressSpan("ADMIN3", sp.start, sp.end, sp.text))
                    notes.append(f"县级市槽位修正: ADMIN2->ADMIN3({sp.text})")
                    idx += 1
                    continue

                repaired.append(sp)
                idx += 1

            # Pass 1b: Structural CJK hierarchy & post-town zone/park repair
            # (a) Split merged prefecture+county city (e.g. 茂名市高州市),
            #     promote consecutive ADMIN2 -> ADMIN3 (茂名市+高州市),
            #     or promote first of consecutive ADMIN3 -> ADMIN2 (佛山市+顺德区)
            hier_repaired: List[AddressSpan] = []
            prev_admin2_text: Optional[str] = None
            seen_admin3_h = False
            seen_town_or_road_h = False
            h_idx = 0
            while h_idx < len(repaired):
                sp = repaired[h_idx]
                if (
                    sp.slot == "ADMIN2"
                    and not seen_admin3_h
                    and not seen_town_or_road_h
                    and sp.text.count("市") == 2
                    and sp.text.endswith("市")
                ):
                    cut = sp.text.index("市") + 1
                    left = sp.text[:cut]
                    right = sp.text[cut:]
                    if len(left) >= 2 and len(right) >= 2 and left != right:
                        hier_repaired.append(AddressSpan("ADMIN2", sp.start, sp.start + cut, left))
                        hier_repaired.append(AddressSpan("ADMIN3", sp.start + cut, sp.end, right))
                        notes.append(f"拆分地级市+县级市: {sp.text}->{left}/{right}")
                        prev_admin2_text = left
                        seen_admin3_h = True
                        h_idx += 1
                        continue

                if (
                    sp.slot == "ADMIN3"
                    and h_idx + 1 < len(repaired)
                    and sp.end == repaired[h_idx + 1].start
                    and repaired[h_idx + 1].slot == "POSTCODE"
                    and repaired[h_idx + 1].text in _CJK_COUNTY_SUFFIXES
                ):
                    sp_next = repaired[h_idx + 1]
                    merged_a3 = raw_text[sp.start : sp_next.end]
                    hier_repaired.append(AddressSpan("ADMIN3", sp.start, sp_next.end, merged_a3))
                    notes.append(f"区划后缀合并: {sp.text}+{sp_next.text}->ADMIN3({merged_a3})")
                    seen_admin3_h = True
                    h_idx += 2
                    continue

                if (
                    sp.slot == "ADMIN3"
                    and prev_admin2_text is None
                    and not seen_admin3_h
                    and not seen_town_or_road_h
                    and h_idx + 1 < len(repaired)
                    and repaired[h_idx + 1].slot == "ADMIN3"
                    and sp.text.endswith("市")
                    and repaired[h_idx + 1].text != sp.text
                    and repaired[h_idx + 1].text.endswith(_CJK_COUNTY_SUFFIXES)
                ):
                    sp_next = repaired[h_idx + 1]
                    hier_repaired.append(AddressSpan("ADMIN2", sp.start, sp.end, sp.text))
                    hier_repaired.append(sp_next)
                    notes.append(f"地级市层级校正: {sp.text}+{sp_next.text}->ADMIN2/ADMIN3")
                    prev_admin2_text = sp.text
                    seen_admin3_h = True
                    h_idx += 2
                    continue

                if (
                    sp.slot == "ADMIN2"
                    and prev_admin2_text is not None
                    and not seen_admin3_h
                    and not seen_town_or_road_h
                    and sp.text != prev_admin2_text
                    and sp.text.endswith(_CJK_COUNTY_SUFFIXES)
                ):
                    hier_repaired.append(AddressSpan("ADMIN3", sp.start, sp.end, sp.text))
                    notes.append(f"县级市层级校正: {prev_admin2_text}+{sp.text}->ADMIN3")
                    seen_admin3_h = True
                    h_idx += 1
                    continue

                if (
                    sp.slot == "ADMIN3"
                    and prev_admin2_text is not None
                    and not seen_town_or_road_h
                    and (
                        sp.text.endswith(("镇", "鎮", "街道", "乡", "鄉"))
                        or (
                            not sp.text.endswith(("区", "區", "县", "縣", "市", "旗", "堂區", "堂区"))
                            and sp.end < len(raw_text)
                            and raw_text[sp.end] in ("镇", "鎮", "乡", "鄉")
                        )
                    )
                ):
                    new_end = sp.end + 1 if (sp.end < len(raw_text) and raw_text[sp.end] in ("镇", "鎮", "乡", "鄉") and not sp.text.endswith(("镇", "鎮", "乡", "鄉"))) else sp.end
                    town_txt = raw_text[sp.start : new_end]
                    hier_repaired.append(AddressSpan("TOWN", sp.start, new_end, town_txt))
                    notes.append(f"直筒子市镇级校正: ADMIN3({sp.text})->TOWN({town_txt})")
                    seen_town_or_road_h = True
                    h_idx += 1
                    continue

                if (
                    sp.slot == "TOWN"
                    and sp.text in ("镇", "鎮", "乡", "鄉", "街道", "里")
                    and hier_repaired
                    and hier_repaired[-1].slot in ("ADMIN2", "ADMIN3")
                ):
                    gap_start = hier_repaired[-1].end
                    gap_txt = raw_text[gap_start : sp.start]
                    if 1 <= len(gap_txt) <= 3 and all("\u4e00" <= ch <= "\u9fff" for ch in gap_txt):
                        full_town = raw_text[gap_start : sp.end]
                        hier_repaired.append(AddressSpan("TOWN", gap_start, sp.end, full_town))
                        notes.append(f"镇街前缀补全: {sp.text}->TOWN({full_town})")
                        seen_town_or_road_h = True
                        h_idx += 1
                        continue

                hier_repaired.append(sp)
                if sp.slot == "ADMIN2" and prev_admin2_text is None:
                    prev_admin2_text = sp.text
                elif sp.slot == "ADMIN3":
                    seen_admin3_h = True
                elif sp.slot in ("TOWN", "ROAD"):
                    seen_town_or_road_h = True
                h_idx += 1

            # (b) Consolidate sub-town development zones / industrial parks / wholesale markets
            zone_repaired: List[AddressSpan] = []
            seen_admin3_z = False
            seen_town_z = False
            z_idx = 0
            while z_idx < len(hier_repaired):
                sp = hier_repaired[z_idx]
                if seen_town_z or seen_admin3_z:
                    # Merge 2..3 contiguous spans forming a zone or market name (e.g. 文田蔬菜+批发市场 -> POI_NOISE)
                    merged_k = 0
                    for look_k in (3, 2):
                        if z_idx + look_k <= len(hier_repaired):
                            chunk = hier_repaired[z_idx : z_idx + look_k]
                            if all(
                                chunk[j].end == chunk[j + 1].start for j in range(look_k - 1)
                            ) and all(
                                c.slot not in ("COUNTRY", "ADMIN1", "HOUSE_NO", "UNIT", "POSTCODE", "MOBILE", "LANDLINE")
                                for c in chunk
                            ):
                                cand_txt = raw_text[chunk[0].start : chunk[-1].end]
                                left_txt = chunk[0].text
                                if (
                                    len(cand_txt) <= 14
                                    and cand_txt.endswith(_CJK_ZONE_SUFFIXES)
                                    and not left_txt.endswith(_CJK_NON_ZONE_PREFIX_ENDINGS)
                                    and not (look_k == 2 and chunk[0].slot == "ADMIN2" and chunk[0].text.endswith("市"))
                                ):
                                    zone_repaired.append(AddressSpan("POI_NOISE", chunk[0].start, chunk[-1].end, cand_txt))
                                    notes.append(f"园区/市场合并校正: {'+'.join(c.text for c in chunk)}->POI_NOISE({cand_txt})")
                                    merged_k = look_k
                                    break
                    if merged_k > 0:
                        z_idx += merged_k
                        continue

                    # Also merge prefix + bare zone suffix (e.g. ROAD:金山 + ADMIN3:开发区 -> POI_NOISE:金山开发区)
                    if z_idx + 1 < len(hier_repaired):
                        sp_next = hier_repaired[z_idx + 1]
                        mergeable_left = sp.slot in ("ROAD", "POI_NOISE") or (
                            seen_town_z and sp.slot in ("TOWN", "ADMIN3", "RECIPIENT")
                        )
                        mergeable_right = (sp_next.text in _CJK_ZONE_BARE_SET) or (
                            sp_next.slot in ("POI_NOISE", "ROAD")
                            and (sp.text + sp_next.text).endswith(_CJK_ZONE_SUFFIXES)
                        )
                        if (
                            sp.end == sp_next.start
                            and mergeable_left
                            and mergeable_right
                            and not sp.text.endswith(_CJK_NON_ZONE_PREFIX_ENDINGS)
                            and len(sp.text) <= 6
                        ):
                            merged_txt = raw_text[sp.start : sp_next.end]
                            zone_repaired.append(AddressSpan("POI_NOISE", sp.start, sp_next.end, merged_txt))
                            notes.append(f"园区合并校正: {sp.text}+{sp_next.text}->POI_NOISE({merged_txt})")
                            z_idx += 2
                            continue

                    # Relabel single misclassified post-town / post-admin3 development zone
                    if (
                        sp.slot in ("ADMIN3", "ROAD", "TOWN")
                        and len(sp.text) >= 3
                        and sp.text.endswith(_CJK_ZONE_SUFFIXES)
                        and (seen_town_z or (seen_admin3_z and sp.slot in ("ADMIN3", "ROAD")))
                    ):
                        zone_repaired.append(AddressSpan("POI_NOISE", sp.start, sp.end, sp.text))
                        notes.append(f"园区槽位校正: {sp.slot}->POI_NOISE({sp.text})")
                        z_idx += 1
                        continue

                zone_repaired.append(sp)
                if sp.slot == "ADMIN3":
                    seen_admin3_z = True
                elif sp.slot == "TOWN":
                    seen_town_z = True
                z_idx += 1

            # Pass 1c: Absorb leading pure-CJK market/zone prefix separated by O-gap or spurious short span
            # (e.g. TOWN:'文' + O:'田' + POI_NOISE:'蔬菜批发市场' -> POI_NOISE:'文田蔬菜批发市场')
            zone_expanded: List[AddressSpan] = []
            for sp in zone_repaired:
                if (
                    sp.slot == "POI_NOISE"
                    and sp.text.endswith(_CJK_ZONE_SUFFIXES)
                    and len(sp.text) <= 10
                ):
                    # Determine earliest safe boundary (after any protected preceding span)
                    min_bound = 0
                    pop_prev = False
                    if zone_expanded:
                        prev_sp = zone_expanded[-1]
                        if (
                            prev_sp.slot in ("TOWN", "ROAD", "RECIPIENT", "POI_NOISE")
                            and len(prev_sp.text) <= 3
                            and not prev_sp.text.endswith(_CJK_NON_ZONE_PREFIX_ENDINGS)
                            and all("\u4e00" <= ch <= "\u9fff" for ch in prev_sp.text)
                            and sp.start - prev_sp.start <= 4
                            and all("\u4e00" <= ch <= "\u9fff" for ch in raw_text[prev_sp.start : sp.start])
                        ):
                            min_bound = prev_sp.start
                            pop_prev = True
                        else:
                            min_bound = prev_sp.end
                    scan = sp.start
                    while (
                        scan > min_bound
                        and sp.start - scan < 4
                        and "\u4e00" <= raw_text[scan - 1] <= "\u9fff"
                    ):
                        scan -= 1
                    if scan < sp.start and (sp.end - scan) <= 14:
                        if pop_prev and scan <= zone_expanded[-1].start:
                            zone_expanded.pop()
                        expanded_txt = raw_text[scan : sp.end]
                        zone_expanded.append(AddressSpan("POI_NOISE", scan, sp.end, expanded_txt))
                        notes.append(f"市场/园区前缀补全: {sp.text}->POI_NOISE({expanded_txt})")
                        continue
                zone_expanded.append(sp)

            repaired = zone_expanded
        else:
            repaired = list(spans)

        # Pass 2: Reverse-order English gazetteer slot & postcode alignment on core spans
        if profile.dominant == "en":
            core_spans = [s for s in repaired if s.slot != "POI_NOISE"]
            noise_spans = [s for s in repaired if s.slot == "POI_NOISE"]
            noise_start = min((s.start for s in noise_spans), default=len(raw_text))
            core_toks = [t for t in tokens if t.end <= noise_start]

            # Start from current token->slot assignment on core tokens
            tok_tags = spans_to_bioes(core_toks, core_spans)
            tok_slots: List[Optional[AddressSlot]] = [
                None if t == "O" else t.split("-", 1)[1]  # type: ignore[misc]
                for t in tok_tags
            ]

            # Detect country hint from tail token(s)
            country_hint: Optional[str] = None
            n_ct = len(core_toks)
            if n_ct >= 2:
                tail2 = f"{core_toks[-2].text} {core_toks[-1].text}".lower()
                if tail2 in self._en_country_set:
                    country_hint = tail2
                    tok_slots[-2] = "COUNTRY"
                    tok_slots[-1] = "COUNTRY"
            if country_hint is None and n_ct >= 1 and core_toks[-1].text.lower() in self._en_country_set:
                country_hint = core_toks[-1].text.lower()
                if tok_slots[-1] != "COUNTRY":
                    notes.append(f"修正国家槽位: {core_toks[-1].text}")
                tok_slots[-1] = "COUNTRY"

            # Find where ROAD ends (last road suffix token) so we only repair post-road geo slots
            road_end_idx = -1
            for i, tk in enumerate(core_toks):
                if tk.text.lower() in _EN_ROAD_SUFFIXES:
                    road_end_idx = i
                    if i + 1 < n_ct and core_toks[i + 1].text == ".":
                        road_end_idx = i + 1

            geo_start = road_end_idx + 1 if road_end_idx >= 0 else 0
            # Skip tokens belonging to contact / phone slots when repairing geo slots
            i = geo_start
            while i < n_ct:
                if core_toks[i].kind == "punct":
                    if tok_slots[i] not in ("MOBILE", "LANDLINE", "RECIPIENT"):
                        tok_slots[i] = None
                    i += 1
                    continue
                if tok_slots[i] in ("COUNTRY", "MOBILE", "LANDLINE", "RECIPIENT"):
                    i += 1
                    continue

                # Check 3-token US ZIP+4 (e.g., 60611 - 3102)
                if (
                    i + 2 < n_ct
                    and core_toks[i].kind == "digit"
                    and core_toks[i + 1].text == "-"
                    and core_toks[i + 2].kind == "digit"
                ):
                    cand_zip4 = f"{core_toks[i].text}-{core_toks[i+2].text}"
                    if self.gazetteer.validate_postcode(cand_zip4, country_hint or "USA"):
                        if any(tok_slots[k] != "POSTCODE" for k in (i, i + 1, i + 2)):
                            notes.append(f"修正ZIP+4邮编: {cand_zip4}")
                        tok_slots[i] = tok_slots[i + 1] = tok_slots[i + 2] = "POSTCODE"
                        i += 3
                        continue

                # Check UK/CA alphanumeric postcode spanning 2..6 tokens (e.g. SW1A 1AA -> SW+1+A 1+AA, H3B 2Y5 -> H+3+B 2+Y+5)
                matched_pc_end = -1
                for span_len in (6, 5, 4, 3, 2):
                    if i + span_len <= n_ct:
                        raw_sub = raw_text[core_toks[i].start : core_toks[i + span_len - 1].end]
                        if len(raw_sub) <= 10 and " " in raw_sub and self.gazetteer.validate_postcode(raw_sub, country_hint):
                            matched_pc_end = i + span_len
                            break
                if matched_pc_end > 0:
                    raw_sub = raw_text[core_toks[i].start : core_toks[matched_pc_end - 1].end]
                    if any(tok_slots[k] != "POSTCODE" for k in range(i, matched_pc_end)):
                        notes.append(f"修正字母数字邮编: {raw_sub}")
                    for k in range(i, matched_pc_end):
                        tok_slots[k] = "POSTCODE"
                    i = matched_pc_end
                    continue

                # Single-token numeric postcode (4-digit AU, 5-digit US, 6-digit CN)
                if core_toks[i].kind == "digit" and self.gazetteer.validate_postcode(core_toks[i].text, country_hint):
                    if tok_slots[i] != "POSTCODE":
                        notes.append(f"修正数字邮编: {core_toks[i].text}")
                    tok_slots[i] = "POSTCODE"
                    i += 1
                    continue

                # 2-token known city / state (e.g. San Francisco, New York, New South Wales)
                if i + 1 < n_ct:
                    bi = f"{core_toks[i].text} {core_toks[i+1].text}".lower()
                    if bi in self._en_admin2_set:
                        if tok_slots[i] != "ADMIN2" or tok_slots[i + 1] != "ADMIN2":
                            notes.append(f"修正英文城市: {bi}")
                        tok_slots[i] = tok_slots[i + 1] = "ADMIN2"
                        i += 2
                        continue
                    if bi in self._en_admin1_set:
                        if tok_slots[i] != "ADMIN1" or tok_slots[i + 1] != "ADMIN1":
                            notes.append(f"修正英文州/省: {bi}")
                        tok_slots[i] = tok_slots[i + 1] = "ADMIN1"
                        i += 2
                        continue

                # Single-token known city / state
                low_w = core_toks[i].text.lower()
                if low_w in self._en_admin2_set and low_w not in _EN_UNIT_WORDS:
                    if tok_slots[i] != "ADMIN2":
                        notes.append(f"修正英文城市: {core_toks[i].text}")
                    tok_slots[i] = "ADMIN2"
                    i += 1
                    continue
                if low_w in self._en_admin1_set and low_w not in _EN_UNIT_WORDS:
                    if tok_slots[i] != "ADMIN1":
                        notes.append(f"修正英文州/省: {core_toks[i].text}")
                    tok_slots[i] = "ADMIN1"
                    i += 1
                    continue

                i += 1

            # Rebuild clean non-overlapping spans from repaired core token slots + noise spans
            rebuilt_core: List[AddressSpan] = []
            cur_slot: Optional[AddressSlot] = None
            cur_start = -1
            cur_end = -1
            for tk, sl in zip(core_toks, tok_slots):
                if sl != cur_slot:
                    if cur_slot is not None:
                        rebuilt_core.append(AddressSpan(cur_slot, cur_start, cur_end, raw_text[cur_start:cur_end]))
                    if sl is not None:
                        cur_slot = sl
                        cur_start = tk.start
                        cur_end = tk.end
                    else:
                        cur_slot = None
                elif sl is not None:
                    cur_end = tk.end
            if cur_slot is not None:
                rebuilt_core.append(AddressSpan(cur_slot, cur_start, cur_end, raw_text[cur_start:cur_end]))

            repaired = rebuilt_core + noise_spans

        # Pass 3: Multilingual Phone (mobile, virtual+ext, 700, 95013, 400/800, landline, overseas)
        #         & Label/Recipient Boundary Guard on norm_text (1:1 character offsets with raw_text)
        scan_text = norm_text if len(norm_text) == len(raw_text) else raw_text
        matched_phones: List[Tuple[AddressSlot, int, int]] = []
        occupied: List[Tuple[int, int]] = []

        def _is_free(st: int, ed: int) -> bool:
            return all(ed <= os or st >= oe for os, oe in occupied)

        for slot_kind, pat_group in (("MOBILE", _MOBILE_PATTERNS), ("LANDLINE", _LANDLINE_PATTERNS)):
            for pat in pat_group:
                for m in pat.finditer(scan_text):
                    st, ed = m.span()
                    if _is_free(st, ed):
                        matched_phones.append((slot_kind, st, ed))  # type: ignore[arg-type]
                        occupied.append((st, ed))

        # Trim accidental label prefixes (e.g. '收件人:' / '手机:' / 'Tel:' / 'Attn:') & guard geo-suffix RECIPIENT
        cleaned_spans: List[AddressSpan] = []
        for sp in repaired:
            m_lbl = _LABEL_PREFIX_RE.match(sp.text)
            if m_lbl and m_lbl.end() < len(sp.text):
                ns = sp.start + m_lbl.end()
                cleaned_spans.append(AddressSpan(sp.slot, ns, sp.end, raw_text[ns : sp.end]))
                notes.append(f"剥离标签前缀: {sp.text}->{raw_text[ns:sp.end]}")
                continue
            if sp.slot == "RECIPIENT" and sp.text.endswith(_RECIPIENT_GEO_SUFFIXES):
                # Do not keep geo-suffixed tokens as RECIPIENT
                notes.append(f"防地名误判姓名: {sp.text}")
                continue
            cleaned_spans.append(sp)
        repaired = cleaned_spans

        if matched_phones and tokens:
            tok_tags = spans_to_bioes(tokens, repaired)
            tok_slots: List[Optional[AddressSlot]] = [
                None if t == "O" else t.split("-", 1)[1]  # type: ignore[misc]
                for t in tok_tags
            ]
            phone_changed = False
            for p_slot, p_st, p_ed in matched_phones:
                idxs = [k for k, tk in enumerate(tokens) if tk.start >= p_st and tk.end <= p_ed]
                if not idxs:
                    continue
                if any(tok_slots[k] != p_slot for k in idxs):
                    phone_changed = True
                    for k in idxs:
                        tok_slots[k] = p_slot
                    notes.append(f"号码边界校验: {p_slot}({raw_text[p_st:p_ed]})")

            if phone_changed:
                rebuilt_all: List[AddressSpan] = []
                cur_sl: Optional[AddressSlot] = None
                cur_st = -1
                cur_ed = -1
                # Prevent adjacent distinct phone matches from merging if same slot
                phone_starts = {st for _, st, _ in matched_phones}
                for tk, sl in zip(tokens, tok_slots):
                    force_break = sl in ("MOBILE", "LANDLINE") and tk.start in phone_starts
                    if sl != cur_sl or force_break:
                        if cur_sl is not None:
                            rebuilt_all.append(AddressSpan(cur_sl, cur_st, cur_ed, raw_text[cur_st:cur_ed]))
                        if sl is not None:
                            cur_sl = sl
                            cur_st = tk.start
                            cur_ed = tk.end
                        else:
                            cur_sl = None
                    elif sl is not None:
                        cur_ed = tk.end
                if cur_sl is not None:
                    rebuilt_all.append(AddressSpan(cur_sl, cur_st, cur_ed, raw_text[cur_st:cur_ed]))
                repaired = rebuilt_all

        # Pass 3b: Invalid pure-CJK / non-digit POSTCODE cleanup & neighbor merge + RECIPIENT form-key anchor
        pc_cleaned: List[AddressSpan] = []
        p_idx = 0
        while p_idx < len(repaired):
            sp = repaired[p_idx]
            if sp.slot == "POSTCODE":
                dm_cnt = sum(1 for ch in sp.text if ch.isdigit() or ch == "*")
                if dm_cnt < 3:
                    if (
                        pc_cleaned
                        and pc_cleaned[-1].end == sp.start
                        and pc_cleaned[-1].slot in ("RECIPIENT", "TOWN", "ROAD", "ADMIN3", "POI_NOISE")
                    ):
                        prev = pc_cleaned.pop()
                        merged = raw_text[prev.start : sp.end]
                        pc_cleaned.append(AddressSpan(prev.slot, prev.start, sp.end, merged))
                        notes.append(f"非法邮编回并前项: {prev.text}+{sp.text}->{prev.slot}({merged})")
                        p_idx += 1
                        continue
                    if (
                        p_idx + 1 < len(repaired)
                        and sp.end == repaired[p_idx + 1].start
                        and repaired[p_idx + 1].slot in ("RECIPIENT", "TOWN", "ROAD", "ADMIN3", "POI_NOISE")
                    ):
                        nxt = repaired[p_idx + 1]
                        merged = raw_text[sp.start : nxt.end]
                        pc_cleaned.append(AddressSpan(nxt.slot, sp.start, nxt.end, merged))
                        notes.append(f"非法邮编回并后项: {sp.text}+{nxt.text}->{nxt.slot}({merged})")
                        p_idx += 2
                        continue
                    notes.append(f"丢弃非法非数字邮编: {sp.text}")
                    p_idx += 1
                    continue
            pc_cleaned.append(sp)
            p_idx += 1
        repaired = pc_cleaned

        # Apply explicit RECIPIENT form-key hints (e.g. '收件人：杨志勇\n')
        if form_key_hints and tokens:
            recip_ranges: List[Tuple[int, int]] = []
            for h_kind, h_st, h_ed in form_key_hints:
                if h_kind != "RECIPIENT":
                    continue
                sub_raw = raw_text[h_st:h_ed]
                ltrim = len(sub_raw) - len(sub_raw.lstrip())
                rtrim = len(sub_raw) - len(sub_raw.rstrip())
                ts = h_st + ltrim
                te = h_ed - rtrim
                val = raw_text[ts:te]
                if 1 <= len(val) <= 30 and not any(c.isdigit() for c in val) and not val.endswith(_RECIPIENT_GEO_SUFFIXES):
                    recip_ranges.append((ts, te))
            if recip_ranges:
                tok_tags_r = spans_to_bioes(tokens, repaired)
                tok_slots_r: List[Optional[AddressSlot]] = [
                    None if t == "O" else t.split("-", 1)[1]  # type: ignore[misc]
                    for t in tok_tags_r
                ]
                changed_r = False
                for ts, te in recip_ranges:
                    idxs = [k for k, tk in enumerate(tokens) if tk.start >= ts and tk.end <= te]
                    if idxs and any(tok_slots_r[k] != "RECIPIENT" for k in idxs):
                        changed_r = True
                        for k in idxs:
                            tok_slots_r[k] = "RECIPIENT"
                        notes.append(f"表单键锚定收件人: {raw_text[ts:te]}")
                if changed_r:
                    rebuilt_r: List[AddressSpan] = []
                    cur_sl_r: Optional[AddressSlot] = None
                    cur_st_r = -1
                    cur_ed_r = -1
                    for tk, sl in zip(tokens, tok_slots_r):
                        if sl != cur_sl_r:
                            if cur_sl_r is not None:
                                rebuilt_r.append(AddressSpan(cur_sl_r, cur_st_r, cur_ed_r, raw_text[cur_st_r:cur_ed_r]))
                            if sl is not None:
                                cur_sl_r, cur_st_r, cur_ed_r = sl, tk.start, tk.end
                            else:
                                cur_sl_r = None
                        elif sl is not None:
                            cur_ed_r = tk.end
                    if cur_sl_r is not None:
                        rebuilt_r.append(AddressSpan(cur_sl_r, cur_st_r, cur_ed_r, raw_text[cur_st_r:cur_ed_r]))
                    repaired = rebuilt_r

        # Pass 3c: Drop spurious non-digit MOBILE/LANDLINE spans (merge CJK back into neighbor)
        #          + recover truncated 3-char masked CJK RECIPIENT (e.g. '蒋*' + '志' -> '蒋*志')
        phone_cleaned: List[AddressSpan] = []
        pc_i = 0
        while pc_i < len(repaired):
            sp = repaired[pc_i]
            if sp.slot == "MOBILE" and re.match(r"^\d{6}$", sp.text) and profile.dominant in ("zh_hans", "zh_hant", "mixed"):
                phone_cleaned.append(AddressSpan("POSTCODE", sp.start, sp.end, sp.text))
                notes.append(f"6位邮编防误判手机: MOBILE({sp.text})->POSTCODE")
                pc_i += 1
                continue
            if sp.slot in ("MOBILE", "LANDLINE"):
                has_dm = any(ch.isdigit() or ch == "*" for ch in sp.text)
                if not has_dm:
                    if (
                        pc_i + 1 < len(repaired)
                        and sp.end == repaired[pc_i + 1].start
                        and repaired[pc_i + 1].slot in ("ROAD", "TOWN", "POI_NOISE", "ADMIN3")
                    ):
                        nxt = repaired[pc_i + 1]
                        merged = raw_text[sp.start : nxt.end]
                        phone_cleaned.append(AddressSpan(nxt.slot, sp.start, nxt.end, merged))
                        notes.append(f"误判号码回并后项: {sp.text}+{nxt.text}->{nxt.slot}({merged})")
                        pc_i += 2
                        continue
                    if (
                        phone_cleaned
                        and phone_cleaned[-1].end == sp.start
                        and phone_cleaned[-1].slot in ("ROAD", "TOWN", "POI_NOISE", "ADMIN3", "RECIPIENT")
                    ):
                        prev = phone_cleaned.pop()
                        merged = raw_text[prev.start : sp.end]
                        phone_cleaned.append(AddressSpan(prev.slot, prev.start, sp.end, merged))
                        notes.append(f"误判号码回并前项: {prev.text}+{sp.text}->{prev.slot}({merged})")
                        pc_i += 1
                        continue
                    notes.append(f"丢弃非数字号码: {sp.text}")
                    pc_i += 1
                    continue
            if (
                sp.slot == "RECIPIENT"
                and sp.text.endswith("*")
                and len(sp.text) == 2
                and sp.end < len(raw_text)
                and "\u4e00" <= raw_text[sp.end] <= "\u9fff"
                and (sp.end + 1 == len(raw_text) or raw_text[sp.end + 1] in (" ", "\t", "\n", ",", "，"))
            ):
                ext_txt = raw_text[sp.start : sp.end + 1]
                if not ext_txt.endswith(_RECIPIENT_GEO_SUFFIXES):
                    phone_cleaned.append(AddressSpan("RECIPIENT", sp.start, sp.end + 1, ext_txt))
                    notes.append(f"脱敏姓名补全: {sp.text}->{ext_txt}")
                    pc_i += 1
                    continue
            phone_cleaned.append(sp)
            pc_i += 1
        repaired = phone_cleaned

        # Pass 3d: Registry-backed CN GB/T 2260 administrative prefix & town/rural/road boundary guard
        if profile.dominant in ("zh_hans", "mixed") and tokens:
            geo_start = 0
            detail_start: Optional[int] = None
            if form_key_hints:
                for h_kind, h_st, h_ed in form_key_hints:
                    if h_kind == "REGION":
                        sub_r = raw_text[h_st:h_ed]
                        geo_start = h_st + (len(sub_r) - len(sub_r.lstrip()))
                    elif h_kind == "DETAIL":
                        sub_d = raw_text[h_st:h_ed]
                        detail_start = h_st + (len(sub_d) - len(sub_d.lstrip()))
            else:
                # If raw_text starts directly with a valid CN admin prefix (e.g. 石家庄市/天津/蒙通辽市), use geo_start=0
                if self.gazetteer.match_cn_admin_prefix(raw_text, 0):
                    geo_start = 0
                else:
                    # Otherwise, if there is a leading phone (MOBILE/LANDLINE) in the first 36 chars, start right after it
                    lead_phone_end = 0
                    for sp in repaired:
                        if sp.slot in ("MOBILE", "LANDLINE") and sp.start <= 24:
                            lead_phone_end = max(lead_phone_end, sp.end)
                    if lead_phone_end > 0:
                        geo_start = lead_phone_end
                    else:
                        for sp in repaired:
                            if sp.slot in ("RECIPIENT", "MOBILE", "LANDLINE", "COUNTRY") and sp.start <= geo_start + 6:
                                geo_start = max(geo_start, sp.end)
                            else:
                                break
                    while geo_start < len(raw_text) and raw_text[geo_start] in (" ", "\t", "\n", ",", "，", ":", "："):
                        geo_start += 1

            admin_matches = self.gazetteer.match_cn_admin_prefix(raw_text, geo_start)
            if admin_matches:
                admin_end = admin_matches[-1][2]
                existing_in_admin = [
                    (s.slot, s.start, s.end, s.text)
                    for s in repaired
                    if s.start >= geo_start and s.end <= admin_end
                ]
                if existing_in_admin != admin_matches:
                    kept_before = [s for s in repaired if s.end <= geo_start]
                    kept_after = [s for s in repaired if s.start >= admin_end]
                    admin_spans = [AddressSpan(sl, st, ed, tx) for sl, st, ed, tx in admin_matches]
                    repaired = kept_before + admin_spans + kept_after
                    notes.append(
                        "国标区划前缀对齐: " + "/".join(f"{sl}:{tx}" for sl, _, _, tx in admin_matches)
                    )

                # Post-admin Town / Rural Village+Group / Road boundary alignment
                post_pos = admin_end
                # 1) Match clean town/street/township immediately after admin_end (on scan_text so 1:1 typos like 街到->街道 match)
                m_town = re.match(r"([\u4e00-\u9fff]{1,6}(?:街道|苏木|镇|乡))", scan_text[post_pos:])
                if m_town:
                    t_txt = raw_text[post_pos : post_pos + len(m_town.group(1))]
                    t_norm = m_town.group(1)
                    if (
                        not t_norm.endswith(_CJK_ZONE_SUFFIXES)
                        and not any(rd in t_norm for rd in ("路", "大道", "大街", "公路", "胡同"))
                        and not any(ch in t_norm for ch in ("区", "區", "县", "縣", "市"))
                    ):
                        t_st, t_ed = post_pos, post_pos + len(t_txt)
                        cur_in_t = [s for s in repaired if s.start < t_ed and s.end > t_st]
                        if not (len(cur_in_t) == 1 and cur_in_t[0].slot == "TOWN" and cur_in_t[0].start == t_st and cur_in_t[0].end == t_ed):
                            kept_l = [s for s in repaired if s.end <= t_st]
                            kept_r = [s for s in repaired if s.start >= t_ed]
                            repaired = kept_l + [AddressSpan("TOWN", t_st, t_ed, t_txt)] + kept_r
                            notes.append(f"镇街边界对齐: TOWN({t_txt})")
                        post_pos = t_ed

                # If multiline DETAIL form hint starts after post_pos, jump to detail_start for village/road alignment
                detail_pos = detail_start if (detail_start is not None and detail_start >= post_pos) else post_pos

                # 2) Match rural village + group/house number (e.g. 幸福村5组53号)
                m_rural = re.match(r"([\u4e00-\u9fff]{1,5}村)(\d{1,3}组\d{1,4}号)", raw_text[detail_pos:])
                if m_rural:
                    v_txt = m_rural.group(1)
                    g_txt = m_rural.group(2)
                    v_st, v_ed = detail_pos, detail_pos + len(v_txt)
                    g_st, g_ed = v_ed, v_ed + len(g_txt)
                    cur_in_vg = [s for s in repaired if s.start < g_ed and s.end > v_st]
                    if not (
                        len(cur_in_vg) == 2
                        and cur_in_vg[0].slot == "TOWN" and cur_in_vg[0].start == v_st and cur_in_vg[0].end == v_ed
                        and cur_in_vg[1].slot == "HOUSE_NO" and cur_in_vg[1].start == g_st and cur_in_vg[1].end == g_ed
                    ):
                        kept_l = [s for s in repaired if s.end <= v_st]
                        kept_r = [s for s in repaired if s.start >= g_ed]
                        repaired = (
                            kept_l
                            + [AddressSpan("TOWN", v_st, v_ed, v_txt), AddressSpan("HOUSE_NO", g_st, g_ed, g_txt)]
                            + kept_r
                        )
                        notes.append(f"农村村组边界对齐: TOWN({v_txt})+HOUSE_NO({g_txt})")
                else:
                    # 3) Repair split/mislabeled road at detail_pos (or right after a leading POI_NOISE dev-zone/park)
                    road_pos = detail_pos
                    for sp_z in repaired:
                        if sp_z.slot == "POI_NOISE" and sp_z.start == detail_pos and sp_z.text.endswith(_CJK_ZONE_SUFFIXES):
                            road_pos = sp_z.end
                            break
                    m_road = re.match(
                        r"([\u4e00-\u9fff]{1,6}(?:大道|大街|公路|胡同|东路|西路|南路|北路|中路|东街|西街|南街|北街|中街|路|街))(?=\d|\*)",
                        raw_text[road_pos:],
                    )
                    if m_road:
                        r_txt = m_road.group(1)
                        if not r_txt.endswith(_CJK_ZONE_SUFFIXES) and not any(
                            ch in r_txt for ch in ("镇", "乡", "村", "市", "区", "县")
                        ):
                            r_st, r_ed = road_pos, road_pos + len(r_txt)
                            cur_in_r = [s for s in repaired if s.start < r_ed and s.end > r_st]
                            if not (len(cur_in_r) == 1 and cur_in_r[0].slot == "ROAD" and cur_in_r[0].start == r_st and cur_in_r[0].end == r_ed):
                                kept_l = [s for s in repaired if s.end <= r_st]
                                kept_r = [s for s in repaired if s.start >= r_ed]
                                repaired = kept_l + [AddressSpan("ROAD", r_st, r_ed, r_txt)] + kept_r
                                notes.append(f"路名边界对齐: ROAD({r_txt})")

        return repaired, notes

    def parse(
        self,
        raw_text: str,
        *,
        strategy: Optional[AddressInferenceStrategy] = None,
    ) -> AddressCotResult:
        t_all = time.perf_counter()
        use_strategy = strategy or self.draft_strategy
        steps: List[AddressReasoningStep] = []
        failed_experts: List[str] = []
        total_calls = 0
        backtrack_count = 0

        # =====================================================================
        # Step 1: Normalize & Denoise (length-preserving 1-to-1 offset mapping)
        # =====================================================================
        t1 = time.perf_counter()
        step1_warnings: List[str] = []
        form_key_hints: List[Tuple[str, int, int]] = []
        if self.enable_step1_denoise:
            norm_text = _to_halfwidth_1to1(raw_text)
            norm_text, typo_fixes = _repair_typos_1to1(norm_text)
            core_text, noise_span = _extract_trailing_noise_span(norm_text)
            core_text, form_key_hints = _mask_form_keys_1to1(core_text)
            core_profile = detect_script_profile(core_text)
            case_fixed = False
            if core_profile.dominant == "en":
                core_text, case_fixed = _normalize_en_case_1to1(core_text)
            summary1 = (
                f"script={core_profile.dominant}, noise={'yes' if noise_span else 'no'}, "
                f"typos={len(typo_fixes)}, form_keys={len(form_key_hints)}, case_norm={case_fixed}"
            )
            if typo_fixes:
                step1_warnings.append("错别字规范化: " + ", ".join(typo_fixes))
            if form_key_hints:
                step1_warnings.append(f"隔离表单键({len(form_key_hints)}项)")
            if noise_span is not None:
                step1_warnings.append(f"剥离尾部噪声[{noise_span[0]}:{noise_span[1]}]")
        else:
            norm_text = raw_text
            core_text = raw_text
            noise_span = None
            core_profile = detect_script_profile(raw_text)
            summary1 = f"passthrough script={core_profile.dominant}"

        steps.append(
            AddressReasoningStep(
                step_id="step_1_normalize_denoise",
                step_name="规范化与去噪",
                executor_id="normalizer_v1",
                passed=True,
                confidence=1.0,
                backtracked=False,
                duration_ms=(time.perf_counter() - t1) * 1000.0,
                summary=summary1,
                warnings=tuple(step1_warnings),
            )
        )

        # =====================================================================
        # Step 2: Multi-Expert Sparse Neural Draft
        # =====================================================================
        t2 = time.perf_counter()
        tokens, draft_tags, draft_spans, draft_conf, sel_experts, draft_calls = self._run_draft_on_core(
            raw_text, norm_text, core_text, noise_span, use_strategy
        )
        total_calls += draft_calls
        draft_hver = self.gazetteer.verify_admin_hierarchy(draft_spans)
        draft_slots = {s.slot for s in draft_spans}
        has_core_slot = bool(draft_slots & {"ROAD", "ADMIN2", "ADMIN3", "HOUSE_NO"})
        step2_passed = draft_hver.valid and draft_conf >= self.confidence_threshold and has_core_slot
        step2_warnings: List[str] = list(draft_hver.conflicts)
        if draft_conf < self.confidence_threshold:
            step2_warnings.append(f"初稿置信度偏低: {draft_conf:.3f} < {self.confidence_threshold:.2f}")
        if not has_core_slot:
            step2_warnings.append("初稿缺失核心地址槽位(ROAD/ADMIN2/ADMIN3/HOUSE_NO)")

        steps.append(
            AddressReasoningStep(
                step_id="step_2_draft_tagging",
                step_name="多专家序列标注初稿",
                executor_id="+".join(sel_experts),
                passed=step2_passed,
                confidence=draft_conf,
                backtracked=False,
                duration_ms=(time.perf_counter() - t2) * 1000.0,
                summary=f"strategy={use_strategy}, experts={sel_experts}, spans={len(draft_spans)}, conf={draft_conf:.3f}",
                warnings=tuple(step2_warnings),
            )
        )

        # =====================================================================
        # Step 3: Residual Gazetteer Repair + Hierarchy Verification + Backtracking
        # =====================================================================
        t3 = time.perf_counter()
        cur_spans = draft_spans
        cur_tags = draft_tags
        cur_conf = draft_conf
        cur_hver = draft_hver
        step3_warnings: List[str] = []
        step3_backtracked = False
        step3_executor = "gazetteer_verifier"

        # 3a. Step-level backtracking ONLY when primary expert is genuinely failing
        #     (low confidence or missing core slots), OR when hierarchy conflict persists after repair.
        def _try_backtrack(base_spans: Sequence[AddressSpan], base_conf: float, base_hver: HierarchyVerificationResult) -> Optional[Tuple[str, List[str], List[AddressSpan], float, HierarchyVerificationResult]]:
            # Prioritize same-script or compatible specialists; avoid foreign-script experts with low confidence
            alt_candidates: List[Tuple[str, Optional[str], AddressInferenceStrategy]] = []
            for eid, exp in self.engine.experts.items():
                if eid in sel_experts:
                    continue
                # On pure English, don't fall back to pure CJK experts; on pure CJK, don't fall back to pure EN
                if core_profile.dominant == "en" and exp.script_specialty in ("zh_hans", "zh_hant"):
                    continue
                if core_profile.dominant in ("zh_hans", "zh_hant") and exp.script_specialty == "en":
                    continue
                alt_candidates.append((eid, eid, use_strategy))
            if use_strategy != "soft_gating":
                alt_candidates.append(("soft_gating", None, "soft_gating"))

            base_core = bool({s.slot for s in base_spans} & {"ROAD", "ADMIN2", "ADMIN3", "HOUSE_NO"})
            best_score = (len(base_hver.conflicts), 0 if base_core else 1, -base_conf)
            best_found = None
            nonlocal total_calls
            for label, forced_id, alt_strat in alt_candidates:
                _, c_tags, c_spans, c_conf, _c_sel, c_calls = self._run_draft_on_core(
                    raw_text, norm_text, core_text, noise_span, alt_strat, forced_expert_id=forced_id
                )
                total_calls += c_calls
                c_hver = self.gazetteer.verify_admin_hierarchy(c_spans)
                c_non_noise = [s for s in c_spans if s.slot != "POI_NOISE"]
                c_has_core = bool({s.slot for s in c_non_noise} & {"ROAD", "ADMIN2", "ADMIN3", "HOUSE_NO"})
                # Guard: reject fallback that collapses address into POI_NOISE or has lower confidence than threshold
                if not c_has_core or len(c_non_noise) < 2 or c_conf < max(base_conf + 0.05, self.confidence_threshold):
                    continue
                score = (len(c_hver.conflicts), 0, -c_conf)
                if score < best_score:
                    best_score = score
                    best_found = (label, c_tags, c_spans, c_conf, c_hver)
            return best_found

        if self.enable_step3_backtrack and (draft_conf < self.confidence_threshold or not has_core_slot):
            bt = _try_backtrack(cur_spans, cur_conf, cur_hver)
            if bt is not None:
                win_label, cur_tags, cur_spans, cur_conf, cur_hver = bt
                step3_backtracked = True
                backtrack_count += 1
                failed_experts.extend(sel_experts)
                step3_executor = f"backtrack->{win_label}"
                step3_warnings.append(f"触发步级回溯: {'+'.join(sel_experts)} -> {win_label} (conf={cur_conf:.3f})")

        # 3b. Gazetteer-guided residual boundary & slot repair
        repair_notes: List[str] = []
        if self.enable_step3_repair:
            cur_spans, repair_notes = self._repair_spans_with_gazetteer(
                raw_text, norm_text, tokens, cur_spans, core_profile, form_key_hints
            )
            if repair_notes or form_key_hints:
                cur_tags = spans_to_bioes(tokens, cur_spans)
                cur_spans = bioes_to_spans(raw_text, tokens, cur_tags)
                cur_hver = self.gazetteer.verify_admin_hierarchy(cur_spans)
                step3_warnings.extend(repair_notes)

        # 3c. If hierarchy conflicts STILL persist after repair, attempt guarded backtracking
        if self.enable_step3_backtrack and not step3_backtracked and not cur_hver.valid:
            bt = _try_backtrack(cur_spans, cur_conf, cur_hver)
            if bt is not None:
                win_label, cur_tags, cur_spans, cur_conf, cur_hver = bt
                step3_backtracked = True
                backtrack_count += 1
                failed_experts.extend(sel_experts)
                step3_executor = f"backtrack->{win_label}"
                step3_warnings.append(f"冲突触发步级回溯: {'+'.join(sel_experts)} -> {win_label} (conf={cur_conf:.3f})")

        steps.append(
            AddressReasoningStep(
                step_id="step_3_verify_repair_backtrack",
                step_name="层级校验与残差纠错",
                executor_id=step3_executor,
                passed=cur_hver.valid,
                confidence=cur_conf,
                backtracked=step3_backtracked,
                duration_ms=(time.perf_counter() - t3) * 1000.0,
                summary=(
                    f"valid={cur_hver.valid}, conflicts={len(cur_hver.conflicts)}, "
                    f"repairs={len(repair_notes)}, inferred={len(cur_hver.inferred_missing)}"
                ),
                warnings=tuple(step3_warnings),
            )
        )

        # =====================================================================
        # Step 4: Standardized JSON Output & Bilingual Normalization
        # =====================================================================
        t4 = time.perf_counter()
        fields: Dict[str, List[str]] = {}
        for sp in cur_spans:
            fields.setdefault(sp.slot, []).append(sp.text)

        standardized: Dict[str, str] = {}
        for slot in ADDRESS_SLOTS:
            if slot in fields:
                slot_spans = [s for s in cur_spans if s.slot == slot]
                chosen = slot_spans[0]
                if len(slot_spans) > 1:
                    if slot == "ROAD" and core_profile.dominant != "en":
                        chosen = next(
                            (s for s in slot_spans if s.text.endswith(_CJK_ROAD_SUFFIXES)),
                            slot_spans[0],
                        )
                    elif slot == "ADMIN3" and core_profile.dominant != "en":
                        chosen = next(
                            (s for s in slot_spans if s.text not in _CJK_ZONE_BARE_SET),
                            slot_spans[0],
                        )
                    elif slot == "HOUSE_NO":
                        chosen = next(
                            (s for s in slot_spans if any(c.isdigit() or c == "*" for c in s.text)),
                            slot_spans[0],
                        )
                    elif slot == "POSTCODE":
                        chosen = next(
                            (s for s in slot_spans if sum(1 for c in s.text if c.isdigit() or c == "*") >= 3),
                            slot_spans[0],
                        )
                    elif slot == "RECIPIENT" and form_key_hints:
                        rec_hints = [(hs, he) for hk, hs, he in form_key_hints if hk == "RECIPIENT"]
                        chosen = next(
                            (s for s in slot_spans if any(s.start >= hs and s.end <= he for hs, he in rec_hints)),
                            slot_spans[0],
                        )
                val_for_norm = norm_text[chosen.start : chosen.end] if len(norm_text) == len(raw_text) else chosen.text
                standardized[slot] = self.gazetteer.normalize_slot_value(slot, val_for_norm)

        # Fill missing parent administrative levels inferred by Step 3 hierarchy graph
        for k, v in cur_hver.inferred_missing.items():
            standardized.setdefault(k, v)

        bilingual_alt: Optional[str] = None
        if "ROAD" in standardized:
            bilingual_alt = self.gazetteer.lookup_bilingual_road(standardized["ROAD"])
            if bilingual_alt is None and "ROAD" in fields:
                bilingual_alt = self.gazetteer.lookup_bilingual_road(fields["ROAD"][0])

        steps.append(
            AddressReasoningStep(
                step_id="step_4_standardize_output",
                step_name="跨语种标准化输出",
                executor_id="standardizer_v1",
                passed=True,
                confidence=cur_conf,
                backtracked=False,
                duration_ms=(time.perf_counter() - t4) * 1000.0,
                summary=(
                    f"slots={len(fields)}, standardized={len(standardized)}, "
                    f"bilingual_alt={bilingual_alt or 'none'}"
                ),
                warnings=(),
            )
        )

        total_ms = (time.perf_counter() - t_all) * 1000.0
        trace = AddressReasoningTrace(
            steps=tuple(steps),
            backtrack_count=backtrack_count,
            failed_experts=tuple(failed_experts),
            total_expert_calls=total_calls,
            total_latency_ms=total_ms,
        )
        return AddressCotResult(
            raw_text=raw_text,
            normalized_text=norm_text,
            core_text=core_text,
            script_profile=core_profile,
            tokens=tokens,
            tags=cur_tags,
            spans=cur_spans,
            fields=fields,
            standardized_fields=standardized,
            inferred_fields=dict(cur_hver.inferred_missing),
            bilingual_road_alt=bilingual_alt,
            hierarchy_verification=cur_hver,
            trace=trace,
        )
