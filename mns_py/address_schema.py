from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Sequence, Tuple

AddressSlot = Literal[
    "COUNTRY",
    "ADMIN1",
    "ADMIN2",
    "ADMIN3",
    "TOWN",
    "ROAD",
    "HOUSE_NO",
    "UNIT",
    "POSTCODE",
    "POI_NOISE",
    "RECIPIENT",
    "MOBILE",
    "LANDLINE",
]

ScriptLabel = Literal["zh_hans", "zh_hant", "en", "mixed"]

ADDRESS_SLOTS: Tuple[AddressSlot, ...] = (
    "COUNTRY",
    "ADMIN1",
    "ADMIN2",
    "ADMIN3",
    "TOWN",
    "ROAD",
    "HOUSE_NO",
    "UNIT",
    "POSTCODE",
    "POI_NOISE",
    "RECIPIENT",
    "MOBILE",
    "LANDLINE",
)


def _build_bioes_tags() -> Tuple[str, ...]:
    tags: List[str] = ["O"]
    for slot in ADDRESS_SLOTS:
        tags.append(f"B-{slot}")
        tags.append(f"I-{slot}")
        tags.append(f"E-{slot}")
        tags.append(f"S-{slot}")
    return tuple(tags)


BIOES_TAGS: Tuple[str, ...] = _build_bioes_tags()
TAG_TO_ID: Dict[str, int] = {tag: idx for idx, tag in enumerate(BIOES_TAGS)}
ID_TO_TAG: Dict[int, str] = {idx: tag for idx, tag in enumerate(BIOES_TAGS)}

# Curated strictly-Simplified vs strictly-Traditional high-frequency address characters
SIMP_MARKER_CHARS = frozenset(
    "国省区县镇乡号楼栋门东广湾龙园华邮汇岛卫厅凤阳宝兴双总机场关边馆桥铁站条业厦联达荣丰庆丽莲兰环观涌"
)
TRAD_MARKER_CHARS = frozenset(
    "國臺區縣鎮鄉號樓棟門東廣灣龍園華郵匯島衛廳鳳陽寶興雙總機場關邊館橋鐵站條業廈聯達榮豐慶麗蓮蘭環觀彌邨"
)


@dataclass(frozen=True)
class AddressContract:
    contract_id: str = "mns.address_bioes.v2"
    slots: Tuple[AddressSlot, ...] = ADDRESS_SLOTS
    bioes_tags: Tuple[str, ...] = BIOES_TAGS
    num_classes: int = len(BIOES_TAGS)
    supported_scripts: Tuple[ScriptLabel, ...] = ("zh_hans", "zh_hant", "en", "mixed")


DEFAULT_ADDRESS_CONTRACT = AddressContract()


@dataclass(frozen=True)
class AddressToken:
    text: str
    start: int
    end: int
    kind: Literal["cjk", "alpha", "digit", "mask", "punct"]


@dataclass(frozen=True)
class AddressSpan:
    slot: AddressSlot
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class ScriptProfile:
    dominant: ScriptLabel
    cjk_ratio: float
    latin_ratio: float
    simp_markers: int
    trad_markers: int


@dataclass(frozen=True)
class AddressExample:
    text: str
    script: ScriptLabel
    spans: Tuple[AddressSpan, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "spans", tuple(self.spans))


@dataclass
class SlotMetric:
    slot: AddressSlot
    precision: float
    recall: float
    f1: float
    support: int


@dataclass
class AddressEvalReport:
    sample_count: int
    token_count: int
    token_accuracy: float
    micro_f1: float
    macro_f1: float
    full_address_em: float
    avg_latency_ms: float
    per_slot: List[SlotMetric] = field(default_factory=list)


def is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        (0x4E00 <= code <= 0x9FFF)
        or (0x3400 <= code <= 0x4DBF)
        or (0xF900 <= code <= 0xFAFF)
    )


_SHARED_CJK_CHARS = frozenset("省站涌")


def detect_script_profile(text: str) -> ScriptProfile:
    cjk = 0
    latin = 0
    simp = 0
    trad = 0
    for ch in text:
        if is_cjk_char(ch):
            cjk += 1
            if ch in SIMP_MARKER_CHARS and ch not in _SHARED_CJK_CHARS:
                simp += 1
            if ch in TRAD_MARKER_CHARS and ch not in _SHARED_CJK_CHARS:
                trad += 1
        elif ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            latin += 1

    denom = max(1, cjk + latin)
    cjk_ratio = cjk / denom
    latin_ratio = latin / denom

    if (cjk > 0 and latin >= 5 and cjk_ratio >= 0.15 and latin_ratio >= 0.20) or (
        simp >= 1 and trad >= 1
    ):
        dominant: ScriptLabel = "mixed"
    elif latin > 0 and cjk == 0:
        dominant = "en"
    elif trad > simp:
        dominant = "zh_hant"
    elif cjk > 0:
        dominant = "zh_hans"
    else:
        dominant = "en"

    return ScriptProfile(
        dominant=dominant,
        cjk_ratio=round(cjk_ratio, 4),
        latin_ratio=round(latin_ratio, 4),
        simp_markers=simp,
        trad_markers=trad,
    )


def tokenize_address(text: str) -> List[AddressToken]:
    """
    Deterministic lossless multilingual address tokenizer:
      - CJK characters -> 1 char per token
      - ASCII letters [A-Za-z]+ -> 1 word token
      - ASCII digits [0-9]+ -> 1 numeric token
      - Non-whitespace punctuation -> 1 symbol token
    Preserves exact character [start, end) offsets into original text.
    """
    tokens: List[AddressToken] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        if is_cjk_char(ch):
            tokens.append(AddressToken(text=ch, start=i, end=i + 1, kind="cjk"))
            i += 1
            continue
        if ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            j = i + 1
            while j < n and (("A" <= text[j] <= "Z") or ("a" <= text[j] <= "z")):
                j += 1
            tokens.append(AddressToken(text=text[i:j], start=i, end=j, kind="alpha"))
            i = j
            continue
        if "0" <= ch <= "9":
            j = i + 1
            while j < n and ("0" <= text[j] <= "9"):
                j += 1
            tokens.append(AddressToken(text=text[i:j], start=i, end=j, kind="digit"))
            i = j
            continue
        if ch in ("*", "＊"):
            j = i + 1
            while j < n and text[j] in ("*", "＊"):
                j += 1
            tokens.append(AddressToken(text=text[i:j], start=i, end=j, kind="mask"))
            i = j
            continue
        tokens.append(AddressToken(text=ch, start=i, end=i + 1, kind="punct"))
        i += 1
    return tokens


def spans_to_bioes(
    tokens: Sequence[AddressToken], spans: Sequence[AddressSpan]
) -> List[str]:
    tags = ["O"] * len(tokens)
    for sp in spans:
        matched_indices = [
            idx
            for idx, tok in enumerate(tokens)
            if tok.start >= sp.start and tok.end <= sp.end
        ]
        if not matched_indices:
            continue
        if len(matched_indices) == 1:
            tags[matched_indices[0]] = f"S-{sp.slot}"
        else:
            tags[matched_indices[0]] = f"B-{sp.slot}"
            for mid in matched_indices[1:-1]:
                tags[mid] = f"I-{sp.slot}"
            tags[matched_indices[-1]] = f"E-{sp.slot}"
    return tags


def bioes_to_spans(
    raw_text: str,
    tokens: Sequence[AddressToken],
    tags: Sequence[str],
) -> List[AddressSpan]:
    spans: List[AddressSpan] = []
    cur_slot: Optional[AddressSlot] = None
    cur_start: int = -1
    cur_end: int = -1

    def _flush() -> None:
        nonlocal cur_slot, cur_start, cur_end
        if cur_slot is not None and cur_start >= 0 and cur_end >= cur_start:
            spans.append(
                AddressSpan(
                    slot=cur_slot,
                    start=cur_start,
                    end=cur_end,
                    text=raw_text[cur_start:cur_end],
                )
            )
        cur_slot = None
        cur_start = -1
        cur_end = -1

    for tok, tag in zip(tokens, tags):
        if tag == "O" or "-" not in tag:
            _flush()
            continue
        prefix, slot_str = tag.split("-", 1)
        slot = slot_str  # type: ignore[assignment]
        if prefix == "S":
            _flush()
            spans.append(
                AddressSpan(
                    slot=slot,  # type: ignore[arg-type]
                    start=tok.start,
                    end=tok.end,
                    text=raw_text[tok.start : tok.end],
                )
            )
        elif prefix == "B":
            _flush()
            cur_slot = slot  # type: ignore[assignment]
            cur_start = tok.start
            cur_end = tok.end
        elif prefix == "I":
            if cur_slot == slot:
                cur_end = tok.end
            else:
                _flush()
                cur_slot = slot  # type: ignore[assignment]
                cur_start = tok.start
                cur_end = tok.end
        elif prefix == "E":
            if cur_slot == slot:
                cur_end = tok.end
                _flush()
            else:
                _flush()
                spans.append(
                    AddressSpan(
                        slot=slot,  # type: ignore[arg-type]
                        start=tok.start,
                        end=tok.end,
                        text=raw_text[tok.start : tok.end],
                    )
                )
    _flush()
    return spans


def evaluate_address_predictions(
    gold_examples: Sequence[AddressExample],
    pred_tag_sequences: Sequence[Sequence[str]],
    *,
    total_latency_ms: float = 0.0,
) -> AddressEvalReport:
    if len(gold_examples) != len(pred_tag_sequences):
        raise ValueError("gold_examples and pred_tag_sequences must have equal length.")

    total_tokens = 0
    correct_tokens = 0
    full_em_count = 0

    tp_map: Dict[AddressSlot, int] = {s: 0 for s in ADDRESS_SLOTS}
    fp_map: Dict[AddressSlot, int] = {s: 0 for s in ADDRESS_SLOTS}
    fn_map: Dict[AddressSlot, int] = {s: 0 for s in ADDRESS_SLOTS}

    for ex, pred_tags in zip(gold_examples, pred_tag_sequences):
        tokens = tokenize_address(ex.text)
        gold_tags = spans_to_bioes(tokens, ex.spans)
        if len(pred_tags) != len(gold_tags):
            raise ValueError(
                f"Tag length mismatch: expected {len(gold_tags)}, got {len(pred_tags)}"
            )

        for gt, pt in zip(gold_tags, pred_tags):
            total_tokens += 1
            if gt == pt:
                correct_tokens += 1

        gold_set = {(sp.slot, sp.start, sp.end) for sp in ex.spans}
        pred_spans = bioes_to_spans(ex.text, tokens, pred_tags)
        pred_set = {(sp.slot, sp.start, sp.end) for sp in pred_spans}

        if gold_set == pred_set:
            full_em_count += 1

        for item in pred_set:
            slot = item[0]
            if item in gold_set:
                tp_map[slot] += 1
            else:
                fp_map[slot] += 1
        for item in gold_set:
            slot = item[0]
            if item not in pred_set:
                fn_map[slot] += 1

    per_slot: List[SlotMetric] = []
    f1_active: List[float] = []
    total_tp = sum(tp_map.values())
    total_fp = sum(fp_map.values())
    total_fn = sum(fn_map.values())

    for slot in ADDRESS_SLOTS:
        tp = tp_map[slot]
        fp = fp_map[slot]
        fn = fn_map[slot]
        support = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_slot.append(
            SlotMetric(slot=slot, precision=prec, recall=rec, f1=f1, support=support)
        )
        if support > 0:
            f1_active.append(f1)

    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (
        (2.0 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0
    )
    macro_f1 = sum(f1_active) / len(f1_active) if f1_active else 0.0
    n = max(1, len(gold_examples))

    return AddressEvalReport(
        sample_count=len(gold_examples),
        token_count=total_tokens,
        token_accuracy=correct_tokens / max(1, total_tokens),
        micro_f1=micro_f1,
        macro_f1=macro_f1,
        full_address_em=full_em_count / n,
        avg_latency_ms=round(total_latency_ms / n, 4),
        per_slot=per_slot,
    )
