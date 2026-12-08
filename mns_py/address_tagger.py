from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence, Tuple

from .address_schema import (
    ADDRESS_SLOTS,
    BIOES_TAGS,
    DEFAULT_ADDRESS_CONTRACT,
    ID_TO_TAG,
    SIMP_MARKER_CHARS,
    TAG_TO_ID,
    TRAD_MARKER_CHARS,
    AddressContract,
    AddressExample,
    AddressSlot,
    AddressSpan,
    AddressToken,
    ScriptLabel,
    ScriptProfile,
    bioes_to_spans,
    detect_script_profile,
    spans_to_bioes,
    tokenize_address,
)
from .crypto import compute_packet_checksum
from .mlp import CpuMlp
from .types import (
    EpochMetric,
    KnowledgePacket,
    ModelSnapshot,
    ProvenanceEntry,
    SequenceKnowledgeSample,
)

ADDRESS_FEATURE_DIM = 112

# Keyword/suffix sets for multilingual address & contact cue features (identical in Python & TS)
KW_COUNTRY = frozenset({"中国", "中國", "香港", "澳门", "澳門", "台湾", "台灣", "usa", "us", "uk", "canada", "ca", "australia", "au", "hk", "tw", "cn", "china"})
KW_ADMIN1 = frozenset({"省", "州", "ny", "ca", "tx", "fl", "wa", "on", "bc", "nsw", "vic", "california", "texas", "york"})
KW_ADMIN2 = frozenset({"市", "郡", "盟", "city", "london", "toronto", "sydney", "seattle", "austin", "boston"})
KW_ADMIN3 = frozenset({"区", "區", "县", "縣", "旗", "乡", "鄉"})
KW_TOWN = frozenset({"街", "道", "镇", "鎮", "乡", "鄉", "里", "村", "堂"})
KW_ROAD = frozenset({"路", "街", "道", "段", "st", "ave", "rd", "blvd", "dr", "ln", "way", "pl", "street", "avenue", "road", "boulevard", "drive", "parkway"})
KW_HOUSE = frozenset({"号", "號", "弄", "巷", "no", "#"})
KW_UNIT = frozenset({"栋", "棟", "幢", "座", "单", "單", "元", "楼", "樓", "层", "層", "室", "房", "户", "戶", "邨", "苑", "棚", "档", "檔", "排", "铺", "舖", "仓", "倉", "apt", "suite", "ste", "unit", "flat", "fl", "rm", "bldg", "tower", "block"})
KW_NOISE = frozenset({"备", "備", "注", "註", "丰", "巢", "快", "递", "遞", "柜", "櫃", "工", "作", "日", "送", "达", "達", "放", "近", "致"})
KW_RECIPIENT_TITLE = frozenset({"先", "生", "女", "士", "小", "姐", "总", "總", "老", "师", "師", "收", "转", "轉", "交", "mr", "ms", "mrs", "miss", "dr", "attn"})
KW_PHONE_CUE = frozenset({"手", "机", "機", "电", "電", "话", "話", "固", "座", "分", "转", "轉", "tel", "phone", "mob", "mobile", "cell", "ext", "call"})
KW_SURNAME = frozenset(
    "王李张刘陈杨黄赵周吴徐孙马朱胡郭何高林罗郑梁谢宋唐许韩冯邓曹彭曾肖田董袁潘于蒋蔡余杜叶程苏魏吕丁任沈姚卢姜崔钟谭陆汪范金石廖贾夏韦傅方白邹孟熊秦邱江尹薛闫段雷侯龙史陶黎贺顾毛郝龚邵万钱严覃武戴莫孔向汤張劉陳楊黃趙吳馬許韓鄧謝蘇呂蔣葉盧鍾陸譚賈韋賴歐陽"
)
_PHONE_SEP_TOKENS = frozenset({"-", "#", ",", "(", ")", "+", "转", "轉", "ext"})
_EXT_SEP_TOKENS = frozenset({"-", "#", ",", "转", "轉", "ext"})


def fnv1a_32(text: str) -> int:
    """Deterministic UTF-8 FNV-1a 32-bit unsigned hash (bit-identical to TypeScript)."""
    h = 0x811C9DC5
    for b in text.encode("utf-8"):
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return h


def _add_hashed_feature(feats: List[float], key: str, offset: int, buckets: int, weight: float = 1.0) -> None:
    h = fnv1a_32(key)
    idx = h % buckets
    sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
    feats[offset + idx] += sign * weight


def extract_address_token_features(tokens: Sequence[AddressToken], index: int) -> List[float]:
    """
    Extracts a deterministic 96-dim dense feature vector for `tokens[index]`:
      [0..23]  : current token signed hash (24 buckets)
      [24..39] : prefix/suffix & bigram cue hash (16 buckets)
      [40..51] : prev token (t-1) hash (12 buckets)
      [52..63] : next token (t+1) hash (12 buckets)
      [64..71] : wide context (t-2, t+2) hash (8 buckets)
      [72..95] : 24 explicit structural, script & multilingual keyword features
    """
    feats = [0.0] * ADDRESS_FEATURE_DIM
    n = len(tokens)
    tok = tokens[index]
    low = tok.text.lower()

    # Hashed lexical & context buckets
    _add_hashed_feature(feats, f"w:{low}", 0, 24, 1.0)
    if len(low) >= 1:
        _add_hashed_feature(feats, f"p1:{low[0]}", 24, 16, 0.7)
        _add_hashed_feature(feats, f"s1:{low[-1]}", 24, 16, 0.7)
    if len(low) >= 2:
        _add_hashed_feature(feats, f"s2:{low[-2:]}", 24, 16, 0.7)

    prev_tok = tokens[index - 1] if index > 0 else None
    next_tok = tokens[index + 1] if index + 1 < n else None
    prev2_tok = tokens[index - 2] if index > 1 else None
    next2_tok = tokens[index + 2] if index + 2 < n else None

    _add_hashed_feature(feats, f"prev:{prev_tok.text.lower() if prev_tok else '<BOS>'}", 40, 12, 0.9)
    _add_hashed_feature(feats, f"next:{next_tok.text.lower() if next_tok else '<EOS>'}", 52, 12, 0.9)
    _add_hashed_feature(feats, f"p2:{prev2_tok.text.lower() if prev2_tok else '<BOS2>'}", 64, 8, 0.6)
    _add_hashed_feature(feats, f"n2:{next2_tok.text.lower() if next2_tok else '<EOS2>'}", 64, 8, 0.6)

    # Bigram boundary cues into prefix/suffix block
    if prev_tok is not None:
        _add_hashed_feature(feats, f"bi_l:{prev_tok.text.lower()}_{low}", 24, 16, 0.5)
    if next_tok is not None:
        _add_hashed_feature(feats, f"bi_r:{low}_{next_tok.text.lower()}", 24, 16, 0.5)

    # 24 explicit dense cues starting at index 72
    base = 72
    feats[base + 0] = index / max(1, n - 1) if n > 1 else 0.0
    feats[base + 1] = 1.0 if index == 0 else 0.0
    feats[base + 2] = 1.0 if index == n - 1 else 0.0
    feats[base + 3] = 1.0 if tok.kind == "cjk" else 0.0
    feats[base + 4] = 1.0 if tok.kind == "alpha" else 0.0
    feats[base + 5] = 1.0 if tok.kind == "digit" else 0.0
    feats[base + 6] = 1.0 if tok.kind == "punct" else 0.0
    feats[base + 7] = 1.0 if (tok.kind == "alpha" and tok.text.isupper()) else 0.0
    feats[base + 8] = 1.0 if (tok.kind == "alpha" and tok.text[0].isupper() and not tok.text.isupper()) else 0.0
    feats[base + 9] = min(1.0, len(tok.text) / 6.0) if tok.kind == "digit" else 0.0
    feats[base + 10] = 1.0 if (tok.kind == "digit" and len(tok.text) in (5, 6)) else 0.0
    feats[base + 11] = 1.0 if (tok.kind == "cjk" and tok.text in SIMP_MARKER_CHARS) else 0.0
    feats[base + 12] = 1.0 if (tok.kind == "cjk" and tok.text in TRAD_MARKER_CHARS) else 0.0

    # Keyword & neighbor cues
    feats[base + 13] = 1.0 if low in KW_COUNTRY else 0.0
    feats[base + 14] = 1.0 if low in KW_ADMIN1 else 0.0
    is_market_shi = low == "市" and (
        (next_tok is not None and next_tok.text in ("场", "場"))
        or (prev_tok is not None and prev_tok.text in ("超", "夜", "集"))
    )
    feats[base + 15] = 1.0 if (low in KW_ADMIN2 and not is_market_shi) else 0.0
    feats[base + 16] = 1.0 if low in KW_ADMIN3 else 0.0
    feats[base + 17] = 1.0 if low in KW_TOWN else 0.0
    feats[base + 18] = 1.0 if low in KW_ROAD else 0.0
    feats[base + 19] = 1.0 if low in KW_HOUSE else 0.0
    feats[base + 20] = 1.0 if low in KW_UNIT else 0.0
    feats[base + 21] = 1.0 if low in KW_NOISE else 0.0
    feats[base + 22] = 1.0 if (prev_tok is not None and prev_tok.kind == "digit") else 0.0
    feats[base + 23] = 1.0 if (next_tok is not None and next_tok.kind == "digit") else 0.0

    # 16 contact / phone (mobile, virtual ext, 700, 95013, landline) / mask features [96..111]
    feats[base + 24] = 1.0 if tok.kind == "mask" else 0.0
    feats[base + 25] = 1.0 if (
        (prev_tok is not None and prev_tok.kind == "mask")
        or (next_tok is not None and next_tok.kind == "mask")
    ) else 0.0
    feats[base + 26] = 1.0 if (
        tok.kind == "digit" and len(tok.text) == 11 and tok.text[0] == "1" and tok.text[1] in "3456789"
    ) else 0.0
    feats[base + 27] = 1.0 if (
        tok.kind == "digit" and len(tok.text) >= 11 and tok.text.startswith("700")
    ) else 0.0
    feats[base + 28] = 1.0 if (
        tok.kind == "digit" and len(tok.text) >= 9 and tok.text.startswith("95013")
    ) else 0.0
    feats[base + 29] = 1.0 if (
        tok.kind == "digit"
        and (tok.text in ("400", "800") or (len(tok.text) in (3, 4) and tok.text[0] == "0"))
    ) else 0.0
    feats[base + 30] = 1.0 if (tok.kind == "digit" and len(tok.text) in (7, 8)) else 0.0
    feats[base + 31] = 1.0 if (
        tok.kind == "digit"
        and len(tok.text) == 3
        and tok.text[0] == "1"
        and tok.text[1] in "3456789"
        and next_tok is not None
        and next_tok.kind in ("mask", "punct")
    ) else 0.0
    feats[base + 32] = 1.0 if (
        tok.kind == "digit"
        and tok.text in ("700", "95013")
        and next_tok is not None
        and next_tok.kind in ("mask", "punct", "digit")
    ) else 0.0
    feats[base + 33] = 1.0 if (
        low in _PHONE_SEP_TOKENS
        and (
            (prev_tok is not None and prev_tok.kind in ("digit", "mask"))
            or (next_tok is not None and next_tok.kind in ("digit", "mask"))
        )
    ) else 0.0
    feats[base + 34] = 1.0 if low in KW_PHONE_CUE else 0.0
    feats[base + 35] = 1.0 if low in KW_RECIPIENT_TITLE else 0.0
    feats[base + 36] = 1.0 if (tok.kind == "cjk" and tok.text in KW_SURNAME) else 0.0
    feats[base + 37] = 1.0 if (
        (prev_tok is not None and prev_tok.text in (":", "：", "收", "转", "轉"))
        or (prev2_tok is not None and prev2_tok.text in (":", "："))
    ) else 0.0
    feats[base + 38] = 1.0 if (
        next_tok is not None and next_tok.text.lower() in KW_RECIPIENT_TITLE
    ) else 0.0
    feats[base + 39] = 1.0 if (
        tok.kind in ("digit", "mask")
        and 3 <= len(tok.text) <= 6
        and prev_tok is not None
        and prev_tok.text.lower() in _EXT_SEP_TOKENS
    ) else 0.0

    return feats


def _split_tag(tag: str) -> Tuple[str, str]:
    if tag == "O" or "-" not in tag:
        return "O", ""
    p, s = tag.split("-", 1)
    return p, s


def is_legal_bioes_start(tag: str) -> bool:
    p, _ = _split_tag(tag)
    return p in ("O", "B", "S")


def is_legal_bioes_end(tag: str) -> bool:
    p, _ = _split_tag(tag)
    return p in ("O", "E", "S")


def is_legal_bioes_transition(prev_tag: str, next_tag: str) -> bool:
    p1, s1 = _split_tag(prev_tag)
    p2, s2 = _split_tag(next_tag)
    if p1 in ("O", "E", "S"):
        return p2 in ("O", "B", "S")
    # p1 in ("B", "I") -> must continue or close SAME slot
    return p2 in ("I", "E") and s1 == s2


def _build_legal_transition_table() -> Tuple[List[bool], List[bool], List[List[int]]]:
    num_tags = len(BIOES_TAGS)
    start_ok = [is_legal_bioes_start(t) for t in BIOES_TAGS]
    end_ok = [is_legal_bioes_end(t) for t in BIOES_TAGS]
    prev_allowed: List[List[int]] = [[] for _ in range(num_tags)]
    for j, next_t in enumerate(BIOES_TAGS):
        for i, prev_t in enumerate(BIOES_TAGS):
            if is_legal_bioes_transition(prev_t, next_t):
                prev_allowed[j].append(i)
    return start_ok, end_ok, prev_allowed


_START_OK, _END_OK, _PREV_ALLOWED = _build_legal_transition_table()
_END_OK_IDS = tuple(i for i, ok in enumerate(_END_OK) if ok)
_CONT_PAIRS = tuple(
    (tuple(_PREV_ALLOWED[c]) if not _START_OK[c] else ())
    for c in range(len(BIOES_TAGS))
)


_EN_DOT_ABBR_PREFIXES = frozenset({
    "st", "ave", "rd", "blvd", "dr", "ln", "apt", "ste", "fl", "no", "ext",
    "mr", "ms", "mrs", "mt", "ft", "n", "s", "e", "w", "ne", "nw", "se", "sw",
})


def compute_decode_constraints(
    tokens: Sequence[AddressToken],
    boundary_after: Optional[Sequence[bool]] = None,
) -> Tuple[List[bool], List[bool]]:
    """
    Phase 1.2 decoding constraints (zero weight change):
      1. `force_o_mask[t]`: residual non-connector `punct` tokens are forced to `O`.
         Preserves intra-entity connectors (`-`/`#`/`/` between digits/masks, `+` before digits,
         `.` after English abbreviations or between digits, `(`/`)` around 3-digit US/CA area codes).
      2. `hard_boundary_before[t]`: True when a hard separator occurred between tokens[t-1] and
         tokens[t], preventing any entity from crossing a hard separator (`I-*` / `E-*` forbidden).
    """
    n = len(tokens)
    force_o = [False] * n
    hard_before = [False] * n

    for i, tok in enumerate(tokens):
        if i > 0 and boundary_after is not None:
            prev_end = tokens[i - 1].end
            cur_start = tok.start
            lo = max(0, prev_end - 1)
            hi = min(len(boundary_after), max(cur_start, prev_end))
            for pos in range(lo, hi):
                if boundary_after[pos]:
                    hard_before[i] = True
                    break

        if tok.kind != "punct":
            continue

        prev_tok = tokens[i - 1] if i > 0 else None
        next_tok = tokens[i + 1] if i + 1 < n else None
        ch = tok.text

        keep_punct = False
        if ch == "-":
            if (
                prev_tok is not None
                and next_tok is not None
                and prev_tok.kind in ("digit", "mask")
                and next_tok.kind in ("digit", "mask")
            ):
                keep_punct = True
        elif ch == "#":
            if (
                prev_tok is not None
                and next_tok is not None
                and prev_tok.kind in ("digit", "mask")
                and next_tok.kind in ("digit", "mask")
            ):
                keep_punct = True
        elif ch == "/":
            if (
                prev_tok is not None
                and next_tok is not None
                and prev_tok.kind == "digit"
                and next_tok.kind == "digit"
            ):
                keep_punct = True
        elif ch == "+":
            if next_tok is not None and next_tok.kind == "digit":
                keep_punct = True
        elif ch == ".":
            if (
                prev_tok is not None
                and prev_tok.kind == "alpha"
                and prev_tok.text.lower() in _EN_DOT_ABBR_PREFIXES
            ):
                keep_punct = True
            elif (
                prev_tok is not None
                and next_tok is not None
                and prev_tok.kind == "digit"
                and next_tok.kind == "digit"
            ):
                keep_punct = True
        elif ch in ("(", ")", "（", "）", "【", "】", "[", "]"):
            keep_punct = True
        elif ch in (":", "："):
            if i >= 2 and (tokens[i - 2].text + tokens[i - 1].text) in (
                "备注", "備註", "留言", "说明", "說明", "提示",
            ):
                keep_punct = True
        elif ch in (",", "，"):
            if (
                prev_tok is not None
                and next_tok is not None
                and prev_tok.kind in ("digit", "mask")
                and next_tok.kind in ("digit", "mask")
                and 3 <= len(next_tok.text) <= 6
            ):
                keep_punct = True

        if not keep_punct:
            force_o[i] = True

    return force_o, hard_before


def viterbi_decode_bioes(
    probs_seq: Sequence[Sequence[float]],
    *,
    force_o_mask: Optional[Sequence[bool]] = None,
    hard_boundary_before: Optional[Sequence[bool]] = None,
) -> List[str]:
    """
    Constrained Viterbi decoder over token probability distributions.
    Guarantees 100% structurally valid BIOES sequences (no orphan I-/E- or unclosed B-/I-).
    O(T * |tags|) fast path exploiting shared closed-state predecessors for O/B/S tags.
    Optionally enforces:
      - `force_o_mask[t] == True`: forces token `t` to tag `O` (non-O emissions set to -inf).
      - `hard_boundary_before[t] == True`: forbids `I-*` / `E-*` at token `t` so entities cannot
        cross hard separators.
    """
    t_len = len(probs_seq)
    if t_len == 0:
        return []
    num_tags = len(BIOES_TAGS)
    neg_inf = -1e18
    _log = math.log

    dp: List[List[float]] = [[neg_inf] * num_tags for _ in range(t_len)]
    backptr: List[List[int]] = [[-1] * num_tags for _ in range(t_len)]

    p0_row = probs_seq[0]
    dp0 = dp[0]
    force_o_0 = bool(force_o_mask[0]) if force_o_mask is not None and len(force_o_mask) > 0 else False
    for c in range(num_tags):
        if not _START_OK[c]:
            continue
        if force_o_0 and c != 0:
            continue
        pv = float(p0_row[c])
        dp0[c] = _log(pv if pv > 1e-9 else 1e-9)

    for t in range(1, t_len):
        prev_dp = dp[t - 1]
        cur_dp = dp[t]
        cur_bp = backptr[t]
        probs_t = probs_seq[t]
        f_o = bool(force_o_mask[t]) if force_o_mask is not None and t < len(force_o_mask) else False
        h_b = bool(hard_boundary_before[t]) if hard_boundary_before is not None and t < len(hard_boundary_before) else False

        best_closed_score = neg_inf
        best_closed_prev = -1
        for p in _END_OK_IDS:
            sc = prev_dp[p]
            if sc > best_closed_score:
                best_closed_score = sc
                best_closed_prev = p

        for c in range(num_tags):
            if f_o and c != 0:
                continue
            if h_b and not _START_OK[c]:
                continue
            pv = float(probs_t[c])
            emit = _log(pv if pv > 1e-9 else 1e-9)
            if _START_OK[c]:
                if best_closed_score > neg_inf * 0.5:
                    cur_dp[c] = best_closed_score + emit
                    cur_bp[c] = best_closed_prev
            else:
                p_a, p_b = _CONT_PAIRS[c]
                s_a = prev_dp[p_a]
                s_b = prev_dp[p_b]
                if s_b > s_a:
                    if s_b > neg_inf * 0.5:
                        cur_dp[c] = s_b + emit
                        cur_bp[c] = p_b
                else:
                    if s_a > neg_inf * 0.5:
                        cur_dp[c] = s_a + emit
                        cur_bp[c] = p_a

    best_last = 0
    best_last_score = neg_inf
    last_dp = dp[t_len - 1]
    for c in _END_OK_IDS:
        if last_dp[c] > best_last_score:
            best_last_score = last_dp[c]
            best_last = c

    path_ids = [0] * t_len
    cur = best_last
    for t in range(t_len - 1, -1, -1):
        path_ids[t] = cur
        cur = backptr[t][cur] if t > 0 else 0
        if cur < 0:
            cur = 0

    return [ID_TO_TAG[cid] for cid in path_ids]


@dataclass
class AddressParseResult:
    text: str
    script_profile: ScriptProfile
    tokens: List[AddressToken]
    tags: List[str]
    spans: List[AddressSpan]
    fields: Dict[str, List[str]]
    avg_confidence: float
    latency_ms: float


class AddressSequenceTagger:
    """
    M1 CPU-First Multilingual Address Sequence Tagger Expert.
    Combines deterministic 96-dim FNV-1a/keyword context features, a multi-class
    Softmax/Cross-Entropy CpuMlp, and constrained Viterbi BIOES decoding.
    """

    def __init__(
        self,
        *,
        expert_id: str = "addr_expert_multilingual",
        script_specialty: ScriptLabel = "mixed",
        hidden_dim: int = 64,
        seed: int = 202603,
        contract: AddressContract = DEFAULT_ADDRESS_CONTRACT,
    ) -> None:
        self.expert_id = expert_id
        self.script_specialty = script_specialty
        self.contract = contract
        self._mlp = CpuMlp(
            layer_sizes=(ADDRESS_FEATURE_DIM, hidden_dim, self.contract.num_classes),
            seed=seed,
        )
        self._model_version = "v1.0.0"

    @property
    def layer_sizes(self) -> Tuple[int, ...]:
        return self._mlp.layer_sizes

    @property
    def parameter_count(self) -> int:
        return self._mlp.parameter_count

    @property
    def model_version(self) -> str:
        return self._model_version

    def clone(self) -> "AddressSequenceTagger":
        replica = AddressSequenceTagger(
            expert_id=self.expert_id,
            script_specialty=self.script_specialty,
            hidden_dim=self._mlp.layer_sizes[1],
            seed=1,
        )
        replica._mlp = self._mlp.clone()
        replica._model_version = self._model_version
        return replica

    def export_snapshot(self) -> ModelSnapshot:
        w, b = self._mlp.export_parameters()
        return ModelSnapshot(
            weights=w,
            biases=b,
            model_version=self._model_version,
            known_tasks=[self.contract.contract_id, self.script_specialty],
            created_at=datetime.now(timezone.utc).isoformat(),
        )

    def restore_snapshot(self, snapshot: ModelSnapshot) -> None:
        self._mlp.import_parameters(snapshot.weights, snapshot.biases)
        self._model_version = snapshot.model_version

    def train(
        self,
        examples: Sequence[AddressExample],
        *,
        epochs: int = 40,
        batch_size: int = 64,
        learning_rate: float = 0.015,
        seed: int = 202603,
        lr_decay: str = "cosine",
    ) -> List[EpochMetric]:
        feats: List[List[float]] = []
        labels: List[int] = []
        for ex in examples:
            tokens = tokenize_address(ex.text)
            tags = spans_to_bioes(tokens, ex.spans)
            for idx, tag in enumerate(tags):
                feats.append(extract_address_token_features(tokens, idx))
                labels.append(TAG_TO_ID[tag])
        return self._mlp.fit_classification(
            feats,
            labels,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            seed=seed,
            lr_decay=lr_decay,
        )

    def train_from_soft_sequences(
        self,
        texts: Sequence[str],
        soft_prob_sequences: Sequence[Sequence[Sequence[float]]],
        *,
        epochs: int = 40,
        batch_size: int = 64,
        learning_rate: float = 0.015,
        seed: int = 202603,
        lr_decay: str = "cosine",
    ) -> List[EpochMetric]:
        feats: List[List[float]] = []
        targets: List[Sequence[float]] = []
        for text, prob_seq in zip(texts, soft_prob_sequences):
            tokens = tokenize_address(text)
            if len(tokens) != len(prob_seq):
                raise ValueError("Token count mismatch with soft probability sequence.")
            for idx, p_vec in enumerate(prob_seq):
                feats.append(extract_address_token_features(tokens, idx))
                targets.append(p_vec)
        return self._mlp.fit_classification(
            feats,
            targets,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            seed=seed,
            lr_decay=lr_decay,
        )

    def predict_token_probs(self, text: str) -> Tuple[List[AddressToken], List[List[float]]]:
        tokens = tokenize_address(text)
        if not tokens:
            return [], []
        feats = [extract_address_token_features(tokens, i) for i in range(len(tokens))]
        probs = self._mlp.predict_proba_batch(feats)
        return tokens, probs

    def parse(
        self,
        text: str,
        *,
        use_viterbi: bool = True,
        force_o_mask: Optional[Sequence[bool]] = None,
        hard_boundary_before: Optional[Sequence[bool]] = None,
    ) -> AddressParseResult:
        t0 = time.perf_counter()
        profile = detect_script_profile(text)
        tokens, probs = self.predict_token_probs(text)
        if not tokens:
            return AddressParseResult(
                text=text,
                script_profile=profile,
                tokens=[],
                tags=[],
                spans=[],
                fields={},
                avg_confidence=0.0,
                latency_ms=0.0,
            )

        if use_viterbi:
            tags = viterbi_decode_bioes(
                probs,
                force_o_mask=force_o_mask,
                hard_boundary_before=hard_boundary_before,
            )
        else:
            tags = [
                ID_TO_TAG[max(range(len(p)), key=lambda c: p[c])] for p in probs
            ]

        conf_sum = sum(probs[i][TAG_TO_ID[tags[i]]] for i in range(len(tags)))
        spans = bioes_to_spans(text, tokens, tags)
        fields: Dict[str, List[str]] = {}
        for sp in spans:
            fields.setdefault(sp.slot, []).append(sp.text)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return AddressParseResult(
            text=text,
            script_profile=profile,
            tokens=tokens,
            tags=tags,
            spans=spans,
            fields=fields,
            avg_confidence=conf_sum / len(tags),
            latency_ms=round(elapsed_ms, 4),
        )


# ---------------------------------------------------------------------------
# M1 Starter Multilingual Address Corpus (Disjoint Train / Holdout)
# ---------------------------------------------------------------------------

def _assemble_example(
    parts: Sequence[Tuple[Optional[AddressSlot], str]],
    script: ScriptLabel,
    sep: str = "",
) -> AddressExample:
    text_chunks: List[str] = []
    spans: List[AddressSpan] = []
    cursor = 0
    for idx, (slot, chunk) in enumerate(parts):
        if idx > 0 and sep:
            text_chunks.append(sep)
            cursor += len(sep)
        start = cursor
        text_chunks.append(chunk)
        cursor += len(chunk)
        if slot is not None:
            spans.append(AddressSpan(slot=slot, start=start, end=cursor, text=chunk))
    return AddressExample(text="".join(text_chunks), script=script, spans=tuple(spans))


def build_m1_starter_address_corpus(
    seed: int = 202603,
) -> Tuple[List[AddressExample], List[AddressExample]]:
    """
    Generates a clean starter corpus spanning Simplified Chinese, Traditional Chinese
    (TW/HK), English (US/UK), and Cross-Border Mixed addresses with strictly disjoint
    train and holdout splits (zero text overlap) to validate M0 + M1 end-to-end.
    """
    rng = random.Random(seed)
    all_examples: List[AddressExample] = []

    # 1) Simplified Chinese (Mainland)
    zh_hans_places = [
        ("广东省", "深圳市", "南山区", "粤海街道", "518057"),
        ("江苏省", "苏州市", "工业园区", "娄葑街道", "215021"),
        ("浙江省", "杭州市", "西湖区", "文新街道", "310012"),
        ("四川省", "成都市", "武侯区", "玉林街道", "610041"),
        ("湖北省", "武汉市", "洪山区", "关山街道", "430074"),
        ("广东省", "广州市", "天河区", "石牌街道", "510630"),
    ]
    zh_hans_roads = ["高新南一道", "科技中二路", "文三西路", "人民南路", "光谷大道", "天河路", "中山大道", "解放北路"]
    zh_hans_houses = ["9号", "18号", "66号", "108号", "256号", "302号"]
    zh_hans_units = ["3栋502室", "A座1201室", "2单元801室", "B栋4楼405室"]

    for _ in range(90):
        a1, a2, a3, town, zipc = rng.choice(zh_hans_places)
        road = rng.choice(zh_hans_roads)
        hno = rng.choice(zh_hans_houses)
        unit = rng.choice(zh_hans_units)
        parts: List[Tuple[Optional[AddressSlot], str]] = [
            ("ADMIN1", a1),
            ("ADMIN2", a2),
            ("ADMIN3", a3),
            ("TOWN", town),
            ("ROAD", road),
            ("HOUSE_NO", hno),
            ("UNIT", unit),
        ]
        if rng.random() < 0.45:
            parts.append(("POSTCODE", zipc))
        all_examples.append(_assemble_example(parts, "zh_hans", sep=""))

    # 2) Traditional Chinese (Taiwan / Hong Kong)
    zh_hant_places = [
        ("臺灣", "臺北市", "信義區", "市府路", "110"),
        ("臺灣", "新北市", "板橋區", "中山路一段", "220"),
        ("臺灣", "臺中市", "西屯區", "臺灣大道三段", "407"),
        ("臺灣", "高雄市", "苓雅區", "四維三路", "802"),
        ("香港", "九龍", "旺角區", "彌敦道", "999077"),
        ("香港", "港島", "灣仔區", "軒尼詩道", "999077"),
    ]
    zh_hant_houses = ["1號", "28號", "100號", "3巷12號", "5弄8號", "688號"]
    zh_hant_units = ["3樓", "12樓A室", "B座8樓", "5棟203室"]

    for _ in range(90):
        c, a2, a3, road, zipc = rng.choice(zh_hant_places)
        hno = rng.choice(zh_hant_houses)
        unit = rng.choice(zh_hant_units)
        parts_t: List[Tuple[Optional[AddressSlot], str]] = [
            ("COUNTRY", c),
            ("ADMIN2", a2),
            ("ADMIN3", a3),
            ("ROAD", road),
            ("HOUSE_NO", hno),
            ("UNIT", unit),
        ]
        if rng.random() < 0.45:
            parts_t.insert(0, ("POSTCODE", zipc))
        all_examples.append(_assemble_example(parts_t, "zh_hant", sep=""))

    # 3) English (US / UK / CA reverse hierarchy)
    en_cities = [
        ("New York", "NY", "10118", "USA"),
        ("San Francisco", "CA", "94107", "USA"),
        ("Seattle", "WA", "98109", "USA"),
        ("Austin", "TX", "78701", "USA"),
        ("Toronto", "ON", "54321", "Canada"),
        ("Boston", "MA", "02110", "USA"),
    ]
    en_roads = ["Fifth Ave", "Market St", "Pine St", "Congress Ave", "King St", "Main Blvd"]
    en_houses = ["350", "88", "420", "1200", "75", "512"]
    en_units = ["Apt 4B", "Suite 200", "Unit 12A", "Flat 3C"]

    for _ in range(90):
        city, st, zipc, country = rng.choice(en_cities)
        road = rng.choice(en_roads)
        hno = rng.choice(en_houses)
        unit = rng.choice(en_units)
        parts_e: List[Tuple[Optional[AddressSlot], str]] = [
            ("UNIT", unit),
            (None, ","),
            ("HOUSE_NO", hno),
            ("ROAD", road),
            (None, ","),
            ("ADMIN2", city),
            (None, ","),
            ("ADMIN1", st),
            ("POSTCODE", zipc),
            (None, ","),
            ("COUNTRY", country),
        ]
        all_examples.append(_assemble_example(parts_e, "en", sep=" "))

    # 4) Cross-border Mixed (HK / Mainland-English hybrid)
    mixed_templates = [
        ("HK", "九龍", "Nathan Rd", "688號", "Flat 12A"),
        ("香港", "港島", "Queen Rd", "108號", "Unit 9B"),
        ("中国", "上海市", "Century Ave", "88号", "Tower A 1502室"),
        ("中国", "深圳市", "Keyuan Rd", "18号", "Block B 801室"),
    ]
    for _ in range(50):
        c, a2, road, hno, unit = rng.choice(mixed_templates)
        parts_m: List[Tuple[Optional[AddressSlot], str]] = [
            ("COUNTRY", c),
            ("ADMIN2", a2),
            ("ROAD", road),
            ("HOUSE_NO", hno),
            ("UNIT", unit),
        ]
        all_examples.append(_assemble_example(parts_m, "mixed", sep=" "))

    # Deduplicate by exact text before strictly disjoint train/holdout split
    unique_map: Dict[str, AddressExample] = {}
    for ex in all_examples:
        unique_map[ex.text] = ex
    unique_list = list(unique_map.values())
    rng.shuffle(unique_list)

    split_idx = int(len(unique_list) * 0.75)
    return unique_list[:split_idx], unique_list[split_idx:]


def emit_sequence_knowledge_packet(
    *,
    teacher: AddressSequenceTagger,
    target_expert_id: str,
    query_texts: Sequence[str],
    include_soft_probs: bool = True,
    max_hops: int = 3,
    packet_id: Optional[str] = None,
) -> KnowledgePacket:
    """
    Emits an immutable KnowledgePacket(knowledge_type="sequence_pseudo_labels")
    carrying teacher-predicted BIOES tags and optional soft token probability distributions
    protected by canonical SHA-256 checksum.
    """
    created_at = datetime.now(timezone.utc).isoformat()
    pid = packet_id or f"pkt_seq_{teacher.expert_id}_to_{target_expert_id}_1"
    seq_samples: List[SequenceKnowledgeSample] = []

    for text in query_texts:
        tokens, probs = teacher.predict_token_probs(text)
        tags = viterbi_decode_bioes(probs)
        seq_samples.append(
            SequenceKnowledgeSample(
                text=text,
                tokens=tuple(t.text for t in tokens),
                token_tags=tuple(tags),
                token_probs=tuple(tuple(row) for row in probs) if include_soft_probs else None,
            )
        )

    checksum = compute_packet_checksum(
        packet_id=pid,
        source_expert_id=teacher.expert_id,
        target_expert_id=target_expert_id,
        model_version=teacher.model_version,
        parent_knowledge_id=None,
        knowledge_type="sequence_pseudo_labels",
        task_label=teacher.contract.contract_id,
        created_at=created_at,
        hop_count=1,
        max_hops=max_hops,
        visited_experts=(teacher.expert_id,),
        samples=(),
        sequence_samples=seq_samples,
    )

    return KnowledgePacket(
        packet_id=pid,
        source_expert_id=teacher.expert_id,
        target_expert_id=target_expert_id,
        model_version=teacher.model_version,
        parent_knowledge_id=None,
        provenance_chain=(
            ProvenanceEntry(
                expert_id=teacher.expert_id,
                packet_id=pid,
                model_version=teacher.model_version,
                hop=1,
                task_label=teacher.contract.contract_id,
                created_at=created_at,
                checksum=checksum,
            ),
        ),
        knowledge_type="sequence_pseudo_labels",
        task_label=teacher.contract.contract_id,
        created_at=created_at,
        hop_count=1,
        max_hops=max_hops,
        visited_experts=(teacher.expert_id,),
        samples=(),
        checksum=checksum,
        sequence_samples=tuple(seq_samples),
    )
