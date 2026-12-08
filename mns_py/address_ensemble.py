from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Sequence, Tuple

from .address_dataset import AddressDatasetRecord, evaluate_m2_by_group
from .address_schema import (
    BIOES_TAGS,
    DEFAULT_ADDRESS_CONTRACT,
    TAG_TO_ID,
    AddressContract,
    AddressEvalReport,
    AddressExample,
    AddressSpan,
    AddressToken,
    ScriptLabel,
    ScriptProfile,
    bioes_to_spans,
    detect_script_profile,
    spans_to_bioes,
    tokenize_address,
)
from .address_tagger import (
    ADDRESS_FEATURE_DIM,
    AddressSequenceTagger,
    viterbi_decode_bioes,
)

AddressInferenceStrategy = Literal["fixed_weights", "soft_gating", "top1_gating", "top2_gating"]

ALL_ADDRESS_STRATEGIES: Tuple[AddressInferenceStrategy, ...] = (
    "fixed_weights",
    "soft_gating",
    "top1_gating",
    "top2_gating",
)

ALL_SCRIPTS: Tuple[ScriptLabel, ...] = ("zh_hans", "zh_hant", "en", "mixed")


@dataclass(frozen=True)
class AddressContractCheck:
    expert_id: str
    valid: bool
    reasons: Tuple[str, ...]


@dataclass
class AddressCalibrationState:
    contract_id: str
    expert_ids: List[str]
    expert_specialties: Dict[str, ScriptLabel]
    fixed_weights: Dict[str, float]
    script_losses: Dict[str, Dict[str, float]]
    gating_temperature: float
    token_alpha: float
    sparse_top1_threshold: float
    calibration_size: int


@dataclass
class AddressJointPrediction:
    text: str
    strategy: AddressInferenceStrategy
    script_profile: ScriptProfile
    selected_experts: List[str]
    expert_weights: Dict[str, float]
    expert_calls: int
    tokens: List[AddressToken]
    tags: List[str]
    spans: List[AddressSpan]
    fields: Dict[str, List[str]]
    avg_confidence: float
    latency_ms: float


@dataclass
class AddressStrategyEvaluation:
    strategy: AddressInferenceStrategy
    overall: AddressEvalReport
    by_script: Dict[str, AddressEvalReport]
    by_regime: Dict[str, AddressEvalReport]
    avg_expert_calls: float
    avg_latency_ms: float
    collaboration_gain_macro_f1: float


@dataclass
class AddressJointInferenceReport:
    contract_id: str
    expert_ids: List[str]
    calibration_size: int
    holdout_size: int
    best_single_expert_id: str
    best_single_macro_f1: float
    best_single_full_em: float
    strategies: Dict[str, AddressStrategyEvaluation]


def _softmax_weights(losses: Dict[str, float], temperature: float) -> Dict[str, float]:
    ids = list(losses.keys())
    if not ids:
        return {}
    temp = max(1e-4, temperature)
    scores = {eid: -losses[eid] / temp for eid in ids}
    max_s = max(scores.values())
    exps = {eid: math.exp(scores[eid] - max_s) for eid in ids}
    denom = max(1e-12, sum(exps.values()))
    return {eid: exps[eid] / denom for eid in ids}


def _token_cross_entropy(probs_seq: Sequence[Sequence[float]], gold_tags: Sequence[str]) -> float:
    if not gold_tags:
        return 0.0
    total = 0.0
    for probs, tag in zip(probs_seq, gold_tags):
        tid = TAG_TO_ID[tag]
        p = max(1e-6, float(probs[tid]))
        total += -math.log(p)
    return total / len(gold_tags)


class AddressMultiExpertEngine:
    """
    M3 Adaptation of MNS 0.5 `MultiExpertInferenceEngine` for Multilingual Address NER.
    Coordinates parameter-isolated specialist experts (`expert_zh_hans`, `expert_zh_hant`,
    `expert_en`, and optional `expert_mixed`) with:
      - Shared `AddressContract` verification prior to calibration/inference;
      - Zero-leakage calibration on an independent `calibration` split;
      - Four inference strategies: `fixed_weights`, `soft_gating`, `top1_gating`,
        and adaptive sparse `top2_gating` (Top-1 on pure single-script for low latency,
        token-aware Top-2 probability fusion on mixed/ambiguous scripts before Viterbi).
    """

    def __init__(
        self,
        experts: Optional[Sequence[AddressSequenceTagger]] = None,
        contract: AddressContract = DEFAULT_ADDRESS_CONTRACT,
        sparse_top1_threshold: float = 0.85,
    ) -> None:
        self.contract = contract
        self.sparse_top1_threshold = sparse_top1_threshold
        self.experts: Dict[str, AddressSequenceTagger] = {}
        self.calibration: Optional[AddressCalibrationState] = None
        if experts:
            for exp in experts:
                self.register_expert(exp)

    def register_expert(self, expert: AddressSequenceTagger) -> None:
        self.experts[expert.expert_id] = expert

    def verify_expert_contract(self, expert: AddressSequenceTagger) -> AddressContractCheck:
        reasons: List[str] = []
        if expert.contract.contract_id != self.contract.contract_id:
            reasons.append(
                f"contract_id 不匹配: expected={self.contract.contract_id}, got={expert.contract.contract_id}"
            )
        if expert.contract.num_classes != self.contract.num_classes:
            reasons.append(
                f"num_classes 不匹配: expected={self.contract.num_classes}, got={expert.contract.num_classes}"
            )
        if expert.layer_sizes[0] != ADDRESS_FEATURE_DIM:
            reasons.append(
                f"输入特征维度不匹配: expected={ADDRESS_FEATURE_DIM}, got={expert.layer_sizes[0]}"
            )
        if expert.layer_sizes[-1] != self.contract.num_classes:
            reasons.append(
                f"输出类别维度不匹配: expected={self.contract.num_classes}, got={expert.layer_sizes[-1]}"
            )
        return AddressContractCheck(
            expert_id=expert.expert_id,
            valid=(len(reasons) == 0),
            reasons=tuple(reasons),
        )

    def verify_all_contracts(self) -> List[AddressContractCheck]:
        return [self.verify_expert_contract(exp) for exp in self.experts.values()]

    def _ensure_valid_contracts(self) -> None:
        if not self.experts:
            raise ValueError("AddressMultiExpertEngine 未注册任何专家。")
        checks = self.verify_all_contracts()
        failed = [c for c in checks if not c.valid]
        if failed:
            msg = "; ".join(f"{c.expert_id}: {', '.join(c.reasons)}" for c in failed)
            raise ValueError(f"地址专家输出契约校验失败: {msg}")

    def _compute_token_weights(
        self,
        base_weights: Dict[str, float],
        tokens: Sequence[AddressToken],
        index: int,
        profile: ScriptProfile,
        token_alpha: float,
    ) -> Dict[str, float]:
        if token_alpha <= 1e-9 or len(base_weights) <= 1:
            return base_weights

        tok = tokens[index]
        # Determine token's local script affinity
        tok_kind = tok.kind
        if tok_kind == "digit":
            prev_k = tokens[index - 1].kind if index > 0 else ""
            next_k = tokens[index + 1].kind if index + 1 < len(tokens) else ""
            if prev_k == "alpha" and next_k != "cjk":
                tok_kind = "alpha"
            elif next_k == "cjk" or prev_k == "cjk":
                tok_kind = "cjk"

        adjusted: Dict[str, float] = {}
        for eid, w in base_weights.items():
            spec = self.experts[eid].script_specialty
            mult = 1.0
            if tok_kind == "alpha":
                if spec == "en":
                    mult = 1.0 + token_alpha * 2.0
                elif spec == "mixed":
                    mult = 1.0 + token_alpha * 0.5
                else:
                    mult = max(0.15, 1.0 - token_alpha * 0.85)
            elif tok_kind == "cjk":
                preferred_cjk = "zh_hant" if profile.trad_markers > profile.simp_markers else "zh_hans"
                if spec == preferred_cjk:
                    mult = 1.0 + token_alpha * 2.0
                elif spec in ("zh_hans", "zh_hant", "mixed"):
                    mult = 1.0 + token_alpha * 0.5
                elif spec == "en":
                    mult = max(0.15, 1.0 - token_alpha * 0.90)
            adjusted[eid] = w * mult

        denom = max(1e-12, sum(adjusted.values()))
        return {eid: val / denom for eid, val in adjusted.items()}

    def _select_active_experts(
        self,
        strategy: AddressInferenceStrategy,
        profile: ScriptProfile,
        cal: AddressCalibrationState,
    ) -> Tuple[List[str], Dict[str, float]]:
        expert_ids = cal.expert_ids
        if strategy == "fixed_weights":
            return list(expert_ids), dict(cal.fixed_weights)

        dom = profile.dominant
        losses = cal.script_losses.get(dom, cal.script_losses["mixed"])
        base_weights = _softmax_weights(losses, cal.gating_temperature)

        if strategy == "soft_gating":
            return list(expert_ids), base_weights

        ranked = sorted(expert_ids, key=lambda eid: base_weights[eid], reverse=True)
        if strategy == "top1_gating":
            best = ranked[0]
            return [best], {best: 1.0}

        # Adaptive sparse `top2_gating`:
        # Pure single-script with dominant calibrated expert -> Top-1 (1 call)
        if dom != "mixed" and base_weights[ranked[0]] >= cal.sparse_top1_threshold:
            best = ranked[0]
            return [best], {best: 1.0}

        # Dual-script / mixed / uncertain -> Top-2 complementary fusion
        has_mixed_spec = any(cal.expert_specialties[eid] == "mixed" for eid in expert_ids)
        if dom == "mixed" and not has_mixed_spec and len(ranked) >= 2:
            # Ensure complementary CJK + EN pair in pure 3-expert mode
            preferred_cjk = "zh_hant" if profile.trad_markers > profile.simp_markers else "zh_hans"
            cjk_cands = [eid for eid in ranked if cal.expert_specialties[eid] == preferred_cjk]
            if not cjk_cands:
                cjk_cands = [eid for eid in ranked if cal.expert_specialties[eid] in ("zh_hans", "zh_hant")]
            en_cands = [eid for eid in ranked if cal.expert_specialties[eid] == "en"]
            if cjk_cands and en_cands:
                pair = [cjk_cands[0], en_cands[0]]
                w_pair = {pair[0]: 0.55, pair[1]: 0.45}
                return pair, w_pair

        top2 = ranked[: min(2, len(ranked))]
        sub_sum = max(1e-12, sum(base_weights[eid] for eid in top2))
        return top2, {eid: base_weights[eid] / sub_sum for eid in top2}

    def calibrate(
        self,
        calibration_records: Sequence[AddressDatasetRecord],
    ) -> AddressCalibrationState:
        """
        Calibrates script-conditioned expert loss matrix, static weights, gating temperature,
        and dual-script token fusion affinity strictly on the independent `calibration` split.
        """
        self._ensure_valid_contracts()
        if not calibration_records:
            raise ValueError("calibration_records 不能为空。")

        expert_ids = list(self.experts.keys())
        expert_specs = {eid: self.experts[eid].script_specialty for eid in expert_ids}

        # Precompute expert probability predictions on calibration split once
        cal_tokens: List[List[AddressToken]] = []
        cal_gold: List[List[str]] = []
        cal_profiles: List[ScriptProfile] = []
        prob_cache: Dict[str, List[List[List[float]]]] = {eid: [] for eid in expert_ids}

        for rec in calibration_records:
            toks = tokenize_address(rec.example.text)
            gold = spans_to_bioes(toks, rec.example.spans)
            prof = detect_script_profile(rec.example.text)
            cal_tokens.append(toks)
            cal_gold.append(gold)
            cal_profiles.append(prof)
            for eid in expert_ids:
                _, probs = self.experts[eid].predict_token_probs(rec.example.text)
                prob_cache[eid].append(probs)

        # Compute per-script mean token cross-entropy loss for each expert
        script_losses: Dict[str, Dict[str, float]] = {}
        global_sums: Dict[str, float] = {eid: 0.0 for eid in expert_ids}
        for idx, rec in enumerate(calibration_records):
            for eid in expert_ids:
                global_sums[eid] += _token_cross_entropy(prob_cache[eid][idx], cal_gold[idx])
        global_losses = {eid: global_sums[eid] / len(calibration_records) for eid in expert_ids}
        fixed_weights = _softmax_weights(global_losses, temperature=0.5)

        for sc in ALL_SCRIPTS:
            idxs = [i for i, r in enumerate(calibration_records) if r.example.script == sc]
            sc_map: Dict[str, float] = {}
            for eid in expert_ids:
                if idxs:
                    sc_map[eid] = sum(
                        _token_cross_entropy(prob_cache[eid][i], cal_gold[i]) for i in idxs
                    ) / len(idxs)
                else:
                    sc_map[eid] = global_losses[eid]
            script_losses[sc] = sc_map

        # Grid-search gating temperature on calibration split
        best_temp = 0.12
        best_temp_loss = float("inf")
        for cand_temp in (0.05, 0.12, 0.25, 0.50):
            total_l = 0.0
            for idx in range(len(calibration_records)):
                dom = cal_profiles[idx].dominant
                w = _softmax_weights(script_losses[dom], cand_temp)
                t_len = len(cal_tokens[idx])
                blended = []
                for t in range(t_len):
                    row = [0.0] * len(BIOES_TAGS)
                    for eid in expert_ids:
                        we = w[eid]
                        pe = prob_cache[eid][idx][t]
                        for c in range(len(BIOES_TAGS)):
                            row[c] += we * pe[c]
                    blended.append(row)
                total_l += _token_cross_entropy(blended, cal_gold[idx])
            avg_l = total_l / len(calibration_records)
            if avg_l < best_temp_loss:
                best_temp_loss = avg_l
                best_temp = cand_temp

        # Grid-search token_alpha on mixed calibration slice
        mixed_idxs = [i for i, r in enumerate(calibration_records) if r.example.script == "mixed"]
        best_alpha = 0.45
        if mixed_idxs:
            best_alpha_loss = float("inf")
            temp_state = AddressCalibrationState(
                contract_id=self.contract.contract_id,
                expert_ids=expert_ids,
                expert_specialties=expert_specs,
                fixed_weights=fixed_weights,
                script_losses=script_losses,
                gating_temperature=best_temp,
                token_alpha=0.0,
                sparse_top1_threshold=self.sparse_top1_threshold,
                calibration_size=len(calibration_records),
            )
            for cand_alpha in (0.0, 0.35, 0.65, 0.90):
                total_l = 0.0
                for idx in mixed_idxs:
                    prof = cal_profiles[idx]
                    sel_ids, base_w = self._select_active_experts("top2_gating", prof, temp_state)
                    t_len = len(cal_tokens[idx])
                    blended = []
                    for t in range(t_len):
                        tw = self._compute_token_weights(base_w, cal_tokens[idx], t, prof, cand_alpha)
                        row = [0.0] * len(BIOES_TAGS)
                        for eid in sel_ids:
                            we = tw[eid]
                            pe = prob_cache[eid][idx][t]
                            for c in range(len(BIOES_TAGS)):
                                row[c] += we * pe[c]
                        blended.append(row)
                    total_l += _token_cross_entropy(blended, cal_gold[idx])
                avg_l = total_l / len(mixed_idxs)
                if avg_l < best_alpha_loss:
                    best_alpha_loss = avg_l
                    best_alpha = cand_alpha

        self.calibration = AddressCalibrationState(
            contract_id=self.contract.contract_id,
            expert_ids=expert_ids,
            expert_specialties=expert_specs,
            fixed_weights=fixed_weights,
            script_losses=script_losses,
            gating_temperature=best_temp,
            token_alpha=best_alpha,
            sparse_top1_threshold=self.sparse_top1_threshold,
            calibration_size=len(calibration_records),
        )
        return self.calibration

    def export_calibration(self) -> Dict[str, object]:
        if self.calibration is None:
            raise ValueError("尚未调用 calibrate()，无法导出校准状态。")
        c = self.calibration
        return {
            "contractId": c.contract_id,
            "expertIds": list(c.expert_ids),
            "expertSpecialties": dict(c.expert_specialties),
            "fixedWeights": dict(c.fixed_weights),
            "scriptLosses": {k: dict(v) for k, v in c.script_losses.items()},
            "gatingTemperature": c.gating_temperature,
            "tokenAlpha": c.token_alpha,
            "sparseTop1Threshold": c.sparse_top1_threshold,
            "calibrationSize": c.calibration_size,
        }

    def load_calibration(self, state: Dict[str, object]) -> AddressCalibrationState:
        self._ensure_valid_contracts()
        self.calibration = AddressCalibrationState(
            contract_id=str(state["contractId"]),
            expert_ids=list(state["expertIds"]),  # type: ignore[arg-type]
            expert_specialties=dict(state["expertSpecialties"]),  # type: ignore[arg-type]
            fixed_weights={k: float(v) for k, v in dict(state["fixedWeights"]).items()},  # type: ignore[arg-type]
            script_losses={
                sc: {k: float(v) for k, v in dict(m).items()}  # type: ignore[arg-type]
                for sc, m in dict(state["scriptLosses"]).items()  # type: ignore[arg-type]
            },
            gating_temperature=float(state["gatingTemperature"]),  # type: ignore[arg-type]
            token_alpha=float(state["tokenAlpha"]),  # type: ignore[arg-type]
            sparse_top1_threshold=float(state["sparseTop1Threshold"]),  # type: ignore[arg-type]
            calibration_size=int(state["calibrationSize"]),  # type: ignore[arg-type]
        )
        return self.calibration

    def predict(
        self,
        text: str,
        strategy: AddressInferenceStrategy = "top2_gating",
        use_viterbi: bool = True,
        *,
        force_o_mask: Optional[Sequence[bool]] = None,
        hard_boundary_before: Optional[Sequence[bool]] = None,
    ) -> AddressJointPrediction:
        if self.calibration is None:
            raise ValueError("请先调用 calibrate() 或 load_calibration() 再进行联合推理。")
        t0 = time.perf_counter()
        profile = detect_script_profile(text)
        tokens = tokenize_address(text)
        selected_ids, base_weights = self._select_active_experts(strategy, profile, self.calibration)

        # Invoke ONLY the selected experts (true sparse execution!)
        expert_probs: Dict[str, List[List[float]]] = {}
        for eid in selected_ids:
            _, probs = self.experts[eid].predict_token_probs(text)
            expert_probs[eid] = probs

        use_token_alpha = (
            self.calibration.token_alpha
            if (strategy in ("top2_gating", "soft_gating") and profile.dominant == "mixed")
            else 0.0
        )

        num_classes = len(BIOES_TAGS)
        fused_probs: List[List[float]] = []
        for idx in range(len(tokens)):
            if len(selected_ids) == 1:
                fused_probs.append(expert_probs[selected_ids[0]][idx])
            else:
                tw = self._compute_token_weights(base_weights, tokens, idx, profile, use_token_alpha)
                row = [0.0] * num_classes
                for eid in selected_ids:
                    we = tw[eid]
                    pe = expert_probs[eid][idx]
                    for c in range(num_classes):
                        row[c] += we * pe[c]
                fused_probs.append(row)

        if use_viterbi:
            tags = viterbi_decode_bioes(
                fused_probs,
                force_o_mask=force_o_mask,
                hard_boundary_before=hard_boundary_before,
            )
        else:
            tags = [BIOES_TAGS[max(range(num_classes), key=lambda c: p[c])] for p in fused_probs]

        spans = bioes_to_spans(text, tokens, tags)
        fields: Dict[str, List[str]] = {}
        for sp in spans:
            fields.setdefault(sp.slot, []).append(sp.text)

        avg_conf = (
            sum(fused_probs[i][TAG_TO_ID[tags[i]]] for i in range(len(tokens))) / len(tokens)
            if tokens
            else 1.0
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return AddressJointPrediction(
            text=text,
            strategy=strategy,
            script_profile=profile,
            selected_experts=selected_ids,
            expert_weights=base_weights,
            expert_calls=len(selected_ids),
            tokens=tokens,
            tags=tags,
            spans=spans,
            fields=fields,
            avg_confidence=avg_conf,
            latency_ms=latency_ms,
        )

    def evaluate_strategy(
        self,
        records: Sequence[AddressDatasetRecord],
        strategy: AddressInferenceStrategy,
        best_single_macro_f1: float = 0.0,
        use_viterbi: bool = True,
    ) -> AddressStrategyEvaluation:
        t0 = time.perf_counter()
        preds_tags: List[List[str]] = []
        total_calls = 0
        for rec in records:
            res = self.predict(rec.example.text, strategy=strategy, use_viterbi=use_viterbi)
            preds_tags.append(res.tags)
            total_calls += res.expert_calls
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        grouped = evaluate_m2_by_group(records, preds_tags, elapsed_ms=elapsed_ms)
        overall: AddressEvalReport = grouped["overall"]  # type: ignore[assignment]
        return AddressStrategyEvaluation(
            strategy=strategy,
            overall=overall,
            by_script=grouped["by_script"],  # type: ignore[arg-type]
            by_regime=grouped["by_regime"],  # type: ignore[arg-type]
            avg_expert_calls=total_calls / max(1, len(records)),
            avg_latency_ms=elapsed_ms / max(1, len(records)),
            collaboration_gain_macro_f1=overall.macro_f1 - best_single_macro_f1,
        )

    def evaluate_all_strategies(
        self,
        holdout_records: Sequence[AddressDatasetRecord],
        use_viterbi: bool = True,
    ) -> AddressJointInferenceReport:
        if self.calibration is None:
            raise ValueError("请先调用 calibrate()。")

        # Find best single registered specialist on full holdout
        best_single_id = ""
        best_single_f1 = -1.0
        best_single_em = 0.0
        for eid, exp in self.experts.items():
            preds = [exp.parse(r.example.text, use_viterbi=use_viterbi).tags for r in holdout_records]
            ov: AddressEvalReport = evaluate_m2_by_group(holdout_records, preds)["overall"]  # type: ignore[assignment]
            if ov.macro_f1 > best_single_f1:
                best_single_f1 = ov.macro_f1
                best_single_em = ov.full_address_em
                best_single_id = eid

        strategies: Dict[str, AddressStrategyEvaluation] = {}
        for strat in ALL_ADDRESS_STRATEGIES:
            strategies[strat] = self.evaluate_strategy(
                holdout_records,
                strategy=strat,
                best_single_macro_f1=best_single_f1,
                use_viterbi=use_viterbi,
            )

        return AddressJointInferenceReport(
            contract_id=self.contract.contract_id,
            expert_ids=list(self.experts.keys()),
            calibration_size=self.calibration.calibration_size,
            holdout_size=len(holdout_records),
            best_single_expert_id=best_single_id,
            best_single_macro_f1=best_single_f1,
            best_single_full_em=best_single_em,
            strategies=strategies,
        )
