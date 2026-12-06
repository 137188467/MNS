from __future__ import annotations

import copy
import math
import random
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

from .crypto import compute_packet_checksum
from .datasets import evaluate_old_task
from .expert import ExpertNetwork
from .inference import MultiExpertInferenceEngine, count_coordinate_overlap
from .types import (
    CotAblationReport,
    CotDistillationMethodResult,
    CotDistillationReport,
    CotEdgeFeedbackReport,
    CotMethodResult,
    InferenceStrategy,
    KnowledgePacket,
    MnsConfig,
    ProvenanceEntry,
    ReasoningStep,
    ReasoningTrace,
    Sample,
    StepContract,
    TaskId,
)


@dataclass
class StepCandidate:
    """
    A single callable candidate for a ChainStepNode.
    Wraps either an ExpertNetwork, a calibrated MultiExpertInferenceEngine,
    or a custom predictor function for testing/fallback verification.
    """

    candidate_id: str
    predictor: Union[ExpertNetwork, MultiExpertInferenceEngine, Callable[[Sequence[float]], float]]
    inference_strategy: InferenceStrategy = "top1_gating"

    def invoke(self, vec: Sequence[float]) -> Tuple[float, str, int]:
        if isinstance(self.predictor, ExpertNetwork):
            return self.predictor.predict(vec), self.predictor.expert_id, 1
        if isinstance(self.predictor, MultiExpertInferenceEngine):
            if len(vec) != 2:
                raise ValueError("MultiExpertInferenceEngine expects 2D input.")
            pred = self.predictor.predict((float(vec[0]), float(vec[1])), strategy=self.inference_strategy)
            eid = (
                pred.selected_experts[0]
                if len(pred.selected_experts) == 1
                else "+".join(pred.selected_experts)
            )
            return pred.y_pred, f"{self.candidate_id}[{eid}]", pred.expert_calls
        return float(self.predictor(vec)), self.candidate_id, 1


@dataclass
class ChainStepNode:
    contract: StepContract
    candidates: List[StepCandidate]


class ChainExecutor:
    """
    MNS Structured Chain-of-Thought (CoT) Executor.

    Executes an ordered sequence / DAG of StepContract nodes over an explicit
    key-value scratchpad, verifying each intermediate result against its contract
    and automatically backtracking to fallback candidates when a step fails
    validation (NaN/Inf or out-of-range).
    """

    def __init__(
        self,
        chain_id: str,
        steps: Sequence[ChainStepNode],
        *,
        is_candidate_active: Optional[Callable[[str, str], bool]] = None,
    ) -> None:
        if not steps:
            raise ValueError("ChainExecutor requires at least one step.")
        self.chain_id = chain_id
        self.steps: List[ChainStepNode] = list(steps)
        self._is_candidate_active = is_candidate_active

    def _validate_value(self, value: float, contract: StepContract) -> Tuple[bool, Optional[str]]:
        if not math.isfinite(value):
            return False, f"非有限数值 ({value})"
        lo, hi = contract.value_range
        if value < lo or value > hi:
            return False, f"越界 {value:.4f} ∉ [{lo:.2f}, {hi:.2f}]"
        return True, None

    def run(self, initial_inputs: Dict[str, float]) -> ReasoningTrace:
        t_chain_start = time.perf_counter()
        scratchpad: Dict[str, float] = {k: float(v) for k, v in initial_inputs.items()}
        step_records: List[ReasoningStep] = []
        total_calls = 0
        backtrack_count = 0
        all_verified = True

        for idx, node in enumerate(self.steps):
            t_step_start = time.perf_counter()
            contract = node.contract
            input_values = [scratchpad[k] for k in contract.input_keys]

            chosen_raw = math.nan
            chosen_final = math.nan
            chosen_expert_id = node.candidates[0].candidate_id
            step_calls = 0
            verified = False
            backtracked = False
            fallback_reason: Optional[str] = None
            failed_candidates: List[str] = []

            active_candidates = (
                [
                    c
                    for c in node.candidates
                    if self._is_candidate_active(c.candidate_id, contract.step_id)
                ]
                if self._is_candidate_active is not None
                else list(node.candidates)
            )
            if not active_candidates:
                active_candidates = list(node.candidates)

            for c_idx, cand in enumerate(active_candidates):
                raw_val, eid, calls = cand.invoke(input_values)
                step_calls += calls
                if contract.combine_with_key is not None:
                    final_val = scratchpad[contract.combine_with_key] + raw_val
                else:
                    final_val = raw_val

                ok, err_reason = self._validate_value(final_val, contract)
                if ok:
                    chosen_raw = raw_val
                    chosen_final = final_val
                    chosen_expert_id = eid
                    verified = True
                    if c_idx > 0:
                        backtracked = True
                        backtrack_count += 1
                    break

                # Record why candidate failed before trying fallback
                failed_candidates.append(cand.candidate_id)
                if fallback_reason is None:
                    fallback_reason = f"{eid}: {err_reason}"
                chosen_raw = raw_val
                chosen_final = final_val
                chosen_expert_id = eid

            if not verified:
                all_verified = False
                # Clamp safely so downstream steps do not explode if all candidates failed
                lo, hi = contract.value_range
                if not math.isfinite(chosen_final):
                    chosen_final = 0.0
                else:
                    chosen_final = max(lo, min(hi, chosen_final))

            scratchpad[contract.output_key] = chosen_final
            total_calls += step_calls
            step_latency_us = (time.perf_counter() - t_step_start) * 1e6

            step_records.append(
                ReasoningStep(
                    step_index=idx + 1,
                    step_id=contract.step_id,
                    description=contract.description,
                    input_keys=list(contract.input_keys),
                    input_values=list(input_values),
                    output_key=contract.output_key,
                    raw_output=chosen_raw,
                    final_value=chosen_final,
                    expert_id=chosen_expert_id,
                    expert_calls=step_calls,
                    verified=verified,
                    backtracked=backtracked,
                    fallback_reason=fallback_reason,
                    latency_us=round(step_latency_us, 2),
                    failed_candidates=failed_candidates,
                )
            )

        final_key = self.steps[-1].contract.output_key
        total_latency_us = (time.perf_counter() - t_chain_start) * 1e6

        return ReasoningTrace(
            chain_id=self.chain_id,
            initial_inputs={k: float(v) for k, v in initial_inputs.items()},
            steps=step_records,
            scratchpad=scratchpad,
            final_output=scratchpad[final_key],
            total_expert_calls=total_calls,
            backtrack_count=backtrack_count,
            all_steps_verified=all_verified,
            total_latency_us=round(total_latency_us, 2),
        )

    def run_batch(
        self, inputs_list: Sequence[Dict[str, float]]
    ) -> List[ReasoningTrace]:
        return [self.run(inp) for inp in inputs_list]


# ---------------------------------------------------------------------------
# Phase 2 Structured CoT Benchmarks & Ablation Suites
# ---------------------------------------------------------------------------

def _eval_wave_concept(x1: float, x2: float) -> float:
    return 0.8 * math.sin(math.pi * x1) * math.cos(0.5 * math.pi * x2)


def _eval_quad_concept(x1: float, x2: float) -> float:
    return 0.7 * x1 * x1 - 0.5 * x2 * x2 + 0.3 * x1 * x2


def _eval_hierarchical_target(s1: float, s2: float) -> float:
    return 0.8 * s1 * s2 + 0.35 * math.sin(math.pi * (s1 - s2))


def _sample_2d_points(count: int, seed: int) -> List[Tuple[float, float]]:
    rng = random.Random(seed)
    return [(-1.0 + rng.random() * 2.0, -1.0 + rng.random() * 2.0) for _ in range(count)]


def _evaluate_direct_model(
    method: str,
    model: ExpertNetwork,
    holdout: Sequence[Sample],
    direct_ref_mse: Optional[float] = None,
) -> CotMethodResult:
    t0 = time.perf_counter()
    sq_err = 0.0
    abs_err = 0.0
    for s in holdout:
        diff = model.predict(s.x) - s.y
        sq_err += diff * diff
        abs_err += abs(diff)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    n = len(holdout)
    mse = sq_err / n
    ref = direct_ref_mse if direct_ref_mse is not None else mse
    gain = ((ref - mse) / ref) * 100.0 if ref > 0 else 0.0
    return CotMethodResult(
        method=method,
        holdout_mse=mse,
        rmse=math.sqrt(mse),
        mae=abs_err / n,
        gain_vs_direct_pct=gain,
        avg_expert_calls=1.0,
        avg_steps=1.0,
        backtrack_rate_pct=0.0,
        latency_ms=round(elapsed_ms, 3),
        us_per_sample=round((elapsed_ms * 1000.0) / n, 2),
        parameter_count=model.parameter_count,
    )


def _evaluate_chain(
    method: str,
    executor: ChainExecutor,
    holdout: Sequence[Sample],
    direct_ref_mse: float,
    parameter_count: int,
    *,
    capture_traces: int = 0,
) -> Tuple[CotMethodResult, List[ReasoningTrace]]:
    t0 = time.perf_counter()
    sq_err = 0.0
    abs_err = 0.0
    total_calls = 0
    total_steps = 0
    backtracked_samples = 0
    sample_traces: List[ReasoningTrace] = []

    for idx, s in enumerate(holdout):
        trace = executor.run({"x1": s.x[0], "x2": s.x[1]})
        diff = trace.final_output - s.y
        sq_err += diff * diff
        abs_err += abs(diff)
        total_calls += trace.total_expert_calls
        total_steps += len(trace.steps)
        if trace.backtrack_count > 0:
            backtracked_samples += 1
        if idx < capture_traces:
            sample_traces.append(trace)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    n = len(holdout)
    mse = sq_err / n
    gain = ((direct_ref_mse - mse) / direct_ref_mse) * 100.0 if direct_ref_mse > 0 else 0.0
    return (
        CotMethodResult(
            method=method,
            holdout_mse=mse,
            rmse=math.sqrt(mse),
            mae=abs_err / n,
            gain_vs_direct_pct=gain,
            avg_expert_calls=total_calls / n,
            avg_steps=total_steps / n,
            backtrack_rate_pct=(backtracked_samples / n) * 100.0,
            latency_ms=round(elapsed_ms, 3),
            us_per_sample=round((elapsed_ms * 1000.0) / n, 2),
            parameter_count=parameter_count,
        ),
        sample_traces,
    )


def run_hierarchical_cot_ablation(
    *,
    seed: int = 202603,
    e2e_train_count: int = 200,
    holdout_count: int = 800,
    specialist_train_count: int = 900,
    epochs: int = 85,
) -> CotAblationReport:
    """
    Benchmark 1: 3-Step Hierarchical Compositional Reasoning Chain.
      Step 1: s1 = E_wave(x1, x2)
      Step 2: s2 = E_quad(x1, x2)
      Step 3: y  = E_synth(s1, s2)

    Compares Direct single-step MLPs (standard & capacity-matched deep) against:
      - cot_naive (Step 3 trained on ground-truth intermediates)
      - cot_scheduled (Step 3 trained with scheduled sampling over predicted intermediates)
      - cot_verified_fallback (corrupted Step 1 primary intercepted by StepContract + backtracked)
    """
    e2e_pts = _sample_2d_points(e2e_train_count, seed + 2001)
    holdout_pts = _sample_2d_points(holdout_count, seed + 2002)
    spec_wave_pts = _sample_2d_points(specialist_train_count, seed + 2003)
    spec_quad_pts = _sample_2d_points(specialist_train_count, seed + 2004)

    e2e_samples: List[Sample] = []
    synth_gt_samples: List[Sample] = []
    for x1, x2 in e2e_pts:
        s1 = _eval_wave_concept(x1, x2)
        s2 = _eval_quad_concept(x1, x2)
        y = _eval_hierarchical_target(s1, s2)
        e2e_samples.append(Sample(x=(x1, x2), y=y))
        synth_gt_samples.append(Sample(x=(s1, s2), y=y))

    holdout_samples: List[Sample] = []
    for x1, x2 in holdout_pts:
        s1 = _eval_wave_concept(x1, x2)
        s2 = _eval_quad_concept(x1, x2)
        holdout_samples.append(Sample(x=(x1, x2), y=_eval_hierarchical_target(s1, s2)))

    if count_coordinate_overlap(e2e_samples, holdout_samples) != 0:
        raise RuntimeError("Train/Holdout coordinate overlap detected in hierarchical CoT benchmark.")

    # 1) Direct MLP baseline (2 -> 32 -> 32 -> 1)
    direct_mlp = ExpertNetwork(
        expert_id="direct_mlp",
        role="teacher",
        primary_task="sin_cos_wave",
        layer_sizes=(2, 32, 32, 1),
        seed=seed + 10,
    )
    direct_mlp.train_local(e2e_samples, epochs=epochs, learning_rate=0.015, seed=seed + 11, lr_decay="cosine")

    # 2) Capacity-matched deeper/wider Direct MLP (2 -> 48 -> 48 -> 32 -> 1, ~4081 params > 3x CoT experts)
    direct_deep = ExpertNetwork(
        expert_id="direct_deep_mlp",
        role="teacher",
        primary_task="sin_cos_wave",
        layer_sizes=(2, 48, 48, 32, 1),
        seed=seed + 20,
    )
    direct_deep.train_local(e2e_samples, epochs=epochs, learning_rate=0.012, seed=seed + 21, lr_decay="cosine")

    # 3) Modular specialist experts for Step 1 (wave) & Step 2 (quad)
    e_wave = ExpertNetwork(
        expert_id="expert_wave_step1",
        role="teacher",
        primary_task="sin_cos_wave",
        layer_sizes=(2, 32, 32, 1),
        seed=seed + 30,
    )
    e_wave.train_local(
        [Sample(x=pt, y=_eval_wave_concept(pt[0], pt[1])) for pt in spec_wave_pts],
        epochs=epochs,
        learning_rate=0.015,
        seed=seed + 31,
        lr_decay="cosine",
    )

    e_quad = ExpertNetwork(
        expert_id="expert_quad_step2",
        role="student_relay",
        primary_task="quadratic_mix",
        layer_sizes=(2, 32, 32, 1),
        seed=seed + 40,
    )
    e_quad.train_local(
        [Sample(x=pt, y=_eval_quad_concept(pt[0], pt[1])) for pt in spec_quad_pts],
        epochs=epochs,
        learning_rate=0.015,
        seed=seed + 41,
        lr_decay="cosine",
    )

    # 4) Step 3 synthesizer: Naive (ground-truth intermediates only)
    e_synth_naive = ExpertNetwork(
        expert_id="expert_synth_naive",
        role="student_leaf",
        primary_task="multiply",
        layer_sizes=(2, 32, 32, 1),
        seed=seed + 50,
    )
    e_synth_naive.train_local(
        synth_gt_samples, epochs=epochs, learning_rate=0.015, seed=seed + 51, lr_decay="cosine"
    )

    # 5) Step 3 synthesizer: Scheduled Sampling (mix ground-truth + upstream predicted intermediates)
    synth_pred_samples = [
        Sample(x=(e_wave.predict(s.x), e_quad.predict(s.x)), y=s.y) for s in e2e_samples
    ]
    e_synth_sched = ExpertNetwork(
        expert_id="expert_synth_scheduled",
        role="student_leaf",
        primary_task="multiply",
        layer_sizes=(2, 32, 32, 1),
        seed=seed + 60,
    )
    e_synth_sched.train_local(
        [*synth_gt_samples, *synth_pred_samples],
        epochs=epochs,
        learning_rate=0.015,
        seed=seed + 61,
        lr_decay="cosine",
    )

    step1_contract = StepContract(
        step_id="step_1_wave",
        description="计算正余弦调和中间概念 s1 = 0.8·sin(πx1)·cos(0.5πx2)",
        input_keys=("x1", "x2"),
        output_key="s1",
        value_range=(-1.15, 1.15),
    )
    step2_contract = StepContract(
        step_id="step_2_quad",
        description="计算二次混合中间概念 s2 = 0.7x1² - 0.5x2² + 0.3x1x2",
        input_keys=("x1", "x2"),
        output_key="s2",
        value_range=(-1.25, 1.25),
    )
    step3_contract = StepContract(
        step_id="step_3_synth",
        description="基于中间草稿 (s1, s2) 推理合成最终目标 y",
        input_keys=("s1", "s2"),
        output_key="y",
        value_range=(-2.5, 2.5),
    )

    chain_naive = ChainExecutor(
        "hierarchical_cot_naive",
        [
            ChainStepNode(step1_contract, [StepCandidate("expert_wave_step1", e_wave)]),
            ChainStepNode(step2_contract, [StepCandidate("expert_quad_step2", e_quad)]),
            ChainStepNode(step3_contract, [StepCandidate("expert_synth_naive", e_synth_naive)]),
        ],
    )
    chain_sched = ChainExecutor(
        "hierarchical_cot_scheduled",
        [
            ChainStepNode(step1_contract, [StepCandidate("expert_wave_step1", e_wave)]),
            ChainStepNode(step2_contract, [StepCandidate("expert_quad_step2", e_quad)]),
            ChainStepNode(step3_contract, [StepCandidate("expert_synth_scheduled", e_synth_sched)]),
        ],
    )

    # Faulty primary candidate at Step 1: explodes out of StepContract range when x1 > 0.35
    def _faulty_step1_predictor(vec: Sequence[float]) -> float:
        if vec[0] > 0.35:
            return 4.75  # Violates [-1.15, 1.15] contract -> triggers automatic backtracking
        return e_wave.predict(vec)

    chain_verified_fallback = ChainExecutor(
        "hierarchical_cot_verified_fallback",
        [
            ChainStepNode(
                step1_contract,
                [
                    StepCandidate("expert_wave_faulty_primary", _faulty_step1_predictor),
                    StepCandidate("expert_wave_step1", e_wave),
                ],
            ),
            ChainStepNode(step2_contract, [StepCandidate("expert_quad_step2", e_quad)]),
            ChainStepNode(step3_contract, [StepCandidate("expert_synth_scheduled", e_synth_sched)]),
        ],
    )

    cot_param_count = e_wave.parameter_count + e_quad.parameter_count + e_synth_sched.parameter_count

    res_direct = _evaluate_direct_model("direct_mlp", direct_mlp, holdout_samples)
    res_deep = _evaluate_direct_model(
        "direct_deep_mlp", direct_deep, holdout_samples, direct_ref_mse=res_direct.holdout_mse
    )
    res_naive, _ = _evaluate_chain(
        "cot_naive", chain_naive, holdout_samples, res_direct.holdout_mse, cot_param_count
    )
    res_sched, sched_traces = _evaluate_chain(
        "cot_scheduled",
        chain_sched,
        holdout_samples,
        res_direct.holdout_mse,
        cot_param_count,
        capture_traces=2,
    )
    res_fallback, fb_traces = _evaluate_chain(
        "cot_verified_fallback",
        chain_verified_fallback,
        holdout_samples,
        res_direct.holdout_mse,
        cot_param_count,
        capture_traces=2,
    )

    # Include one backtracked trace if available in holdout for inspectability
    extra_bt = next(
        (
            chain_verified_fallback.run({"x1": s.x[0], "x2": s.x[1]})
            for s in holdout_samples
            if s.x[0] > 0.35
        ),
        None,
    )
    traces = list(sched_traces)
    if extra_bt is not None:
        traces.append(extra_bt)
    elif fb_traces:
        traces.append(fb_traces[0])

    return CotAblationReport(
        timestamp=datetime.now(timezone.utc).isoformat(),
        benchmark_name="hierarchical_composition",
        seed=seed,
        train_samples=e2e_train_count,
        holdout_samples=holdout_count,
        methods=[res_direct, res_deep, res_naive, res_sched, res_fallback],
        sample_traces=traces,
    )


def _eval_radial_cue(x1: float, x2: float) -> float:
    return math.tanh(3.0 * (x1 * x1 + x2 * x2 - 0.65))


def _eval_self_refine_target(x1: float, x2: float) -> Tuple[float, float]:
    s1 = _eval_radial_cue(x1, x2)
    wave = 0.6 * math.sin(math.pi * x1) * math.cos(0.5 * math.pi * x2)
    quad = 0.7 * x1 * x1 - 0.5 * x2 * x2 + 0.3 * x1 * x2
    y = 0.5 * (1.0 - s1) * wave + 0.5 * (1.0 + s1) * quad + 0.25 * x1 * x2 * s1
    return s1, y


def run_self_refine_cot_ablation(
    *,
    seed: int = 202603,
    train_count: int = 360,
    holdout_count: int = 800,
    epochs: int = 80,
) -> CotAblationReport:
    """
    Benchmark 2: 3-Step Latent Cue + Iterative Self-Refinement CoT.
      Step 1: s1 = E_cue(x1, x2)               (latent radial regime cue)
      Step 2: y0 = E_draft(x1, x2, s1)         (coarse draft conditioned on Step 1)
      Step 3: y  = y0 + E_refine(x1, x2, s1, y0) (residual self-refinement over 4D scratchpad)

    All methods train on the EXACT same 360 samples (no external specialist data),
    using 2-fold out-of-fold draft residuals so Step 3 learns real correction signals.
    """
    train_pts = _sample_2d_points(train_count, seed + 3001)
    holdout_pts = _sample_2d_points(holdout_count, seed + 3002)

    train_samples: List[Sample] = []
    cue_samples: List[Sample] = []
    for x1, x2 in train_pts:
        s1, y = _eval_self_refine_target(x1, x2)
        train_samples.append(Sample(x=(x1, x2), y=y))
        cue_samples.append(Sample(x=(x1, x2), y=s1))

    holdout_samples: List[Sample] = []
    for x1, x2 in holdout_pts:
        _, y = _eval_self_refine_target(x1, x2)
        holdout_samples.append(Sample(x=(x1, x2), y=y))

    if count_coordinate_overlap(train_samples, holdout_samples) != 0:
        raise RuntimeError("Train/Holdout overlap detected in self-refine CoT benchmark.")

    # 1) Direct MLP baseline (2 -> 32 -> 32 -> 1)
    direct_mlp = ExpertNetwork(
        expert_id="direct_mlp",
        role="teacher",
        primary_task="sin_cos_wave",
        layer_sizes=(2, 32, 32, 1),
        seed=seed + 110,
    )
    direct_mlp.train_local(train_samples, epochs=epochs, learning_rate=0.015, seed=seed + 111, lr_decay="cosine")

    # 2) Capacity-matched deeper Direct MLP (2 -> 48 -> 48 -> 32 -> 1)
    direct_deep = ExpertNetwork(
        expert_id="direct_deep_mlp",
        role="teacher",
        primary_task="sin_cos_wave",
        layer_sizes=(2, 48, 48, 32, 1),
        seed=seed + 120,
    )
    direct_deep.train_local(train_samples, epochs=epochs, learning_rate=0.012, seed=seed + 121, lr_decay="cosine")

    # 3) Step 1: Latent radial regime cue expert (2 -> 24 -> 24 -> 1)
    e_cue = ExpertNetwork(
        expert_id="expert_cue_step1",
        role="teacher",
        primary_task="quadratic_mix",
        layer_sizes=(2, 24, 24, 1),
        seed=seed + 130,
    )
    e_cue.train_local(cue_samples, epochs=epochs, learning_rate=0.016, seed=seed + 131, lr_decay="cosine")

    # 4) Step 2: Draft expert taking 3D scratchpad (x1, x2, s1_hat)
    draft_train_3d = [
        Sample(x=(s.x[0], s.x[1], e_cue.predict(s.x)), y=s.y) for s in train_samples
    ]
    e_draft = ExpertNetwork(
        expert_id="expert_draft_step2",
        role="student_relay",
        primary_task="sin_cos_wave",
        layer_sizes=(3, 32, 32, 1),
        seed=seed + 140,
    )
    e_draft.train_local(
        draft_train_3d, epochs=int(epochs * 0.55), learning_rate=0.014, seed=seed + 141, lr_decay="cosine"
    )

    # 5) Out-of-fold draft residuals + in-sample draft residuals to train Step 3 Self-Refinement expert (4D input)
    mid = len(draft_train_3d) // 2
    oof_refine_samples: List[Sample] = []
    for fold_idx, (fit_slc, val_slc) in enumerate(
        ((draft_train_3d[:mid], draft_train_3d[mid:]), (draft_train_3d[mid:], draft_train_3d[:mid]))
    ):
        fold_draft = ExpertNetwork(
            expert_id=f"fold_draft_{fold_idx}",
            role="student_relay",
            primary_task="sin_cos_wave",
            layer_sizes=(3, 32, 32, 1),
            seed=seed + 145 + fold_idx,
        )
        fold_draft.train_local(
            fit_slc, epochs=int(epochs * 0.55), learning_rate=0.014, seed=seed + 147 + fold_idx, lr_decay="cosine"
        )
        for s3 in val_slc:
            y0_oof = fold_draft.predict(s3.x)
            oof_refine_samples.append(
                Sample(x=(s3.x[0], s3.x[1], s3.x[2], y0_oof), y=s3.y - y0_oof)
            )

    insample_refine_samples = [
        Sample(x=(s3.x[0], s3.x[1], s3.x[2], e_draft.predict(s3.x)), y=s3.y - e_draft.predict(s3.x))
        for s3 in draft_train_3d
    ]

    e_refine = ExpertNetwork(
        expert_id="expert_refine_step3",
        role="student_leaf",
        primary_task="multiply",
        layer_sizes=(4, 32, 32, 1),
        seed=seed + 160,
    )
    e_refine.train_local(
        [*oof_refine_samples, *insample_refine_samples],
        epochs=epochs,
        learning_rate=0.012,
        seed=seed + 161,
        lr_decay="cosine",
    )

    c_step1 = StepContract(
        step_id="step_1_cue",
        description="提取径向隐含模态线索 s1 = tanh(3·(r² - 0.65))",
        input_keys=("x1", "x2"),
        output_key="s1",
        value_range=(-1.25, 1.25),
    )
    c_step2 = StepContract(
        step_id="step_2_draft",
        description="基于 (x1, x2, s1) 生成初稿预测 y0",
        input_keys=("x1", "x2", "s1"),
        output_key="y0",
        value_range=(-2.5, 2.5),
    )
    c_step3 = StepContract(
        step_id="step_3_refine",
        description="读取 4D 草稿 (x1, x2, s1, y0) 预测残差 Δy 并输出 y = y0 + Δy",
        input_keys=("x1", "x2", "s1", "y0"),
        output_key="y",
        value_range=(-2.5, 2.5),
        combine_with_key="y0",
    )

    chain_draft_only = ChainExecutor(
        "self_refine_draft_only",
        [
            ChainStepNode(c_step1, [StepCandidate("expert_cue_step1", e_cue)]),
            ChainStepNode(c_step2, [StepCandidate("expert_draft_step2", e_draft)]),
        ],
    )
    chain_full = ChainExecutor(
        "self_refine_cot_full",
        [
            ChainStepNode(c_step1, [StepCandidate("expert_cue_step1", e_cue)]),
            ChainStepNode(c_step2, [StepCandidate("expert_draft_step2", e_draft)]),
            ChainStepNode(c_step3, [StepCandidate("expert_refine_step3", e_refine)]),
        ],
    )

    res_direct = _evaluate_direct_model("direct_mlp", direct_mlp, holdout_samples)
    res_deep = _evaluate_direct_model(
        "direct_deep_mlp", direct_deep, holdout_samples, direct_ref_mse=res_direct.holdout_mse
    )
    res_draft, _ = _evaluate_chain(
        "step2_draft_only",
        chain_draft_only,
        holdout_samples,
        res_direct.holdout_mse,
        e_cue.parameter_count + e_draft.parameter_count,
    )
    res_refine, traces = _evaluate_chain(
        "cot_self_refine",
        chain_full,
        holdout_samples,
        res_direct.holdout_mse,
        e_cue.parameter_count + e_draft.parameter_count + e_refine.parameter_count,
        capture_traces=2,
    )

    return CotAblationReport(
        timestamp=datetime.now(timezone.utc).isoformat(),
        benchmark_name="conditional_self_refine",
        seed=seed,
        train_samples=train_count,
        holdout_samples=holdout_count,
        methods=[res_direct, res_deep, res_draft, res_refine],
        sample_traces=traces,
    )


# ---------------------------------------------------------------------------
# Phase 3: CoT Trace KnowledgePacket Distillation & EMA Backtrack Pruning
# ---------------------------------------------------------------------------

def emit_cot_knowledge_packet(
    *,
    teacher_chain: ChainExecutor,
    source_expert_id: str,
    target_expert_id: str,
    task_label: TaskId,
    query_inputs: Sequence[Tuple[float, float]],
    include_traces: bool = True,
    model_version: str = "v1.0.0-cot",
    max_hops: int = 3,
    packet_id: Optional[str] = None,
) -> KnowledgePacket:
    """
    Runs a teacher ChainExecutor on unlabeled query_inputs and packages either:
      - knowledge_type="reasoning_trace" (samples + verified ReasoningTrace list, SHA-256 over both), or
      - knowledge_type="pseudo_labels" (final answers only, for fair CoT vs Pseudo-Label ablation).
    """
    created_at = datetime.now(timezone.utc).isoformat()
    pid = packet_id or (
        f"pkt_{'cot' if include_traces else 'pseudo'}_{source_expert_id}_to_{target_expert_id}_1"
    )
    traces = [teacher_chain.run({"x1": pt[0], "x2": pt[1]}) for pt in query_inputs]
    samples = [Sample(x=(pt[0], pt[1]), y=tr.final_output) for pt, tr in zip(query_inputs, traces)]
    knowledge_type = "reasoning_trace" if include_traces else "pseudo_labels"
    attached_traces = traces if include_traces else None

    checksum = compute_packet_checksum(
        packet_id=pid,
        source_expert_id=source_expert_id,
        target_expert_id=target_expert_id,
        model_version=model_version,
        parent_knowledge_id=None,
        knowledge_type=knowledge_type,
        task_label=task_label,
        created_at=created_at,
        hop_count=1,
        max_hops=max_hops,
        visited_experts=[source_expert_id],
        samples=samples,
        reasoning_traces=attached_traces,
    )

    return KnowledgePacket(
        packet_id=pid,
        source_expert_id=source_expert_id,
        target_expert_id=target_expert_id,
        model_version=model_version,
        parent_knowledge_id=None,
        provenance_chain=[
            ProvenanceEntry(
                expert_id=source_expert_id,
                packet_id=pid,
                model_version=model_version,
                hop=1,
                task_label=task_label,
                created_at=created_at,
                checksum=checksum,
            )
        ],
        knowledge_type=knowledge_type,
        task_label=task_label,
        created_at=created_at,
        hop_count=1,
        max_hops=max_hops,
        visited_experts=[source_expert_id],
        samples=samples,
        checksum=checksum,
        reasoning_traces=attached_traces,
    )


def _generate_legacy_affine_samples(count: int, seed: int) -> List[Sample]:
    rng = random.Random(seed)
    samples: List[Sample] = []
    for _ in range(count):
        x1 = -2.0 + rng.random() * 0.9
        x2 = -1.0 + rng.random() * 2.0
        samples.append(Sample(x=(x1, x2), y=evaluate_old_task("linear_affine", (x1, x2))))
    return samples


def _train_hierarchical_teacher_chain(
    seed: int,
    specialist_train_count: int = 900,
    e2e_train_count: int = 350,
    epochs: int = 85,
) -> Tuple[ChainExecutor, ExpertNetwork, ExpertNetwork, ExpertNetwork]:
    spec_wave_pts = _sample_2d_points(specialist_train_count, seed + 4001)
    spec_quad_pts = _sample_2d_points(specialist_train_count, seed + 4002)
    synth_pts = _sample_2d_points(e2e_train_count, seed + 4003)

    e_wave = ExpertNetwork(
        expert_id="teacher_wave",
        role="teacher",
        primary_task="sin_cos_wave",
        layer_sizes=(2, 32, 32, 1),
        seed=seed + 410,
    )
    e_wave.train_local(
        [Sample(x=pt, y=_eval_wave_concept(pt[0], pt[1])) for pt in spec_wave_pts],
        epochs=epochs,
        learning_rate=0.015,
        seed=seed + 411,
        lr_decay="cosine",
    )

    e_quad = ExpertNetwork(
        expert_id="teacher_quad",
        role="student_relay",
        primary_task="quadratic_mix",
        layer_sizes=(2, 32, 32, 1),
        seed=seed + 420,
    )
    e_quad.train_local(
        [Sample(x=pt, y=_eval_quad_concept(pt[0], pt[1])) for pt in spec_quad_pts],
        epochs=epochs,
        learning_rate=0.015,
        seed=seed + 421,
        lr_decay="cosine",
    )

    synth_gt = [
        Sample(
            x=(_eval_wave_concept(p[0], p[1]), _eval_quad_concept(p[0], p[1])),
            y=_eval_hierarchical_target(_eval_wave_concept(p[0], p[1]), _eval_quad_concept(p[0], p[1])),
        )
        for p in synth_pts
    ]
    synth_pred = [
        Sample(
            x=(e_wave.predict(p), e_quad.predict(p)),
            y=_eval_hierarchical_target(_eval_wave_concept(p[0], p[1]), _eval_quad_concept(p[0], p[1])),
        )
        for p in synth_pts
    ]
    e_synth = ExpertNetwork(
        expert_id="teacher_synth",
        role="student_leaf",
        primary_task="multiply",
        layer_sizes=(2, 32, 32, 1),
        seed=seed + 430,
    )
    e_synth.train_local(
        [*synth_gt, *synth_pred],
        epochs=epochs,
        learning_rate=0.015,
        seed=seed + 431,
        lr_decay="cosine",
    )

    chain = ChainExecutor(
        "teacher_hierarchical_chain",
        [
            ChainStepNode(
                StepContract(
                    step_id="step_1_wave",
                    description="教师计算正余弦中间态 s1",
                    input_keys=("x1", "x2"),
                    output_key="s1",
                    value_range=(-1.15, 1.15),
                ),
                [StepCandidate("teacher_wave", e_wave)],
            ),
            ChainStepNode(
                StepContract(
                    step_id="step_2_quad",
                    description="教师计算二次混合中间态 s2",
                    input_keys=("x1", "x2"),
                    output_key="s2",
                    value_range=(-1.25, 1.25),
                ),
                [StepCandidate("teacher_quad", e_quad)],
            ),
            ChainStepNode(
                StepContract(
                    step_id="step_3_synth",
                    description="教师基于 (s1, s2) 合成终值 y",
                    input_keys=("s1", "s2"),
                    output_key="y",
                    value_range=(-2.5, 2.5),
                ),
                [StepCandidate("teacher_synth", e_synth)],
            ),
        ],
    )
    return chain, e_wave, e_quad, e_synth


def run_cot_distillation_ablation(
    *,
    seed: int = 202603,
    query_count: int = 450,
    holdout_count: int = 800,
    epochs: int = 80,
    replay_ratio: float = 0.45,
) -> CotDistillationReport:
    """
    Phase 3 Experiment 1: CoT Trace Distillation vs Final-Answer Pseudo-Label Distillation.

    On the EXACT same unlabeled query set (260 points), a 3-step teacher chain emits:
      1) KnowledgePacket(knowledge_type="pseudo_labels")   -> final answers only
      2) KnowledgePacket(knowledge_type="reasoning_trace") -> verified full 3-step traces

    Compares:
      - student_pseudo_mlp  (1,185 params, single MLP + Replay)
      - student_pseudo_deep (4,097 params, deeper single MLP + Replay)
      - student_cot_distill (3,555 params, 3-step student chain distilled from reasoning_trace
                             with Replay on old task + pre-training snapshot rollback guard)

    Also verifies that tampering with an intermediate step inside a reasoning_trace packet
    (without changing final y) is 100% caught by SHA-256 + 8-point packet validation.
    """
    teacher_chain, _, _, _ = _train_hierarchical_teacher_chain(seed=seed, epochs=epochs)
    query_pts = _sample_2d_points(query_count, seed + 4101)
    holdout_pts = _sample_2d_points(holdout_count, seed + 4102)

    holdout_samples = [
        Sample(
            x=pt,
            y=_eval_hierarchical_target(_eval_wave_concept(pt[0], pt[1]), _eval_quad_concept(pt[0], pt[1])),
        )
        for pt in holdout_pts
    ]
    old_train = _generate_legacy_affine_samples(400, seed + 4103)
    old_holdout = _generate_legacy_affine_samples(300, seed + 4104)

    teacher_sq_err = sum(
        (teacher_chain.run({"x1": s.x[0], "x2": s.x[1]}).final_output - s.y) ** 2
        for s in holdout_samples
    )
    teacher_chain_mse = teacher_sq_err / len(holdout_samples)

    # Emit packets on the exact same query_pts
    pseudo_pkt_mlp = emit_cot_knowledge_packet(
        teacher_chain=teacher_chain,
        source_expert_id="teacher_chain",
        target_expert_id="student_pseudo_mlp",
        task_label="sin_cos_wave",
        query_inputs=query_pts,
        include_traces=False,
    )
    pseudo_pkt_deep = emit_cot_knowledge_packet(
        teacher_chain=teacher_chain,
        source_expert_id="teacher_chain",
        target_expert_id="student_pseudo_deep",
        task_label="sin_cos_wave",
        query_inputs=query_pts,
        include_traces=False,
    )
    trace_pkt = emit_cot_knowledge_packet(
        teacher_chain=teacher_chain,
        source_expert_id="teacher_chain",
        target_expert_id="student_cot_step2",
        task_label="sin_cos_wave",
        query_inputs=query_pts,
        include_traces=True,
    )

    if count_coordinate_overlap(pseudo_pkt_mlp.samples, holdout_samples) != 0:
        raise RuntimeError("Query/Holdout overlap detected in CoT distillation benchmark.")

    # 1) Student A: Standard MLP receiving final-answer pseudo_labels + Replay
    st_pseudo = ExpertNetwork(
        expert_id="student_pseudo_mlp",
        role="student_relay",
        primary_task="sin_cos_wave",
        old_task="linear_affine",
        layer_sizes=(2, 32, 32, 1),
        seed=seed + 510,
    )
    st_pseudo.load_old_task_memory(old_train)
    st_pseudo.train_local(old_train, epochs=45, learning_rate=0.014, seed=seed + 511, lr_decay="cosine")
    rep_pseudo = st_pseudo.receive_and_learn(
        pseudo_pkt_mlp,
        new_task_holdout=holdout_samples,
        old_task_holdout=old_holdout,
        epochs=epochs,
        replay_enabled=True,
        replay_ratio=replay_ratio,
        max_forgetting_ratio=0.60,
        forgetting_abs_tolerance=0.012,
        min_improvement_ratio=0.10,
        lr_decay="cosine",
        seed=seed + 512,
    )

    # 2) Student B: Deeper MLP (4,097 params) receiving final-answer pseudo_labels + Replay
    st_deep = ExpertNetwork(
        expert_id="student_pseudo_deep",
        role="student_relay",
        primary_task="sin_cos_wave",
        old_task="linear_affine",
        layer_sizes=(2, 48, 48, 32, 1),
        seed=seed + 520,
    )
    st_deep.load_old_task_memory(old_train)
    st_deep.train_local(old_train, epochs=45, learning_rate=0.012, seed=seed + 521, lr_decay="cosine")
    rep_deep = st_deep.receive_and_learn(
        pseudo_pkt_deep,
        new_task_holdout=holdout_samples,
        old_task_holdout=old_holdout,
        epochs=epochs,
        replay_enabled=True,
        replay_ratio=replay_ratio,
        max_forgetting_ratio=0.60,
        forgetting_abs_tolerance=0.012,
        min_improvement_ratio=0.10,
        lr_decay="cosine",
        seed=seed + 522,
    )

    # 3) Student C: 3-step modular student chain receiving reasoning_trace KnowledgePacket.
    #    Modular allocation: smooth polynomial step S2 retains legacy linear_affine via Replay,
    #    while S1 isolates high-frequency wave s1 and S3 learns composition with Scheduled Sampling.
    st_s1 = ExpertNetwork(
        expert_id="student_cot_step1",
        role="student_relay",
        primary_task="sin_cos_wave",
        layer_sizes=(2, 32, 32, 1),
        seed=seed + 530,
    )
    st_s2 = ExpertNetwork(
        expert_id="student_cot_step2",
        role="student_relay",
        primary_task="quadratic_mix",
        old_task="linear_affine",
        layer_sizes=(2, 32, 32, 1),
        seed=seed + 540,
    )
    st_s2.load_old_task_memory(old_train)
    st_s2.train_local(old_train, epochs=45, learning_rate=0.014, seed=seed + 541, lr_decay="cosine")

    st_s3 = ExpertNetwork(
        expert_id="student_cot_step3",
        role="student_leaf",
        primary_task="multiply",
        layer_sizes=(2, 32, 32, 1),
        seed=seed + 550,
    )

    # Security check: tamper with intermediate step s1 (without touching final y) and verify rejection
    tampered_pkt = copy.deepcopy(trace_pkt)
    assert tampered_pkt.reasoning_traces is not None
    tampered_pkt.reasoning_traces[0].steps[0].final_value += 0.25
    tampered_val = st_s2.validate_knowledge_packet(tampered_pkt, expected_task="sin_cos_wave")

    # Validate authentic reasoning_trace packet (all 8 checks)
    trace_val = st_s2.validate_knowledge_packet(trace_pkt, expected_task="sin_cos_wave")
    old_before_cot = st_s2.evaluate_mse(old_holdout)

    # Pre-distillation snapshots for atomic rollback protection
    snap_s1 = st_s1.create_snapshot()
    snap_s2 = st_s2.create_snapshot()
    snap_s3 = st_s3.create_snapshot()

    cot_outcome: str = "REJECTED_VALIDATION"
    cot_holdout_mse = float("inf")
    old_after_cot = old_before_cot

    student_chain = ChainExecutor(
        "student_cot_distilled_chain",
        [
            ChainStepNode(
                StepContract("step_1_wave", "学生蒸馏 s1", ("x1", "x2"), "s1", (-1.15, 1.15)),
                [StepCandidate("student_cot_step1", st_s1)],
            ),
            ChainStepNode(
                StepContract("step_2_quad", "学生蒸馏 s2", ("x1", "x2"), "s2", (-1.25, 1.25)),
                [StepCandidate("student_cot_step2", st_s2)],
            ),
            ChainStepNode(
                StepContract("step_3_synth", "学生蒸馏 y", ("s1", "s2"), "y", (-2.5, 2.5)),
                [StepCandidate("student_cot_step3", st_s3)],
            ),
        ],
    )
    mse_before_cot = sum(
        (student_chain.run({"x1": s.x[0], "x2": s.x[1]}).final_output - s.y) ** 2
        for s in holdout_samples
    ) / len(holdout_samples)

    if trace_val.valid and trace_pkt.reasoning_traces is not None:
        traces = trace_pkt.reasoning_traces
        s1_targets = [
            Sample(x=(samp.x[0], samp.x[1]), y=tr.scratchpad["s1"])
            for samp, tr in zip(trace_pkt.samples, traces)
        ]
        s2_targets = [
            Sample(x=(samp.x[0], samp.x[1]), y=tr.scratchpad["s2"])
            for samp, tr in zip(trace_pkt.samples, traces)
        ]

        # Mix Replay old-task samples into Step 2 student so legacy linear_affine stays protected
        replay_count = max(1, int(round((len(s2_targets) * replay_ratio) / max(0.05, 1.0 - replay_ratio))))
        rng_r = random.Random(seed + 543)
        replay_subset = [old_train[rng_r.randrange(len(old_train))] for _ in range(replay_count)]

        st_s1.train_local(
            s1_targets,
            epochs=epochs,
            learning_rate=0.015,
            seed=seed + 534,
            lr_decay="cosine",
        )
        # Match transactional replica semantics (fresh Adam state) just like receive_and_learn()
        st_s2.restore_snapshot(snap_s2)
        st_s2.train_local(
            [*s2_targets, *replay_subset],
            epochs=epochs,
            learning_rate=0.014,
            seed=seed + 544,
            lr_decay="cosine",
        )

        # Scheduled Sampling on Step 3: teacher trace intermediates + student predicted intermediates
        s3_teacher_inter = [
            Sample(x=(tr.scratchpad["s1"], tr.scratchpad["s2"]), y=tr.final_output)
            for tr in traces
        ]
        s3_student_inter = [
            Sample(x=(st_s1.predict(samp.x), st_s2.predict(samp.x)), y=tr.final_output)
            for samp, tr in zip(trace_pkt.samples, traces)
        ]
        st_s3.train_local(
            [*s3_teacher_inter, *s3_student_inter],
            epochs=epochs,
            learning_rate=0.015,
            seed=seed + 554,
            lr_decay="cosine",
        )

        cot_holdout_mse = sum(
            (student_chain.run({"x1": s.x[0], "x2": s.x[1]}).final_output - s.y) ** 2
            for s in holdout_samples
        ) / len(holdout_samples)
        old_after_cot = st_s2.evaluate_mse(old_holdout)

        improved_ok = cot_holdout_mse <= mse_before_cot * 0.90
        forgetting_ok = old_after_cot <= old_before_cot * 1.60 + 0.012
        if improved_ok and forgetting_ok:
            cot_outcome = "ACCEPTED"
        else:
            st_s1.restore_snapshot(snap_s1)
            st_s2.restore_snapshot(snap_s2)
            st_s3.restore_snapshot(snap_s3)
            cot_outcome = "ROLLED_BACK"
            cot_holdout_mse = mse_before_cot
            old_after_cot = old_before_cot

    ref_mse = rep_pseudo.new_task_mse_after
    def _gain(m: float) -> float:
        return ((ref_mse - m) / ref_mse) * 100.0 if ref_mse > 0 else 0.0

    methods = [
        CotDistillationMethodResult(
            method="student_pseudo_mlp",
            knowledge_type="pseudo_labels",
            packet_valid=rep_pseudo.validation.valid,
            outcome=rep_pseudo.outcome,
            holdout_mse=rep_pseudo.new_task_mse_after,
            rmse=math.sqrt(rep_pseudo.new_task_mse_after),
            gain_vs_pseudo_pct=0.0,
            old_task_mse_before=rep_pseudo.old_task_mse_before,
            old_task_mse_after=rep_pseudo.old_task_mse_after,
            old_task_protected=(
                rep_pseudo.old_task_mse_after is not None
                and rep_pseudo.old_task_mse_before is not None
                and rep_pseudo.old_task_mse_after <= rep_pseudo.old_task_mse_before * 1.60 + 0.012
            ),
            avg_steps=1.0,
            parameter_count=st_pseudo.parameter_count,
            checksum_prefix=pseudo_pkt_mlp.checksum[:12],
        ),
        CotDistillationMethodResult(
            method="student_pseudo_deep",
            knowledge_type="pseudo_labels",
            packet_valid=rep_deep.validation.valid,
            outcome=rep_deep.outcome,
            holdout_mse=rep_deep.new_task_mse_after,
            rmse=math.sqrt(rep_deep.new_task_mse_after),
            gain_vs_pseudo_pct=_gain(rep_deep.new_task_mse_after),
            old_task_mse_before=rep_deep.old_task_mse_before,
            old_task_mse_after=rep_deep.old_task_mse_after,
            old_task_protected=(
                rep_deep.old_task_mse_after is not None
                and rep_deep.old_task_mse_before is not None
                and rep_deep.old_task_mse_after <= rep_deep.old_task_mse_before * 1.60 + 0.012
            ),
            avg_steps=1.0,
            parameter_count=st_deep.parameter_count,
            checksum_prefix=pseudo_pkt_deep.checksum[:12],
        ),
        CotDistillationMethodResult(
            method="student_cot_distill",
            knowledge_type="reasoning_trace",
            packet_valid=trace_val.valid,
            outcome=cot_outcome,  # type: ignore[arg-type]
            holdout_mse=cot_holdout_mse,
            rmse=math.sqrt(cot_holdout_mse),
            gain_vs_pseudo_pct=_gain(cot_holdout_mse),
            old_task_mse_before=old_before_cot,
            old_task_mse_after=old_after_cot,
            old_task_protected=old_after_cot <= old_before_cot * 1.60 + 0.012,
            avg_steps=3.0,
            parameter_count=st_s1.parameter_count + st_s2.parameter_count + st_s3.parameter_count,
            checksum_prefix=trace_pkt.checksum[:12],
        ),
    ]

    return CotDistillationReport(
        timestamp=datetime.now(timezone.utc).isoformat(),
        seed=seed,
        query_samples=query_count,
        holdout_samples=holdout_count,
        teacher_chain_mse=teacher_chain_mse,
        methods=methods,
        tampered_packet_rejected=not tampered_val.valid,
        tampered_rejection_reason=tampered_val.rejection_reason,
    )


def run_cot_edge_feedback_ablation(
    *,
    seed: int = 202603,
    probe_count: int = 30,
    steady_count: int = 470,
    epochs: int = 75,
) -> CotEdgeFeedbackReport:
    """
    Phase 3 Experiment 2: Closed-Loop Step Backtrack -> Orchestrator EMA Edge Pruning.

    Connects ChainExecutor directly to CentralOrchestrator.is_edge_active and feeds
    step-level ReasoningTrace outcomes back into CentralOrchestrator.record_cot_step_feedback:
      - Probe phase (first 30 samples): faulty Step-1 primary fails contract -> triggers backtracking
        -> orchestrator penalizes EMA edge weight until w < prune_threshold -> prunes edge!
      - Steady phase (remaining samples): ChainExecutor automatically skips the pruned edge ->
        backtrack rate drops to 0.0%, avg expert calls drop to 3.00, accuracy remains optimal!
    """
    from .orchestrator import CentralOrchestrator

    _, e_wave, e_quad, e_synth = _train_hierarchical_teacher_chain(seed=seed, epochs=epochs)
    all_pts = _sample_2d_points(probe_count + steady_count, seed + 4201)
    all_samples = [
        Sample(
            x=pt,
            y=_eval_hierarchical_target(_eval_wave_concept(pt[0], pt[1]), _eval_quad_concept(pt[0], pt[1])),
        )
        for pt in all_pts
    ]
    probe_samples = all_samples[:probe_count]
    steady_samples = all_samples[probe_count:]

    orch = CentralOrchestrator(MnsConfig(task_label="sin_cos_wave", seed=seed, prune_threshold=0.25))
    orch.register_edge("expert_wave_faulty_primary", "step_1_wave", 0.35)
    orch.register_edge("teacher_wave", "step_1_wave", 0.50)

    def _faulty_primary(vec: Sequence[float]) -> float:
        if vec[0] > 0.20:
            return 4.75  # Out-of-range fault violating [-1.15, 1.15]
        return e_wave.predict(vec)

    adaptive_chain = ChainExecutor(
        "adaptive_ema_cot_chain",
        [
            ChainStepNode(
                StepContract("step_1_wave", "自适应门控 s1", ("x1", "x2"), "s1", (-1.15, 1.15)),
                [
                    StepCandidate("expert_wave_faulty_primary", _faulty_primary),
                    StepCandidate("teacher_wave", e_wave),
                ],
            ),
            ChainStepNode(
                StepContract("step_2_quad", "计算二次概念 s2", ("x1", "x2"), "s2", (-1.25, 1.25)),
                [StepCandidate("teacher_quad", e_quad)],
            ),
            ChainStepNode(
                StepContract("step_3_synth", "合成最终输出 y", ("s1", "s2"), "y", (-2.5, 2.5)),
                [StepCandidate("teacher_synth", e_synth)],
            ),
        ],
        is_candidate_active=orch.is_edge_active,
    )

    pruned_edges: List[str] = []

    def _run_phase(samples: Sequence[Sample], feed_back: bool) -> Tuple[float, float, float]:
        sq_err = 0.0
        bt_count = 0
        calls_sum = 0
        for s in samples:
            tr = adaptive_chain.run({"x1": s.x[0], "x2": s.x[1]})
            if feed_back:
                pruned_edges.extend(orch.record_cot_step_feedback(tr))
            sq_err += (tr.final_output - s.y) ** 2
            calls_sum += tr.total_expert_calls
            if tr.backtrack_count > 0:
                bt_count += 1
        n = max(1, len(samples))
        return sq_err / n, (bt_count / n) * 100.0, calls_sum / n

    probe_mse, probe_bt, probe_calls = _run_phase(probe_samples, feed_back=True)
    steady_mse, steady_bt, steady_calls = _run_phase(steady_samples, feed_back=True)

    cot_edges = [
        e for e in orch.get_connections() if e.to_expert in ("step_1_wave", "step_2_quad", "step_3_synth")
    ]
    return CotEdgeFeedbackReport(
        timestamp=datetime.now(timezone.utc).isoformat(),
        seed=seed,
        probe_samples=len(probe_samples),
        steady_samples=len(steady_samples),
        pruned_edges=pruned_edges,
        probe_backtrack_rate_pct=round(probe_bt, 2),
        steady_backtrack_rate_pct=round(steady_bt, 2),
        probe_avg_calls=round(probe_calls, 3),
        steady_avg_calls=round(steady_calls, 3),
        probe_mse=probe_mse,
        steady_mse=steady_mse,
        final_edges=cot_edges,
    )
