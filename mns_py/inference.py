from __future__ import annotations

import math
import random
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence, Tuple

from .expert import ExpertNetwork
from .types import (
    ContractValidationResult,
    ExpertOutputContract,
    InferencePrediction,
    InferenceStrategy,
    JointInferenceReport,
    Sample,
    StrategyEvaluation,
    StrategyRegimeMetric,
    TaskId,
)

ALL_INFERENCE_STRATEGIES: Tuple[InferenceStrategy, ...] = (
    "best_single",
    "fixed_weight",
    "soft_gating",
    "top1_gating",
    "top2_gating",
)

DEFAULT_SOFT_TEMPERATURES: Tuple[float, ...] = (
    0.0005,
    0.001,
    0.002,
    0.005,
    0.01,
    0.02,
    0.04,
)

DEFAULT_CANDIDATE_CLUSTERS: Tuple[int, ...] = (3, 6, 9)

DEFAULT_FIXED_TEMPERATURES: Tuple[float, ...] = (
    0.005,
    0.02,
    0.05,
    0.1,
    0.25,
    0.5,
)


def default_output_contract(task_label: TaskId) -> ExpertOutputContract:
    return ExpertOutputContract(
        contract_id="mns.scalar_regression.v1",
        task_label=task_label,
        input_dim=2,
        output_dim=1,
        target_range=(-2.5, 2.5),
        max_abs_output=10.0,
        scale_unit="raw_scalar",
    )


def count_coordinate_overlap(
    samples_a: Sequence[Sample], samples_b: Sequence[Sample]
) -> int:
    keys_a = {f"{s.x[0]:.6f},{s.x[1]:.6f}" for s in samples_a}
    return sum(1 for s in samples_b if f"{s.x[0]:.6f},{s.x[1]:.6f}" in keys_a)


def _softmax_from_mses(mses: Sequence[float], temperature: float) -> List[float]:
    temp = max(1e-6, temperature)
    min_mse = min(mses)
    exps = [math.exp(-max(0.0, m - min_mse) / temp) for m in mses]
    denom = max(1e-12, sum(exps))
    return [v / denom for v in exps]


def _squared_dist_2d(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    return dx * dx + dy * dy


def _fit_deterministic_kmeans_2d(
    samples: Sequence[Sample],
    num_clusters: int,
    max_iters: int = 12,
) -> Tuple[List[Tuple[float, float]], List[List[Sample]]]:
    k = max(1, min(num_clusters, len(samples)))
    sorted_samples = sorted(samples, key=lambda s: (s.x[0], s.x[1]))
    chunk = max(1, math.ceil(len(sorted_samples) / k))

    centroids: List[Tuple[float, float]] = []
    for c in range(k):
        slc = sorted_samples[c * chunk : (c + 1) * chunk]
        if slc:
            centroids.append(
                (
                    sum(s.x[0] for s in slc) / len(slc),
                    sum(s.x[1] for s in slc) / len(slc),
                )
            )
        else:
            centroids.append(sorted_samples[-1].x)

    buckets: List[List[Sample]] = [[] for _ in range(k)]
    for _ in range(max_iters):
        buckets = [[] for _ in range(k)]
        for s in samples:
            best_idx = min(range(k), key=lambda i: _squared_dist_2d(s.x, centroids[i]))
            buckets[best_idx].append(s)

        changed = False
        new_centroids: List[Tuple[float, float]] = []
        for idx in range(k):
            if buckets[idx]:
                cx = sum(s.x[0] for s in buckets[idx]) / len(buckets[idx])
                cy = sum(s.x[1] for s in buckets[idx]) / len(buckets[idx])
                if abs(cx - centroids[idx][0]) > 1e-6 or abs(cy - centroids[idx][1]) > 1e-6:
                    changed = True
                new_centroids.append((cx, cy))
            else:
                new_centroids.append(centroids[idx])
        centroids = new_centroids
        if not changed:
            break

    return centroids, buckets


class MultiExpertInferenceEngine:
    """
    MNS 0.5 Reusable Multi-Expert Joint Inference Engine.

    Enforces a shared ExpertOutputContract across all participating experts,
    calibrates gating parameters strictly on a held-out calibration split
    (never inspecting evaluation holdout data), and exposes unified predict/batch
    APIs comparing:
      - best_single
      - fixed_weight
      - soft_gating (input-conditioned full weighted fusion)
      - top1_gating (sparse top-1 expert invocation)
      - top2_gating (sparse top-2 expert invocation)
    """

    def __init__(
        self,
        experts: Sequence[ExpertNetwork],
        contract: ExpertOutputContract,
        *,
        num_clusters: int = 3,
        seed: int = 202603,
    ) -> None:
        if not experts:
            raise ValueError("MultiExpertInferenceEngine requires at least one expert.")
        self._experts: List[ExpertNetwork] = list(experts)
        self._expert_ids: List[str] = [e.expert_id for e in self._experts]
        self.contract = contract
        self.num_clusters = max(1, num_clusters)
        self.seed = seed

        self._calibrated = False
        self._calibration_count = 0
        self._best_single_idx = 0
        self._selected_fixed_temperature = 0.05
        self._selected_soft_temperature = 0.002
        self._selected_num_clusters = self.num_clusters
        self._fixed_weights: List[float] = [1.0 / len(self._experts)] * len(self._experts)
        self._centroids: List[Tuple[float, float]] = []
        self._cluster_weights: List[List[float]] = []

    @property
    def expert_ids(self) -> List[str]:
        return list(self._expert_ids)

    @property
    def is_calibrated(self) -> bool:
        return self._calibrated

    @property
    def calibrated_best_single_expert_id(self) -> str:
        return self._expert_ids[self._best_single_idx]

    @property
    def selected_soft_temperature(self) -> float:
        return self._selected_soft_temperature

    @property
    def selected_fixed_temperature(self) -> float:
        return self._selected_fixed_temperature

    @property
    def fixed_weights(self) -> Dict[str, float]:
        return {
            eid: self._fixed_weights[i] for i, eid in enumerate(self._expert_ids)
        }

    def verify_output_contract(
        self, probe_samples: Sequence[Sample]
    ) -> ContractValidationResult:
        issues: List[str] = []
        checked: List[str] = []
        probes = list(probe_samples[:60])

        for expert in self._experts:
            checked.append(expert.expert_id)
            if expert.input_dim != self.contract.input_dim:
                issues.append(
                    f"{expert.expert_id}: input_dim={expert.input_dim} != {self.contract.input_dim}"
                )
            if expert.output_dim != self.contract.output_dim:
                issues.append(
                    f"{expert.expert_id}: output_dim={expert.output_dim} != {self.contract.output_dim}"
                )
            if expert.primary_task != self.contract.task_label:
                issues.append(
                    f"{expert.expert_id}: primary_task={expert.primary_task} != {self.contract.task_label}"
                )

            for s in probes:
                if len(s.x) != self.contract.input_dim:
                    issues.append(
                        f"sample input dim {len(s.x)} != {self.contract.input_dim}"
                    )
                    break
                pred = expert.predict(s.x)
                if not math.isfinite(pred):
                    issues.append(f"{expert.expert_id}: produced non-finite output {pred}")
                    break
                if abs(pred) > self.contract.max_abs_output:
                    issues.append(
                        f"{expert.expert_id}: output magnitude {abs(pred):.3f} exceeds contract bound {self.contract.max_abs_output}"
                    )
                    break

        return ContractValidationResult(
            valid=len(issues) == 0,
            checked_experts=checked,
            issues=issues,
        )

    def _assign_cluster(
        self, x: Tuple[float, float], centroids: Optional[Sequence[Tuple[float, float]]] = None
    ) -> int:
        c_list = centroids if centroids is not None else self._centroids
        best_idx = 0
        best_dist = float("inf")
        for idx, centroid in enumerate(c_list):
            dist = _squared_dist_2d(x, centroid)
            if dist < best_dist:
                best_dist = dist
                best_idx = idx
        return best_idx

    def calibrate(
        self,
        calibration_samples: Sequence[Sample],
        *,
        soft_temperatures: Sequence[float] = DEFAULT_SOFT_TEMPERATURES,
        fixed_temperatures: Sequence[float] = DEFAULT_FIXED_TEMPERATURES,
        candidate_clusters: Optional[Sequence[int]] = None,
    ) -> ContractValidationResult:
        if len(calibration_samples) < 12:
            raise ValueError("At least 12 calibration samples are required.")

        contract_res = self.verify_output_contract(calibration_samples)
        if not contract_res.valid:
            raise ValueError(
                "Expert output contract violation: " + "; ".join(contract_res.issues)
            )

        # Deterministic internal split of calibration data (75% fit / 25% val)
        # so cluster resolution & temperature selection never peek at holdout data.
        cal_list = list(calibration_samples)
        rng = random.Random(self.seed + 909)
        shuffled = list(cal_list)
        rng.shuffle(shuffled)
        val_size = max(3, len(shuffled) // 4)
        cal_val = shuffled[:val_size]
        cal_fit = shuffled[val_size:]

        # Precompute expert predictions on cal_val for fast hyperparameter selection
        val_preds = [
            [expert.predict(s.x) for expert in self._experts] for s in cal_val
        ]

        # 1) Select fixed_weight temperature on cal_fit -> cal_val
        fit_global_mses = [expert.evaluate_mse(cal_fit) for expert in self._experts]
        best_fixed_temp = float(fixed_temperatures[0])
        best_fixed_val_mse = float("inf")
        for temp in fixed_temperatures:
            w = _softmax_from_mses(fit_global_mses, float(temp))
            sq_err = 0.0
            for idx, s in enumerate(cal_val):
                y_hat = sum(w[i] * val_preds[idx][i] for i in range(len(self._experts)))
                diff = y_hat - s.y
                sq_err += diff * diff
            val_mse = sq_err / len(cal_val)
            if val_mse < best_fixed_val_mse:
                best_fixed_val_mse = val_mse
                best_fixed_temp = float(temp)

        # 2) Select (num_clusters, soft_temperature) on cal_fit -> cal_val
        max_k = max(1, len(cal_fit) // 8)
        raw_k_list = (
            list(candidate_clusters)
            if candidate_clusters is not None
            else sorted({self.num_clusters, *DEFAULT_CANDIDATE_CLUSTERS})
        )
        valid_ks = [k for k in raw_k_list if 1 <= k <= max_k] or [min(self.num_clusters, max_k)]

        best_k = valid_ks[0]
        best_soft_temp = float(soft_temperatures[0])
        best_soft_val_mse = float("inf")
        for k_cand in valid_ks:
            fit_centroids, fit_buckets = _fit_deterministic_kmeans_2d(cal_fit, k_cand)
            fit_cluster_mses = [
                [
                    expert.evaluate_mse(bucket) if bucket else fit_global_mses[i]
                    for i, expert in enumerate(self._experts)
                ]
                for bucket in fit_buckets
            ]
            val_clusters = [
                self._assign_cluster(s.x, fit_centroids) for s in cal_val
            ]
            for temp in soft_temperatures:
                c_weights = [
                    _softmax_from_mses(mses, float(temp)) for mses in fit_cluster_mses
                ]
                sq_err = 0.0
                for idx, s in enumerate(cal_val):
                    w = c_weights[val_clusters[idx]]
                    y_hat = sum(w[i] * val_preds[idx][i] for i in range(len(self._experts)))
                    diff = y_hat - s.y
                    sq_err += diff * diff
                val_mse = sq_err / len(cal_val)
                if val_mse < best_soft_val_mse:
                    best_soft_val_mse = val_mse
                    best_soft_temp = float(temp)
                    best_k = k_cand

        # 3) Refit final parameters on the complete calibration set using chosen hyperparameters
        full_global_mses = [expert.evaluate_mse(cal_list) for expert in self._experts]
        self._best_single_idx = min(
            range(len(self._experts)), key=lambda i: full_global_mses[i]
        )
        self._selected_fixed_temperature = best_fixed_temp
        self._fixed_weights = _softmax_from_mses(full_global_mses, best_fixed_temp)

        full_centroids, full_buckets = _fit_deterministic_kmeans_2d(cal_list, best_k)
        self._selected_num_clusters = best_k
        self._centroids = full_centroids
        self._selected_soft_temperature = best_soft_temp
        self._cluster_weights = [
            _softmax_from_mses(
                [
                    expert.evaluate_mse(bucket) if bucket else full_global_mses[i]
                    for i, expert in enumerate(self._experts)
                ],
                best_soft_temp,
            )
            for bucket in full_buckets
        ]

        self._calibration_count = len(cal_list)
        self._calibrated = True
        return contract_res

    def predict(
        self,
        x: Tuple[float, float],
        strategy: InferenceStrategy = "soft_gating",
    ) -> InferencePrediction:
        if not self._calibrated:
            raise RuntimeError("Inference engine must be calibrated before calling predict().")

        if strategy == "best_single":
            idx = self._best_single_idx
            expert = self._experts[idx]
            return InferencePrediction(
                y_pred=expert.predict(x),
                strategy=strategy,
                selected_experts=[expert.expert_id],
                weights=[1.0],
                expert_calls=1,
                cluster_index=None,
            )

        if strategy == "fixed_weight":
            y_pred = 0.0
            for i, expert in enumerate(self._experts):
                y_pred += self._fixed_weights[i] * expert.predict(x)
            return InferencePrediction(
                y_pred=y_pred,
                strategy=strategy,
                selected_experts=list(self._expert_ids),
                weights=list(self._fixed_weights),
                expert_calls=len(self._experts),
                cluster_index=None,
            )

        c_idx = self._assign_cluster(x)
        raw_weights = self._cluster_weights[c_idx]

        if strategy == "soft_gating":
            y_pred = 0.0
            for i, expert in enumerate(self._experts):
                y_pred += raw_weights[i] * expert.predict(x)
            return InferencePrediction(
                y_pred=y_pred,
                strategy=strategy,
                selected_experts=list(self._expert_ids),
                weights=list(raw_weights),
                expert_calls=len(self._experts),
                cluster_index=c_idx,
            )

        if strategy == "top1_gating":
            best_i = max(range(len(raw_weights)), key=lambda i: raw_weights[i])
            expert = self._experts[best_i]
            return InferencePrediction(
                y_pred=expert.predict(x),
                strategy=strategy,
                selected_experts=[expert.expert_id],
                weights=[1.0],
                expert_calls=1,
                cluster_index=c_idx,
            )

        if strategy == "top2_gating":
            k = min(2, len(self._experts))
            ranked = sorted(
                range(len(raw_weights)), key=lambda i: raw_weights[i], reverse=True
            )[:k]
            w_sum = max(1e-12, sum(raw_weights[i] for i in ranked))
            norm_weights = [raw_weights[i] / w_sum for i in ranked]
            y_pred = 0.0
            sel_ids: List[str] = []
            for idx, w in zip(ranked, norm_weights):
                expert = self._experts[idx]
                y_pred += w * expert.predict(x)
                sel_ids.append(expert.expert_id)
            return InferencePrediction(
                y_pred=y_pred,
                strategy=strategy,
                selected_experts=sel_ids,
                weights=norm_weights,
                expert_calls=len(ranked),
                cluster_index=c_idx,
            )

        raise ValueError(f"Unsupported inference strategy: {strategy}")

    def predict_batch(
        self,
        inputs: Sequence[Tuple[float, float]],
        strategy: InferenceStrategy = "soft_gating",
    ) -> List[InferencePrediction]:
        return [self.predict(x, strategy=strategy) for x in inputs]

    def evaluate_strategy(
        self,
        holdout_samples: Sequence[Sample],
        regimes: Sequence[Tuple[str, Sequence[Sample]]],
        strategy: InferenceStrategy,
        *,
        reference_best_single_mse: Optional[float] = None,
    ) -> StrategyEvaluation:
        if not self._calibrated:
            raise RuntimeError("Inference engine must be calibrated before evaluation.")
        if not holdout_samples:
            raise ValueError("Holdout samples cannot be empty.")

        t0 = time.perf_counter()
        sq_err = 0.0
        abs_err = 0.0
        total_calls = 0

        for s in holdout_samples:
            pred = self.predict(s.x, strategy=strategy)
            diff = pred.y_pred - s.y
            sq_err += diff * diff
            abs_err += abs(diff)
            total_calls += pred.expert_calls

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        n = len(holdout_samples)
        mse = sq_err / n
        rmse = math.sqrt(mse)
        mae = abs_err / n

        if reference_best_single_mse is None:
            ref_mse = min(e.evaluate_mse(holdout_samples) for e in self._experts)
        else:
            ref_mse = reference_best_single_mse

        gain_pct = ((ref_mse - mse) / ref_mse) * 100.0 if ref_mse > 0 else 0.0

        regime_metrics: List[StrategyRegimeMetric] = []
        for label, reg_samples in regimes:
            if not reg_samples:
                continue
            r_sq_err = 0.0
            r_calls = 0
            weight_totals: Dict[str, float] = {eid: 0.0 for eid in self._expert_ids}
            for s in reg_samples:
                pred = self.predict(s.x, strategy=strategy)
                diff = pred.y_pred - s.y
                r_sq_err += diff * diff
                r_calls += pred.expert_calls
                for eid, w in zip(pred.selected_experts, pred.weights):
                    weight_totals[eid] = weight_totals.get(eid, 0.0) + w
            dominant_id = max(weight_totals.items(), key=lambda kv: kv[1])[0]
            reg_best_single = min(e.evaluate_mse(reg_samples) for e in self._experts)
            regime_metrics.append(
                StrategyRegimeMetric(
                    regime_label=label,
                    mse=r_sq_err / len(reg_samples),
                    best_single_mse=reg_best_single,
                    dominant_expert_id=dominant_id,
                    avg_expert_calls=r_calls / len(reg_samples),
                    sample_count=len(reg_samples),
                )
            )

        selected_temp: Optional[float] = None
        if strategy == "fixed_weight":
            selected_temp = self._selected_fixed_temperature
        elif strategy in ("soft_gating", "top1_gating", "top2_gating"):
            selected_temp = self._selected_soft_temperature

        return StrategyEvaluation(
            strategy=strategy,
            holdout_mse=mse,
            rmse=rmse,
            mae=mae,
            gain_vs_best_single_pct=gain_pct,
            avg_expert_calls=total_calls / n,
            total_expert_calls=total_calls,
            latency_ms=round(elapsed_ms, 3),
            us_per_sample=round((elapsed_ms * 1000.0) / n, 2),
            selected_temperature=selected_temp,
            regime_metrics=regime_metrics,
        )

    def evaluate_all_strategies(
        self,
        holdout_samples: Sequence[Sample],
        regimes: Sequence[Tuple[str, Sequence[Sample]]],
        *,
        benchmark_mode: str = "disjoint_3regime",
        strategies: Sequence[InferenceStrategy] = ALL_INFERENCE_STRATEGIES,
    ) -> JointInferenceReport:
        single_mses = [
            (e.expert_id, e.evaluate_mse(holdout_samples)) for e in self._experts
        ]
        single_mses.sort(key=lambda item: item[1])
        oracle_best_id, oracle_best_mse = single_mses[0]

        evaluations = [
            self.evaluate_strategy(
                holdout_samples,
                regimes,
                strategy,
                reference_best_single_mse=oracle_best_mse,
            )
            for strategy in strategies
        ]

        return JointInferenceReport(
            timestamp=datetime.now(timezone.utc).isoformat(),
            task_label=self.contract.task_label,
            seed=self.seed,
            benchmark_mode=benchmark_mode,
            contract=self.contract,
            calibration_samples=self._calibration_count,
            holdout_samples=len(holdout_samples),
            calibrated_best_single_expert_id=self.calibrated_best_single_expert_id,
            oracle_best_single_expert_id=oracle_best_id,
            oracle_best_single_mse=oracle_best_mse,
            selected_soft_temperature=self._selected_soft_temperature,
            selected_fixed_temperature=self._selected_fixed_temperature,
            strategies=evaluations,
            expert_ids=list(self._expert_ids),
        )
