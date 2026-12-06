from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .datasets import build_composite_benchmark, build_overlapping_composite_benchmark
from .inference import ALL_INFERENCE_STRATEGIES, count_coordinate_overlap
from .mlp import HAS_NUMPY
from .orchestrator import CentralOrchestrator
from .types import InferenceStrategy, MnsConfig, TaskId

DEFAULT_TASKS: Tuple[TaskId, ...] = ("multiply", "quadratic_mix", "sin_cos_wave")
DEFAULT_SEEDS: Tuple[int, ...] = (202603, 202604, 202605, 202606, 202607)


def _mean_std(values: Sequence[float]) -> Dict[str, float]:
    if not values:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    mean_v = statistics.fmean(values)
    std_v = statistics.stdev(values) if len(values) > 1 else 0.0
    return {
        "mean": mean_v,
        "std": std_v,
        "min": min(values),
        "max": max(values),
    }


def run_multi_task_benchmark(
    *,
    tasks: Sequence[TaskId] = DEFAULT_TASKS,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    benchmark_modes: Sequence[str] = ("disjoint_3regime", "boundary_blend"),
    teacher_epochs: int = 75,
    student_epochs: int = 60,
    output_dir: str | Path = "artifacts",
) -> Dict[str, object]:
    t_start = time.perf_counter()
    print(
        f"=== MNS 0.5 多任务×多种子联合推理基准测试 "
        f"(NumPy={'ON' if HAS_NUMPY else 'OFF'}, tasks={list(tasks)}, seeds={list(seeds)}) ==="
    )

    raw_runs: List[Dict[str, object]] = []
    agg_summary: Dict[str, Dict[str, Dict[str, object]]] = {}

    for task in tasks:
        agg_summary[task] = {}
        for mode in benchmark_modes:
            agg_summary[task][mode] = {}

        per_mode_reports: Dict[str, List[Dict[str, object]]] = {m: [] for m in benchmark_modes}
        hop_stats: List[Dict[str, object]] = []

        for seed in seeds:
            run_t0 = time.perf_counter()
            cfg = MnsConfig(
                task_label=task,
                seed=seed,
                teacher_epochs=teacher_epochs,
                student_transfer_epochs=student_epochs,
                replay_enabled=True,
                replay_ratio=0.30,
                lr_decay="cosine",
            )
            orch = CentralOrchestrator(cfg)
            base = orch.train_baselines()
            hop1, hop2 = orch.run_multi_hop_propagation()

            hop_info = {
                "task": task,
                "seed": seed,
                "teacher_holdout_mse": float(base["teacher_holdout_mse"]),
                "hop1_outcome": hop1[1].outcome,
                "hop1_mse_after": hop1[1].new_task_mse_after,
                "hop2_outcome": hop2[1].outcome if hop2 else "SKIPPED",
                "hop2_mse_after": hop2[1].new_task_mse_after if hop2 else None,
            }
            hop_stats.append(hop_info)

            mode_results: Dict[str, object] = {}
            for mode in benchmark_modes:
                bm = (
                    build_overlapping_composite_benchmark(task, seed)
                    if mode == "boundary_blend"
                    else build_composite_benchmark(task, seed)
                )
                overlap = count_coordinate_overlap(bm.calibration, bm.holdout)
                if overlap != 0:
                    raise RuntimeError(
                        f"Calibration/Holdout overlap detected ({overlap}) for task={task}, seed={seed}, mode={mode}"
                    )

                report = orch.evaluate_joint_inference(benchmark_mode=mode)
                rep_dict = asdict(report)
                rep_dict["calibration_holdout_overlap"] = overlap
                per_mode_reports[mode].append(rep_dict)
                mode_results[mode] = rep_dict

            elapsed = time.perf_counter() - run_t0
            disjoint_soft = next(
                s for s in mode_results["disjoint_3regime"]["strategies"] if s["strategy"] == "soft_gating"  # type: ignore[index]
            )
            disjoint_top1 = next(
                s for s in mode_results["disjoint_3regime"]["strategies"] if s["strategy"] == "top1_gating"  # type: ignore[index]
            )
            print(
                f"[{task:<13s} | seed={seed}] {elapsed:5.2f}s | "
                f"A={hop_info['teacher_holdout_mse']:.6f} | "
                f"H1={hop_info['hop1_outcome']}({hop_info['hop1_mse_after']:.5f}) | "
                f"H2={hop_info['hop2_outcome']} | "
                f"soft={disjoint_soft['holdout_mse']:.5f}({disjoint_soft['gain_vs_best_single_pct']:+.2f}%) | "
                f"top1={disjoint_top1['holdout_mse']:.5f}({disjoint_top1['gain_vs_best_single_pct']:+.2f}%)"
            )
            raw_runs.append(
                {
                    "task": task,
                    "seed": seed,
                    "training": hop_info,
                    "modes": mode_results,
                }
            )

        # Aggregate per mode and per strategy across seeds
        for mode in benchmark_modes:
            reps = per_mode_reports[mode]
            oracle_mses = [float(r["oracle_best_single_mse"]) for r in reps]
            strat_agg: Dict[str, object] = {
                "num_seeds": len(reps),
                "oracle_best_single_mse": _mean_std(oracle_mses),
                "strategies": {},
            }
            for strat in ALL_INFERENCE_STRATEGIES:
                mses: List[float] = []
                gains: List[float] = []
                calls: List[float] = []
                latencies: List[float] = []
                us_per_s: List[float] = []
                regime_mses: Dict[str, List[float]] = {}

                for r in reps:
                    st = next(s for s in r["strategies"] if s["strategy"] == strat)  # type: ignore[index]
                    mses.append(float(st["holdout_mse"]))
                    gains.append(float(st["gain_vs_best_single_pct"]))
                    calls.append(float(st["avg_expert_calls"]))
                    latencies.append(float(st["latency_ms"]))
                    us_per_s.append(float(st["us_per_sample"]))
                    for rm in st["regime_metrics"]:
                        regime_mses.setdefault(rm["regime_label"], []).append(float(rm["mse"]))

                strat_agg["strategies"][strat] = {  # type: ignore[index]
                    "holdout_mse": _mean_std(mses),
                    "gain_vs_best_single_pct": _mean_std(gains),
                    "avg_expert_calls": _mean_std(calls),
                    "latency_ms": _mean_std(latencies),
                    "us_per_sample": _mean_std(us_per_s),
                    "regime_mse": {k: _mean_std(v) for k, v in regime_mses.items()},
                }
            agg_summary[task][mode] = strat_agg

    total_sec = round(time.perf_counter() - t_start, 2)
    payload: Dict[str, object] = {
        "version": "MNS 0.5",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "numpy_enabled": HAS_NUMPY,
        "tasks": list(tasks),
        "seeds": list(seeds),
        "benchmark_modes": list(benchmark_modes),
        "teacher_epochs": teacher_epochs,
        "student_epochs": student_epochs,
        "total_duration_sec": total_sec,
        "summary": agg_summary,
        "runs": raw_runs,
    }

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    out_json = out / "mns05_benchmark.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[完成] 总耗时 {total_sec}s，汇总报告已写入 {out_json.resolve()}")

    _print_summary_tables(agg_summary, tasks, benchmark_modes)
    _try_save_chart(agg_summary, tasks, out / "mns05_strategy_comparison.png")
    return payload


def _print_summary_tables(
    agg_summary: Dict[str, Dict[str, Dict[str, object]]],
    tasks: Sequence[TaskId],
    modes: Sequence[str],
) -> None:
    print("\n=== MNS 0.5 策略汇总对照表 (Mean ± Std across seeds) ===")
    for mode in modes:
        print(f"\n--- 基准模式: {mode} ---")
        header = f"{'Task':<14s} | {'Strategy':<12s} | {'MSE (mean ± std)':<22s} | {'Gain %':<15s} | {'Calls':<5s} | {'us/sample':<10s}"
        print(header)
        print("-" * len(header))
        for task in tasks:
            strategies_map = agg_summary[task][mode]["strategies"]  # type: ignore[index]
            for strat in ALL_INFERENCE_STRATEGIES:
                s = strategies_map[strat]  # type: ignore[index]
                m = s["holdout_mse"]
                g = s["gain_vs_best_single_pct"]
                c = s["avg_expert_calls"]["mean"]
                u = s["us_per_sample"]["mean"]
                print(
                    f"{task:<14s} | {strat:<12s} | "
                    f"{m['mean']:.5f} ± {m['std']:.5f}    | "
                    f"{g['mean']:+6.2f} ± {g['std']:4.2f}% | "
                    f"{c:5.2f} | {u:8.2f}"
                )


def _try_save_chart(
    agg_summary: Dict[str, Dict[str, Dict[str, object]]],
    tasks: Sequence[TaskId],
    chart_path: Path,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception:
        return

    modes = [m for m in ("disjoint_3regime", "boundary_blend") if m in agg_summary[tasks[0]]]
    if not modes:
        return

    fig, axes = plt.subplots(1, len(modes), figsize=(7.5 * len(modes), 4.8), dpi=140)
    if len(modes) == 1:
        axes = [axes]

    strategy_colors = {
        "best_single": "#64748b",
        "fixed_weight": "#f59e0b",
        "soft_gating": "#2563eb",
        "top1_gating": "#16a34a",
        "top2_gating": "#7c3aed",
    }

    x = np.arange(len(tasks))
    width = 0.15

    for ax, mode in zip(axes, modes):
        for idx, strat in enumerate(ALL_INFERENCE_STRATEGIES):
            means = [
                agg_summary[t][mode]["strategies"][strat]["holdout_mse"]["mean"]  # type: ignore[index]
                for t in tasks
            ]
            stds = [
                agg_summary[t][mode]["strategies"][strat]["holdout_mse"]["std"]  # type: ignore[index]
                for t in tasks
            ]
            offset = (idx - (len(ALL_INFERENCE_STRATEGIES) - 1) / 2.0) * width
            ax.bar(
                x + offset,
                means,
                width,
                yerr=stds,
                capsize=2.5,
                label=strat,
                color=strategy_colors[strat],
                alpha=0.9,
            )
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(tasks)
        ax.set_ylabel("Holdout MSE (log scale, lower better)")
        ax.set_title(f"MNS 0.5 Joint Inference ({mode})")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(chart_path, dpi=140)
    plt.close(fig)
    print(f"[图表导出] 已保存策略对比图至 {chart_path.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="MNS 0.5 Multi-Task Multi-Seed Joint Inference Benchmark")
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=list(DEFAULT_TASKS),
        choices=["multiply", "quadratic_mix", "sin_cos_wave"],
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(DEFAULT_SEEDS),
    )
    parser.add_argument("--teacher-epochs", type=int, default=75)
    parser.add_argument("--student-epochs", type=int, default=60)
    parser.add_argument("--output-dir", default="artifacts")
    args = parser.parse_args()

    run_multi_task_benchmark(
        tasks=args.tasks,
        seeds=args.seeds,
        teacher_epochs=args.teacher_epochs,
        student_epochs=args.student_epochs,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
