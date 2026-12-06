from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .cot import run_cot_distillation_ablation, run_cot_edge_feedback_ablation
from .mlp import HAS_NUMPY
from .types import CotDistillationReport, CotEdgeFeedbackReport

DEFAULT_SEEDS: Tuple[int, ...] = (202603, 202604, 202605, 202606, 202607)


def _mean_std(values: Sequence[float]) -> Dict[str, float]:
    if not values:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def run_phase3_benchmark(
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    output_dir: str | Path = "artifacts",
) -> Dict[str, object]:
    t0 = time.perf_counter()
    print(
        f"=== MNS CoT Phase 3 多种子实验：轨迹蒸馏 + 步级回溯联动 EMA 剪枝 "
        f"(NumPy={'ON' if HAS_NUMPY else 'OFF'}, seeds={list(seeds)}) ==="
    )

    distill_reports: List[CotDistillationReport] = []
    edge_reports: List[CotEdgeFeedbackReport] = []

    for seed in seeds:
        st = time.perf_counter()
        d_rep = run_cot_distillation_ablation(seed=seed)
        e_rep = run_cot_edge_feedback_ablation(seed=seed)
        distill_reports.append(d_rep)
        edge_reports.append(e_rep)

        by_m = {m.method: m for m in d_rep.methods}
        p_mse = by_m["student_pseudo_mlp"].holdout_mse
        d_mse = by_m["student_pseudo_deep"].holdout_mse
        c_mse = by_m["student_cot_distill"].holdout_mse
        c_gain = by_m["student_cot_distill"].gain_vs_pseudo_pct
        print(
            f"[seed={seed}] {time.perf_counter() - st:4.2f}s | "
            f"Distill: pseudo={p_mse:.5f}, deep={d_mse:.5f} -> cot_trace={c_mse:.5f} ({c_gain:+.2f}%) "
            f"[tamper_blocked={d_rep.tampered_packet_rejected}] | "
            f"EMA Prune: bt {e_rep.probe_backtrack_rate_pct:.1f}% -> {e_rep.steady_backtrack_rate_pct:.1f}%, "
            f"calls {e_rep.probe_avg_calls:.2f} -> {e_rep.steady_avg_calls:.2f}, pruned={e_rep.pruned_edges}"
        )

    # Aggregate distillation
    method_names = [m.method for m in distill_reports[0].methods]
    distill_summary: Dict[str, object] = {
        "teacher_chain_mse": _mean_std([r.teacher_chain_mse for r in distill_reports]),
        "tampered_rejected_rate_pct": (
            sum(1 for r in distill_reports if r.tampered_packet_rejected) / len(distill_reports)
        )
        * 100.0,
        "methods": {},
    }
    for m_name in method_names:
        mses = [next(m for m in r.methods if m.method == m_name).holdout_mse for r in distill_reports]
        gains = [
            next(m for m in r.methods if m.method == m_name).gain_vs_pseudo_pct for r in distill_reports
        ]
        old_after = [
            float(next(m for m in r.methods if m.method == m_name).old_task_mse_after or 0.0)
            for r in distill_reports
        ]
        accepted_cnt = sum(
            1 for r in distill_reports if next(m for m in r.methods if m.method == m_name).outcome == "ACCEPTED"
        )
        protected_cnt = sum(
            1 for r in distill_reports if next(m for m in r.methods if m.method == m_name).old_task_protected
        )
        sample_m = next(m for m in distill_reports[0].methods if m.method == m_name)
        distill_summary["methods"][m_name] = {  # type: ignore[index]
            "knowledge_type": sample_m.knowledge_type,
            "holdout_mse": _mean_std(mses),
            "gain_vs_pseudo_pct": _mean_std(gains),
            "old_task_mse_after": _mean_std(old_after),
            "accepted_rate_pct": (accepted_cnt / len(distill_reports)) * 100.0,
            "old_task_protected_rate_pct": (protected_cnt / len(distill_reports)) * 100.0,
            "parameter_count": sample_m.parameter_count,
            "avg_steps": sample_m.avg_steps,
        }

    # Aggregate EMA feedback pruning
    edge_summary: Dict[str, object] = {
        "pruned_rate_pct": (
            sum(
                1
                for r in edge_reports
                if "expert_wave_faulty_primary->step_1_wave" in r.pruned_edges
            )
            / len(edge_reports)
        )
        * 100.0,
        "probe_backtrack_rate_pct": _mean_std([r.probe_backtrack_rate_pct for r in edge_reports]),
        "steady_backtrack_rate_pct": _mean_std([r.steady_backtrack_rate_pct for r in edge_reports]),
        "probe_avg_calls": _mean_std([r.probe_avg_calls for r in edge_reports]),
        "steady_avg_calls": _mean_std([r.steady_avg_calls for r in edge_reports]),
        "probe_mse": _mean_std([r.probe_mse for r in edge_reports]),
        "steady_mse": _mean_std([r.steady_mse for r in edge_reports]),
    }

    total_sec = round(time.perf_counter() - t0, 2)
    payload: Dict[str, object] = {
        "version": "MNS CoT Phase 3",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "numpy_enabled": HAS_NUMPY,
        "seeds": list(seeds),
        "total_duration_sec": total_sec,
        "summary": {
            "cot_trace_distillation": distill_summary,
            "cot_ema_edge_feedback": edge_summary,
        },
        "runs": {
            "distillation": [asdict(r) for r in distill_reports],
            "edge_feedback": [asdict(r) for r in edge_reports],
        },
    }

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    out_json = out / "mns_cot_phase3_benchmark.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[完成] 总耗时 {total_sec}s，Phase 3 报告已写入 {out_json.resolve()}")

    _print_summary(distill_summary, edge_summary)
    _try_save_chart(distill_summary, edge_summary, out / "mns_cot_phase3.png")
    return payload


def _print_summary(
    distill_summary: Dict[str, object], edge_summary: Dict[str, object]
) -> None:
    print("\n=== Phase 3.1：CoT 轨迹蒸馏 vs 终值伪标签蒸馏 (Mean ± Std across seeds) ===")
    t_mse = distill_summary["teacher_chain_mse"]  # type: ignore[index]
    print(
        f"教师链留出集 MSE = {t_mse['mean']:.5f} ± {t_mse['std']:.5f} | "
        f"篡改轨迹包拦截率 = {distill_summary['tampered_rejected_rate_pct']:.1f}%"
    )
    header = (
        f"{'Method':<22s} | {'Packet Type':<15s} | {'Holdout MSE':<20s} | "
        f"{'Gain vs Pseudo':<16s} | {'Old MSE':<16s} | {'Acc%':<5s} | {'Params':<6s}"
    )
    print(header)
    print("-" * len(header))
    for m_name, stats in distill_summary["methods"].items():  # type: ignore[union-attr]
        hm = stats["holdout_mse"]
        g = stats["gain_vs_pseudo_pct"]
        om = stats["old_task_mse_after"]
        print(
            f"{m_name:<22s} | {stats['knowledge_type']:<15s} | "
            f"{hm['mean']:.5f} ± {hm['std']:.5f}  | "
            f"{g['mean']:+6.2f} ± {g['std']:4.2f}%  | "
            f"{om['mean']:.5f} ± {om['std']:.5f} | "
            f"{stats['accepted_rate_pct']:5.1f} | {stats['parameter_count']:<6d}"
        )

    print("\n=== Phase 3.2：步级回溯联动协调器 EMA 边权剪枝 (Probe -> Steady) ===")
    pb = edge_summary["probe_backtrack_rate_pct"]  # type: ignore[index]
    sb = edge_summary["steady_backtrack_rate_pct"]  # type: ignore[index]
    pc = edge_summary["probe_avg_calls"]  # type: ignore[index]
    sc = edge_summary["steady_avg_calls"]  # type: ignore[index]
    sm = edge_summary["steady_mse"]  # type: ignore[index]
    print(
        f"故障边剪枝成功率: {edge_summary['pruned_rate_pct']:.1f}% | "
        f"回溯率: {pb['mean']:.1f}% -> {sb['mean']:.1f}% | "
        f"平均专家调用: {pc['mean']:.2f} -> {sc['mean']:.2f} | "
        f"稳态留出集 MSE: {sm['mean']:.5f} ± {sm['std']:.5f}"
    )


def _try_save_chart(
    distill_summary: Dict[str, object],
    edge_summary: Dict[str, object],
    chart_path: Path,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), dpi=140)

    # Panel 1: Distillation comparison
    ax1 = axes[0]
    methods = list(distill_summary["methods"].keys())  # type: ignore[union-attr]
    means = [distill_summary["methods"][m]["holdout_mse"]["mean"] for m in methods]  # type: ignore[index]
    stds = [distill_summary["methods"][m]["holdout_mse"]["std"] for m in methods]  # type: ignore[index]
    colors = ["#64748b", "#475569", "#2563eb"]
    x1 = np.arange(len(methods))
    bars = ax1.bar(x1, means, yerr=stds, capsize=3, color=colors, alpha=0.92)
    ax1.set_yscale("log")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(methods, rotation=12, ha="right", fontsize=8.5)
    ax1.set_ylabel("Student Holdout MSE (log scale)")
    ax1.set_title("Phase 3.1: CoT Trace Distillation vs Pseudo-Labels")
    ax1.grid(axis="y", alpha=0.25)
    for bar, val in zip(bars, means):
        ax1.text(bar.get_x() + bar.get_width() / 2, val * 1.16, f"{val:.4f}", ha="center", fontsize=8)

    # Panel 2: Probe vs Steady Backtrack Rate & Expert Calls
    ax2 = axes[1]
    phases = ["Probe Phase\n(Before EMA Prune)", "Steady Phase\n(After EMA Prune)"]
    bt_vals = [
        edge_summary["probe_backtrack_rate_pct"]["mean"],  # type: ignore[index]
        edge_summary["steady_backtrack_rate_pct"]["mean"],  # type: ignore[index]
    ]
    bars2 = ax2.bar(phases, bt_vals, color=["#f59e0b", "#16a34a"], width=0.45, alpha=0.92)
    ax2.set_ylabel("Step Backtrack Rate (%)")
    ax2.set_ylim(0, max(bt_vals) * 1.35 + 5)
    ax2.set_title("Phase 3.2: Closed-Loop EMA Backtrack Pruning")
    ax2.grid(axis="y", alpha=0.25)
    for bar, val in zip(bars2, bt_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(chart_path, dpi=140)
    plt.close(fig)
    print(f"[图表导出] 已保存 Phase 3 对比图至 {chart_path.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="MNS CoT Phase 3 Multi-Seed Benchmark")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--output-dir", default="artifacts")
    args = parser.parse_args()
    run_phase3_benchmark(seeds=args.seeds, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
