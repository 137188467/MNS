from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .cot import run_hierarchical_cot_ablation, run_self_refine_cot_ablation
from .mlp import HAS_NUMPY
from .types import CotAblationReport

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


def _aggregate_reports(reports: Sequence[CotAblationReport]) -> Dict[str, object]:
    method_order = [m.method for m in reports[0].methods]
    summary: Dict[str, object] = {}
    for method in method_order:
        mses: List[float] = []
        gains: List[float] = []
        calls: List[float] = []
        steps: List[float] = []
        bt_rates: List[float] = []
        us_list: List[float] = []
        params = 0
        for rep in reports:
            m = next(item for item in rep.methods if item.method == method)
            mses.append(m.holdout_mse)
            gains.append(m.gain_vs_direct_pct)
            calls.append(m.avg_expert_calls)
            steps.append(m.avg_steps)
            bt_rates.append(m.backtrack_rate_pct)
            us_list.append(m.us_per_sample)
            params = m.parameter_count
        summary[method] = {
            "holdout_mse": _mean_std(mses),
            "gain_vs_direct_pct": _mean_std(gains),
            "avg_expert_calls": _mean_std(calls),
            "avg_steps": _mean_std(steps),
            "backtrack_rate_pct": _mean_std(bt_rates),
            "us_per_sample": _mean_std(us_list),
            "parameter_count": params,
        }
    return summary


def run_cot_benchmark(
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    output_dir: str | Path = "artifacts",
) -> Dict[str, object]:
    t0 = time.perf_counter()
    print(
        f"=== MNS 结构化思维链 (CoT MVP) 多种子消融实验 "
        f"(NumPy={'ON' if HAS_NUMPY else 'OFF'}, seeds={list(seeds)}) ==="
    )

    hier_reports: List[CotAblationReport] = []
    refine_reports: List[CotAblationReport] = []

    for seed in seeds:
        st = time.perf_counter()
        h_rep = run_hierarchical_cot_ablation(seed=seed)
        r_rep = run_self_refine_cot_ablation(seed=seed)
        hier_reports.append(h_rep)
        refine_reports.append(r_rep)

        h_dir = next(m for m in h_rep.methods if m.method == "direct_mlp")
        h_cot = next(m for m in h_rep.methods if m.method == "cot_scheduled")
        r_dir = next(m for m in r_rep.methods if m.method == "direct_mlp")
        r_cot = next(m for m in r_rep.methods if m.method == "cot_self_refine")
        print(
            f"[seed={seed}] {time.perf_counter() - st:4.2f}s | "
            f"Hierarchical: direct={h_dir.holdout_mse:.5f} -> cot={h_cot.holdout_mse:.5f} ({h_cot.gain_vs_direct_pct:+.2f}%) | "
            f"Self-Refine: direct={r_dir.holdout_mse:.5f} -> cot={r_cot.holdout_mse:.5f} ({r_cot.gain_vs_direct_pct:+.2f}%)"
        )

    summary = {
        "hierarchical_composition": _aggregate_reports(hier_reports),
        "conditional_self_refine": _aggregate_reports(refine_reports),
    }

    total_sec = round(time.perf_counter() - t0, 2)
    payload: Dict[str, object] = {
        "version": "MNS CoT MVP (Phase 1+2)",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "numpy_enabled": HAS_NUMPY,
        "seeds": list(seeds),
        "total_duration_sec": total_sec,
        "summary": summary,
        "runs": {
            "hierarchical_composition": [asdict(r) for r in hier_reports],
            "conditional_self_refine": [asdict(r) for r in refine_reports],
        },
    }

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    out_json = out / "mns_cot_benchmark.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[完成] 总耗时 {total_sec}s，CoT 消融结果已写入 {out_json.resolve()}")

    _print_tables(summary)
    _try_save_chart(summary, out / "mns_cot_ablation.png")
    return payload


def _print_tables(summary: Dict[str, Dict[str, object]]) -> None:
    print("\n=== MNS 结构化思维链 (CoT) vs Direct 消融汇总 (Mean ± Std across seeds) ===")
    for bench_name, methods_map in summary.items():
        print(f"\n--- 基准: {bench_name} ---")
        header = (
            f"{'Method':<22s} | {'MSE (mean ± std)':<22s} | {'Gain vs Direct':<16s} | "
            f"{'Steps':<5s} | {'Calls':<5s} | {'BT%':<6s} | {'Params':<6s} | {'us/s':<7s}"
        )
        print(header)
        print("-" * len(header))
        for method, stats in methods_map.items():
            m = stats["holdout_mse"]  # type: ignore[index]
            g = stats["gain_vs_direct_pct"]  # type: ignore[index]
            st = stats["avg_steps"]["mean"]  # type: ignore[index]
            ca = stats["avg_expert_calls"]["mean"]  # type: ignore[index]
            bt = stats["backtrack_rate_pct"]["mean"]  # type: ignore[index]
            pa = stats["parameter_count"]  # type: ignore[index]
            us = stats["us_per_sample"]["mean"]  # type: ignore[index]
            print(
                f"{method:<22s} | {m['mean']:.5f} ± {m['std']:.5f}    | "
                f"{g['mean']:+6.2f} ± {g['std']:4.2f}%  | "
                f"{st:5.2f} | {ca:5.2f} | {bt:5.1f}% | {pa:<6d} | {us:7.2f}"
            )


def _try_save_chart(summary: Dict[str, Dict[str, object]], chart_path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception:
        return

    benches = list(summary.keys())
    fig, axes = plt.subplots(1, len(benches), figsize=(7.2 * len(benches), 4.6), dpi=140)
    if len(benches) == 1:
        axes = [axes]

    palette = ["#64748b", "#475569", "#f59e0b", "#2563eb", "#16a34a"]

    for ax, bench in zip(axes, benches):
        methods = list(summary[bench].keys())
        means = [summary[bench][m]["holdout_mse"]["mean"] for m in methods]  # type: ignore[index]
        stds = [summary[bench][m]["holdout_mse"]["std"] for m in methods]  # type: ignore[index]
        x = np.arange(len(methods))
        bars = ax.bar(
            x,
            means,
            yerr=stds,
            capsize=3,
            color=[palette[i % len(palette)] for i in range(len(methods))],
            alpha=0.92,
        )
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=18, ha="right", fontsize=8)
        ax.set_ylabel("Holdout MSE (log scale, lower better)")
        ax.set_title(f"Structured CoT Ablation: {bench}")
        ax.grid(axis="y", alpha=0.25)
        for bar, val in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val * 1.15,
                f"{val:.4f}",
                ha="center",
                fontsize=7.5,
            )

    plt.tight_layout()
    plt.savefig(chart_path, dpi=140)
    plt.close(fig)
    print(f"[图表导出] 已保存 CoT 消融对比图至 {chart_path.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="MNS Structured CoT Multi-Seed Ablation Benchmark")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--output-dir", default="artifacts")
    args = parser.parse_args()
    run_cot_benchmark(seeds=args.seeds, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
