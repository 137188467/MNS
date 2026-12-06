from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Dict, List, Sequence

from .address_dataset import build_m2_address_dataset, evaluate_m2_by_group
from .address_ensemble import ALL_ADDRESS_STRATEGIES, AddressMultiExpertEngine
from .address_schema import AddressEvalReport
from .address_tagger import AddressSequenceTagger


def _mean_std(vals: Sequence[float]) -> Dict[str, float]:
    if not vals:
        return {"mean": 0.0, "std": 0.0}
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {"mean": round(m, 6), "std": round(s, 6)}


def run_m3_multiseed_benchmark(
    seeds: Sequence[int] = (202604, 202605, 202606),
    train_per_script: int = 120,
    cal_per_script: int = 32,
    holdout_per_script: int = 48,
    epochs: int = 32,
    out_dir: Path | None = None,
) -> Dict[str, object]:
    """
    Multi-seed M3 benchmark on M2 strictly zero-leakage unseen-city/unseen-road holdout.
    Compares:
      1. `single_mixed_h64`  : single mixed model (hidden=64) trained on all 4 scripts
      2. `single_mixed_h128` : capacity-expanded single mixed model (hidden=128)
      3. `mns_3expert_*`     : 3 parameter-isolated specialists (zh_hans / zh_hant / en)
                               with zero mixed training data (proves zero-shot Top-2 mixed fusion)
      4. `mns_4expert_*`     : 3 specialists + cross-script bridge (zh_hans / zh_hant / en / mixed)
                               with MNS 0.5 sparse gating (Top-1 single-script, Top-2 mixed)
    """
    t_start = time.perf_counter()
    per_seed_runs: List[Dict[str, object]] = []
    metric_keys = [
        "single_mixed_h64",
        "single_mixed_h128",
        "mns_3exp_fixed_weights",
        "mns_3exp_soft_gating",
        "mns_3exp_top1_gating",
        "mns_3exp_top2_gating",
        "mns_4exp_fixed_weights",
        "mns_4exp_soft_gating",
        "mns_4exp_top1_gating",
        "mns_4exp_top2_gating",
    ]
    buckets: Dict[str, Dict[str, List[float]]] = {
        k: {
            "macro_f1": [],
            "micro_f1": [],
            "full_em": [],
            "zh_hans_f1": [],
            "zh_hant_f1": [],
            "en_f1": [],
            "mixed_f1": [],
            "avg_calls": [],
            "latency_ms": [],
        }
        for k in metric_keys
    }

    for seed in seeds:
        ds = build_m2_address_dataset(
            seed=seed,
            train_per_script=train_per_script,
            cal_per_script=cal_per_script,
            holdout_per_script=holdout_per_script,
        )
        assert ds.isolation.zero_leakage, f"Leakage on seed {seed}"
        seed_row: Dict[str, object] = {
            "seed": seed,
            "train_size": len(ds.train),
            "cal_size": len(ds.calibration),
            "holdout_size": len(ds.independent_holdout),
            "zero_leakage": ds.isolation.zero_leakage,
            "models": {},
        }

        def _record(
            key: str,
            ov: AddressEvalReport,
            by_sc: Dict[str, AddressEvalReport],
            avg_calls: float,
            lat_ms: float,
        ) -> None:
            b = buckets[key]
            b["macro_f1"].append(ov.macro_f1)
            b["micro_f1"].append(ov.micro_f1)
            b["full_em"].append(ov.full_address_em)
            b["zh_hans_f1"].append(by_sc["zh_hans"].macro_f1)
            b["zh_hant_f1"].append(by_sc["zh_hant"].macro_f1)
            b["en_f1"].append(by_sc["en"].macro_f1)
            b["mixed_f1"].append(by_sc["mixed"].macro_f1)
            b["avg_calls"].append(avg_calls)
            b["latency_ms"].append(lat_ms)
            seed_row["models"][key] = {  # type: ignore[index]
                "macro_f1": round(ov.macro_f1, 4),
                "full_em": round(ov.full_address_em, 4),
                "zh_hans_f1": round(by_sc["zh_hans"].macro_f1, 4),
                "zh_hant_f1": round(by_sc["zh_hant"].macro_f1, 4),
                "en_f1": round(by_sc["en"].macro_f1, 4),
                "mixed_f1": round(by_sc["mixed"].macro_f1, 4),
                "avg_calls": round(avg_calls, 3),
                "latency_ms": round(lat_ms, 3),
            }

        # 1 & 2: Single mixed baselines (h=64 & h=128)
        for h_dim, key in ((64, "single_mixed_h64"), (128, "single_mixed_h128")):
            single = AddressSequenceTagger(
                expert_id=key,
                script_specialty="mixed",
                hidden_dim=h_dim,
                seed=seed,
            )
            single.train(
                [r.example for r in ds.train],
                epochs=epochs,
                batch_size=64,
                learning_rate=0.015,
                seed=seed,
            )
            t0 = time.perf_counter()
            preds = [single.parse(r.example.text, use_viterbi=True).tags for r in ds.independent_holdout]
            ev_ms = (time.perf_counter() - t0) * 1000.0
            grouped = evaluate_m2_by_group(ds.independent_holdout, preds, elapsed_ms=ev_ms)
            _record(
                key,
                grouped["overall"],  # type: ignore[arg-type]
                grouped["by_script"],  # type: ignore[arg-type]
                1.0,
                ev_ms / len(ds.independent_holdout),
            )

        # Train parameter-isolated specialists
        specialists: Dict[str, AddressSequenceTagger] = {}
        for idx_sc, sc in enumerate(("zh_hans", "zh_hant", "en", "mixed")):
            tr_ex = [r.example for r in ds.train if r.example.script == sc]
            spec = AddressSequenceTagger(
                expert_id=f"expert_{sc}",
                script_specialty=sc,  # type: ignore[arg-type]
                hidden_dim=64,
                seed=seed + idx_sc * 17,
            )
            spec.train(tr_ex, epochs=epochs, batch_size=32, learning_rate=0.015, seed=seed + idx_sc * 17)
            specialists[sc] = spec

        # 3: MNS 3-expert (zero mixed training data!)
        eng3 = AddressMultiExpertEngine(
            experts=[specialists["zh_hans"], specialists["zh_hant"], specialists["en"]]
        )
        eng3.calibrate(ds.calibration)
        rep3 = eng3.evaluate_all_strategies(ds.independent_holdout, use_viterbi=True)
        for strat in ALL_ADDRESS_STRATEGIES:
            ev = rep3.strategies[strat]
            _record(
                f"mns_3exp_{strat}",
                ev.overall,
                ev.by_script,
                ev.avg_expert_calls,
                ev.avg_latency_ms,
            )

        # 4: MNS 4-expert (tri-lingual + mixed bridge)
        eng4 = AddressMultiExpertEngine(
            experts=[
                specialists["zh_hans"],
                specialists["zh_hant"],
                specialists["en"],
                specialists["mixed"],
            ]
        )
        eng4.calibrate(ds.calibration)
        rep4 = eng4.evaluate_all_strategies(ds.independent_holdout, use_viterbi=True)
        for strat in ALL_ADDRESS_STRATEGIES:
            ev = rep4.strategies[strat]
            _record(
                f"mns_4exp_{strat}",
                ev.overall,
                ev.by_script,
                ev.avg_expert_calls,
                ev.avg_latency_ms,
            )

        per_seed_runs.append(seed_row)

    summary = {
        k: {m: _mean_std(vals) for m, vals in b.items()}
        for k, b in buckets.items()
    }
    report: Dict[str, object] = {
        "seeds": list(seeds),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "summary": summary,
        "per_seed": per_seed_runs,
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "m3_address_benchmark.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="MNS M3 Multi-Seed Address Specialist Benchmark")
    parser.add_argument("--seeds", type=int, nargs="+", default=[202604, 202605, 202606])
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--out-dir", type=str, default="artifacts")
    args = parser.parse_args()

    rep = run_m3_multiseed_benchmark(
        seeds=args.seeds,
        epochs=args.epochs,
        out_dir=Path(args.out_dir),
    )
    print(f"\n=== M3 Address Multi-Seed Benchmark ({len(args.seeds)} seeds, {rep['elapsed_sec']}s) ===")
    print(
        f"{'Model / Strategy':26s} | {'Macro-F1':13s} | {'Full-EM':13s} | "
        f"{'zh_hans':7s} | {'zh_hant':7s} | {'en':7s} | {'mixed':7s} | {'Calls':5s} | {'Lat(ms)':7s}"
    )
    print("-" * 116)
    summary: Dict[str, Dict[str, Dict[str, float]]] = rep["summary"]  # type: ignore[assignment]
    for k, m in summary.items():
        print(
            f"{k:26s} | "
            f"{m['macro_f1']['mean']*100:5.2f}±{m['macro_f1']['std']*100:4.2f}% | "
            f"{m['full_em']['mean']*100:5.2f}±{m['full_em']['std']*100:4.2f}% | "
            f"{m['zh_hans_f1']['mean']*100:6.2f}% | "
            f"{m['zh_hant_f1']['mean']*100:6.2f}% | "
            f"{m['en_f1']['mean']*100:6.2f}% | "
            f"{m['mixed_f1']['mean']*100:6.2f}% | "
            f"{m['avg_calls']['mean']:5.2f} | "
            f"{m['latency_ms']['mean']:6.2f}"
        )


if __name__ == "__main__":
    main()
