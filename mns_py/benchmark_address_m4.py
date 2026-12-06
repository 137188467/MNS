from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Dict, List, Sequence

from .address_cot import AddressCotExecutor
from .address_dataset import build_m2_address_dataset, evaluate_m2_by_group
from .address_ensemble import AddressMultiExpertEngine
from .address_gazetteer import load_address_gazetteer
from .address_schema import AddressEvalReport
from .address_tagger import AddressSequenceTagger


def _mean_std(vals: Sequence[float]) -> Dict[str, float]:
    if not vals:
        return {"mean": 0.0, "std": 0.0}
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {"mean": round(m, 6), "std": round(s, 6)}


def run_m4_cot_ablation_benchmark(
    seeds: Sequence[int] = (202604, 202605, 202606),
    train_per_script: int = 120,
    cal_per_script: int = 32,
    holdout_per_script: int = 48,
    epochs: int = 32,
    out_dir: Path | None = None,
) -> Dict[str, object]:
    """
    M4 3-Seed Ablation Benchmark on M2 strictly zero-leakage unseen-city/unseen-road holdout:
      1. `single_mixed_h64`   : 1-step single mixed model baseline
      2. `m3_top2_direct`     : 1-step M3 sparse Top-2 multi-expert (no CoT)
      3. `m4_cot_step1_only`  : Step 1 (normalize+denoise) + Step 2 (M3 draft), without Step 3 repair
      4. `m4_cot_full_4step`  : Full 4-step CoT (Step 1 + Step 2 + Step 3 verify/backtrack/repair + Step 4)
    """
    t_start = time.perf_counter()
    gaz = load_address_gazetteer()
    methods = [
        "single_mixed_h64",
        "m3_top2_direct",
        "m4_cot_step1_only",
        "m4_cot_full_4step",
    ]
    focus_regimes = [
        "zh_hans_abbr_missing_admin",
        "zh_hans_typo",
        "zh_hant_hk_estate",
        "zh_hant_mo_parish",
        "en_uk_postcode",
        "en_noisy_nocomma_mixedcase",
        "mixed_hk_bilingual",
    ]
    buckets: Dict[str, Dict[str, List[float]]] = {
        m: {
            "macro_f1": [],
            "full_em": [],
            "zh_hans_f1": [],
            "zh_hant_f1": [],
            "en_f1": [],
            "mixed_f1": [],
            "zh_hans_em": [],
            "zh_hant_em": [],
            "en_em": [],
            "mixed_em": [],
            "avg_calls": [],
            "latency_ms": [],
            "backtrack_rate": [],
            "parent_inferred_rate": [],
            **{f"em_{r}": [] for r in focus_regimes},
        }
        for m in methods
    }

    for seed in seeds:
        ds = build_m2_address_dataset(
            seed=seed,
            train_per_script=train_per_script,
            cal_per_script=cal_per_script,
            holdout_per_script=holdout_per_script,
            gazetteer=gaz,
        )
        assert ds.isolation.zero_leakage

        # 1. Single mixed baseline
        single = AddressSequenceTagger(
            expert_id="single_mixed_h64", script_specialty="mixed", hidden_dim=64, seed=seed
        )
        single.train(
            [r.example for r in ds.train],
            epochs=epochs,
            batch_size=64,
            learning_rate=0.015,
            seed=seed,
        )
        t0 = time.perf_counter()
        s_preds = [single.parse(r.example.text, use_viterbi=True).tags for r in ds.independent_holdout]
        s_ms = (time.perf_counter() - t0) * 1000.0
        s_grp = evaluate_m2_by_group(ds.independent_holdout, s_preds, elapsed_ms=s_ms)

        def _store(
            method: str,
            grp: Dict[str, object],
            avg_calls: float,
            lat_ms: float,
            bt_rate: float = 0.0,
            inf_rate: float = 0.0,
        ) -> None:
            b = buckets[method]
            ov: AddressEvalReport = grp["overall"]  # type: ignore[assignment]
            by_sc: Dict[str, AddressEvalReport] = grp["by_script"]  # type: ignore[assignment]
            by_reg: Dict[str, AddressEvalReport] = grp["by_regime"]  # type: ignore[assignment]
            b["macro_f1"].append(ov.macro_f1)
            b["full_em"].append(ov.full_address_em)
            for sc in ("zh_hans", "zh_hant", "en", "mixed"):
                b[f"{sc}_f1"].append(by_sc[sc].macro_f1)
                b[f"{sc}_em"].append(by_sc[sc].full_address_em)
            b["avg_calls"].append(avg_calls)
            b["latency_ms"].append(lat_ms)
            b["backtrack_rate"].append(bt_rate)
            b["parent_inferred_rate"].append(inf_rate)
            for reg in focus_regimes:
                if reg in by_reg:
                    b[f"em_{reg}"].append(by_reg[reg].full_address_em)

        _store("single_mixed_h64", s_grp, 1.0, s_ms / len(ds.independent_holdout))

        # Train 4 specialists + M3 engine
        experts = []
        for idx_sc, sc in enumerate(("zh_hans", "zh_hant", "en", "mixed")):
            spec = AddressSequenceTagger(
                expert_id=f"expert_{sc}",
                script_specialty=sc,  # type: ignore[arg-type]
                hidden_dim=64,
                seed=seed + idx_sc * 17,
            )
            spec.train(
                [r.example for r in ds.train if r.example.script == sc],
                epochs=epochs,
                batch_size=32,
                learning_rate=0.015,
                seed=seed + idx_sc * 17,
            )
            experts.append(spec)

        engine = AddressMultiExpertEngine(experts=experts)
        engine.calibrate(ds.calibration)

        # 2. M3 direct (no CoT)
        ev_m3 = engine.evaluate_strategy(ds.independent_holdout, strategy="top2_gating", use_viterbi=True)
        _store(
            "m3_top2_direct",
            {"overall": ev_m3.overall, "by_script": ev_m3.by_script, "by_regime": ev_m3.by_regime},
            ev_m3.avg_expert_calls,
            ev_m3.avg_latency_ms,
        )

        # 3. M4 CoT Step 1 only (no Step 3 repair/backtrack)
        cot_s1 = AddressCotExecutor(
            engine,
            gaz,
            draft_strategy="top2_gating",
            enable_step1_denoise=True,
            enable_step3_repair=False,
            enable_step3_backtrack=False,
        )
        t1 = time.perf_counter()
        res_s1 = [cot_s1.parse(r.example.text) for r in ds.independent_holdout]
        ms_s1 = (time.perf_counter() - t1) * 1000.0
        grp_s1 = evaluate_m2_by_group(ds.independent_holdout, [x.tags for x in res_s1], elapsed_ms=ms_s1)
        _store(
            "m4_cot_step1_only",
            grp_s1,
            sum(x.trace.total_expert_calls for x in res_s1) / len(res_s1),
            ms_s1 / len(res_s1),
        )

        # 4. M4 Full 4-step CoT
        cot_full = AddressCotExecutor(
            engine,
            gaz,
            draft_strategy="top2_gating",
            enable_step1_denoise=True,
            enable_step3_repair=True,
            enable_step3_backtrack=True,
        )
        t2 = time.perf_counter()
        res_full = [cot_full.parse(r.example.text) for r in ds.independent_holdout]
        ms_full = (time.perf_counter() - t2) * 1000.0
        grp_full = evaluate_m2_by_group(ds.independent_holdout, [x.tags for x in res_full], elapsed_ms=ms_full)

        # Measure missing-parent completion rate on `zh_hans_abbr_missing_admin`
        missing_admin_recs = [
            (r, x)
            for r, x in zip(ds.independent_holdout, res_full)
            if r.regime == "zh_hans_abbr_missing_admin"
        ]
        inferred_ok = sum(
            1
            for _, x in missing_admin_recs
            if "ADMIN1" in x.standardized_fields and "ADMIN2" in x.standardized_fields
        )
        inf_rate = inferred_ok / max(1, len(missing_admin_recs))

        _store(
            "m4_cot_full_4step",
            grp_full,
            sum(x.trace.total_expert_calls for x in res_full) / len(res_full),
            ms_full / len(res_full),
            bt_rate=sum(1 for x in res_full if x.trace.backtrack_count > 0) / len(res_full),
            inf_rate=inf_rate,
        )

    summary = {m: {k: _mean_std(v) for k, v in b.items()} for m, b in buckets.items()}
    report: Dict[str, object] = {
        "seeds": list(seeds),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "summary": summary,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "m4_address_cot_ablation.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="MNS M4 4-Step Address CoT Ablation Benchmark")
    parser.add_argument("--seeds", type=int, nargs="+", default=[202604, 202605, 202606])
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--out-dir", type=str, default="artifacts")
    args = parser.parse_args()

    rep = run_m4_cot_ablation_benchmark(
        seeds=args.seeds, epochs=args.epochs, out_dir=Path(args.out_dir)
    )
    summary: Dict[str, Dict[str, Dict[str, float]]] = rep["summary"]  # type: ignore[assignment]
    print(f"\n=== M4 4-Step Address CoT Ablation ({len(args.seeds)} seeds, {rep['elapsed_sec']}s) ===")
    print(
        f"{'Method':20s} | {'Macro-F1':13s} | {'Full-EM':13s} | "
        f"{'hans_EM':7s} | {'hant_EM':7s} | {'en_EM':7s} | {'mix_EM':7s} | {'Calls':5s} | {'Lat(ms)':7s}"
    )
    print("-" * 112)
    for m, d in summary.items():
        print(
            f"{m:20s} | "
            f"{d['macro_f1']['mean']*100:5.2f}±{d['macro_f1']['std']*100:4.2f}% | "
            f"{d['full_em']['mean']*100:5.2f}±{d['full_em']['std']*100:4.2f}% | "
            f"{d['zh_hans_em']['mean']*100:6.2f}% | "
            f"{d['zh_hant_em']['mean']*100:6.2f}% | "
            f"{d['en_em']['mean']*100:6.2f}% | "
            f"{d['mixed_em']['mean']*100:6.2f}% | "
            f"{d['avg_calls']['mean']:5.2f} | "
            f"{d['latency_ms']['mean']:6.2f}"
        )

    print("\n--- Hard Regimes Full-Address EM Gain (M3 Direct -> M4 Full 4-Step CoT) ---")
    for reg in (
        "zh_hans_abbr_missing_admin",
        "zh_hans_typo",
        "zh_hant_hk_estate",
        "zh_hant_mo_parish",
        "en_uk_postcode",
        "en_noisy_nocomma_mixedcase",
        "mixed_hk_bilingual",
    ):
        k = f"em_{reg}"
        v3 = summary["m3_top2_direct"][k]["mean"] * 100
        v4 = summary["m4_cot_full_4step"][k]["mean"] * 100
        print(f"  {reg:28s}: {v3:6.2f}% -> {v4:6.2f}% ({v4-v3:+6.2f}pp)")
    inf_r = summary["m4_cot_full_4step"]["parent_inferred_rate"]["mean"] * 100
    print(f"  Missing-Admin Parent Completion Rate (ADMIN1+ADMIN2): {inf_r:.2f}%")


if __name__ == "__main__":
    main()
