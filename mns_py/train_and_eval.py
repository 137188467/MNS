from __future__ import annotations

import argparse
from pathlib import Path

from .mlp import HAS_NUMPY
from .orchestrator import CentralOrchestrator
from .types import LrDecayMode, MnsConfig, TaskId


def run_experiment(
    task_label: TaskId = "multiply",
    teacher_epochs: int = 75,
    student_epochs: int = 60,
    replay_ratio: float = 0.30,
    prune_threshold: float = 0.25,
    lr_decay: LrDecayMode = "cosine",
    seed: int = 202603,
    output_dir: str = "artifacts",
) -> CentralOrchestrator:
    print(
        f"=== MNS 0.5 Python 训练与验证实验 (NumPy加速={'开启' if HAS_NUMPY else '纯Python后备'}, 学习率={lr_decay}) ==="
    )
    cfg = MnsConfig(
        task_label=task_label,
        seed=seed,
        teacher_epochs=teacher_epochs,
        student_transfer_epochs=student_epochs,
        replay_enabled=True,
        replay_ratio=replay_ratio,
        prune_threshold=prune_threshold,
        lr_decay=lr_decay,
    )
    orch = CentralOrchestrator(cfg)

    base = orch.train_baselines()
    print(
        f"[基线训练] 耗时 {base['duration_ms']} ms | 教师 A 留出集 MSE = {base['teacher_holdout_mse']:.6f}"
    )
    print(
        f"           学生 B 初始新任务 MSE = {base['student_b_new_before_mse']:.5f}, "
        f"旧任务 MSE = {base['student_b_old_before_mse']:.5f}"
    )

    hop1, hop2 = orch.run_multi_hop_propagation()
    p1, r1 = hop1
    print(
        f"[Hop 1 A->B] 结果={r1.outcome} | 新任务 MSE: {r1.new_task_mse_before:.5f} -> {r1.new_task_mse_after:.5f} "
        f"(下降 {r1.new_task_improvement_pct:.2f}%)"
    )
    print(
        f"             旧任务 MSE: {r1.old_task_mse_before:.5f} -> {r1.old_task_mse_after:.5f} | "
        f"checksum={p1.checksum[:16]}..."
    )

    if hop2 is not None:
        p2, r2 = hop2
        print(
            f"[Hop 2 B->C] 结果={r2.outcome} | 新任务 MSE: {r2.new_task_mse_before:.5f} -> {r2.new_task_mse_after:.5f} "
            f"(下降 {r2.new_task_improvement_pct:.2f}%)"
        )
        print(
            f"             旧任务 MSE: {r2.old_task_mse_before:.5f} -> {r2.old_task_mse_after:.5f} | "
            f"parentKnowledgeId={p2.parent_knowledge_id}"
        )

    # MNS 0.4: 动态通信图路由与低效边自动剪枝
    route_decision = orch.register_dynamic_candidate_and_route("network_C")
    print(f"[动态路由] {route_decision.summary}")

    # MNS 0.4: 自动专家组合与多域协作净收益评测
    comp = orch.evaluate_collaboration_composition()
    print(
        f"[专家组合] 最佳单专家 {comp.best_single_expert_id} MSE = {comp.best_single_mse:.5f} -> "
        f"自动组合 MSE = {comp.composed_mse:.5f} (协作净收益 +{comp.collaboration_gain_pct:.2f}%)"
    )
    for reg in comp.regime_breakdown:
        print(
            f"           - {reg.regime_label}: 路由至 {reg.assigned_expert_id} (门控权重={reg.assigned_weight:.2f}) | "
            f"单专家最优={reg.best_single_mse:.5f} | 组合={reg.composed_mse:.5f}"
        )

    # MNS 0.5: 多专家联合推理策略对比 (best_single / fixed_weight / soft_gating / top1 / top2)
    joint = orch.evaluate_joint_inference(benchmark_mode="disjoint_3regime")
    print(
        f"[联合推理 MNS 0.5] 校准集={joint.calibration_samples} | 留出集={joint.holdout_samples} | "
        f"最优单专家={joint.oracle_best_single_expert_id} (MSE={joint.oracle_best_single_mse:.5f}) | "
        f"自动校准温度 T_soft={joint.selected_soft_temperature}, T_fixed={joint.selected_fixed_temperature}"
    )
    for st in joint.strategies:
        print(
            f"           - {st.strategy:<12s}: MSE={st.holdout_mse:.6f} | "
            f"相对最佳单专家={st.gain_vs_best_single_pct:+7.2f}% | "
            f"专家调用={st.avg_expert_calls:.2f}/样本 | 延迟={st.latency_ms:.2f}ms ({st.us_per_sample:.1f}us/样本)"
        )

    # 投毒包自动回滚验证
    _, r_poison = orch.inject_poisoned_transfer("network_B")
    print(f"[投毒保护] 结果={r_poison.outcome} | 触发原因: {r_poison.rollback_reason}")

    paths = orch.save_artifacts(output_dir)
    print(f"[产物导出] {Path(paths['reports']).resolve()} 等文件已保存至 {output_dir}/")
    return orch


def main() -> None:
    parser = argparse.ArgumentParser(description="MNS 0.4 Colab / CLI Training & Verification")
    parser.add_argument(
        "--task", default="multiply", choices=["multiply", "quadratic_mix", "sin_cos_wave"]
    )
    parser.add_argument("--teacher-epochs", type=int, default=75)
    parser.add_argument("--student-epochs", type=int, default=60)
    parser.add_argument("--replay-ratio", type=float, default=0.30)
    parser.add_argument("--prune-threshold", type=float, default=0.25)
    parser.add_argument("--lr-decay", default="cosine", choices=["cosine", "constant"])
    parser.add_argument("--seed", type=int, default=202603)
    parser.add_argument("--output-dir", default="artifacts")
    args = parser.parse_args()

    run_experiment(
        task_label=args.task,
        teacher_epochs=args.teacher_epochs,
        student_epochs=args.student_epochs,
        replay_ratio=args.replay_ratio,
        prune_threshold=args.prune_threshold,
        lr_decay=args.lr_decay,
        seed=args.seed,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
