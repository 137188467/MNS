# MNS（多神经网络协作系统）阶段总结与实验结果报告

**更新日期**：2026-12-06  
**当前版本**：MNS 0.4（已完成 TypeScript 实验台与 Python/Colab 双端同步及验证）  
**GitHub 仓库**：`https://github.com/137188467/MNS.git`

---

## 1. 阶段总结（MNS 0.1 → MNS 0.4）

本项目遵循 **A 模式（受控协作型）** 与 **CPU 优先、参数完全隔离** 原则，现已完整落地并验证至 **MNS 0.4**：

| 阶段 | 核心能力与实现要点 | 验证状态 |
| :--- | :--- | :--- |
| **MNS 0.1 / 0.2** | CPU MLP 专家、参数隔离、`KnowledgePacket` 伪标签传递、7 项接收端校验、独立留出集评估 | 已完成 |
| **MNS 0.3** | 学习前参数快照与性能退化自动回滚（位级一致）、Replay 抗灾难性遗忘混合训练、SHA-256 校验与 `A → B → C` 多跳来源链溯源、环路与 `maxHops` 拦截 | 本地 8/8 & Colab 8/8 通过 |
| **MNS 0.4** | **Cosine Annealing 余弦学习率衰减**、**噪声候选专家 (`network_D`) 注册与低效边自动剪枝**、**基于效用×可靠度的动态教师路由**、**三域跨专家自动门控组合与正协作收益评估** | 本地 11/11 & Colab 11/11 通过 |

---

## 2. Google Colab 实测对比（MNS 0.3 vs MNS 0.4）

运行环境：Google Colab Linux CPU，Python 3.13.18，NumPy 向量化加速开启，随机种子 `seed=202603`，目标任务 `multiply`。

### 2.1 核心指标对照

| 实验指标 | MNS 0.3 Colab 实测 | MNS 0.4 Colab 实测 | 变化 / 结论 |
| :--- | :---: | :---: | :--- |
| **自动化测试 (`pytest`)** | `8/8 passed (24.49s)` | `11/11 passed (35.44s)` | 新增余弦 LR、动态剪枝、组合收益 3 项全通过 |
| **基线训练耗时** | `2160 ms` | `1701 ms` | 保持纯 CPU 秒级运行 |
| **教师 A 留出集 MSE** | `0.000054`（后期 ~8e-4 尖峰） | **`0.000017`**（尾部平滑 ~1.3e-5） | Cosine LR 消除震荡，误差降低 **68.5%** |
| **Hop 1 (`A → B`) 新任务 MSE** | `0.04434 -> 0.00102` (-97.71%) | `0.06708 -> 0.00147` (-97.81%) | `ACCEPTED`，有效迁移 |
| **Hop 1 (`A → B`) 旧任务 MSE** | `0.00033 -> 0.00118` | `0.00070 -> 0.00117` | Replay 将遗忘严格控制在阈值内 |
| **Hop 2 (`B → C`) 新任务 MSE** | `0.10488 -> 0.00371` (-96.47%) | **`0.11790 -> 0.00264`** (-97.76%) | 二跳精度进一步提升 |
| **Hop 2 (`B → C`) 旧任务 MSE** | `0.00210 -> 0.00441` | `0.00135 -> 0.00576` | `ACCEPTED`，来源链连续 |
| **投毒知识包回滚保护** | `ROLLED_BACK` (`0.00102 -> 0.42902`) | `ROLLED_BACK` (`0.00147 -> 0.39415`) | 100% 触发自动快照回滚 |
| **低效边剪枝 (`D → C`)** | 未实现 | 权重 `0.32 -> 0.215 < 0.25`，**已剪枝** | 自动切换至 `network_B → network_C` |
| **多域专家组合 MSE / 净收益** | 未实现 | `0.08212 -> 0.00120` (**+98.54%**) | 显著超越所有单专家 |

### 2.2 MNS 0.4 专家组合与分域路由详情（900 条独立留出集）

- **单专家全局 MSE 对比**：
  - `network_A`：`0.6866`
  - `network_B`：`0.2973`
  - `network_C`：`0.0821`（单专家最优）
  - **`MNS Composed`（自动门控组合）**：**`0.0012`**（相对最佳单专家净收益 **`+98.54%`**）

- **三域分域明细（300 条/域）**：
  - `主任务域 (multiply)`：主路由 `network_B (门控权重=0.37)` | 单专家最优 `0.00002` | 组合 `0.00131`
  - `左区仿射域 (linear_affine)`：主路由 `network_B (门控权重=1.00)` | 单专家最优 `0.00154` | 组合 `0.00156`
  - `右区二次域 (radial_norm)`：主路由 `network_C (门控权重=1.00)` | 单专家最优 `0.00072` | 组合 `0.00072`

### 2.3 MNS 0.4 动态通信边权（EMA JSON 记录）

```json
[
  {
    "from_expert": "network_A",
    "to_expert": "network_B",
    "weight": 0.4407,
    "active": true,
    "avg_utility": 0.499,
    "pruned_reason": null,
    "transfers_attempted": 2,
    "transfers_accepted": 1,
    "transfers_rolled_back": 1,
    "transfers_rejected": 0
  },
  {
    "from_expert": "network_B",
    "to_expert": "network_C",
    "weight": 0.5917,
    "active": true,
    "avg_utility": 0.7749,
    "pruned_reason": null,
    "transfers_attempted": 2,
    "transfers_accepted": 2,
    "transfers_rolled_back": 0,
    "transfers_rejected": 0
  },
  {
    "from_expert": "network_D",
    "to_expert": "network_C",
    "weight": 0.215,
    "active": false,
    "avg_utility": 0.02,
    "pruned_reason": "边权 0.215 低于剪枝阈值 0.25（ROLLED_BACK）",
    "transfers_attempted": 1,
    "transfers_accepted": 0,
    "transfers_rolled_back": 1,
    "transfers_rejected": 0
  },
  {
    "from_expert": "network_A",
    "to_expert": "network_C",
    "weight": 0.48,
    "active": true,
    "avg_utility": 0.48,
    "pruned_reason": null,
    "transfers_attempted": 0,
    "transfers_accepted": 0,
    "transfers_rolled_back": 0,
    "transfers_rejected": 0
  }
]
```

### 2.4 可视化产物归档

- MNS 0.3 Colab 图表：`public/assets/aistudio/___cd878c68.png`
- MNS 0.4 Colab 三联图表（Cosine LR 收敛曲线 + 独立留出散点图 + 三域协作收益柱状图）：`public/assets/aistudio/____1__30404892.png`

---

## 3. 本地环境自动测试结果汇总

1. **TypeScript 引擎 (`npm test`)**：**11/11 通过**
   - Hop 1 MSE：`0.08229 -> 0.00133` (-98.38%)；Hop 2 新任务 `0.00355` / 旧任务 `0.00646`
   - 教师 Cosine LR 留出集 MSE：`0.000011`；末 10 轮最大训练损失：`0.000011`
   - 动态剪枝 `network_D->network_C` (`w=0.215`)；三域自动专家组合 MSE `0.10090 -> 0.00368` (+96.36%)
   - 前端构建（`vite build`）与类型检查（`tsc --noEmit`）全部通过。
2. **Python 纯标准库后备环境 (`python3 -m unittest mns_py/test_mns.py -v`)**：**11/11 通过**（`214.394s`）。

---

## 4. 已知边界与 MNS 1.0 演进方向

### 当前工程边界
1. **同进程逻辑隔离**：目前各专家对象同处一个 Python/JS 进程内存空间，虽在代码接口上严格禁止互改权重，尚未做到物理进程与网络隔离。
2. **校验和 ≠ 身份认证**：SHA-256 仅能防篡改与损坏检测，无法防止恶意节点伪造 `sourceExpertId`。
3. **主任务域门控温度偏柔和**：当前 `temperature = 0.04` 使主任务域在 `A/B/C` 误差相近时均摊权重（`composed=0.00131` 略高于 `network_A` 单体 `0.00002`），后续调低温度可进一步逼近单域最优。
4. **合成基准范围**：当前结论基于二维连续数学回归与合成多域测试集，不直接等同于真实高维视觉/NLP 任务表现。

### 更新后的阶段计划
#### MNS 0.5：多专家联合推理
1. **统一专家输出契约**：多个专家对同一输入预测同一目标，并确保输出尺度可比较。
2. **可复用的输入条件门控**：将当前基于校准集与输入区域的门控评估整理为推理 API；逐步加入学习式门控。
3. **比较融合策略**：以最佳单专家为基线，对照全专家加权融合、Top-1 与 Top-2 门控的误差、稳定性、计算量和延迟。
4. **扩大评估覆盖**：使用独立校准集/留出集、多随机种子和更多任务，报告均值与波动范围。

#### MNS 0.6：同进程协作可靠性
1. **固定专家接口与不可变知识包**：禁止跨专家直接访问模型权重，通过协调器统一调度。
2. **事务式模型更新**：在快照或副本上训练，验证后原子提交，失败则丢弃更新。
3. **并发与跨实现一致性测试**：覆盖重复请求、并发更新、中途异常，并比较 TypeScript/Python 行为。

#### MNS 1.0：身份认证与可恢复运行
1. **发送者认证**：为知识包加入签名与接收端验签；SHA-256 校验和仅用于内容完整性检查。
2. **拓扑与快照持久化**：支持版本化保存和恢复专家状态、通信图与迁移记录。
3. **连续任务流基准**：评估长期遗忘、专家容量和门控稳定性。
4. **按需进程隔离**：当需要独立部署或更强故障/权限隔离时，再把专家拆成独立进程并使用标准 HTTP/JSON 协议。
