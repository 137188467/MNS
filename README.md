# MNS：多神经网络协作系统

MNS 是一个 CPU 优先的多专家神经网络实验项目，包含浏览器实验台和 Python 训练/验证实现。项目用于研究专家之间的知识迁移、受控协作和多专家预测组合；当前基准以二维合成回归任务为主。

## 功能概览

- **独立专家模型**：专家各自持有模型参数，协调器负责任务编排和通信图管理。
- **知识迁移**：通过 `KnowledgePacket` 传递教师专家生成的伪标签，并在接收端验证目标、任务、数值范围、重复率、跳数和 SHA-256 校验和。
- **受控学习**：学生模型可混合旧任务 Replay 样本；训练前保存快照，评估不达标时回滚。
- **来源溯源与动态路由**：记录多跳迁移来源，根据迁移效用更新连接权重，并剪除低效连接。
- **专家组合与联合推理**：通过共享输出契约与 `MultiExpertInferenceEngine`，在独立校准集上自动校准输入条件门控，支持固定权重、全专家软门控、稀疏 Top-1 与 Top-2 路由，并在多任务与多种子上对比误差、调用次数和延迟。
- **结构化多步思维链（CoT）**：通过 `StepContract` 与 `ChainExecutor` 在显式草稿纸（Scratchpad）上编排多步专家协作推理，支持步级契约校验、越界自动回溯、残差迭代精修、`KnowledgePacket(reasoning_trace)` 轨迹蒸馏及步级回溯联动协调器 EMA 边权自动剪枝。
- **实验界面**：查看训练、迁移、拓扑、数据集、遥测结果和自动化测试。

## 项目结构

```text
src/                 React/Vite 实验台与 TypeScript MNS 引擎
src/mns/             数据集、MLP、专家、联合推理引擎、协调器、校验及测试
src/components/      拓扑、数据、遥测、溯源和测试视图
mns_py/              Python MNS 引擎、联合推理、多任务基准和 pytest/unittest 套件
public/assets/       实验图表与相关报告资源
MNS_0.4_实验结果与阶段总结.md
MNS_0.5_实验结果与阶段总结.md
```

## 环境与运行

### 浏览器实验台

需要 Node.js 和 npm。安装依赖并启动开发服务器：

```bash
npm install
npm run dev
```

在浏览器打开终端输出中的本地地址（默认端口 `3000`）。

### Python 实验

建议使用虚拟环境。安装项目列出的 Python 依赖：

```bash
python -m venv .venv
```

Windows PowerShell：

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

运行训练与验证流水线：

```bash
python -m mns_py.train_and_eval --task multiply
```

运行 MNS 0.5 多任务 × 多种子联合推理批量基准（3 任务 × 5 种子 × 2 基准模式）：

```bash
python -m mns_py.benchmark_mns05
```

运行结构化思维链（CoT）5 种子消融实验（Phase 1–2 复合/精修链 + Phase 3 轨迹蒸馏与 EMA 闭环剪枝）：

```bash
python -m mns_py.benchmark_cot
python -m mns_py.benchmark_cot_phase3
```

运行简/繁/英地址识别 M3 稀疏联合推理、M4 4 步 CoT 消融与 M5 迁移/蒸馏/EMA 剪枝基准：

```bash
python -m mns_py.benchmark_address_m3
python -m mns_py.benchmark_address_m4
python -m mns_py.benchmark_address_m5
```

支持的任务标签为 `multiply`、`quadratic_mix` 和 `sin_cos_wave`。可用 `--help` 查看训练轮数、随机种子、学习率调度和产物目录等选项。默认实验产物写入 `artifacts/`。

## 检查与测试

```bash
npm test
npm run lint
npm run build
python -m pytest -v mns_py/test_mns.py mns_py/test_cross_impl.py mns_py/test_address_m0_m1.py mns_py/test_address_m2.py mns_py/test_address_m3.py mns_py/test_address_m4.py mns_py/test_address_m5.py
```

最近一次本地验证：

| 检查 | 结果 |
| --- | --- |
| TypeScript 自动测试 | 27/27 通过（含 M0–M5 地址序列标注、多语字典、稀疏多专家、4 步 CoT 与迁移/蒸馏/EMA 剪枝） |
| Python pytest（`.venv` + NumPy 2.5.5，含跨实现一致性与 M0–M5） | 44/44 通过 |
| Python ↔ TypeScript 跨实现一致性（`test_cross_impl.py` + `test_address_m0_m1..m5.py`） | 14 组知识包 SHA-256 / `RejectionCode` 100% 一致；回归 & 四语地址前向误差 `< 1e-12`；字典校验、M3 四策略与 M4 4 步 CoT 100% 一致 |
| TypeScript 类型检查 | 通过 |
| Vite 生产构建 | 通过；Vite 对配置中的 `__dirname` 发出兼容性提示 |
| MNS 0.5 批量基准（3 任务 × 5 种子） | 30 组评测完成，68.4 秒，零校准/留出重叠 |
| 结构化思维链消融（Phase 1–3，5 种子） | 多步推理 +87.5%~+94.3%；轨迹蒸馏 +74.6%（相对深度伪标签再降 51.6%）；EMA 剪枝后稳态回溯 0.0% |

Python 测试在 NumPy 不可用时会自动缩小样本规模并走纯 Python 路径，耗时较长；安装 `requirements.txt` 中的 NumPy 后使用向量化路径。测试汇总和实验指标见 [MNS 0.5 阶段总结与实验结果](MNS_0.5_实验结果与阶段总结.md) 与 [MNS 0.4 阶段总结与实验结果](MNS_0.4_实验结果与阶段总结.md)。

## 当前边界

- 专家目前在同一进程内运行，接口约束不能替代操作系统级隔离。
- SHA-256 校验和用于发现包内容变化，不提供发送者身份认证。
- 当前多专家联合推理采用基于校准集内部验证自动选参的空间区域门控，已支持固定权重、全专家软门控、Top-1 与 Top-2 稀疏调度，但尚未引入端到端训练的神经门控网络。
- 现有主要结果来自二维合成回归与多域/边界混合基准，尚不足以代表真实视觉或语言任务。
- 自动化测试覆盖 MNS 引擎逻辑，尚未覆盖完整的浏览器端到端交互。

## 更新后的路线图

### MNS 0.5：多专家联合推理（已完成）

1. 已固定多专家共享输出契约（`ExpertOutputContract`）并在校准前自动校验输入/输出维度、任务标签和数值尺度。
2. 已抽离可复用的 `MultiExpertInferenceEngine` 推理 API（Python + TypeScript 双端同步），实现固定权重、输入条件软门控、Top-1 与 Top-2 稀疏路由。
3. 已建立 3 任务 × 5 种子 × 双基准模式（三域分离 + 边界过渡混合）评测脚本 `mns_py/benchmark_mns05.py`，对比误差、稳定性、调用次数与延迟，并确保校准集与留出集零重叠。

### MNS 0.6：同进程协作可靠性（已完成）

1. 已在 Python（`frozen=True` + `tuple`）与 TypeScript（`readonly` + `freezeKnowledgePacket` 深度冻结）中实现不可变知识包，禁止跨专家或接收端直接篡改数据包。
2. 已将 `receive_and_learn` 升级为 **Copy-on-Write 副本训练 + 原子提交**（隔离 `staging_mlp` 副本训练，验证通过后原子替换主模型引用），配合线程锁与重入护栏，覆盖重复请求幂等拦截、并发读写隔离与训练中途异常中止测试。
3. 已统一 Python 与 TypeScript 的规范 8 位小数 SHA-256 摘要、JSON 序列化及 `RejectionCode` 拒绝码，并建立自动化跨实现一致性套件（`mns_py/test_cross_impl.py` + `src/mns/crossImplCli.ts`）。

### MNS 1.0：身份认证与可恢复运行

1. 为迁移数据加入发送者认证和接收端验签；区分内容完整性校验与身份认证。
2. 支持拓扑、迁移记录和模型快照的版本化保存及恢复。
3. 建立连续任务流基准，评估长期遗忘、专家容量和门控稳定性。
4. 当需要独立部署或更强故障/权限隔离时，再把专家进程化并采用标准 HTTP/JSON 协议。

## 相关资料

- [简 / 繁 / 英地址识别与解析总实施计划](ROADMAP_ADDRESS_MNS.md)
- [MNS 结构化思维链（CoT Phase 1–3）实验报告](MNS_CoT_思维链实验报告.md)
- [MNS 0.5 实验结果与阶段总结](MNS_0.5_实验结果与阶段总结.md)
- [MNS 0.4 实验结果与阶段总结](MNS_0.4_实验结果与阶段总结.md)
- [GitHub 仓库](https://github.com/137188467/MNS)
