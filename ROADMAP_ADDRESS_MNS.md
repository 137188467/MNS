# MNS 简 / 繁 / 英地址识别与解析总实施计划

**制定日期**：2026-12-06  
**基线版本**：MNS 0.6（已具备参数隔离专家、MNS 0.5 稀疏门控联合推理、CoT Phase 1–3 结构化思维链与轨迹蒸馏、MNS 0.6 不可变知识包、Copy-on-Write 副本原子提交与 Python↔TypeScript 跨实现一致性校验）  
**终极目标**：构建一个**纯 CPU 优先、轻量、可审计、可持续学习**的多神经网络协作地址识别与解析系统，覆盖**简体中文、繁体中文（港澳台）、英文及跨境中英/繁简混写地址**。

---

## 一、总体架构映射（复用现有 MNS 核心能力）

| 现有 MNS 能力 | 在简 / 繁 / 英地址识别中的落点 |
| :--- | :--- |
| **参数隔离专长专家（MNS 0.1–0.4）** | `expert_zh_hans`（简体）、`expert_zh_hant`（繁体/港澳台）、`expert_en`（英文）与可选 `expert_noise_filter`（去噪），各自独立训练与升级 |
| **稀疏门控联合推理（MNS 0.5）** | 根据字符脚本、繁简特征字、英文关键词与邮编信号自动路由：纯单语走 `top1_gating` 压低延迟，中英/繁简混写走 `top2_gating` / `soft_gating` 概率融合 |
| **结构化思维链 `ChainExecutor`（CoT Phase 1–3）** | 4 步可审计解析链：去噪路由 → 序列标注初稿 → 省市区/邮编层级校验与残差纠错（冲突时步级回溯）→ 跨语种标准化输出 |
| **受控迁移 + Replay + CoT 蒸馏（MNS 0.3 / CoT P3）** | 简→繁通用道路/楼栋知识迁移，Replay 保护港澳台特有层级（段/巷/弄/邨），支持将多步教师链轨迹蒸馏至边缘轻量学生 |
| **不可变包 + Copy-on-Write 原子提交（MNS 0.6）** | 新城市/新楼盘在线热更新在隔离副本完成，独立留出集验收通过后原子切换，防脏标注投毒与并发读写脏态 |
| **步级回溯联动 EMA 剪枝（MNS 0.4 / CoT P3）** | 线上持续触发层级冲突或越界的退化/灰度专家自动降权并剪枝 |

---

## 二、分阶段实施总计划列表（M0 → M6）

### 阶段 M0：统一地址契约、序列标注协议与评测体系（已完成）
- [x] **固化跨语种地址输出契约（`AddressContract`）**：定义统一 10 槽位标准（`mns_py/address_schema.py` & `src/mns/addressSchema.ts`）：
  - `COUNTRY`（国家/地区）
  - `ADMIN1`（省 / 州 / 直辖市 / 特别行政区）
  - `ADMIN2`（市 / 郡 / 县级市）
  - `ADMIN3`（区 / 县 / 乡 / 镇）
  - `TOWN`（街道 / 里 / 村 / 堂区）
  - `ROAD`（路 / 街 / 大道 / 段）
  - `HOUSE_NO`（门牌号 / 巷 / 弄）
  - `UNIT`（楼栋 / 单元 / 室 / 座 / Apt / Suite / Flat）
  - `POSTCODE`（邮编 / ZIP / Postcode）
  - `POI_NOISE`（地标 / 建筑物名 / 收件人 / 电话 / 备注噪声）
- [x] **统一多语种 Tokenizer 与 BIOES 标注协议**：中文字级 + 英文/数字词元级统一切分与 `B-/I-/E-/S-/O`（41 类）标签编解码（无损还原原始字符偏移）。
- [x] **评测 KPI 模块**：实现 Token 准确率、字段级 Precision / Recall / Macro-F1、整条地址完全匹配率（Full-Address EM）与单条推理延迟统计。

### 阶段 M1：神经网络内核升级——从标量回归到轻量 CPU 序列标注（Core v2，已完成）
- [x] **扩展 `CpuMlp` 支持多分类输出（Python + TypeScript 双端同步）**：
  - 支持输出维度 `output_dim >= 1`（`output_dim = 1` 回归 MSE 保持 100% 向后兼容；`output_dim > 1` 启用数值稳定 `Softmax + Cross-Entropy`，支持硬标签与软概率分布蒸馏）；
  - 保留 `clone()` Copy-on-Write 副本训练与快照位级一致。
- [x] **轻量 CPU 序列标注模型（`AddressSequenceTagger`）**：
  - 构造 96 维跨语言完全一致的 FNV-1a Hash + 滑动窗口上下文 + 脚本/多语地址关键词特征（`mns_py/address_tagger.py` & `src/mns/addressTagger.ts`）；
  - 接入多分类 `CpuMlp` 输出逐位置 41 类标签概率分布；
  - 内置 **约束 Viterbi 合法转移解码器**，100% 消除非法 BIOES 转移。
- [x] **扩展 `KnowledgePacket` 协议**：支持 `knowledge_type = "sequence_pseudo_labels"`（含不可变冻结、规范 SHA-256 校验与软概率蒸馏），并通过 Python↔TypeScript 共享快照前向完全一致性验证（`< 1e-12`）。

### 阶段 M2：简 / 繁 / 英 + 混合地址数据集与行政区划知识库（已完成）
- [x] **行政区划与邮编字典（Gazetteer）**：共享数据源 [data/address_gazetteer.json](data/address_gazetteer.json) 与双端查询校验器（`mns_py/address_gazetteer.py` & `src/mns/addressGazetteer.ts`），覆盖中国大陆（13 市 27 区）、台湾/香港/澳门（12 区域 22 区、屋邨/堂区与 11 组香港中英双语街名对照）及英语国家（美/英/加/澳 15 城市、州缩写与 8 国邮编规则），支持行政层级冲突检测、缺省上级推断与缩写归一化。
- [x] **四类结构化语料与零泄漏切分**（`mns_py/address_dataset.py` & `src/mns/addressDataset.ts`）：
  1. 简体中文（标准、简称/缺省省市、无空格长串含噪、错别字）；
  2. 繁体中文（台湾段/巷/弄/號/樓、香港邨/苑/座/室、澳门堂区）；
  3. 英文地址（美式 ZIP+4、英式字母邮编、加/澳缩写、缺逗号大小写混杂含噪）；
  4. 跨境混合与含噪地址（香港双语、内地涉外写字楼、台湾中英、繁简混写 + 收件人/电话/括号备注）。
- [x] **严格按城市/区县 + 道路 + 文本三层隔离**：独立 `train / calibration / independent_holdout` 零泄漏校验（0 文本/0 道路/0 城市区县重叠）+ 3 类对抗投毒标注集（`label_flip`、`illegal_bioes`、`slot_truncation`），并测得 M1 单模型在严格未见城市留出集上的诚实基线（`Macro-F1 86.81%` / `Full-EM 51.79%`）。

### 阶段 M3：三语专长专家训练与 MNS 0.5 稀疏联合推理（已完成）
- [x] 训练参数隔离专长专家：`expert_zh_hans`、`expert_zh_hant`、`expert_en` 及可选跨语桥接专家 `expert_mixed`（均满足统一 `AddressContract` 校验）。
- [x] 将 `MultiExpertInferenceEngine` 适配至地址序列任务（`mns_py/address_ensemble.py` & `src/mns/addressEnsemble.ts`）：独立 `calibration` 集自动校准语种损失矩阵、门控温度 `T` 与逐词元融合权重 `token_alpha`；单语走 `top1_gating`（1 次调用，低延迟防干扰），混写走 `top2_gating` / `soft_gating`（逐位置概率融合 + Viterbi 解码），并通过 Python↔TypeScript 四策略共享快照 100% 一致性验证。
- [x] 多种子基准对照（`mns_py/benchmark_address_m3.py`，3 种子 × 严格未见城市/道路留出集）：
  - 3 专家零样本混写协作：`top2_gating` 相对 `top1_gating` 在 `mixed` 上提升 `+19.89 pp`（`52.20% → 72.09%`），平均仅 `1.14` 次专家调用；
  - 4 专家稀疏联合推理：`mns_4exp_top2_gating` 达 **`91.17 ± 0.31%` Macro-F1 / `65.28 ± 1.91%` Full-EM**（`1.14` 次调用、`2.45 ms/addr`），`soft_gating` 达 **`91.62%` / `67.66%`**，全面超越 `single_mixed_h64`（`89.20% / 61.71%`）与双倍宽度 `single_mixed_h128`（`89.97% / 62.70%`），且单语 `zh_hans`（`98.62%`）、`en`（`90.83%`）显著免于跨语干扰。

### 阶段 M4：地址解析 4 步结构化思维链（CoT `ChainExecutor` 落地）
- [ ] **Step 1（规范化与去噪）**：全半角规整、语种构成识别、剥离电话/姓名/快递备注。
- [ ] **Step 2（多专家序列标注初稿）**：稀疏路由专家产出初稿槽位与步级置信度。
- [ ] **Step 3（层级校验与残差纠错 / 步级回溯）**：基于行政区划层级图与邮编规则校验冲突，冲突时自动回溯切换备选专家或调用残差纠错模块补全缺省上级省市。
- [ ] **Step 4（标准化输出）**：输出统一结构化 JSON、繁简/缩写归一化与完整 `ReasoningTrace`。
- [ ] 消融实验：验证 4 步 CoT 相对一步直接标注在缺省省市、混写和错别字测试集上的 Full-Address EM 增益。

### 阶段 M5：跨语种受控知识迁移、CoT 蒸馏与持续防遗忘闭环
- [ ] **简 ↔ 繁受控迁移**：验证简体专家通过不可变 `KnowledgePacket` 向繁体专家迁移道路/楼栋结构，Replay 保护港澳台特有地址不遗忘，投毒包 100% 副本丢弃回滚。
- [ ] **CoT 轨迹蒸馏**：将 4 步教师链轨迹蒸馏至轻量边缘学生链，验证少样本新区域冷启动效果。
- [ ] **步级回溯联动 EMA 剪枝**：线上持续触发层级冲突的低质量候选专家自动降权剪枝。

### 阶段 M6：MNS 1.0 工程化验收、安全验签与交互实验台
- [ ] 发送者非对称数字签名与验签（区分内容完整性与身份认证）。
- [ ] 词表、专家快照、行政区划字典与 EMA 拓扑的版本化持久化、增量热更新与秒级恢复。
- [ ] Python HTTP/JSON 批量解析服务 + 浏览器实验台「简/繁/英地址解析」实时测试页（高亮字段切分、选中专家、思维链每步草稿与校验/回溯轨迹）。
- [ ] **跨实现一致性**：Python 训练导出的地址专家快照在 TypeScript/浏览器端前向预测 100% 一致。

---

## 三、最终验收指标门槛

| 验收维度 | 目标门槛 |
| :--- | :--- |
| 简 / 繁 / 英标准独立留出集字段级 Macro-F1 | `≥ 95.0%` |
| 简 / 繁 / 英整条地址完全匹配率（Full-Address EM） | `≥ 88.0%` |
| 跨境混写 / 含噪地址留出集字段级 Macro-F1 | `≥ 90.0%` |
| 单条地址纯 CPU 端到端解析延迟 | `< 5 ms` |
| 投毒/异常标注包自动拦截或回滚率 | `100%` |
| 持续学习旧区域 F1 遗忘漂移 | `< 1.0%` |
| Python ↔ TypeScript 共享快照前向预测一致率 | `100%` |
