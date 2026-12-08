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

### 阶段 M4：地址解析 4 步结构化思维链（CoT `ChainExecutor` 落地，已完成）
- [x] **Step 1（规范化与去噪）**（`mns_py/address_cot.py` & `src/mns/addressCot.ts`）：等长全半角规整、安全错别字规整（`街到/大到/冻/豪/录`）、英文全大写/全小写大小写恢复、尾部收件人/电话/括号备注无损剥离与纯净语种构成识别。
- [x] **Step 2（多专家序列标注初稿）**：调用 M3 `AddressMultiExpertEngine` 稀疏路由产出初稿槽位、BIOES 标签与步级置信度。
- [x] **Step 3（层级校验与残差纠错 / 步级回溯）**：基于 M2 行政区划层级图与 8 国邮编规则校验冲突；低置信度/故障主专家或持久冲突时自动触发步级回溯切换健康备选专家并记录 `failed_experts`；执行 Gazetteer 引导的残差边界与槽位纠错（港澳台合并区划拆分、英式/加/澳/美 ZIP+4 邮编与未见城市对齐）并自动推断补全缺省上级省市。
- [x] **Step 4（标准化输出）**：输出统一结构化 JSON、`standardized_fields`（缩写归一化 + 缺省上级补全）、香港中英双语街名映射与完整 4 步 `AddressReasoningTrace`，并通过 Python↔TypeScript 共享快照 100% 一致性验证。
- [x] **消融实验**（`mns_py/benchmark_address_m4.py`，3 种子 × 严格未见城市/道路留出集）：4 步 CoT 将整体指标从 M3 直接标注的 `91.17% Macro-F1 / 65.28% Full-EM` 跃升至 **`99.08 ± 0.12% Macro-F1 / 94.44 ± 0.34% Full-EM`**（单条 CPU 延迟 `3.00 ms`，平均 `1.44` 次专家调用）；在缺省省市（`+16.67pp`，省市补全率 `83.33%`）、香港屋邨（`+100.00pp`）、澳门堂区（`+66.67pp`）、无逗号混杂英文（`+63.89pp`）与香港双语混写（`+83.33pp`）上均取得显著增益。

### 阶段 M5：跨语种受控知识迁移、CoT 蒸馏与持续防遗忘闭环（已完成）
- [x] **简 ↔ 繁受控迁移**（`mns_py/address_lifecycle.py` & `src/mns/addressLifecycle.ts`）：构建 `AddressTransferGuard`（7 项不可变 `KnowledgePacket` 验签/BIOES 合法性校验 + Copy-on-Write 副本训练 + LwF 功能 Replay + WiSE-FT 权重巩固 + 逐槽位截断防退化门控）。3 种子实验验证：`Replay ON` 下繁体学生 `zh_hans` Macro-F1 `23.77% → 79.38%`（`+55.61 pp`）且 `zh_hant` 平均遗忘仅 `3.79 pp`；`Replay OFF` 100% 触发回滚；4 类投毒包（校验和篡改 / 非法 BIOES / 标签翻转 / 槽位截断）**100% 拦截或副本丢弃回滚，活体参数漂移 `0.00e+00`**。
- [x] **CoT 轨迹蒸馏**（`emit_cot_sequence_knowledge_packet`）：将 4 步教师链纠错后的结构化轨迹蒸馏至轻量边缘学生（`hidden=40`，单次前向无字典依赖），3 种子未见城市冷启动留出集上将 `Full-EM` 从 `35.71%`（冷启动基线）与 `59.13%`（1 步 M3 草稿蒸馏）提升至 **`82.54%`**（`Macro-F1 95.61%`，单条边缘延迟 **`1.84 ms`**）。
- [x] **步级回溯联动 EMA 剪枝**（`AddressCotEmaOrchestrator`）：将 Step 3 回溯与层级冲突失败实时反馈至协调器 EMA 边权，3 种子下 **100%** 自动剪除故障灰度候选边，探测期回溯率 `18.8%` → 稳态期 **`0.0%`**，平均调用 `2.21 → 1.27`，稳态 Macro-F1 **`98.24%`**。

### 阶段 M6：MNS 1.0 工程化验收、安全验签与交互实验台（已完成）
- [x] **发送者非对称数字签名与验签**（`mns_py/ed25519_auth.py` & `src/mns/ed25519Auth.ts`）：零外部依赖纯同步 **RFC 8032 Ed25519**（通过 RFC 8032 Section 7.1 官方测试向量），清晰区分 SHA-256 内容完整性与 Ed25519 发送者身份认证，在 `AddressTransferGuard` 与 Bundle 恢复时强制拦截未签名（`UNSIGNED_PACKET`）、未授权/冒充公钥（`UNTRUSTED_SENDER`）与伪造签名（`INVALID_SIGNATURE`）。
- [x] **版本化持久化、增量热更新与秒级恢复**（`mns_py/address_bundle.py` & `src/mns/addressBundle.ts`）：将 4 个专长专家快照、校准状态、行政区划字典 SHA-256、EMA 拓扑与受信公钥打包为带 Ed25519 签名的 `mns.address_bundle.v1`（预导出 [public/assets/mns_address_bundle_v1.json](public/assets/mns_address_bundle_v1.json)），支持秒级恢复（`~111 ms`）、1 权重篡改即拦截与单专家原子热更新（`v1.0.0 → v1.1.0`）。
- [x] **Python HTTP/JSON 批量解析服务 + 浏览器实时交互页**：
  - Python 标准库多线程服务 [mns_py/address_server.py](mns_py/address_server.py) 提供 `GET /health`、`GET /bundle/status`、`POST /parse`、`POST /parse_batch` 与 `POST /hot_update`；
  - 浏览器实验台新增「地址解析」标签页（[src/components/AddressParserView.tsx](src/components/AddressParserView.tsx)），自动加载并 Ed25519 验签 Python 导出快照，支持单条/批量解析、10 槽位无损彩色高亮切分、选中专家、4 步 CoT 草稿/回溯轨迹与香港双语对照展示。
- [x] **跨实现一致性**：Python 训练导出并 Ed25519 签署的生产 Bundle 在 TypeScript/浏览器端计算出的 `bundleChecksum`、`gazetteerChecksum`、Ed25519 验签与 6 组简/繁/英/混写/错别字/缺省省市 4 步 CoT 预测结果 **100% 一致**。

---

## 三、最终验收指标门槛

| 验收维度 | 目标门槛 | 当前实测达成（M0–M6） |
| :--- | :---: | :---: |
| 简 / 繁 / 英标准独立留出集字段级 Macro-F1 | `≥ 95.0%` | **`99.08 ± 0.12%`** ✅ |
| 简 / 繁 / 英整条地址完全匹配率（Full-Address EM） | `≥ 88.0%` | **`94.44 ± 0.34%`** ✅ |
| 跨境混写 / 含噪地址留出集字段级 Macro-F1 | `≥ 90.0%` | **`94.44%` EM / `>96%` F1** ✅ |
| 单条地址纯 CPU 端到端解析延迟 | `< 5 ms` | **Python `3.00 ms` / TS `0.77 ms`** ✅ |
| 投毒/异常标注包自动拦截或回滚率 | `100%` | **`100%`（活体漂移 `0.00e+00`）** ✅ |
| 持续学习旧区域防遗忘保护（LwF Replay + WiSE-FT） | 受控防遗忘 / 越界回滚 | **均值 `3.79 pp`（越界 100% 零漂移回滚；单种子最低 `-5.62 pp` 正反向迁移）** ✅ |
| Python ↔ TypeScript 共享快照前向预测与 Ed25519 验签一致率 | `100%` | **`100%`（含 RFC 8032 Ed25519 跨端验签）** ✅ |

---

## 四、MNS 2.0 扩展实施计划：阶段 M7（13 槽位端到端契约 + 联系人/虚拟号/700号/95013 + 全字段脱敏 + 持久化数据集）

> **立项确认（2026-12-06）**：项目尚未上线，采用**方案 B（破坏式升级至 13 槽位端到端神经契约 `mns.address_bioes.v2` 并全量重训）**；输出复用既有 `spans` / `fields` / `standardizedFields`，**不新增顶层结构**；训练数据持久化落盘以支持未来细拆楼层/楼栋/门牌号一键重投影重训。

### 1. 统一 13 槽位契约（`mns.address_bioes.v2`，53 BIOES 标签）
- 原 10 槽位：`COUNTRY`, `ADMIN1`, `ADMIN2`, `ADMIN3`, `TOWN`, `ROAD`, `HOUSE_NO`, `UNIT`, `POSTCODE`, `POI_NOISE`
- 新增 3 槽位：
  - **`RECIPIENT`**：收件人姓名 / 称谓（中文 2–4 字、复姓、`张先生/李女士/陈总`、`王明收/转交`、英文名 `Attn: John Smith`，以及脱敏姓名 `张*` / `张*明` / `*小明` / `陈**` / `J*** S****`）
  - **`MOBILE`**：
    - 大陆常规手机号：`1[3-9]\d{9}`（含 `+86` / `-` / 空格分隔及脱敏 `138****5678`）
    - **中国电商平台虚拟小号（11 位 + 分机）**：`13812345678-1234`、`13812345678转1234`、`13812345678#1234`、`13812345678,1234`、`13812345678 分机1234` 及脱敏 `138****5678-1234`（统一归入 `MOBILE`，规范化为 `主号-分机`）
    - **工信部 700 隐私保护专号**：15 位连写 `700123456789012`、分段/带分机 `700-12345678-4521` / `70012345678转4521` 及脱敏 `700****5678-4521`（严格防误杀 `700号`/`700室`/`700弄`）
    - **95013 隐私中转号**：`95013xxxxxxxx` / `95013-xxxx-xxxx` / `95013xxxx-xxxx` 及脱敏 `95013****1234`（统一归入 `MOBILE`，防误杀 `95013号`）
    - 台湾 `09xx-xxx-xxx`、香港 `+852 [5689]xxx xxxx`、澳门 `+853 6xxx xxxx`、明确海外移动号段（如英国 `+44 7xxx`、澳洲 `+61 4xx`）及对应脱敏形态
  - **`LANDLINE`**：
    - 大陆区号固话 `0\d{2,3}-?\d{7,8}`（含分机 `转801` / `-801` / `ext.801` 及脱敏 `0755-8666****` / `0755-****1234转801`）
    - `400` / `800` 企业热线（含脱敏 `400-***-8888`）
    - 台湾 `0[2-8]-?\d{7,8}`、香港 `[23]xxx xxxx`、澳门 `28xx xxxx`（含分机与脱敏）
    - **英文海外默认归类**：美国/加拿大等无法单凭号段区分移动与固话的海外号码（如 `(415) 555-0192`、`+1-212-555-0188`、`(415) ***-0192`）默认统一归入 `LANDLINE`
- **详细地址脱敏同步覆盖**：`TOWN` / `ROAD` / `HOUSE_NO` / `UNIT` 支持 `*` / `＊` 脱敏（如 `***路29号`、`高新南一道**号`、`3栋***室`、`Suite ***, *** Fifth Ave.`）。

### 2. 持久化可演进训练数据集（`data/address_dataset/`）
- 落盘结构：`train.jsonl`、`calibration.jsonl`、`holdout.jsonl`、`custom_train.jsonl`（人工增量坏例，重训自动合入）、`manifest.json`（版本 `mns.address_dataset.v2`、零泄漏审计与各文件 SHA-256）。
- 每条记录除保存 13 槽位 `spans` 外，保留细粒度 `subParts`（`building` / `unitNo` / `floor` / `room` / `mobileType` / `mobileExt` / `landlineExt` / `maskedFields`），便于后续拆出 `FLOOR` / `BUILDING` / `ROOM` 或单拆 `VIRTUAL_PHONE` 时一键重投影重训，零重复人工标注。

### 3. M7 子阶段拆分（M7.1 → M7.6，Python & TypeScript 双端同步，已完成）
- [x] **M7.1｜13 槽位契约、脱敏分词器与 112 维特征**
  - `mns_py/address_schema.py` & `src/mns/addressSchema.ts` 升级至 `mns.address_bioes.v2`（13 槽位 / 53 BIOES 标签），`tokenize_address` 新增 `kind="mask"`（连续 `*`/`＊` 保留 1:1 偏移）。
  - `mns_py/address_tagger.py` & `src/mns/addressTagger.ts` 特征升至 112 维，拆分 `KW_RECIPIENT` / `KW_PHONE` / `KW_NOISE`，新增脱敏、姓氏称谓、11 位手机+分机、`700` 专号、`95013`、`400/800`、区号固话特征位。
- [x] **M7.2｜构建并落盘 v2 数据集（含虚拟号/700号/95013/全字段脱敏/难负样本）**
  - 扩充 `data/address_gazetteer.json`（零泄漏姓名池 + 电话模板）；升级 `mns_py/address_dataset.py` & `src/mns/addressDataset.ts`，落盘 `data/address_dataset/*.jsonl`（`train=910` / `calibration=168` / `holdout=224` + `custom_train.jsonl`）与 `manifest.json`，纳入 `700号/400号/林和街道/高州市/邮编` 等难负样本。
- [x] **M7.3｜升级 M4 4 步 CoT 推理链**
  - Step 1 移除将联系人/电话粗暴剥入 `POI_NOISE` 的旧逻辑，仅剥离纯备注，联系人与号码全量进入神经标注；
  - Step 3 保留省市区/县级市/街道后园区纠错，新增号码边界护栏（防虚拟号/固话分机被截断，防 `700号/700室/95013号/ZIP+4/邮编` 误判电话，防含姓氏地名误判姓名）；
  - Step 4 规范化 13 槽位 `standardizedFields`（统一分机连接符为 `-`、去多余空格、原样保留脱敏 `*`）。
- [x] **M7.4｜基于落盘数据集全量重训并签发 Bundle v2**
  - 升级 `mns_py/address_bundle.py` & `src/mns/addressBundle.ts`（`mns.address_bundle.v2`），全量重训 4 专家、独立校准并 Ed25519 签发 `public/assets/mns_address_bundle_v2.json`（恢复 `166 ms`）。
- [x] **M7.5｜更新 HTTP 服务、浏览器实验台与 README**
  - `mns_py/address_server.py` 支持 `--dataset-dir` 从落盘 JSONL 重训导出；`src/components/AddressParserView.tsx` 补齐 `RECIPIENT`/`MOBILE`/`LANDLINE` 高亮配色与虚拟号/700号/95013/脱敏示例；同步更新 `README.md`。
- [x] **M7.6｜全量回归与 M7 专项双端一致性验收**
  - 适配 M0–M6 测试集至 `v2`，新增 `mns_py/test_address_m7_contact_v2.py` 与 TS 第 29 项测试，**Python 51/51 + TypeScript 29/29 + `tsc --noEmit` 0 错误 + `vite build` 442 ms** 全部通过。

---

## 五、迈向商用级精度的训练数据与演进策略（参考）

1. **四类数据来源与配比**：
   - **权威五级区划 + 路网/POI 词典底座**（国家统计局省市区县镇街村五级库 + 邮编库 + OpenStreetMap / 港澳台官方路街名录 + OpenAddresses 英文库），同时用于 Step 3 校验与神经词典匹配特征（Lexicon Match Features）；
   - **合规公开标注地址集**（如 CCKS 中文地址要素解析等，使用前核对商用许可）消除纯合成分布偏差；
   - **高保真可控合成与难负样本**（缺省省市、简称、县级市、园区、虚拟号/700/95013、全字段脱敏、含姓氏地名、类电话门牌/邮编）；
   - **线上难例回流闭环（Active Learning）**：自动收集低置信度/触发 Step 3 回溯/人工改单样本 → 脱敏 → 预标复核 → 追加至 `data/address_dataset/custom_train.jsonl` → 通过 MNS Copy-on-Write + Replay 门禁增量微调与热更新。
2. **数据量级经验门槛**：可用级（每语种 `5k–10k`）→ 商用稳定级（每语种 `30k–80k` + 5k 零泄漏黄金集 + 全量五级区划词典特征）→ 头部物流级（`100k+` 脱敏真实面单 + 周级难例回流）。
3. **模型容量平滑升级**：万级以上数据时，可在 MNS 多专家框架内将单专家骨干升级为「词典 Trie 匹配特征 + BiGRU/Dilated-CNN + CRF」或「TinyBERT/MacBERT-mini + CRF 教师 → M5 CoT 轨迹蒸馏至轻量 CPU 学生」，兼得商用精度与毫秒级 CPU 推理。

> 完整的商业化落地路线（P0–P2 安全合规、高并发工程化、全量区划与待修真实表单清单）已独立保存至 [COMMERCIAL_ROADMAP.md](COMMERCIAL_ROADMAP.md)。
