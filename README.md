# MNS：多神经网络协作系统

MNS 是一个 CPU 优先的多专家神经网络协作系统（已升级至 **MNS 2.0 / 13 槽位端到端地址契约**），包含 **React/Vite 浏览器实验台** 与 **Python 训练/推理及 HTTP 服务** 双端实现。项目覆盖两类核心能力：

1. **多专家受控知识迁移与思维链基础引擎（MNS 0.4–0.6）**：独立专家模型、防篡改 `KnowledgePacket`、Replay 防遗忘、Copy-on-Write 事务式原子提交与回滚、多跳溯源与 EMA 动态剪枝、共享契约稀疏联合推理、多步 CoT 推理与轨迹蒸馏。
2. **简 / 繁 / 英 / 混写多语地址与联系人识别闭环（M0–M7 / MNS 2.0）**：4 语参数隔离专长专家（`zh_hans` / `zh_hant` / `en` / `mixed`）、**13 槽位（含 `RECIPIENT` / `MOBILE` / `LANDLINE`）** 53 类 BIOES + Viterbi 合法解码、**全字段 `*` 脱敏支持**（姓名/手机/固话/详细地址）、**中国电商虚拟号（11位+分机）/ 工信部 700 隐私专号 / 95013 隐私中转号 / 400&800 热线 / 固话分机 / 英文海外号默认 `LANDLINE`**、持久化可演进 JSONL 数据集（`data/address_dataset/`）、4 步结构化思维链、RFC 8032 Ed25519 非对称数字签名、版本化签名快照秒级恢复与单专家原子热更新。

---

## 功能概览

- **独立专家与参数隔离**：各专家独立持有权重参数，协调器负责稀疏路由、任务编排与通信图 EMA 边权维护。
- **不可变知识包与双向防线**：`KnowledgePacket` 支持 SHA-256 规范摘要（内容完整性）与 RFC 8032 Ed25519 非对称签名（发送者身份认证）；接收端按 Copy-on-Write 副本训练 + 门禁验证，未达标自动零漂移回滚。
- **稀疏多专家联合推理**：基于独立校准集自动选择门控温度，支持 `fixed_weight`、`soft_gating`、`top1_gating`、`top2_gating` 策略，常规单语地址仅激活 1 个专家。
- **4 步结构化地址思维链（CoT）**：
  1. `step_1_normalize_denoise`：全角转半角（含 `＊→*`）、错别字 1:1 规范化、英文全大写/全小写恢复、多行电商键值对表单键 1:1 等长掩码与槽位提示（`收件人：` / `手机号码：` / `所在地区：` / `详细地址：` 等）、纯快递备注剥离；
  2. `step_2_draft_tagging`：112 维特征（含 `mask` 脱敏词元、市场/棚档词元、非行政“市”防误杀与虚拟号/700/95013/固话/姓氏特征）+ 多专家稀疏神经序列标注 + Viterbi 100% 合法 53 类 BIOES 解码；
  3. `step_3_verify_repair_backtrack`：行政区划与 8 国邮编校验、**GB/T 2260 `adcode` 解析与同名区县多信号消歧（省市/邮编前缀/固话区号/诚实歧义候选）**、直筒子市（中山/东莞/儋州/嘉峪关）`ADMIN2→TOWN` 纠偏、县级市与市场/开发区合并校正、伪非数字 `POSTCODE` 回收与号码防误杀护栏、故障主专家自动步级回溯；
  4. `step_4_standardize_output`：13 槽位标准化 JSON（含多候选优先级择优、统一 `-` 分机连接、保留 `*` 脱敏信息、缺省省市补全、GB/T 2260 `adcode`、香港中英双语路名映射）与完整推理轨迹输出。
- **浏览器实验台 + HTTP/JSON 批量服务**：支持浏览器「地址解析」页本地秒级加载 Python 导出的 Ed25519 签名快照（Python ↔ TypeScript 预测 100% 一致），也支持独立部署 Python HTTP/JSON 服务。

---

## 工作原理

> **交互式工作原理图（纯静态零外部依赖，支持 5 种运行路径流向模拟、数据流透明窗与点击模块查看输入/输出）**：
> - 本地直接双击打开：[public/mns_working_principle.html](public/mns_working_principle.html)
> - 启动 `npm run dev` 后浏览器访问：`http://localhost:3000/mns_working_principle.html`
> - 静态矢量全景图（GitHub 可直接预览）：[public/assets/mns_working_principle.svg](public/assets/mns_working_principle.svg)

![MNS 2.0 多神经网络协作系统工作原理图](public/assets/mns_working_principle.svg)

- **多专家的核心定位（Step 2）**：4 个参数隔离的轻量 CPU MLP 专家（`expert_zh_hans` / `expert_zh_hant` / `expert_en` / `expert_mixed`）担任逐词元序列标注主力。单语输入仅稀疏唤醒 1 个对口专家（Top-1，防跨语互扰且 CPU 延迟仅 `~1–3 ms`）；混写输入唤醒 2 个专家（Top-2）按中/英文 Token 逐字加权融合概率；业务新增句式支持单专家副本增量热更新，故障主专家由 Step 3 自动步级回溯并联动 EMA 剪枝。
- **输入与输出**：原始文本去纯备注后切为 `N` 个 Token（含连续 `*` 脱敏块）→ 提取 `N × 112` 维特征送入激活专家 → 输出 `N × 53` 类 BIOES 概率矩阵经 Viterbi 解码为 13 槽位初稿 → 经 Step 3 行政区划/邮编校验与 700/虚拟号/姓名护栏后，在 Step 4 输出标准化 13 槽位 JSON 与 4 步可审计推理轨迹。

---

## 项目结构

```text
src/                                  React/Vite 浏览器实验台与 TypeScript MNS 引擎
src/mns/                              MLP、多专家推理、CoT、地址标注/字典/生命周期/Ed25519 与测试
src/components/                       拓扑、数据、遥测、溯源、自动化测试与「地址解析」交互视图
mns_py/                               Python MNS 引擎、地址 M0–M7、HTTP 服务与 pytest 套件
data/address_gazetteer.json           简/繁/英行政区划、邮编、双语路名与联系人共享字典（Py/TS 单一事实源）
data/cn_adcode_registry.json          中国 GB/T 2260 行政区划 adcode、邮编前缀、固话区号与同名区县消歧表（Py/TS 共享）
data/address_dataset/                 持久化落盘的 v2 13 槽位训练集（train/calibration/holdout/custom_train.jsonl + manifest.json）
public/mns_working_principle.html     MNS 2.0 交互式工作原理图（纯静态零依赖，可本地直开或随 Vite 访问）
public/assets/mns_working_principle.svg  MNS 2.0 工作原理静态矢量图（用于 README 直接渲染）
public/assets/mns_address_bundle_v2.json  预导出并经 Ed25519 签名的 MNS 2.0 13 槽位生产模型包
ROADMAP_ADDRESS_MNS.md                简/繁/英地址识别 M0–M7 总实施计划与商用演进方案
MNS_CoT_思维链实验报告.md              结构化思维链（Phase 1–3）实验报告
MNS_0.5_实验结果与阶段总结.md          MNS 0.5 联合推理阶段总结
MNS_0.4_实验结果与阶段总结.md          MNS 0.4 知识迁移阶段总结
```

---

## 项目启动

### 1. 环境准备

- **前端实验台**：Node.js 18+ 与 npm
- **Python 引擎与地址服务**：Python 3.10+（推荐虚拟环境）

```bash
# 1) 安装前端依赖
npm install

# 2) 创建并激活 Python 虚拟环境
python -m venv .venv
```

Windows PowerShell 激活与安装依赖：

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Linux / macOS 激活与安装依赖：

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. 启动方式 A：浏览器实验台（含「地址解析」交互页）

```bash
npm run dev
```

启动后在浏览器访问 `http://localhost:3000`：
- 切换到顶部 **「地址解析」** 标签页，页面会自动加载并验签 `public/assets/mns_address_bundle_v2.json`，可直接输入含收件人、虚拟号/700号/95013、固话分机或脱敏星号的简/繁/英/混写地址，查看 13 槽位高亮切分、标准化 JSON、层级补全及 4 步 CoT 推理轨迹；
- 其他标签页可交互运行 MNS 0.4–0.6 训练、知识迁移、动态拓扑与自动化测试。

### 3. 启动方式 B：Python 地址识别 HTTP/JSON 服务

```powershell
# Windows PowerShell（默认监听 http://127.0.0.1:8765）
.venv\Scripts\python.exe -m mns_py.address_server --port 8765
```

```bash
# Linux / macOS
python -m mns_py.address_server --port 8765
```

常用启动参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--host` | `127.0.0.1` | 绑定监听地址（局域网访问可设为 `0.0.0.0`） |
| `--port` | `8765` | HTTP 监听端口 |
| `--bundle` | `public/assets/mns_address_bundle_v2.json` | 启动加载的 Ed25519 签名 Bundle 路径；文件不存在时自动训练并导出 |
| `--dataset-dir` | `data/address_dataset` | 持久化 JSONL 训练数据集目录（`--export-only` 时自动合并 `custom_train.jsonl`） |
| `--export-only` | `false` | 仅基于 `--dataset-dir` 重新训练、校准并导出签名 Bundle v2 后退出，不启动 HTTP 服务 |

正常启动输出示例：

```text
[MNS 2.0] Loaded signed bundle v2.0.0 in 166.0ms (checksum=eb0113899a20...)
[MNS 2.0] Address HTTP/JSON Service listening on http://127.0.0.1:8765
```

### 4. 运行其他实验与基准脚本

```bash
# 二维回归 MNS 0.4 流水线（支持 multiply / quadratic_mix / sin_cos_wave）
python -m mns_py.train_and_eval --task multiply

# MNS 0.5 多任务 × 多种子联合推理基准
python -m mns_py.benchmark_mns05

# 结构化思维链（CoT Phase 1–3）消融基准
python -m mns_py.benchmark_cot
python -m mns_py.benchmark_cot_phase3

# 地址识别 M3（稀疏路由）/ M4（4步CoT消融）/ M5（迁移+蒸馏+EMA剪枝）基准
python -m mns_py.benchmark_address_m3
python -m mns_py.benchmark_address_m4
python -m mns_py.benchmark_address_m5
```

---

## 地址服务接口说明与测试方法

服务默认运行在 `http://127.0.0.1:8765`，全部接口返回 UTF-8 编码 JSON，并已开启 CORS。

### 接口一览

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/health` | 健康检查、Bundle 版本/校验和、Ed25519 验签状态、恢复耗时与运行时长 |
| `GET` | `/bundle/status` | 查看 4 个专家版本与参数量、EMA 边权状态、受信任发送者公钥列表 |
| `POST` | `/parse` | 单条地址 4 步 CoT 解析（支持可选字段 `strategy`） |
| `POST` | `/parse_batch` | 批量地址解析，返回总耗时、平均单条耗时及逐条结果数组 |
| `POST` | `/hot_update` | 单专家原子热更新（替换快照、递增版本号、重签 Ed25519 并持久化） |

`strategy` 可选值：`top2_gating`（默认，推荐）、`top1_gating`、`soft_gating`、`fixed_weight`。

### 1. 健康检查与状态查询

Windows PowerShell：

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8765/health" -Method Get | ConvertTo-Json -Depth 6
Invoke-RestMethod -Uri "http://127.0.0.1:8765/bundle/status" -Method Get | ConvertTo-Json -Depth 6
```

curl（Linux / macOS / Git Bash）：

```bash
curl -s http://127.0.0.1:8765/health
curl -s http://127.0.0.1:8765/bundle/status
```

### 2. 单条地址解析（`POST /parse`）

Windows PowerShell（建议显式按 UTF-8 编码发送中文，避免控制台代码页乱码）：

```powershell
$body = [System.Text.Encoding]::UTF8.GetBytes(
  (@{ text = "张*明 138****5678 广东省茂名市高州市金山街道金山开发区金辉路29号"; strategy = "top2_gating" } | ConvertTo-Json -Compress)
)
Invoke-RestMethod -Uri "http://127.0.0.1:8765/parse" `
  -Method Post `
  -ContentType "application/json; charset=utf-8" `
  -Body $body | ConvertTo-Json -Depth 8
```

curl：

```bash
curl -s -X POST http://127.0.0.1:8765/parse \
  -H "Content-Type: application/json; charset=utf-8" \
  -d '{"text":"张*明 138****5678 广东省茂名市高州市金山街道金山开发区金辉路29号","strategy":"top2_gating"}'
```

Python 一行测试：

```powershell
.venv\Scripts\python.exe -c "import json, urllib.request; req = urllib.request.Request('http://127.0.0.1:8765/parse', data=json.dumps({'text':'张*明 138****5678 广东省茂名市高州市金山街道金山开发区金辉路29号'}, ensure_ascii=False).encode('utf-8'), headers={'Content-Type':'application/json; charset=utf-8'}); print(json.dumps(json.loads(urllib.request.urlopen(req).read().decode('utf-8')), ensure_ascii=False, indent=2))"
```

典型返回示例（13 槽位统一输出，无额外顶层字段，节选关键内容）：

```json
{
  "rawText": "张*明 138****5678 广东省茂名市高州市金山街道金山开发区金辉路29号",
  "scriptProfile": { "dominant": "zh_hans" },
  "spans": [
    { "slot": "RECIPIENT", "start": 0, "end": 3, "text": "张*明" },
    { "slot": "MOBILE", "start": 4, "end": 15, "text": "138****5678" },
    { "slot": "ADMIN1", "start": 16, "end": 19, "text": "广东省" },
    { "slot": "ADMIN2", "start": 19, "end": 22, "text": "茂名市" },
    { "slot": "ADMIN3", "start": 22, "end": 25, "text": "高州市" },
    { "slot": "TOWN", "start": 25, "end": 29, "text": "金山街道" },
    { "slot": "POI_NOISE", "start": 29, "end": 34, "text": "金山开发区" },
    { "slot": "ROAD", "start": 34, "end": 37, "text": "金辉路" },
    { "slot": "HOUSE_NO", "start": 37, "end": 40, "text": "29号" }
  ],
  "standardizedFields": {
    "ADMIN1": "广东省",
    "ADMIN2": "茂名市",
    "ADMIN3": "高州市",
    "TOWN": "金山街道",
    "ROAD": "金辉路",
    "HOUSE_NO": "29号",
    "POI_NOISE": "金山开发区",
    "RECIPIENT": "张*明",
    "MOBILE": "138****5678"
  },
  "hierarchyVerification": { "valid": true, "conflicts": [], "inferredMissing": {} },
  "trace": { "backtrackCount": 0, "totalExpertCalls": 1, "totalLatencyMs": 2.9 }
}
```

### 3. 批量解析（`POST /parse_batch`，覆盖虚拟号 / 700 / 95013 / 固话分机 / 脱敏 / 繁英混写）

Windows PowerShell：

```powershell
$batch = @{
  strategy = "top2_gating"
  texts = @(
    "收件人:陈小明 手机:13987654321转8821 固话:0755-86661234转801 地址:广东省深圳市南山区粤海街道高新南一道**号3栋***室",
    "李女士 700-12345678-4521 浙江省杭州市西湖区文新街道文三西路700号",
    "周杰 95013-8888-1234 四川省成都市武侯区玉林街道天府大道400号",
    "香港新界荃灣區青山公路68號嘉湖山莊翠湖居3座11樓E室 林先生收 +852 9*** 5678",
    "Attn: John S***, Suite ***, 350 Fifth Ave., New York, NY 10016-2401, USA Tel: (415) ***-0192"
  )
}
$body = [System.Text.Encoding]::UTF8.GetBytes(($batch | ConvertTo-Json -Compress))
Invoke-RestMethod -Uri "http://127.0.0.1:8765/parse_batch" `
  -Method Post `
  -ContentType "application/json; charset=utf-8" `
  -Body $body | ConvertTo-Json -Depth 6
```

---

## 遇到不能识别或识别错误的地址：如何通过训练数据解决

当真实业务中出现新区域、新句式或切分错误的地址时，建议先看 `/parse` 返回的 `spans`、`hierarchyVerification` 与 `trace.steps` 做 3 秒定位，再按场景选择最合适的修复路径：

| 问题现象 | 根因类型 | 推荐解决路径 |
|---|---|---|
| 缺少省市自动补全、邮编被判非法、双语路名未映射 | 字典未覆盖该地名/邮编/路名 | **路径 1**：扩充 `data/address_gazetteer.json`（无需重训或随下次重训生效） |
| 局部词形正常，但全局层级歧义（如连续双“市”县级市、街道后新园区后缀、特殊噪声格式） | 需要跨全句位置上下文消歧 | **路径 2**：在 M4 Step 1/3/4（`mns_py/address_cot.py` 与 `src/mns/addressCot.ts`）补充通用结构规则 |
| 新型地址句式、行业特殊格式（如农村组队、海外特殊门牌、非标准楼栋单元）在 Step 2 初稿即大面积切错 | 神经网络未见过该分布 | **路径 3（训练数据修复）**：标注坏例样本 → Replay 混合增量微调（或全量重训）→ 热更新/重签 Bundle |

下面重点说明 **路径 3：如何准备训练数据、增量微调/全量重训并上线验证**。

### 第一步：按 13 槽位统一 Schema 标注坏例样本

MNS 2.0 地址契约（`mns.address_bioes.v2`）统一支持以下 **13 个槽位**（字符偏移采用左闭右开 `[start, end)`，支持 `*` 脱敏）：

| 槽位 | 含义 | 示例 |
|---|---|---|
| `COUNTRY` | 国家或地区 | `中国`、`臺灣`、`香港`、`USA`、`UK` |
| `ADMIN1` | 省 / 直辖市 / 州 | `广东省`、`NY`、`New South Wales` |
| `ADMIN2` | 地级市 / 地区 | `茂名市`、`深圳市`、`臺北市`、`New York` |
| `ADMIN3` | 区 / 县 / 县级市 / 堂区 | `高州市`、`南山区`、`信義區`、`嘉模堂區` |
| `TOWN` | 街道 / 镇 / 乡 / 里 / 社区 | `金山街道`、`北滘镇`、`西村里` |
| `ROAD` | 道路 / 街 / 大道 / 巷弄 | `金辉路`、`高新南一道`、`***路`、`Fifth Ave.` |
| `HOUSE_NO` | 门牌号 | `29号`、`**号`、`700号`、`128號`、`350` |
| `UNIT` | 楼栋 / 单元 / 楼层 / 室号 / 屋苑 | `3栋502室`、`3栋***室`、`Suite ***`、`Flat 12A` |
| `POSTCODE` | 邮政编码 | `518057`、`10118`、`SW1A 1AA` |
| `POI_NOISE` | 园区 / 工业园 / 地标 / 纯备注 | `金山开发区`、`（放丰巢快递柜）` |
| `RECIPIENT` | 收件人姓名 / 称谓（支持脱敏） | `张三`、`张*明`、`王*先生`、`John S***` |
| `MOBILE` | 手机 / 电商虚拟号+分机 / 700专号 / 95013（支持脱敏） | `138****5678`、`13987654321-8821`、`700123456789012`、`95013-8888-1234` |
| `LANDLINE` | 固话+分机 / 400&800热线 / 英文海外默认（支持脱敏） | `0755-86661234-801`、`400-***-6688`、`(415) ***-0192` |

> **落盘数据与未来扩展**：完整训练/校准/留出集已持久化在 `data/address_dataset/`（`train.jsonl` / `calibration.jsonl` / `holdout.jsonl` / `manifest.json`），每条样本还额外保留了细粒度 `subParts`（楼栋/单元/楼层/室号/手机类型/分机号）。业务新增坏例可直接追加至 `data/address_dataset/custom_train.jsonl`，再运行 `python -m mns_py.address_server --export-only` 即可自动合入重训并重签 `mns_address_bundle_v2.json`。

> **关键标注建议**：
> 1. 同一类新句式建议准备 **20–50 条**多样化标注样本（覆盖不同地名、门牌、长度），并留出 **5–10 条**作为独立验证集（不参与训练），避免只喂 1 条死记硬背。
> 2. 切勿把**与目标语种高频特征直接冲突**的局部标签硬塞给字符窗口 MLP（例如不要把大量 `...市` 强行标成 `ADMIN3` 后直接跨迁给台湾繁体专家，否则会与 `臺北市/高雄市=ADMIN2` 冲突）；这类依赖全局位置上下文的歧义交给 M4 Step 3 规则层处理更稳定。
> 3. 每条标注入库前必须过一次 `spans_to_bioes` 与 `has_illegal_bioes_sequence` 检查，确保 100% 合法 BIOES 且无偏移错位。

### 第二步：方式 A — 增量微调 + Replay 防遗忘 + 线上热更新（推荐，秒级生效）

如果你已经收集到一批新标注的 `AddressExample`（例如简体中文新场景），**不需要从零重训全部 4 个专家**。推荐在对应语种专家的 `clone()` 副本上混合 **旧任务 Replay 样本 + 新样本** 进行小学习率微调，验证新旧集双达标后，直接调用运行中服务的 `POST /hot_update` 原子热更新并自动重签持久化：

```python
# 示例脚本：scratch_finetune_zh_hans.py
import dataclasses
import json
import urllib.request
from pathlib import Path

from mns_py.address_bundle import load_address_bundle
from mns_py.address_dataset import (
    DEFAULT_DATASET_DIR,
    has_illegal_bioes_sequence,
    load_address_dataset_dir,
)
from mns_py.address_schema import (
    AddressExample,
    AddressSpan,
    evaluate_address_predictions,
    spans_to_bioes,
    tokenize_address,
)
from mns_py.address_server import DEFAULT_BUNDLE_PATH


def make_example(text: str, script: str, parts: list[tuple[str, str]]) -> AddressExample:
    """根据顺序 (slot, substring) 自动计算精确偏移，避免手算下标出错。"""
    spans: list[AddressSpan] = []
    cursor = 0
    for slot, sub in parts:
        idx = text.index(sub, cursor)
        spans.append(AddressSpan(slot=slot, start=idx, end=idx + len(sub), text=sub))
        cursor = idx + len(sub)
    toks = tokenize_address(text)
    tags = spans_to_bioes(toks, spans)
    assert not has_illegal_bioes_sequence(tags), f"非法 BIOES 标注: {text}"
    return AddressExample(text=text, script=script, spans=tuple(spans))


# 1. 构造新业务标注样本（示例：农村乡/村/组或园区新句式，实际建议 20~50 条）
new_train_examples = [
    make_example(
        "广东省茂名市高州市金山街道金山开发区金辉路29号",
        "zh_hans",
        [
            ("ADMIN1", "广东省"), ("ADMIN2", "茂名市"), ("ADMIN3", "高州市"),
            ("TOWN", "金山街道"), ("POI_NOISE", "金山开发区"),
            ("ROAD", "金辉路"), ("HOUSE_NO", "29号"),
        ],
    ),
    # ... 追加更多多样化样本 ...
]

# 2. 加载当前生产签名 Bundle，并在副本上微调（不污染原专家）
rt = load_address_bundle(DEFAULT_BUNDLE_PATH, require_signature=True)
target_expert_id = "expert_zh_hans"  # 可选: expert_zh_hans / expert_zh_hant / expert_en / expert_mixed
staging = rt.engine.experts[target_expert_id].clone()

# 3. 从持久化目录加载旧任务 Replay 样本防止灾难性遗忘（新样本适度重复 2~3 倍）
ds = load_address_dataset_dir(DEFAULT_DATASET_DIR, include_custom=True)
replay_examples = [r.example for r in ds.train if r.example.script == "zh_hans"]
old_holdout = [r.example for r in ds.independent_holdout if r.example.script == "zh_hans"]

pre_old = evaluate_address_predictions(
    old_holdout, [staging.parse(e.text, use_viterbi=True).tags for e in old_holdout]
)

mixed_train = replay_examples + new_train_examples * 3
staging.train(
    mixed_train,
    epochs=12,
    batch_size=32,
    learning_rate=0.006,  # 增量微调使用更小学习率保护原有表示
    seed=202604,
)

# 4. 门禁校验：旧集遗忘必须受控（例如 Macro-F1 下降 <= 2pp），新集明显提升
post_old = evaluate_address_predictions(
    old_holdout, [staging.parse(e.text, use_viterbi=True).tags for e in old_holdout]
)
post_new = evaluate_address_predictions(
    new_train_examples, [staging.parse(e.text, use_viterbi=True).tags for e in new_train_examples]
)
print(f"旧集 F1: {pre_old.macro_f1:.4f} -> {post_old.macro_f1:.4f} | 新集 F1: {post_new.macro_f1:.4f}")
assert pre_old.macro_f1 - post_old.macro_f1 <= 0.02, "旧任务遗忘超限，已中止更新！"

# 5. 推送至运行中的 HTTP 服务执行原子热更新（自动升级版本、重签 Ed25519 并写回磁盘）
snap = dataclasses.replace(staging.export_snapshot(), model_version="v2.1.0")
payload = {
    "expertId": target_expert_id,
    "snapshot": {
        "weights": snap.weights,
        "biases": snap.biases,
        "modelVersion": snap.model_version,
        "knownTasks": list(snap.known_tasks),
        "createdAt": snap.created_at,
    },
}
req = urllib.request.Request(
    "http://127.0.0.1:8765/hot_update",
    data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
    headers={"Content-Type": "application/json; charset=utf-8"},
    method="POST",
)
print("热更新结果:", urllib.request.urlopen(req).read().decode("utf-8"))
```

> 若希望引入完整的 **Copy-on-Write + LwF Functional Replay + WiSE-FT 权重融合 + 自动回滚** 门禁，也可以直接调用 `mns_py/address_lifecycle.py` 中的 `AddressTransferGuard.receive_and_learn(...)`（参见 `mns_py/test_address_m5.py`）。

### 第三步：方式 B — 扩充字典与合成语料后全量重训并导出签名 Bundle

如果你要系统性扩展全新省市、国家、行业模板或大量真实语料：

1. **扩充共享字典** `data/address_gazetteer.json`：
   - 新增城市/区县/街道/邮编/路名时，务必严格分配到 `"split": "train"`、`"calibration"` 或 `"holdout"` 之一，保证 **城市-区县、道路、文本三层零泄漏**（否则 `test_address_m2.py` 的零泄漏校验会拦截）。
2. **扩充语料生成或加载逻辑**（如需双端一致，请同步维护 `mns_py/address_dataset.py` 与 `src/mns/addressDataset.ts`）：
   - 可在 `zh_hans` / `zh_hant` / `en` / `mixed` 切分中追加新模板，或直接读取外部人工标注的 JSONL 真实地址集并入对应 `split`。
3. **一键重新训练、独立校准并导出 Ed25519 签名生产包**：

```powershell
.venv\Scripts\python.exe -m mns_py.address_server --export-only
```

4. **全量回归校验**：重跑下方全部 Python 与 TypeScript 测试套件，确认零泄漏、跨实现一致性、旧能力无遗忘后，重启 `address_server` 或刷新浏览器「地址解析」页即可生效。

---

## 检查与测试

```bash
npm test
npm run lint
npm run build
python -m pytest -v mns_py/test_mns.py mns_py/test_cross_impl.py mns_py/test_address_m0_m1.py mns_py/test_address_m2.py mns_py/test_address_m3.py mns_py/test_address_m4.py mns_py/test_address_m5.py mns_py/test_address_m6.py mns_py/test_address_m7_contact_v2.py
```

最近一次本地验证：

| 检查 | 结果 |
| --- | --- |
| TypeScript 自动测试 (`npm test`) | **29/29 通过**（含 M0–M7 13 槽位地址、收件人/虚拟号/700/95013/固话分机/全字段脱敏与 RFC 8032 Ed25519 持久化恢复） |
| Python pytest（`.venv` + NumPy，含跨实现一致性与 M0–M7） | **51/51 通过** |
| Python ↔ TypeScript 跨实现一致性 | 知识包 SHA-256 / `RejectionCode` 100% 一致；112 维特征 × 53 类前向误差 `< 1e-12`；M4 4 步 CoT 与 M6/M7 Ed25519 签名 Bundle v2 100% 一致 |
| TypeScript 类型检查 (`npm run lint`) | 0 错误 |
| Vite 生产构建 (`npm run build`) | 通过（`442 ms`） |
| MNS 0.5 批量基准（3 任务 × 5 种子） | 30 组评测完成，68.4 秒，零校准/留出重叠 |
| 结构化思维链消融（Phase 1–3，5 种子） | 多步推理 +87.5%~+94.3%；轨迹蒸馏 +74.6%；EMA 剪枝后稳态回溯 0.0% |

Python 测试在 NumPy 不可用时会自动缩小样本规模并走纯 Python 路径，耗时较长；安装 `requirements.txt` 中的 NumPy 后使用向量化路径。

---

## 当前边界

- 专家目前在同一进程内运行，接口与不可变对象约束不能替代操作系统级隔离。
- 地址神经序列标注器为轻量级 CPU 字符窗口 MLP（112→64→53，每专家约 1.07 万参数，单条 `~0.8–3 ms`），适合低延迟边缘/CPU 场景；对词典和训练集之外的极罕见非标准格式（如口语化描述、无后缀偏远村组、复杂海外多行地址），仍需按上文「补充训练数据 / 结构规则」持续迭代。
- 当前多专家稀疏路由基于独立校准集的脚本特征与损失温度门控，尚未引入端到端训练的神经门控网络。
- 自动化测试已覆盖 MNS 引擎与双端一致性，尚未引入完整浏览器 E2E 自动化点击测试。

---

## 路线图进度

### MNS 0.5：多专家联合推理（已完成）

1. 固定多专家共享输出契约（`ExpertOutputContract`），在校准前自动校验输入/输出维度、任务标签和数值尺度。
2. 抽离可复用的 `MultiExpertInferenceEngine` 推理 API（Python + TypeScript 双端同步），实现固定权重、输入条件软门控、Top-1 与 Top-2 稀疏路由。
3. 建立 3 任务 × 5 种子 × 双基准模式评测脚本 `mns_py/benchmark_mns05.py`，零校准/留出重叠。

### MNS 0.6：同进程协作可靠性（已完成）

1. 在 Python（`frozen=True` + `tuple`）与 TypeScript（`readonly` + `freezeKnowledgePacket`）中实现不可变知识包。
2. 将 `receive_and_learn` 升级为 **Copy-on-Write 副本训练 + 原子提交**，配合线程锁、重入护栏与重复包幂等拦截。
3. 统一 Python 与 TypeScript 的规范 8 位小数 SHA-256 摘要与 `RejectionCode` 拒绝码，并建立自动化跨实现一致性测试套件。

### MNS 1.0：身份认证、可恢复运行与简/繁/英地址识别闭环（已完成）

1. 实现零外部依赖 RFC 8032 Ed25519 非对称数字签名与 `TrustedKeyRegistry` 发送者验签（Python + TypeScript 双端一致），严格区分 SHA-256 内容完整性与发送者身份认证。
2. 实现专家快照、校准状态、行政区划字典 SHA-256 与 EMA 拓扑的版本化持久化（`mns.address_bundle.v1`）、秒级恢复与单专家原子热更新。
3. 建立严格零泄漏多语地址持续学习与防遗忘基准（M0–M5：LwF Replay + WiSE-FT 权重巩固 + 4 步 CoT 边缘蒸馏 + 回溯联动 EMA 剪枝）。
4. 交付 Python HTTP/JSON 批量解析服务（`mns_py/address_server.py`）与浏览器实验台「地址解析」实时交互页（`src/components/AddressParserView.tsx`），加载签名快照后双端预测 100% 一致。

### MNS 2.0（M7）：13 槽位端到端契约、联系人/虚拟号/700/95013、全字段脱敏与持久化数据集（已完成）

1. 将地址神经契约升级为 `mns.address_bioes.v2`（13 槽位 / 53 BIOES 标签），端到端支持 `RECIPIENT`、`MOBILE`、`LANDLINE`，复用 `spans`/`fields`/`standardizedFields` 输出，不新增顶层对象。
2. `tokenize_address` 新增 `mask` 词元类型、特征扩至 112 维，全面覆盖姓名/手机/固话/详细地址 `*` 脱敏、中国电商 11 位虚拟号+分机、工信部 700 隐私专号、95013 中转号、400/800 热线、大陆/台港澳固话分机及英文海外默认 `LANDLINE`，并内置 `700号`/`400号`/`林和街道`/ZIP+4 防误杀护栏。
3. 将 `train/calibration/holdout` 持久化为 `data/address_dataset/*.jsonl` + `manifest.json`（保留 `subParts` 细粒度部件与 `custom_train.jsonl` 增量入口），全量重训并签发 `public/assets/mns_address_bundle_v2.json`，通过 Python 51/51 + TypeScript 29/29 全量验证。

---

## 相关资料

- [MNS 2.0 交互式工作原理图（HTML）](public/mns_working_principle.html) / [静态全景矢量图（SVG）](public/assets/mns_working_principle.svg)
- [纯 CPU · 超低内存（< 250 MB）商业级识别率重构方案（MNS Sparse-CRF 3.0）](COMMERCIAL_ACCURACY_PLAN.md)
- [商业化落地与后续优化计划（P0–P2 & 真实表单热修清单）](COMMERCIAL_ROADMAP.md)
- [简 / 繁 / 英地址识别与解析总实施计划](ROADMAP_ADDRESS_MNS.md)
- [MNS 结构化思维链（CoT Phase 1–3）实验报告](MNS_CoT_思维链实验报告.md)
- [MNS 0.5 实验结果与阶段总结](MNS_0.5_实验结果与阶段总结.md)
- [MNS 0.4 实验结果与阶段总结](MNS_0.4_实验结果与阶段总结.md)
- [GitHub 仓库](https://github.com/137188467/MNS)
