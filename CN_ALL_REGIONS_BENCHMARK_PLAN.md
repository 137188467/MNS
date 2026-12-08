# MNS 2.0 中国全量行政区划地址识别压测方案与执行手册

**制定日期**：2026-12-08  
**当前基线**：MNS 2.0（已完成 M0–M7 + M7.7 多行电商表单/直筒子市/批发市场棚档热修 + P0.1 GB/T 2260 `adcode` 与同名区县多信号消歧；Python 52/52 + TypeScript 30/30 全绿）  
**文档用途**：作为下次开展**中国全量行政区划（34 省 / 333 地级 / 2,844 县级 / ~4.1 万镇街）**识别能力压测、短板定位与零泄漏迭代的落盘执行手册。

---

## 一、压测目标与当前底座现状

### 1. 当前覆盖基线
- 共享区划编码表：[data/cn_adcode_registry.json](data/cn_adcode_registry.json)（当前收录 34 省级、59 核心地级市含全部 4 个直筒子市、47 个重点及同名区县、3/4 位邮编前缀及固话区号索引）。
- 共享训练字典：[data/address_gazetteer.json](data/address_gazetteer.json)（13 个代表性大陆城市 + 港澳台 + 15 个海外英文城市）。
- 推理速度基线：纯 CPU 单条解析 `~1–2 ms`；预计跑完全国 **2,844 区县 × 3 变体（~8,500 条）约 10–20 秒**，跑完 **4.1 万全量镇街约 1–2 分钟**。

### 2. 全国压测核心目标
1. 摸清当前 MNS 2.0 在**全国 34 省、8 类行政形态、全部未见区县与镇街**上的真实泛化精度（杜绝只在常见一二线城市上的虚高指标）。
2. 自动定位**词典/编码缺口**与**形态特征/模型切分短板**，生成可量化的分省热力榜、分形态对比表与错题归因报告。
3. 固化一份**严格零泄漏的全国黄金留出测试集**，作为后续 P0.1 全量区划扩容与 P1 精度跃迁的发版硬门禁。

---

## 二、第一步：全国权威行政区划数据源准备

建议将外部权威数据源统一放置于 `data/eval/sources/`（不提交大体积原始源表，或按需保留压缩索引）：

| 数据文件 | 来源标准 | 覆盖规模 | 用途 |
|---|---|---|---|
| `pca-code.json` | 民政部 GB/T 2260 / 国家统计局（如 `modood/Administrative-divisions-of-China`） | 34 省 + 333 地级 + ~2,844 县级 | 全量三级区县压测与全量 `adcode` 扩容 |
| `pcas-code.json` | 国家统计局四级行政区划 | ~4.1 万乡镇/街道/苏木 | 四级镇街边界压测与农村乡/镇覆盖 |
| `cn_postcode_areacode.json` | 全国 6 位邮编 + 固话区号表 | 全部地级市及重点区县 | 同名区县消歧压测与 P0.1 字典补全 |

### 必须显式分桶的 8 类中国行政形态

| 桶 ID | 行政形态 | 典型示例 | 常见翻车点 |
|---|---|---|---|
| `B1_PREFECTURE` | 普通地级市 | `江苏省苏州市姑苏区...` | 基准对照组 |
| `B2_MUNICIPALITY` | 4 个直辖市 | `北京市朝阳区...`、`重庆市渝北区...` | `ADMIN1 == ADMIN2` 省市重叠 |
| `B3_DIRECT_TOWN` | 4 个直筒子市（不设区县） | `广东省中山市小榄镇`、`广东省东莞市长安镇`、`海南省儋州市那大镇`、`甘肃省嘉峪关市峪泉镇` | 无 `ADMIN3`，防把镇强拆为 `ADMIN3` |
| `B4_PROV_COUNTY` | 省直辖县级行政单位 | `湖北省仙桃市`、`湖北省潜江市`、`湖北省神农架林区`、`河南省济源市`、`海南省琼海市`、`新疆维吾尔自治区石河子市` | 无 `ADMIN2`，防把省直辖县误标为 `ADMIN2` |
| `B5_MINORITY_SPECIAL` | 自治州 / 盟 / 地区 / 自治县 / 自治旗 / 特区 / 林区 | `延边朝鲜族自治州`、`锡林郭勒盟`、`阿克苏地区`、`克孜勒苏柯尔克孜自治州`、`鄂温克族自治旗`、`六枝特区` | 超长地名与 `盟/州/旗/特区/林区` 后缀切碎 |
| `B6_COUNTY_CITY` | 390+ 县级市 | `广东省茂名市高州市`、`江苏省苏州市昆山市`、`浙江省金华市义乌市` | 连续两个“市”合并或错位 |
| `B7_HOMONYM` | 全国重名区县 / 镇街 | `朝阳区`（北京/长春）、`鼓楼区`（南京/福州/徐州/开封）、`长安区`、`市中区`、`新华区`、`和平区`、`城关区` | 无省市时能否靠邮编/区号消歧，无线索是否诚实报 `ambiguous` |
| `B8_HK_MO_TW` | 港澳台地区 | 香港屋邨/中英混写、澳门堂区、台湾段巷弄 | 繁体 `zh_hant` 与 `mixed` 边界切换 |

---

## 三、第二步：分层压力评测集构造规范

输出文件建议：`data/eval/cn_all_regions_bench.jsonl`

### 1. 六类真实业务变体模板
每个参与评测的区县/镇街按以下 6 类变体生成（保证每条记录具备无损字符偏移金标 `spans` 与 `expectedAdcode`）：

1. **`V1_STANDARD`（标准全称）**：省 + 市 + 区县 + 镇街 + 路名 + 门牌 + 楼栋室（可选邮编）。
2. **`V2_ABBR_OMIT`（简称/缺省省市）**：省简称（`粤/苏/川/新`）、省略省或省略省市（配邮编或固话区号）。
3. **`V3_HOMONYM_DISAMBIG`（同名消歧专项）**：
   - 有邮编线索（应精确命中目标 `adcode`，`disambiguationSource="postcode"`）；
   - 有固话区号线索（应精确命中目标 `adcode`，`disambiguationSource="landline_area_code"`）；
   - 无线索裸区名（应诚实返回 `adcode=null` 且 `disambiguationSource="ambiguous"`）。
4. **`V4_MULTILINE_FORM`（电商多行键值对表单）**：`收件人：\n手机号码：\n所在地区：\n详细地址：` 及变体键名（`联系人/联系电话/省市区/收货地址`）。
5. **`V5_MARKET_RURAL`（批发市场/工业园/农村村组）**：`XX批发市场A棚16号`、`XX农贸市场B区3排8号档`、`XX开发区XX路`、`XX乡XX村3组18号`。
6. **`V6_CONTACT_MASKED_NOISE`（联系人 + 虚拟号/700/95013 + 全字段 `*` 脱敏 + 错别字/备注）**：检验 13 槽位联合鲁棒性。

### 2. 严格零泄漏约束
- 评测集使用的**路名、收件人姓名、批发市场名、门牌号**必须与 `data/address_dataset/train.jsonl` 及 `custom_train.jsonl` 保持零重叠。
- 后续若需扩展全国训练数据，全国 ~2,844 个区县必须按 **70% 训练区县 / 10% 校准区县 / 20% 永久留出黄金评测区县** 划分，黄金留出区县严禁回流至训练集。

### 3. 单条评测 JSONL Schema 示例
```json
{
  "id": "cn_bench_000128",
  "bucket": "B5_MINORITY_SPECIAL",
  "variant": "V1_STANDARD",
  "province": "新疆维吾尔自治区",
  "expectedAdcode": "654002",
  "expectedDisambig": "exact_hierarchy",
  "text": "新疆维吾尔自治区伊犁哈萨克自治州伊宁市解放路18号2栋301室",
  "spans": [
    {"slot": "ADMIN1", "start": 0, "end": 8, "text": "新疆维吾尔自治区"},
    {"slot": "ADMIN2", "start": 8, "end": 16, "text": "伊犁哈萨克自治州"},
    {"slot": "ADMIN3", "start": 16, "end": 19, "text": "伊宁市"},
    {"slot": "ROAD", "start": 19, "end": 22, "text": "解放路"},
    {"slot": "HOUSE_NO", "start": 22, "end": 25, "text": "18号"},
    {"slot": "UNIT", "start": 25, "end": 31, "text": "2栋301室"}
  ]
}
```

---

## 四、第三步：压测脚本与多维报告指标设计

### 1. 计划实现脚本：`mns_py/eval_cn_all_regions.py`
- **加载引擎**：通过 `load_address_bundle(DEFAULT_BUNDLE_PATH, require_signature=True, ...)` 恢复生产签名模型包 `rt.cot`；支持 `--mode direct|http`（本地直调或压测 `address_server.py` 的 `/parse_batch`）。
- **跨端一致性抽检**：支持 `--ts-parity-sample 200`，随机抽取 200 条覆盖全部 8 个分桶的样本经 [crossImplCli.ts](src/mns/crossImplCli.ts) 验证 Python ↔ TypeScript 100% 一致。
- **输出产物**（统一落盘至 `reports/cn_all_regions/<timestamp>/`）：
  - `summary_report.md`：总览指标 + 8 类行政形态分桶表 + 34 省准确率排名（含 Worst-10 榜单）+ 延迟分位（P50/P95/P99）+ 错因分布。
  - `failures.csv` / `failures.jsonl`：每条错例的原始文本、金标、预测结果、`adcode` 对比及自动归因标签。

### 2. 核心评测指标体系
- **序列与槽位质量**：
  - `Overall Span Macro-F1` / `Full-Address EM` / `BIOES Legal Rate`（目标 = 100.0%）
  - 核心区划槽位独立 EM：`ADMIN1_EM`、`ADMIN2_EM`、`ADMIN3_EM`、`TOWN_EM`
  - 联系人与细部槽位 F1：`RECIPIENT`、`MOBILE`、`LANDLINE`、`ROAD`、`HOUSE_NO`、`UNIT`、`POI_NOISE`
- **P0.1 区划编码与消歧质量**：
  - `Exact Adcode Accuracy`（6 位 `adcode` 精确命中率）
  - `Homonym Disambiguation Accuracy`（有线索同名区县消歧准确率）
  - `Ambiguous Honest Abstention Rate`（无线索同名区县诚实拒识率，不瞎猜）
- **系统健康与性能**：
  - Step 3 层级冲突率（`conflict_rate`）、步级回溯率（`backtrack_rate`）
  - 单条延迟 `Avg / P50 / P95 / P99 (ms)` 与吞吐 `QPS`

### 3. 自动错题归因分类（Failure Buckets）

| 归因代码 | 含义 | 对应修复轨道 |
|---|---|---|
| `MISSING_ADCODE_IN_REGISTRY` | 槽位切分完全正确，但 `cn_adcode_registry.json` 未收录该区县 | P0.1 全量 GB/T 2260 数据导入（零重训） |
| `MINORITY_SUFFIX_SPLIT` | `自治州/盟/地区/自治县/自治旗/旗/特区/林区` 被切碎或错标 | 词元特征 `KW_ADMIN2`/`KW_ADMIN3` + Step 3 护栏 + 语料扩充 |
| `PROVINCIAL_COUNTY_MISTAG` | 省直辖县（仙桃/济源/石河子/琼海等）被误标为 `ADMIN2` | Step 3 省直辖县白名单校正 + `cn_adcode_registry` 标记 |
| `TOWN_VILLAGE_BOUNDARY` | 镇/乡/苏木/村/组/屯/嘎查 边界切分错位 | 农村地址形态特征 + 训练语料扩充 |
| `HOMONYM_MISDISAMBIG` | 重名区县消歧错误或无线索时擅自猜错 | 扩充全国邮编前缀与区号索引 + 严控无提示拒识逻辑 |
| `CONTACT_OR_NOISE_LEAK` | 收件人/虚拟号/市场名/表单键泄漏污染区划槽位 | M7.7 规则补强 + 难负样本回流 |

---

## 五、下次执行 Checklist（直接按序勾选推进）

- [x] **Step 1**：准备/下载全国 GB/T 2260 三级/四级区划表（`pca-code.json` / `pcas-code.json`）与邮编/区号表放入 `data/eval/sources/`（已完成：34 省 / 337 市 / 2,974 区县 / 41,352 镇街 + 402 市固话区号 + 2,877 区县邮编）。
- [x] **Step 2**：实现 `mns_py/eval_cn_all_regions.py`（含 8 分桶 × 6 变体零泄漏评测集生成器、70/10/20 区县划分、批量推理评测、200 条 Py↔TS 抽检、Markdown 报告与错题 CSV/JSONL 归因导出）。
- [x] **Step 3**：执行第一轮基线全国压测，输出 `reports/cn_all_regions/baseline_summary.md` 与 `reports/cn_all_regions/baseline_holdout/summary_report.md`，记录改造前的真实分省、分形态与 `adcode` 基线分数。
- [x] **Step 4**：根据错题归因报告，完成：
  - [x] 全量 GB/T 2260（34 省 + 337 市 + 2,974 区县 + 32 省直辖县 + 邮编前缀/固话区号）导入 [data/cn_adcode_registry.json](data/cn_adcode_registry.json)；
  - [x] 补齐民族自治州/盟/旗/特区/林区、省直辖县、农村村组、6 位邮编防误判手机、园区后路名及 100% BIOES 合法性的双端（Python/TS）Step 3 护栏；
  - [x] 按 70/10/20 严格零泄漏划分补充全国训练语料并重训签名 Bundle v2（`public/assets/mns_address_bundle_v2.json`）。
- [x] **Step 5**：在同一份永久留出全国黄金评测集（1,835 条）与全国全量集（9,166 条）上复跑压测，对比基线与优化后指标，全套 Python 52/52 + TypeScript 30/30 + Py↔TS 200/200 100% 通过，锁定为发版回归门禁。

---

## 六、关联文档

- [商业化落地与优化计划（P0–P2）](COMMERCIAL_ROADMAP.md)
- [简 / 繁 / 英地址识别 M0–M7 实施总计划](ROADMAP_ADDRESS_MNS.md)
- [项目说明与快速上手](README.md)
