# MNS 2.0 中国全量行政区划地址识别压测报告

- **评测时间**：`2026-12-07T17:10:56.167268+00:00`
- **模型包版本**：`v2.0.0` (`b7d92b8a580ef00c...`)
- **评测切片**：`holdout`（总样本 **1,835** 条）

## 1. 核心总览指标

| 指标 | 数值 |
|---|---|
| Overall Span Macro-F1 | **90.35%** |
| Full-Address EM | **92.64%** |
| BIOES Legal Rate | **100.00%** |
| Exact Adcode Accuracy (`n=1807`) | **97.40%** |
| Homonym Disambiguation Accuracy (`n=24`) | **91.67%** |
| Ambiguous Honest Abstention Rate (`n=28`) | **100.00%** |
| Step 3 Conflict Rate / Backtrack Rate | `0.05%` / `1.25%` |
| Latency Avg / P50 / P95 / P99 (ms) | `5.573 / 2.664 / 15.688 / 19.371 ms` (`176.5 QPS`) |
| Python ↔ TypeScript 跨端一致率 (`n=100`) | **100.00%** (`100/100`, sig=True) |

## 2. 8 类中国行政形态分桶表现

| 分桶 | 样本数 | Full-EM | Adcode 精确率 | Joint EM+Adcode |
|---|---:|---:|---:|---:|
| `B1_PREFECTURE` | 1218 | 93.43% | 97.95% | 93.43% |
| `B2_MUNICIPALITY` | 42 | 92.86% | 95.24% | 88.10% |
| `B3_DIRECT_TOWN` | 10 | 100.00% | 100.00% | 100.00% |
| `B4_PROV_COUNTY` | 25 | 88.00% | 92.00% | 88.00% |
| `B5_MINORITY_SPECIAL` | 267 | 89.51% | 97.00% | 89.51% |
| `B6_COUNTY_CITY` | 213 | 94.37% | 97.65% | 94.37% |
| `B7_HOMONYM` | 52 | 96.15% | 96.15% | 96.15% |
| `B8_HK_MO_TW` | 8 | 12.50% | 62.50% | 12.50% |

## 3. 6 类真实业务变体表现

| 变体 | 样本数 | Full-EM | Adcode 精确率 | Joint EM+Adcode |
|---|---:|---:|---:|---:|
| `V1_STANDARD` | 595 | 97.82% | 99.50% | 97.82% |
| `V2_ABBR_OMIT` | 291 | 94.16% | 95.19% | 93.47% |
| `V3_HOMONYM_DISAMBIG` | 52 | 96.15% | 96.15% | 96.15% |
| `V4_MULTILINE_FORM` | 314 | 99.36% | 100.00% | 99.36% |
| `V5_MARKET_RURAL` | 290 | 77.93% | 100.00% | 77.93% |
| `V6_CONTACT_MASKED_NOISE` | 293 | 87.37% | 90.44% | 87.37% |

## 4. 13 槽位独立 Precision / Recall / F1 / EM

| 槽位 | Support | Precision | Recall | F1 | Slot EM |
|---|---:|---:|---:|---:|---:|
| `COUNTRY` | 0 | 0.00% | 0.00% | **0.00%** | 0.00% |
| `ADMIN1` | 1615 | 99.69% | 98.45% | **99.07%** | 98.45% |
| `ADMIN2` | 1757 | 97.06% | 97.84% | **97.45%** | 97.61% |
| `ADMIN3` | 1823 | 97.83% | 98.96% | **98.39%** | 97.92% |
| `TOWN` | 1486 | 98.23% | 98.42% | **98.32%** | 97.78% |
| `ROAD` | 1640 | 96.18% | 96.83% | **96.51%** | 96.40% |
| `HOUSE_NO` | 1835 | 99.73% | 99.73% | **99.73%** | 99.67% |
| `UNIT` | 1305 | 99.46% | 99.62% | **99.54%** | 99.46% |
| `POSTCODE` | 460 | 100.00% | 98.48% | **99.23%** | 98.48% |
| `POI_NOISE` | 491 | 94.18% | 89.00% | **91.52%** | 87.17% |
| `RECIPIENT` | 608 | 96.84% | 95.72% | **96.28%** | 95.23% |
| `MOBILE` | 610 | 97.90% | 99.18% | **98.53%** | 99.18% |
| `LANDLINE` | 12 | 100.00% | 100.00% | **100.00%** | 100.00% |

## 5. 自动错题归因分布（Failure Buckets）

| 归因代码 | 错例数 | 占比 |
|---|---:|---:|
| `CONTACT_OR_NOISE_LEAK` | 80 | 58.39% |
| `OTHER_SPAN_MISMATCH` | 28 | 20.44% |
| `TOWN_VILLAGE_BOUNDARY` | 15 | 10.95% |
| `MINORITY_SUFFIX_SPLIT` | 10 | 7.30% |
| `MISSING_ADCODE_IN_REGISTRY` | 2 | 1.46% |
| `HOMONYM_MISDISAMBIG` | 2 | 1.46% |

## 6. 分省准确率排名（Worst-10 短板榜）

| 排名 | 省级行政区 | 样本数 | Full-EM | Adcode 精确率 |
|---:|---|---:|---:|---:|
| 1 | 澳门特别行政区 | 2 | 0.00% | 50.00% |
| 2 | 台湾省 | 3 | 0.00% | 66.67% |
| 3 | 香港特别行政区 | 3 | 33.33% | 66.67% |
| 4 | 上海市 | 3 | 66.67% | 100.00% |
| 5 | 青海省 | 27 | 77.78% | 92.59% |
| 6 | 甘肃省 | 56 | 83.93% | 94.64% |
| 7 | 新疆维吾尔自治区 | 45 | 86.67% | 97.78% |
| 8 | 黑龙江省 | 70 | 88.57% | 95.71% |
| 9 | 重庆市 | 9 | 88.89% | 100.00% |
| 10 | 广西壮族自治区 | 84 | 90.48% | 97.62% |

### 全国 34 省完整表现

| 省级行政区 | 样本数 | Full-EM | Adcode 精确率 |
|---|---:|---:|---:|
| 澳门特别行政区 | 2 | 0.00% | 50.00% |
| 台湾省 | 3 | 0.00% | 66.67% |
| 香港特别行政区 | 3 | 33.33% | 66.67% |
| 上海市 | 3 | 66.67% | 100.00% |
| 青海省 | 27 | 77.78% | 92.59% |
| 甘肃省 | 56 | 83.93% | 94.64% |
| 新疆维吾尔自治区 | 45 | 86.67% | 97.78% |
| 黑龙江省 | 70 | 88.57% | 95.71% |
| 重庆市 | 9 | 88.89% | 100.00% |
| 广西壮族自治区 | 84 | 90.48% | 97.62% |
| 江西省 | 66 | 90.91% | 98.48% |
| 西藏自治区 | 33 | 90.91% | 100.00% |
| 内蒙古自治区 | 89 | 91.01% | 94.38% |
| 宁夏回族自治区 | 12 | 91.67% | 100.00% |
| 湖南省 | 87 | 91.95% | 98.85% |
| 江苏省 | 63 | 92.06% | 96.83% |
| 安徽省 | 65 | 92.31% | 95.38% |
| 天津市 | 15 | 93.33% | 86.67% |
| 河南省 | 120 | 93.33% | 97.50% |
| 山东省 | 75 | 93.33% | 98.67% |
| 海南省 | 31 | 93.55% | 93.55% |
| 湖北省 | 32 | 93.75% | 100.00% |
| 河北省 | 145 | 93.79% | 95.86% |
| 山西省 | 81 | 93.83% | 96.30% |
| 陕西省 | 51 | 94.12% | 98.04% |
| 广东省 | 108 | 94.44% | 99.07% |
| 云南省 | 57 | 94.74% | 100.00% |
| 浙江省 | 48 | 95.83% | 97.92% |
| 贵州省 | 53 | 96.23% | 100.00% |
| 四川省 | 120 | 96.67% | 99.17% |
| 辽宁省 | 66 | 96.97% | 100.00% |
| 北京市 | 17 | 100.00% | 100.00% |
| 吉林省 | 30 | 100.00% | 100.00% |
| 福建省 | 41 | 100.00% | 100.00% |

## 7. 典型错例抽样（每类归因前 3 例）

- **`[MISSING_ADCODE_IN_REGISTRY]` `B2_MUNICIPALITY/V2_ABBR_OMIT`** (`cn_bench_000078`): `天津北辰区星海西街127号 300400`
  - Gold: `[('ADMIN2', '天津'), ('ADMIN3', '北辰区'), ('ROAD', '星海西街'), ('HOUSE_NO', '127号'), ('POSTCODE', '300400')]` | adcode=`120113` (`exact_hierarchy`)
  - Pred: `[('ADMIN2', '天津'), ('ADMIN3', '北辰区'), ('ROAD', '星海西街'), ('HOUSE_NO', '127号'), ('POSTCODE', '300400')]` | adcode=`120100` (`exact_hierarchy`)
- **`[OTHER_SPAN_MISMATCH]` `B2_MUNICIPALITY/V2_ABBR_OMIT`** (`cn_bench_000080`): `天津武清区紫荆南路94号 301700`
  - Gold: `[('ADMIN2', '天津'), ('ADMIN3', '武清区'), ('ROAD', '紫荆南路'), ('HOUSE_NO', '94号'), ('POSTCODE', '301700')]` | adcode=`120114` (`exact_hierarchy`)
  - Pred: `[('RECIPIENT', '天津'), ('ADMIN3', '武清区'), ('ROAD', '紫荆南路'), ('HOUSE_NO', '94号'), ('POSTCODE', '301700')]` | adcode=`120114` (`postcode`)
- **`[MISSING_ADCODE_IN_REGISTRY]` `B2_MUNICIPALITY/V2_ABBR_OMIT`** (`cn_bench_000092`): `天津静海区晨曦南路163号 301600`
  - Gold: `[('ADMIN2', '天津'), ('ADMIN3', '静海区'), ('ROAD', '晨曦南路'), ('HOUSE_NO', '163号'), ('POSTCODE', '301600')]` | adcode=`120118` (`exact_hierarchy`)
  - Pred: `[('ADMIN2', '天津'), ('ADMIN3', '静海区'), ('ROAD', '晨曦南路'), ('HOUSE_NO', '163号'), ('POSTCODE', '301600')]` | adcode=`120100` (`exact_hierarchy`)
- **`[OTHER_SPAN_MISMATCH]` `B1_PREFECTURE/V2_ABBR_OMIT`** (`cn_bench_000119`): `石家庄市栾城区凤鸣大道358号 051430`
  - Gold: `[('ADMIN2', '石家庄市'), ('ADMIN3', '栾城区'), ('ROAD', '凤鸣大道'), ('HOUSE_NO', '358号'), ('POSTCODE', '051430')]` | adcode=`130111` (`exact_hierarchy`)
  - Pred: `[('RECIPIENT', '石家'), ('ADMIN2', '庄市'), ('ADMIN3', '栾城区'), ('ROAD', '凤鸣大道'), ('HOUSE_NO', '358号'), ('POSTCODE', '051430')]` | adcode=`None` (`None`)
- **`[OTHER_SPAN_MISMATCH]` `B1_PREFECTURE/V2_ABBR_OMIT`** (`cn_bench_000135`): `石家庄市高邑县望江中路146号 051330`
  - Gold: `[('ADMIN2', '石家庄市'), ('ADMIN3', '高邑县'), ('ROAD', '望江中路'), ('HOUSE_NO', '146号'), ('POSTCODE', '051330')]` | adcode=`130127` (`exact_hierarchy`)
  - Pred: `[('RECIPIENT', '石家'), ('ADMIN2', '庄市'), ('ADMIN3', '高邑县'), ('ROAD', '江中路'), ('HOUSE_NO', '146号'), ('POSTCODE', '051330')]` | adcode=`None` (`None`)
- **`[CONTACT_OR_NOISE_LEAK]` `B1_PREFECTURE/V6_CONTACT_MASKED_NOISE`** (`cn_bench_000144`): `田*禾 95013-6214-2505 河北省石家庄市无极县里城道镇金桂中街**号3栋***室（请放门卫）`
  - Gold: `[('RECIPIENT', '田*禾'), ('MOBILE', '95013-6214-2505'), ('ADMIN1', '河北省'), ('ADMIN2', '石家庄市'), ('ADMIN3', '无极县'), ('TOWN', '里城道镇'), ('ROAD', '金桂中街'), ('HOUSE_NO', '**号'), ('UNIT', '3栋***室'), ('POI_NOISE', '（请放门卫）')]` | adcode=`130130` (`exact_hierarchy`)
  - Pred: `[('ADMIN2', '田*'), ('MOBILE', '95013-6214-2505'), ('ADMIN1', '河北省'), ('RECIPIENT', '石家'), ('ADMIN3', '庄市'), ('ADMIN3', '无极县'), ('TOWN', '城道'), ('ROAD', '镇金桂中街'), ('HOUSE_NO', '**号'), ('UNIT', '3栋***室'), ('POI_NOISE', '（请放门卫）')]` | adcode=`130000` (`exact_hierarchy`)
- **`[TOWN_VILLAGE_BOUNDARY]` `B1_PREFECTURE/V5_MARKET_RURAL`** (`cn_bench_000183`): `河北省唐山市丰南区青年路街道智汇产业园区翠竹东街127号`
  - Gold: `[('ADMIN1', '河北省'), ('ADMIN2', '唐山市'), ('ADMIN3', '丰南区'), ('TOWN', '青年路街道'), ('POI_NOISE', '智汇产业园区'), ('ROAD', '翠竹东街'), ('HOUSE_NO', '127号')]` | adcode=`130207` (`exact_hierarchy`)
  - Pred: `[('ADMIN1', '河北省'), ('ADMIN2', '唐山市'), ('ADMIN3', '丰南区'), ('TOWN', '青年路街道'), ('POI_NOISE', '智汇产业园区'), ('TOWN', '翠竹'), ('ROAD', '东街'), ('HOUSE_NO', '127号')]` | adcode=`130207` (`exact_hierarchy`)
- **`[CONTACT_OR_NOISE_LEAK]` `B1_PREFECTURE/V5_MARKET_RURAL`** (`cn_bench_000189`): `河北省唐山市曹妃甸区柳赞镇绿洲物流园松涛西路94号`
  - Gold: `[('ADMIN1', '河北省'), ('ADMIN2', '唐山市'), ('ADMIN3', '曹妃甸区'), ('TOWN', '柳赞镇'), ('POI_NOISE', '绿洲物流园'), ('ROAD', '松涛西路'), ('HOUSE_NO', '94号')]` | adcode=`130209` (`exact_hierarchy`)
  - Pred: `[('ADMIN1', '河北省'), ('ADMIN2', '唐山市'), ('ADMIN3', '曹妃甸区'), ('TOWN', '柳赞镇'), ('ROAD', '洲物流园松涛西路'), ('HOUSE_NO', '94号')]` | adcode=`130209` (`exact_hierarchy`)
- **`[CONTACT_OR_NOISE_LEAK]` `B1_PREFECTURE/V6_CONTACT_MASKED_NOISE`** (`cn_bench_000201`): `田*禾 18642384270转6681 河北省唐山市玉田县林西镇朝阳北街**号3栋***室（请放门卫）`
  - Gold: `[('RECIPIENT', '田*禾'), ('MOBILE', '18642384270转6681'), ('ADMIN1', '河北省'), ('ADMIN2', '唐山市'), ('ADMIN3', '玉田县'), ('TOWN', '林西镇'), ('ROAD', '朝阳北街'), ('HOUSE_NO', '**号'), ('UNIT', '3栋***室'), ('POI_NOISE', '（请放门卫）')]` | adcode=`130229` (`exact_hierarchy`)
  - Pred: `[('ADMIN2', '田*'), ('MOBILE', '18642384270转6681'), ('ADMIN1', '河北省'), ('ADMIN3', '唐山市'), ('ADMIN3', '玉田县'), ('TOWN', '西镇'), ('POI_NOISE', '朝阳'), ('ROAD', '北街'), ('HOUSE_NO', '**号'), ('UNIT', '3栋***室'), ('POI_NOISE', '（请放门卫）')]` | adcode=`130000` (`exact_hierarchy`)
- **`[MINORITY_SUFFIX_SPLIT]` `B5_MINORITY_SPECIAL/V6_CONTACT_MASKED_NOISE`** (`cn_bench_001122`): `肖*宇 131****5494 内蒙古自治区赤峰市克什克腾旗浩来呼热苏木兴业南路**号3栋***室【周末派送】`
  - Gold: `[('RECIPIENT', '肖*宇'), ('MOBILE', '131****5494'), ('ADMIN1', '内蒙古自治区'), ('ADMIN2', '赤峰市'), ('ADMIN3', '克什克腾旗'), ('TOWN', '浩来呼热苏木'), ('ROAD', '兴业南路'), ('HOUSE_NO', '**号'), ('UNIT', '3栋***室'), ('POI_NOISE', '【周末派送】')]` | adcode=`150425` (`exact_hierarchy`)
  - Pred: `[('RECIPIENT', '肖*宇'), ('MOBILE', '131****5494'), ('RECIPIENT', '内蒙'), ('ADMIN2', '古自'), ('ADMIN3', '治区'), ('TOWN', '赤峰市'), ('TOWN', '克什克腾旗'), ('POI_NOISE', '浩来'), ('ADMIN1', '呼热苏'), ('ROAD', '兴业南路'), ('HOUSE_NO', '**号'), ('UNIT', '3栋***室'), ('POI_NOISE', '【周末派送】')]` | adcode=`None` (`None`)
- **`[MINORITY_SUFFIX_SPLIT]` `B5_MINORITY_SPECIAL/V2_ABBR_OMIT`** (`cn_bench_001140`): `蒙通辽市科尔沁左翼中旗凤鸣大道358号 029300`
  - Gold: `[('ADMIN1', '蒙'), ('ADMIN2', '通辽市'), ('ADMIN3', '科尔沁左翼中旗'), ('ROAD', '凤鸣大道'), ('HOUSE_NO', '358号'), ('POSTCODE', '029300')]` | adcode=`150521` (`exact_hierarchy`)
  - Pred: `[('COUNTRY', '蒙通'), ('ADMIN2', '辽市'), ('POI_NOISE', '科尔沁左翼中旗凤鸣大道'), ('HOUSE_NO', '358号'), ('POSTCODE', '029300')]` | adcode=`None` (`None`)
- **`[MINORITY_SUFFIX_SPLIT]` `B5_MINORITY_SPECIAL/V6_CONTACT_MASKED_NOISE`** (`cn_bench_001202`): `田*禾 95013-5671-6316 内蒙古自治区呼伦贝尔市鄂伦春自治旗宜里镇博爱大道**号3栋***室（到前联系）`
  - Gold: `[('RECIPIENT', '田*禾'), ('MOBILE', '95013-5671-6316'), ('ADMIN1', '内蒙古自治区'), ('ADMIN2', '呼伦贝尔市'), ('ADMIN3', '鄂伦春自治旗'), ('TOWN', '宜里镇'), ('ROAD', '博爱大道'), ('HOUSE_NO', '**号'), ('UNIT', '3栋***室'), ('POI_NOISE', '（到前联系）')]` | adcode=`150723` (`exact_hierarchy`)
  - Pred: `[('ADMIN2', '田*'), ('MOBILE', '95013-5671-6316'), ('ADMIN1', '内蒙'), ('ADMIN2', '古自'), ('ADMIN3', '治区'), ('TOWN', '呼伦贝'), ('ADMIN2', '尔市'), ('ADMIN3', '鄂伦春'), ('ADMIN3', '治旗'), ('TOWN', '宜里镇'), ('ROAD', '博爱大道'), ('HOUSE_NO', '**号'), ('UNIT', '3栋***室'), ('POI_NOISE', '（到前联系）')]` | adcode=`None` (`None`)
- **`[TOWN_VILLAGE_BOUNDARY]` `B6_COUNTY_CITY/V5_MARKET_RURAL`** (`cn_bench_002697`): `浙江省温州市瑞安市东山街道云谷高新区翠竹东街163号`
  - Gold: `[('ADMIN1', '浙江省'), ('ADMIN2', '温州市'), ('ADMIN3', '瑞安市'), ('TOWN', '东山街道'), ('POI_NOISE', '云谷高新区'), ('ROAD', '翠竹东街'), ('HOUSE_NO', '163号')]` | adcode=`330381` (`exact_hierarchy`)
  - Pred: `[('ADMIN1', '浙江省'), ('ADMIN2', '温州市'), ('ADMIN3', '瑞安市'), ('TOWN', '东山街道'), ('POI_NOISE', '云谷高新区'), ('TOWN', '翠竹'), ('ROAD', '东街'), ('HOUSE_NO', '163号')]` | adcode=`330381` (`exact_hierarchy`)
- **`[TOWN_VILLAGE_BOUNDARY]` `B1_PREFECTURE/V5_MARKET_RURAL`** (`cn_bench_003521`): `江西省萍乡市湘东区湘东镇智汇产业园区玉兰北街219号`
  - Gold: `[('ADMIN1', '江西省'), ('ADMIN2', '萍乡市'), ('ADMIN3', '湘东区'), ('TOWN', '湘东镇'), ('POI_NOISE', '智汇产业园区'), ('ROAD', '玉兰北街'), ('HOUSE_NO', '219号')]` | adcode=`360313` (`exact_hierarchy`)
  - Pred: `[('ADMIN1', '江西省'), ('ADMIN2', '萍乡市'), ('ADMIN3', '湘东区'), ('TOWN', '湘东镇'), ('POI_NOISE', '智汇产业园区'), ('TOWN', '玉兰'), ('ROAD', '北街'), ('HOUSE_NO', '219号')]` | adcode=`360313` (`exact_hierarchy`)
- **`[HOMONYM_MISDISAMBIG]` `B7_HOMONYM/V3_HOMONYM_DISAMBIG`** (`cn_bench_009036`): `城区白桦大道219号 516600`
  - Gold: `[('ADMIN3', '城区'), ('ROAD', '白桦大道'), ('HOUSE_NO', '219号'), ('POSTCODE', '516600')]` | adcode=`441502` (`postcode`)
  - Pred: `[('ROAD', '城区白桦大道'), ('HOUSE_NO', '219号 516600')]` | adcode=`None` (`None`)
- **`[HOMONYM_MISDISAMBIG]` `B7_HOMONYM/V3_HOMONYM_DISAMBIG`** (`cn_bench_009105`): `西安区望江中路112号 157000`
  - Gold: `[('ADMIN3', '西安区'), ('ROAD', '望江中路'), ('HOUSE_NO', '112号'), ('POSTCODE', '157000')]` | adcode=`231005` (`postcode`)
  - Pred: `[('ADMIN3', '西安区'), ('ROAD', '望江中路'), ('HOUSE_NO', '112号'), ('MOBILE', '157000')]` | adcode=`None` (`ambiguous`)
