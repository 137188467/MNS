# MNS 2.0 中国全量行政区划地址识别压测报告

- **评测时间**：`2026-12-07T17:17:47.209717+00:00`
- **模型包版本**：`v2.0.0` (`f600e9e12b0e1f78...`)
- **评测切片**：`all`（总样本 **9,166** 条）

## 1. 核心总览指标

| 指标 | 数值 |
|---|---|
| Overall Span Macro-F1 | **91.66%** |
| Full-Address EM | **96.91%** |
| BIOES Legal Rate | **100.00%** |
| Exact Adcode Accuracy (`n=9138`) | **99.87%** |
| Homonym Disambiguation Accuracy (`n=124`) | **92.74%** |
| Ambiguous Honest Abstention Rate (`n=28`) | **100.00%** |
| Step 3 Conflict Rate / Backtrack Rate | `0.02%` / `0.47%` |
| Latency Avg / P50 / P95 / P99 (ms) | `2.874 / 2.563 / 4.652 / 10.809 ms` (`336.8 QPS`) |
| Python ↔ TypeScript 跨端一致率 (`n=200`) | **100.00%** (`200/200`, sig=True) |

## 2. 8 类中国行政形态分桶表现

| 分桶 | 样本数 | Full-EM | Adcode 精确率 | Joint EM+Adcode |
|---|---:|---:|---:|---:|
| `B1_PREFECTURE` | 6246 | 97.41% | 100.00% | 97.41% |
| `B2_MUNICIPALITY` | 258 | 95.74% | 100.00% | 95.74% |
| `B3_DIRECT_TOWN` | 20 | 100.00% | 100.00% | 100.00% |
| `B4_PROV_COUNTY` | 160 | 96.25% | 100.00% | 96.25% |
| `B5_MINORITY_SPECIAL` | 1374 | 96.87% | 100.00% | 96.87% |
| `B6_COUNTY_CITY` | 948 | 95.99% | 100.00% | 95.99% |
| `B7_HOMONYM` | 152 | 89.47% | 94.08% | 89.47% |
| `B8_HK_MO_TW` | 8 | 12.50% | 62.50% | 12.50% |

## 3. 6 类真实业务变体表现

| 变体 | 样本数 | Full-EM | Adcode 精确率 | Joint EM+Adcode |
|---|---:|---:|---:|---:|
| `V1_STANDARD` | 2986 | 98.49% | 99.90% | 98.49% |
| `V2_ABBR_OMIT` | 1522 | 97.96% | 100.00% | 97.96% |
| `V3_HOMONYM_DISAMBIG` | 152 | 89.47% | 94.08% | 89.47% |
| `V4_MULTILINE_FORM` | 1460 | 99.86% | 100.00% | 99.86% |
| `V5_MARKET_RURAL` | 1506 | 89.24% | 100.00% | 89.24% |
| `V6_CONTACT_MASKED_NOISE` | 1540 | 98.25% | 100.00% | 98.25% |

## 4. 13 槽位独立 Precision / Recall / F1 / EM

| 槽位 | Support | Precision | Recall | F1 | Slot EM |
|---|---:|---:|---:|---:|---:|
| `COUNTRY` | 0 | 0.00% | 0.00% | **0.00%** | 0.00% |
| `ADMIN1` | 8145 | 99.84% | 99.91% | **99.88%** | 99.77% |
| `ADMIN2` | 8853 | 99.88% | 99.99% | **99.93%** | 99.93% |
| `ADMIN3` | 9144 | 99.38% | 99.93% | **99.66%** | 99.34% |
| `TOWN` | 7486 | 99.02% | 99.48% | **99.25%** | 98.96% |
| `ROAD` | 8152 | 99.30% | 98.90% | **99.10%** | 98.86% |
| `HOUSE_NO` | 9166 | 99.69% | 99.69% | **99.69%** | 99.69% |
| `UNIT` | 6479 | 98.67% | 98.75% | **98.71%** | 98.75% |
| `POSTCODE` | 2322 | 100.00% | 98.41% | **99.20%** | 98.41% |
| `POI_NOISE` | 2525 | 98.50% | 96.20% | **97.34%** | 96.16% |
| `RECIPIENT` | 3001 | 99.97% | 99.97% | **99.97%** | 99.97% |
| `MOBILE` | 3003 | 99.60% | 99.83% | **99.72%** | 99.83% |
| `LANDLINE` | 62 | 100.00% | 98.39% | **99.19%** | 98.39% |

## 5. 自动错题归因分布（Failure Buckets）

| 归因代码 | 错例数 | 占比 |
|---|---:|---:|
| `OTHER_SPAN_MISMATCH` | 108 | 38.16% |
| `TOWN_VILLAGE_BOUNDARY` | 81 | 28.62% |
| `CONTACT_OR_NOISE_LEAK` | 73 | 25.80% |
| `MINORITY_SUFFIX_SPLIT` | 12 | 4.24% |
| `HOMONYM_MISDISAMBIG` | 9 | 3.18% |

## 6. 分省准确率排名（Worst-10 短板榜）

| 排名 | 省级行政区 | 样本数 | Full-EM | Adcode 精确率 |
|---:|---|---:|---:|---:|
| 1 | 澳门特别行政区 | 2 | 0.00% | 50.00% |
| 2 | 台湾省 | 3 | 0.00% | 66.67% |
| 3 | 香港特别行政区 | 3 | 33.33% | 66.67% |
| 4 | 上海市 | 52 | 90.38% | 100.00% |
| 5 | 新疆维吾尔自治区 | 348 | 95.11% | 100.00% |
| 6 | 山西省 | 369 | 95.12% | 99.19% |
| 7 | 海南省 | 115 | 95.65% | 100.00% |
| 8 | 河南省 | 547 | 95.98% | 100.00% |
| 9 | 天津市 | 52 | 96.15% | 100.00% |
| 10 | 四川省 | 551 | 96.19% | 99.82% |

### 全国 34 省完整表现

| 省级行政区 | 样本数 | Full-EM | Adcode 精确率 |
|---|---:|---:|---:|
| 澳门特别行政区 | 2 | 0.00% | 50.00% |
| 台湾省 | 3 | 0.00% | 66.67% |
| 香港特别行政区 | 3 | 33.33% | 66.67% |
| 上海市 | 52 | 90.38% | 100.00% |
| 新疆维吾尔自治区 | 348 | 95.11% | 100.00% |
| 山西省 | 369 | 95.12% | 99.19% |
| 海南省 | 115 | 95.65% | 100.00% |
| 河南省 | 547 | 95.98% | 100.00% |
| 天津市 | 52 | 96.15% | 100.00% |
| 四川省 | 551 | 96.19% | 99.82% |
| 湖南省 | 404 | 96.29% | 100.00% |
| 安徽省 | 359 | 96.38% | 100.00% |
| 西藏自治区 | 236 | 96.61% | 100.00% |
| 吉林省 | 215 | 96.74% | 100.00% |
| 江苏省 | 320 | 96.88% | 100.00% |
| 黑龙江省 | 390 | 96.92% | 99.49% |
| 山东省 | 459 | 96.95% | 100.00% |
| 内蒙古自治区 | 328 | 96.95% | 100.00% |
| 甘肃省 | 268 | 97.01% | 100.00% |
| 江西省 | 302 | 97.02% | 100.00% |
| 青海省 | 137 | 97.08% | 99.27% |
| 陕西省 | 325 | 97.23% | 100.00% |
| 重庆市 | 116 | 97.41% | 100.00% |
| 辽宁省 | 310 | 97.42% | 99.68% |
| 湖北省 | 325 | 97.54% | 100.00% |
| 广东省 | 384 | 97.66% | 99.74% |
| 福建省 | 256 | 97.66% | 100.00% |
| 浙江省 | 276 | 97.83% | 100.00% |
| 北京市 | 52 | 98.08% | 100.00% |
| 贵州省 | 266 | 98.12% | 100.00% |
| 云南省 | 387 | 98.19% | 100.00% |
| 河北省 | 580 | 98.28% | 100.00% |
| 广西壮族自治区 | 335 | 99.10% | 100.00% |
| 宁夏回族自治区 | 66 | 100.00% | 100.00% |

## 7. 典型错例抽样（每类归因前 3 例）

- **`[OTHER_SPAN_MISMATCH]` `B2_MUNICIPALITY/V1_STANDARD`** (`cn_bench_000016`): `北京市海淀区万寿路街道锦绣南街358号A座1405室 100089`
  - Gold: `[('ADMIN2', '北京市'), ('ADMIN3', '海淀区'), ('TOWN', '万寿路街道'), ('ROAD', '锦绣南街'), ('HOUSE_NO', '358号'), ('UNIT', 'A座1405室'), ('POSTCODE', '100089')]` | adcode=`110108` (`exact_hierarchy`)
  - Pred: `[('ADMIN2', '北京市'), ('ADMIN3', '海淀区'), ('TOWN', '万寿路街道'), ('ROAD', '绣南街'), ('HOUSE_NO', '358号'), ('UNIT', 'A座1405室'), ('POSTCODE', '100089')]` | adcode=`110108` (`exact_hierarchy`)
- **`[OTHER_SPAN_MISMATCH]` `B2_MUNICIPALITY/V1_STANDARD`** (`cn_bench_000049`): `天津市和平区南市街道锦绣南街275号6栋1单元904室`
  - Gold: `[('ADMIN2', '天津市'), ('ADMIN3', '和平区'), ('TOWN', '南市街道'), ('ROAD', '锦绣南街'), ('HOUSE_NO', '275号'), ('UNIT', '6栋1单元904室')]` | adcode=`120101` (`exact_hierarchy`)
  - Pred: `[('ADMIN2', '天津市'), ('ADMIN3', '和平区'), ('TOWN', '南市街道'), ('ROAD', '绣南街'), ('HOUSE_NO', '275号'), ('UNIT', '6栋1单元904室')]` | adcode=`120101` (`exact_hierarchy`)
- **`[CONTACT_OR_NOISE_LEAK]` `B2_MUNICIPALITY/V5_MARKET_RURAL`** (`cn_bench_000090`): `天津市宁河区板桥镇汇通汽配城东区2排8号`
  - Gold: `[('ADMIN2', '天津市'), ('ADMIN3', '宁河区'), ('TOWN', '板桥镇'), ('POI_NOISE', '汇通汽配城'), ('UNIT', '东区2排'), ('HOUSE_NO', '8号')]` | adcode=`120117` (`exact_hierarchy`)
  - Pred: `[('ADMIN2', '天津市'), ('ADMIN3', '宁河区'), ('TOWN', '板桥镇'), ('ADMIN1', '汇'), ('ADMIN3', '通汽配城东区'), ('UNIT', '2排'), ('HOUSE_NO', '8号')]` | adcode=`120117` (`exact_hierarchy`)
- **`[OTHER_SPAN_MISMATCH]` `B1_PREFECTURE/V2_ABBR_OMIT`** (`cn_bench_000135`): `石家庄市高邑县望江中路146号 051330`
  - Gold: `[('ADMIN2', '石家庄市'), ('ADMIN3', '高邑县'), ('ROAD', '望江中路'), ('HOUSE_NO', '146号'), ('POSTCODE', '051330')]` | adcode=`130127` (`exact_hierarchy`)
  - Pred: `[('ADMIN2', '石家庄市'), ('ADMIN3', '高邑县'), ('ROAD', '望江中路'), ('HOUSE_NO', '146号 051330')]` | adcode=`130127` (`exact_hierarchy`)
- **`[CONTACT_OR_NOISE_LEAK]` `B1_PREFECTURE/V5_MARKET_RURAL`** (`cn_bench_000333`): `河北省邢台市隆尧县尹村镇宏达水产批发市场B区3排16号`
  - Gold: `[('ADMIN1', '河北省'), ('ADMIN2', '邢台市'), ('ADMIN3', '隆尧县'), ('TOWN', '尹村镇'), ('POI_NOISE', '宏达水产批发市场'), ('UNIT', 'B区3排'), ('HOUSE_NO', '16号')]` | adcode=`130525` (`exact_hierarchy`)
  - Pred: `[('ADMIN1', '河北省'), ('ADMIN2', '邢台市'), ('ADMIN3', '隆尧县'), ('TOWN', '尹村镇'), ('UNIT', 'B区3排'), ('HOUSE_NO', '16号')]` | adcode=`130525` (`exact_hierarchy`)
- **`[TOWN_VILLAGE_BOUNDARY]` `B1_PREFECTURE/V5_MARKET_RURAL`** (`cn_bench_000351`): `河北省邢台市威县张家营乡绿洲物流园锦绣南街306号`
  - Gold: `[('ADMIN1', '河北省'), ('ADMIN2', '邢台市'), ('ADMIN3', '威县'), ('TOWN', '张家营乡'), ('POI_NOISE', '绿洲物流园'), ('ROAD', '锦绣南街'), ('HOUSE_NO', '306号')]` | adcode=`130533` (`exact_hierarchy`)
  - Pred: `[('ADMIN1', '河北省'), ('ADMIN2', '邢台市'), ('ADMIN3', '威县'), ('TOWN', '张家营乡'), ('TOWN', '绿洲物流园锦绣南街'), ('HOUSE_NO', '306号')]` | adcode=`130533` (`exact_hierarchy`)
- **`[CONTACT_OR_NOISE_LEAK]` `B1_PREFECTURE/V5_MARKET_RURAL`** (`cn_bench_000497`): `河北省张家口市张家口市察北管理区宇宙营乡金源商贸城东区2排45号`
  - Gold: `[('ADMIN1', '河北省'), ('ADMIN2', '张家口市'), ('ADMIN3', '张家口市察北管理区'), ('TOWN', '宇宙营乡'), ('POI_NOISE', '金源商贸城'), ('UNIT', '东区2排'), ('HOUSE_NO', '45号')]` | adcode=`130772` (`exact_hierarchy`)
  - Pred: `[('ADMIN1', '河北省'), ('ADMIN2', '张家口市'), ('ADMIN3', '张家口市察北管理区'), ('TOWN', '宇宙营乡'), ('POI_NOISE', '金源商贸城东区'), ('UNIT', '2排'), ('HOUSE_NO', '45号')]` | adcode=`130772` (`exact_hierarchy`)
- **`[TOWN_VILLAGE_BOUNDARY]` `B6_COUNTY_CITY/V5_MARKET_RURAL`** (`cn_bench_000801`): `山西省晋城市高平市米山镇智汇产业园区朝阳北街94号`
  - Gold: `[('ADMIN1', '山西省'), ('ADMIN2', '晋城市'), ('ADMIN3', '高平市'), ('TOWN', '米山镇'), ('POI_NOISE', '智汇产业园区'), ('ROAD', '朝阳北街'), ('HOUSE_NO', '94号')]` | adcode=`140581` (`exact_hierarchy`)
  - Pred: `[('ADMIN1', '山西省'), ('ADMIN2', '晋城市'), ('ADMIN3', '高平市'), ('TOWN', '米山镇'), ('UNIT', '智'), ('POI_NOISE', '汇产业园区'), ('TOWN', '朝阳北街'), ('HOUSE_NO', '94号')]` | adcode=`140581` (`exact_hierarchy`)
- **`[TOWN_VILLAGE_BOUNDARY]` `B1_PREFECTURE/V1_STANDARD`** (`cn_bench_000817`): `山西省朔州市山西朔州经济开发区街道玉兰北街34号11栋203室`
  - Gold: `[('ADMIN1', '山西省'), ('ADMIN2', '朔州市'), ('ADMIN3', '山西朔州经济开发区'), ('TOWN', '街道'), ('ROAD', '玉兰北街'), ('HOUSE_NO', '34号'), ('UNIT', '11栋203室')]` | adcode=`140671` (`exact_hierarchy`)
  - Pred: `[('ADMIN1', '山西省'), ('ADMIN2', '朔州市'), ('ADMIN3', '山西朔州经济开发区'), ('ROAD', '街道玉兰北街'), ('HOUSE_NO', '34号'), ('UNIT', '11栋203室')]` | adcode=`140671` (`exact_hierarchy`)
- **`[MINORITY_SUFFIX_SPLIT]` `B5_MINORITY_SPECIAL/V5_MARKET_RURAL`** (`cn_bench_001464`): `辽宁省抚顺市清原满族自治县红透山镇安泰建材市场东区2排45号`
  - Gold: `[('ADMIN1', '辽宁省'), ('ADMIN2', '抚顺市'), ('ADMIN3', '清原满族自治县'), ('TOWN', '红透山镇'), ('POI_NOISE', '安泰建材市场'), ('UNIT', '东区2排'), ('HOUSE_NO', '45号')]` | adcode=`210423` (`exact_hierarchy`)
  - Pred: `[('ADMIN1', '辽宁省'), ('ADMIN2', '抚顺市'), ('ADMIN3', '清原满族自治县'), ('TOWN', '红透山镇'), ('POI_NOISE', '安泰建材市场'), ('ADMIN3', '东区'), ('UNIT', '2排'), ('HOUSE_NO', '45号')]` | adcode=`210423` (`exact_hierarchy`)
- **`[MINORITY_SUFFIX_SPLIT]` `B5_MINORITY_SPECIAL/V5_MARKET_RURAL`** (`cn_bench_001838`): `吉林省延边朝鲜族自治州延吉市建工街道丰盛果蔬批发市场东区2排8号`
  - Gold: `[('ADMIN1', '吉林省'), ('ADMIN2', '延边朝鲜族自治州'), ('ADMIN3', '延吉市'), ('TOWN', '建工街道'), ('POI_NOISE', '丰盛果蔬批发市场'), ('UNIT', '东区2排'), ('HOUSE_NO', '8号')]` | adcode=`222401` (`exact_hierarchy`)
  - Pred: `[('ADMIN1', '吉林省'), ('ADMIN2', '延边朝鲜族自治州'), ('ADMIN3', '延吉市'), ('TOWN', '建工街道'), ('POI_NOISE', '丰盛果蔬批发市场'), ('ADMIN3', '东区'), ('UNIT', '2排'), ('HOUSE_NO', '8号')]` | adcode=`222401` (`exact_hierarchy`)
- **`[MINORITY_SUFFIX_SPLIT]` `B5_MINORITY_SPECIAL/V5_MARKET_RURAL`** (`cn_bench_006843`): `四川省阿坝藏族羌族自治州马尔康市马尔康镇兴隆农贸市场东区2排8号`
  - Gold: `[('ADMIN1', '四川省'), ('ADMIN2', '阿坝藏族羌族自治州'), ('ADMIN3', '马尔康市'), ('TOWN', '马尔康镇'), ('POI_NOISE', '兴隆农贸市场'), ('UNIT', '东区2排'), ('HOUSE_NO', '8号')]` | adcode=`513201` (`exact_hierarchy`)
  - Pred: `[('ADMIN1', '四川省'), ('ADMIN2', '阿坝藏族羌族自治州'), ('ADMIN3', '马尔康市'), ('TOWN', '马尔康镇'), ('POI_NOISE', '兴隆农贸市场'), ('ADMIN3', '东区'), ('UNIT', '2排'), ('HOUSE_NO', '8号')]` | adcode=`513201` (`exact_hierarchy`)
- **`[HOMONYM_MISDISAMBIG]` `B7_HOMONYM/V3_HOMONYM_DISAMBIG`** (`cn_bench_009024`): `城中区碧水东路127号 810000`
  - Gold: `[('ADMIN3', '城中区'), ('ROAD', '碧水东路'), ('HOUSE_NO', '127号'), ('POSTCODE', '810000')]` | adcode=`630103` (`postcode`)
  - Pred: `[('ADMIN3', '城中区'), ('ROAD', '碧水东路'), ('HOUSE_NO', '127号 810000')]` | adcode=`None` (`ambiguous`)
- **`[HOMONYM_MISDISAMBIG]` `B7_HOMONYM/V3_HOMONYM_DISAMBIG`** (`cn_bench_009032`): `城区明德西街85号 045000`
  - Gold: `[('ADMIN3', '城区'), ('ROAD', '明德西街'), ('HOUSE_NO', '85号'), ('POSTCODE', '045000')]` | adcode=`140302` (`postcode`)
  - Pred: `[('COUNTRY', '城区'), ('ROAD', '明德西街'), ('HOUSE_NO', '85号'), ('POSTCODE', '045000')]` | adcode=`None` (`None`)
- **`[HOMONYM_MISDISAMBIG]` `B7_HOMONYM/V3_HOMONYM_DISAMBIG`** (`cn_bench_009036`): `城区白桦大道219号 516600`
  - Gold: `[('ADMIN3', '城区'), ('ROAD', '白桦大道'), ('HOUSE_NO', '219号'), ('POSTCODE', '516600')]` | adcode=`441502` (`postcode`)
  - Pred: `[('ROAD', '城区白桦大道'), ('HOUSE_NO', '219号 516600')]` | adcode=`None` (`None`)
