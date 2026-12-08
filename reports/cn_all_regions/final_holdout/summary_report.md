# MNS 2.0 中国全量行政区划地址识别压测报告

- **评测时间**：`2026-12-07T17:17:14.661193+00:00`
- **模型包版本**：`v2.0.0` (`f600e9e12b0e1f78...`)
- **评测切片**：`holdout`（总样本 **1,835** 条）

## 1. 核心总览指标

| 指标 | 数值 |
|---|---|
| Overall Span Macro-F1 | **91.67%** |
| Full-Address EM | **97.00%** |
| BIOES Legal Rate | **100.00%** |
| Exact Adcode Accuracy (`n=1807`) | **99.78%** |
| Homonym Disambiguation Accuracy (`n=24`) | **95.83%** |
| Ambiguous Honest Abstention Rate (`n=28`) | **100.00%** |
| Step 3 Conflict Rate / Backtrack Rate | `0.11%` / `0.38%` |
| Latency Avg / P50 / P95 / P99 (ms) | `2.676 / 2.319 / 4.6 / 10.417 ms` (`361.8 QPS`) |

## 2. 8 类中国行政形态分桶表现

| 分桶 | 样本数 | Full-EM | Adcode 精确率 | Joint EM+Adcode |
|---|---:|---:|---:|---:|
| `B1_PREFECTURE` | 1218 | 98.19% | 100.00% | 98.19% |
| `B2_MUNICIPALITY` | 42 | 92.86% | 100.00% | 92.86% |
| `B3_DIRECT_TOWN` | 10 | 100.00% | 100.00% | 100.00% |
| `B4_PROV_COUNTY` | 25 | 100.00% | 100.00% | 100.00% |
| `B5_MINORITY_SPECIAL` | 267 | 97.38% | 100.00% | 97.38% |
| `B6_COUNTY_CITY` | 213 | 94.84% | 100.00% | 94.84% |
| `B7_HOMONYM` | 52 | 90.38% | 98.08% | 90.38% |
| `B8_HK_MO_TW` | 8 | 12.50% | 62.50% | 12.50% |

## 3. 6 类真实业务变体表现

| 变体 | 样本数 | Full-EM | Adcode 精确率 | Joint EM+Adcode |
|---|---:|---:|---:|---:|
| `V1_STANDARD` | 595 | 97.65% | 99.50% | 97.65% |
| `V2_ABBR_OMIT` | 291 | 97.25% | 100.00% | 97.25% |
| `V3_HOMONYM_DISAMBIG` | 52 | 90.38% | 98.08% | 90.38% |
| `V4_MULTILINE_FORM` | 314 | 100.00% | 100.00% | 100.00% |
| `V5_MARKET_RURAL` | 290 | 91.38% | 100.00% | 91.38% |
| `V6_CONTACT_MASKED_NOISE` | 293 | 98.98% | 100.00% | 98.98% |

## 4. 13 槽位独立 Precision / Recall / F1 / EM

| 槽位 | Support | Precision | Recall | F1 | Slot EM |
|---|---:|---:|---:|---:|---:|
| `COUNTRY` | 0 | 0.00% | 0.00% | **0.00%** | 0.00% |
| `ADMIN1` | 1615 | 99.88% | 99.57% | **99.72%** | 99.50% |
| `ADMIN2` | 1757 | 99.83% | 99.94% | **99.89%** | 99.89% |
| `ADMIN3` | 1823 | 99.13% | 99.95% | **99.54%** | 99.23% |
| `TOWN` | 1486 | 99.37% | 99.75% | **99.56%** | 99.33% |
| `ROAD` | 1640 | 99.27% | 98.96% | **99.11%** | 98.90% |
| `HOUSE_NO` | 1835 | 99.51% | 99.51% | **99.51%** | 99.51% |
| `UNIT` | 1305 | 98.39% | 98.54% | **98.47%** | 98.54% |
| `POSTCODE` | 460 | 100.00% | 97.39% | **98.68%** | 97.39% |
| `POI_NOISE` | 491 | 98.75% | 96.74% | **97.74%** | 96.74% |
| `RECIPIENT` | 608 | 99.84% | 99.84% | **99.84%** | 99.84% |
| `MOBILE` | 610 | 99.51% | 99.84% | **99.67%** | 99.84% |
| `LANDLINE` | 12 | 100.00% | 100.00% | **100.00%** | 100.00% |

## 5. 自动错题归因分布（Failure Buckets）

| 归因代码 | 错例数 | 占比 |
|---|---:|---:|
| `OTHER_SPAN_MISMATCH` | 27 | 49.09% |
| `TOWN_VILLAGE_BOUNDARY` | 13 | 23.64% |
| `CONTACT_OR_NOISE_LEAK` | 11 | 20.00% |
| `MINORITY_SUFFIX_SPLIT` | 3 | 5.45% |
| `HOMONYM_MISDISAMBIG` | 1 | 1.82% |

## 6. 分省准确率排名（Worst-10 短板榜）

| 排名 | 省级行政区 | 样本数 | Full-EM | Adcode 精确率 |
|---:|---|---:|---:|---:|
| 1 | 澳门特别行政区 | 2 | 0.00% | 50.00% |
| 2 | 台湾省 | 3 | 0.00% | 66.67% |
| 3 | 香港特别行政区 | 3 | 33.33% | 66.67% |
| 4 | 上海市 | 3 | 66.67% | 100.00% |
| 5 | 甘肃省 | 56 | 92.86% | 100.00% |
| 6 | 天津市 | 15 | 93.33% | 100.00% |
| 7 | 安徽省 | 65 | 93.85% | 100.00% |
| 8 | 西藏自治区 | 33 | 93.94% | 100.00% |
| 9 | 北京市 | 17 | 94.12% | 100.00% |
| 10 | 四川省 | 120 | 95.00% | 100.00% |

### 全国 34 省完整表现

| 省级行政区 | 样本数 | Full-EM | Adcode 精确率 |
|---|---:|---:|---:|
| 澳门特别行政区 | 2 | 0.00% | 50.00% |
| 台湾省 | 3 | 0.00% | 66.67% |
| 香港特别行政区 | 3 | 33.33% | 66.67% |
| 上海市 | 3 | 66.67% | 100.00% |
| 甘肃省 | 56 | 92.86% | 100.00% |
| 天津市 | 15 | 93.33% | 100.00% |
| 安徽省 | 65 | 93.85% | 100.00% |
| 西藏自治区 | 33 | 93.94% | 100.00% |
| 北京市 | 17 | 94.12% | 100.00% |
| 四川省 | 120 | 95.00% | 100.00% |
| 陕西省 | 51 | 96.08% | 100.00% |
| 山西省 | 81 | 96.30% | 100.00% |
| 内蒙古自治区 | 89 | 96.63% | 100.00% |
| 吉林省 | 30 | 96.67% | 100.00% |
| 江西省 | 66 | 96.97% | 100.00% |
| 辽宁省 | 66 | 96.97% | 100.00% |
| 广东省 | 108 | 97.22% | 99.07% |
| 山东省 | 75 | 97.33% | 100.00% |
| 河南省 | 120 | 97.50% | 100.00% |
| 新疆维吾尔自治区 | 45 | 97.78% | 100.00% |
| 贵州省 | 53 | 98.11% | 100.00% |
| 江苏省 | 63 | 98.41% | 100.00% |
| 黑龙江省 | 70 | 98.57% | 100.00% |
| 河北省 | 145 | 98.62% | 100.00% |
| 湖南省 | 87 | 98.85% | 100.00% |
| 云南省 | 57 | 100.00% | 100.00% |
| 宁夏回族自治区 | 12 | 100.00% | 100.00% |
| 广西壮族自治区 | 84 | 100.00% | 100.00% |
| 浙江省 | 48 | 100.00% | 100.00% |
| 海南省 | 31 | 100.00% | 100.00% |
| 湖北省 | 32 | 100.00% | 100.00% |
| 福建省 | 41 | 100.00% | 100.00% |
| 重庆市 | 9 | 100.00% | 100.00% |
| 青海省 | 27 | 100.00% | 100.00% |

## 7. 典型错例抽样（每类归因前 3 例）

- **`[OTHER_SPAN_MISMATCH]` `B2_MUNICIPALITY/V1_STANDARD`** (`cn_bench_000016`): `北京市海淀区万寿路街道锦绣南街358号A座1405室 100089`
  - Gold: `[('ADMIN2', '北京市'), ('ADMIN3', '海淀区'), ('TOWN', '万寿路街道'), ('ROAD', '锦绣南街'), ('HOUSE_NO', '358号'), ('UNIT', 'A座1405室'), ('POSTCODE', '100089')]` | adcode=`110108` (`exact_hierarchy`)
  - Pred: `[('ADMIN2', '北京市'), ('ADMIN3', '海淀区'), ('TOWN', '万寿路街道'), ('ROAD', '绣南街'), ('HOUSE_NO', '358号'), ('UNIT', 'A座1405室'), ('POSTCODE', '100089')]` | adcode=`110108` (`exact_hierarchy`)
- **`[CONTACT_OR_NOISE_LEAK]` `B2_MUNICIPALITY/V5_MARKET_RURAL`** (`cn_bench_000090`): `天津市宁河区板桥镇汇通汽配城东区2排8号`
  - Gold: `[('ADMIN2', '天津市'), ('ADMIN3', '宁河区'), ('TOWN', '板桥镇'), ('POI_NOISE', '汇通汽配城'), ('UNIT', '东区2排'), ('HOUSE_NO', '8号')]` | adcode=`120117` (`exact_hierarchy`)
  - Pred: `[('ADMIN2', '天津市'), ('ADMIN3', '宁河区'), ('TOWN', '板桥镇'), ('ADMIN1', '汇'), ('ADMIN3', '通汽配城东区'), ('UNIT', '2排'), ('HOUSE_NO', '8号')]` | adcode=`120117` (`exact_hierarchy`)
- **`[OTHER_SPAN_MISMATCH]` `B1_PREFECTURE/V2_ABBR_OMIT`** (`cn_bench_000135`): `石家庄市高邑县望江中路146号 051330`
  - Gold: `[('ADMIN2', '石家庄市'), ('ADMIN3', '高邑县'), ('ROAD', '望江中路'), ('HOUSE_NO', '146号'), ('POSTCODE', '051330')]` | adcode=`130127` (`exact_hierarchy`)
  - Pred: `[('ADMIN2', '石家庄市'), ('ADMIN3', '高邑县'), ('ROAD', '望江中路'), ('HOUSE_NO', '146号 051330')]` | adcode=`130127` (`exact_hierarchy`)
- **`[OTHER_SPAN_MISMATCH]` `B1_PREFECTURE/V2_ABBR_OMIT`** (`cn_bench_000551`): `冀沧州市东光县银杏西路146号 061600`
  - Gold: `[('ADMIN1', '冀'), ('ADMIN2', '沧州市'), ('ADMIN3', '东光县'), ('ROAD', '银杏西路'), ('HOUSE_NO', '146号'), ('POSTCODE', '061600')]` | adcode=`130923` (`exact_hierarchy`)
  - Pred: `[('ADMIN1', '冀'), ('ADMIN2', '沧州市'), ('ADMIN3', '东光县'), ('ROAD', '银杏西路'), ('HOUSE_NO', '146号 061600')]` | adcode=`130923` (`exact_hierarchy`)
- **`[TOWN_VILLAGE_BOUNDARY]` `B1_PREFECTURE/V5_MARKET_RURAL`** (`cn_bench_000942`): `山西省临汾市尧都区鼓楼西街街道金源商贸城东区2排45号`
  - Gold: `[('ADMIN1', '山西省'), ('ADMIN2', '临汾市'), ('ADMIN3', '尧都区'), ('TOWN', '鼓楼西街街道'), ('POI_NOISE', '金源商贸城'), ('UNIT', '东区2排'), ('HOUSE_NO', '45号')]` | adcode=`141002` (`exact_hierarchy`)
  - Pred: `[('ADMIN1', '山西省'), ('ADMIN2', '临汾市'), ('ADMIN3', '尧都区'), ('TOWN', '鼓楼西街街道'), ('TOWN', '金源商贸城东区'), ('UNIT', '2排'), ('HOUSE_NO', '45号')]` | adcode=`141002` (`exact_hierarchy`)
- **`[CONTACT_OR_NOISE_LEAK]` `B6_COUNTY_CITY/V5_MARKET_RURAL`** (`cn_bench_001029`): `山西省吕梁市汾阳市栗家庄镇智汇产业园区启明大道163号`
  - Gold: `[('ADMIN1', '山西省'), ('ADMIN2', '吕梁市'), ('ADMIN3', '汾阳市'), ('TOWN', '栗家庄镇'), ('POI_NOISE', '智汇产业园区'), ('ROAD', '启明大道'), ('HOUSE_NO', '163号')]` | adcode=`141182` (`exact_hierarchy`)
  - Pred: `[('ADMIN1', '山西省'), ('ADMIN2', '吕梁市'), ('ADMIN3', '汾阳市'), ('TOWN', '栗家庄镇'), ('UNIT', '智'), ('POI_NOISE', '汇产业园区'), ('ROAD', '启明大道'), ('HOUSE_NO', '163号')]` | adcode=`141182` (`exact_hierarchy`)
- **`[TOWN_VILLAGE_BOUNDARY]` `B6_COUNTY_CITY/V5_MARKET_RURAL`** (`cn_bench_001227`): `内蒙古自治区呼伦贝尔市额尔古纳市三河回族乡金源商贸城东区2排45号`
  - Gold: `[('ADMIN1', '内蒙古自治区'), ('ADMIN2', '呼伦贝尔市'), ('ADMIN3', '额尔古纳市'), ('TOWN', '三河回族乡'), ('POI_NOISE', '金源商贸城'), ('UNIT', '东区2排'), ('HOUSE_NO', '45号')]` | adcode=`150784` (`exact_hierarchy`)
  - Pred: `[('ADMIN1', '内蒙古自治区'), ('ADMIN2', '呼伦贝尔市'), ('ADMIN3', '额尔古纳市'), ('TOWN', '三河回族乡'), ('TOWN', '金源商贸城东区'), ('UNIT', '2排'), ('HOUSE_NO', '45号')]` | adcode=`150784` (`exact_hierarchy`)
- **`[CONTACT_OR_NOISE_LEAK]` `B5_MINORITY_SPECIAL/V5_MARKET_RURAL`** (`cn_bench_001275`): `内蒙古自治区乌兰察布市察哈尔右翼中旗库伦苏木云谷高新区永安北路127号`
  - Gold: `[('ADMIN1', '内蒙古自治区'), ('ADMIN2', '乌兰察布市'), ('ADMIN3', '察哈尔右翼中旗'), ('TOWN', '库伦苏木'), ('POI_NOISE', '云谷高新区'), ('ROAD', '永安北路'), ('HOUSE_NO', '127号')]` | adcode=`150927` (`exact_hierarchy`)
  - Pred: `[('ADMIN1', '内蒙古自治区'), ('ADMIN2', '乌兰察布市'), ('ADMIN3', '察哈尔右翼中旗'), ('TOWN', '库伦苏木'), ('ROAD', '永安北路'), ('HOUSE_NO', '127号')]` | adcode=`150927` (`exact_hierarchy`)
- **`[TOWN_VILLAGE_BOUNDARY]` `B6_COUNTY_CITY/V5_MARKET_RURAL`** (`cn_bench_003677`): `江西省吉安市井冈山市新城镇智汇产业园区朝阳北街63号`
  - Gold: `[('ADMIN1', '江西省'), ('ADMIN2', '吉安市'), ('ADMIN3', '井冈山市'), ('TOWN', '新城镇'), ('POI_NOISE', '智汇产业园区'), ('ROAD', '朝阳北街'), ('HOUSE_NO', '63号')]` | adcode=`360881` (`exact_hierarchy`)
  - Pred: `[('ADMIN1', '江西省'), ('ADMIN2', '吉安市'), ('ADMIN3', '井冈山市'), ('TOWN', '新城镇'), ('UNIT', '智'), ('POI_NOISE', '汇产业园区'), ('TOWN', '朝阳北街'), ('HOUSE_NO', '63号')]` | adcode=`360881` (`exact_hierarchy`)
- **`[MINORITY_SUFFIX_SPLIT]` `B5_MINORITY_SPECIAL/V5_MARKET_RURAL`** (`cn_bench_006843`): `四川省阿坝藏族羌族自治州马尔康市马尔康镇兴隆农贸市场东区2排8号`
  - Gold: `[('ADMIN1', '四川省'), ('ADMIN2', '阿坝藏族羌族自治州'), ('ADMIN3', '马尔康市'), ('TOWN', '马尔康镇'), ('POI_NOISE', '兴隆农贸市场'), ('UNIT', '东区2排'), ('HOUSE_NO', '8号')]` | adcode=`513201` (`exact_hierarchy`)
  - Pred: `[('ADMIN1', '四川省'), ('ADMIN2', '阿坝藏族羌族自治州'), ('ADMIN3', '马尔康市'), ('TOWN', '马尔康镇'), ('POI_NOISE', '兴隆农贸市场'), ('ADMIN3', '东区'), ('UNIT', '2排'), ('HOUSE_NO', '8号')]` | adcode=`513201` (`exact_hierarchy`)
- **`[MINORITY_SUFFIX_SPLIT]` `B5_MINORITY_SPECIAL/V5_MARKET_RURAL`** (`cn_bench_007218`): `贵州省黔南布依族苗族自治州福泉市马场坪街道安泰建材市场东区2排45号`
  - Gold: `[('ADMIN1', '贵州省'), ('ADMIN2', '黔南布依族苗族自治州'), ('ADMIN3', '福泉市'), ('TOWN', '马场坪街道'), ('POI_NOISE', '安泰建材市场'), ('UNIT', '东区2排'), ('HOUSE_NO', '45号')]` | adcode=`522702` (`exact_hierarchy`)
  - Pred: `[('ADMIN1', '贵州省'), ('ADMIN2', '黔南布依族苗族自治州'), ('ADMIN3', '福泉市'), ('TOWN', '马场坪街道'), ('POI_NOISE', '安泰建材市场'), ('ADMIN3', '东区'), ('UNIT', '2排'), ('HOUSE_NO', '45号')]` | adcode=`522702` (`exact_hierarchy`)
- **`[MINORITY_SUFFIX_SPLIT]` `B5_MINORITY_SPECIAL/V5_MARKET_RURAL`** (`cn_bench_008454`): `甘肃省甘南藏族自治州碌曲县双岔镇兴隆农贸市场东区2排8号`
  - Gold: `[('ADMIN1', '甘肃省'), ('ADMIN2', '甘南藏族自治州'), ('ADMIN3', '碌曲县'), ('TOWN', '双岔镇'), ('POI_NOISE', '兴隆农贸市场'), ('UNIT', '东区2排'), ('HOUSE_NO', '8号')]` | adcode=`623026` (`exact_hierarchy`)
  - Pred: `[('ADMIN1', '甘肃省'), ('ADMIN2', '甘南藏族自治州'), ('ADMIN3', '碌曲县'), ('TOWN', '双岔镇'), ('POI_NOISE', '兴隆农贸市场'), ('ADMIN3', '东区'), ('UNIT', '2排'), ('HOUSE_NO', '8号')]` | adcode=`623026` (`exact_hierarchy`)
- **`[HOMONYM_MISDISAMBIG]` `B7_HOMONYM/V3_HOMONYM_DISAMBIG`** (`cn_bench_009036`): `城区白桦大道219号 516600`
  - Gold: `[('ADMIN3', '城区'), ('ROAD', '白桦大道'), ('HOUSE_NO', '219号'), ('POSTCODE', '516600')]` | adcode=`441502` (`postcode`)
  - Pred: `[('ROAD', '城区白桦大道'), ('HOUSE_NO', '219号 516600')]` | adcode=`None` (`None`)
