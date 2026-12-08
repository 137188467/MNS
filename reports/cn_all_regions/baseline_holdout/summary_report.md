# MNS 2.0 中国全量行政区划地址识别压测报告

- **评测时间**：`2026-12-07T17:06:23.038506+00:00`
- **模型包版本**：`v2.0.0` (`b7d92b8a580ef00c...`)
- **评测切片**：`holdout`（总样本 **1,835** 条）

## 1. 核心总览指标

| 指标 | 数值 |
|---|---|
| Overall Span Macro-F1 | **69.71%** |
| Full-Address EM | **20.27%** |
| BIOES Legal Rate | **99.02%** |
| Exact Adcode Accuracy (`n=1807`) | **1.83%** |
| Homonym Disambiguation Accuracy (`n=24`) | **16.67%** |
| Ambiguous Honest Abstention Rate (`n=28`) | **25.00%** |
| Step 3 Conflict Rate / Backtrack Rate | `0.44%` / `1.25%` |
| Latency Avg / P50 / P95 / P99 (ms) | `4.935 / 2.254 / 13.746 / 16.188 ms` (`198.9 QPS`) |

## 2. 8 类中国行政形态分桶表现

| 分桶 | 样本数 | Full-EM | Adcode 精确率 | Joint EM+Adcode |
|---|---:|---:|---:|---:|
| `B1_PREFECTURE` | 1218 | 20.20% | 1.15% | 0.74% |
| `B2_MUNICIPALITY` | 42 | 54.76% | 14.29% | 14.29% |
| `B3_DIRECT_TOWN` | 10 | 80.00% | 90.00% | 80.00% |
| `B4_PROV_COUNTY` | 25 | 0.00% | 0.00% | 0.00% |
| `B5_MINORITY_SPECIAL` | 267 | 0.00% | 0.00% | 0.00% |
| `B6_COUNTY_CITY` | 213 | 28.64% | 0.00% | 0.00% |
| `B7_HOMONYM` | 52 | 63.46% | 21.15% | 13.46% |
| `B8_HK_MO_TW` | 8 | 12.50% | 0.00% | 0.00% |

## 3. 6 类真实业务变体表现

| 变体 | 样本数 | Full-EM | Adcode 精确率 | Joint EM+Adcode |
|---|---:|---:|---:|---:|
| `V1_STANDARD` | 595 | 21.85% | 1.51% | 1.34% |
| `V2_ABBR_OMIT` | 291 | 20.27% | 1.72% | 1.72% |
| `V3_HOMONYM_DISAMBIG` | 52 | 63.46% | 21.15% | 13.46% |
| `V4_MULTILINE_FORM` | 314 | 16.24% | 1.27% | 1.27% |
| `V5_MARKET_RURAL` | 290 | 22.07% | 2.41% | 1.38% |
| `V6_CONTACT_MASKED_NOISE` | 293 | 11.95% | 1.37% | 0.68% |

## 4. 13 槽位独立 Precision / Recall / F1 / EM

| 槽位 | Support | Precision | Recall | F1 | Slot EM |
|---|---:|---:|---:|---:|---:|
| `COUNTRY` | 0 | 0.00% | 0.00% | **0.00%** | 0.00% |
| `ADMIN1` | 1615 | 84.08% | 68.67% | **75.60%** | 66.56% |
| `ADMIN2` | 1757 | 56.97% | 69.10% | **62.45%** | 61.58% |
| `ADMIN3` | 1823 | 61.36% | 62.21% | **61.78%** | 55.68% |
| `TOWN` | 1486 | 49.56% | 49.94% | **49.75%** | 42.73% |
| `ROAD` | 1640 | 47.26% | 53.11% | **50.01%** | 47.13% |
| `HOUSE_NO` | 1835 | 92.21% | 94.77% | **93.47%** | 93.30% |
| `UNIT` | 1305 | 96.65% | 99.62% | **98.11%** | 98.39% |
| `POSTCODE` | 460 | 100.00% | 98.48% | **99.23%** | 98.48% |
| `POI_NOISE` | 491 | 53.49% | 89.00% | **66.82%** | 71.49% |
| `RECIPIENT` | 608 | 58.25% | 84.21% | **68.86%** | 69.57% |
| `MOBILE` | 610 | 78.78% | 99.18% | **87.81%** | 90.00% |
| `LANDLINE` | 12 | 85.71% | 100.00% | **92.31%** | 100.00% |

## 5. 自动错题归因分布（Failure Buckets）

| 归因代码 | 错例数 | 占比 |
|---|---:|---:|
| `TOWN_VILLAGE_BOUNDARY` | 570 | 31.58% |
| `OTHER_SPAN_MISMATCH` | 374 | 20.72% |
| `MISSING_ADCODE_IN_REGISTRY` | 316 | 17.51% |
| `MINORITY_SUFFIX_SPLIT` | 266 | 14.74% |
| `CONTACT_OR_NOISE_LEAK` | 225 | 12.47% |
| `HOMONYM_MISDISAMBIG` | 41 | 2.27% |
| `PROVINCIAL_COUNTY_MISTAG` | 13 | 0.72% |

## 6. 分省准确率排名（Worst-10 短板榜）

| 排名 | 省级行政区 | 样本数 | Full-EM | Adcode 精确率 |
|---:|---|---:|---:|---:|
| 1 | 台湾省 | 3 | 0.00% | 0.00% |
| 2 | 新疆维吾尔自治区 | 45 | 0.00% | 0.00% |
| 3 | 澳门特别行政区 | 2 | 0.00% | 0.00% |
| 4 | 西藏自治区 | 33 | 0.00% | 0.00% |
| 5 | 青海省 | 27 | 0.00% | 0.00% |
| 6 | 广西壮族自治区 | 84 | 2.38% | 0.00% |
| 7 | 黑龙江省 | 70 | 2.86% | 0.00% |
| 8 | 内蒙古自治区 | 89 | 3.37% | 0.00% |
| 9 | 宁夏回族自治区 | 12 | 8.33% | 0.00% |
| 10 | 甘肃省 | 56 | 8.93% | 0.00% |

### 全国 34 省完整表现

| 省级行政区 | 样本数 | Full-EM | Adcode 精确率 |
|---|---:|---:|---:|
| 台湾省 | 3 | 0.00% | 0.00% |
| 新疆维吾尔自治区 | 45 | 0.00% | 0.00% |
| 澳门特别行政区 | 2 | 0.00% | 0.00% |
| 西藏自治区 | 33 | 0.00% | 0.00% |
| 青海省 | 27 | 0.00% | 0.00% |
| 广西壮族自治区 | 84 | 2.38% | 0.00% |
| 黑龙江省 | 70 | 2.86% | 0.00% |
| 内蒙古自治区 | 89 | 3.37% | 0.00% |
| 宁夏回族自治区 | 12 | 8.33% | 0.00% |
| 甘肃省 | 56 | 8.93% | 0.00% |
| 贵州省 | 53 | 11.32% | 0.00% |
| 江西省 | 66 | 13.64% | 0.00% |
| 安徽省 | 65 | 13.85% | 0.00% |
| 云南省 | 57 | 14.04% | 0.00% |
| 湖北省 | 32 | 15.62% | 0.00% |
| 河南省 | 120 | 15.83% | 0.00% |
| 海南省 | 31 | 16.13% | 12.90% |
| 河北省 | 145 | 16.55% | 3.45% |
| 吉林省 | 30 | 16.67% | 0.00% |
| 四川省 | 120 | 19.17% | 0.00% |
| 陕西省 | 51 | 27.45% | 0.00% |
| 山西省 | 81 | 29.63% | 0.00% |
| 湖南省 | 87 | 29.89% | 2.30% |
| 辽宁省 | 66 | 30.30% | 0.00% |
| 上海市 | 3 | 33.33% | 0.00% |
| 山东省 | 75 | 33.33% | 0.00% |
| 浙江省 | 48 | 33.33% | 0.00% |
| 重庆市 | 9 | 33.33% | 0.00% |
| 香港特别行政区 | 3 | 33.33% | 0.00% |
| 广东省 | 108 | 36.11% | 10.19% |
| 福建省 | 41 | 36.59% | 0.00% |
| 江苏省 | 63 | 39.68% | 4.76% |
| 天津市 | 15 | 40.00% | 0.00% |
| 北京市 | 17 | 76.47% | 47.06% |

## 7. 典型错例抽样（每类归因前 3 例）

- **`[MISSING_ADCODE_IN_REGISTRY]` `B2_MUNICIPALITY/V1_STANDARD`** (`cn_bench_000001`): `北京市东城区崇文门外街道松涛西路94号2栋402室`
  - Gold: `[('ADMIN2', '北京市'), ('ADMIN3', '东城区'), ('TOWN', '崇文门外街道'), ('ROAD', '松涛西路'), ('HOUSE_NO', '94号'), ('UNIT', '2栋402室')]` | adcode=`110101` (`exact_hierarchy`)
  - Pred: `[('ADMIN2', '北京市'), ('ADMIN3', '东城区'), ('TOWN', '崇文门外街道'), ('ROAD', '松涛西路'), ('HOUSE_NO', '94号'), ('UNIT', '2栋402室')]` | adcode=`110100` (`exact_hierarchy`)
- **`[MISSING_ADCODE_IN_REGISTRY]` `B2_MUNICIPALITY/V5_MARKET_RURAL`** (`cn_bench_000002`): `北京市东城区崇文门外街道科创工业园区鹤翔北路248号`
  - Gold: `[('ADMIN2', '北京市'), ('ADMIN3', '东城区'), ('TOWN', '崇文门外街道'), ('POI_NOISE', '科创工业园区'), ('ROAD', '鹤翔北路'), ('HOUSE_NO', '248号')]` | adcode=`110101` (`exact_hierarchy`)
  - Pred: `[('ADMIN2', '北京市'), ('ADMIN3', '东城区'), ('TOWN', '崇文门外街道'), ('POI_NOISE', '科创工业园区'), ('ROAD', '鹤翔北路'), ('HOUSE_NO', '248号')]` | adcode=`110100` (`exact_hierarchy`)
- **`[MISSING_ADCODE_IN_REGISTRY]` `B2_MUNICIPALITY/V6_CONTACT_MASKED_NOISE`** (`cn_bench_000003`): `潘*墨 700-18926391-1941 北京市东城区崇文门外街道瑞雪大道**号3栋***室（请放门卫）`
  - Gold: `[('RECIPIENT', '潘*墨'), ('MOBILE', '700-18926391-1941'), ('ADMIN2', '北京市'), ('ADMIN3', '东城区'), ('TOWN', '崇文门外街道'), ('ROAD', '瑞雪大道'), ('HOUSE_NO', '**号'), ('UNIT', '3栋***室'), ('POI_NOISE', '（请放门卫）')]` | adcode=`110101` (`exact_hierarchy`)
  - Pred: `[('RECIPIENT', '潘*墨'), ('MOBILE', '700-18926391-1941'), ('ADMIN2', '北京市'), ('ADMIN3', '东城区'), ('TOWN', '崇文门外街道'), ('ROAD', '瑞雪大道'), ('HOUSE_NO', '**号'), ('UNIT', '3栋***室'), ('POI_NOISE', '（请放门卫）')]` | adcode=`110100` (`exact_hierarchy`)
- **`[TOWN_VILLAGE_BOUNDARY]` `B2_MUNICIPALITY/V1_STANDARD`** (`cn_bench_000046`): `北京市延庆区珍珠泉乡永安北路94号2栋402室 102100`
  - Gold: `[('ADMIN2', '北京市'), ('ADMIN3', '延庆区'), ('TOWN', '珍珠泉乡'), ('ROAD', '永安北路'), ('HOUSE_NO', '94号'), ('UNIT', '2栋402室'), ('POSTCODE', '102100')]` | adcode=`110119` (`exact_hierarchy`)
  - Pred: `[('ADMIN2', '北京市'), ('ADMIN3', '延庆区'), ('ROAD', '珍珠泉乡'), ('ROAD', '永安北路'), ('HOUSE_NO', '94号'), ('UNIT', '2栋402室'), ('POSTCODE', '102100')]` | adcode=`110100` (`exact_hierarchy`)
- **`[TOWN_VILLAGE_BOUNDARY]` `B2_MUNICIPALITY/V6_CONTACT_MASKED_NOISE`** (`cn_bench_000048`): `潘*墨 700-83428108-8323 北京市延庆区珍珠泉乡紫荆南路**号3栋***室（放驿站）`
  - Gold: `[('RECIPIENT', '潘*墨'), ('MOBILE', '700-83428108-8323'), ('ADMIN2', '北京市'), ('ADMIN3', '延庆区'), ('TOWN', '珍珠泉乡'), ('ROAD', '紫荆南路'), ('HOUSE_NO', '**号'), ('UNIT', '3栋***室'), ('POI_NOISE', '（放驿站）')]` | adcode=`110119` (`exact_hierarchy`)
  - Pred: `[('RECIPIENT', '潘*墨'), ('MOBILE', '700-83428108-8323'), ('ADMIN2', '北京市'), ('ADMIN3', '延庆区'), ('ROAD', '珍珠泉乡紫荆南路'), ('HOUSE_NO', '**号'), ('UNIT', '3栋***室'), ('POI_NOISE', '（放驿站）')]` | adcode=`110100` (`exact_hierarchy`)
- **`[TOWN_VILLAGE_BOUNDARY]` `B2_MUNICIPALITY/V1_STANDARD`** (`cn_bench_000076`): `天津市北辰区双口镇梧桐北路275号3幢2单元502室`
  - Gold: `[('ADMIN2', '天津市'), ('ADMIN3', '北辰区'), ('TOWN', '双口镇'), ('ROAD', '梧桐北路'), ('HOUSE_NO', '275号'), ('UNIT', '3幢2单元502室')]` | adcode=`120113` (`exact_hierarchy`)
  - Pred: `[('ADMIN2', '天津市'), ('ADMIN3', '北辰区'), ('TOWN', '双口镇梧'), ('ROAD', '北路'), ('HOUSE_NO', '275号'), ('UNIT', '3幢2单元502室')]` | adcode=`120100` (`exact_hierarchy`)
- **`[CONTACT_OR_NOISE_LEAK]` `B2_MUNICIPALITY/V6_CONTACT_MASKED_NOISE`** (`cn_bench_000077`): `蒋*志 95013-9318-7805 天津市北辰区双口镇锦绣南街**号3栋***室【周末派送】`
  - Gold: `[('RECIPIENT', '蒋*志'), ('MOBILE', '95013-9318-7805'), ('ADMIN2', '天津市'), ('ADMIN3', '北辰区'), ('TOWN', '双口镇'), ('ROAD', '锦绣南街'), ('HOUSE_NO', '**号'), ('UNIT', '3栋***室'), ('POI_NOISE', '【周末派送】')]` | adcode=`120113` (`exact_hierarchy`)
  - Pred: `[('RECIPIENT', '蒋*'), ('MOBILE', '95013-9318-7805'), ('ADMIN2', '天津市'), ('ADMIN3', '北辰区'), ('TOWN', '双口镇'), ('ROAD', '南街'), ('HOUSE_NO', '**号'), ('UNIT', '3栋***室'), ('POI_NOISE', '【周末派送】')]` | adcode=`120100` (`exact_hierarchy`)
- **`[OTHER_SPAN_MISMATCH]` `B2_MUNICIPALITY/V2_ABBR_OMIT`** (`cn_bench_000080`): `天津武清区紫荆南路94号 301700`
  - Gold: `[('ADMIN2', '天津'), ('ADMIN3', '武清区'), ('ROAD', '紫荆南路'), ('HOUSE_NO', '94号'), ('POSTCODE', '301700')]` | adcode=`120114` (`exact_hierarchy`)
  - Pred: `[('RECIPIENT', '天津'), ('ADMIN3', '武清区'), ('ROAD', '紫荆南路'), ('HOUSE_NO', '94号'), ('POSTCODE', '301700')]` | adcode=`None` (`None`)
- **`[OTHER_SPAN_MISMATCH]` `B2_MUNICIPALITY/V6_CONTACT_MASKED_NOISE`** (`cn_bench_000086`): `袁*欢 133****5731 天津市滨海新区杭州道街道永安北路**号3栋***室（放驿站）`
  - Gold: `[('RECIPIENT', '袁*欢'), ('MOBILE', '133****5731'), ('ADMIN2', '天津市'), ('ADMIN3', '滨海新区'), ('TOWN', '杭州道街道'), ('ROAD', '永安北路'), ('HOUSE_NO', '**号'), ('UNIT', '3栋***室'), ('POI_NOISE', '（放驿站）')]` | adcode=`120116` (`exact_hierarchy`)
  - Pred: `[('RECIPIENT', '袁*欢'), ('MOBILE', '133****5731'), ('ADMIN2', '津市'), ('ADMIN3', '滨海新区'), ('TOWN', '杭州道街道'), ('ROAD', '永安北路'), ('HOUSE_NO', '**号'), ('UNIT', '3栋***室'), ('POI_NOISE', '（放驿站）')]` | adcode=`None` (`None`)
- **`[OTHER_SPAN_MISMATCH]` `B2_MUNICIPALITY/V6_CONTACT_MASKED_NOISE`** (`cn_bench_000089`): `袁*欢 700-74843404-6905 天津市宁河区板桥镇云杉西街**号3栋***室【周末派送】`
  - Gold: `[('RECIPIENT', '袁*欢'), ('MOBILE', '700-74843404-6905'), ('ADMIN2', '天津市'), ('ADMIN3', '宁河区'), ('TOWN', '板桥镇'), ('ROAD', '云杉西街'), ('HOUSE_NO', '**号'), ('UNIT', '3栋***室'), ('POI_NOISE', '【周末派送】')]` | adcode=`120117` (`exact_hierarchy`)
  - Pred: `[('RECIPIENT', '袁*欢'), ('MOBILE', '700-74843404-6905'), ('ADMIN2', '津市'), ('ADMIN3', '宁河区'), ('TOWN', '板桥镇'), ('ROAD', '杉西街'), ('HOUSE_NO', '**号'), ('UNIT', '3栋***室'), ('POI_NOISE', '【周末派送】')]` | adcode=`None` (`None`)
- **`[CONTACT_OR_NOISE_LEAK]` `B1_PREFECTURE/V4_MULTILINE_FORM`** (`cn_bench_000101`): `收件人：曹景行 / 手机号码：13585290335 / 所在地区：河北省石家庄市桥西区红旗街道 / 详细地址：博爱大道185号11栋203室`
  - Gold: `[('RECIPIENT', '曹景行'), ('MOBILE', '13585290335'), ('ADMIN1', '河北省'), ('ADMIN2', '石家庄市'), ('ADMIN3', '桥西区'), ('TOWN', '红旗街道'), ('ROAD', '博爱大道'), ('HOUSE_NO', '185号'), ('UNIT', '11栋203室')]` | adcode=`130104` (`exact_hierarchy`)
  - Pred: `[('RECIPIENT', '曹景行'), ('MOBILE', '13585290335'), ('ADMIN1', '河北省'), ('RECIPIENT', '石家'), ('ADMIN2', '庄市'), ('ADMIN3', '桥西区'), ('TOWN', '红旗街道'), ('ROAD', '博爱大道'), ('HOUSE_NO', '185号'), ('UNIT', '11栋203室')]` | adcode=`130000` (`exact_hierarchy`)
- **`[CONTACT_OR_NOISE_LEAK]` `B1_PREFECTURE/V6_CONTACT_MASKED_NOISE`** (`cn_bench_000120`): `韩*远 138****7571 河北省石家庄市栾城区栾城镇朝阳北街**号3栋***室（放驿站）`
  - Gold: `[('RECIPIENT', '韩*远'), ('MOBILE', '138****7571'), ('ADMIN1', '河北省'), ('ADMIN2', '石家庄市'), ('ADMIN3', '栾城区'), ('TOWN', '栾城镇'), ('ROAD', '朝阳北街'), ('HOUSE_NO', '**号'), ('UNIT', '3栋***室'), ('POI_NOISE', '（放驿站）')]` | adcode=`130111` (`exact_hierarchy`)
  - Pred: `[('RECIPIENT', '韩*'), ('MOBILE', '138****7571'), ('ADMIN1', '河北省'), ('RECIPIENT', '石家'), ('ADMIN2', '庄市'), ('ADMIN3', '栾城区'), ('TOWN', '栾城镇'), ('POI_NOISE', '朝阳'), ('ROAD', '北街'), ('HOUSE_NO', '**号'), ('UNIT', '3栋***室'), ('POI_NOISE', '（放驿站）')]` | adcode=`130000` (`exact_hierarchy`)
- **`[MINORITY_SUFFIX_SPLIT]` `B5_MINORITY_SPECIAL/V1_STANDARD`** (`cn_bench_000571`): `河北省沧州市孟村回族自治县牛进庄乡翠竹东街185号9号楼301室 061400`
  - Gold: `[('ADMIN1', '河北省'), ('ADMIN2', '沧州市'), ('ADMIN3', '孟村回族自治县'), ('TOWN', '牛进庄乡'), ('ROAD', '翠竹东街'), ('HOUSE_NO', '185号'), ('UNIT', '9号楼301室'), ('POSTCODE', '061400')]` | adcode=`130930` (`exact_hierarchy`)
  - Pred: `[('ADMIN1', '河北省'), ('ADMIN2', '沧州市'), ('RECIPIENT', '孟村回'), ('ADMIN2', '族自'), ('ADMIN3', '治县'), ('ROAD', '牛进庄乡'), ('TOWN', '竹东街'), ('HOUSE_NO', '185号'), ('UNIT', '9号楼301室'), ('POSTCODE', '061400')]` | adcode=`130900` (`exact_hierarchy`)
- **`[MINORITY_SUFFIX_SPLIT]` `B5_MINORITY_SPECIAL/V6_CONTACT_MASKED_NOISE`** (`cn_bench_000572`): `曹*行 18510255076转1858 河北省沧州市孟村回族自治县牛进庄乡翠竹东街**号3栋***室（放驿站）`
  - Gold: `[('RECIPIENT', '曹*行'), ('MOBILE', '18510255076转1858'), ('ADMIN1', '河北省'), ('ADMIN2', '沧州市'), ('ADMIN3', '孟村回族自治县'), ('TOWN', '牛进庄乡'), ('ROAD', '翠竹东街'), ('HOUSE_NO', '**号'), ('UNIT', '3栋***室'), ('POI_NOISE', '（放驿站）')]` | adcode=`130930` (`exact_hierarchy`)
  - Pred: `[('RECIPIENT', '曹*行'), ('MOBILE', '18510255076转1858'), ('ADMIN1', '河北省'), ('ADMIN2', '沧州市'), ('RECIPIENT', '孟村回'), ('ADMIN2', '族自'), ('ADMIN3', '治县'), ('ROAD', '牛进庄乡'), ('TOWN', '竹东街'), ('HOUSE_NO', '**号'), ('UNIT', '3栋***室'), ('POI_NOISE', '（放驿站）')]` | adcode=`130900` (`exact_hierarchy`)
- **`[MINORITY_SUFFIX_SPLIT]` `B5_MINORITY_SPECIAL/V2_ABBR_OMIT`** (`cn_bench_000573`): `冀沧州市孟村回族自治县翠竹东街219号 061400`
  - Gold: `[('ADMIN1', '冀'), ('ADMIN2', '沧州市'), ('ADMIN3', '孟村回族自治县'), ('ROAD', '翠竹东街'), ('HOUSE_NO', '219号'), ('POSTCODE', '061400')]` | adcode=`130930` (`exact_hierarchy`)
  - Pred: `[('ADMIN2', '沧州市'), ('RECIPIENT', '孟村回'), ('ADMIN2', '族自'), ('ADMIN3', '治县'), ('TOWN', '竹东街'), ('HOUSE_NO', '219号'), ('POSTCODE', '061400')]` | adcode=`130900` (`exact_hierarchy`)
- **`[PROVINCIAL_COUNTY_MISTAG]` `B4_PROV_COUNTY/V1_STANDARD`** (`cn_bench_005084`): `湖北省潜江市龙湾镇金桂中街17号2栋402室`
  - Gold: `[('ADMIN1', '湖北省'), ('ADMIN3', '潜江市'), ('TOWN', '龙湾镇'), ('ROAD', '金桂中街'), ('HOUSE_NO', '17号'), ('UNIT', '2栋402室')]` | adcode=`429005` (`exact_hierarchy`)
  - Pred: `[('ADMIN1', '湖北省'), ('ADMIN2', '潜江市'), ('MOBILE', '龙'), ('TOWN', '湾镇'), ('ROAD', '金桂中街'), ('HOUSE_NO', '17号'), ('UNIT', '2栋402室')]` | adcode=`420000` (`exact_hierarchy`)
- **`[PROVINCIAL_COUNTY_MISTAG]` `B4_PROV_COUNTY/V2_ABBR_OMIT`** (`cn_bench_005085`): `湖北潜江市永安北路85号 433100`
  - Gold: `[('ADMIN1', '湖北'), ('ADMIN3', '潜江市'), ('ROAD', '永安北路'), ('HOUSE_NO', '85号'), ('POSTCODE', '433100')]` | adcode=`429005` (`exact_hierarchy`)
  - Pred: `[('ADMIN1', '湖北'), ('ADMIN2', '潜江市'), ('ROAD', '永安北路'), ('HOUSE_NO', '85号'), ('POSTCODE', '433100')]` | adcode=`420000` (`exact_hierarchy`)
- **`[PROVINCIAL_COUNTY_MISTAG]` `B4_PROV_COUNTY/V4_MULTILINE_FORM`** (`cn_bench_005086`): `收件人：邓秋实 / 手机号码：19166583635 / 所在地区：湖北省潜江市龙湾镇 / 详细地址：博爱大道17号A座1405室`
  - Gold: `[('RECIPIENT', '邓秋实'), ('MOBILE', '19166583635'), ('ADMIN1', '湖北省'), ('ADMIN3', '潜江市'), ('TOWN', '龙湾镇'), ('ROAD', '博爱大道'), ('HOUSE_NO', '17号'), ('UNIT', 'A座1405室')]` | adcode=`429005` (`exact_hierarchy`)
  - Pred: `[('RECIPIENT', '邓秋实'), ('MOBILE', '19166583635'), ('ADMIN1', '湖北省'), ('ADMIN2', '潜江市'), ('TOWN', '龙湾镇'), ('TOWN', '博'), ('ROAD', '爱大道'), ('HOUSE_NO', '17号'), ('UNIT', 'A座1405室')]` | adcode=`420000` (`exact_hierarchy`)
- **`[HOMONYM_MISDISAMBIG]` `B7_HOMONYM/V3_HOMONYM_DISAMBIG`** (`cn_bench_009014`): `向阳区桂花南街185号 154000`
  - Gold: `[('ADMIN3', '向阳区'), ('ROAD', '桂花南街'), ('HOUSE_NO', '185号'), ('POSTCODE', '154000')]` | adcode=`230803` (`postcode`)
  - Pred: `[('ADMIN3', '向阳区'), ('ROAD', '桂花南街'), ('HOUSE_NO', '185号'), ('POSTCODE', '154000')]` | adcode=`None` (`None`)
- **`[HOMONYM_MISDISAMBIG]` `B7_HOMONYM/V3_HOMONYM_DISAMBIG`** (`cn_bench_009015`): `向阳区桂花南街185号 0454-57495494`
  - Gold: `[('ADMIN3', '向阳区'), ('ROAD', '桂花南街'), ('HOUSE_NO', '185号'), ('LANDLINE', '0454-57495494')]` | adcode=`230803` (`landline_area_code`)
  - Pred: `[('ADMIN3', '向阳区'), ('ROAD', '桂花南街'), ('HOUSE_NO', '185号'), ('LANDLINE', '0454-57495494')]` | adcode=`None` (`None`)
- **`[HOMONYM_MISDISAMBIG]` `B7_HOMONYM/V3_HOMONYM_DISAMBIG`** (`cn_bench_009016`): `向阳区海棠大街219号`
  - Gold: `[('ADMIN3', '向阳区'), ('ROAD', '海棠大街'), ('HOUSE_NO', '219号')]` | adcode=`None` (`ambiguous`)
  - Pred: `[('ADMIN3', '向阳区'), ('ROAD', '海棠大街'), ('HOUSE_NO', '219号')]` | adcode=`None` (`None`)
