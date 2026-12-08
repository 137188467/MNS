# MNS 2.0 中国全量行政区划地址识别压测报告

- **评测时间**：`2026-12-07T17:04:46.183198+00:00`
- **模型包版本**：`v2.0.0` (`b7d92b8a580ef00c...`)
- **评测切片**：`all`（总样本 **9,166** 条）

## 1. 核心总览指标

| 指标 | 数值 |
|---|---|
| Overall Span Macro-F1 | **69.29%** |
| Full-Address EM | **17.22%** |
| BIOES Legal Rate | **98.66%** |
| Exact Adcode Accuracy (`n=9138`) | **1.72%** |
| Homonym Disambiguation Accuracy (`n=124`) | **22.58%** |
| Ambiguous Honest Abstention Rate (`n=28`) | **25.00%** |
| Step 3 Conflict Rate / Backtrack Rate | `0.64%` / `1.22%` |
| Latency Avg / P50 / P95 / P99 (ms) | `4.944 / 2.218 / 13.342 / 16.573 ms` (`198.8 QPS`) |
| Python ↔ TypeScript 跨端一致率 (`n=200`) | **100.00%** (`200/200`, sig=True) |

## 2. 8 类中国行政形态分桶表现

| 分桶 | 样本数 | Full-EM | Adcode 精确率 | Joint EM+Adcode |
|---|---:|---:|---:|---:|
| `B1_PREFECTURE` | 6246 | 19.79% | 1.20% | 0.82% |
| `B2_MUNICIPALITY` | 258 | 0.00% | 6.20% | 0.00% |
| `B3_DIRECT_TOWN` | 20 | 70.00% | 90.00% | 70.00% |
| `B4_PROV_COUNTY` | 160 | 0.62% | 0.00% | 0.00% |
| `B5_MINORITY_SPECIAL` | 1374 | 0.22% | 0.22% | 0.15% |
| `B6_COUNTY_CITY` | 948 | 22.89% | 1.79% | 0.53% |
| `B7_HOMONYM` | 152 | 69.74% | 23.03% | 17.11% |
| `B8_HK_MO_TW` | 8 | 12.50% | 0.00% | 0.00% |

## 3. 6 类真实业务变体表现

| 变体 | 样本数 | Full-EM | Adcode 精确率 | Joint EM+Adcode |
|---|---:|---:|---:|---:|
| `V1_STANDARD` | 2986 | 18.89% | 1.44% | 1.04% |
| `V2_ABBR_OMIT` | 1528 | 16.30% | 1.24% | 0.65% |
| `V3_HOMONYM_DISAMBIG` | 152 | 69.74% | 23.03% | 17.11% |
| `V4_MULTILINE_FORM` | 1452 | 14.46% | 1.17% | 0.69% |
| `V5_MARKET_RURAL` | 1507 | 19.44% | 1.92% | 0.73% |
| `V6_CONTACT_MASKED_NOISE` | 1541 | 10.12% | 1.36% | 0.65% |

## 4. 13 槽位独立 Precision / Recall / F1 / EM

| 槽位 | Support | Precision | Recall | F1 | Slot EM |
|---|---:|---:|---:|---:|---:|
| `COUNTRY` | 0 | 0.00% | 0.00% | **0.00%** | 0.00% |
| `ADMIN1` | 8410 | 84.74% | 65.74% | **74.04%** | 64.38% |
| `ADMIN2` | 8595 | 54.97% | 68.33% | **60.93%** | 61.71% |
| `ADMIN3` | 9144 | 61.12% | 61.99% | **61.55%** | 53.92% |
| `TOWN` | 7480 | 50.88% | 50.17% | **50.52%** | 41.91% |
| `ROAD` | 8147 | 46.16% | 52.22% | **49.00%** | 46.20% |
| `HOUSE_NO` | 9166 | 91.44% | 94.24% | **92.82%** | 92.74% |
| `UNIT` | 6479 | 95.87% | 99.86% | **97.82%** | 98.36% |
| `POSTCODE` | 2323 | 100.00% | 99.14% | **99.57%** | 99.14% |
| `POI_NOISE` | 2529 | 52.62% | 88.53% | **66.01%** | 71.10% |
| `RECIPIENT` | 2994 | 58.14% | 82.16% | **68.10%** | 71.51% |
| `MOBILE` | 2996 | 78.59% | 99.60% | **87.86%** | 92.22% |
| `LANDLINE` | 62 | 86.11% | 100.00% | **92.54%** | 100.00% |

## 5. 自动错题归因分布（Failure Buckets）

| 归因代码 | 错例数 | 占比 |
|---|---:|---:|
| `TOWN_VILLAGE_BOUNDARY` | 2920 | 32.20% |
| `OTHER_SPAN_MISMATCH` | 2043 | 22.53% |
| `MISSING_ADCODE_IN_REGISTRY` | 1400 | 15.44% |
| `MINORITY_SUFFIX_SPLIT` | 1363 | 15.03% |
| `CONTACT_OR_NOISE_LEAK` | 1140 | 12.57% |
| `HOMONYM_MISDISAMBIG` | 117 | 1.29% |
| `PROVINCIAL_COUNTY_MISTAG` | 85 | 0.94% |

## 6. 分省准确率排名（Worst-10 短板榜）

| 排名 | 省级行政区 | 样本数 | Full-EM | Adcode 精确率 |
|---:|---|---:|---:|---:|
| 1 | 台湾省 | 3 | 0.00% | 0.00% |
| 2 | 新疆维吾尔自治区 | 348 | 0.00% | 0.00% |
| 3 | 澳门特别行政区 | 2 | 0.00% | 0.00% |
| 4 | 北京市 | 52 | 0.00% | 15.38% |
| 5 | 宁夏回族自治区 | 66 | 1.52% | 0.00% |
| 6 | 重庆市 | 116 | 1.72% | 6.03% |
| 7 | 内蒙古自治区 | 328 | 2.13% | 0.00% |
| 8 | 西藏自治区 | 236 | 2.54% | 0.00% |
| 9 | 黑龙江省 | 390 | 2.82% | 1.28% |
| 10 | 天津市 | 52 | 3.85% | 0.00% |

### 全国 34 省完整表现

| 省级行政区 | 样本数 | Full-EM | Adcode 精确率 |
|---|---:|---:|---:|
| 台湾省 | 3 | 0.00% | 0.00% |
| 新疆维吾尔自治区 | 348 | 0.00% | 0.00% |
| 澳门特别行政区 | 2 | 0.00% | 0.00% |
| 北京市 | 52 | 0.00% | 15.38% |
| 宁夏回族自治区 | 66 | 1.52% | 0.00% |
| 重庆市 | 116 | 1.72% | 6.03% |
| 内蒙古自治区 | 328 | 2.13% | 0.00% |
| 西藏自治区 | 236 | 2.54% | 0.00% |
| 黑龙江省 | 390 | 2.82% | 1.28% |
| 天津市 | 52 | 3.85% | 0.00% |
| 广西壮族自治区 | 335 | 5.07% | 0.00% |
| 贵州省 | 266 | 6.77% | 0.00% |
| 上海市 | 52 | 7.69% | 9.62% |
| 青海省 | 137 | 8.03% | 0.00% |
| 甘肃省 | 268 | 10.45% | 1.49% |
| 云南省 | 387 | 11.63% | 0.00% |
| 河北省 | 580 | 13.45% | 1.55% |
| 海南省 | 115 | 15.65% | 3.48% |
| 吉林省 | 215 | 17.67% | 2.33% |
| 河南省 | 547 | 17.73% | 0.91% |
| 四川省 | 551 | 18.15% | 0.54% |
| 江西省 | 302 | 18.21% | 0.00% |
| 安徽省 | 359 | 22.01% | 0.00% |
| 山西省 | 369 | 22.49% | 0.00% |
| 湖南省 | 404 | 22.52% | 1.73% |
| 陕西省 | 325 | 22.77% | 3.38% |
| 福建省 | 256 | 25.00% | 3.91% |
| 山东省 | 459 | 26.58% | 0.44% |
| 湖北省 | 325 | 28.31% | 1.85% |
| 广东省 | 384 | 28.91% | 8.07% |
| 辽宁省 | 310 | 31.61% | 0.00% |
| 浙江省 | 276 | 32.97% | 5.80% |
| 香港特别行政区 | 3 | 33.33% | 0.00% |
| 江苏省 | 320 | 36.25% | 5.94% |

## 7. 典型错例抽样（每类归因前 3 例）

- **`[OTHER_SPAN_MISMATCH]` `B2_MUNICIPALITY/V1_STANDARD`** (`cn_bench_000001`): `北京市东城区崇文门外街道松涛西路94号2栋402室`
  - Gold: `[('ADMIN1', '北京市'), ('ADMIN3', '东城区'), ('TOWN', '崇文门外街道'), ('ROAD', '松涛西路'), ('HOUSE_NO', '94号'), ('UNIT', '2栋402室')]` | adcode=`110101` (`exact_hierarchy`)
  - Pred: `[('ADMIN2', '北京市'), ('ADMIN3', '东城区'), ('TOWN', '崇文门外街道'), ('ROAD', '松涛西路'), ('HOUSE_NO', '94号'), ('UNIT', '2栋402室')]` | adcode=`110100` (`exact_hierarchy`)
- **`[OTHER_SPAN_MISMATCH]` `B2_MUNICIPALITY/V5_MARKET_RURAL`** (`cn_bench_000002`): `北京市东城区崇文门外街道科创工业园区鹤翔北路248号`
  - Gold: `[('ADMIN1', '北京市'), ('ADMIN3', '东城区'), ('TOWN', '崇文门外街道'), ('POI_NOISE', '科创工业园区'), ('ROAD', '鹤翔北路'), ('HOUSE_NO', '248号')]` | adcode=`110101` (`exact_hierarchy`)
  - Pred: `[('ADMIN2', '北京市'), ('ADMIN3', '东城区'), ('TOWN', '崇文门外街道'), ('POI_NOISE', '科创工业园区'), ('ROAD', '鹤翔北路'), ('HOUSE_NO', '248号')]` | adcode=`110100` (`exact_hierarchy`)
- **`[OTHER_SPAN_MISMATCH]` `B2_MUNICIPALITY/V6_CONTACT_MASKED_NOISE`** (`cn_bench_000003`): `潘*墨 700-18926391-1941 北京市东城区崇文门外街道瑞雪大道**号3栋***室（请放门卫）`
  - Gold: `[('RECIPIENT', '潘*墨'), ('MOBILE', '700-18926391-1941'), ('ADMIN1', '北京市'), ('ADMIN3', '东城区'), ('TOWN', '崇文门外街道'), ('ROAD', '瑞雪大道'), ('HOUSE_NO', '**号'), ('UNIT', '3栋***室'), ('POI_NOISE', '（请放门卫）')]` | adcode=`110101` (`exact_hierarchy`)
  - Pred: `[('RECIPIENT', '潘*墨'), ('MOBILE', '700-18926391-1941'), ('ADMIN2', '北京市'), ('ADMIN3', '东城区'), ('TOWN', '崇文门外街道'), ('ROAD', '瑞雪大道'), ('HOUSE_NO', '**号'), ('UNIT', '3栋***室'), ('POI_NOISE', '（请放门卫）')]` | adcode=`110100` (`exact_hierarchy`)
- **`[TOWN_VILLAGE_BOUNDARY]` `B2_MUNICIPALITY/V2_ABBR_OMIT`** (`cn_bench_000015`): `北京石景山区清风东路185号 100043`
  - Gold: `[('ADMIN1', '北京'), ('ADMIN3', '石景山区'), ('ROAD', '清风东路'), ('HOUSE_NO', '185号'), ('POSTCODE', '100043')]` | adcode=`110107` (`exact_hierarchy`)
  - Pred: `[('ADMIN2', '北京'), ('ADMIN3', '石景山区'), ('TOWN', '清风东路'), ('HOUSE_NO', '185号'), ('POSTCODE', '100043')]` | adcode=`110100` (`exact_hierarchy`)
- **`[TOWN_VILLAGE_BOUNDARY]` `B2_MUNICIPALITY/V1_STANDARD`** (`cn_bench_000019`): `北京市门头沟区军庄镇玉兰北街85号3幢2单元502室`
  - Gold: `[('ADMIN1', '北京市'), ('ADMIN3', '门头沟区'), ('TOWN', '军庄镇'), ('ROAD', '玉兰北街'), ('HOUSE_NO', '85号'), ('UNIT', '3幢2单元502室')]` | adcode=`110109` (`exact_hierarchy`)
  - Pred: `[('ADMIN2', '北京市'), ('ADMIN3', '头沟区'), ('TOWN', '军庄镇'), ('TOWN', '玉兰'), ('ROAD', '北街'), ('HOUSE_NO', '85号'), ('UNIT', '3幢2单元502室')]` | adcode=`110100` (`exact_hierarchy`)
- **`[CONTACT_OR_NOISE_LEAK]` `B2_MUNICIPALITY/V6_CONTACT_MASKED_NOISE`** (`cn_bench_000020`): `蒋*志 95013-5426-4843 北京市门头沟区军庄镇瑞雪大道**号3栋***室（请放门卫）`
  - Gold: `[('RECIPIENT', '蒋*志'), ('MOBILE', '95013-5426-4843'), ('ADMIN1', '北京市'), ('ADMIN3', '门头沟区'), ('TOWN', '军庄镇'), ('ROAD', '瑞雪大道'), ('HOUSE_NO', '**号'), ('UNIT', '3栋***室'), ('POI_NOISE', '（请放门卫）')]` | adcode=`110109` (`exact_hierarchy`)
  - Pred: `[('RECIPIENT', '蒋*'), ('MOBILE', '95013-5426-4843'), ('ADMIN2', '北京市'), ('ADMIN3', '头沟区'), ('TOWN', '军庄镇'), ('ROAD', '瑞雪大道'), ('HOUSE_NO', '**号'), ('UNIT', '3栋***室'), ('POI_NOISE', '（请放门卫）')]` | adcode=`110100` (`exact_hierarchy`)
- **`[TOWN_VILLAGE_BOUNDARY]` `B2_MUNICIPALITY/V1_STANDARD`** (`cn_bench_000028`): `北京市顺义区木林镇枫林中路17号11栋203室`
  - Gold: `[('ADMIN1', '北京市'), ('ADMIN3', '顺义区'), ('TOWN', '木林镇'), ('ROAD', '枫林中路'), ('HOUSE_NO', '17号'), ('UNIT', '11栋203室')]` | adcode=`110113` (`exact_hierarchy`)
  - Pred: `[('ADMIN2', '北京市'), ('ADMIN3', '顺义区'), ('TOWN', '木林镇'), ('TOWN', '枫林'), ('ROAD', '中路'), ('HOUSE_NO', '17号'), ('UNIT', '11栋203室')]` | adcode=`110100` (`exact_hierarchy`)
- **`[CONTACT_OR_NOISE_LEAK]` `B2_MUNICIPALITY/V4_MULTILINE_FORM`** (`cn_bench_000030`): `收件人：蔡云舒 / 手机号码：18359069195 / 所在地区：北京市顺义区木林镇 / 详细地址：丹霞东街185号8栋601室`
  - Gold: `[('RECIPIENT', '蔡云舒'), ('MOBILE', '18359069195'), ('ADMIN1', '北京市'), ('ADMIN3', '顺义区'), ('TOWN', '木林镇'), ('ROAD', '丹霞东街'), ('HOUSE_NO', '185号'), ('UNIT', '8栋601室')]` | adcode=`110113` (`exact_hierarchy`)
  - Pred: `[('RECIPIENT', '蔡云舒'), ('MOBILE', '18359069195'), ('ADMIN2', '北京市'), ('ADMIN3', '顺义区'), ('TOWN', '木林镇'), ('MOBILE', '丹'), ('ROAD', '霞东街'), ('HOUSE_NO', '185号'), ('UNIT', '8栋601室')]` | adcode=`110100` (`exact_hierarchy`)
- **`[CONTACT_OR_NOISE_LEAK]` `B2_MUNICIPALITY/V6_CONTACT_MASKED_NOISE`** (`cn_bench_000032`): `肖*宇 700-79342625-3990 北京市昌平区十三陵镇兴业南路**号3栋***室【周末派送】`
  - Gold: `[('RECIPIENT', '肖*宇'), ('MOBILE', '700-79342625-3990'), ('ADMIN1', '北京市'), ('ADMIN3', '昌平区'), ('TOWN', '十三陵镇'), ('ROAD', '兴业南路'), ('HOUSE_NO', '**号'), ('UNIT', '3栋***室'), ('POI_NOISE', '【周末派送】')]` | adcode=`110114` (`exact_hierarchy`)
  - Pred: `[('RECIPIENT', '肖*'), ('MOBILE', '700-79342625-3990'), ('ADMIN2', '北京市'), ('ADMIN3', '昌平区'), ('TOWN', '十三陵镇'), ('ROAD', '业南路'), ('HOUSE_NO', '**号'), ('UNIT', '3栋***室'), ('POI_NOISE', '【周末派送】')]` | adcode=`110100` (`exact_hierarchy`)
- **`[MISSING_ADCODE_IN_REGISTRY]` `B1_PREFECTURE/V1_STANDARD`** (`cn_bench_000172`): `河北省唐山市路北区大里街道博爱大道219号9号楼301室`
  - Gold: `[('ADMIN1', '河北省'), ('ADMIN2', '唐山市'), ('ADMIN3', '路北区'), ('TOWN', '大里街道'), ('ROAD', '博爱大道'), ('HOUSE_NO', '219号'), ('UNIT', '9号楼301室')]` | adcode=`130203` (`exact_hierarchy`)
  - Pred: `[('ADMIN1', '河北省'), ('ADMIN2', '唐山市'), ('ADMIN3', '路北区'), ('TOWN', '大里街道'), ('ROAD', '博爱大道'), ('HOUSE_NO', '219号'), ('UNIT', '9号楼301室')]` | adcode=`130000` (`exact_hierarchy`)
- **`[MISSING_ADCODE_IN_REGISTRY]` `B1_PREFECTURE/V4_MULTILINE_FORM`** (`cn_bench_000174`): `联系人：于静姝 / 联系电话：19112924094 / 省市区：河北省唐山市路北区大里街道 / 收货地址：兴业南路63号B座708室`
  - Gold: `[('RECIPIENT', '于静姝'), ('MOBILE', '19112924094'), ('ADMIN1', '河北省'), ('ADMIN2', '唐山市'), ('ADMIN3', '路北区'), ('TOWN', '大里街道'), ('ROAD', '兴业南路'), ('HOUSE_NO', '63号'), ('UNIT', 'B座708室')]` | adcode=`130203` (`exact_hierarchy`)
  - Pred: `[('RECIPIENT', '于静姝'), ('MOBILE', '19112924094'), ('ADMIN1', '河北省'), ('ADMIN2', '唐山市'), ('ADMIN3', '路北区'), ('TOWN', '大里街道'), ('ROAD', '兴业南路'), ('HOUSE_NO', '63号'), ('UNIT', 'B座708室')]` | adcode=`130000` (`exact_hierarchy`)
- **`[MISSING_ADCODE_IN_REGISTRY]` `B1_PREFECTURE/V2_ABBR_OMIT`** (`cn_bench_000177`): `唐山市古冶区兴业南路358号 063100`
  - Gold: `[('ADMIN2', '唐山市'), ('ADMIN3', '古冶区'), ('ROAD', '兴业南路'), ('HOUSE_NO', '358号'), ('POSTCODE', '063100')]` | adcode=`130204` (`exact_hierarchy`)
  - Pred: `[('ADMIN2', '唐山市'), ('ADMIN3', '古冶区'), ('ROAD', '兴业南路'), ('HOUSE_NO', '358号'), ('POSTCODE', '063100')]` | adcode=`None` (`None`)
- **`[MINORITY_SUFFIX_SPLIT]` `B5_MINORITY_SPECIAL/V1_STANDARD`** (`cn_bench_000235`): `河北省秦皇岛市青龙满族自治县安子岭乡兴业南路127号5栋1103室`
  - Gold: `[('ADMIN1', '河北省'), ('ADMIN2', '秦皇岛市'), ('ADMIN3', '青龙满族自治县'), ('TOWN', '安子岭乡'), ('ROAD', '兴业南路'), ('HOUSE_NO', '127号'), ('UNIT', '5栋1103室')]` | adcode=`130321` (`exact_hierarchy`)
  - Pred: `[('ADMIN1', '河北省'), ('ADMIN2', '秦皇'), ('ADMIN3', '青龙满族'), ('ROAD', '治县安子岭乡兴业南路'), ('HOUSE_NO', '127号'), ('UNIT', '5栋1103室')]` | adcode=`130000` (`exact_hierarchy`)
- **`[MINORITY_SUFFIX_SPLIT]` `B5_MINORITY_SPECIAL/V6_CONTACT_MASKED_NOISE`** (`cn_bench_000236`): `袁*欢 700-52197878-1408 河北省秦皇岛市青龙满族自治县安子岭乡松涛西路**号3栋***室（放驿站）`
  - Gold: `[('RECIPIENT', '袁*欢'), ('MOBILE', '700-52197878-1408'), ('ADMIN1', '河北省'), ('ADMIN2', '秦皇岛市'), ('ADMIN3', '青龙满族自治县'), ('TOWN', '安子岭乡'), ('ROAD', '松涛西路'), ('HOUSE_NO', '**号'), ('UNIT', '3栋***室'), ('POI_NOISE', '（放驿站）')]` | adcode=`130321` (`exact_hierarchy`)
  - Pred: `[('RECIPIENT', '袁*欢'), ('MOBILE', '700-52197878-1408'), ('ADMIN1', '河北省'), ('ADMIN2', '秦皇'), ('ADMIN3', '青龙满族'), ('ROAD', '治县安子岭乡松涛西路'), ('HOUSE_NO', '**号'), ('UNIT', '3栋***室'), ('POI_NOISE', '（放驿站）')]` | adcode=`130000` (`exact_hierarchy`)
- **`[MINORITY_SUFFIX_SPLIT]` `B5_MINORITY_SPECIAL/V4_MULTILINE_FORM`** (`cn_bench_000237`): `联系人：韩明远 / 联系电话：19946711033 / 省市区：河北省秦皇岛市青龙满族自治县安子岭乡 / 收货地址：朝阳北街52号4幢802室`
  - Gold: `[('RECIPIENT', '韩明远'), ('MOBILE', '19946711033'), ('ADMIN1', '河北省'), ('ADMIN2', '秦皇岛市'), ('ADMIN3', '青龙满族自治县'), ('TOWN', '安子岭乡'), ('ROAD', '朝阳北街'), ('HOUSE_NO', '52号'), ('UNIT', '4幢802室')]` | adcode=`130321` (`exact_hierarchy`)
  - Pred: `[('RECIPIENT', '韩明远'), ('MOBILE', '19946711033'), ('ADMIN1', '河北省'), ('ADMIN2', '秦皇'), ('ADMIN3', '青龙满族'), ('ADMIN3', '治县'), ('ADMIN2', '安子'), ('TOWN', '岭乡'), ('ROAD', '朝阳北街'), ('HOUSE_NO', '52号'), ('UNIT', '4幢802室')]` | adcode=`130000` (`exact_hierarchy`)
- **`[PROVINCIAL_COUNTY_MISTAG]` `B4_PROV_COUNTY/V1_STANDARD`** (`cn_bench_004771`): `河南省济源市济源市下冶镇丹霞东街52号5栋1103室`
  - Gold: `[('ADMIN1', '河南省'), ('ADMIN3', '济源市'), ('TOWN', '济源市下冶镇'), ('ROAD', '丹霞东街'), ('HOUSE_NO', '52号'), ('UNIT', '5栋1103室')]` | adcode=`419001` (`exact_hierarchy`)
  - Pred: `[('ADMIN1', '河南省'), ('ADMIN2', '济源市'), ('ADMIN3', '济源市'), ('TOWN', '下冶镇'), ('MOBILE', '丹'), ('ROAD', '霞东街'), ('HOUSE_NO', '52号'), ('UNIT', '5栋1103室')]` | adcode=`410000` (`exact_hierarchy`)
- **`[PROVINCIAL_COUNTY_MISTAG]` `B4_PROV_COUNTY/V4_MULTILINE_FORM`** (`cn_bench_004773`): `收件人：董文博 / 手机号码：17668802874 / 所在地区：河南省济源市济源市下冶镇 / 详细地址：望江中路63号3幢2单元502室`
  - Gold: `[('RECIPIENT', '董文博'), ('MOBILE', '17668802874'), ('ADMIN1', '河南省'), ('ADMIN3', '济源市'), ('TOWN', '济源市下冶镇'), ('ROAD', '望江中路'), ('HOUSE_NO', '63号'), ('UNIT', '3幢2单元502室')]` | adcode=`419001` (`exact_hierarchy`)
  - Pred: `[('RECIPIENT', '董文博'), ('MOBILE', '17668802874'), ('ADMIN1', '河南省'), ('ADMIN2', '济源市'), ('ADMIN3', '济源市'), ('TOWN', '下冶镇'), ('ROAD', '江中路'), ('HOUSE_NO', '63号'), ('UNIT', '3幢2单元502室')]` | adcode=`410000` (`exact_hierarchy`)
- **`[PROVINCIAL_COUNTY_MISTAG]` `B4_PROV_COUNTY/V5_MARKET_RURAL`** (`cn_bench_004774`): `河南省济源市济源市王屋镇幸福村5组53号`
  - Gold: `[('ADMIN1', '河南省'), ('ADMIN3', '济源市'), ('TOWN', '济源市王屋镇'), ('TOWN', '幸福村'), ('HOUSE_NO', '5组53号')]` | adcode=`419001` (`exact_hierarchy`)
  - Pred: `[('ADMIN1', '河南省'), ('ADMIN2', '济源市'), ('ADMIN3', '济源市'), ('TOWN', '王屋镇'), ('POI_NOISE', '幸福村5'), ('HOUSE_NO', '53号')]` | adcode=`410000` (`exact_hierarchy`)
- **`[HOMONYM_MISDISAMBIG]` `B7_HOMONYM/V3_HOMONYM_DISAMBIG`** (`cn_bench_009012`): `向阳区丹霞东街112号 154100`
  - Gold: `[('ADMIN3', '向阳区'), ('ROAD', '丹霞东街'), ('HOUSE_NO', '112号'), ('POSTCODE', '154100')]` | adcode=`230402` (`postcode`)
  - Pred: `[('ADMIN3', '向阳区'), ('ROAD', '丹霞东街'), ('HOUSE_NO', '112号'), ('POSTCODE', '154100')]` | adcode=`None` (`None`)
- **`[HOMONYM_MISDISAMBIG]` `B7_HOMONYM/V3_HOMONYM_DISAMBIG`** (`cn_bench_009013`): `向阳区丹霞东街112号 0468-46769772`
  - Gold: `[('ADMIN3', '向阳区'), ('ROAD', '丹霞东街'), ('HOUSE_NO', '112号'), ('LANDLINE', '0468-46769772')]` | adcode=`230402` (`landline_area_code`)
  - Pred: `[('ADMIN3', '向阳区'), ('ROAD', '丹霞东街'), ('HOUSE_NO', '112号'), ('LANDLINE', '0468-46769772')]` | adcode=`None` (`None`)
- **`[HOMONYM_MISDISAMBIG]` `B7_HOMONYM/V3_HOMONYM_DISAMBIG`** (`cn_bench_009014`): `向阳区桂花南街185号 154000`
  - Gold: `[('ADMIN3', '向阳区'), ('ROAD', '桂花南街'), ('HOUSE_NO', '185号'), ('POSTCODE', '154000')]` | adcode=`230803` (`postcode`)
  - Pred: `[('ADMIN3', '向阳区'), ('ROAD', '桂花南街'), ('HOUSE_NO', '185号'), ('POSTCODE', '154000')]` | adcode=`None` (`None`)
