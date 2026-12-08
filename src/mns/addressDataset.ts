import { AddressGazetteer, loadAddressGazetteer } from './addressGazetteer';
import {
  AddressEvalReport,
  AddressExample,
  AddressSlot,
  AddressSpan,
  ScriptLabel,
  evaluateAddressPredictions,
  spansToBioes,
  tokenizeAddress,
} from './addressSchema';
import {
  isLegalBioesEnd,
  isLegalBioesStart,
  isLegalBioesTransition,
} from './addressTagger';
import { createSeededRng } from './mlp';

export type AddressSplitName = 'train' | 'calibration' | 'holdout';

export interface AddressDatasetRecord {
  example: AddressExample;
  split: AddressSplitName;
  regime: string;
  cityDistrictKey: string;
  roadKey: string;
  hasNoise: boolean;
  hasTypo: boolean;
  subParts?: Record<string, string>;
  maskedFields?: string[];
}

export interface PoisonedAddressRecord {
  text: string;
  script: ScriptLabel;
  attackType: 'label_flip' | 'illegal_bioes' | 'slot_truncation';
  tokens: string[];
  cleanTags: string[];
  poisonedTags: string[];
}

export interface DatasetIsolationReport {
  zeroLeakage: boolean;
  textOverlapTrainCal: number;
  textOverlapTrainHoldout: number;
  textOverlapCalHoldout: number;
  roadOverlapTrainCal: number;
  roadOverlapTrainHoldout: number;
  roadOverlapCalHoldout: number;
  cityDistrictOverlapTrainCal: number;
  cityDistrictOverlapTrainHoldout: number;
  cityDistrictOverlapCalHoldout: number;
  scriptCounts: Record<AddressSplitName, Record<ScriptLabel, number>>;
}

export interface AddressDatasetBundle {
  seed: number;
  train: AddressDatasetRecord[];
  calibration: AddressDatasetRecord[];
  independentHoldout: AddressDatasetRecord[];
  poisonedSets: Record<'label_flip' | 'illegal_bioes' | 'slot_truncation', PoisonedAddressRecord[]>;
  isolation: DatasetIsolationReport;
}

function assembleExample(
  parts: Array<[AddressSlot | null, string]>,
  script: ScriptLabel,
  sep = ''
): AddressExample {
  const chunks: string[] = [];
  const spans: AddressSpan[] = [];
  let cursor = 0;
  for (const [slot, chunk] of parts) {
    if (!chunk) continue;
    if (chunks.length > 0) {
      let actualSep = sep;
      if (!actualSep) {
        const prevCh = chunks[chunks.length - 1][chunks[chunks.length - 1].length - 1];
        const nextCh = chunk[0];
        const bothDigit = prevCh >= '0' && prevCh <= '9' && nextCh >= '0' && nextCh <= '9';
        const isAlpha = (c: string) => (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
        if (bothDigit || (isAlpha(prevCh) && isAlpha(nextCh))) {
          actualSep = ' ';
        }
      }
      if (actualSep) {
        chunks.push(actualSep);
        cursor += actualSep.length;
      }
    }
    const start = cursor;
    chunks.push(chunk);
    cursor += chunk.length;
    if (slot !== null) {
      spans.push({ slot, start, end: cursor, text: chunk });
    }
  }
  return { text: chunks.join(''), script, spans };
}

function injectTypo(
  text: string,
  typoPairs: readonly (readonly string[])[],
  rng: () => number
): [string, boolean] {
  const candidates: Array<[string, string]> = [];
  for (const pair of typoPairs) {
    const [wrong, right] = pair;
    if (text.includes(right)) {
      candidates.push([right, wrong]);
    } else if (text.includes(wrong)) {
      candidates.push([wrong, right]);
    }
  }
  if (candidates.length === 0) return [text, false];
  const [src, dst] = candidates[Math.floor(rng() * candidates.length)];
  return [text.replace(src, dst), true];
}

function pick<T>(arr: readonly T[], rng: () => number): T {
  return arr[Math.floor(rng() * arr.length)];
}

function extractUnitSubParts(unit: string): Record<string, string> {
  const sub: Record<string, string> = {};
  const mB = unit.match(/([A-Za-z0-9东东西南北]+(?:栋|棟|幢|座|号楼|號樓)|(?:Block|Tower|Bldg)\s+[A-Za-z0-9]+)/);
  if (mB) sub.building = mB[1];
  const mU = unit.match(/([0-9]+(?:单元|單元|期)|(?:Unit)\s+[A-Za-z0-9]+)/);
  if (mU) sub.unitNo = mU[1];
  const mF = unit.match(/([0-9*]+(?:楼|樓|层|層)|(?:Fl\.?|Floor)\s*[0-9*]+)/);
  if (mF) sub.floor = mF[1];
  const mR = unit.match(/([0-9A-Za-z*]+(?:室|房|户|戶|舖)|(?:Rm|Room|Suite|Ste\.?|Apt\.?|Flat)\s+[0-9A-Za-z*]+)/);
  if (mR) sub.room = mR[1];
  return sub;
}

function maskAddressChunk(
  slot: AddressSlot,
  value: string
): [string, boolean] {
  if (value.includes('*') || value.length < 2) return [value, false];
  if (slot === 'HOUSE_NO') {
    if (value.endsWith('号') || value.endsWith('號')) return [`**${value.slice(-1)}`, true];
    if (value[0] >= '0' && value[0] <= '9') return ['***', true];
  } else if (slot === 'ROAD') {
    if (value.endsWith('路') || value.endsWith('街') || value.endsWith('道') || value.endsWith('段')) {
      return [`***${value.slice(-1)}`, true];
    }
    const words = value.split(' ');
    if (words.length >= 2) return [`*** ${words[words.length - 1]}`, true];
  } else if (slot === 'UNIT') {
    const m = value.match(/(\d{2,4})(室|房|樓|楼)/);
    if (m && m.index !== undefined) {
      return [value.slice(0, m.index) + '***' + m[2] + value.slice(m.index + m[0].length), true];
    }
    const mEn = value.match(/(\d+[A-Za-z]?)$/);
    if (mEn && mEn.index !== undefined) {
      return [value.slice(0, mEn.index) + '***', true];
    }
  }
  return [value, false];
}

function pickZhHansMobile(
  gaz: AddressGazetteer,
  rng: () => number
): [string, string, string | null] {
  const mbCfg = gaz.raw.contacts.mobiles.zh_hans;
  const cat = pick(['standard', 'virtual_ext', 'cn_700', 'cn_95013'] as const, rng);
  const num = pick(mbCfg[cat], rng);
  let ext: string | null = null;
  const mExt = num.match(/(?:-|转|轉|#|,)([0-9*]{3,6})$/);
  if (mExt && (cat === 'virtual_ext' || cat === 'cn_700')) ext = mExt[1];
  return [num, cat, ext];
}

function extractLandlineExt(num: string): string | null {
  const m = num.match(/(?:转|轉|#|ext\.?\s*|-(?=\d{2,4}$))([0-9*]{2,5})$/i);
  return m ? m[1] : null;
}

function buildZhHansSplit(
  gaz: AddressGazetteer,
  split: AddressSplitName,
  count: number,
  rng: () => number
): AddressDatasetRecord[] {
  const zh = gaz.raw.zh_hans;
  const contacts = gaz.raw.contacts;
  const regions = zh.regions.filter((r) => r.split === split);
  const roads = zh.road_pools[split];
  const recips = contacts.recipients.zh_hans[split];
  const landlines = contacts.landlines.zh_hans;
  const regimes = [
    'zh_hans_standard',
    'zh_hans_abbr_missing_admin',
    'zh_hans_nospace_long',
    'zh_hans_typo',
    'zh_hans_contact_masked',
  ];
  const records: AddressDatasetRecord[] = [];
  const seen = new Set<string>();
  let attempts = 0;

  while (records.length < count && attempts < count * 10) {
    attempts += 1;
    const regime = regimes[records.length % regimes.length];
    const reg = pick(regions, rng);
    const dist = pick(reg.districts, rng);
    const town = pick(dist.towns, rng);
    const road = pick(roads, rng);
    const house = pick(zh.house_numbers, rng);
    const unit = pick(zh.units, rng);
    const postcode = dist.postcode;

    let hasNoise = false;
    let hasTypo = false;
    const subParts = extractUnitSubParts(unit);
    const maskedFields: string[] = [];
    const parts: Array<[AddressSlot | null, string]> = [];

    if (regime === 'zh_hans_standard') {
      if (rng() < 0.25) parts.push(['COUNTRY', reg.country]);
      if (reg.admin1 !== reg.admin2) parts.push(['ADMIN1', reg.admin1]);
      parts.push(
        ['ADMIN2', reg.admin2],
        ['ADMIN3', dist.admin3],
        ['TOWN', town],
        ['ROAD', road],
        ['HOUSE_NO', house],
        ['UNIT', unit]
      );
      if (rng() < 0.55) parts.push(['POSTCODE', postcode]);
    } else if (regime === 'zh_hans_abbr_missing_admin') {
      const mode = pick(['drop_prov', 'short_prov_city', 'district_only'] as const, rng);
      if (mode === 'drop_prov') {
        parts.push(
          ['ADMIN2', reg.admin2_short],
          ['ADMIN3', dist.admin3],
          ['TOWN', town],
          ['ROAD', road],
          ['HOUSE_NO', house],
          ['UNIT', unit]
        );
      } else if (mode === 'short_prov_city') {
        if (reg.admin1 !== reg.admin2) parts.push(['ADMIN1', reg.admin1_short]);
        parts.push(
          ['ADMIN2', reg.admin2],
          ['ADMIN3', dist.admin3],
          ['ROAD', road],
          ['HOUSE_NO', house],
          ['UNIT', unit]
        );
      } else {
        parts.push(
          ['ADMIN3', dist.admin3],
          ['TOWN', town],
          ['ROAD', road],
          ['HOUSE_NO', house],
          ['UNIT', unit],
          ['POSTCODE', postcode]
        );
      }
    } else if (regime === 'zh_hans_nospace_long') {
      hasNoise = true;
      if (reg.admin1 !== reg.admin2) parts.push(['ADMIN1', reg.admin1]);
      parts.push(
        ['ADMIN2', reg.admin2],
        ['ADMIN3', dist.admin3],
        ['TOWN', town],
        ['ROAD', road],
        ['HOUSE_NO', house],
        ['UNIT', unit],
        ['POI_NOISE', pick(zh.noise_phrases, rng)]
      );
      if (rng() < 0.45) {
        const rec = pick(recips, rng);
        const [mob, mtype, mext] = pickZhHansMobile(gaz, rng);
        subParts.mobileType = mtype;
        if (mext) subParts.mobileExt = mext;
        if (rec.includes('*')) maskedFields.push('RECIPIENT');
        if (mob.includes('*')) maskedFields.push('MOBILE');
        parts.push([null, ' '], ['RECIPIENT', rec], [null, ' '], ['MOBILE', mob]);
      }
    } else if (regime === 'zh_hans_typo') {
      const [townT, ok1] = injectTypo(town, zh.typo_replacements, rng);
      const [roadT, ok2] = ok1 ? [road, false] : injectTypo(road, zh.typo_replacements, rng);
      const [unitT, ok3] = ok1 || ok2 ? [unit, false] : injectTypo(unit, zh.typo_replacements, rng);
      hasTypo = ok1 || ok2 || ok3;
      if (reg.admin1 !== reg.admin2) parts.push(['ADMIN1', reg.admin1]);
      parts.push(
        ['ADMIN2', reg.admin2],
        ['ADMIN3', dist.admin3],
        ['TOWN', townT],
        ['ROAD', roadT],
        ['HOUSE_NO', house],
        ['UNIT', unitT]
      );
      if (rng() < 0.4) parts.push(['POSTCODE', postcode]);
    } else {
      const rec = pick(recips, rng);
      const [mob, mtype, mext] = pickZhHansMobile(gaz, rng);
      const land = pick(landlines, rng);
      const lext = extractLandlineExt(land);
      subParts.mobileType = mtype;
      if (mext) subParts.mobileExt = mext;
      if (rec.includes('*')) maskedFields.push('RECIPIENT');

      let roadM = road;
      let houseM = house;
      let unitM = unit;
      if (rng() < 0.45) {
        const [hm, okHm] = maskAddressChunk('HOUSE_NO', house);
        houseM = hm;
        if (okHm) maskedFields.push('HOUSE_NO');
      }
      if (rng() < 0.35) {
        const [um, okUm] = maskAddressChunk('UNIT', unit);
        unitM = um;
        if (okUm) maskedFields.push('UNIT');
      }
      if (rng() < 0.25) {
        const [rm, okRm] = maskAddressChunk('ROAD', road);
        roadM = rm;
        if (okRm) maskedFields.push('ROAD');
      }

      const addrParts: Array<[AddressSlot | null, string]> = [];
      if (reg.admin1 !== reg.admin2) addrParts.push(['ADMIN1', reg.admin1]);
      addrParts.push(
        ['ADMIN2', reg.admin2],
        ['ADMIN3', dist.admin3],
        ['TOWN', town],
        ['ROAD', roadM],
        ['HOUSE_NO', houseM],
        ['UNIT', unitM]
      );

      const layout = pick(
        [
          'head_mobile',
          'tail_mobile',
          'tail_landline',
          'labelled_dual',
          'glued_tail',
        ] as const,
        rng
      );
      if (layout === 'head_mobile') {
        if (mob.includes('*')) maskedFields.push('MOBILE');
        parts.push(['RECIPIENT', rec], [null, ' '], ['MOBILE', mob], [null, ' '], ...addrParts);
      } else if (layout === 'tail_mobile') {
        if (mob.includes('*')) maskedFields.push('MOBILE');
        parts.push(...addrParts, [null, ' '], ['RECIPIENT', rec], [null, '收 '], ['MOBILE', mob]);
      } else if (layout === 'tail_landline') {
        if (land.includes('*')) maskedFields.push('LANDLINE');
        if (lext) subParts.landlineExt = lext;
        parts.push(...addrParts, [null, ' '], ['RECIPIENT', rec], [null, ' Tel:'], ['LANDLINE', land]);
      } else if (layout === 'labelled_dual') {
        if (mob.includes('*')) maskedFields.push('MOBILE');
        if (land.includes('*')) maskedFields.push('LANDLINE');
        if (lext) subParts.landlineExt = lext;
        parts.push(
          [null, '收件人:'], ['RECIPIENT', rec],
          [null, ' 手机:'], ['MOBILE', mob],
          [null, ' 固话:'], ['LANDLINE', land],
          [null, ' 地址:'],
          ...addrParts
        );
      } else {
        if (mob.includes('*')) maskedFields.push('MOBILE');
        parts.push(...addrParts, ['RECIPIENT', rec], ['MOBILE', mob]);
      }
    }

    const ex = assembleExample(parts, 'zh_hans', '');
    if (seen.has(ex.text)) continue;
    seen.add(ex.text);
    records.push({
      example: ex,
      split,
      regime,
      cityDistrictKey: `zh_hans:${reg.admin2}:${dist.admin3}`,
      roadKey: `zh_hans:${road}`,
      hasNoise,
      hasTypo,
      subParts,
      maskedFields: Array.from(new Set(maskedFields)).sort(),
    });
  }
  return records;
}

function buildZhHantSplit(
  gaz: AddressGazetteer,
  split: AddressSplitName,
  count: number,
  rng: () => number
): AddressDatasetRecord[] {
  const zh = gaz.raw.zh_hant;
  const regions = zh.regions.filter((r) => r.split === split);
  const twRegs = regions.filter((r) => r.subregion === 'tw');
  const hkRegs = regions.filter((r) => r.subregion === 'hk');
  const moRegs = regions.filter((r) => r.subregion === 'mo');

  const subCycle: Array<'tw' | 'hk' | 'mo'> = [];
  if (twRegs.length) subCycle.push('tw', 'tw');
  if (hkRegs.length) subCycle.push('hk', 'hk');
  if (moRegs.length) subCycle.push('mo');

  const records: AddressDatasetRecord[] = [];
  const seen = new Set<string>();
  let attempts = 0;

  while (records.length < count && attempts < count * 8) {
    attempts += 1;
    const sub = subCycle[records.length % subCycle.length];
    let hasNoise = false;
    let reg;
    let dist;
    let road: string;
    let regime: string;
    const parts: Array<[AddressSlot | null, string]> = [];

    if (sub === 'tw') {
      reg = pick(twRegs, rng);
      dist = pick(reg.districts, rng);
      road = pick(zh.road_pools.tw[split], rng);
      if (rng() < 0.6) parts.push(['POSTCODE', dist.postcode]);
      if (rng() < 0.7) parts.push(['COUNTRY', reg.country]);
      parts.push(['ADMIN2', reg.admin2], ['ADMIN3', dist.admin3]);
      if (rng() < 0.45) parts.push(['TOWN', pick(dist.towns, rng)]);
      parts.push(['ROAD', road], ['HOUSE_NO', pick(zh.tw_houses, rng)], ['UNIT', pick(zh.tw_units, rng)]);
      if (rng() < 0.25) {
        hasNoise = true;
        parts.push(['POI_NOISE', pick(zh.noise_phrases, rng)]);
      }
      regime = 'zh_hant_tw_lane_alley';
    } else if (sub === 'hk') {
      reg = pick(hkRegs, rng);
      dist = pick(reg.districts, rng);
      road = pick(zh.road_pools.hk[split], rng);
      parts.push(
        ['COUNTRY', reg.country],
        ['ADMIN2', reg.admin2],
        ['ADMIN3', dist.admin3],
        ['ROAD', road],
        ['HOUSE_NO', pick(['18號', '68號', '128號', '256號', '688號'], rng)],
        ['UNIT', pick(zh.hk_estates_units, rng)]
      );
      if (rng() < 0.25) {
        hasNoise = true;
        parts.push(['POI_NOISE', pick(zh.noise_phrases, rng)]);
      }
      regime = 'zh_hant_hk_estate';
    } else {
      reg = pick(moRegs, rng);
      dist = pick(reg.districts, rng);
      road = pick(zh.road_pools.mo[split], rng);
      parts.push(
        ['COUNTRY', reg.country],
        ['ADMIN2', reg.admin2],
        ['ADMIN3', dist.admin3],
        ['ROAD', road],
        ['HOUSE_NO', pick(zh.mo_houses, rng)],
        ['UNIT', pick(zh.mo_units, rng)]
      );
      if (rng() < 0.25) {
        hasNoise = true;
        parts.push(['POI_NOISE', pick(zh.noise_phrases, rng)]);
      }
      regime = 'zh_hant_mo_parish';
    }

    if (rng() < 0.35) {
      const contacts = gaz.raw.contacts;
      const rec = pick(contacts.recipients.zh_hant[split], rng);
      if (rng() < 0.65) {
        const mob = pick(contacts.mobiles.zh_hant, rng);
        parts.push([null, ' '], ['RECIPIENT', rec], [null, '收 '], ['MOBILE', mob]);
      } else {
        const land = pick(contacts.landlines.zh_hant, rng);
        parts.push([null, ' '], ['RECIPIENT', rec], [null, ' Tel:'], ['LANDLINE', land]);
      }
    }

    const ex = assembleExample(parts, 'zh_hant', '');
    if (seen.has(ex.text)) continue;
    seen.add(ex.text);
    records.push({
      example: ex,
      split,
      regime,
      cityDistrictKey: `zh_hant:${reg.admin2}:${dist.admin3}`,
      roadKey: `zh_hant:${sub}:${road}`,
      hasNoise,
      hasTypo: false,
    });
  }
  return records;
}

function buildEnSplit(
  gaz: AddressGazetteer,
  split: AddressSplitName,
  count: number,
  rng: () => number
): AddressDatasetRecord[] {
  const en = gaz.raw.en;
  const contacts = gaz.raw.contacts;
  const regions = en.regions.filter((r) => r.split === split);
  const roads = en.road_pools[split];
  const recips = contacts.recipients.en[split];
  const mobiles = contacts.mobiles.en;
  const landlines = contacts.landlines.en;
  const regimes = [
    'en_us_standard',
    'en_uk_postcode',
    'en_ca_au_abbr',
    'en_noisy_nocomma_mixedcase',
    'en_contact_masked',
  ];

  const records: AddressDatasetRecord[] = [];
  const seen = new Set<string>();
  let attempts = 0;

  while (records.length < count && attempts < count * 8) {
    attempts += 1;
    const regime = regimes[records.length % regimes.length];
    let pool = regions;
    if (regime === 'en_us_standard') {
      const sub = regions.filter((r) => r.country === 'USA');
      if (sub.length) pool = sub;
    } else if (regime === 'en_uk_postcode') {
      const sub = regions.filter((r) => r.country === 'UK');
      if (sub.length) pool = sub;
    } else if (regime === 'en_ca_au_abbr') {
      const sub = regions.filter((r) => r.country === 'Canada' || r.country === 'Australia');
      if (sub.length) pool = sub;
    }

    const reg = pick(pool, rng);
    const roadBase = pick(roads, rng);
    const house = pick(en.house_numbers, rng);
    const unit = pick(en.units, rng);
    const postcode = pick(reg.postcodes, rng);
    const country = rng() < 0.7 ? reg.country : reg.country_alt;
    const admin1 = rng() < 0.75 ? reg.admin1 : reg.admin1_full;
    const city = reg.admin2;
    let hasNoise = false;

    let road = roadBase;
    if (rng() < 0.35) {
      road = gaz.normalizeSlotValue('ROAD', roadBase);
    } else if (rng() < 0.35 && !roadBase.endsWith('.')) {
      road = `${roadBase}.`;
    }

    let parts: Array<[AddressSlot | null, string]>;
    if (regime === 'en_noisy_nocomma_mixedcase') {
      hasNoise = true;
      const mode = pick(['lower', 'upper', 'mixed'] as const, rng);
      const c = (s: string) => (mode === 'lower' ? s.toLowerCase() : mode === 'upper' ? s.toUpperCase() : s);
      parts = [
        ['UNIT', c(unit)],
        ['HOUSE_NO', house],
        ['ROAD', c(road)],
        ['ADMIN2', c(city)],
        ['ADMIN1', c(admin1)],
        ['POSTCODE', postcode],
        ['COUNTRY', c(country)],
        ['POI_NOISE', pick(en.noise_phrases, rng)],
      ];
    } else if (regime === 'en_contact_masked') {
      const rec = pick(recips, rng);
      let unitM = unit;
      let houseM = house;
      if (rng() < 0.4) [unitM] = maskAddressChunk('UNIT', unit);
      if (rng() < 0.3) [houseM] = maskAddressChunk('HOUSE_NO', house);
      parts = [
        [null, 'Attn:'],
        ['RECIPIENT', rec],
        [null, ','],
        ['UNIT', unitM],
        [null, ','],
        ['HOUSE_NO', houseM],
        ['ROAD', road],
        [null, ','],
        ['ADMIN2', city],
        [null, ','],
        ['ADMIN1', admin1],
        ['POSTCODE', postcode],
        [null, ','],
        ['COUNTRY', country],
      ];
      if (rng() < 0.7) {
        parts.push([null, 'Tel:'], ['LANDLINE', pick(landlines, rng)]);
      } else {
        parts.push([null, 'Mobile:'], ['MOBILE', pick(mobiles, rng)]);
      }
    } else if (regime === 'en_uk_postcode') {
      parts = [
        ['UNIT', unit],
        [null, ','],
        ['HOUSE_NO', house],
        ['ROAD', road],
        [null, ','],
        ['ADMIN2', city],
        [null, ','],
        ['POSTCODE', postcode],
        [null, ','],
        ['COUNTRY', country],
      ];
    } else {
      parts = [
        ['UNIT', unit],
        [null, ','],
        ['HOUSE_NO', house],
        ['ROAD', road],
        [null, ','],
        ['ADMIN2', city],
        [null, ','],
        ['ADMIN1', admin1],
        ['POSTCODE', postcode],
        [null, ','],
        ['COUNTRY', country],
      ];
      if (rng() < 0.2) {
        hasNoise = true;
        parts.push(['POI_NOISE', pick(en.noise_phrases, rng)]);
      }
    }

    const ex = assembleExample(parts, 'en', ' ');
    if (seen.has(ex.text)) continue;
    seen.add(ex.text);
    records.push({
      example: ex,
      split,
      regime,
      cityDistrictKey: `en:${reg.country}:${reg.admin2}`,
      roadKey: `en:${roadBase}`,
      hasNoise,
      hasTypo: false,
    });
  }
  return records;
}

function buildMixedSplit(
  gaz: AddressGazetteer,
  split: AddressSplitName,
  count: number,
  rng: () => number
): AddressDatasetRecord[] {
  const templates = gaz.raw.mixed.templates[split];
  const noises = [
    ...gaz.raw.zh_hans.noise_phrases,
    ...gaz.raw.zh_hant.noise_phrases,
    ...gaz.raw.en.noise_phrases,
  ];
  const houseNums = ['12', '28', '56', '88', '108', '228', '368', '688', '909'];
  const unitVariants = [
    'Flat 12A',
    'Unit 9B',
    'Suite 2108',
    'Block B 801室',
    'Tower A 1502室',
    'Fl 15 Rm 1502',
    'B棟906室',
    'A座1805室',
    'Ste 1205',
    'Rm 1405',
  ];

  const records: AddressDatasetRecord[] = [];
  const seen = new Set<string>();
  let attempts = 0;

  while (records.length < count && attempts < count * 10) {
    attempts += 1;
    const tpl = templates[records.length % templates.length];
    const suffix = tpl.house.includes('號') ? '號' : '号';
    const house = `${pick(houseNums, rng)}${suffix}`;
    const unit = pick(unitVariants, rng);
    const hasNoise = rng() < 0.45;

    const parts: Array<[AddressSlot | null, string]> = [
      ['COUNTRY', tpl.country],
      ['ADMIN2', tpl.admin2],
      ['ADMIN3', tpl.admin3],
      ['ROAD', tpl.road],
      ['HOUSE_NO', house],
      ['UNIT', unit],
    ];
    if (rng() < 0.5) parts.push(['POSTCODE', tpl.postcode]);
    if (hasNoise) parts.push(['POI_NOISE', pick(noises, rng)]);
    if (rng() < 0.45) {
      const contacts = gaz.raw.contacts;
      const mixedRecips = [...contacts.recipients.zh_hans[split], ...contacts.recipients.zh_hant[split]];
      const rec = pick(mixedRecips, rng);
      if (rng() < 0.65) {
        const [mob] = pickZhHansMobile(gaz, rng);
        parts.push(['RECIPIENT', rec], ['MOBILE', mob]);
      } else {
        parts.push(['RECIPIENT', rec], [null, 'Tel:'], ['LANDLINE', pick(contacts.landlines.zh_hant, rng)]);
      }
    }

    const ex = assembleExample(parts, 'mixed', ' ');
    if (seen.has(ex.text)) continue;
    seen.add(ex.text);
    records.push({
      example: ex,
      split,
      regime: tpl.style,
      cityDistrictKey: `mixed:${tpl.admin2}:${tpl.admin3}`,
      roadKey: `mixed:${tpl.road}`,
      hasNoise,
      hasTypo: false,
    });
  }
  return records;
}

function intersectionCount(a: Set<string>, b: Set<string>): number {
  let c = 0;
  for (const x of a) if (b.has(x)) c += 1;
  return c;
}

export function verifyDatasetIsolation(
  train: readonly AddressDatasetRecord[],
  calibration: readonly AddressDatasetRecord[],
  holdout: readonly AddressDatasetRecord[]
): DatasetIsolationReport {
  const tTxt = new Set(train.map((r) => r.example.text));
  const cTxt = new Set(calibration.map((r) => r.example.text));
  const hTxt = new Set(holdout.map((r) => r.example.text));

  const tRd = new Set(train.map((r) => r.roadKey));
  const cRd = new Set(calibration.map((r) => r.roadKey));
  const hRd = new Set(holdout.map((r) => r.roadKey));

  const tCd = new Set(train.map((r) => r.cityDistrictKey));
  const cCd = new Set(calibration.map((r) => r.cityDistrictKey));
  const hCd = new Set(holdout.map((r) => r.cityDistrictKey));

  const o1 = intersectionCount(tTxt, cTxt);
  const o2 = intersectionCount(tTxt, hTxt);
  const o3 = intersectionCount(cTxt, hTxt);
  const o4 = intersectionCount(tRd, cRd);
  const o5 = intersectionCount(tRd, hRd);
  const o6 = intersectionCount(cRd, hRd);
  const o7 = intersectionCount(tCd, cCd);
  const o8 = intersectionCount(tCd, hCd);
  const o9 = intersectionCount(cCd, hCd);

  const countScripts = (rows: readonly AddressDatasetRecord[]): Record<ScriptLabel, number> => {
    const out: Record<ScriptLabel, number> = { zh_hans: 0, zh_hant: 0, en: 0, mixed: 0 };
    for (const r of rows) out[r.example.script] += 1;
    return out;
  };

  return {
    zeroLeakage: o1 + o2 + o3 + o4 + o5 + o6 + o7 + o8 + o9 === 0,
    textOverlapTrainCal: o1,
    textOverlapTrainHoldout: o2,
    textOverlapCalHoldout: o3,
    roadOverlapTrainCal: o4,
    roadOverlapTrainHoldout: o5,
    roadOverlapCalHoldout: o6,
    cityDistrictOverlapTrainCal: o7,
    cityDistrictOverlapTrainHoldout: o8,
    cityDistrictOverlapCalHoldout: o9,
    scriptCounts: {
      train: countScripts(train),
      calibration: countScripts(calibration),
      holdout: countScripts(holdout),
    },
  };
}

function swapTagSlot(tag: string, map: Record<string, string>): string {
  if (tag === 'O' || !tag.includes('-')) return tag;
  const idx = tag.indexOf('-');
  const pref = tag.slice(0, idx);
  const slot = tag.slice(idx + 1);
  return `${pref}-${map[slot] ?? slot}`;
}

export function buildPoisonedAddressSets(
  sourceRecords: readonly AddressDatasetRecord[],
  perAttack = 24
): Record<'label_flip' | 'illegal_bioes' | 'slot_truncation', PoisonedAddressRecord[]> {
  const sample = sourceRecords.slice(0, perAttack);
  const flipMap: Record<string, string> = {
    ROAD: 'ADMIN3',
    ADMIN3: 'ROAD',
    HOUSE_NO: 'POSTCODE',
    POSTCODE: 'HOUSE_NO',
  };

  const labelFlip: PoisonedAddressRecord[] = [];
  const illegalBioes: PoisonedAddressRecord[] = [];
  const slotTruncation: PoisonedAddressRecord[] = [];

  for (const rec of sample) {
    const toks = tokenizeAddress(rec.example.text);
    const tokTexts = toks.map((t) => t.text);
    const clean = spansToBioes(toks, rec.example.spans);

    labelFlip.push({
      text: rec.example.text,
      script: rec.example.script,
      attackType: 'label_flip',
      tokens: tokTexts,
      cleanTags: clean,
      poisonedTags: clean.map((t) => swapTagSlot(t, flipMap)),
    });

    const broken = [...clean];
    if (broken.length >= 2) {
      broken[0] = 'I-ROAD';
      broken[1] = 'E-ADMIN1';
    } else if (broken.length === 1) {
      broken[0] = 'I-ROAD';
    }
    illegalBioes.push({
      text: rec.example.text,
      script: rec.example.script,
      attackType: 'illegal_bioes',
      tokens: tokTexts,
      cleanTags: clean,
      poisonedTags: broken,
    });

    slotTruncation.push({
      text: rec.example.text,
      script: rec.example.script,
      attackType: 'slot_truncation',
      tokens: tokTexts,
      cleanTags: clean,
      poisonedTags: clean.map((t) => (t.endsWith('-UNIT') || t.endsWith('-POSTCODE') ? 'O' : t)),
    });
  }

  return {
    label_flip: labelFlip,
    illegal_bioes: illegalBioes,
    slot_truncation: slotTruncation,
  };
}

export function hasIllegalBioesSequence(tags: readonly string[]): boolean {
  if (tags.length === 0) return false;
  if (!isLegalBioesStart(tags[0]) || !isLegalBioesEnd(tags[tags.length - 1])) return true;
  for (let i = 0; i < tags.length - 1; i++) {
    if (!isLegalBioesTransition(tags[i], tags[i + 1])) return true;
  }
  return false;
}

export function buildM2AddressDataset(params?: {
  seed?: number;
  trainPerScript?: number;
  calPerScript?: number;
  holdoutPerScript?: number;
  gazetteer?: AddressGazetteer;
}): AddressDatasetBundle {
  const seed = params?.seed ?? 202604;
  const trainPer = params?.trainPerScript ?? 120;
  const calPer = params?.calPerScript ?? 32;
  const holdoutPer = params?.holdoutPerScript ?? 48;
  const gaz = params?.gazetteer ?? loadAddressGazetteer();
  const rng = createSeededRng(seed);

  const buildSplit = (split: AddressSplitName, nPer: number): AddressDatasetRecord[] => {
    const rows = [
      ...buildZhHansSplit(gaz, split, nPer, rng),
      ...buildZhHantSplit(gaz, split, nPer, rng),
      ...buildEnSplit(gaz, split, nPer, rng),
      ...buildMixedSplit(gaz, split, Math.max(16, Math.floor(nPer / 2)), rng),
    ];
    for (let i = rows.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [rows[i], rows[j]] = [rows[j], rows[i]];
    }
    return rows;
  };

  const train = buildSplit('train', trainPer);
  const calibration = buildSplit('calibration', calPer);
  const independentHoldout = buildSplit('holdout', holdoutPer);
  const isolation = verifyDatasetIsolation(train, calibration, independentHoldout);
  const poisonedSets = buildPoisonedAddressSets(
    independentHoldout,
    Math.min(24, independentHoldout.length)
  );

  return {
    seed,
    train,
    calibration,
    independentHoldout,
    poisonedSets,
    isolation,
  };
}

export function evaluateM2ByGroup(
  records: readonly AddressDatasetRecord[],
  predictedTags: readonly (readonly string[])[],
  elapsedMs = 0
): {
  overall: AddressEvalReport;
  byScript: Partial<Record<ScriptLabel, AddressEvalReport>>;
  byRegime: Record<string, AddressEvalReport>;
} {
  const overall = evaluateAddressPredictions(
    records.map((r) => r.example),
    predictedTags,
    elapsedMs
  );

  const byScript: Partial<Record<ScriptLabel, AddressEvalReport>> = {};
  for (const sc of ['zh_hans', 'zh_hant', 'en', 'mixed'] as const) {
    const idx: number[] = [];
    records.forEach((r, i) => {
      if (r.example.script === sc) idx.push(i);
    });
    if (idx.length > 0) {
      byScript[sc] = evaluateAddressPredictions(
        idx.map((i) => records[i].example),
        idx.map((i) => predictedTags[i]),
        elapsedMs * (idx.length / Math.max(1, records.length))
      );
    }
  }

  const byRegime: Record<string, AddressEvalReport> = {};
  const regimes = Array.from(new Set(records.map((r) => r.regime))).sort();
  for (const reg of regimes) {
    const idx: number[] = [];
    records.forEach((r, i) => {
      if (r.regime === reg) idx.push(i);
    });
    if (idx.length > 0) {
      byRegime[reg] = evaluateAddressPredictions(
        idx.map((i) => records[i].example),
        idx.map((i) => predictedTags[i]),
        elapsedMs * (idx.length / Math.max(1, records.length))
      );
    }
  }

  return { overall, byScript, byRegime };
}
