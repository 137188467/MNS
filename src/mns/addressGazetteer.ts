import gazetteerRaw from '../../data/address_gazetteer.json';
import { AddressSlot, AddressSpan } from './addressSchema';

export interface HierarchyVerificationResult {
  valid: boolean;
  conflicts: string[];
  inferredMissing: Partial<Record<AddressSlot, string>>;
  normalizedSlots: Partial<Record<AddressSlot, string>>;
}

export interface GazetteerSummary {
  zhHansCities: number;
  zhHansDistricts: number;
  zhHantRegions: number;
  zhHantDistricts: number;
  enCities: number;
  totalRoads: number;
  hkBilingualRoads: number;
  postcodeEntries: number;
}

const POSTCODE_PATTERNS: Record<string, RegExp> = {
  CN: /^\d{6}$/,
  TW: /^\d{3}(\d{2,3})?$/,
  HK: /^(999077)?$/,
  MO: /^(999078)?$/,
  US: /^\d{5}(-\d{4})?$/,
  UK: /^[A-Z]{1,2}\d[A-Z\d]?\s?\d[A-Z]{2}$/i,
  CA: /^[A-Z]\d[A-Z]\s?\d[A-Z]\d$/i,
  AU: /^\d{4}$/,
};

const COUNTRY_CODE_MAP: Record<string, string> = {
  中国: 'CN',
  中國: 'CN',
  china: 'CN',
  cn: 'CN',
  台湾: 'TW',
  台灣: 'TW',
  臺灣: 'TW',
  taiwan: 'TW',
  tw: 'TW',
  香港: 'HK',
  hk: 'HK',
  'hong kong': 'HK',
  澳门: 'MO',
  澳門: 'MO',
  mo: 'MO',
  macau: 'MO',
  usa: 'US',
  us: 'US',
  'united states': 'US',
  uk: 'UK',
  'united kingdom': 'UK',
  canada: 'CA',
  ca: 'CA',
  australia: 'AU',
  au: 'AU',
};

export type GazetteerRawData = typeof gazetteerRaw;

export class AddressGazetteer {
  public readonly raw: GazetteerRawData;
  public readonly version: string;

  public readonly zhHansProvAbbr: Record<string, string>;
  public readonly enStateAbbr: Record<string, string>;
  public readonly enRoadAbbr: Record<string, string>;
  public readonly enUnitAbbr: Record<string, string>;
  public readonly hkZhToEnRoad: Record<string, string>;
  public readonly hkEnToZhRoad: Record<string, string> = {};

  private readonly cityToParent = new Map<string, [string, string, string]>();
  private readonly districtToParents = new Map<string, Array<[string, string, string, string]>>();
  private readonly postcodeToRegion = new Map<string, [string, string, string]>();

  constructor(raw: GazetteerRawData = gazetteerRaw) {
    this.raw = raw;
    this.version = raw.version;
    this.zhHansProvAbbr = { ...raw.zh_hans.province_abbreviations };
    this.enStateAbbr = { ...raw.en.state_abbreviations };
    this.enRoadAbbr = { ...raw.en.road_abbreviations };
    this.enUnitAbbr = { ...raw.en.unit_abbreviations };
    this.hkZhToEnRoad = { ...raw.zh_hant.hk_bilingual_roads };
    for (const [zh, en] of Object.entries(this.hkZhToEnRoad)) {
      this.hkEnToZhRoad[en.toLowerCase()] = zh;
    }
    this.buildIndices();
  }

  private buildIndices(): void {
    for (const reg of this.raw.zh_hans.regions) {
      this.cityToParent.set(reg.admin2.toLowerCase(), [reg.country, reg.admin1, reg.admin2]);
      if (reg.admin2_short) {
        this.cityToParent.set(reg.admin2_short.toLowerCase(), [reg.country, reg.admin1, reg.admin2]);
      }
      for (const dist of reg.districts) {
        const key = dist.admin3.toLowerCase();
        const arr = this.districtToParents.get(key) ?? [];
        arr.push([reg.country, reg.admin1, reg.admin2, dist.postcode]);
        this.districtToParents.set(key, arr);
        this.postcodeToRegion.set(dist.postcode.toUpperCase(), [reg.country, reg.admin1, reg.admin2]);
      }
    }

    for (const reg of this.raw.zh_hant.regions) {
      this.cityToParent.set(reg.admin2.toLowerCase(), [reg.country, reg.admin1, reg.admin2]);
      for (const dist of reg.districts) {
        const key = dist.admin3.toLowerCase();
        const arr = this.districtToParents.get(key) ?? [];
        arr.push([reg.country, reg.admin1, reg.admin2, dist.postcode]);
        this.districtToParents.set(key, arr);
        if (dist.postcode !== '999077' && dist.postcode !== '999078') {
          this.postcodeToRegion.set(dist.postcode.toUpperCase(), [reg.country, reg.admin1, reg.admin2]);
        }
      }
    }

    for (const reg of this.raw.en.regions) {
      this.cityToParent.set(reg.admin2.toLowerCase(), [reg.country, reg.admin1_full, reg.admin2]);
      for (const pc of reg.postcodes) {
        this.postcodeToRegion.set(pc.toUpperCase(), [reg.country, reg.admin1_full, reg.admin2]);
        if (pc.includes('-')) {
          this.postcodeToRegion.set(pc.split('-')[0].toUpperCase(), [reg.country, reg.admin1_full, reg.admin2]);
        }
      }
    }
  }

  public resolveCountryCode(countryText?: string | null): string | null {
    if (!countryText) return null;
    return COUNTRY_CODE_MAP[countryText.trim().toLowerCase()] ?? null;
  }

  public validatePostcode(postcode: string, countryHint?: string | null): boolean {
    const pc = postcode.trim();
    if (!pc) return false;
    const code = this.resolveCountryCode(countryHint);
    if (code && POSTCODE_PATTERNS[code]) {
      return POSTCODE_PATTERNS[code].test(pc);
    }
    if (pc === '999077' || pc === '999078') return true;
    for (const [k, pat] of Object.entries(POSTCODE_PATTERNS)) {
      if (k === 'HK' || k === 'MO') continue;
      if (pat.test(pc)) return true;
    }
    return false;
  }

  public lookupBilingualRoad(roadName: string): string | null {
    const key = roadName.trim();
    if (this.hkZhToEnRoad[key]) return this.hkZhToEnRoad[key];
    return this.hkEnToZhRoad[key.toLowerCase()] ?? null;
  }

  public normalizeSlotValue(slot: AddressSlot, value: string): string {
    const val = value.trim();
    if (!val) return val;
    if (slot === 'ADMIN1') {
      if (this.zhHansProvAbbr[val]) return this.zhHansProvAbbr[val];
      const up = val.toUpperCase();
      if (this.enStateAbbr[up]) return this.enStateAbbr[up];
      return val;
    }
    if (slot === 'ADMIN2') {
      const parent = this.cityToParent.get(val.toLowerCase());
      if (parent) return parent[2];
      return val;
    }
    if (slot === 'ROAD') {
      const parts = val.split(/\s+/);
      if (parts.length >= 2) {
        const last = parts[parts.length - 1];
        for (const [abbr, full] of Object.entries(this.enRoadAbbr)) {
          if (last.toLowerCase() === abbr.toLowerCase()) {
            return [...parts.slice(0, -1), full].join(' ');
          }
        }
      }
      return val;
    }
    if (slot === 'UNIT') {
      const parts = val.split(/\s+/);
      if (parts.length > 0) {
        return parts
          .map((p) => {
            for (const [abbr, full] of Object.entries(this.enUnitAbbr)) {
              if (p.toLowerCase() === abbr.toLowerCase()) return full;
            }
            return p;
          })
          .join(' ');
      }
      return val;
    }
    if (slot === 'POSTCODE') return val.toUpperCase();
    if (slot === 'RECIPIENT') {
      return val.replace(/(?:转交|轉交|收)$/, '').trim();
    }
    if (slot === 'MOBILE') {
      let norm = val.replace(/\s*(?:分机|分機|转|轉|#|,)\s*/g, '-');
      norm = norm.replace(/\s*-\s*/g, '-');
      norm = norm.replace(/^700-((?:\d|\*){8})-/g, '700$1-');
      return norm.trim();
    }
    if (slot === 'LANDLINE') {
      let norm = val.replace(/\s*(?:分机|分機|转|轉|#|ext\.?)\s*/gi, '-');
      norm = norm.replace(/\s*-\s*/g, '-');
      return norm.trim();
    }
    return val;
  }

  public verifyAdminHierarchy(spans: readonly AddressSpan[]): HierarchyVerificationResult {
    const slotMap: Partial<Record<AddressSlot, string>> = {};
    const normalized: Partial<Record<AddressSlot, string>> = {};
    for (const sp of spans) {
      if (!slotMap[sp.slot]) {
        slotMap[sp.slot] = sp.text.trim();
        normalized[sp.slot] = this.normalizeSlotValue(sp.slot, sp.text);
      }
    }

    const conflicts: string[] = [];
    const inferred: Partial<Record<AddressSlot, string>> = {};

    const countryVal = normalized.COUNTRY;
    const admin1Val = normalized.ADMIN1;
    const admin2Val = normalized.ADMIN2;
    const admin3Val = normalized.ADMIN3;
    const postcodeVal = normalized.POSTCODE;

    if (postcodeVal && !this.validatePostcode(postcodeVal, countryVal)) {
      conflicts.push(`POSTCODE 格式非法: '${postcodeVal}' (country=${countryVal ?? 'auto'})`);
    }

    if (admin2Val) {
      const parent = this.cityToParent.get(admin2Val.toLowerCase());
      if (parent) {
        const [expCountry, expA1] = parent;
        if (admin1Val) {
          const normExpA1 = this.normalizeSlotValue('ADMIN1', expA1);
          if (admin1Val.toLowerCase() !== normExpA1.toLowerCase()) {
            conflicts.push(`ADMIN2/ADMIN1 冲突: '${admin2Val}' 属于 '${normExpA1}'，而非 '${admin1Val}'`);
          }
        } else {
          inferred.ADMIN1 = expA1;
        }
        if (countryVal) {
          const c1 = this.resolveCountryCode(countryVal);
          const c2 = this.resolveCountryCode(expCountry);
          if (c1 && c2 && c1 !== c2) {
            conflicts.push(`ADMIN2/COUNTRY 冲突: '${admin2Val}' 属于 '${expCountry}'，而非 '${countryVal}'`);
          }
        } else {
          inferred.COUNTRY = expCountry;
        }
      }
    }

    if (admin3Val) {
      const candidates = this.districtToParents.get(admin3Val.toLowerCase());
      if (candidates) {
        if (admin2Val) {
          const matching = candidates.filter((c) => c[2].toLowerCase() === admin2Val.toLowerCase());
          if (matching.length === 0) {
            const validCities = Array.from(new Set(candidates.map((c) => c[2]))).sort();
            conflicts.push(`ADMIN3/ADMIN2 冲突: '${admin3Val}' 属于 [${validCities.join(', ')}]，而非 '${admin2Val}'`);
          }
        } else if (candidates.length === 1) {
          const [cExp, a1Exp, a2Exp] = candidates[0];
          inferred.ADMIN2 = inferred.ADMIN2 ?? a2Exp;
          if (!admin1Val) inferred.ADMIN1 = inferred.ADMIN1 ?? a1Exp;
          if (!countryVal) inferred.COUNTRY = inferred.COUNTRY ?? cExp;
        }
      }
    }

    if (postcodeVal) {
      let pcKey = postcodeVal.toUpperCase();
      if (!this.postcodeToRegion.has(pcKey) && pcKey.includes('-')) {
        pcKey = pcKey.split('-')[0];
      }
      const pcReg = this.postcodeToRegion.get(pcKey);
      if (pcReg) {
        const [pcC, pcA1, pcA2] = pcReg;
        if (admin2Val && admin2Val.toLowerCase() !== pcA2.toLowerCase()) {
          conflicts.push(`POSTCODE/ADMIN2 冲突: 邮编 '${postcodeVal}' 对应 '${pcA2}'，而非 '${admin2Val}'`);
        }
        if (!admin2Val) inferred.ADMIN2 = inferred.ADMIN2 ?? pcA2;
        if (!admin1Val) inferred.ADMIN1 = inferred.ADMIN1 ?? pcA1;
        if (!countryVal) inferred.COUNTRY = inferred.COUNTRY ?? pcC;
      }
    }

    return {
      valid: conflicts.length === 0,
      conflicts,
      inferredMissing: inferred,
      normalizedSlots: normalized,
    };
  }

  public summary(): GazetteerSummary {
    const zhHansRegions = this.raw.zh_hans.regions;
    const zhHantRegions = this.raw.zh_hant.regions;
    const enRegions = this.raw.en.regions;
    const zhHansRoads = Object.values(this.raw.zh_hans.road_pools).reduce((s, a) => s + a.length, 0);
    const zhHantRoads = Object.values(this.raw.zh_hant.road_pools).reduce(
      (s, sub) => s + Object.values(sub).reduce((s2, a) => s2 + a.length, 0),
      0
    );
    const enRoads = Object.values(this.raw.en.road_pools).reduce((s, a) => s + a.length, 0);
    return {
      zhHansCities: zhHansRegions.length,
      zhHansDistricts: zhHansRegions.reduce((s, r) => s + r.districts.length, 0),
      zhHantRegions: zhHantRegions.length,
      zhHantDistricts: zhHantRegions.reduce((s, r) => s + r.districts.length, 0),
      enCities: enRegions.length,
      totalRoads: zhHansRoads + zhHantRoads + enRoads,
      hkBilingualRoads: Object.keys(this.hkZhToEnRoad).length,
      postcodeEntries: this.postcodeToRegion.size,
    };
  }
}

let _cachedGazetteer: AddressGazetteer | null = null;
export function loadAddressGazetteer(): AddressGazetteer {
  if (!_cachedGazetteer) {
    _cachedGazetteer = new AddressGazetteer(gazetteerRaw);
  }
  return _cachedGazetteer;
}
