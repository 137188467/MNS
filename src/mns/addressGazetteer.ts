import gazetteerRaw from '../../data/address_gazetteer.json';
import cnAdcodeRaw from '../../data/cn_adcode_registry.json';
import { AddressSlot, AddressSpan } from './addressSchema';

export interface HierarchyVerificationResult {
  valid: boolean;
  conflicts: string[];
  inferredMissing: Partial<Record<AddressSlot, string>>;
  normalizedSlots: Partial<Record<AddressSlot, string>>;
  adcode: string | null;
  adcodeLevel: string | null;
  disambiguationSource: string | null;
  adcodeCandidates: string[];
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

  public readonly directTownCities: ReadonlySet<string> = new Set(cnAdcodeRaw.directTownCities);
  public readonly provincialCounties: ReadonlySet<string> = new Set(
    (cnAdcodeRaw as { provincialCounties?: string[] }).provincialCounties ?? []
  );
  private readonly cnProvinceAdcode = new Map<string, [string, string]>();
  private readonly cnCityAdcode = new Map<string, [string, string, string]>();
  private readonly cnDistrictAdcodes = new Map<string, Array<[string, string, string, string, string, string]>>();
  private readonly cnAreaCodeToCities = new Map<string, Array<[string, string, string]>>();
  private readonly cnPostcodePrefixToCities = new Map<string, Array<[string, string, string]>>();
  private cnProvFullNames: string[] = [];
  private cnProvShortNames: string[] = [];
  private cnProvAbbrNames: string[] = [];
  private readonly cnCitiesByProv = new Map<string, string[]>();
  private cnAllCityNames: string[] = [];
  private readonly cnDistsByCity = new Map<string, string[]>();
  private readonly cnProvCountiesByProv = new Map<string, string[]>();
  private cnAllDistNames: string[] = [];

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

    // P0.1 GB/T 2260 China adcode & homonym disambiguation registry
    const provFullSet = new Set<string>();
    const provShortSet = new Set<string>();
    const provAbbrSet = new Set<string>();
    for (const [provName, pinfo] of Object.entries(cnAdcodeRaw.provinces)) {
      this.cnProvinceAdcode.set(provName, [provName, pinfo.adcode]);
      provFullSet.add(provName);
      if (pinfo.short) {
        this.cnProvinceAdcode.set(pinfo.short, [provName, pinfo.adcode]);
        if (!this.zhHansProvAbbr[pinfo.short]) this.zhHansProvAbbr[pinfo.short] = provName;
        provShortSet.add(pinfo.short);
      }
      if (pinfo.abbr) {
        this.cnProvinceAdcode.set(pinfo.abbr, [provName, pinfo.adcode]);
        if (!this.zhHansProvAbbr[pinfo.abbr]) this.zhHansProvAbbr[pinfo.abbr] = provName;
        provAbbrSet.add(pinfo.abbr);
      }
    }
    const tradAliases: Array<[string, string, string]> = [
      ['香港特別行政區', '香港特别行政区', '810000'],
      ['香港島', '香港特别行政区', '810000'],
      ['九龍', '香港特别行政区', '810000'],
      ['新界', '香港特别行政区', '810000'],
      ['澳門特別行政區', '澳门特别行政区', '820000'],
      ['澳門', '澳门特别行政区', '820000'],
      ['台灣省', '台湾省', '710000'],
      ['台灣', '台湾省', '710000'],
      ['臺灣省', '台湾省', '710000'],
      ['臺灣', '台湾省', '710000'],
    ];
    for (const [tk, sp, code] of tradAliases) {
      if (!this.cnProvinceAdcode.has(tk)) this.cnProvinceAdcode.set(tk, [sp, code]);
    }

    const citiesByProvTmp = new Map<string, Set<string>>();
    const allCitiesTmp = new Set<string>();
    for (const cinfo of cnAdcodeRaw.cities) {
      this.cnCityAdcode.set(cinfo.city, [cinfo.province, cinfo.city, cinfo.adcode]);
      if (cinfo.city.endsWith('市') && cinfo.city.length >= 3) {
        if (!this.cnCityAdcode.has(cinfo.city.slice(0, -1))) {
          this.cnCityAdcode.set(cinfo.city.slice(0, -1), [cinfo.province, cinfo.city, cinfo.adcode]);
        }
        if (!this.cityToParent.has(cinfo.city.slice(0, -1).toLowerCase())) {
          this.cityToParent.set(cinfo.city.slice(0, -1).toLowerCase(), ['中国', cinfo.province, cinfo.city]);
        }
      }
      if (!this.cityToParent.has(cinfo.city.toLowerCase())) {
        this.cityToParent.set(cinfo.city.toLowerCase(), ['中国', cinfo.province, cinfo.city]);
      }
      const cSet = citiesByProvTmp.get(cinfo.province) ?? new Set<string>();
      cSet.add(cinfo.city);
      citiesByProvTmp.set(cinfo.province, cSet);
      allCitiesTmp.add(cinfo.city);
      for (const ac of cinfo.areaCodes) {
        const arr = this.cnAreaCodeToCities.get(ac) ?? [];
        arr.push([cinfo.province, cinfo.city, cinfo.adcode]);
        this.cnAreaCodeToCities.set(ac, arr);
      }
      for (const pref of cinfo.postcodePrefixes) {
        const arr = this.cnPostcodePrefixToCities.get(pref) ?? [];
        arr.push([cinfo.province, cinfo.city, cinfo.adcode]);
        this.cnPostcodePrefixToCities.set(pref, arr);
      }
    }

    const distsByCityTmp = new Map<string, Set<string>>();
    const provCountiesByProvTmp = new Map<string, Set<string>>();
    const allDistsTmp = new Set<string>();
    for (const dinfo of cnAdcodeRaw.districts as Array<{
      adcode: string;
      province: string;
      city: string;
      district: string;
      postcodePrefix?: string;
      areaCode?: string;
    }>) {
      const pcPref = dinfo.postcodePrefix ?? '';
      const acStr = dinfo.areaCode ?? '';
      const arr = this.cnDistrictAdcodes.get(dinfo.district) ?? [];
      arr.push([dinfo.province, dinfo.city, dinfo.district, dinfo.adcode, pcPref, acStr]);
      this.cnDistrictAdcodes.set(dinfo.district, arr);
      allDistsTmp.add(dinfo.district);
      if (dinfo.city) {
        const k1 = `${dinfo.province}|${dinfo.city}`;
        const s1 = distsByCityTmp.get(k1) ?? new Set<string>();
        s1.add(dinfo.district);
        distsByCityTmp.set(k1, s1);
        const s2 = distsByCityTmp.get(dinfo.city) ?? new Set<string>();
        s2.add(dinfo.district);
        distsByCityTmp.set(dinfo.city, s2);
      } else {
        const sp = provCountiesByProvTmp.get(dinfo.province) ?? new Set<string>();
        sp.add(dinfo.district);
        provCountiesByProvTmp.set(dinfo.province, sp);
      }
    }

    const byLenDesc = (a: string, b: string) => (b.length - a.length) || (a < b ? -1 : a > b ? 1 : 0);
    this.cnProvFullNames = Array.from(provFullSet).sort(byLenDesc);
    this.cnProvShortNames = Array.from(provShortSet).sort(byLenDesc);
    this.cnProvAbbrNames = Array.from(provAbbrSet).sort(byLenDesc);
    for (const [k, v] of citiesByProvTmp.entries()) {
      this.cnCitiesByProv.set(k, Array.from(v).sort(byLenDesc));
    }
    this.cnAllCityNames = Array.from(allCitiesTmp).sort(byLenDesc);
    for (const [k, v] of distsByCityTmp.entries()) {
      this.cnDistsByCity.set(k, Array.from(v).sort(byLenDesc));
    }
    for (const [k, v] of provCountiesByProvTmp.entries()) {
      this.cnProvCountiesByProv.set(k, Array.from(v).sort(byLenDesc));
    }
    this.cnAllDistNames = Array.from(allDistsTmp).sort(byLenDesc);
  }

  public matchCnAdminPrefix(text: string, start: number): Array<[AddressSlot, number, number, string]> {
    const n = text.length;
    if (start >= n) return [];
    let pos = start;
    const muniSet = new Set(['北京市', '天津市', '上海市', '重庆市']);
    const muniShort: Array<[string, string]> = [
      ['北京', '北京市'],
      ['天津', '天津市'],
      ['上海', '上海市'],
      ['重庆', '重庆市'],
    ];
    const muniShortSet = new Set(['北京', '天津', '上海', '重庆']);
    const matched: Array<[AddressSlot, number, number, string]> = [];
    let matchedProv: string | null = null;
    let matchedCity: string | null = null;

    // 1. Municipality -> ADMIN2
    for (const mFull of muniSet) {
      if (text.startsWith(mFull, pos)) {
        matched.push(['ADMIN2', pos, pos + mFull.length, mFull]);
        matchedProv = mFull;
        matchedCity = mFull;
        pos += mFull.length;
        break;
      }
    }
    if (matchedCity === null) {
      for (const [mSh, mFull] of muniShort) {
        if (text.startsWith(mSh, pos)) {
          const after = pos + mSh.length;
          const cands = this.cnDistsByCity.get(mFull) ?? [];
          if (cands.some((d) => text.startsWith(d, after))) {
            matched.push(['ADMIN2', pos, after, mSh]);
            matchedProv = mFull;
            matchedCity = mFull;
            pos = after;
            break;
          }
        }
      }
    }

    // 2. Province full / short / abbr
    if (matchedProv === null) {
      for (const pFull of this.cnProvFullNames) {
        if (muniSet.has(pFull) || pFull === '香港特别行政区' || pFull === '澳门特别行政区' || pFull === '台湾省') continue;
        if (text.startsWith(pFull, pos)) {
          matched.push(['ADMIN1', pos, pos + pFull.length, pFull]);
          matchedProv = pFull;
          pos += pFull.length;
          break;
        }
      }
    }
    if (matchedProv === null) {
      for (const pSh of this.cnProvShortNames) {
        if (muniShortSet.has(pSh) || pSh === '香港' || pSh === '澳门' || pSh === '台湾') continue;
        if (text.startsWith(pSh, pos)) {
          const pCanon = this.cnProvinceAdcode.get(pSh)![0];
          const after = pos + pSh.length;
          const childCities = this.cnCitiesByProv.get(pCanon) ?? [];
          const childPCounties = this.cnProvCountiesByProv.get(pCanon) ?? [];
          if (childCities.some((c) => text.startsWith(c, after)) || childPCounties.some((pc) => text.startsWith(pc, after))) {
            matched.push(['ADMIN1', pos, after, pSh]);
            matchedProv = pCanon;
            pos = after;
            break;
          }
        }
      }
    }
    if (matchedProv === null) {
      const skipAbbr = new Set(['京', '津', '沪', '渝', '港', '澳', '台']);
      for (const pAb of this.cnProvAbbrNames) {
        if (skipAbbr.has(pAb)) continue;
        if (text.startsWith(pAb, pos)) {
          const pCanon = this.cnProvinceAdcode.get(pAb)![0];
          const after = pos + pAb.length;
          const childCities = this.cnCitiesByProv.get(pCanon) ?? [];
          const childPCounties = this.cnProvCountiesByProv.get(pCanon) ?? [];
          if (childCities.some((c) => text.startsWith(c, after)) || childPCounties.some((pc) => text.startsWith(pc, after))) {
            matched.push(['ADMIN1', pos, after, pAb]);
            matchedProv = pCanon;
            pos = after;
            break;
          }
        }
      }
    }

    // 3. Provincial-administered county (B4)
    if (matchedProv !== null && matchedCity === null) {
      const pcounties = this.cnProvCountiesByProv.get(matchedProv) ?? [];
      for (const pc of pcounties) {
        if (text.startsWith(pc, pos)) {
          matched.push(['ADMIN3', pos, pos + pc.length, pc]);
          return matched;
        }
      }
    }

    // 4. City / Autonomous Prefecture / League / Region (ADMIN2)
    if (matchedCity === null) {
      const cityPool = matchedProv !== null ? (this.cnCitiesByProv.get(matchedProv) ?? []) : this.cnAllCityNames;
      for (const cName of cityPool) {
        if (muniSet.has(cName)) continue;
        if (text.startsWith(cName, pos)) {
          matched.push(['ADMIN2', pos, pos + cName.length, cName]);
          matchedCity = cName;
          if (matchedProv === null) matchedProv = this.cnCityAdcode.get(cName)![0];
          pos += cName.length;
          break;
        }
      }
    }

    // 5. District / County / County-level City / Flag / Special / Forestry District (ADMIN3)
    if (matchedCity !== null && !this.directTownCities.has(matchedCity)) {
      const key = matchedProv ? `${matchedProv}|${matchedCity}` : matchedCity;
      const distPool = this.cnDistsByCity.get(key) ?? this.cnDistsByCity.get(matchedCity) ?? [];
      for (const dName of distPool) {
        if (text.startsWith(dName, pos)) {
          matched.push(['ADMIN3', pos, pos + dName.length, dName]);
          pos += dName.length;
          break;
        }
      }
    } else if (matchedProv === null && matchedCity === null) {
      for (const dName of this.cnAllDistNames) {
        if (dName.length >= 3 && text.startsWith(dName, pos)) {
          matched.push(['ADMIN3', pos, pos + dName.length, dName]);
          break;
        }
      }
    }

    return matched;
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

    const cnDCands = admin3Val ? this.cnDistrictAdcodes.get(admin3Val) ?? [] : [];
    const isCnHomonym = cnDCands.length > 1;
    if (admin3Val) {
      const candidates = this.districtToParents.get(admin3Val.toLowerCase());
      if (candidates) {
        if (admin2Val) {
          let matchingCount = candidates.filter((c) => c[2].toLowerCase() === admin2Val.toLowerCase()).length;
          if (matchingCount === 0 && cnDCands.length > 0) {
            matchingCount = cnDCands.filter((c) => c[1].toLowerCase() === admin2Val.toLowerCase()).length;
          }
          if (matchingCount === 0) {
            const validCities = Array.from(
              new Set([...candidates.map((c) => c[2]), ...cnDCands.map((c) => c[1])])
            ).sort();
            conflicts.push(`ADMIN3/ADMIN2 冲突: '${admin3Val}' 属于 [${validCities.join(', ')}]，而非 '${admin2Val}'`);
          }
        } else if (candidates.length === 1 && !isCnHomonym) {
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

    // P0.1 GB/T 2260 adcode resolution + homonym disambiguation
    const effA3 = admin3Val;
    const landlineVal = normalized.LANDLINE;

    let adcode: string | null = null;
    let adcodeLevel: string | null = null;
    let disambiguationSource: string | null = null;
    let adcodeCandidates: string[] = [];

    let pcHintCities: Array<[string, string, string]> = [];
    if (postcodeVal && /^\d{6}$/.test(postcodeVal)) {
      pcHintCities =
        this.cnPostcodePrefixToCities.get(postcodeVal.slice(0, 4)) ??
        this.cnPostcodePrefixToCities.get(postcodeVal.slice(0, 3)) ??
        [];
    }
    let areaHintCities: Array<[string, string, string]> = [];
    if (landlineVal) {
      const mAc = landlineVal.match(/^(0\d{2,3})-/);
      if (mAc) areaHintCities = this.cnAreaCodeToCities.get(mAc[1]) ?? [];
    }

    if (effA3 && this.cnDistrictAdcodes.has(effA3)) {
      const dCands = this.cnDistrictAdcodes.get(effA3)!;
      if (admin2Val) {
        let hit = dCands.filter((c) => c[1] === admin2Val && (!admin1Val || c[0] === admin1Val));
        if (hit.length === 0) hit = dCands.filter((c) => c[1] === admin2Val);
        if (hit.length > 0) {
          adcode = hit[0][3];
          adcodeLevel = 'ADMIN3';
          disambiguationSource = 'exact_hierarchy';
        }
      } else {
        if (admin1Val) {
          const byP = dCands.filter((c) => c[0] === admin1Val);
          if (byP.length === 1) {
            adcode = byP[0][3];
            adcodeLevel = 'ADMIN3';
            disambiguationSource = 'exact_hierarchy';
            if (byP[0][1]) inferred.ADMIN2 = inferred.ADMIN2 ?? byP[0][1];
            inferred.COUNTRY = inferred.COUNTRY ?? '中国';
          }
        }
        if (adcode === null && postcodeVal && /^\d{6}$/.test(postcodeVal)) {
          const pc4 = postcodeVal.slice(0, 4);
          const byDpc = dCands.filter((c) => c[4] && c[4] === pc4);
          if (byDpc.length === 1) {
            adcode = byDpc[0][3];
            adcodeLevel = 'ADMIN3';
            disambiguationSource = 'postcode';
            inferred.ADMIN1 = byDpc[0][0];
            if (byDpc[0][1]) inferred.ADMIN2 = byDpc[0][1];
            inferred.COUNTRY = inferred.COUNTRY ?? '中国';
          }
        }
        if (adcode === null && pcHintCities.length > 0) {
          const pcNames = new Set(pcHintCities.map((x) => x[1]));
          const byPc = dCands.filter((c) => pcNames.has(c[1]));
          if (byPc.length === 1) {
            adcode = byPc[0][3];
            adcodeLevel = 'ADMIN3';
            disambiguationSource = 'postcode';
            inferred.ADMIN1 = byPc[0][0];
            if (byPc[0][1]) inferred.ADMIN2 = byPc[0][1];
            inferred.COUNTRY = inferred.COUNTRY ?? '中国';
          }
        }
        if (adcode === null && landlineVal) {
          const mAcD = landlineVal.match(/^(0\d{2,3})-/);
          if (mAcD) {
            const byDac = dCands.filter((c) => c[5] && c[5] === mAcD[1]);
            if (byDac.length === 1) {
              adcode = byDac[0][3];
              adcodeLevel = 'ADMIN3';
              disambiguationSource = 'landline_area_code';
              inferred.ADMIN1 = byDac[0][0];
              if (byDac[0][1]) inferred.ADMIN2 = byDac[0][1];
              inferred.COUNTRY = inferred.COUNTRY ?? '中国';
            }
          }
        }
        if (adcode === null && areaHintCities.length > 0) {
          const acNames = new Set(areaHintCities.map((x) => x[1]));
          const byAc = dCands.filter((c) => acNames.has(c[1]));
          if (byAc.length === 1) {
            adcode = byAc[0][3];
            adcodeLevel = 'ADMIN3';
            disambiguationSource = 'landline_area_code';
            inferred.ADMIN1 = byAc[0][0];
            if (byAc[0][1]) inferred.ADMIN2 = byAc[0][1];
            inferred.COUNTRY = inferred.COUNTRY ?? '中国';
          }
        }
        if (adcode === null) {
          if (dCands.length === 1) {
            adcode = dCands[0][3];
            adcodeLevel = 'ADMIN3';
            disambiguationSource = 'unique_district';
            inferred.ADMIN1 = inferred.ADMIN1 ?? dCands[0][0];
            if (dCands[0][1]) inferred.ADMIN2 = inferred.ADMIN2 ?? dCands[0][1];
            inferred.COUNTRY = inferred.COUNTRY ?? '中国';
          } else if (dCands.length > 1) {
            disambiguationSource = 'ambiguous';
            adcodeCandidates = dCands.map((c) => `${c[3]}:${c[0]}/${c[1]}/${c[2]}`);
          }
        }
      }
    }

    if (adcode === null && disambiguationSource !== 'ambiguous') {
      const effA2Final = admin2Val ?? inferred.ADMIN2;
      const effA1Final = admin1Val ?? inferred.ADMIN1;
      if (effA2Final && this.cnCityAdcode.has(effA2Final)) {
        const [provC, , codeC] = this.cnCityAdcode.get(effA2Final)!;
        adcode = codeC;
        adcodeLevel = 'ADMIN2';
        disambiguationSource = 'exact_hierarchy';
        if (!admin1Val) inferred.ADMIN1 = inferred.ADMIN1 ?? provC;
        if (!countryVal) inferred.COUNTRY = inferred.COUNTRY ?? '中国';
      } else if (effA1Final && this.cnProvinceAdcode.has(effA1Final)) {
        const [, codeP] = this.cnProvinceAdcode.get(effA1Final)!;
        adcode = codeP;
        adcodeLevel = 'ADMIN1';
        disambiguationSource = 'exact_hierarchy';
      } else if (effA2Final && this.cnProvinceAdcode.has(effA2Final)) {
        const [, codeP] = this.cnProvinceAdcode.get(effA2Final)!;
        adcode = codeP;
        adcodeLevel = 'ADMIN1';
        disambiguationSource = 'exact_hierarchy';
      }
    }

    return {
      valid: conflicts.length === 0,
      conflicts,
      inferredMissing: inferred,
      normalizedSlots: normalized,
      adcode,
      adcodeLevel,
      disambiguationSource,
      adcodeCandidates,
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
