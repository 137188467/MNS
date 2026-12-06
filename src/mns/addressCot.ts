import { AddressInferenceStrategy, AddressMultiExpertEngine } from './addressEnsemble';
import {
  AddressGazetteer,
  HierarchyVerificationResult,
  loadAddressGazetteer,
} from './addressGazetteer';
import {
  ADDRESS_SLOTS,
  AddressSlot,
  AddressSpan,
  AddressToken,
  ScriptProfile,
  bioesToSpans,
  detectScriptProfile,
  spansToBioes,
  tokenizeAddress,
} from './addressSchema';

const TRAILING_NOISE_PATTERNS: readonly RegExp[] = [
  /(?:（[^）]{2,40}）|\((?!\d{3}\))[^)]{2,40}\)|【[^】]{2,40}】|\[[^\]]{2,40}\])$/,
  /(?:\s*(?:备注|備註)\s*[:：].*)$/,
];

const MOBILE_PATTERNS: readonly RegExp[] = [
  /(?<![0-9*])(?:\+?86[\s-]?)?700(?:-(?:\d|\*){8}(?:-|转|轉|#|,)(?:\d|\*){3,6}|[\s-](?:\d|\*){4}[\s-](?:\d|\*){4}[\s-](?:\d|\*){4}|-(?:\d|\*){4}-(?:\d|\*){4}|(?:\d|\*){8}(?:(?:-|转|轉|#|,)(?:\d|\*){3,6})|(?:\d|\*){12})(?![0-9*号號室栋棟楼樓弄米])/g,
  /(?<![0-9*])95013(?:-(?:\d|\*){4}-(?:\d|\*){4}|(?:\d|\*){8})(?![0-9*号號室栋棟楼樓])/g,
  /(?<![0-9*])(?:\+?86[\s-]?)?1[3-9](?:\d|\*)(?:[\s-]?(?:\d|\*){4}[\s-]?(?:\d|\*){4})(?:(?:(?:-|转|轉|#|,|\s*分机\s*|\s*分機\s*)(?:\d|\*){3,6})(?![号號室栋棟楼樓弄]))?(?![0-9*号號室栋棟楼樓弄])/g,
  /(?<![0-9*])(?:\+?886[\s-]?)?0?9(?:\d|\*){2}[\s-]?(?:\d|\*){3}[\s-]?(?:\d|\*){3}(?![0-9*号號室])/g,
  /(?<![0-9*])(?:\+852[\s-]?[5689](?:\d|\*){3}[\s-]?(?:\d|\*){4}|\+853[\s-]?6(?:\d|\*){3}[\s-]?(?:\d|\*){4})(?![0-9*])/g,
  /(?<![0-9*])(?:\+44[\s-]?7(?:\d|\*){3}[\s-]?(?:\d|\*){6}|\+61[\s-]?4(?:\d|\*){2}[\s-]?(?:\d|\*){3}[\s-]?(?:\d|\*){3})(?![0-9*])/g,
];

const LANDLINE_PATTERNS: readonly RegExp[] = [
  /(?<![0-9*])[48]00[\s-]?(?:\d|\*){3}[\s-]?(?:\d|\*){4}(?![0-9*号號室栋棟楼樓弄])/g,
  /(?<![0-9*])0\d{1,3}-(?:\d|\*){7,8}(?:(?:(?:-|转|轉|#|ext\.?\s*)(?:\d|\*){2,5})(?![号號室栋棟楼樓]))?(?![0-9*号號室栋棟楼樓])/gi,
  /(?<![0-9*])(?:\+852[\s-]?[23](?:\d|\*){3}[\s-]?(?:\d|\*){4}|\+853[\s-]?28(?:\d|\*){2}[\s-]?(?:\d|\*){4})(?![0-9*])/g,
  /(?<![0-9*])(?:\+1[\s-]?)?\(\d{3}\)[\s-]?(?:\d|\*){3}[\s-]?(?:\d|\*){4}(?:\s*(?:ext\.?|x)\s*\d{1,5})?(?![0-9*])/gi,
  /(?<![0-9*])\+(?:1[\s-]?\d{3}[\s-]?(?:\d|\*){3}[\s-]?(?:\d|\*){4}|44[\s-]?20[\s-]?(?:\d|\*){4}[\s-]?(?:\d|\*){4}|61[\s-]?[2378][\s-]?(?:\d|\*){4}[\s-]?(?:\d|\*){4})(?:\s*(?:ext\.?|x)\s*\d{1,5})?(?![0-9*])/gi,
];

const RECIPIENT_GEO_SUFFIXES: readonly string[] = [
  '省', '市', '区', '區', '县', '縣', '街道', '镇', '鎮', '路', '街', '道', '号', '號', '室', '楼', '樓', '栋', '棟', '座', '开发区', '工业园', '高新区',
];
const LABEL_PREFIX_RE = /^(?:收件人|联系人|聯絡人|姓名|手机|手機|电话|電話|固话|固話|地址|Tel|Phone|Mobile|Attn|c\/o)\s*[:：]?\s*/i;

const EN_UNIT_WORDS = new Set([
  'apt',
  'apt.',
  'suite',
  'ste',
  'ste.',
  'unit',
  'flat',
  'fl',
  'fl.',
  'rm',
  'bldg',
  'block',
  'tower',
]);

const EN_ROAD_SUFFIXES = new Set([
  'st',
  'st.',
  'street',
  'ave',
  'ave.',
  'avenue',
  'rd',
  'rd.',
  'road',
  'blvd',
  'blvd.',
  'boulevard',
  'dr',
  'dr.',
  'drive',
  'ln',
  'ln.',
  'lane',
  'pkwy',
  'parkway',
  'pl',
  'way',
]);

const EN_UPPER_KEEP = new Set([
  'ny',
  'ca',
  'wa',
  'tx',
  'ma',
  'il',
  'fl',
  'co',
  'on',
  'bc',
  'qc',
  'nsw',
  'vic',
  'qld',
  'usa',
  'us',
  'uk',
  'au',
  'hk',
  'tw',
  'cn',
]);

const CJK_ZONE_SUFFIXES: readonly string[] = [
  '经济技术开发区',
  '高新技术开发区',
  '高新产业开发区',
  '经济开发区',
  '工業園區',
  '產業園區',
  '科技園區',
  '工业园区',
  '产业园区',
  '科技园区',
  '開發區',
  '高新區',
  '經開區',
  '保稅區',
  '自貿區',
  '示範區',
  '开发区',
  '高新区',
  '经开区',
  '保税区',
  '自贸区',
  '示范区',
  '工業園',
  '產業園',
  '科技園',
  '創業園',
  '物流園',
  '工业园',
  '产业园',
  '科技园',
  '创业园',
  '物流园',
  '商贸城',
];
const CJK_ZONE_BARE_SET = new Set(CJK_ZONE_SUFFIXES);
const CJK_ROAD_SUFFIXES: readonly string[] = [
  '大道',
  '大街',
  '公路',
  '胡同',
  '路',
  '街',
  '道',
  '巷',
  '弄',
  '段',
];
const CJK_NON_ZONE_PREFIX_ENDINGS: readonly string[] = [
  '省',
  '市',
  '区',
  '區',
  '县',
  '縣',
  '镇',
  '鎮',
  '乡',
  '鄉',
  '道',
  '路',
  '街',
  '巷',
  '弄',
  '号',
  '號',
  '室',
  '楼',
  '樓',
  '栋',
  '棟',
  '座',
  '村',
];
const CJK_COUNTY_SUFFIXES: readonly string[] = ['市', '县', '縣', '区', '區', '旗'];

function endsWithAny(text: string, suffixes: readonly string[]): boolean {
  for (const suf of suffixes) {
    if (text.endsWith(suf)) return true;
  }
  return false;
}

export interface AddressReasoningStep {
  stepId: string;
  stepName: string;
  executorId: string;
  passed: boolean;
  confidence: number;
  backtracked: boolean;
  durationMs: number;
  summary: string;
  warnings: string[];
}

export interface AddressReasoningTrace {
  steps: AddressReasoningStep[];
  backtrackCount: number;
  failedExperts: string[];
  totalExpertCalls: number;
  totalLatencyMs: number;
}

export interface AddressCotResult {
  rawText: string;
  normalizedText: string;
  coreText: string;
  scriptProfile: ScriptProfile;
  tokens: AddressToken[];
  tags: string[];
  spans: AddressSpan[];
  fields: Record<string, string[]>;
  standardizedFields: Record<string, string>;
  inferredFields: Record<string, string>;
  bilingualRoadAlt: string | null;
  hierarchyVerification: HierarchyVerificationResult;
  trace: AddressReasoningTrace;
}

function toHalfwidth1to1(text: string): string {
  let out = '';
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    const code = ch.charCodeAt(0);
    if (code === 0x3000) {
      out += ' ';
    } else if (code >= 0xff01 && code <= 0xff5e) {
      if (ch === '（' || ch === '）') out += ch;
      else out += String.fromCharCode(code - 0xfee0);
    } else {
      out += ch;
    }
  }
  return out;
}

function repairTypos1to1(text: string): [string, string[]] {
  let repaired = text;
  const fixes: string[] = [];
  for (const [wrong, right] of [
    ['街到', '街道'],
    ['大到', '大道'],
  ] as const) {
    if (repaired.includes(wrong)) {
      repaired = repaired.split(wrong).join(right);
      fixes.push(`${wrong}->${right}`);
    }
  }
  const r1 = repaired.replace(/([0-9A-Za-z])冻/g, '$1栋');
  if (r1 !== repaired) {
    fixes.push('冻->栋');
    repaired = r1;
  }
  const r2 = repaired.replace(/([0-9])豪/g, '$1号');
  if (r2 !== repaired) {
    fixes.push('豪->号');
    repaired = r2;
  }
  const r3 = repaired.replace(/([\u4e00-\u9fff])录([0-9])/g, '$1路$2');
  if (r3 !== repaired) {
    fixes.push('录->路');
    repaired = r3;
  }
  return [repaired, fixes];
}

function normalizeEnCase1to1(text: string): [string, boolean] {
  const letters: string[] = [];
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) letters.push(c);
  }
  if (letters.length < 6) return [text, false];
  const allUpper = letters.every((c) => c >= 'A' && c <= 'Z');
  const allLower = letters.every((c) => c >= 'a' && c <= 'z');
  if (!allUpper && !allLower) return [text, false];

  const fixed = text.replace(/[A-Za-z]+/g, (w, offset: number) => {
    const low = w.toLowerCase();
    if (EN_UPPER_KEEP.has(low)) return w.toUpperCase();
    const prevD = offset > 0 && text[offset - 1] >= '0' && text[offset - 1] <= '9';
    const end = offset + w.length;
    const nextD = end < text.length && text[end] >= '0' && text[end] <= '9';
    if (prevD || nextD) return w.toUpperCase();
    return w[0].toUpperCase() + w.slice(1).toLowerCase();
  });
  return [fixed, true];
}

function extractTrailingNoiseSpan(text: string): [string, [number, number] | null] {
  let curEnd = text.length;
  let foundStart: number | null = null;
  for (let iter = 0; iter < 2; iter++) {
    const sub = text.slice(0, curEnd).trimEnd();
    let matched = false;
    for (const pat of TRAILING_NOISE_PATTERNS) {
      const m = pat.exec(sub);
      if (m && m.index >= 4) {
        let ns = m.index;
        while (ns < sub.length && /\s/.test(sub[ns])) ns += 1;
        if (ns < sub.length) {
          foundStart = ns;
          curEnd = ns;
          matched = true;
          break;
        }
      }
    }
    if (!matched) break;
  }
  if (foundStart === null) return [text, null];
  let coreEnd = foundStart;
  while (coreEnd > 0 && /\s/.test(text[coreEnd - 1])) coreEnd -= 1;
  return [text.slice(0, coreEnd), [foundStart, text.trimEnd().length]];
}

export class AddressCotExecutor {
  public readonly engine: AddressMultiExpertEngine;
  public readonly gazetteer: AddressGazetteer;
  public readonly draftStrategy: AddressInferenceStrategy;
  public readonly confidenceThreshold: number;
  public readonly enableStep1Denoise: boolean;
  public readonly enableStep3Repair: boolean;
  public readonly enableStep3Backtrack: boolean;

  private readonly knownAdmin2 = new Set<string>();
  private readonly knownAdmin3 = new Set<string>();
  private readonly enAdmin1Set = new Set<string>();
  private readonly enAdmin2Set = new Set<string>();
  private readonly enCountrySet = new Set<string>();

  constructor(params: {
    engine: AddressMultiExpertEngine;
    gazetteer?: AddressGazetteer;
    draftStrategy?: AddressInferenceStrategy;
    confidenceThreshold?: number;
    enableStep1Denoise?: boolean;
    enableStep3Repair?: boolean;
    enableStep3Backtrack?: boolean;
  }) {
    this.engine = params.engine;
    this.gazetteer = params.gazetteer ?? loadAddressGazetteer();
    this.draftStrategy = params.draftStrategy ?? 'top2_gating';
    this.confidenceThreshold = params.confidenceThreshold ?? 0.62;
    this.enableStep1Denoise = params.enableStep1Denoise ?? true;
    this.enableStep3Repair = params.enableStep3Repair ?? true;
    this.enableStep3Backtrack = params.enableStep3Backtrack ?? true;
    this.buildGazetteerSets();
  }

  private buildGazetteerSets(): void {
    const raw = this.gazetteer.raw;
    for (const r of raw.zh_hans.regions) {
      this.knownAdmin2.add(r.admin2);
      this.knownAdmin2.add(r.admin2_short);
      for (const d of r.districts) this.knownAdmin3.add(d.admin3);
    }
    for (const r of raw.zh_hant.regions) {
      this.knownAdmin2.add(r.admin2);
      for (const d of r.districts) this.knownAdmin3.add(d.admin3);
    }
    for (const r of raw.en.regions) {
      this.enCountrySet.add(r.country.toLowerCase());
      this.enCountrySet.add(r.country_alt.toLowerCase());
      this.enAdmin1Set.add(r.admin1.toLowerCase());
      this.enAdmin1Set.add(r.admin1_full.toLowerCase());
      this.enAdmin2Set.add(r.admin2.toLowerCase());
    }
    for (const [abbr, full] of Object.entries(raw.en.state_abbreviations)) {
      this.enAdmin1Set.add(abbr.toLowerCase());
      this.enAdmin1Set.add(full.toLowerCase());
    }
  }

  private runDraftOnCore(
    rawText: string,
    normText: string,
    coreText: string,
    noiseSpan: [number, number] | null,
    strategy: AddressInferenceStrategy,
    forcedExpertId: string | null = null
  ): {
    tokens: AddressToken[];
    tags: string[];
    spans: AddressSpan[];
    confidence: number;
    selectedExperts: string[];
    calls: number;
  } {
    const allTokens = tokenizeAddress(rawText);
    let coreTags: string[];
    let coreConf: number;
    let selExperts: string[];
    let calls: number;

    if (forcedExpertId !== null) {
      const exp = this.engine.experts.get(forcedExpertId)!;
      const res = exp.parse(coreText, true);
      coreTags = res.tags;
      coreConf = res.avgConfidence;
      selExperts = [forcedExpertId];
      calls = 1;
    } else {
      const res = this.engine.predict(coreText, strategy, true);
      coreTags = res.tags;
      coreConf = res.avgConfidence;
      selExperts = res.selectedExperts;
      calls = res.expertCalls;
    }

    const coreTokCount = tokenizeAddress(coreText).length;
    let mergedTags: string[];
    if (noiseSpan !== null && coreTokCount <= allTokens.length) {
      mergedTags = [...coreTags];
      const rem = allTokens.length - coreTokCount;
      if (rem === 1) {
        mergedTags.push('S-POI_NOISE');
      } else if (rem >= 2) {
        mergedTags.push('B-POI_NOISE');
        for (let k = 0; k < rem - 2; k++) mergedTags.push('I-POI_NOISE');
        mergedTags.push('E-POI_NOISE');
      }
    } else if (coreTags.length === allTokens.length) {
      mergedTags = [...coreTags];
    } else {
      const fullRes = this.engine.predict(normText, strategy, true);
      mergedTags = [...fullRes.tags];
      coreConf = fullRes.avgConfidence;
      selExperts = fullRes.selectedExperts;
      calls = fullRes.expertCalls;
    }

    return {
      tokens: allTokens,
      tags: mergedTags,
      spans: bioesToSpans(rawText, allTokens, mergedTags),
      confidence: coreConf,
      selectedExperts: selExperts,
      calls,
    };
  }

  private repairSpansWithGazetteer(
    rawText: string,
    normText: string,
    tokens: readonly AddressToken[],
    spans: readonly AddressSpan[],
    profile: ScriptProfile
  ): [AddressSpan[], string[]] {
    let repaired: AddressSpan[] = [];
    const notes: string[] = [];

    if (
      profile.dominant === 'zh_hans' ||
      profile.dominant === 'zh_hant' ||
      profile.dominant === 'mixed'
    ) {
      let idx = 0;
      while (idx < spans.length) {
        const sp = spans[idx];
        if (sp.slot === 'ADMIN3' && !this.knownAdmin3.has(sp.text)) {
          let splitDone = false;
          for (let cut = 2; cut < sp.text.length - 1; cut++) {
            const left = sp.text.slice(0, cut);
            const right = sp.text.slice(cut);
            if (this.knownAdmin2.has(left) && this.knownAdmin3.has(right)) {
              repaired.push({ slot: 'ADMIN2', start: sp.start, end: sp.start + cut, text: left });
              repaired.push({ slot: 'ADMIN3', start: sp.start + cut, end: sp.end, text: right });
              notes.push(`拆分合并区划: ${sp.text}->${left}/${right}`);
              splitDone = true;
              break;
            }
          }
          if (splitDone) {
            idx += 1;
            continue;
          }
        }

        if (idx + 1 < spans.length) {
          const spNext = spans[idx + 1];
          const gap = rawText.slice(sp.end, spNext.start);
          if ((sp.end === spNext.start || /^\s*$/.test(gap)) && sp.slot !== 'COUNTRY') {
            const combined = rawText.slice(sp.start, spNext.end);
            let pairDone = false;
            for (let cut = 2; cut < combined.length - 1; cut++) {
              const leftRaw = combined.slice(0, cut);
              const rightRaw = combined.slice(cut);
              const left = leftRaw.trim();
              const right = rightRaw.trim();
              if (this.knownAdmin2.has(left) && this.knownAdmin3.has(right)) {
                const lStart = sp.start + (leftRaw.length - leftRaw.trimStart().length);
                const lEnd = lStart + left.length;
                const rStart = sp.start + cut + (rightRaw.length - rightRaw.trimStart().length);
                const rEnd = rStart + right.length;
                if (!(sp.slot === 'ADMIN2' && spNext.slot === 'ADMIN3' && sp.text === left)) {
                  repaired.push({ slot: 'ADMIN2', start: lStart, end: lEnd, text: rawText.slice(lStart, lEnd) });
                  repaired.push({ slot: 'ADMIN3', start: rStart, end: rEnd, text: rawText.slice(rStart, rEnd) });
                  notes.push(`校正区划边界: ${sp.text}+${spNext.text}->${left}/${right}`);
                  pairDone = true;
                  break;
                }
              }
            }
            if (pairDone) {
              idx += 2;
              continue;
            }
          }
        }

        if (
          sp.slot !== 'ADMIN2' &&
          sp.slot !== 'COUNTRY' &&
          sp.slot !== 'POI_NOISE' &&
          this.knownAdmin2.has(sp.text)
        ) {
          repaired.push({ slot: 'ADMIN2', start: sp.start, end: sp.end, text: sp.text });
          notes.push(`槽位修正: ${sp.slot}->ADMIN2(${sp.text})`);
          idx += 1;
          continue;
        }

        if (
          sp.slot === 'ADMIN2' &&
          this.knownAdmin3.has(sp.text) &&
          !this.knownAdmin2.has(sp.text)
        ) {
          repaired.push({ slot: 'ADMIN3', start: sp.start, end: sp.end, text: sp.text });
          notes.push(`县级市槽位修正: ADMIN2->ADMIN3(${sp.text})`);
          idx += 1;
          continue;
        }

        repaired.push(sp);
        idx += 1;
      }

      // Pass 1b: Structural CJK hierarchy & post-town zone/park repair
      const hierRepaired: AddressSpan[] = [];
      let prevAdmin2Text: string | null = null;
      let seenAdmin3H = false;
      let seenTownOrRoadH = false;
      let hIdx = 0;
      while (hIdx < repaired.length) {
        const sp = repaired[hIdx];
        const shiCount = sp.text.split('市').length - 1;
        if (
          sp.slot === 'ADMIN2' &&
          !seenAdmin3H &&
          !seenTownOrRoadH &&
          shiCount === 2 &&
          sp.text.endsWith('市')
        ) {
          const cut = sp.text.indexOf('市') + 1;
          const left = sp.text.slice(0, cut);
          const right = sp.text.slice(cut);
          if (left.length >= 2 && right.length >= 2 && left !== right) {
            hierRepaired.push({ slot: 'ADMIN2', start: sp.start, end: sp.start + cut, text: left });
            hierRepaired.push({ slot: 'ADMIN3', start: sp.start + cut, end: sp.end, text: right });
            notes.push(`拆分地级市+县级市: ${sp.text}->${left}/${right}`);
            prevAdmin2Text = left;
            seenAdmin3H = true;
            hIdx += 1;
            continue;
          }
        }

        if (
          sp.slot === 'ADMIN3' &&
          hIdx + 1 < repaired.length &&
          sp.end === repaired[hIdx + 1].start &&
          repaired[hIdx + 1].slot === 'POSTCODE' &&
          CJK_COUNTY_SUFFIXES.includes(repaired[hIdx + 1].text)
        ) {
          const spNext = repaired[hIdx + 1];
          const mergedA3 = rawText.slice(sp.start, spNext.end);
          hierRepaired.push({ slot: 'ADMIN3', start: sp.start, end: spNext.end, text: mergedA3 });
          notes.push(`区划后缀合并: ${sp.text}+${spNext.text}->ADMIN3(${mergedA3})`);
          seenAdmin3H = true;
          hIdx += 2;
          continue;
        }

        if (
          sp.slot === 'ADMIN3' &&
          prevAdmin2Text === null &&
          !seenAdmin3H &&
          !seenTownOrRoadH &&
          hIdx + 1 < repaired.length &&
          repaired[hIdx + 1].slot === 'ADMIN3' &&
          sp.text.endsWith('市') &&
          repaired[hIdx + 1].text !== sp.text &&
          endsWithAny(repaired[hIdx + 1].text, CJK_COUNTY_SUFFIXES)
        ) {
          const spNext = repaired[hIdx + 1];
          hierRepaired.push({ slot: 'ADMIN2', start: sp.start, end: sp.end, text: sp.text });
          hierRepaired.push(spNext);
          notes.push(`地级市层级校正: ${sp.text}+${spNext.text}->ADMIN2/ADMIN3`);
          prevAdmin2Text = sp.text;
          seenAdmin3H = true;
          hIdx += 2;
          continue;
        }

        if (
          sp.slot === 'ADMIN2' &&
          prevAdmin2Text !== null &&
          !seenAdmin3H &&
          !seenTownOrRoadH &&
          sp.text !== prevAdmin2Text &&
          endsWithAny(sp.text, CJK_COUNTY_SUFFIXES)
        ) {
          hierRepaired.push({ slot: 'ADMIN3', start: sp.start, end: sp.end, text: sp.text });
          notes.push(`县级市层级校正: ${prevAdmin2Text}+${sp.text}->ADMIN3`);
          seenAdmin3H = true;
          hIdx += 1;
          continue;
        }

        hierRepaired.push(sp);
        if (sp.slot === 'ADMIN2' && prevAdmin2Text === null) {
          prevAdmin2Text = sp.text;
        } else if (sp.slot === 'ADMIN3') {
          seenAdmin3H = true;
        } else if (sp.slot === 'TOWN' || sp.slot === 'ROAD') {
          seenTownOrRoadH = true;
        }
        hIdx += 1;
      }

      const zoneRepaired: AddressSpan[] = [];
      let seenAdmin3Z = false;
      let seenTownZ = false;
      let zIdx = 0;
      while (zIdx < hierRepaired.length) {
        const sp = hierRepaired[zIdx];
        if (seenTownZ || seenAdmin3Z) {
          if (zIdx + 1 < hierRepaired.length) {
            const spNext = hierRepaired[zIdx + 1];
            const mergeableLeft =
              sp.slot === 'ROAD' ||
              sp.slot === 'POI_NOISE' ||
              (seenTownZ && (sp.slot === 'TOWN' || sp.slot === 'ADMIN3' || sp.slot === 'RECIPIENT'));
            const mergeableRight =
              CJK_ZONE_BARE_SET.has(spNext.text) ||
              ((spNext.slot === 'POI_NOISE' || spNext.slot === 'ROAD') &&
                endsWithAny(sp.text + spNext.text, CJK_ZONE_SUFFIXES));
            if (
              sp.end === spNext.start &&
              mergeableLeft &&
              mergeableRight &&
              !endsWithAny(sp.text, CJK_NON_ZONE_PREFIX_ENDINGS) &&
              sp.text.length <= 6
            ) {
              const mergedTxt = rawText.slice(sp.start, spNext.end);
              zoneRepaired.push({ slot: 'POI_NOISE', start: sp.start, end: spNext.end, text: mergedTxt });
              notes.push(`园区合并校正: ${sp.text}+${spNext.text}->POI_NOISE(${mergedTxt})`);
              zIdx += 2;
              continue;
            }
          }

          if (
            (sp.slot === 'ADMIN3' || sp.slot === 'ROAD' || sp.slot === 'TOWN') &&
            sp.text.length >= 3 &&
            endsWithAny(sp.text, CJK_ZONE_SUFFIXES) &&
            (seenTownZ || (seenAdmin3Z && (sp.slot === 'ADMIN3' || sp.slot === 'ROAD')))
          ) {
            zoneRepaired.push({ slot: 'POI_NOISE', start: sp.start, end: sp.end, text: sp.text });
            notes.push(`园区槽位校正: ${sp.slot}->POI_NOISE(${sp.text})`);
            zIdx += 1;
            continue;
          }
        }

        zoneRepaired.push(sp);
        if (sp.slot === 'ADMIN3') seenAdmin3Z = true;
        else if (sp.slot === 'TOWN') seenTownZ = true;
        zIdx += 1;
      }

      repaired = zoneRepaired;
    } else {
      repaired = [...spans];
    }

    if (profile.dominant === 'en') {
      const coreSpans = repaired.filter((s) => s.slot !== 'POI_NOISE');
      const noiseSpans = repaired.filter((s) => s.slot === 'POI_NOISE');
      const noiseStart =
        noiseSpans.length > 0 ? Math.min(...noiseSpans.map((s) => s.start)) : rawText.length;
      const coreToks = tokens.filter((t) => t.end <= noiseStart);
      const tokTags = spansToBioes(coreToks, coreSpans);
      const tokSlots: Array<AddressSlot | null> = tokTags.map((t) =>
        t === 'O' ? null : (t.slice(t.indexOf('-') + 1) as AddressSlot)
      );

      let countryHint: string | null = null;
      const nCt = coreToks.length;
      if (nCt >= 2) {
        const tail2 = `${coreToks[nCt - 2].text} ${coreToks[nCt - 1].text}`.toLowerCase();
        if (this.enCountrySet.has(tail2)) {
          countryHint = tail2;
          tokSlots[nCt - 2] = 'COUNTRY';
          tokSlots[nCt - 1] = 'COUNTRY';
        }
      }
      if (countryHint === null && nCt >= 1 && this.enCountrySet.has(coreToks[nCt - 1].text.toLowerCase())) {
        countryHint = coreToks[nCt - 1].text.toLowerCase();
        if (tokSlots[nCt - 1] !== 'COUNTRY') notes.push(`修正国家槽位: ${coreToks[nCt - 1].text}`);
        tokSlots[nCt - 1] = 'COUNTRY';
      }

      let roadEndIdx = -1;
      for (let i = 0; i < nCt; i++) {
        if (EN_ROAD_SUFFIXES.has(coreToks[i].text.toLowerCase())) {
          roadEndIdx = i;
          if (i + 1 < nCt && coreToks[i + 1].text === '.') roadEndIdx = i + 1;
        }
      }
      const geoStart = roadEndIdx >= 0 ? roadEndIdx + 1 : 0;

      let i = geoStart;
      while (i < nCt) {
        if (coreToks[i].kind === 'punct') {
          if (tokSlots[i] !== 'MOBILE' && tokSlots[i] !== 'LANDLINE' && tokSlots[i] !== 'RECIPIENT') {
            tokSlots[i] = null;
          }
          i += 1;
          continue;
        }
        if (
          tokSlots[i] === 'COUNTRY' ||
          tokSlots[i] === 'MOBILE' ||
          tokSlots[i] === 'LANDLINE' ||
          tokSlots[i] === 'RECIPIENT'
        ) {
          i += 1;
          continue;
        }

        if (
          i + 2 < nCt &&
          coreToks[i].kind === 'digit' &&
          coreToks[i + 1].text === '-' &&
          coreToks[i + 2].kind === 'digit'
        ) {
          const candZip4 = `${coreToks[i].text}-${coreToks[i + 2].text}`;
          if (this.gazetteer.validatePostcode(candZip4, countryHint ?? 'USA')) {
            if (tokSlots[i] !== 'POSTCODE' || tokSlots[i + 1] !== 'POSTCODE' || tokSlots[i + 2] !== 'POSTCODE') {
              notes.push(`修正ZIP+4邮编: ${candZip4}`);
            }
            tokSlots[i] = tokSlots[i + 1] = tokSlots[i + 2] = 'POSTCODE';
            i += 3;
            continue;
          }
        }

        let matchedPcEnd = -1;
        for (const spanLen of [6, 5, 4, 3, 2]) {
          if (i + spanLen <= nCt) {
            const rawSub = rawText.slice(coreToks[i].start, coreToks[i + spanLen - 1].end);
            if (rawSub.length <= 10 && rawSub.includes(' ') && this.gazetteer.validatePostcode(rawSub, countryHint)) {
              matchedPcEnd = i + spanLen;
              break;
            }
          }
        }
        if (matchedPcEnd > 0) {
          const rawSub = rawText.slice(coreToks[i].start, coreToks[matchedPcEnd - 1].end);
          for (let k = i; k < matchedPcEnd; k++) {
            if (tokSlots[k] !== 'POSTCODE') {
              notes.push(`修正字母数字邮编: ${rawSub}`);
              break;
            }
          }
          for (let k = i; k < matchedPcEnd; k++) tokSlots[k] = 'POSTCODE';
          i = matchedPcEnd;
          continue;
        }

        if (coreToks[i].kind === 'digit' && this.gazetteer.validatePostcode(coreToks[i].text, countryHint)) {
          if (tokSlots[i] !== 'POSTCODE') notes.push(`修正数字邮编: ${coreToks[i].text}`);
          tokSlots[i] = 'POSTCODE';
          i += 1;
          continue;
        }

        if (i + 1 < nCt) {
          const bi = `${coreToks[i].text} ${coreToks[i + 1].text}`.toLowerCase();
          if (this.enAdmin2Set.has(bi)) {
            if (tokSlots[i] !== 'ADMIN2' || tokSlots[i + 1] !== 'ADMIN2') notes.push(`修正英文城市: ${bi}`);
            tokSlots[i] = tokSlots[i + 1] = 'ADMIN2';
            i += 2;
            continue;
          }
          if (this.enAdmin1Set.has(bi)) {
            if (tokSlots[i] !== 'ADMIN1' || tokSlots[i + 1] !== 'ADMIN1') notes.push(`修正英文州/省: ${bi}`);
            tokSlots[i] = tokSlots[i + 1] = 'ADMIN1';
            i += 2;
            continue;
          }
        }

        const lowW = coreToks[i].text.toLowerCase();
        if (this.enAdmin2Set.has(lowW) && !EN_UNIT_WORDS.has(lowW)) {
          if (tokSlots[i] !== 'ADMIN2') notes.push(`修正英文城市: ${coreToks[i].text}`);
          tokSlots[i] = 'ADMIN2';
          i += 1;
          continue;
        }
        if (this.enAdmin1Set.has(lowW) && !EN_UNIT_WORDS.has(lowW)) {
          if (tokSlots[i] !== 'ADMIN1') notes.push(`修正英文州/省: ${coreToks[i].text}`);
          tokSlots[i] = 'ADMIN1';
          i += 1;
          continue;
        }

        i += 1;
      }

      const rebuiltCore: AddressSpan[] = [];
      let curSlot: AddressSlot | null = null;
      let curStart = -1;
      let curEnd = -1;
      for (let k = 0; k < coreToks.length; k++) {
        const tk = coreToks[k];
        const sl = tokSlots[k];
        if (sl !== curSlot) {
          if (curSlot !== null) {
            rebuiltCore.push({ slot: curSlot, start: curStart, end: curEnd, text: rawText.slice(curStart, curEnd) });
          }
          if (sl !== null) {
            curSlot = sl;
            curStart = tk.start;
            curEnd = tk.end;
          } else {
            curSlot = null;
          }
        } else if (sl !== null) {
          curEnd = tk.end;
        }
      }
      if (curSlot !== null) {
        rebuiltCore.push({ slot: curSlot, start: curStart, end: curEnd, text: rawText.slice(curStart, curEnd) });
      }
      repaired = [...rebuiltCore, ...noiseSpans];
    }

    // Pass 3: Multilingual Phone & Label/Recipient Boundary Guard
    const scanText = normText.length === rawText.length ? normText : rawText;
    const matchedPhones: Array<[AddressSlot, number, number]> = [];
    const occupied: Array<[number, number]> = [];
    const isFree = (st: number, ed: number): boolean =>
      occupied.every(([os, oe]) => ed <= os || st >= oe);

    const groups: Array<[AddressSlot, readonly RegExp[]]> = [
      ['MOBILE', MOBILE_PATTERNS],
      ['LANDLINE', LANDLINE_PATTERNS],
    ];
    for (const [slotKind, patGroup] of groups) {
      for (const pat of patGroup) {
        pat.lastIndex = 0;
        let m: RegExpExecArray | null;
        while ((m = pat.exec(scanText)) !== null) {
          const st = m.index;
          const ed = st + m[0].length;
          if (isFree(st, ed)) {
            matchedPhones.push([slotKind, st, ed]);
            occupied.push([st, ed]);
          }
        }
      }
    }

    const cleanedSpans: AddressSpan[] = [];
    for (const sp of repaired) {
      const mLbl = LABEL_PREFIX_RE.exec(sp.text);
      if (mLbl && mLbl[0].length > 0 && mLbl[0].length < sp.text.length) {
        const ns = sp.start + mLbl[0].length;
        cleanedSpans.push({ slot: sp.slot, start: ns, end: sp.end, text: rawText.slice(ns, sp.end) });
        notes.push(`剥离标签前缀: ${sp.text}->${rawText.slice(ns, sp.end)}`);
        continue;
      }
      if (sp.slot === 'RECIPIENT' && endsWithAny(sp.text, RECIPIENT_GEO_SUFFIXES)) {
        notes.push(`防地名误判姓名: ${sp.text}`);
        continue;
      }
      cleanedSpans.push(sp);
    }
    repaired = cleanedSpans;

    if (matchedPhones.length > 0 && tokens.length > 0) {
      const tokTags = spansToBioes(tokens, repaired);
      const tokSlots: Array<AddressSlot | null> = tokTags.map((t) =>
        t === 'O' ? null : (t.slice(t.indexOf('-') + 1) as AddressSlot)
      );
      let phoneChanged = false;
      for (const [pSlot, pSt, pEd] of matchedPhones) {
        const idxs: number[] = [];
        for (let k = 0; k < tokens.length; k++) {
          if (tokens[k].start >= pSt && tokens[k].end <= pEd) idxs.push(k);
        }
        if (idxs.length === 0) continue;
        if (idxs.some((k) => tokSlots[k] !== pSlot)) {
          phoneChanged = true;
          for (const k of idxs) tokSlots[k] = pSlot;
          notes.push(`号码边界校验: ${pSlot}(${rawText.slice(pSt, pEd)})`);
        }
      }
      if (phoneChanged) {
        const rebuiltAll: AddressSpan[] = [];
        let curSl: AddressSlot | null = null;
        let curSt = -1;
        let curEd = -1;
        const phoneStarts = new Set(matchedPhones.map(([, st]) => st));
        for (let k = 0; k < tokens.length; k++) {
          const tk = tokens[k];
          const sl = tokSlots[k];
          const forceBreak = (sl === 'MOBILE' || sl === 'LANDLINE') && phoneStarts.has(tk.start);
          if (sl !== curSl || forceBreak) {
            if (curSl !== null) {
              rebuiltAll.push({ slot: curSl, start: curSt, end: curEd, text: rawText.slice(curSt, curEd) });
            }
            if (sl !== null) {
              curSl = sl;
              curSt = tk.start;
              curEd = tk.end;
            } else {
              curSl = null;
            }
          } else if (sl !== null) {
            curEd = tk.end;
          }
        }
        if (curSl !== null) {
          rebuiltAll.push({ slot: curSl, start: curSt, end: curEd, text: rawText.slice(curSt, curEd) });
        }
        repaired = rebuiltAll;
      }
    }

    return [repaired, notes];
  }

  public parse(rawText: string, strategy?: AddressInferenceStrategy): AddressCotResult {
    const tAll = performance.now();
    const useStrategy = strategy ?? this.draftStrategy;
    const steps: AddressReasoningStep[] = [];
    const failedExperts: string[] = [];
    let totalCalls = 0;
    let backtrackCount = 0;

    // Step 1
    const t1 = performance.now();
    const step1Warnings: string[] = [];
    let normText = rawText;
    let coreText = rawText;
    let noiseSpan: [number, number] | null = null;
    let coreProfile: ScriptProfile;
    let summary1: string;

    if (this.enableStep1Denoise) {
      normText = toHalfwidth1to1(rawText);
      const [repNorm, typoFixes] = repairTypos1to1(normText);
      normText = repNorm;
      [coreText, noiseSpan] = extractTrailingNoiseSpan(normText);
      coreProfile = detectScriptProfile(coreText);
      let caseFixed = false;
      if (coreProfile.dominant === 'en') {
        [coreText, caseFixed] = normalizeEnCase1to1(coreText);
      }
      summary1 = `script=${coreProfile.dominant}, noise=${noiseSpan ? 'yes' : 'no'}, typos=${typoFixes.length}, case_norm=${caseFixed}`;
      if (typoFixes.length > 0) step1Warnings.push(`错别字规范化: ${typoFixes.join(', ')}`);
      if (noiseSpan !== null) step1Warnings.push(`剥离尾部噪声[${noiseSpan[0]}:${noiseSpan[1]}]`);
    } else {
      coreProfile = detectScriptProfile(rawText);
      summary1 = `passthrough script=${coreProfile.dominant}`;
    }

    steps.push({
      stepId: 'step_1_normalize_denoise',
      stepName: '规范化与去噪',
      executorId: 'normalizer_v1',
      passed: true,
      confidence: 1.0,
      backtracked: false,
      durationMs: performance.now() - t1,
      summary: summary1,
      warnings: step1Warnings,
    });

    // Step 2
    const t2 = performance.now();
    const draft = this.runDraftOnCore(rawText, normText, coreText, noiseSpan, useStrategy);
    totalCalls += draft.calls;
    const draftHver = this.gazetteer.verifyAdminHierarchy(draft.spans);
    const hasCoreSlot = draft.spans.some(
      (s) => s.slot === 'ROAD' || s.slot === 'ADMIN2' || s.slot === 'ADMIN3' || s.slot === 'HOUSE_NO'
    );
    const step2Passed = draftHver.valid && draft.confidence >= this.confidenceThreshold && hasCoreSlot;
    const step2Warnings = [...draftHver.conflicts];
    if (draft.confidence < this.confidenceThreshold) {
      step2Warnings.push(`初稿置信度偏低: ${draft.confidence.toFixed(3)} < ${this.confidenceThreshold.toFixed(2)}`);
    }
    if (!hasCoreSlot) step2Warnings.push('初稿缺失核心地址槽位(ROAD/ADMIN2/ADMIN3/HOUSE_NO)');

    steps.push({
      stepId: 'step_2_draft_tagging',
      stepName: '多专家序列标注初稿',
      executorId: draft.selectedExperts.join('+'),
      passed: step2Passed,
      confidence: draft.confidence,
      backtracked: false,
      durationMs: performance.now() - t2,
      summary: `strategy=${useStrategy}, experts=[${draft.selectedExperts.join(',')}], spans=${draft.spans.length}, conf=${draft.confidence.toFixed(3)}`,
      warnings: step2Warnings,
    });

    // Step 3
    const t3 = performance.now();
    let curSpans = draft.spans;
    let curTags = draft.tags;
    let curConf = draft.confidence;
    let curHver = draftHver;
    const step3Warnings: string[] = [];
    let step3Backtracked = false;
    let step3Executor = 'gazetteer_verifier';

    const tryBacktrack = (
      baseSpans: readonly AddressSpan[],
      baseConf: number,
      baseHver: HierarchyVerificationResult
    ): {
      label: string;
      tags: string[];
      spans: AddressSpan[];
      conf: number;
      hver: HierarchyVerificationResult;
    } | null => {
      const altCands: Array<[string, string | null, AddressInferenceStrategy]> = [];
      for (const [eid, exp] of this.engine.experts.entries()) {
        if (draft.selectedExperts.includes(eid)) continue;
        if (coreProfile.dominant === 'en' && (exp.scriptSpecialty === 'zh_hans' || exp.scriptSpecialty === 'zh_hant')) {
          continue;
        }
        if ((coreProfile.dominant === 'zh_hans' || coreProfile.dominant === 'zh_hant') && exp.scriptSpecialty === 'en') {
          continue;
        }
        altCands.push([eid, eid, useStrategy]);
      }
      if (useStrategy !== 'soft_gating') altCands.push(['soft_gating', null, 'soft_gating']);

      const cmpTuple = (a: [number, number, number], b: [number, number, number]): boolean =>
        a[0] < b[0] || (a[0] === b[0] && (a[1] < b[1] || (a[1] === b[1] && a[2] < b[2])));

      const baseCore = baseSpans.some(
        (s) => s.slot === 'ROAD' || s.slot === 'ADMIN2' || s.slot === 'ADMIN3' || s.slot === 'HOUSE_NO'
      );
      let bestScore: [number, number, number] = [baseHver.conflicts.length, baseCore ? 0 : 1, -baseConf];
      let bestFound: {
        label: string;
        tags: string[];
        spans: AddressSpan[];
        conf: number;
        hver: HierarchyVerificationResult;
      } | null = null;

      for (const [label, forcedId, altStrat] of altCands) {
        const cand = this.runDraftOnCore(rawText, normText, coreText, noiseSpan, altStrat, forcedId);
        totalCalls += cand.calls;
        const cHver = this.gazetteer.verifyAdminHierarchy(cand.spans);
        const cNonNoise = cand.spans.filter((s) => s.slot !== 'POI_NOISE');
        const cCore = cNonNoise.some(
          (s) => s.slot === 'ROAD' || s.slot === 'ADMIN2' || s.slot === 'ADMIN3' || s.slot === 'HOUSE_NO'
        );
        if (!cCore || cNonNoise.length < 2 || cand.confidence < Math.max(baseConf + 0.05, this.confidenceThreshold)) {
          continue;
        }
        const score: [number, number, number] = [cHver.conflicts.length, 0, -cand.confidence];
        if (cmpTuple(score, bestScore)) {
          bestScore = score;
          bestFound = { label, tags: cand.tags, spans: cand.spans, conf: cand.confidence, hver: cHver };
        }
      }
      return bestFound;
    };

    if (this.enableStep3Backtrack && (draft.confidence < this.confidenceThreshold || !hasCoreSlot)) {
      const bt = tryBacktrack(curSpans, curConf, curHver);
      if (bt !== null) {
        curTags = bt.tags;
        curSpans = bt.spans;
        curConf = bt.conf;
        curHver = bt.hver;
        step3Backtracked = true;
        backtrackCount += 1;
        failedExperts.push(...draft.selectedExperts);
        step3Executor = `backtrack->${bt.label}`;
        step3Warnings.push(
          `触发步级回溯: ${draft.selectedExperts.join('+')} -> ${bt.label} (conf=${curConf.toFixed(3)})`
        );
      }
    }

    let repairNotes: string[] = [];
    if (this.enableStep3Repair) {
      [curSpans, repairNotes] = this.repairSpansWithGazetteer(
        rawText,
        normText,
        draft.tokens,
        curSpans,
        coreProfile
      );
      if (repairNotes.length > 0) {
        curTags = spansToBioes(draft.tokens, curSpans);
        curSpans = bioesToSpans(rawText, draft.tokens, curTags);
        curHver = this.gazetteer.verifyAdminHierarchy(curSpans);
        step3Warnings.push(...repairNotes);
      }
    }

    if (this.enableStep3Backtrack && !step3Backtracked && !curHver.valid) {
      const bt = tryBacktrack(curSpans, curConf, curHver);
      if (bt !== null) {
        curTags = bt.tags;
        curSpans = bt.spans;
        curConf = bt.conf;
        curHver = bt.hver;
        step3Backtracked = true;
        backtrackCount += 1;
        failedExperts.push(...draft.selectedExperts);
        step3Executor = `backtrack->${bt.label}`;
        step3Warnings.push(
          `冲突触发步级回溯: ${draft.selectedExperts.join('+')} -> ${bt.label} (conf=${curConf.toFixed(3)})`
        );
      }
    }

    steps.push({
      stepId: 'step_3_verify_repair_backtrack',
      stepName: '层级校验与残差纠错',
      executorId: step3Executor,
      passed: curHver.valid,
      confidence: curConf,
      backtracked: step3Backtracked,
      durationMs: performance.now() - t3,
      summary: `valid=${curHver.valid}, conflicts=${curHver.conflicts.length}, repairs=${repairNotes.length}, inferred=${Object.keys(curHver.inferredMissing).length}`,
      warnings: step3Warnings,
    });

    // Step 4
    const t4 = performance.now();
    const fields: Record<string, string[]> = {};
    for (const sp of curSpans) {
      if (!fields[sp.slot]) fields[sp.slot] = [];
      fields[sp.slot].push(sp.text);
    }

    const standardizedFields: Record<string, string> = {};
    for (const slot of ADDRESS_SLOTS) {
      if (fields[slot]) {
        const slotSpans = curSpans.filter((s) => s.slot === slot);
        let chosen = slotSpans[0];
        if (slotSpans.length > 1 && coreProfile.dominant !== 'en') {
          if (slot === 'ROAD') {
            chosen = slotSpans.find((s) => endsWithAny(s.text, CJK_ROAD_SUFFIXES)) ?? slotSpans[0];
          } else if (slot === 'ADMIN3') {
            chosen = slotSpans.find((s) => !CJK_ZONE_BARE_SET.has(s.text)) ?? slotSpans[0];
          }
        }
        const valForNorm =
          normText.length === rawText.length ? normText.slice(chosen.start, chosen.end) : chosen.text;
        standardizedFields[slot] = this.gazetteer.normalizeSlotValue(slot, valForNorm);
      }
    }
    for (const [k, v] of Object.entries(curHver.inferredMissing)) {
      if (v && !standardizedFields[k]) standardizedFields[k] = v;
    }

    let bilingualRoadAlt: string | null = null;
    if (standardizedFields.ROAD) {
      bilingualRoadAlt =
        this.gazetteer.lookupBilingualRoad(standardizedFields.ROAD) ??
        (fields.ROAD ? this.gazetteer.lookupBilingualRoad(fields.ROAD[0]) : null);
    }

    steps.push({
      stepId: 'step_4_standardize_output',
      stepName: '跨语种标准化输出',
      executorId: 'standardizer_v1',
      passed: true,
      confidence: curConf,
      backtracked: false,
      durationMs: performance.now() - t4,
      summary: `slots=${Object.keys(fields).length}, standardized=${Object.keys(standardizedFields).length}, bilingual_alt=${bilingualRoadAlt ?? 'none'}`,
      warnings: [],
    });

    return {
      rawText,
      normalizedText: normText,
      coreText,
      scriptProfile: coreProfile,
      tokens: draft.tokens,
      tags: curTags,
      spans: curSpans,
      fields,
      standardizedFields,
      inferredFields: { ...(curHver.inferredMissing as Record<string, string>) },
      bilingualRoadAlt,
      hierarchyVerification: curHver,
      trace: {
        steps,
        backtrackCount,
        failedExperts,
        totalExpertCalls: totalCalls,
        totalLatencyMs: performance.now() - tAll,
      },
    };
  }
}
