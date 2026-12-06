export type AddressSlot =
  | 'COUNTRY'
  | 'ADMIN1'
  | 'ADMIN2'
  | 'ADMIN3'
  | 'TOWN'
  | 'ROAD'
  | 'HOUSE_NO'
  | 'UNIT'
  | 'POSTCODE'
  | 'POI_NOISE'
  | 'RECIPIENT'
  | 'MOBILE'
  | 'LANDLINE';

export type ScriptLabel = 'zh_hans' | 'zh_hant' | 'en' | 'mixed';

export const ADDRESS_SLOTS: readonly AddressSlot[] = [
  'COUNTRY',
  'ADMIN1',
  'ADMIN2',
  'ADMIN3',
  'TOWN',
  'ROAD',
  'HOUSE_NO',
  'UNIT',
  'POSTCODE',
  'POI_NOISE',
  'RECIPIENT',
  'MOBILE',
  'LANDLINE',
];

function buildBioesTags(): readonly string[] {
  const tags: string[] = ['O'];
  for (const slot of ADDRESS_SLOTS) {
    tags.push(`B-${slot}`, `I-${slot}`, `E-${slot}`, `S-${slot}`);
  }
  return Object.freeze(tags);
}

export const BIOES_TAGS: readonly string[] = buildBioesTags();
export const TAG_TO_ID: ReadonlyMap<string, number> = new Map(
  BIOES_TAGS.map((tag, idx) => [tag, idx])
);
export const ID_TO_TAG: readonly string[] = BIOES_TAGS;

const SIMP_MARKER_CHARS = new Set(
  '国省区县镇乡号楼栋门东广湾龙园华邮汇岛卫厅凤阳宝兴双总机场关边馆桥铁站条业厦联达荣丰庆丽莲兰环观涌'.split(
    ''
  )
);
const TRAD_MARKER_CHARS = new Set(
  '國臺區縣鎮鄉號樓棟門東廣灣龍園華郵匯島衛廳鳳陽寶興雙總機場關邊館橋鐵站條業廈聯達榮豐慶麗蓮蘭環觀彌邨'.split(
    ''
  )
);

export interface AddressContract {
  readonly contractId: string;
  readonly slots: readonly AddressSlot[];
  readonly bioesTags: readonly string[];
  readonly numClasses: number;
  readonly supportedScripts: readonly ScriptLabel[];
}

export const DEFAULT_ADDRESS_CONTRACT: AddressContract = Object.freeze({
  contractId: 'mns.address_bioes.v2',
  slots: ADDRESS_SLOTS,
  bioesTags: BIOES_TAGS,
  numClasses: BIOES_TAGS.length,
  supportedScripts: ['zh_hans', 'zh_hant', 'en', 'mixed'] as const,
});

export interface AddressToken {
  readonly text: string;
  readonly start: number;
  readonly end: number;
  readonly kind: 'cjk' | 'alpha' | 'digit' | 'mask' | 'punct';
}

export interface AddressSpan {
  readonly slot: AddressSlot;
  readonly start: number;
  readonly end: number;
  readonly text: string;
}

export interface ScriptProfile {
  readonly dominant: ScriptLabel;
  readonly cjkRatio: number;
  readonly latinRatio: number;
  readonly simpMarkers: number;
  readonly tradMarkers: number;
}

export interface AddressExample {
  readonly text: string;
  readonly script: ScriptLabel;
  readonly spans: readonly AddressSpan[];
}

export interface SlotMetric {
  slot: AddressSlot;
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface AddressEvalReport {
  sampleCount: number;
  tokenCount: number;
  tokenAccuracy: number;
  microF1: number;
  macroF1: number;
  fullAddressEm: number;
  avgLatencyMs: number;
  perSlot: SlotMetric[];
}

export function isCjkChar(ch: string): boolean {
  const code = ch.charCodeAt(0);
  return (
    (code >= 0x4e00 && code <= 0x9fff) ||
    (code >= 0x3400 && code <= 0x4dbf) ||
    (code >= 0xf900 && code <= 0xfaff)
  );
}

const SHARED_CJK_CHARS = new Set(['省', '站', '涌']);

export function detectScriptProfile(text: string): ScriptProfile {
  let cjk = 0;
  let latin = 0;
  let simp = 0;
  let trad = 0;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (isCjkChar(ch)) {
      cjk += 1;
      if (SIMP_MARKER_CHARS.has(ch) && !SHARED_CJK_CHARS.has(ch)) simp += 1;
      if (TRAD_MARKER_CHARS.has(ch) && !SHARED_CJK_CHARS.has(ch)) trad += 1;
    } else if ((ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z')) {
      latin += 1;
    }
  }
  const denom = Math.max(1, cjk + latin);
  const cjkRatio = cjk / denom;
  const latinRatio = latin / denom;

  let dominant: ScriptLabel;
  if (
    (cjk > 0 && latin >= 5 && cjkRatio >= 0.15 && latinRatio >= 0.2) ||
    (simp >= 1 && trad >= 1)
  ) {
    dominant = 'mixed';
  } else if (latin > 0 && cjk === 0) {
    dominant = 'en';
  } else if (trad > simp) {
    dominant = 'zh_hant';
  } else if (cjk > 0) {
    dominant = 'zh_hans';
  } else {
    dominant = 'en';
  }

  return {
    dominant,
    cjkRatio: Number(cjkRatio.toFixed(4)),
    latinRatio: Number(latinRatio.toFixed(4)),
    simpMarkers: simp,
    tradMarkers: trad,
  };
}

export function tokenizeAddress(text: string): AddressToken[] {
  const tokens: AddressToken[] = [];
  const n = text.length;
  let i = 0;
  while (i < n) {
    const ch = text[i];
    if (/\s/.test(ch)) {
      i += 1;
      continue;
    }
    if (isCjkChar(ch)) {
      tokens.push({ text: ch, start: i, end: i + 1, kind: 'cjk' });
      i += 1;
      continue;
    }
    if ((ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z')) {
      let j = i + 1;
      while (j < n && ((text[j] >= 'A' && text[j] <= 'Z') || (text[j] >= 'a' && text[j] <= 'z'))) {
        j += 1;
      }
      tokens.push({ text: text.slice(i, j), start: i, end: j, kind: 'alpha' });
      i = j;
      continue;
    }
    if (ch >= '0' && ch <= '9') {
      let j = i + 1;
      while (j < n && text[j] >= '0' && text[j] <= '9') {
        j += 1;
      }
      tokens.push({ text: text.slice(i, j), start: i, end: j, kind: 'digit' });
      i = j;
      continue;
    }
    if (ch === '*' || ch === '＊') {
      let j = i + 1;
      while (j < n && (text[j] === '*' || text[j] === '＊')) {
        j += 1;
      }
      tokens.push({ text: text.slice(i, j), start: i, end: j, kind: 'mask' });
      i = j;
      continue;
    }
    tokens.push({ text: ch, start: i, end: i + 1, kind: 'punct' });
    i += 1;
  }
  return tokens;
}

export function spansToBioes(
  tokens: readonly AddressToken[],
  spans: readonly AddressSpan[]
): string[] {
  const tags = new Array<string>(tokens.length).fill('O');
  for (const sp of spans) {
    const matched: number[] = [];
    for (let i = 0; i < tokens.length; i++) {
      if (tokens[i].start >= sp.start && tokens[i].end <= sp.end) {
        matched.push(i);
      }
    }
    if (matched.length === 0) continue;
    if (matched.length === 1) {
      tags[matched[0]] = `S-${sp.slot}`;
    } else {
      tags[matched[0]] = `B-${sp.slot}`;
      for (let k = 1; k < matched.length - 1; k++) {
        tags[matched[k]] = `I-${sp.slot}`;
      }
      tags[matched[matched.length - 1]] = `E-${sp.slot}`;
    }
  }
  return tags;
}

export function bioesToSpans(
  rawText: string,
  tokens: readonly AddressToken[],
  tags: readonly string[]
): AddressSpan[] {
  const spans: AddressSpan[] = [];
  let curSlot: AddressSlot | null = null;
  let curStart = -1;
  let curEnd = -1;

  const flush = () => {
    if (curSlot !== null && curStart >= 0 && curEnd >= curStart) {
      spans.push({
        slot: curSlot,
        start: curStart,
        end: curEnd,
        text: rawText.slice(curStart, curEnd),
      });
    }
    curSlot = null;
    curStart = -1;
    curEnd = -1;
  };

  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    const tag = tags[i];
    if (tag === 'O' || !tag.includes('-')) {
      flush();
      continue;
    }
    const dashIdx = tag.indexOf('-');
    const prefix = tag.slice(0, dashIdx);
    const slot = tag.slice(dashIdx + 1) as AddressSlot;
    if (prefix === 'S') {
      flush();
      spans.push({
        slot,
        start: tok.start,
        end: tok.end,
        text: rawText.slice(tok.start, tok.end),
      });
    } else if (prefix === 'B') {
      flush();
      curSlot = slot;
      curStart = tok.start;
      curEnd = tok.end;
    } else if (prefix === 'I') {
      if (curSlot === slot) {
        curEnd = tok.end;
      } else {
        flush();
        curSlot = slot;
        curStart = tok.start;
        curEnd = tok.end;
      }
    } else if (prefix === 'E') {
      if (curSlot === slot) {
        curEnd = tok.end;
        flush();
      } else {
        flush();
        spans.push({
          slot,
          start: tok.start,
          end: tok.end,
          text: rawText.slice(tok.start, tok.end),
        });
      }
    }
  }
  flush();
  return spans;
}

export function evaluateAddressPredictions(
  goldExamples: readonly AddressExample[],
  predTagSequences: readonly (readonly string[])[],
  totalLatencyMs = 0
): AddressEvalReport {
  if (goldExamples.length !== predTagSequences.length) {
    throw new Error('goldExamples and predTagSequences must have equal length.');
  }
  let totalTokens = 0;
  let correctTokens = 0;
  let fullEmCount = 0;

  const tpMap = new Map<AddressSlot, number>(ADDRESS_SLOTS.map((s) => [s, 0]));
  const fpMap = new Map<AddressSlot, number>(ADDRESS_SLOTS.map((s) => [s, 0]));
  const fnMap = new Map<AddressSlot, number>(ADDRESS_SLOTS.map((s) => [s, 0]));

  for (let idx = 0; idx < goldExamples.length; idx++) {
    const ex = goldExamples[idx];
    const predTags = predTagSequences[idx];
    const tokens = tokenizeAddress(ex.text);
    const goldTags = spansToBioes(tokens, ex.spans);
    if (predTags.length !== goldTags.length) {
      throw new Error(`Tag length mismatch: expected ${goldTags.length}, got ${predTags.length}`);
    }
    for (let i = 0; i < goldTags.length; i++) {
      totalTokens += 1;
      if (goldTags[i] === predTags[i]) correctTokens += 1;
    }

    const goldSet = new Set(ex.spans.map((sp) => `${sp.slot}:${sp.start}:${sp.end}`));
    const predSpans = bioesToSpans(ex.text, tokens, predTags);
    const predSet = new Set(predSpans.map((sp) => `${sp.slot}:${sp.start}:${sp.end}`));

    if (goldSet.size === predSet.size && [...goldSet].every((k) => predSet.has(k))) {
      fullEmCount += 1;
    }

    for (const k of predSet) {
      const slot = k.split(':')[0] as AddressSlot;
      if (goldSet.has(k)) tpMap.set(slot, (tpMap.get(slot) ?? 0) + 1);
      else fpMap.set(slot, (fpMap.get(slot) ?? 0) + 1);
    }
    for (const k of goldSet) {
      const slot = k.split(':')[0] as AddressSlot;
      if (!predSet.has(k)) fnMap.set(slot, (fnMap.get(slot) ?? 0) + 1);
    }
  }

  const perSlot: SlotMetric[] = [];
  const activeF1s: number[] = [];
  let totalTp = 0;
  let totalFp = 0;
  let totalFn = 0;

  for (const slot of ADDRESS_SLOTS) {
    const tp = tpMap.get(slot) ?? 0;
    const fp = fpMap.get(slot) ?? 0;
    const fn = fnMap.get(slot) ?? 0;
    totalTp += tp;
    totalFp += fp;
    totalFn += fn;
    const support = tp + fn;
    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
    perSlot.push({ slot, precision, recall, f1, support });
    if (support > 0) activeF1s.push(f1);
  }

  const microP = totalTp + totalFp > 0 ? totalTp / (totalTp + totalFp) : 0;
  const microR = totalTp + totalFn > 0 ? totalTp / (totalTp + totalFn) : 0;
  const microF1 = microP + microR > 0 ? (2 * microP * microR) / (microP + microR) : 0;
  const macroF1 =
    activeF1s.length > 0 ? activeF1s.reduce((a, b) => a + b, 0) / activeF1s.length : 0;
  const n = Math.max(1, goldExamples.length);

  return {
    sampleCount: goldExamples.length,
    tokenCount: totalTokens,
    tokenAccuracy: correctTokens / Math.max(1, totalTokens),
    microF1,
    macroF1,
    fullAddressEm: fullEmCount / n,
    avgLatencyMs: Number((totalLatencyMs / n).toFixed(4)),
    perSlot,
  };
}
