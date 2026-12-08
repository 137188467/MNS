import {
  AddressContract,
  AddressExample,
  AddressSlot,
  AddressSpan,
  AddressToken,
  BIOES_TAGS,
  DEFAULT_ADDRESS_CONTRACT,
  ID_TO_TAG,
  ScriptLabel,
  ScriptProfile,
  TAG_TO_ID,
  bioesToSpans,
  detectScriptProfile,
  spansToBioes,
  tokenizeAddress,
} from './addressSchema';
import { computePacketChecksum, freezeKnowledgePacket } from './crypto';
import { CpuMlp, createSeededRng } from './mlp';
import {
  EpochMetric,
  KnowledgePacket,
  ModelSnapshot,
  SequenceKnowledgeSample,
} from './types';

export const ADDRESS_FEATURE_DIM = 112;

const SIMP_MARKERS = new Set(
  '国省区县镇乡号楼栋门东广湾龙园华邮汇岛卫厅凤阳宝兴双总机场关边馆桥铁站条业厦联达荣丰庆丽莲兰环观涌'.split(
    ''
  )
);
const TRAD_MARKERS = new Set(
  '國臺區縣鎮鄉號樓棟門東廣灣龍園華郵匯島衛廳鳳陽寶興雙總機場關邊館橋鐵站條業廈聯達榮豐慶麗蓮蘭環觀彌邨'.split(
    ''
  )
);

const KW_COUNTRY = new Set(['中国', '中國', '香港', '澳门', '澳門', '台湾', '台灣', 'usa', 'us', 'uk', 'canada', 'ca', 'australia', 'au', 'hk', 'tw', 'cn', 'china']);
const KW_ADMIN1 = new Set(['省', '州', 'ny', 'ca', 'tx', 'fl', 'wa', 'on', 'bc', 'nsw', 'vic', 'california', 'texas', 'york']);
const KW_ADMIN2 = new Set(['市', '郡', '盟', 'city', 'london', 'toronto', 'sydney', 'seattle', 'austin', 'boston']);
const KW_ADMIN3 = new Set(['区', '區', '县', '縣', '旗', '乡', '鄉']);
const KW_TOWN = new Set(['街', '道', '镇', '鎮', '乡', '鄉', '里', '村', '堂']);
const KW_ROAD = new Set(['路', '街', '道', '段', 'st', 'ave', 'rd', 'blvd', 'dr', 'ln', 'way', 'pl', 'street', 'avenue', 'road', 'boulevard', 'drive', 'parkway']);
const KW_HOUSE = new Set(['号', '號', '弄', '巷', 'no', '#']);
const KW_UNIT = new Set(['栋', '棟', '幢', '座', '单', '單', '元', '楼', '樓', '层', '層', '室', '房', '户', '戶', '邨', '苑', '棚', '档', '檔', '排', '铺', '舖', '仓', '倉', 'apt', 'suite', 'ste', 'unit', 'flat', 'fl', 'rm', 'bldg', 'tower', 'block']);
const KW_NOISE = new Set(['备', '備', '注', '註', '丰', '巢', '快', '递', '遞', '柜', '櫃', '工', '作', '日', '送', '达', '達', '放', '近', '致']);
const KW_RECIPIENT_TITLE = new Set(['先', '生', '女', '士', '小', '姐', '总', '總', '老', '师', '師', '收', '转', '轉', '交', 'mr', 'ms', 'mrs', 'miss', 'dr', 'attn']);
const KW_PHONE_CUE = new Set(['手', '机', '機', '电', '電', '话', '話', '固', '座', '分', '转', '轉', 'tel', 'phone', 'mob', 'mobile', 'cell', 'ext', 'call']);
const KW_SURNAME = new Set(
  '王李张刘陈杨黄赵周吴徐孙马朱胡郭何高林罗郑梁谢宋唐许韩冯邓曹彭曾肖田董袁潘于蒋蔡余杜叶程苏魏吕丁任沈姚卢姜崔钟谭陆汪范金石廖贾夏韦傅方白邹孟熊秦邱江尹薛闫段雷侯龙史陶黎贺顾毛郝龚邵万钱严覃武戴莫孔向汤張劉陳楊黃趙吳馬許韓鄧謝蘇呂蔣葉盧鍾陸譚賈韋賴歐陽'.split(
    ''
  )
);
const PHONE_SEP_TOKENS = new Set(['-', '#', ',', '(', ')', '+', '转', '轉', 'ext']);
const EXT_SEP_TOKENS = new Set(['-', '#', ',', '转', '轉', 'ext']);
const COLON_OR_RECIP_MARKERS = new Set([':', '：', '收', '转', '轉']);

const utf8Encoder = new TextEncoder();

export function fnv1a32(text: string): number {
  const bytes = utf8Encoder.encode(text);
  let h = 0x811c9dc5;
  for (let i = 0; i < bytes.length; i++) {
    h = Math.imul(h ^ bytes[i], 0x01000193) >>> 0;
  }
  return h;
}

function addHashedFeature(
  feats: number[],
  key: string,
  offset: number,
  buckets: number,
  weight = 1.0
): void {
  const h = fnv1a32(key);
  const idx = h % buckets;
  const sign = ((h >>> 16) & 1) === 0 ? 1.0 : -1.0;
  feats[offset + idx] += sign * weight;
}

export function extractAddressTokenFeatures(
  tokens: readonly AddressToken[],
  index: number
): number[] {
  const feats = new Array<number>(ADDRESS_FEATURE_DIM).fill(0);
  const n = tokens.length;
  const tok = tokens[index];
  const low = tok.text.toLowerCase();

  addHashedFeature(feats, `w:${low}`, 0, 24, 1.0);
  if (low.length >= 1) {
    addHashedFeature(feats, `p1:${low[0]}`, 24, 16, 0.7);
    addHashedFeature(feats, `s1:${low[low.length - 1]}`, 24, 16, 0.7);
  }
  if (low.length >= 2) {
    addHashedFeature(feats, `s2:${low.slice(-2)}`, 24, 16, 0.7);
  }

  const prevTok = index > 0 ? tokens[index - 1] : null;
  const nextTok = index + 1 < n ? tokens[index + 1] : null;
  const prev2Tok = index > 1 ? tokens[index - 2] : null;
  const next2Tok = index + 2 < n ? tokens[index + 2] : null;

  addHashedFeature(feats, `prev:${prevTok ? prevTok.text.toLowerCase() : '<BOS>'}`, 40, 12, 0.9);
  addHashedFeature(feats, `next:${nextTok ? nextTok.text.toLowerCase() : '<EOS>'}`, 52, 12, 0.9);
  addHashedFeature(feats, `p2:${prev2Tok ? prev2Tok.text.toLowerCase() : '<BOS2>'}`, 64, 8, 0.6);
  addHashedFeature(feats, `n2:${next2Tok ? next2Tok.text.toLowerCase() : '<EOS2>'}`, 64, 8, 0.6);

  if (prevTok) {
    addHashedFeature(feats, `bi_l:${prevTok.text.toLowerCase()}_${low}`, 24, 16, 0.5);
  }
  if (nextTok) {
    addHashedFeature(feats, `bi_r:${low}_${nextTok.text.toLowerCase()}`, 24, 16, 0.5);
  }

  const base = 72;
  const isUpper = tok.kind === 'alpha' && tok.text === tok.text.toUpperCase();
  const isTitle =
    tok.kind === 'alpha' && tok.text[0] === tok.text[0].toUpperCase() && !isUpper;

  feats[base + 0] = n > 1 ? index / Math.max(1, n - 1) : 0;
  feats[base + 1] = index === 0 ? 1 : 0;
  feats[base + 2] = index === n - 1 ? 1 : 0;
  feats[base + 3] = tok.kind === 'cjk' ? 1 : 0;
  feats[base + 4] = tok.kind === 'alpha' ? 1 : 0;
  feats[base + 5] = tok.kind === 'digit' ? 1 : 0;
  feats[base + 6] = tok.kind === 'punct' ? 1 : 0;
  feats[base + 7] = isUpper ? 1 : 0;
  feats[base + 8] = isTitle ? 1 : 0;
  feats[base + 9] = tok.kind === 'digit' ? Math.min(1, tok.text.length / 6) : 0;
  feats[base + 10] = tok.kind === 'digit' && (tok.text.length === 5 || tok.text.length === 6) ? 1 : 0;
  feats[base + 11] = tok.kind === 'cjk' && SIMP_MARKERS.has(tok.text) ? 1 : 0;
  feats[base + 12] = tok.kind === 'cjk' && TRAD_MARKERS.has(tok.text) ? 1 : 0;

  feats[base + 13] = KW_COUNTRY.has(low) ? 1 : 0;
  feats[base + 14] = KW_ADMIN1.has(low) ? 1 : 0;
  const isMarketShi =
    low === '市' &&
    ((nextTok !== null && (nextTok.text === '场' || nextTok.text === '場')) ||
      (prevTok !== null && (prevTok.text === '超' || prevTok.text === '夜' || prevTok.text === '集')));
  feats[base + 15] = KW_ADMIN2.has(low) && !isMarketShi ? 1 : 0;
  feats[base + 16] = KW_ADMIN3.has(low) ? 1 : 0;
  feats[base + 17] = KW_TOWN.has(low) ? 1 : 0;
  feats[base + 18] = KW_ROAD.has(low) ? 1 : 0;
  feats[base + 19] = KW_HOUSE.has(low) ? 1 : 0;
  feats[base + 20] = KW_UNIT.has(low) ? 1 : 0;
  feats[base + 21] = KW_NOISE.has(low) ? 1 : 0;
  feats[base + 22] = prevTok && prevTok.kind === 'digit' ? 1 : 0;
  feats[base + 23] = nextTok && nextTok.kind === 'digit' ? 1 : 0;

  // 16 contact / phone (mobile, virtual ext, 700, 95013, landline) / mask features [96..111]
  feats[base + 24] = tok.kind === 'mask' ? 1 : 0;
  feats[base + 25] =
    (prevTok !== null && prevTok.kind === 'mask') || (nextTok !== null && nextTok.kind === 'mask')
      ? 1
      : 0;
  feats[base + 26] =
    tok.kind === 'digit' &&
    tok.text.length === 11 &&
    tok.text[0] === '1' &&
    tok.text[1] >= '3' &&
    tok.text[1] <= '9'
      ? 1
      : 0;
  feats[base + 27] =
    tok.kind === 'digit' && tok.text.length >= 11 && tok.text.startsWith('700') ? 1 : 0;
  feats[base + 28] =
    tok.kind === 'digit' && tok.text.length >= 9 && tok.text.startsWith('95013') ? 1 : 0;
  feats[base + 29] =
    tok.kind === 'digit' &&
    (tok.text === '400' ||
      tok.text === '800' ||
      ((tok.text.length === 3 || tok.text.length === 4) && tok.text[0] === '0'))
      ? 1
      : 0;
  feats[base + 30] = tok.kind === 'digit' && (tok.text.length === 7 || tok.text.length === 8) ? 1 : 0;
  feats[base + 31] =
    tok.kind === 'digit' &&
    tok.text.length === 3 &&
    tok.text[0] === '1' &&
    tok.text[1] >= '3' &&
    tok.text[1] <= '9' &&
    nextTok !== null &&
    (nextTok.kind === 'mask' || nextTok.kind === 'punct')
      ? 1
      : 0;
  feats[base + 32] =
    tok.kind === 'digit' &&
    (tok.text === '700' || tok.text === '95013') &&
    nextTok !== null &&
    (nextTok.kind === 'mask' || nextTok.kind === 'punct' || nextTok.kind === 'digit')
      ? 1
      : 0;
  feats[base + 33] =
    PHONE_SEP_TOKENS.has(low) &&
    ((prevTok !== null && (prevTok.kind === 'digit' || prevTok.kind === 'mask')) ||
      (nextTok !== null && (nextTok.kind === 'digit' || nextTok.kind === 'mask')))
      ? 1
      : 0;
  feats[base + 34] = KW_PHONE_CUE.has(low) ? 1 : 0;
  feats[base + 35] = KW_RECIPIENT_TITLE.has(low) ? 1 : 0;
  feats[base + 36] = tok.kind === 'cjk' && KW_SURNAME.has(tok.text) ? 1 : 0;
  feats[base + 37] =
    (prevTok !== null && COLON_OR_RECIP_MARKERS.has(prevTok.text)) ||
    (prev2Tok !== null && (prev2Tok.text === ':' || prev2Tok.text === '：'))
      ? 1
      : 0;
  feats[base + 38] = nextTok !== null && KW_RECIPIENT_TITLE.has(nextTok.text.toLowerCase()) ? 1 : 0;
  feats[base + 39] =
    (tok.kind === 'digit' || tok.kind === 'mask') &&
    tok.text.length >= 3 &&
    tok.text.length <= 6 &&
    prevTok !== null &&
    EXT_SEP_TOKENS.has(prevTok.text.toLowerCase())
      ? 1
      : 0;

  return feats;
}

function splitTag(tag: string): [string, string] {
  if (tag === 'O' || !tag.includes('-')) return ['O', ''];
  const idx = tag.indexOf('-');
  return [tag.slice(0, idx), tag.slice(idx + 1)];
}

export function isLegalBioesStart(tag: string): boolean {
  const [p] = splitTag(tag);
  return p === 'O' || p === 'B' || p === 'S';
}

export function isLegalBioesEnd(tag: string): boolean {
  const [p] = splitTag(tag);
  return p === 'O' || p === 'E' || p === 'S';
}

export function isLegalBioesTransition(prevTag: string, nextTag: string): boolean {
  const [p1, s1] = splitTag(prevTag);
  const [p2, s2] = splitTag(nextTag);
  if (p1 === 'O' || p1 === 'E' || p1 === 'S') {
    return p2 === 'O' || p2 === 'B' || p2 === 'S';
  }
  return (p2 === 'I' || p2 === 'E') && s1 === s2;
}

const START_OK: boolean[] = BIOES_TAGS.map((t) => isLegalBioesStart(t));
const END_OK: boolean[] = BIOES_TAGS.map((t) => isLegalBioesEnd(t));
const PREV_ALLOWED: number[][] = BIOES_TAGS.map((nextT) => {
  const allowed: number[] = [];
  for (let i = 0; i < BIOES_TAGS.length; i++) {
    if (isLegalBioesTransition(BIOES_TAGS[i], nextT)) allowed.push(i);
  }
  return allowed;
});

const EN_DOT_ABBR_PREFIXES = new Set([
  'st',
  'ave',
  'rd',
  'blvd',
  'dr',
  'ln',
  'apt',
  'ste',
  'fl',
  'no',
  'ext',
  'mr',
  'ms',
  'mrs',
  'mt',
  'ft',
  'n',
  's',
  'e',
  'w',
  'ne',
  'nw',
  'se',
  'sw',
]);

export function computeDecodeConstraints(
  tokens: readonly AddressToken[],
  boundaryAfter?: readonly boolean[] | null
): { forceOMask: boolean[]; hardBoundaryBefore: boolean[] } {
  const n = tokens.length;
  const forceOMask = new Array<boolean>(n).fill(false);
  const hardBoundaryBefore = new Array<boolean>(n).fill(false);

  for (let i = 0; i < n; i++) {
    const tok = tokens[i];
    if (i > 0 && boundaryAfter) {
      const prevEnd = tokens[i - 1].end;
      const curStart = tok.start;
      const lo = Math.max(0, prevEnd - 1);
      const hi = Math.min(boundaryAfter.length, Math.max(curStart, prevEnd));
      for (let pos = lo; pos < hi; pos++) {
        if (boundaryAfter[pos]) {
          hardBoundaryBefore[i] = true;
          break;
        }
      }
    }

    if (tok.kind !== 'punct') continue;

    const prevTok = i > 0 ? tokens[i - 1] : null;
    const nextTok = i + 1 < n ? tokens[i + 1] : null;
    const ch = tok.text;

    let keepPunct = false;
    if (ch === '-') {
      if (
        prevTok &&
        nextTok &&
        (prevTok.kind === 'digit' || prevTok.kind === 'mask') &&
        (nextTok.kind === 'digit' || nextTok.kind === 'mask')
      ) {
        keepPunct = true;
      }
    } else if (ch === '#') {
      if (
        prevTok &&
        nextTok &&
        (prevTok.kind === 'digit' || prevTok.kind === 'mask') &&
        (nextTok.kind === 'digit' || nextTok.kind === 'mask')
      ) {
        keepPunct = true;
      }
    } else if (ch === '/') {
      if (prevTok && nextTok && prevTok.kind === 'digit' && nextTok.kind === 'digit') {
        keepPunct = true;
      }
    } else if (ch === '+') {
      if (nextTok && nextTok.kind === 'digit') {
        keepPunct = true;
      }
    } else if (ch === '.') {
      if (prevTok && prevTok.kind === 'alpha' && EN_DOT_ABBR_PREFIXES.has(prevTok.text.toLowerCase())) {
        keepPunct = true;
      } else if (prevTok && nextTok && prevTok.kind === 'digit' && nextTok.kind === 'digit') {
        keepPunct = true;
      }
    } else if (
      ch === '(' ||
      ch === ')' ||
      ch === '（' ||
      ch === '）' ||
      ch === '【' ||
      ch === '】' ||
      ch === '[' ||
      ch === ']'
    ) {
      keepPunct = true;
    } else if (ch === ':' || ch === '：') {
      if (i >= 2) {
        const cue2 = tokens[i - 2].text + tokens[i - 1].text;
        if (
          cue2 === '备注' ||
          cue2 === '備註' ||
          cue2 === '留言' ||
          cue2 === '说明' ||
          cue2 === '說明' ||
          cue2 === '提示'
        ) {
          keepPunct = true;
        }
      }
    } else if (ch === ',' || ch === '，') {
      if (
        prevTok &&
        nextTok &&
        (prevTok.kind === 'digit' || prevTok.kind === 'mask') &&
        (nextTok.kind === 'digit' || nextTok.kind === 'mask') &&
        nextTok.text.length >= 3 &&
        nextTok.text.length <= 6
      ) {
        keepPunct = true;
      }
    }

    if (!keepPunct) {
      forceOMask[i] = true;
    }
  }

  return { forceOMask, hardBoundaryBefore };
}

export function viterbiDecodeBioes(
  probsSeq: ReadonlyArray<readonly number[]>,
  options?: {
    forceOMask?: readonly boolean[] | null;
    hardBoundaryBefore?: readonly boolean[] | null;
  }
): string[] {
  const tLen = probsSeq.length;
  if (tLen === 0) return [];
  const numTags = BIOES_TAGS.length;
  const negInf = -1e18;
  const forceOMask = options?.forceOMask ?? null;
  const hardBoundaryBefore = options?.hardBoundaryBefore ?? null;

  const dp: number[][] = Array.from({ length: tLen }, () => new Array(numTags).fill(negInf));
  const backptr: number[][] = Array.from({ length: tLen }, () => new Array(numTags).fill(-1));

  const forceO0 = forceOMask !== null && forceOMask.length > 0 ? Boolean(forceOMask[0]) : false;
  for (let c = 0; c < numTags; c++) {
    if (!START_OK[c]) continue;
    if (forceO0 && c !== 0) continue;
    dp[0][c] = Math.log(Math.max(1e-9, probsSeq[0][c]));
  }

  for (let t = 1; t < tLen; t++) {
    const fO = forceOMask !== null && t < forceOMask.length ? Boolean(forceOMask[t]) : false;
    const hB =
      hardBoundaryBefore !== null && t < hardBoundaryBefore.length
        ? Boolean(hardBoundaryBefore[t])
        : false;
    for (let c = 0; c < numTags; c++) {
      if (fO && c !== 0) continue;
      if (hB && !START_OK[c]) continue;
      const emit = Math.log(Math.max(1e-9, probsSeq[t][c]));
      let bestScore = negInf;
      let bestPrev = -1;
      const allowed = PREV_ALLOWED[c];
      for (let k = 0; k < allowed.length; k++) {
        const p = allowed[k];
        const prevV = dp[t - 1][p];
        if (prevV <= negInf * 0.5) continue;
        const cand = prevV + emit;
        if (cand > bestScore) {
          bestScore = cand;
          bestPrev = p;
        }
      }
      dp[t][c] = bestScore;
      backptr[t][c] = bestPrev;
    }
  }

  let bestLast = 0;
  let bestLastScore = negInf;
  for (let c = 0; c < numTags; c++) {
    if (END_OK[c] && dp[tLen - 1][c] > bestLastScore) {
      bestLastScore = dp[tLen - 1][c];
      bestLast = c;
    }
  }

  const pathIds = new Array<number>(tLen).fill(0);
  let cur = bestLast;
  for (let t = tLen - 1; t >= 0; t--) {
    pathIds[t] = cur;
    cur = t > 0 ? backptr[t][cur] : 0;
    if (cur < 0) cur = 0;
  }
  return pathIds.map((id) => ID_TO_TAG[id]);
}

export interface AddressParseResult {
  text: string;
  scriptProfile: ScriptProfile;
  tokens: AddressToken[];
  tags: string[];
  spans: AddressSpan[];
  fields: Record<string, string[]>;
  avgConfidence: number;
  latencyMs: number;
}

export class AddressSequenceTagger {
  public readonly expertId: string;
  public readonly scriptSpecialty: ScriptLabel;
  public readonly contract: AddressContract;
  private mlp: CpuMlp;
  private modelVersion = 'v1.0.0';

  constructor(
    options: {
      expertId?: string;
      scriptSpecialty?: ScriptLabel;
      hiddenDim?: number;
      seed?: number;
      contract?: AddressContract;
    } = {}
  ) {
    this.expertId = options.expertId ?? 'addr_expert_multilingual';
    this.scriptSpecialty = options.scriptSpecialty ?? 'mixed';
    this.contract = options.contract ?? DEFAULT_ADDRESS_CONTRACT;
    this.mlp = new CpuMlp(
      [ADDRESS_FEATURE_DIM, options.hiddenDim ?? 64, this.contract.numClasses],
      options.seed ?? 202603
    );
  }

  public getLayerSizes(): readonly number[] {
    return this.mlp.layerSizes;
  }

  public getParameterCount(): number {
    return this.mlp.parameterCount;
  }

  public clone(): AddressSequenceTagger {
    const replica = new AddressSequenceTagger({
      expertId: this.expertId,
      scriptSpecialty: this.scriptSpecialty,
      hiddenDim: this.mlp.layerSizes[1],
      seed: 1,
    });
    replica.mlp = this.mlp.clone();
    replica.modelVersion = this.modelVersion;
    return replica;
  }

  public exportSnapshot(): ModelSnapshot {
    const exported = this.mlp.exportParameters();
    return {
      weights: exported.weights,
      biases: exported.biases,
      modelVersion: this.modelVersion,
      knownTasks: [this.contract.contractId, this.scriptSpecialty],
      createdAt: new Date().toISOString(),
    };
  }

  public restoreSnapshot(snapshot: ModelSnapshot): void {
    this.mlp.importParameters({ weights: snapshot.weights, biases: snapshot.biases });
    this.modelVersion = snapshot.modelVersion;
  }

  public train(
    examples: readonly AddressExample[],
    options: {
      epochs?: number;
      batchSize?: number;
      learningRate?: number;
      seed?: number;
      lrDecay?: 'cosine' | 'constant';
    } = {}
  ): EpochMetric[] {
    const feats: number[][] = [];
    const labels: number[] = [];
    for (const ex of examples) {
      const tokens = tokenizeAddress(ex.text);
      const tags = spansToBioes(tokens, ex.spans);
      for (let i = 0; i < tags.length; i++) {
        feats.push(extractAddressTokenFeatures(tokens, i));
        labels.push(TAG_TO_ID.get(tags[i]) ?? 0);
      }
    }
    return this.mlp.fitClassification(feats, labels, {
      epochs: options.epochs ?? 40,
      batchSize: options.batchSize ?? 64,
      learningRate: options.learningRate ?? 0.015,
      seed: options.seed ?? 202603,
      lrDecay: options.lrDecay ?? 'cosine',
    });
  }

  public trainFromSoftSequences(
    texts: readonly string[],
    softProbSequences: ReadonlyArray<ReadonlyArray<readonly number[]>>,
    options: {
      epochs?: number;
      batchSize?: number;
      learningRate?: number;
      seed?: number;
      lrDecay?: 'cosine' | 'constant';
    } = {}
  ): EpochMetric[] {
    const feats: number[][] = [];
    const targets: Array<readonly number[]> = [];
    for (let s = 0; s < texts.length; s++) {
      const tokens = tokenizeAddress(texts[s]);
      const pSeq = softProbSequences[s];
      if (tokens.length !== pSeq.length) {
        throw new Error('Token count mismatch with soft probability sequence.');
      }
      for (let i = 0; i < tokens.length; i++) {
        feats.push(extractAddressTokenFeatures(tokens, i));
        targets.push(pSeq[i]);
      }
    }
    return this.mlp.fitClassification(feats, targets, {
      epochs: options.epochs ?? 40,
      batchSize: options.batchSize ?? 64,
      learningRate: options.learningRate ?? 0.015,
      seed: options.seed ?? 202603,
      lrDecay: options.lrDecay ?? 'cosine',
    });
  }

  public predictTokenProbs(text: string): { tokens: AddressToken[]; probs: number[][] } {
    const tokens = tokenizeAddress(text);
    if (tokens.length === 0) return { tokens: [], probs: [] };
    const feats = tokens.map((_, i) => extractAddressTokenFeatures(tokens, i));
    const probs = this.mlp.predictProbaBatch(feats);
    return { tokens, probs };
  }

  public parse(
    text: string,
    useViterbi = true,
    constraints?: {
      forceOMask?: readonly boolean[] | null;
      hardBoundaryBefore?: readonly boolean[] | null;
    }
  ): AddressParseResult {
    const t0 = performance.now();
    const scriptProfile = detectScriptProfile(text);
    const { tokens, probs } = this.predictTokenProbs(text);
    if (tokens.length === 0) {
      return {
        text,
        scriptProfile,
        tokens: [],
        tags: [],
        spans: [],
        fields: {},
        avgConfidence: 0,
        latencyMs: 0,
      };
    }

    const tags = useViterbi
      ? viterbiDecodeBioes(probs, constraints)
      : probs.map((p) => {
          let best = 0;
          for (let c = 1; c < p.length; c++) if (p[c] > p[best]) best = c;
          return ID_TO_TAG[best];
        });

    let confSum = 0;
    for (let i = 0; i < tags.length; i++) {
      confSum += probs[i][TAG_TO_ID.get(tags[i]) ?? 0];
    }
    const spans = bioesToSpans(text, tokens, tags);
    const fields: Record<string, string[]> = {};
    for (const sp of spans) {
      if (!fields[sp.slot]) fields[sp.slot] = [];
      fields[sp.slot].push(sp.text);
    }

    return {
      text,
      scriptProfile,
      tokens,
      tags,
      spans,
      fields,
      avgConfidence: confSum / tags.length,
      latencyMs: Number((performance.now() - t0).toFixed(4)),
    };
  }
}

function assembleExample(
  parts: Array<[AddressSlot | null, string]>,
  script: ScriptLabel,
  sep = ''
): AddressExample {
  const chunks: string[] = [];
  const spans: AddressSpan[] = [];
  let cursor = 0;
  for (let i = 0; i < parts.length; i++) {
    if (i > 0 && sep) {
      chunks.push(sep);
      cursor += sep.length;
    }
    const [slot, chunk] = parts[i];
    const start = cursor;
    chunks.push(chunk);
    cursor += chunk.length;
    if (slot !== null) {
      spans.push({ slot, start, end: cursor, text: chunk });
    }
  }
  return { text: chunks.join(''), script, spans };
}

export function buildM1StarterAddressCorpus(
  seed = 202603
): { train: AddressExample[]; holdout: AddressExample[] } {
  const rng = createSeededRng(seed);
  const pick = <T,>(arr: readonly T[]): T => arr[Math.floor(rng() * arr.length)];
  const all: AddressExample[] = [];

  const zhHansPlaces = [
    ['广东省', '深圳市', '南山区', '粤海街道', '518057'],
    ['江苏省', '苏州市', '工业园区', '娄葑街道', '215021'],
    ['浙江省', '杭州市', '西湖区', '文新街道', '310012'],
    ['四川省', '成都市', '武侯区', '玉林街道', '610041'],
    ['湖北省', '武汉市', '洪山区', '关山街道', '430074'],
    ['广东省', '广州市', '天河区', '石牌街道', '510630'],
  ] as const;
  const zhHansRoads = ['高新南一道', '科技中二路', '文三西路', '人民南路', '光谷大道', '天河路', '中山大道', '解放北路'];
  const zhHansHouses = ['9号', '18号', '66号', '108号', '256号', '302号'];
  const zhHansUnits = ['3栋502室', 'A座1201室', '2单元801室', 'B栋4楼405室'];

  for (let i = 0; i < 60; i++) {
    const [a1, a2, a3, town, zipc] = pick(zhHansPlaces);
    const parts: Array<[AddressSlot | null, string]> = [
      ['ADMIN1', a1],
      ['ADMIN2', a2],
      ['ADMIN3', a3],
      ['TOWN', town],
      ['ROAD', pick(zhHansRoads)],
      ['HOUSE_NO', pick(zhHansHouses)],
      ['UNIT', pick(zhHansUnits)],
    ];
    if (rng() < 0.45) parts.push(['POSTCODE', zipc]);
    all.push(assembleExample(parts, 'zh_hans', ''));
  }

  const zhHantPlaces = [
    ['臺灣', '臺北市', '信義區', '市府路', '110'],
    ['臺灣', '新北市', '板橋區', '中山路一段', '220'],
    ['臺灣', '臺中市', '西屯區', '臺灣大道三段', '407'],
    ['臺灣', '高雄市', '苓雅區', '四維三路', '802'],
    ['香港', '九龍', '旺角區', '彌敦道', '999077'],
    ['香港', '港島', '灣仔區', '軒尼詩道', '999077'],
  ] as const;
  const zhHantHouses = ['1號', '28號', '100號', '3巷12號', '5弄8號', '688號'];
  const zhHantUnits = ['3樓', '12樓A室', 'B座8樓', '5棟203室'];

  for (let i = 0; i < 60; i++) {
    const [c, a2, a3, road, zipc] = pick(zhHantPlaces);
    const parts: Array<[AddressSlot | null, string]> = [
      ['COUNTRY', c],
      ['ADMIN2', a2],
      ['ADMIN3', a3],
      ['ROAD', road],
      ['HOUSE_NO', pick(zhHantHouses)],
      ['UNIT', pick(zhHantUnits)],
    ];
    if (rng() < 0.45) parts.unshift(['POSTCODE', zipc]);
    all.push(assembleExample(parts, 'zh_hant', ''));
  }

  const enCities = [
    ['New York', 'NY', '10118', 'USA'],
    ['San Francisco', 'CA', '94107', 'USA'],
    ['Seattle', 'WA', '98109', 'USA'],
    ['Austin', 'TX', '78701', 'USA'],
    ['Toronto', 'ON', '54321', 'Canada'],
    ['Boston', 'MA', '02110', 'USA'],
  ] as const;
  const enRoads = ['Fifth Ave', 'Market St', 'Pine St', 'Congress Ave', 'King St', 'Main Blvd'];
  const enHouses = ['350', '88', '420', '1200', '75', '512'];
  const enUnits = ['Apt 4B', 'Suite 200', 'Unit 12A', 'Flat 3C'];

  for (let i = 0; i < 60; i++) {
    const [city, st, zipc, country] = pick(enCities);
    all.push(
      assembleExample(
        [
          ['UNIT', pick(enUnits)],
          [null, ','],
          ['HOUSE_NO', pick(enHouses)],
          ['ROAD', pick(enRoads)],
          [null, ','],
          ['ADMIN2', city],
          [null, ','],
          ['ADMIN1', st],
          ['POSTCODE', zipc],
          [null, ','],
          ['COUNTRY', country],
        ],
        'en',
        ' '
      )
    );
  }

  const mixedTemplates = [
    ['HK', '九龍', 'Nathan Rd', '688號', 'Flat 12A'],
    ['香港', '港島', 'Queen Rd', '108號', 'Unit 9B'],
    ['中国', '上海市', 'Century Ave', '88号', 'Tower A 1502室'],
    ['中国', '深圳市', 'Keyuan Rd', '18号', 'Block B 801室'],
  ] as const;
  for (let i = 0; i < 36; i++) {
    const [c, a2, road, hno, unit] = pick(mixedTemplates);
    all.push(
      assembleExample(
        [
          ['COUNTRY', c],
          ['ADMIN2', a2],
          ['ROAD', road],
          ['HOUSE_NO', hno],
          ['UNIT', unit],
        ],
        'mixed',
        ' '
      )
    );
  }

  const uniqueMap = new Map<string, AddressExample>();
  for (const ex of all) uniqueMap.set(ex.text, ex);
  const uniqueList = Array.from(uniqueMap.values());
  for (let i = uniqueList.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [uniqueList[i], uniqueList[j]] = [uniqueList[j], uniqueList[i]];
  }
  const splitIdx = Math.floor(uniqueList.length * 0.75);
  return {
    train: uniqueList.slice(0, splitIdx),
    holdout: uniqueList.slice(splitIdx),
  };
}

export function emitSequenceKnowledgePacket(params: {
  teacher: AddressSequenceTagger;
  targetExpertId: string;
  queryTexts: readonly string[];
  includeSoftProbs?: boolean;
  maxHops?: number;
  packetId?: string;
}): KnowledgePacket {
  const includeSoftProbs = params.includeSoftProbs ?? true;
  const maxHops = params.maxHops ?? 3;
  const createdAt = new Date().toISOString();
  const packetId =
    params.packetId ?? `pkt_seq_${params.teacher.expertId}_to_${params.targetExpertId}_1`;

  const sequenceSamples: SequenceKnowledgeSample[] = params.queryTexts.map((text) => {
    const { tokens, probs } = params.teacher.predictTokenProbs(text);
    const tags = viterbiDecodeBioes(probs);
    return {
      text,
      tokens: tokens.map((t) => t.text),
      tokenTags: tags,
      tokenProbs: includeSoftProbs ? probs : undefined,
    };
  });

  const checksum = computePacketChecksum({
    packetId,
    sourceExpertId: params.teacher.expertId,
    targetExpertId: params.targetExpertId,
    modelVersion: 'v1.0.0',
    parentKnowledgeId: null,
    knowledgeType: 'sequence_pseudo_labels',
    taskLabel: params.teacher.contract.contractId,
    createdAt,
    hopCount: 1,
    maxHops,
    visitedExperts: [params.teacher.expertId],
    samples: [],
    sequenceSamples,
  });

  return freezeKnowledgePacket({
    packetId,
    sourceExpertId: params.teacher.expertId,
    targetExpertId: params.targetExpertId,
    modelVersion: 'v1.0.0',
    parentKnowledgeId: null,
    provenanceChain: [
      {
        expertId: params.teacher.expertId,
        packetId,
        modelVersion: 'v1.0.0',
        hop: 1,
        taskLabel: params.teacher.contract.contractId,
        createdAt,
        checksum,
      },
    ],
    knowledgeType: 'sequence_pseudo_labels',
    taskLabel: params.teacher.contract.contractId,
    createdAt,
    hopCount: 1,
    maxHops,
    visitedExperts: [params.teacher.expertId],
    samples: [],
    checksum,
    sequenceSamples,
  });
}
