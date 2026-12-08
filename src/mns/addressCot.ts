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
  isCjkChar,
  spansToBioes,
  tokenizeAddress,
} from './addressSchema';
import { computeDecodeConstraints } from './addressTagger';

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

const ZIP4_PATTERN = /(?<![0-9])\d{5}-\d{4}(?![0-9])/g;
const STANDALONE_CN_POSTCODE_RE = /(?<![0-9*])[0-8]\d{5}(?![0-9*号號室栋棟楼樓弄米])/g;

const FORM_KEY_SPECS: ReadonlyArray<readonly [string, string]> = [
  ['收件人姓名', 'RECIPIENT'],
  ['收货人姓名', 'RECIPIENT'],
  ['收貨人姓名', 'RECIPIENT'],
  ['客户姓名', 'RECIPIENT'],
  ['买家姓名', 'RECIPIENT'],
  ['收件人', 'RECIPIENT'],
  ['收货人', 'RECIPIENT'],
  ['收貨人', 'RECIPIENT'],
  ['联系人', 'RECIPIENT'],
  ['聯絡人', 'RECIPIENT'],
  ['收件姓名', 'RECIPIENT'],
  ['姓名', 'RECIPIENT'],
  ['手机号码', 'PHONE'],
  ['手機號碼', 'PHONE'],
  ['联系电话', 'PHONE'],
  ['聯繫電話', 'PHONE'],
  ['聯絡電話', 'PHONE'],
  ['联系方式', 'PHONE'],
  ['聯繫方式', 'PHONE'],
  ['电话号码', 'PHONE'],
  ['電話號碼', 'PHONE'],
  ['手机号', 'PHONE'],
  ['手機號', 'PHONE'],
  ['手机', 'PHONE'],
  ['手機', 'PHONE'],
  ['电话', 'PHONE'],
  ['電話', 'PHONE'],
  ['固话', 'PHONE'],
  ['固話', 'PHONE'],
  ['座机', 'PHONE'],
  ['座機', 'PHONE'],
  ['所在地区', 'REGION'],
  ['所在地區', 'REGION'],
  ['收货地区', 'REGION'],
  ['收貨地區', 'REGION'],
  ['省市区', 'REGION'],
  ['省市區', 'REGION'],
  ['地区', 'REGION'],
  ['地區', 'REGION'],
  ['详细地址', 'ADDRESS'],
  ['詳細地址', 'ADDRESS'],
  ['收货地址', 'ADDRESS'],
  ['收貨地址', 'ADDRESS'],
  ['收件地址', 'ADDRESS'],
  ['收件位址', 'ADDRESS'],
  ['寄送地址', 'ADDRESS'],
  ['街道地址', 'ADDRESS'],
  ['联系地址', 'ADDRESS'],
  ['地址', 'ADDRESS'],
  ['邮政编码', 'POSTCODE'],
  ['郵政編碼', 'POSTCODE'],
  ['邮编', 'POSTCODE'],
  ['郵編', 'POSTCODE'],
];

const FORM_KEY_TO_TYPE = new Map<string, string>(FORM_KEY_SPECS);
const FORM_KEY_ALT = FORM_KEY_SPECS.map(([k]) => k.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|');
const FORM_KEY_RE = new RegExp(
  `(?:[【\\[（(]\\s*(${FORM_KEY_ALT})\\s*[】\\]）)]\\s*[:：]?|(${FORM_KEY_ALT})\\s*[:：])`,
  'g'
);
const INLINE_POI_NOISE_PATTERNS: readonly RegExp[] = [
  /(?:（[^）]{2,40}）|\((?!\d{3}\))[^)]{2,40}\)|【[^】]{2,40}】|\[[^\]]{2,40}\])/g,
  /(?:备注|備註)\s*[:：]\S{1,40}/g,
];
const REMARK_COLON_PREFIXES = new Set(['备注', '備註', '留言', '说明', '說明', '提示']);
const GLUED_BEFORE_RECIP_BOUNDARY = new Set(
  '室号號楼樓层層座栋棟幢户戶区區市省县縣街道路苑园園邨厦廈场場'.split('')
);

const EN_DOT_ABBR_WORDS = new Set([
  'st', 'ave', 'rd', 'blvd', 'dr', 'ln', 'apt', 'ste', 'fl', 'no', 'ext',
  'mr', 'ms', 'mrs', 'mt', 'ft', 'n', 's', 'e', 'w', 'ne', 'nw', 'se', 'sw',
]);
const HARD_SEP_CHARS = new Set(
  '；;、|~—–_“”"\'\u200b\u200c\u200d\ufeff'.split('')
);
const TRIM_SEP_CHARS = new Set(
  ' \t\r\n,，;；|、/~—–_【】[]()（）“”"\':：'.split('')
);

const RECIPIENT_GEO_SUFFIXES: readonly string[] = [
  '省', '市', '区', '區', '县', '縣', '街道', '镇', '鎮', '路', '街', '道', '号', '號', '室', '楼', '樓', '栋', '棟', '座', '开发区', '工业园', '高新区',
];
const RECIPIENT_FORBIDDEN_ENDINGS: readonly string[] = [
  '省', '市', '区', '區', '县', '縣', '旗', '盟', '州', '街道', '镇', '鎮', '乡', '鄉', '村',
  '社区', '社區', '路', '街', '道', '巷', '弄', '段', '号', '號', '室', '楼', '樓', '栋', '棟', '幢',
  '座', '层', '層', '户', '戶', '房', '园', '園', '苑', '邨', '城', '厦', '廈', '场', '場', '馆', '館',
  '院', '校', '港', '湾', '灣', '岛', '島', '山', '湖', '河', '桥', '橋', '站', '口', '部', '厂', '廠', '库', '庫',
];
const RECIPIENT_FORBIDDEN_SUBSTRS: readonly string[] = [
  '开发', '開發', '高新', '科技', '工业', '工業', '产业', '產業', '物流', '小区', '小區',
  '大厦', '大廈', '广场', '廣場', '中心', '公寓', '花园', '花園', '丰巢', '豐巢', '快递', '快遞',
  '备注', '備註', '工作', '地铁', '地鐵', '收货', '收貨', '详细', '詳細', '所在', '联系', '聯繫',
  '电话', '電話', '手机', '手機', '邮编', '郵編', '地址', '地区', '地區',
];
const RECIPIENT_TITLE_ENDINGS: readonly string[] = [
  '转交', '轉交', '先生', '女士', '小姐', '老师', '老師', '收',
];
const LABEL_PREFIX_RE =
  /^(?:收件人|收货人|收貨人|联系人|聯絡人|收件姓名|姓名|手机号码|手機號碼|手机号|手機號|联系电话|聯繫電話|联系方式|聯繫方式|手机|手機|电话|電話|固话|固話|座机|座機|所在地区|所在地區|收货地区|收貨地區|省市区|省市區|地区|地區|详细地址|詳細地址|收货地址|收貨地址|街道地址|联系地址|地址|邮政编码|郵政編碼|邮编|郵編|Tel|Phone|Mobile|Attn|c\/o)\s*[:：]?\s*/i;

function formKeyHintsToValueHints(
  text: string,
  keyHints: ReadonlyArray<[string, number, number]>
): Array<[string, number, number]> {
  if (keyHints.length === 0) return [];
  const out: Array<[string, number, number]> = [];
  const n = text.length;
  for (let i = 0; i < keyHints.length; i++) {
    const [kType, , ke] = keyHints[i];
    const kind = kType === 'ADDRESS' ? 'DETAIL' : kType;
    const nextLimit = i + 1 < keyHints.length ? keyHints[i + 1][1] : n;
    const nlPos = text.indexOf('\n', ke);
    let ve = nlPos !== -1 && nlPos < nextLimit ? nlPos : nextLimit;
    while (ve > ke && TRIM_SEP_CHARS.has(text[ve - 1])) {
      ve -= 1;
    }
    out.push([kind, ke, ve]);
  }
  return out;
}

const EN_UNIT_WORDS = new Set([
  'apt', 'apt.', 'suite', 'ste', 'ste.', 'unit', 'flat', 'fl', 'fl.', 'rm', 'bldg', 'block', 'tower',
]);

const EN_ROAD_SUFFIXES = new Set([
  'st', 'st.', 'street', 'ave', 'ave.', 'avenue', 'rd', 'rd.', 'road', 'blvd', 'blvd.', 'boulevard',
  'dr', 'dr.', 'drive', 'ln', 'ln.', 'lane', 'pkwy', 'parkway', 'pl', 'way',
]);

const EN_UPPER_KEEP = new Set([
  'ny', 'ca', 'wa', 'tx', 'ma', 'il', 'fl', 'co', 'on', 'bc', 'qc', 'nsw', 'vic', 'qld',
  'usa', 'us', 'uk', 'au', 'hk', 'tw', 'cn',
]);

const CJK_MUNICIPALITIES = new Set([
  '北京市', '上海市', '天津市', '重庆市', '北京', '上海', '天津', '重庆',
  '臺北市', '台北市', '新北市', '臺中市', '台中市', '臺南市', '台南市', '高雄市',
]);

const CJK_ZONE_SUFFIXES: readonly string[] = [
  '经济技术开发区',
  '高新技术开发区',
  '高新产业开发区',
  '高科技园区',
  '高科技園區',
  '经济开发区',
  '蔬菜批发市场',
  '水产批发市场',
  '农贸批发市场',
  '工業園區',
  '產業園區',
  '科技園區',
  '工业园区',
  '产业园区',
  '科技园区',
  '批发市场',
  '批發市場',
  '农贸市场',
  '農貿市場',
  '蔬菜市场',
  '水产市场',
  '建材市场',
  '综合市场',
  '交易市场',
  '商业广场',
  '购物中心',
  '物流中心',
  '高科技园',
  '高科技園',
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
  '軟件園',
  '創意園',
  '工业园',
  '产业园',
  '科技园',
  '创业园',
  '物流园',
  '软件园',
  '创意园',
  '产业基地',
  '產業基地',
  '科技城',
  '商贸城',
  '装饰城',
  '建材城',
  '汽配城',
  '市场',
  '市場',
];
const CJK_ZONE_BARE_SET = new Set(CJK_ZONE_SUFFIXES);
const CJK_ROAD_SUFFIXES: readonly string[] = [
  '大道', '大街', '公路', '胡同', '路', '街', '道', '巷', '弄', '段',
];
const CJK_NON_ZONE_PREFIX_ENDINGS: readonly string[] = [
  '省', '市', '区', '區', '县', '縣', '镇', '鎮', '乡', '鄉',
  '道', '路', '街', '巷', '弄', '号', '號', '室', '楼', '樓', '栋', '棟', '座', '村',
];
const CJK_COUNTY_SUFFIXES: readonly string[] = ['市', '县', '縣', '区', '區', '旗'];
const CJK_DETAIL_MARKERS: readonly string[] = [
  '街道', '镇', '鎮', '乡', '鄉', '大道', '大街', '公路', '胡同', '路', '街', '道', '巷', '弄',
  '号', '號', '室', '栋', '棟', '幢', '单元', '單元', '楼', '樓', '层', '層', '座', '邨', '苑',
  '开发区', '開發區', '高新区', '高新區', '园区', '園區', '工业园', '工業園', '科技园', '科技園',
  '小区', '小區', '大厦', '大廈', '广场', '廣場',
];
const CJK_ADMIN_PREFIX_RE =
  /^(?:中国|中國|香港特別行政區|香港|澳門特別行政區|澳门|澳門|台灣|臺灣|台湾|北京市|上海市|天津市|重庆市|重慶市|[\u4e00-\u9fff]{2,5}(?:省|自治区|自治區|特别行政区|特別行政區|市|区|區|县|縣|旗))/;

function endsWithAny(text: string, suffixes: readonly string[]): boolean {
  for (const suf of suffixes) {
    if (text.endsWith(suf)) return true;
  }
  return false;
}

function isDigitChar(ch: string): boolean {
  return ch.length === 1 && ch >= '0' && ch <= '9';
}

function isAlphaChar(ch: string): boolean {
  return ch.length === 1 && ((ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z'));
}

function isEmojiOrPictographUnit(ch: string): boolean {
  const code = ch.charCodeAt(0);
  return (
    (code >= 0xd800 && code <= 0xdfff) ||
    (code >= 0x2600 && code <= 0x27bf) ||
    (code >= 0xfe00 && code <= 0xfe0f)
  );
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

interface AnchorPlan {
  active: boolean;
  neuralText: string;
  indexMap: number[];
  neuralBoundaryAfter: boolean[];
  anchorSpans: AddressSpan[];
  reordered: boolean;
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

export function maskFormKeys1to1(
  text: string
): [string, Array<[string, number, number]>, boolean[]] {
  const n = text.length;
  const chars = text.split('');
  const boundaryAfter = new Array<boolean>(n).fill(false);
  const hints: Array<[string, number, number]> = [];

  FORM_KEY_RE.lastIndex = 0;
  let m: RegExpExecArray | null;
  while ((m = FORM_KEY_RE.exec(text)) !== null) {
    const st = m.index;
    const ed = st + m[0].length;
    const keyWord = m[1] || m[2];
    const keyType = FORM_KEY_TO_TYPE.get(keyWord) ?? 'OTHER';
    for (let idx = st; idx < ed; idx++) chars[idx] = ' ';
    hints.push([keyType, st, ed]);
    if (st > 0) boundaryAfter[st - 1] = true;
    if (ed - 1 >= 0) boundaryAfter[ed - 1] = true;
  }
  return [chars.join(''), hints, boundaryAfter];
}

function findPhoneMatches(text: string): Array<[AddressSlot, number, number]> {
  const matched: Array<[AddressSlot, number, number]> = [];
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
      while ((m = pat.exec(text)) !== null) {
        const st = m.index;
        const ed = st + m[0].length;
        if (isFree(st, ed)) {
          matched.push([slotKind, st, ed]);
          occupied.push([st, ed]);
        }
      }
    }
  }
  matched.sort((a, b) => (a[1] !== b[1] ? a[1] - b[1] : a[2] - b[2]));
  return matched;
}

export function normalizeSeparators1to1(
  text: string,
  options?: {
    baseBoundaryAfter?: readonly boolean[] | null;
    isEnglish?: boolean;
  }
): [string, boolean[]] {
  const n = text.length;
  const isEnglish = options?.isEnglish ?? false;
  const boundaryAfter =
    options?.baseBoundaryAfter && options.baseBoundaryAfter.length === n
      ? [...options.baseBoundaryAfter]
      : new Array<boolean>(n).fill(false);
  if (n === 0) return [text, boundaryAfter];

  const protectedMask = new Array<boolean>(n).fill(false);
  for (const [, st, ed] of findPhoneMatches(text)) {
    for (let k = st; k < ed; k++) protectedMask[k] = true;
  }
  ZIP4_PATTERN.lastIndex = 0;
  let zm: RegExpExecArray | null;
  while ((zm = ZIP4_PATTERN.exec(text)) !== null) {
    for (let k = zm.index; k < zm.index + zm[0].length; k++) protectedMask[k] = true;
  }

  const chars = text.split('');
  for (let i = 0; i < n; i++) {
    const ch = chars[i];
    if (ch === '\n' || ch === '\r' || ch === '\t') {
      boundaryAfter[i] = true;
      continue;
    }
    if (protectedMask[i]) continue;

    const prevCh = i > 0 ? text[i - 1] : '';
    const nextCh = i + 1 < n ? text[i + 1] : '';
    const prevDm = isDigitChar(prevCh) || prevCh === '*';
    const nextDm = isDigitChar(nextCh) || nextCh === '*';

    if (ch === '-') {
      if (prevDm && nextDm) continue;
      chars[i] = ' ';
      boundaryAfter[i] = true;
    } else if (ch === '#') {
      if (prevDm && nextDm) continue;
      chars[i] = ' ';
      boundaryAfter[i] = true;
    } else if (ch === ',' || ch === '，') {
      if (isEnglish && ch === ',') {
        boundaryAfter[i] = true;
        continue;
      }
      chars[i] = ' ';
      boundaryAfter[i] = true;
    } else if (ch === '.') {
      let keepDot = false;
      if (isDigitChar(prevCh) && isDigitChar(nextCh)) {
        keepDot = true;
      } else if (isAlphaChar(prevCh)) {
        let j = i - 1;
        while (j >= 0 && isAlphaChar(text[j])) j -= 1;
        const word = text.slice(j + 1, i).toLowerCase();
        if (EN_DOT_ABBR_WORDS.has(word)) keepDot = true;
      }
      if (!keepDot) {
        chars[i] = ' ';
        boundaryAfter[i] = true;
      }
    } else if (ch === '/') {
      if (isDigitChar(prevCh) && isDigitChar(nextCh)) continue;
      chars[i] = ' ';
      boundaryAfter[i] = true;
    } else if (ch === ':' || ch === '：') {
      if (isEnglish && ch === ':') continue;
      if (i >= 2 && REMARK_COLON_PREFIXES.has(text.slice(i - 2, i))) continue;
      chars[i] = ' ';
      boundaryAfter[i] = true;
    } else if (HARD_SEP_CHARS.has(ch) || isEmojiOrPictographUnit(ch)) {
      chars[i] = ' ';
      boundaryAfter[i] = true;
    }
  }

  return [chars.join(''), boundaryAfter];
}

export class AddressCotExecutor {
  public readonly engine: AddressMultiExpertEngine;
  public readonly gazetteer: AddressGazetteer;
  public readonly draftStrategy: AddressInferenceStrategy;
  public readonly confidenceThreshold: number;
  public readonly enableStep1Denoise: boolean;
  public readonly enableStep3Repair: boolean;
  public readonly enableStep3Backtrack: boolean;

  private readonly knownCountries = new Set<string>();
  private readonly knownAdmin1 = new Set<string>();
  private readonly knownAdmin2 = new Set<string>();
  private readonly knownAdmin3 = new Set<string>();
  private readonly knownTowns = new Set<string>();
  private readonly sortedKnownAdminPrefixes: string[] = [];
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
      this.knownCountries.add(r.country);
      this.knownAdmin1.add(r.admin1);
      this.knownAdmin1.add(r.admin1_short);
      this.knownAdmin2.add(r.admin2);
      this.knownAdmin2.add(r.admin2_short);
      for (const d of r.districts) {
        this.knownAdmin3.add(d.admin3);
        for (const tw of d.towns ?? []) this.knownTowns.add(tw);
      }
    }
    for (const r of raw.zh_hant.regions) {
      this.knownCountries.add(r.country);
      this.knownAdmin1.add(r.admin1);
      this.knownAdmin2.add(r.admin2);
      for (const d of r.districts) {
        this.knownAdmin3.add(d.admin3);
        for (const tw of d.towns ?? []) this.knownTowns.add(tw);
      }
    }
    const prefixSet = new Set<string>([
      ...this.knownAdmin1,
      ...this.knownAdmin2,
      ...this.knownAdmin3,
    ]);
    this.sortedKnownAdminPrefixes.push(
      ...Array.from(prefixSet)
        .filter((p) => p.length >= 2)
        .sort((a, b) => b.length - a.length)
    );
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

  private hasCjkAdminPrefix(seg: string): boolean {
    if (
      this.knownCountries.has(seg) ||
      this.knownAdmin1.has(seg) ||
      this.knownAdmin2.has(seg) ||
      this.knownAdmin3.has(seg)
    ) {
      return true;
    }
    if (CJK_ADMIN_PREFIX_RE.test(seg)) return true;
    for (const prefix of this.sortedKnownAdminPrefixes) {
      if (seg.startsWith(prefix)) return true;
    }
    return false;
  }

  private hasCjkDetailMarker(seg: string): boolean {
    for (const m of CJK_DETAIL_MARKERS) {
      if (seg.includes(m)) return true;
    }
    return false;
  }

  private isCjkRecipientSegment(seg: string, hint: string | null): boolean {
    if (!seg) return false;
    const base = seg.length >= 3 && seg.endsWith('收') ? seg.slice(0, -1) : seg;
    if (endsWithAny(base, RECIPIENT_FORBIDDEN_ENDINGS)) return false;
    if (
      this.knownCountries.has(base) ||
      this.knownAdmin1.has(base) ||
      this.knownAdmin2.has(base) ||
      this.knownAdmin3.has(base) ||
      this.knownTowns.has(base)
    ) {
      return false;
    }
    if (hint === 'RECIPIENT') return true;
    if (hint !== null) return false;
    if (this.hasCjkDetailMarker(base)) return false;
    for (const sub of RECIPIENT_FORBIDDEN_SUBSTRS) {
      if (base.includes(sub)) return false;
    }
    for (let i = 0; i < base.length; i++) {
      if (!isCjkChar(base[i]) && base[i] !== '*') return false;
    }
    if (base.length >= 2 && base.length <= 4) return true;
    if (base.length === 5 && endsWithAny(base, RECIPIENT_TITLE_ENDINGS)) return true;
    return false;
  }

  private regionAdminRank(seg: string): number {
    if (
      this.knownCountries.has(seg) ||
      seg === '中国' ||
      seg === '中國' ||
      seg === '香港' ||
      seg === '澳门' ||
      seg === '澳門' ||
      seg === '台湾' ||
      seg === '臺灣' ||
      seg === '台灣'
    ) {
      return 0;
    }
    if (
      endsWithAny(seg, ['省', '自治区', '自治區', '特别行政区', '特別行政區']) ||
      this.knownAdmin1.has(seg)
    ) {
      return 1;
    }
    if (CJK_MUNICIPALITIES.has(seg) || this.knownAdmin2.has(seg) || seg.endsWith('市')) {
      return 2;
    }
    return 3;
  }

  private buildAnchorFirstPlan(
    rawText: string,
    coreText: string,
    boundaryAfter: readonly boolean[],
    formKeyHints: ReadonlyArray<readonly [string, number, number]>,
    profile: ScriptProfile
  ): AnchorPlan {
    const n = coreText.length;
    if ((profile.dominant !== 'zh_hans' && profile.dominant !== 'zh_hant') || n === 0) {
      return {
        active: false,
        neuralText: coreText,
        indexMap: Array.from({ length: n }, (_, k) => k),
        neuralBoundaryAfter: [...boundaryAfter],
        anchorSpans: [],
        reordered: false,
      };
    }

    const workChars = coreText.split('');
    const workBounds = [...boundaryAfter];
    const anchorSpans: AddressSpan[] = [];

    const phoneMatches = findPhoneMatches(coreText);
    const occupied: Array<[number, number]> = [];
    for (const [slotKind, st, ed] of phoneMatches) {
      anchorSpans.push({ slot: slotKind, start: st, end: ed, text: rawText.slice(st, ed) });
      occupied.push([st, ed]);
      for (let k = st; k < ed; k++) workChars[k] = ' ';
      if (st > 0) workBounds[st - 1] = true;
      if (ed - 1 >= 0) workBounds[ed - 1] = true;

      if (st >= 2 && !/\s/.test(workChars[st - 1])) {
        for (const candLen of [5, 4, 3, 2]) {
          const cSt = st - candLen;
          if (cSt < 0) continue;
          if (occupied.some(([os, oe]) => !(st <= os || cSt >= oe))) continue;
          if (
            cSt > 0 &&
            !/\s/.test(workChars[cSt - 1]) &&
            !GLUED_BEFORE_RECIP_BOUNDARY.has(workChars[cSt - 1])
          ) {
            continue;
          }
          const candTxt = workChars.slice(cSt, st).join('');
          if (this.isCjkRecipientSegment(candTxt, null)) {
            const recEnd = candTxt.length >= 3 && candTxt.endsWith('收') ? st - 1 : st;
            anchorSpans.push({
              slot: 'RECIPIENT',
              start: cSt,
              end: recEnd,
              text: rawText.slice(cSt, recEnd),
            });
            occupied.push([cSt, st]);
            for (let k = cSt; k < st; k++) workChars[k] = ' ';
            if (cSt > 0) workBounds[cSt - 1] = true;
            break;
          }
        }
      }
    }

    const workStrForNoise = workChars.join('');
    for (const pat of INLINE_POI_NOISE_PATTERNS) {
      pat.lastIndex = 0;
      let nm: RegExpExecArray | null;
      while ((nm = pat.exec(workStrForNoise)) !== null) {
        const st = nm.index;
        const ed = st + nm[0].length;
        if (occupied.some(([os, oe]) => !(ed <= os || st >= oe))) continue;
        const inner = workStrForNoise.slice(st, ed);
        if (this.hasCjkAdminPrefix(inner.length > 2 ? inner.slice(1, -1) : inner)) continue;
        anchorSpans.push({ slot: 'POI_NOISE', start: st, end: ed, text: rawText.slice(st, ed) });
        occupied.push([st, ed]);
        for (let k = st; k < ed; k++) workChars[k] = ' ';
        if (st > 0) workBounds[st - 1] = true;
        if (ed - 1 >= 0) workBounds[ed - 1] = true;
      }
    }

    const hintBefore = (st: number): string | null => {
      let bestHint: string | null = null;
      let bestEnd = -1;
      for (const [hType, , hEd] of formKeyHints) {
        if (hEd <= st && coreText.slice(hEd, st).trim() === '') {
          if (hEd >= bestEnd) {
            bestEnd = hEd;
            bestHint = hType;
          }
        }
      }
      return bestHint;
    };

    if (profile.dominant === 'zh_hans') {
      const workStrForPc = workChars.join('');
      STANDALONE_CN_POSTCODE_RE.lastIndex = 0;
      let pm: RegExpExecArray | null;
      while ((pm = STANDALONE_CN_POSTCODE_RE.exec(workStrForPc)) !== null) {
        const st = pm.index;
        const ed = st + pm[0].length;
        if (occupied.some(([os, oe]) => !(ed <= os || st >= oe))) continue;
        const leftOk = st === 0 || /\s/.test(workStrForPc[st - 1]);
        const rightOk = ed === n || /\s/.test(workStrForPc[ed]);
        const hint = hintBefore(st);
        if ((leftOk && rightOk) || hint === 'POSTCODE') {
          anchorSpans.push({ slot: 'POSTCODE', start: st, end: ed, text: rawText.slice(st, ed) });
          occupied.push([st, ed]);
          for (let k = st; k < ed; k++) workChars[k] = ' ';
          if (st > 0) workBounds[st - 1] = true;
          if (ed - 1 >= 0) workBounds[ed - 1] = true;
        }
      }
    }

    const workText = workChars.join('');
    const rawSegments: Array<[number, number, string, string | null]> = [];
    let i = 0;
    while (i < n) {
      while (i < n && /\s/.test(workText[i])) i += 1;
      if (i >= n) break;
      const st = i;
      while (i < n && !/\s/.test(workText[i])) i += 1;
      const ed = i;
      rawSegments.push([st, ed, workText.slice(st, ed), hintBefore(st)]);
    }

    if (rawSegments.length === 0) {
      return {
        active: true,
        neuralText: '',
        indexMap: [],
        neuralBoundaryAfter: [],
        anchorSpans,
        reordered: false,
      };
    }

    const classified: Array<[string, number, number, string]> = [];
    for (const [st, ed, seg, hint] of rawSegments) {
      const hasAdmin = this.hasCjkAdminPrefix(seg);
      const hasDetail = this.hasCjkDetailMarker(seg);
      let cls: string;
      if (hint === 'RECIPIENT' && !endsWithAny(seg, RECIPIENT_FORBIDDEN_ENDINGS)) {
        cls = 'RECIPIENT';
      } else if (hint === 'REGION') {
        cls = 'REGION';
      } else if (hint === 'ADDRESS') {
        cls = hasAdmin && hasDetail ? 'FULL_ADDR' : 'DETAIL';
      } else if (this.isCjkRecipientSegment(seg, hint)) {
        cls = 'RECIPIENT';
      } else if (hasAdmin && hasDetail) {
        cls = 'FULL_ADDR';
      } else if (hasAdmin) {
        cls = 'REGION';
      } else if (hasDetail) {
        cls = 'DETAIL';
      } else {
        cls = 'OTHER';
      }
      classified.push([cls, st, ed, seg]);
    }

    const hasAddrSeg = classified.some(
      ([c]) => c === 'REGION' || c === 'FULL_ADDR' || c === 'DETAIL'
    );
    const addrSegs: Array<[string, number, number, string]> = [];
    for (const item of classified) {
      const [cls, st, ed, seg] = item;
      if (cls === 'RECIPIENT' && hasAddrSeg) {
        const recEnd = seg.length >= 3 && seg.endsWith('收') ? ed - 1 : ed;
        anchorSpans.push({ slot: 'RECIPIENT', start: st, end: recEnd, text: rawText.slice(st, recEnd) });
      } else {
        addrSegs.push(item);
      }
    }

    if (addrSegs.length === 0) {
      return {
        active: true,
        neuralText: '',
        indexMap: [],
        neuralBoundaryAfter: [],
        anchorSpans,
        reordered: false,
      };
    }

    let regionSegs = addrSegs.filter(([c]) => c === 'REGION');
    if (regionSegs.length >= 2) {
      const ranks = regionSegs.map((s) => this.regionAdminRank(s[3]));
      const sortedRanks = [...ranks].sort((a, b) => a - b);
      if (ranks.some((r, idx) => r !== sortedRanks[idx])) {
        regionSegs = [...regionSegs].sort(
          (a, b) => this.regionAdminRank(a[3]) - this.regionAdminRank(b[3])
        );
      }
    }
    const fullSegs = addrSegs.filter(([c]) => c === 'FULL_ADDR');
    const detailSegs = addrSegs.filter(([c]) => c === 'DETAIL');
    const otherSegs = addrSegs.filter(([c]) => c === 'OTHER');
    const canonicalSegs = [...regionSegs, ...fullSegs, ...detailSegs, ...otherSegs];

    const reordered = canonicalSegs.some((s, idx) => s[1] !== addrSegs[idx][1]);

    const neuralChars: string[] = [];
    const indexMap: number[] = [];
    const neuralBounds: boolean[] = [];

    for (let segIdx = 0; segIdx < canonicalSegs.length; segIdx++) {
      const [, st, ed] = canonicalSegs[segIdx];
      for (let k = st; k < ed; k++) {
        neuralChars.push(workText[k]);
        indexMap.push(k);
        neuralBounds.push(workBounds[k]);
      }
      if (segIdx + 1 < canonicalSegs.length && neuralBounds.length > 0) {
        neuralBounds[neuralBounds.length - 1] = true;
      }
    }

    return {
      active: true,
      neuralText: neuralChars.join(''),
      indexMap,
      neuralBoundaryAfter: neuralBounds,
      anchorSpans,
      reordered,
    };
  }

  private mapNeuralSpansToRaw(
    rawText: string,
    neuralSpans: readonly AddressSpan[],
    indexMap: readonly number[]
  ): AddressSpan[] {
    const mapped: AddressSpan[] = [];
    const mapLen = indexMap.length;
    for (const sp of neuralSpans) {
      if (sp.start < 0 || sp.end > mapLen || sp.start >= sp.end) continue;
      let runStartRaw = indexMap[sp.start];
      let prevRaw = runStartRaw;
      for (let j = sp.start + 1; j < sp.end; j++) {
        const curRaw = indexMap[j];
        if (curRaw !== prevRaw + 1) {
          if (runStartRaw >= 0) {
            mapped.push({
              slot: sp.slot,
              start: runStartRaw,
              end: prevRaw + 1,
              text: rawText.slice(runStartRaw, prevRaw + 1),
            });
          }
          runStartRaw = curRaw;
        }
        prevRaw = curRaw;
      }
      if (runStartRaw >= 0) {
        mapped.push({
          slot: sp.slot,
          start: runStartRaw,
          end: prevRaw + 1,
          text: rawText.slice(runStartRaw, prevRaw + 1),
        });
      }
    }
    return mapped;
  }

  private runDraftOnCore(
    rawText: string,
    normText: string,
    coreText: string,
    noiseSpan: [number, number] | null,
    strategy: AddressInferenceStrategy,
    forcedExpertId: string | null = null,
    boundaryAfter: readonly boolean[] | null = null,
    anchorPlan: AnchorPlan | null = null
  ): {
    tokens: AddressToken[];
    tags: string[];
    spans: AddressSpan[];
    confidence: number;
    selectedExperts: string[];
    calls: number;
  } {
    const allTokens = tokenizeAddress(rawText);

    if (anchorPlan !== null && anchorPlan.active) {
      const neuralText = anchorPlan.neuralText;
      let mappedSpans: AddressSpan[];
      let coreConf: number;
      let selExperts: string[];
      let calls: number;

      if (neuralText.length > 0) {
        const neuralTokens = tokenizeAddress(neuralText);
        const constraints = computeDecodeConstraints(neuralTokens, anchorPlan.neuralBoundaryAfter);
        if (forcedExpertId !== null) {
          const exp = this.engine.experts.get(forcedExpertId)!;
          const res = exp.parse(neuralText, true, constraints);
          mappedSpans = this.mapNeuralSpansToRaw(rawText, res.spans, anchorPlan.indexMap);
          coreConf = res.avgConfidence;
          selExperts = [forcedExpertId];
          calls = 1;
        } else {
          const res = this.engine.predict(neuralText, strategy, true, constraints);
          mappedSpans = this.mapNeuralSpansToRaw(rawText, res.spans, anchorPlan.indexMap);
          coreConf = res.avgConfidence;
          selExperts = res.selectedExperts;
          calls = res.expertCalls;
        }
      } else {
        mappedSpans = [];
        coreConf = 1.0;
        selExperts = forcedExpertId ? [forcedExpertId] : ['anchor_only'];
        calls = 0;
      }

      const combinedSpans: AddressSpan[] = [...mappedSpans, ...anchorPlan.anchorSpans];
      if (noiseSpan !== null) {
        const [ns, ne] = noiseSpan;
        combinedSpans.push({ slot: 'POI_NOISE', start: ns, end: ne, text: rawText.slice(ns, ne) });
      }
      combinedSpans.sort((a, b) => (a.start !== b.start ? a.start - b.start : a.end - b.end));
      const mergedTags = spansToBioes(allTokens, combinedSpans);
      return {
        tokens: allTokens,
        tags: mergedTags,
        spans: bioesToSpans(rawText, allTokens, mergedTags),
        confidence: coreConf,
        selectedExperts: selExperts,
        calls,
      };
    }

    const coreTokens = tokenizeAddress(coreText);
    const constraints = this.enableStep1Denoise
      ? computeDecodeConstraints(coreTokens, boundaryAfter)
      : undefined;

    let coreTags: string[];
    let coreConf: number;
    let selExperts: string[];
    let calls: number;

    if (forcedExpertId !== null) {
      const exp = this.engine.experts.get(forcedExpertId)!;
      const res = exp.parse(coreText, true, constraints);
      coreTags = res.tags;
      coreConf = res.avgConfidence;
      selExperts = [forcedExpertId];
      calls = 1;
    } else {
      const res = this.engine.predict(coreText, strategy, true, constraints);
      coreTags = res.tags;
      coreConf = res.avgConfidence;
      selExperts = res.selectedExperts;
      calls = res.expertCalls;
    }

    const coreSpansRaw: AddressSpan[] = bioesToSpans(coreText, coreTokens, coreTags).map((sp) => ({
      slot: sp.slot,
      start: sp.start,
      end: sp.end,
      text: rawText.slice(sp.start, sp.end),
    }));
    if (noiseSpan !== null) {
      const [ns, ne] = noiseSpan;
      coreSpansRaw.push({ slot: 'POI_NOISE', start: ns, end: ne, text: rawText.slice(ns, ne) });
    }

    const mergedTags = spansToBioes(allTokens, coreSpansRaw);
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
    profile: ScriptProfile,
    formKeyHints: ReadonlyArray<[string, number, number]> = [],
    boundaryAfter: readonly boolean[] | null = null
  ): [AddressSpan[], string[]] {
    let repaired: AddressSpan[] = [];
    const notes: string[] = [];

    const hasHardSepBetween = (aEnd: number, bStart: number): boolean => {
      if (!boundaryAfter) return false;
      const lo = Math.max(0, aEnd - 1);
      const hi = Math.min(boundaryAfter.length, Math.max(bStart, aEnd));
      for (let k = lo; k < hi; k++) {
        if (boundaryAfter[k]) return true;
      }
      return false;
    };

    if (
      profile.dominant === 'zh_hans' ||
      profile.dominant === 'zh_hant' ||
      profile.dominant === 'mixed'
    ) {
      let idx = 0;
      while (idx < spans.length) {
        let sp = spans[idx];
        if (sp.slot === 'MOBILE' || sp.slot === 'LANDLINE') {
          const mTrim = sp.text.match(/[\d*][^\d*]*$/);
          if (mTrim && mTrim.index !== undefined && mTrim.index + 1 < sp.text.length) {
            const tailExtra = sp.text.slice(mTrim.index + 1);
            if (/[\u4e00-\u9fff]/.test(tailExtra)) {
              const newEnd = sp.start + mTrim.index + 1;
              const trimmed = rawText.slice(sp.start, newEnd);
              notes.push(`号码尾部中文截断: ${sp.text}->${trimmed}`);
              sp = { slot: sp.slot, start: sp.start, end: newEnd, text: trimmed };
            }
          }
        }
        if (sp.start > 0) {
          const ext1 = rawText.slice(sp.start - 1, sp.end);
          const isKnownExt1 =
            (sp.slot === 'ADMIN1' && !this.knownAdmin1.has(sp.text) && this.knownAdmin1.has(ext1)) ||
            (sp.slot === 'ADMIN2' && !this.knownAdmin2.has(sp.text) && this.knownAdmin2.has(ext1)) ||
            (sp.slot === 'ADMIN3' && !this.knownAdmin3.has(sp.text) && this.knownAdmin3.has(ext1));
          if (isKnownExt1) {
            const prevEnd = repaired.length > 0 ? repaired[repaired.length - 1].end : 0;
            if (sp.start > prevEnd) {
              notes.push(`区划首字补全: ${sp.text}->${ext1}`);
              sp = { slot: sp.slot, start: sp.start - 1, end: sp.end, text: ext1 };
            } else if (
              repaired.length > 0 &&
              repaired[repaired.length - 1].start === sp.start - 1 &&
              repaired[repaired.length - 1].end === sp.start &&
              repaired[repaired.length - 1].slot !== 'COUNTRY' &&
              repaired[repaired.length - 1].slot !== 'ADMIN1' &&
              repaired[repaired.length - 1].slot !== 'ADMIN2' &&
              repaired[repaired.length - 1].slot !== 'ADMIN3'
            ) {
              repaired.pop();
              notes.push(`区划首字合并补全: ${sp.text}->${ext1}`);
              sp = { slot: sp.slot, start: sp.start - 1, end: sp.end, text: ext1 };
            }
          }
        }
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
          if (
            (sp.end === spNext.start || /^\s*$/.test(gap)) &&
            !hasHardSepBetween(sp.end, spNext.start) &&
            sp.slot !== 'COUNTRY'
          ) {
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

      // Pass 1b: Structural CJK hierarchy & post-town/post-admin3 zone/park repair
      const hierRepaired: AddressSpan[] = [];
      let prevAdmin2Text: string | null = null;
      let seenAdmin3H = false;
      let seenTownOrRoadH = false;
      let hIdx = 0;
      while (hIdx < repaired.length) {
        const sp = repaired[hIdx];
        if (
          sp.slot === 'RECIPIENT' ||
          sp.slot === 'MOBILE' ||
          sp.slot === 'LANDLINE' ||
          sp.slot === 'POSTCODE'
        ) {
          hierRepaired.push(sp);
          hIdx += 1;
          continue;
        }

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

        const prevA2Clean =
          prevAdmin2Text !== null &&
          !Array.from(prevAdmin2Text).some((ch) => TRIM_SEP_CHARS.has(ch)) &&
          (this.knownAdmin2.has(prevAdmin2Text) ||
            endsWithAny(prevAdmin2Text, ['市', '州', '盟', '地区']));

        if (
          sp.slot === 'ADMIN2' &&
          prevA2Clean &&
          !seenAdmin3H &&
          !seenTownOrRoadH &&
          sp.text !== prevAdmin2Text &&
          !CJK_MUNICIPALITIES.has(sp.text) &&
          !this.knownAdmin2.has(sp.text) &&
          endsWithAny(sp.text, CJK_COUNTY_SUFFIXES)
        ) {
          hierRepaired.push({ slot: 'ADMIN3', start: sp.start, end: sp.end, text: sp.text });
          notes.push(`县级市层级校正: ${prevAdmin2Text}+${sp.text}->ADMIN3`);
          seenAdmin3H = true;
          hIdx += 1;
          continue;
        }

        if (
          sp.slot === 'ADMIN3' &&
          prevAdmin2Text !== null &&
          !seenTownOrRoadH &&
          (endsWithAny(sp.text, ['镇', '鎮', '街道', '乡', '鄉']) ||
            (!endsWithAny(sp.text, ['区', '區', '县', '縣', '市', '旗', '堂區', '堂区']) &&
              sp.end < rawText.length &&
              (rawText[sp.end] === '镇' || rawText[sp.end] === '鎮' || rawText[sp.end] === '乡' || rawText[sp.end] === '鄉')))
        ) {
          const hasNextTownCh =
            sp.end < rawText.length &&
            (rawText[sp.end] === '镇' || rawText[sp.end] === '鎮' || rawText[sp.end] === '乡' || rawText[sp.end] === '鄉') &&
            !endsWithAny(sp.text, ['镇', '鎮', '乡', '鄉']);
          const newEnd = hasNextTownCh ? sp.end + 1 : sp.end;
          const townTxt = rawText.slice(sp.start, newEnd);
          hierRepaired.push({ slot: 'TOWN', start: sp.start, end: newEnd, text: townTxt });
          notes.push(`直筒子市镇级校正: ADMIN3(${sp.text})->TOWN(${townTxt})`);
          seenTownOrRoadH = true;
          hIdx += 1;
          continue;
        }

        if (
          sp.slot === 'TOWN' &&
          (sp.text === '镇' || sp.text === '鎮' || sp.text === '乡' || sp.text === '鄉' || sp.text === '街道' || sp.text === '里') &&
          hierRepaired.length > 0 &&
          (hierRepaired[hierRepaired.length - 1].slot === 'ADMIN2' ||
            hierRepaired[hierRepaired.length - 1].slot === 'ADMIN3')
        ) {
          const gapStart = hierRepaired[hierRepaired.length - 1].end;
          const gapTxt = rawText.slice(gapStart, sp.start);
          if (gapTxt.length >= 1 && gapTxt.length <= 3 && /^[\u4e00-\u9fff]+$/.test(gapTxt)) {
            const fullTown = rawText.slice(gapStart, sp.end);
            hierRepaired.push({ slot: 'TOWN', start: gapStart, end: sp.end, text: fullTown });
            notes.push(`镇街前缀补全: ${sp.text}->TOWN(${fullTown})`);
            seenTownOrRoadH = true;
            hIdx += 1;
            continue;
          }
        }

        hierRepaired.push(sp);
        if (sp.slot === 'ADMIN2' && prevAdmin2Text === null) {
          if (!Array.from(sp.text).some((ch) => TRIM_SEP_CHARS.has(ch))) {
            prevAdmin2Text = sp.text;
          }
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
      const nonMarketSlots = new Set<AddressSlot>([
        'COUNTRY', 'ADMIN1', 'HOUSE_NO', 'UNIT', 'POSTCODE', 'MOBILE', 'LANDLINE',
      ]);
      while (zIdx < hierRepaired.length) {
        const sp = hierRepaired[zIdx];
        if (seenTownZ || seenAdmin3Z) {
          if (
            (sp.slot === 'TOWN' || sp.slot === 'ROAD' || sp.slot === 'ADMIN3') &&
            endsWithAny(sp.text, CJK_ROAD_SUFFIXES)
          ) {
            let fusedDone = false;
            for (const zSuf of CJK_ZONE_SUFFIXES) {
              const pos = sp.text.indexOf(zSuf);
              if (pos >= 1) {
                const zEndRel = pos + zSuf.length;
                const rem = sp.text.slice(zEndRel);
                if (rem.length >= 2 && endsWithAny(rem, CJK_ROAD_SUFFIXES)) {
                  zoneRepaired.push({
                    slot: 'POI_NOISE',
                    start: sp.start,
                    end: sp.start + zEndRel,
                    text: sp.text.slice(0, zEndRel),
                  });
                  zoneRepaired.push({
                    slot: 'ROAD',
                    start: sp.start + zEndRel,
                    end: sp.end,
                    text: rem,
                  });
                  notes.push(`园区+道路拆分: ${sp.text}->${sp.text.slice(0, zEndRel)}/${rem}`);
                  fusedDone = true;
                  break;
                }
              }
            }
            if (fusedDone) {
              zIdx += 1;
              continue;
            }
          }

          let mergedK = 0;
          for (const lookK of [3, 2]) {
            if (zIdx + lookK <= hierRepaired.length) {
              const chunk = hierRepaired.slice(zIdx, zIdx + lookK);
              let contiguous = true;
              for (let j = 0; j < lookK - 1; j++) {
                if (chunk[j].end !== chunk[j + 1].start) contiguous = false;
              }
              if (contiguous && chunk.every((c) => !nonMarketSlots.has(c.slot))) {
                const candTxt = rawText.slice(chunk[0].start, chunk[lookK - 1].end);
                const leftTxt = chunk[0].text;
                if (
                  candTxt.length <= 14 &&
                  endsWithAny(candTxt, CJK_ZONE_SUFFIXES) &&
                  !endsWithAny(leftTxt, CJK_NON_ZONE_PREFIX_ENDINGS) &&
                  !(lookK === 2 && chunk[0].slot === 'ADMIN2' && chunk[0].text.endsWith('市'))
                ) {
                  zoneRepaired.push({
                    slot: 'POI_NOISE',
                    start: chunk[0].start,
                    end: chunk[lookK - 1].end,
                    text: candTxt,
                  });
                  notes.push(
                    `园区/市场合并校正: ${chunk.map((c) => c.text).join('+')}->POI_NOISE(${candTxt})`
                  );
                  mergedK = lookK;
                  break;
                }
              }
            }
          }
          if (mergedK > 0) {
            zIdx += mergedK;
            continue;
          }

          if (zIdx + 1 < hierRepaired.length) {
            const spNext = hierRepaired[zIdx + 1];
            const mergeableLeft =
              sp.slot === 'ROAD' ||
              sp.slot === 'POI_NOISE' ||
              ((seenTownZ || seenAdmin3Z) &&
                (sp.slot === 'TOWN' || sp.slot === 'ADMIN3' || sp.slot === 'RECIPIENT'));
            const mergeableRight =
              CJK_ZONE_BARE_SET.has(spNext.text) ||
              ((spNext.slot === 'POI_NOISE' ||
                spNext.slot === 'ROAD' ||
                spNext.slot === 'TOWN' ||
                spNext.slot === 'ADMIN3') &&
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
            endsWithAny(sp.text, CJK_ZONE_SUFFIXES)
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

      // Pass 1c: Absorb leading pure-CJK market/zone prefix separated by O-gap or spurious short span
      const zoneExpanded: AddressSpan[] = [];
      const isPureCjkStr = (s: string) => s.length > 0 && /^[\u4e00-\u9fff]+$/.test(s);
      for (const sp of zoneRepaired) {
        if (
          sp.slot === 'POI_NOISE' &&
          endsWithAny(sp.text, CJK_ZONE_SUFFIXES) &&
          sp.text.length <= 10
        ) {
          let minBound = 0;
          let popPrev = false;
          if (zoneExpanded.length > 0) {
            const prevSp = zoneExpanded[zoneExpanded.length - 1];
            if (
              (prevSp.slot === 'TOWN' ||
                prevSp.slot === 'ROAD' ||
                prevSp.slot === 'RECIPIENT' ||
                prevSp.slot === 'POI_NOISE') &&
              prevSp.text.length <= 3 &&
              !endsWithAny(prevSp.text, CJK_NON_ZONE_PREFIX_ENDINGS) &&
              isPureCjkStr(prevSp.text) &&
              sp.start - prevSp.start <= 4 &&
              isPureCjkStr(rawText.slice(prevSp.start, sp.start))
            ) {
              minBound = prevSp.start;
              popPrev = true;
            } else {
              minBound = prevSp.end;
            }
          }
          let scan = sp.start;
          while (
            scan > minBound &&
            sp.start - scan < 4 &&
            /^[\u4e00-\u9fff]$/.test(rawText[scan - 1])
          ) {
            scan -= 1;
          }
          if (scan < sp.start && sp.end - scan <= 14) {
            if (popPrev && scan <= zoneExpanded[zoneExpanded.length - 1].start) {
              zoneExpanded.pop();
            }
            const expandedTxt = rawText.slice(scan, sp.end);
            zoneExpanded.push({ slot: 'POI_NOISE', start: scan, end: sp.end, text: expandedTxt });
            notes.push(`市场/园区前缀补全: ${sp.text}->POI_NOISE(${expandedTxt})`);
            continue;
          }
        }
        zoneExpanded.push(sp);
      }

      repaired = zoneExpanded;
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

    // Pass 3: Multilingual Phone & Label/Separator/Recipient Boundary Guard
    const scanText = normText.length === rawText.length ? normText : rawText;
    const matchedPhones = findPhoneMatches(scanText);

    const cleanedSpans: AddressSpan[] = [];
    for (const sp of repaired) {
      let curSt = sp.start;
      let curEd = sp.end;
      let curTxt = rawText.slice(curSt, curEd);
      if (sp.slot !== 'POI_NOISE' && sp.slot !== 'LANDLINE') {
        while (curSt < curEd && TRIM_SEP_CHARS.has(rawText[curSt])) curSt += 1;
        while (curEd > curSt && TRIM_SEP_CHARS.has(rawText[curEd - 1])) curEd -= 1;
        if (curSt >= curEd) {
          notes.push(`清除纯分隔符槽位: ${sp.slot}(${sp.text})`);
          continue;
        }
        if (curSt !== sp.start || curEd !== sp.end) {
          notes.push(`裁剪槽位边界标点: ${sp.text}->${rawText.slice(curSt, curEd)}`);
          curTxt = rawText.slice(curSt, curEd);
        }
      }

      const mLbl = LABEL_PREFIX_RE.exec(curTxt);
      if (mLbl && mLbl[0].length > 0 && mLbl[0].length < curTxt.length) {
        const ns = curSt + mLbl[0].length;
        cleanedSpans.push({ slot: sp.slot, start: ns, end: curEd, text: rawText.slice(ns, curEd) });
        notes.push(`剥离标签前缀: ${curTxt}->${rawText.slice(ns, curEd)}`);
        continue;
      }
      if (sp.slot === 'RECIPIENT' && endsWithAny(curTxt, RECIPIENT_GEO_SUFFIXES)) {
        notes.push(`防地名误判姓名: ${curTxt}`);
        continue;
      }
      cleanedSpans.push({ slot: sp.slot, start: curSt, end: curEd, text: curTxt });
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

    // Pass 3b: Invalid pure-CJK / non-digit POSTCODE cleanup & neighbor merge + RECIPIENT form-key anchor
    const pcCleaned: AddressSpan[] = [];
    const mergeTargets = new Set<AddressSlot>(['RECIPIENT', 'TOWN', 'ROAD', 'ADMIN3', 'POI_NOISE']);
    let pIdx = 0;
    while (pIdx < repaired.length) {
      const sp = repaired[pIdx];
      if (sp.slot === 'POSTCODE') {
        let dmCnt = 0;
        for (let ci = 0; ci < sp.text.length; ci++) {
          const ch = sp.text[ci];
          if ((ch >= '0' && ch <= '9') || ch === '*') dmCnt += 1;
        }
        if (dmCnt < 3) {
          if (
            pcCleaned.length > 0 &&
            pcCleaned[pcCleaned.length - 1].end === sp.start &&
            mergeTargets.has(pcCleaned[pcCleaned.length - 1].slot)
          ) {
            const prev = pcCleaned.pop()!;
            const merged = rawText.slice(prev.start, sp.end);
            pcCleaned.push({ slot: prev.slot, start: prev.start, end: sp.end, text: merged });
            notes.push(`非法邮编回并前项: ${prev.text}+${sp.text}->${prev.slot}(${merged})`);
            pIdx += 1;
            continue;
          }
          if (
            pIdx + 1 < repaired.length &&
            sp.end === repaired[pIdx + 1].start &&
            mergeTargets.has(repaired[pIdx + 1].slot)
          ) {
            const nxt = repaired[pIdx + 1];
            const merged = rawText.slice(sp.start, nxt.end);
            pcCleaned.push({ slot: nxt.slot, start: sp.start, end: nxt.end, text: merged });
            notes.push(`非法邮编回并后项: ${sp.text}+${nxt.text}->${nxt.slot}(${merged})`);
            pIdx += 2;
            continue;
          }
          notes.push(`丢弃非法非数字邮编: ${sp.text}`);
          pIdx += 1;
          continue;
        }
      }
      pcCleaned.push(sp);
      pIdx += 1;
    }
    repaired = pcCleaned;

    if (formKeyHints.length > 0 && tokens.length > 0) {
      const recipRanges: Array<[number, number]> = [];
      for (const [hKind, hSt, hEd] of formKeyHints) {
        if (hKind !== 'RECIPIENT') continue;
        const subRaw = rawText.slice(hSt, hEd);
        const ltrim = subRaw.length - subRaw.trimStart().length;
        const rtrim = subRaw.length - subRaw.trimEnd().length;
        const ts = hSt + ltrim;
        const te = hEd - rtrim;
        const val = rawText.slice(ts, te);
        if (
          val.length >= 1 &&
          val.length <= 30 &&
          !/\d/.test(val) &&
          !endsWithAny(val, RECIPIENT_GEO_SUFFIXES)
        ) {
          recipRanges.push([ts, te]);
        }
      }
      if (recipRanges.length > 0) {
        const tokTagsR = spansToBioes(tokens, repaired);
        const tokSlotsR: Array<AddressSlot | null> = tokTagsR.map((t) =>
          t === 'O' ? null : (t.slice(t.indexOf('-') + 1) as AddressSlot)
        );
        let changedR = false;
        for (const [ts, te] of recipRanges) {
          const idxs: number[] = [];
          for (let k = 0; k < tokens.length; k++) {
            if (tokens[k].start >= ts && tokens[k].end <= te) idxs.push(k);
          }
          if (idxs.length > 0 && idxs.some((k) => tokSlotsR[k] !== 'RECIPIENT')) {
            changedR = true;
            for (const k of idxs) tokSlotsR[k] = 'RECIPIENT';
            notes.push(`表单键锚定收件人: ${rawText.slice(ts, te)}`);
          }
        }
        if (changedR) {
          const rebuiltR: AddressSpan[] = [];
          let curSlR: AddressSlot | null = null;
          let curStR = -1;
          let curEdR = -1;
          for (let k = 0; k < tokens.length; k++) {
            const tk = tokens[k];
            const sl = tokSlotsR[k];
            if (sl !== curSlR) {
              if (curSlR !== null) {
                rebuiltR.push({ slot: curSlR, start: curStR, end: curEdR, text: rawText.slice(curStR, curEdR) });
              }
              if (sl !== null) {
                curSlR = sl;
                curStR = tk.start;
                curEdR = tk.end;
              } else {
                curSlR = null;
              }
            } else if (sl !== null) {
              curEdR = tk.end;
            }
          }
          if (curSlR !== null) {
            rebuiltR.push({ slot: curSlR, start: curStR, end: curEdR, text: rawText.slice(curStR, curEdR) });
          }
          repaired = rebuiltR;
        }
      }
    }

    // Pass 3c: Drop spurious non-digit MOBILE/LANDLINE spans + recover truncated 3-char masked CJK RECIPIENT
    const phoneCleaned: AddressSpan[] = [];
    const phoneMergeTargets = new Set<AddressSlot>(['ROAD', 'TOWN', 'POI_NOISE', 'ADMIN3']);
    const phoneMergePrevTargets = new Set<AddressSlot>(['ROAD', 'TOWN', 'POI_NOISE', 'ADMIN3', 'RECIPIENT']);
    let pcI = 0;
    while (pcI < repaired.length) {
      const sp = repaired[pcI];
      if (
        sp.slot === 'MOBILE' &&
        /^\d{6}$/.test(sp.text) &&
        (profile.dominant === 'zh_hans' || profile.dominant === 'zh_hant' || profile.dominant === 'mixed')
      ) {
        phoneCleaned.push({ slot: 'POSTCODE', start: sp.start, end: sp.end, text: sp.text });
        notes.push(`6位邮编防误判手机: MOBILE(${sp.text})->POSTCODE`);
        pcI += 1;
        continue;
      }
      if (sp.slot === 'MOBILE' || sp.slot === 'LANDLINE') {
        const hasDm = /[0-9*]/.test(scanText.slice(sp.start, sp.end));
        if (!hasDm) {
          if (
            pcI + 1 < repaired.length &&
            sp.end === repaired[pcI + 1].start &&
            phoneMergeTargets.has(repaired[pcI + 1].slot)
          ) {
            const nxt = repaired[pcI + 1];
            const merged = rawText.slice(sp.start, nxt.end);
            phoneCleaned.push({ slot: nxt.slot, start: sp.start, end: nxt.end, text: merged });
            notes.push(`误判号码回并后项: ${sp.text}+${nxt.text}->${nxt.slot}(${merged})`);
            pcI += 2;
            continue;
          }
          if (
            phoneCleaned.length > 0 &&
            phoneCleaned[phoneCleaned.length - 1].end === sp.start &&
            phoneMergePrevTargets.has(phoneCleaned[phoneCleaned.length - 1].slot)
          ) {
            const prev = phoneCleaned.pop()!;
            const merged = rawText.slice(prev.start, sp.end);
            phoneCleaned.push({ slot: prev.slot, start: prev.start, end: sp.end, text: merged });
            notes.push(`误判号码回并前项: ${prev.text}+${sp.text}->${prev.slot}(${merged})`);
            pcI += 1;
            continue;
          }
          notes.push(`丢弃非数字号码: ${sp.text}`);
          pcI += 1;
          continue;
        }
      }
      if (
        sp.slot === 'RECIPIENT' &&
        sp.text.endsWith('*') &&
        sp.text.length === 2 &&
        sp.end < rawText.length &&
        rawText[sp.end] >= '\u4e00' &&
        rawText[sp.end] <= '\u9fff' &&
        (sp.end + 1 === rawText.length || ' \t\n,，'.includes(rawText[sp.end + 1]))
      ) {
        const extTxt = rawText.slice(sp.start, sp.end + 1);
        if (!endsWithAny(extTxt, RECIPIENT_GEO_SUFFIXES)) {
          phoneCleaned.push({ slot: 'RECIPIENT', start: sp.start, end: sp.end + 1, text: extTxt });
          notes.push(`脱敏姓名补全: ${sp.text}->${extTxt}`);
          pcI += 1;
          continue;
        }
      }
      phoneCleaned.push(sp);
      pcI += 1;
    }
    repaired = phoneCleaned;

    // Pass 3c2: Recover 1..2 truncated leading pure-CJK chars on ROAD immediately after TOWN/ADMIN3/POI_NOISE
    if (
      (profile.dominant === 'zh_hans' || profile.dominant === 'zh_hant' || profile.dominant === 'mixed') &&
      repaired.length >= 2
    ) {
      const roadRecovered: AddressSpan[] = [];
      for (const sp of repaired) {
        if (
          sp.slot === 'ROAD' &&
          roadRecovered.length > 0 &&
          (roadRecovered[roadRecovered.length - 1].slot === 'TOWN' ||
            roadRecovered[roadRecovered.length - 1].slot === 'ADMIN3' ||
            roadRecovered[roadRecovered.length - 1].slot === 'POI_NOISE') &&
          sp.start - roadRecovered[roadRecovered.length - 1].end >= 1 &&
          sp.start - roadRecovered[roadRecovered.length - 1].end <= 2 &&
          !hasHardSepBetween(roadRecovered[roadRecovered.length - 1].end, sp.start)
        ) {
          const gapSt = roadRecovered[roadRecovered.length - 1].end;
          const gapTxt = rawText.slice(gapSt, sp.start);
          if (
            /^[\u4e00-\u9fff]+$/.test(gapTxt) &&
            !endsWithAny(gapTxt, CJK_NON_ZONE_PREFIX_ENDINGS) &&
            sp.end - gapSt <= 10
          ) {
            const fullRoad = rawText.slice(gapSt, sp.end);
            roadRecovered.push({ slot: 'ROAD', start: gapSt, end: sp.end, text: fullRoad });
            notes.push(`路名首字补全: ${sp.text}->${fullRoad}`);
            continue;
          }
        }
        roadRecovered.push(sp);
      }
      repaired = roadRecovered;
    }

    // Pass 3d: Registry-backed CN GB/T 2260 administrative prefix & town/rural/road boundary guard
    if ((profile.dominant === 'zh_hans' || profile.dominant === 'mixed') && tokens.length > 0) {
      let geoStart = 0;
      let detailStart: number | null = null;
      let hasRegionHint = false;
      if (formKeyHints.length > 0) {
        for (const [hKind, hSt, hEd] of formKeyHints) {
          if (hKind === 'REGION') {
            const subR = rawText.slice(hSt, hEd);
            geoStart = hSt + (subR.length - subR.trimStart().length);
            hasRegionHint = true;
          } else if (hKind === 'DETAIL') {
            const subD = rawText.slice(hSt, hEd);
            detailStart = hSt + (subD.length - subD.trimStart().length);
          }
        }
      }
      if (!hasRegionHint) {
        if (this.gazetteer.matchCnAdminPrefix(rawText, 0).length > 0) {
          geoStart = 0;
        } else {
          let leadPhoneEnd = 0;
          for (const sp of repaired) {
            if ((sp.slot === 'MOBILE' || sp.slot === 'LANDLINE') && sp.start <= 24) {
              leadPhoneEnd = Math.max(leadPhoneEnd, sp.end);
            }
          }
          if (leadPhoneEnd > 0) {
            geoStart = leadPhoneEnd;
          } else {
            for (const sp of repaired) {
              if (
                (sp.slot === 'RECIPIENT' || sp.slot === 'MOBILE' || sp.slot === 'LANDLINE' || sp.slot === 'COUNTRY') &&
                sp.start <= geoStart + 6
              ) {
                geoStart = Math.max(geoStart, sp.end);
              } else {
                break;
              }
            }
          }
          while (geoStart < rawText.length && TRIM_SEP_CHARS.has(rawText[geoStart])) {
            geoStart += 1;
          }
          if (this.gazetteer.matchCnAdminPrefix(rawText, geoStart).length === 0) {
            for (const sp of repaired) {
              if (
                (sp.slot === 'ADMIN1' || sp.slot === 'ADMIN2' || sp.slot === 'ADMIN3') &&
                this.gazetteer.matchCnAdminPrefix(rawText, sp.start).length > 0
              ) {
                geoStart = sp.start;
                break;
              }
            }
          }
        }
      }

      const adminMatches = this.gazetteer.matchCnAdminPrefix(rawText, geoStart);
      if (adminMatches.length > 0) {
        const adminEnd = adminMatches[adminMatches.length - 1][2];
        const existingInAdmin = repaired.filter((s) => s.start >= geoStart && s.end <= adminEnd);
        const sameAdmin =
          existingInAdmin.length === adminMatches.length &&
          existingInAdmin.every(
            (s, idx) =>
              s.slot === adminMatches[idx][0] &&
              s.start === adminMatches[idx][1] &&
              s.end === adminMatches[idx][2] &&
              s.text === adminMatches[idx][3]
          );
        if (!sameAdmin) {
          const keptBefore = repaired.filter((s) => s.end <= geoStart);
          const keptAfter = repaired.filter((s) => s.start >= adminEnd);
          const adminSpans: AddressSpan[] = adminMatches.map(([sl, st, ed, tx]) => ({
            slot: sl,
            start: st,
            end: ed,
            text: tx,
          }));
          repaired = [...keptBefore, ...adminSpans, ...keptAfter];
          notes.push(`国标区划前缀对齐: ${adminMatches.map(([sl, , , tx]) => `${sl}:${tx}`).join('/')}`);
        }

        let postPos = adminEnd;
        const mTown = /^([\u4e00-\u9fff]{1,6}(?:街道|苏木|镇|乡))/.exec(scanText.slice(postPos));
        if (mTown) {
          const tNorm = mTown[1];
          const tTxt = rawText.slice(postPos, postPos + tNorm.length);
          if (
            !endsWithAny(tNorm, CJK_ZONE_SUFFIXES) &&
            !['路', '大道', '大街', '公路', '胡同'].some((rd) => tNorm.includes(rd)) &&
            !['区', '區', '县', '縣', '市'].some((ch) => tNorm.includes(ch))
          ) {
            const tSt = postPos;
            const tEd = postPos + tTxt.length;
            const curInT = repaired.filter((s) => s.start < tEd && s.end > tSt);
            if (!(curInT.length === 1 && curInT[0].slot === 'TOWN' && curInT[0].start === tSt && curInT[0].end === tEd)) {
              const keptL = repaired.filter((s) => s.end <= tSt);
              const keptR = repaired.filter((s) => s.start >= tEd);
              repaired = [...keptL, { slot: 'TOWN', start: tSt, end: tEd, text: tTxt }, ...keptR];
              notes.push(`镇街边界对齐: TOWN(${tTxt})`);
            }
            postPos = tEd;
          }
        }

        let detailPos = detailStart !== null && detailStart >= postPos ? detailStart : postPos;
        if (detailPos > postPos) {
          const mTown2 = /^([\u4e00-\u9fff]{1,6}(?:街道|苏木|镇|乡))/.exec(scanText.slice(detailPos));
          if (mTown2) {
            const tNorm2 = mTown2[1];
            const tTxt2 = rawText.slice(detailPos, detailPos + tNorm2.length);
            if (
              !endsWithAny(tNorm2, CJK_ZONE_SUFFIXES) &&
              !['路', '大道', '大街', '公路', '胡同'].some((rd) => tNorm2.includes(rd)) &&
              !['区', '區', '县', '縣', '市'].some((ch) => tNorm2.includes(ch))
            ) {
              const tSt2 = detailPos;
              const tEd2 = detailPos + tTxt2.length;
              const curInT2 = repaired.filter((s) => s.start < tEd2 && s.end > tSt2);
              if (!(curInT2.length === 1 && curInT2[0].slot === 'TOWN' && curInT2[0].start === tSt2 && curInT2[0].end === tEd2)) {
                const keptL = repaired.filter((s) => s.end <= tSt2);
                const keptR = repaired.filter((s) => s.start >= tEd2);
                repaired = [...keptL, { slot: 'TOWN', start: tSt2, end: tEd2, text: tTxt2 }, ...keptR];
                notes.push(`镇街边界对齐: TOWN(${tTxt2})`);
              }
              detailPos = tEd2;
            }
          }
        }

        const mRural = /^([\u4e00-\u9fff]{1,5}村)(\d{1,3}组\d{1,4}号)/.exec(rawText.slice(detailPos));
        if (mRural) {
          const vTxt = mRural[1];
          const gTxt = mRural[2];
          const vSt = detailPos;
          const vEd = detailPos + vTxt.length;
          const gSt = vEd;
          const gEd = vEd + gTxt.length;
          const curInVg = repaired.filter((s) => s.start < gEd && s.end > vSt);
          if (
            !(
              curInVg.length === 2 &&
              curInVg[0].slot === 'TOWN' &&
              curInVg[0].start === vSt &&
              curInVg[0].end === vEd &&
              curInVg[1].slot === 'HOUSE_NO' &&
              curInVg[1].start === gSt &&
              curInVg[1].end === gEd
            )
          ) {
            const keptL = repaired.filter((s) => s.end <= vSt);
            const keptR = repaired.filter((s) => s.start >= gEd);
            repaired = [
              ...keptL,
              { slot: 'TOWN', start: vSt, end: vEd, text: vTxt },
              { slot: 'HOUSE_NO', start: gSt, end: gEd, text: gTxt },
              ...keptR,
            ];
            notes.push(`农村村组边界对齐: TOWN(${vTxt})+HOUSE_NO(${gTxt})`);
          }
        } else {
          let roadPos = detailPos;
          for (const spZ of repaired) {
            if (spZ.slot === 'POI_NOISE' && spZ.start === detailPos && endsWithAny(spZ.text, CJK_ZONE_SUFFIXES)) {
              roadPos = spZ.end;
              break;
            }
          }
          const mRoad =
            /^([\u4e00-\u9fff]{1,6}(?:大道|大街|公路|胡同|东路|西路|南路|北路|中路|东街|西街|南街|北街|中街|路|街))(?=\d|\*)/.exec(
              rawText.slice(roadPos)
            );
          if (mRoad) {
            const rTxt = mRoad[1];
            if (
              !endsWithAny(rTxt, CJK_ZONE_SUFFIXES) &&
              !rTxt.includes('街道') &&
              !['镇', '乡', '村', '市', '区', '县'].some((ch) => rTxt.includes(ch))
            ) {
              const rSt = roadPos;
              const rEd = roadPos + rTxt.length;
              const curInR = repaired.filter((s) => s.start < rEd && s.end > rSt);
              if (!(curInR.length === 1 && curInR[0].slot === 'ROAD' && curInR[0].start === rSt && curInR[0].end === rEd)) {
                const keptL = repaired.filter((s) => s.end <= rSt);
                const keptR = repaired.filter((s) => s.start >= rEd);
                repaired = [...keptL, { slot: 'ROAD', start: rSt, end: rEd, text: rTxt }, ...keptR];
                notes.push(`路名边界对齐: ROAD(${rTxt})`);
              }
            }
          }
        }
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
    let boundaryAfter: boolean[] | null = null;
    let anchorPlan: AnchorPlan | null = null;
    let summary1: string;

    let formKeyHints: Array<[string, number, number]> = [];
    let formValueHints: Array<[string, number, number]> = [];
    if (this.enableStep1Denoise) {
      normText = toHalfwidth1to1(rawText);
      const [repNorm, typoFixes] = repairTypos1to1(normText);
      normText = repNorm;
      [coreText, noiseSpan] = extractTrailingNoiseSpan(normText);
      const [maskedCore, fkHints, fkBounds] = maskFormKeys1to1(coreText);
      coreText = maskedCore;
      formKeyHints = fkHints;
      formValueHints = formKeyHintsToValueHints(rawText, fkHints);
      coreProfile = detectScriptProfile(coreText);
      [coreText, boundaryAfter] = normalizeSeparators1to1(coreText, {
        baseBoundaryAfter: fkBounds,
        isEnglish: coreProfile.dominant === 'en',
      });
      let caseFixed = false;
      if (coreProfile.dominant === 'en') {
        [coreText, caseFixed] = normalizeEnCase1to1(coreText);
      }
      anchorPlan = this.buildAnchorFirstPlan(
        rawText,
        coreText,
        boundaryAfter,
        formKeyHints,
        coreProfile
      );
      summary1 = `script=${coreProfile.dominant}, noise=${noiseSpan ? 'yes' : 'no'}, typos=${typoFixes.length}, form_keys=${formKeyHints.length}, anchors=${anchorPlan.anchorSpans.length}, reordered=${anchorPlan.reordered}, case_norm=${caseFixed}`;
      if (typoFixes.length > 0) step1Warnings.push(`错别字规范化: ${typoFixes.join(', ')}`);
      if (formKeyHints.length > 0) step1Warnings.push(`表单键掩码: ${formKeyHints.length} 处`);
      if (anchorPlan.reordered) step1Warnings.push('乱序字段规范化重排');
      if (noiseSpan !== null) step1Warnings.push(`剥离尾部噪声[${noiseSpan[0]}:${noiseSpan[1]}]`);
    } else {
      coreProfile = detectScriptProfile(rawText);
      summary1 = `passthrough script=${coreProfile.dominant}`;
    }

    steps.push({
      stepId: 'step_1_normalize_denoise',
      stepName: '规范化与去噪',
      executorId: 'normalizer_v2',
      passed: true,
      confidence: 1.0,
      backtracked: false,
      durationMs: performance.now() - t1,
      summary: summary1,
      warnings: step1Warnings,
    });

    // Step 2
    const t2 = performance.now();
    const draft = this.runDraftOnCore(
      rawText,
      normText,
      coreText,
      noiseSpan,
      useStrategy,
      null,
      boundaryAfter,
      anchorPlan
    );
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
        const cand = this.runDraftOnCore(
          rawText,
          normText,
          coreText,
          noiseSpan,
          altStrat,
          forcedId,
          boundaryAfter,
          anchorPlan
        );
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
        coreProfile,
        formValueHints,
        boundaryAfter
      );
      if (repairNotes.length > 0 || formKeyHints.length > 0) {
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
        if (slotSpans.length > 1) {
          if (slot === 'ROAD' && coreProfile.dominant !== 'en') {
            chosen = slotSpans.find((s) => endsWithAny(s.text, CJK_ROAD_SUFFIXES)) ?? slotSpans[0];
          } else if (slot === 'ADMIN3' && coreProfile.dominant !== 'en') {
            chosen = slotSpans.find((s) => !CJK_ZONE_BARE_SET.has(s.text)) ?? slotSpans[0];
          } else if (slot === 'HOUSE_NO') {
            chosen = slotSpans.find((s) => /[0-9*]/.test(s.text)) ?? slotSpans[0];
          } else if (slot === 'POSTCODE') {
            chosen =
              slotSpans.find((s) => (s.text.match(/[0-9*]/g)?.length ?? 0) >= 3) ?? slotSpans[0];
          } else if (slot === 'RECIPIENT' && formValueHints.length > 0) {
            const recHints = formValueHints.filter(([hk]) => hk === 'RECIPIENT');
            chosen =
              slotSpans.find((s) => recHints.some(([, hs, he]) => s.start >= hs && s.end <= he)) ??
              slotSpans[0];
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
