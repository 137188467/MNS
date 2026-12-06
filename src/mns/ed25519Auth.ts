import { sha256Hex } from './crypto';
import { KnowledgePacket } from './types';

// =============================================================================
// Pure Synchronous SHA-512 + RFC 8032 Ed25519 (Browser + Node, Zero Dependencies)
// =============================================================================

const SHA512_K: readonly bigint[] = [
  0x428a2f98d728ae22n, 0x7137449123ef65cdn, 0xb5c0fbcfec4d3b2fn, 0xe9b5dba58189dbbcn,
  0x3956c25bf348b538n, 0x59f111f1b605d019n, 0x923f82a4af194f9bn, 0xab1c5ed5da6d8118n,
  0xd807aa98a3030242n, 0x12835b0145706fben, 0x243185be4ee4b28cn, 0x550c7dc3d5ffb4e2n,
  0x72be5d74f27b896fn, 0x80deb1fe3b1696b1n, 0x9bdc06a725c71235n, 0xc19bf174cf692694n,
  0xe49b69c19ef14ad2n, 0xefbe4786384f25e3n, 0x0fc19dc68b8cd5b5n, 0x240ca1cc77ac9c65n,
  0x2de92c6f592b0275n, 0x4a7484aa6ea6e483n, 0x5cb0a9dcbd41fbd4n, 0x76f988da831153b5n,
  0x983e5152ee66dfabn, 0xa831c66d2db43210n, 0xb00327c898fb213fn, 0xbf597fc7beef0ee4n,
  0xc6e00bf33da88fc2n, 0xd5a79147930aa725n, 0x06ca6351e003826fn, 0x142929670a0e6e70n,
  0x27b70a8546d22ffcn, 0x2e1b21385c26c926n, 0x4d2c6dfc5ac42aedn, 0x53380d139d95b3dfn,
  0x650a73548baf63den, 0x766a0abb3c77b2a8n, 0x81c2c92e47edaee6n, 0x92722c851482353bn,
  0xa2bfe8a14cf10364n, 0xa81a664bbc423001n, 0xc24b8b70d0f89791n, 0xc76c51a30654be30n,
  0xd192e819d6ef5218n, 0xd69906245565a910n, 0xf40e35855771202an, 0x106aa07032bbd1b8n,
  0x19a4c116b8d2d0c8n, 0x1e376c085141ab53n, 0x2748774cdf8eeb99n, 0x34b0bcb5e19b48a8n,
  0x391c0cb3c5c95a63n, 0x4ed8aa4ae3418acbn, 0x5b9cca4f7763e373n, 0x682e6ff3d6b2b8a3n,
  0x748f82ee5defb2fcn, 0x78a5636f43172f60n, 0x84c87814a1f0ab72n, 0x8cc702081a6439ecn,
  0x90befffa23631e28n, 0xa4506cebde82bde9n, 0xbef9a3f7b2c67915n, 0xc67178f2e372532bn,
  0xca273eceea26619cn, 0xd186b8c721c0c207n, 0xeada7dd6cde0eb1en, 0xf57d4f7fee6ed178n,
  0x06f067aa72176fban, 0x0a637dc5a2c898a6n, 0x113f9804bef90daen, 0x1b710b35131c471bn,
  0x28db77f523047d84n, 0x32caab7b40c72493n, 0x3c9ebe0a15c9bebcn, 0x431d67c49c100d4cn,
  0x4cc5d4becb3e42b6n, 0x597f299cfc657e2an, 0x5fcb6fab3ad6faecn, 0x6c44198c4a475817n,
];

const MASK64 = 0xffffffffffffffffn;

function rotr64(x: bigint, n: bigint): bigint {
  return ((x >> n) | (x << (64n - n))) & MASK64;
}

export function sha512Bytes(data: Uint8Array): Uint8Array {
  const bitLen = BigInt(data.length) * 8n;
  const paddedLen = Math.ceil((data.length + 17) / 128) * 128;
  const buf = new Uint8Array(paddedLen);
  buf.set(data);
  buf[data.length] = 0x80;
  // Write 128-bit big-endian bit length at end (high 64 bits = 0)
  for (let i = 0; i < 8; i++) {
    buf[paddedLen - 1 - i] = Number((bitLen >> BigInt(i * 8)) & 0xffn);
  }

  let h0 = 0x6a09e667f3bcc908n;
  let h1 = 0xbb67ae8584caa73bn;
  let h2 = 0x3c6ef372fe94f82bn;
  let h3 = 0xa54ff53a5f1d36f1n;
  let h4 = 0x510e527fade682d1n;
  let h5 = 0x9b05688c2b3e6c1fn;
  let h6 = 0x1f83d9abfb41bd6bn;
  let h7 = 0x5be0cd19137e2179n;

  const w = new Array<bigint>(80);
  for (let offset = 0; offset < paddedLen; offset += 128) {
    for (let i = 0; i < 16; i++) {
      let v = 0n;
      for (let b = 0; b < 8; b++) v = (v << 8n) | BigInt(buf[offset + i * 8 + b]);
      w[i] = v;
    }
    for (let i = 16; i < 80; i++) {
      const s0 = rotr64(w[i - 15], 1n) ^ rotr64(w[i - 15], 8n) ^ (w[i - 15] >> 7n);
      const s1 = rotr64(w[i - 2], 19n) ^ rotr64(w[i - 2], 61n) ^ (w[i - 2] >> 6n);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) & MASK64;
    }

    let a = h0, b = h1, c = h2, d = h3, e = h4, f = h5, g = h6, h = h7;
    for (let i = 0; i < 80; i++) {
      const s1 = rotr64(e, 14n) ^ rotr64(e, 18n) ^ rotr64(e, 41n);
      const ch = (e & f) ^ ((~e & MASK64) & g);
      const t1 = (h + s1 + ch + SHA512_K[i] + w[i]) & MASK64;
      const s0 = rotr64(a, 28n) ^ rotr64(a, 34n) ^ rotr64(a, 39n);
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const t2 = (s0 + maj) & MASK64;
      h = g; g = f; f = e; e = (d + t1) & MASK64;
      d = c; c = b; b = a; a = (t1 + t2) & MASK64;
    }
    h0 = (h0 + a) & MASK64; h1 = (h1 + b) & MASK64;
    h2 = (h2 + c) & MASK64; h3 = (h3 + d) & MASK64;
    h4 = (h4 + e) & MASK64; h5 = (h5 + f) & MASK64;
    h6 = (h6 + g) & MASK64; h7 = (h7 + h) & MASK64;
  }

  const out = new Uint8Array(64);
  const hs = [h0, h1, h2, h3, h4, h5, h6, h7];
  for (let i = 0; i < 8; i++) {
    for (let b = 0; b < 8; b++) {
      out[i * 8 + (7 - b)] = Number((hs[i] >> BigInt(b * 8)) & 0xffn);
    }
  }
  return out;
}

const P = (1n << 255n) - 19n;
const L = (1n << 252n) + 27742317777372353535851937790883648493n;

function mod(a: bigint, m: bigint = P): bigint {
  const r = a % m;
  return r >= 0n ? r : r + m;
}

function modPow(base: bigint, exp: bigint, m: bigint = P): bigint {
  let res = 1n;
  let b = mod(base, m);
  let e = exp;
  while (e > 0n) {
    if ((e & 1n) === 1n) res = (res * b) % m;
    b = (b * b) % m;
    e >>= 1n;
  }
  return res;
}

function modInv(a: bigint, m: bigint = P): bigint {
  return modPow(a, m - 2n, m);
}

const D = mod(-121665n * modInv(121666n));
const SQRT_M1 = modPow(2n, (P - 1n) / 4n);

type ExtPoint = readonly [bigint, bigint, bigint, bigint];
const NEUTRAL: ExtPoint = [0n, 1n, 1n, 0n];

function recoverX(y: bigint, sign: bigint): bigint | null {
  if (y >= P) return null;
  const x2 = mod((y * y - 1n) * modInv(D * y * y + 1n));
  if (x2 === 0n) return sign === 1n ? null : 0n;
  let x = modPow(x2, (P + 3n) / 8n);
  if (mod(x * x - x2) !== 0n) x = mod(x * SQRT_M1);
  if (mod(x * x - x2) !== 0n) return null;
  if ((x & 1n) !== sign) x = P - x;
  return x;
}

const BY = mod(4n * modInv(5n));
const BX = recoverX(BY, 0n)!;
const BASE_PT: ExtPoint = [BX, BY, 1n, mod(BX * BY)];

function pointAdd(p1: ExtPoint, p2: ExtPoint): ExtPoint {
  const [x1, y1, z1, t1] = p1;
  const [x2, y2, z2, t2] = p2;
  const a = mod((y1 - x1) * (y2 - x2));
  const b = mod((y1 + x1) * (y2 + x2));
  const c = mod(2n * t1 * t2 * D);
  const d = mod(2n * z1 * z2);
  const e = mod(b - a);
  const f = mod(d - c);
  const g = mod(d + c);
  const h = mod(b + a);
  return [mod(e * f), mod(g * h), mod(f * g), mod(e * h)];
}

function scalarMul(s: bigint, pt: ExtPoint): ExtPoint {
  let res = NEUTRAL;
  let cur = pt;
  let k = s;
  while (k > 0n) {
    if ((k & 1n) === 1n) res = pointAdd(res, cur);
    cur = pointAdd(cur, cur);
    k >>= 1n;
  }
  return res;
}

function bytesToBigIntLE(bytes: Uint8Array): bigint {
  let v = 0n;
  for (let i = bytes.length - 1; i >= 0; i--) v = (v << 8n) | BigInt(bytes[i]);
  return v;
}

function bigIntToBytesLE(v: bigint, len: number): Uint8Array {
  const out = new Uint8Array(len);
  let cur = v;
  for (let i = 0; i < len; i++) {
    out[i] = Number(cur & 0xffn);
    cur >>= 8n;
  }
  return out;
}

function encodePoint(pt: ExtPoint): Uint8Array {
  const [x, y, z] = pt;
  const zi = modInv(z);
  const xn = mod(x * zi);
  const yn = mod(y * zi);
  return bigIntToBytesLE(yn | ((xn & 1n) << 255n), 32);
}

function decodePoint(raw: Uint8Array): ExtPoint | null {
  if (raw.length !== 32) return null;
  const bits = bytesToBigIntLE(raw);
  const y = bits & ((1n << 255n) - 1n);
  const sign = (bits >> 255n) & 1n;
  const x = recoverX(y, sign);
  if (x === null) return null;
  return [x, y, 1n, mod(x * y)];
}

function clampScalar(hPrefix: Uint8Array): bigint {
  const arr = new Uint8Array(hPrefix);
  arr[0] &= 248;
  arr[31] &= 63;
  arr[31] |= 64;
  return bytesToBigIntLE(arr);
}

function concatBytes(...chunks: Uint8Array[]): Uint8Array {
  const total = chunks.reduce((s, c) => s + c.length, 0);
  const out = new Uint8Array(total);
  let pos = 0;
  for (const c of chunks) {
    out.set(c, pos);
    pos += c.length;
  }
  return out;
}

export function hexToBytes(hex: string): Uint8Array {
  const clean = hex.trim().toLowerCase();
  if (clean.length % 2 !== 0 || !/^[0-9a-f]*$/.test(clean)) {
    throw new Error('Invalid hex string');
  }
  const out = new Uint8Array(clean.length / 2);
  for (let i = 0; i < out.length; i++) {
    out[i] = parseInt(clean.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}

export function bytesToHex(bytes: Uint8Array): string {
  let s = '';
  for (let i = 0; i < bytes.length; i++) s += bytes[i].toString(16).padStart(2, '0');
  return s;
}

export function ed25519PublicKey(seed32: Uint8Array): Uint8Array {
  if (seed32.length !== 32) throw new Error('Ed25519 seed must be 32 bytes');
  const h = sha512Bytes(seed32);
  const a = clampScalar(h.slice(0, 32));
  return encodePoint(scalarMul(a, BASE_PT));
}

export function ed25519Sign(seed32: Uint8Array, message: Uint8Array): Uint8Array {
  if (seed32.length !== 32) throw new Error('Ed25519 seed must be 32 bytes');
  const h = sha512Bytes(seed32);
  const a = clampScalar(h.slice(0, 32));
  const prefix = h.slice(32);
  const pub = encodePoint(scalarMul(a, BASE_PT));
  const r = mod(bytesToBigIntLE(sha512Bytes(concatBytes(prefix, message))), L);
  const rBytes = encodePoint(scalarMul(r, BASE_PT));
  const k = mod(bytesToBigIntLE(sha512Bytes(concatBytes(rBytes, pub, message))), L);
  const s = mod(r + k * a, L);
  return concatBytes(rBytes, bigIntToBytesLE(s, 32));
}

export function ed25519Verify(
  publicKey: Uint8Array,
  message: Uint8Array,
  signature: Uint8Array
): boolean {
  if (publicKey.length !== 32 || signature.length !== 64) return false;
  const aPt = decodePoint(publicKey);
  const rPt = decodePoint(signature.slice(0, 32));
  if (!aPt || !rPt) return false;
  const s = bytesToBigIntLE(signature.slice(32));
  if (s >= L) return false;
  const k = mod(bytesToBigIntLE(sha512Bytes(concatBytes(signature.slice(0, 32), publicKey, message))), L);
  const lhs = encodePoint(scalarMul(s, BASE_PT));
  const rhs = encodePoint(pointAdd(rPt, scalarMul(k, aPt)));
  for (let i = 0; i < 32; i++) if (lhs[i] !== rhs[i]) return false;
  return true;
}

// =============================================================================
// MNS 1.0 Sender Identity Authentication Primitives
// =============================================================================

export interface Ed25519KeyPair {
  expertId: string;
  privateKeyHex: string;
  publicKeyHex: string;
}

export interface PacketSignatureEnvelope {
  algorithm: 'Ed25519';
  signerExpertId: string;
  publicKeyHex: string;
  signatureHex: string;
  signedPayloadDigest: string;
}

export interface SignatureVerificationResult {
  valid: boolean;
  code: 'UNSIGNED_PACKET' | 'UNTRUSTED_SENDER' | 'INVALID_SIGNATURE' | null;
  reason: string;
}

export function keyPairFromSeedHex(expertId: string, seedHex: string): Ed25519KeyPair {
  const seed = hexToBytes(seedHex);
  const pub = ed25519PublicKey(seed);
  return { expertId, privateKeyHex: bytesToHex(seed), publicKeyHex: bytesToHex(pub) };
}

export function keyPairFromDeterministicLabel(
  expertId: string,
  salt = 'mns-1.0-key'
): Ed25519KeyPair {
  const seedHex = sha256Hex(`${salt}:${expertId}`);
  return keyPairFromSeedHex(expertId, seedHex);
}

export class TrustedKeyRegistry {
  private readonly keys = new Map<string, string>();

  constructor(initial?: Record<string, string>) {
    if (initial) {
      for (const [k, v] of Object.entries(initial)) this.register(k, v);
    }
  }

  public register(expertId: string, publicKeyHex: string): void {
    if (hexToBytes(publicKeyHex).length !== 32) {
      throw new Error('Invalid Ed25519 public key length');
    }
    this.keys.set(expertId, publicKeyHex.toLowerCase());
  }

  public revoke(expertId: string): void {
    this.keys.delete(expertId);
  }

  public get(expertId: string): string | null {
    return this.keys.get(expertId) ?? null;
  }

  public exportDict(): Record<string, string> {
    return Object.fromEntries(this.keys.entries());
  }
}

export function canonicalSigningMessage(params: {
  packetId: string;
  sourceExpertId: string;
  targetExpertId: string;
  taskLabel: string;
  checksum: string;
  createdAt: string;
}): string {
  return `mns.ed25519.v1|${params.packetId}|${params.sourceExpertId}|${params.targetExpertId}|${params.taskLabel}|${params.checksum}|${params.createdAt}`;
}

export function signKnowledgePacket(
  packet: KnowledgePacket,
  keyPair: Ed25519KeyPair
): PacketSignatureEnvelope {
  const msgStr = canonicalSigningMessage({
    packetId: packet.packetId,
    sourceExpertId: packet.sourceExpertId,
    targetExpertId: packet.targetExpertId,
    taskLabel: String(packet.taskLabel),
    checksum: packet.checksum,
    createdAt: packet.createdAt,
  });
  const msgBytes = new TextEncoder().encode(msgStr);
  const sig = ed25519Sign(hexToBytes(keyPair.privateKeyHex), msgBytes);
  return {
    algorithm: 'Ed25519',
    signerExpertId: keyPair.expertId,
    publicKeyHex: keyPair.publicKeyHex,
    signatureHex: bytesToHex(sig),
    signedPayloadDigest: sha256Hex(msgStr),
  };
}

export function verifyKnowledgePacketSignature(
  packet: KnowledgePacket,
  envelope: PacketSignatureEnvelope | null | undefined,
  registry: TrustedKeyRegistry
): SignatureVerificationResult {
  if (!envelope) {
    return { valid: false, code: 'UNSIGNED_PACKET', reason: '缺少发送者 Ed25519 数字签名' };
  }
  if (envelope.algorithm !== 'Ed25519') {
    return { valid: false, code: 'INVALID_SIGNATURE', reason: `不支持的签名算法: ${envelope.algorithm}` };
  }
  if (envelope.signerExpertId !== packet.sourceExpertId) {
    return {
      valid: false,
      code: 'UNTRUSTED_SENDER',
      reason: `签名者身份不匹配: packet.source=${packet.sourceExpertId}, signer=${envelope.signerExpertId}`,
    };
  }
  const trustedPub = registry.get(packet.sourceExpertId);
  if (!trustedPub) {
    return {
      valid: false,
      code: 'UNTRUSTED_SENDER',
      reason: `发送者 '${packet.sourceExpertId}' 未在受信公钥注册表中登记`,
    };
  }
  if (trustedPub.toLowerCase() !== envelope.publicKeyHex.toLowerCase()) {
    return {
      valid: false,
      code: 'UNTRUSTED_SENDER',
      reason: `发送者 '${packet.sourceExpertId}' 公钥与受信注册表不一致（疑似冒充）`,
    };
  }
  const msgStr = canonicalSigningMessage({
    packetId: packet.packetId,
    sourceExpertId: packet.sourceExpertId,
    targetExpertId: packet.targetExpertId,
    taskLabel: String(packet.taskLabel),
    checksum: packet.checksum,
    createdAt: packet.createdAt,
  });
  try {
    const ok = ed25519Verify(
      hexToBytes(trustedPub),
      new TextEncoder().encode(msgStr),
      hexToBytes(envelope.signatureHex)
    );
    if (!ok) {
      return {
        valid: false,
        code: 'INVALID_SIGNATURE',
        reason: 'Ed25519 非对称验签失败（签名伪造或内容被篡改）',
      };
    }
    return { valid: true, code: null, reason: 'Ed25519 身份验签通过' };
  } catch {
    return { valid: false, code: 'INVALID_SIGNATURE', reason: 'Ed25519 签名格式非法' };
  }
}

export function signRawMessage(keyPair: Ed25519KeyPair, message: string): string {
  const sig = ed25519Sign(hexToBytes(keyPair.privateKeyHex), new TextEncoder().encode(message));
  return bytesToHex(sig);
}

export function verifyRawMessage(
  publicKeyHex: string,
  message: string,
  signatureHex: string
): boolean {
  try {
    return ed25519Verify(
      hexToBytes(publicKeyHex),
      new TextEncoder().encode(message),
      hexToBytes(signatureHex)
    );
  } catch {
    return false;
  }
}
