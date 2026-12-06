// Pure synchronous SHA-256 implementation for deterministic content integrity checksums
// across both Node.js CLI tests and browser runtime without async WebCrypto divergence.
// Note: Content checksum verifies data integrity only, not cryptographic identity authentication.

const K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

function rightRotate(value: number, amount: number): number {
  return (value >>> amount) | (value << (32 - amount));
}

export function sha256Hex(message: string): string {
  const utf8 = new TextEncoder().encode(message);
  const bitLen = utf8.length * 8;
  const paddedLen = Math.ceil((utf8.length + 9) / 64) * 64;
  const bytes = new Uint8Array(paddedLen);
  bytes.set(utf8);
  bytes[utf8.length] = 0x80;

  const view = new DataView(bytes.buffer);
  view.setUint32(paddedLen - 8, Math.floor(bitLen / 0x100000000), false);
  view.setUint32(paddedLen - 4, bitLen >>> 0, false);

  let h0 = 0x6a09e667;
  let h1 = 0xbb67ae85;
  let h2 = 0x3c6ef372;
  let h3 = 0xa54ff53a;
  let h4 = 0x510e527f;
  let h5 = 0x9b05688c;
  let h6 = 0x1f83d9ab;
  let h7 = 0x5be0cd19;

  const w = new Uint32Array(64);

  for (let offset = 0; offset < paddedLen; offset += 64) {
    for (let i = 0; i < 16; i++) {
      w[i] = view.getUint32(offset + i * 4, false);
    }
    for (let i = 16; i < 64; i++) {
      const s0 = rightRotate(w[i - 15], 7) ^ rightRotate(w[i - 15], 18) ^ (w[i - 15] >>> 3);
      const s1 = rightRotate(w[i - 2], 17) ^ rightRotate(w[i - 2], 19) ^ (w[i - 2] >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }

    let a = h0;
    let b = h1;
    let c = h2;
    let d = h3;
    let e = h4;
    let f = h5;
    let g = h6;
    let h = h7;

    for (let i = 0; i < 64; i++) {
      const S1 = rightRotate(e, 6) ^ rightRotate(e, 11) ^ rightRotate(e, 25);
      const ch = (e & f) ^ (~e & g);
      const temp1 = (h + S1 + ch + K[i] + w[i]) >>> 0;
      const S0 = rightRotate(a, 2) ^ rightRotate(a, 13) ^ rightRotate(a, 22);
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const temp2 = (S0 + maj) >>> 0;

      h = g;
      g = f;
      f = e;
      e = (d + temp1) >>> 0;
      d = c;
      c = b;
      b = a;
      a = (temp1 + temp2) >>> 0;
    }

    h0 = (h0 + a) >>> 0;
    h1 = (h1 + b) >>> 0;
    h2 = (h2 + c) >>> 0;
    h3 = (h3 + d) >>> 0;
    h4 = (h4 + e) >>> 0;
    h5 = (h5 + f) >>> 0;
    h6 = (h6 + g) >>> 0;
    h7 = (h7 + h) >>> 0;
  }

  return [h0, h1, h2, h3, h4, h5, h6, h7]
    .map((val) => val.toString(16).padStart(8, '0'))
    .join('');
}

function fmt8(value: number): string {
  const v = Math.abs(value) < 0.5e-8 ? 0 : value;
  const s = v.toFixed(8);
  return s === '-0.00000000' ? '0.00000000' : s;
}

export function computePacketChecksum(payload: {
  packetId: string;
  sourceExpertId: string;
  targetExpertId: string;
  modelVersion: string;
  parentKnowledgeId: string | null;
  knowledgeType: string;
  taskLabel: string;
  createdAt: string;
  hopCount: number;
  maxHops: number;
  visitedExperts: readonly string[];
  samples: ReadonlyArray<{ x: readonly [number, number]; y: number }>;
  reasoningTraces?: ReadonlyArray<{
    chainId: string;
    finalOutput: number;
    steps: ReadonlyArray<{
      stepId: string;
      outputKey: string;
      finalValue: number;
      verified: boolean;
    }>;
  }>;
  sequenceSamples?: ReadonlyArray<{
    text: string;
    tokens: readonly string[];
    tokenTags: readonly string[];
  }>;
}): string {
  const canonicalObj: Record<string, unknown> = {
    packetId: payload.packetId,
    sourceExpertId: payload.sourceExpertId,
    targetExpertId: payload.targetExpertId,
    modelVersion: payload.modelVersion,
    parentKnowledgeId: payload.parentKnowledgeId,
    knowledgeType: payload.knowledgeType,
    taskLabel: payload.taskLabel,
    createdAt: payload.createdAt,
    hopCount: payload.hopCount,
    maxHops: payload.maxHops,
    visitedExperts: [...payload.visitedExperts],
    samples: payload.samples.map((s) => [fmt8(s.x[0]), fmt8(s.x[1]), fmt8(s.y)]),
  };
  if (payload.reasoningTraces !== undefined) {
    canonicalObj.reasoningTraces = payload.reasoningTraces.map((tr) => ({
      chainId: tr.chainId,
      finalOutput: fmt8(tr.finalOutput),
      steps: tr.steps.map((st) => [
        st.stepId,
        st.outputKey,
        fmt8(st.finalValue),
        Boolean(st.verified),
      ]),
    }));
  }
  if (payload.sequenceSamples !== undefined) {
    canonicalObj.sequenceSamples = payload.sequenceSamples.map((seq) => ({
      text: seq.text,
      tokens: [...seq.tokens],
      tokenTags: [...seq.tokenTags],
    }));
  }
  const canonical = JSON.stringify(canonicalObj);
  return sha256Hex(canonical);
}

/**
 * Recursively freezes a KnowledgePacket (and nested samples, provenance entries,
 * and reasoning traces) so receivers/peers cannot mutate packets in-process.
 */
export function freezeKnowledgePacket<T extends object>(packet: T): Readonly<T> {
  const seen = new Set<unknown>();
  const deepFreeze = (obj: unknown): void => {
    if (obj === null || typeof obj !== 'object' || seen.has(obj)) return;
    seen.add(obj);
    if (Array.isArray(obj)) {
      for (const item of obj) deepFreeze(item);
    } else {
      for (const val of Object.values(obj as Record<string, unknown>)) {
        deepFreeze(val);
      }
    }
    Object.freeze(obj);
  };
  deepFreeze(packet);
  return packet;
}
