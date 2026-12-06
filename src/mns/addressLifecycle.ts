import { AddressCotExecutor, AddressCotResult } from './addressCot';
import {
  AddressDatasetRecord,
  PoisonedAddressRecord,
  evaluateM2ByGroup,
  hasIllegalBioesSequence,
} from './addressDataset';
import { AddressMultiExpertEngine } from './addressEnsemble';
import { AddressGazetteer, loadAddressGazetteer } from './addressGazetteer';
import {
  AddressEvalReport,
  AddressExample,
  BIOES_TAGS,
  ScriptLabel,
  TAG_TO_ID,
  spansToBioes,
  tokenizeAddress,
} from './addressSchema';
import { AddressSequenceTagger } from './addressTagger';
import { computePacketChecksum, freezeKnowledgePacket } from './crypto';
import {
  PacketSignatureEnvelope,
  TrustedKeyRegistry,
  verifyKnowledgePacketSignature,
} from './ed25519Auth';
import {
  KnowledgePacket,
  PacketValidationResult,
  RejectionCode,
  SequenceKnowledgeSample,
  ValidationCheck,
} from './types';

export interface AddressTransferResult {
  packetId: string;
  sourceExpertId: string;
  targetExpertId: string;
  status: 'ACCEPTED' | 'REJECTED_VALIDATION' | 'ROLLED_BACK';
  rejectionCode: RejectionCode | null;
  validationPassed: boolean;
  preTargetF1: number;
  postTargetF1: number;
  preOldF1: number;
  postOldF1: number;
  oldForgetting: number;
  probeMaxDiff: number;
  replayUsed: boolean;
  replayCount: number;
  versionBefore: string;
  versionAfter: string;
  reason: string;
  durationMs: number;
}

export interface AddressEdgeState {
  edgeId: string;
  expertId: string;
  script: ScriptLabel;
  weight: number;
  active: boolean;
  totalCalls: number;
  successCount: number;
  failureCount: number;
  prunedAtStep: number | null;
}

export interface AddressEmaFeedbackReport {
  probeCount: number;
  steadyCount: number;
  probeBacktrackRate: number;
  steadyBacktrackRate: number;
  probeAvgCalls: number;
  steadyAvgCalls: number;
  probeMacroF1: number;
  steadyMacroF1: number;
  prunedEdges: string[];
  edges: Record<string, AddressEdgeState>;
}

export function buildPoisonedSequencePacket(params: {
  sourceExpertId: string;
  targetExpertId: string;
  poisonedRecords: readonly PoisonedAddressRecord[];
  contractId?: string;
  packetId?: string;
  tamperChecksum?: boolean;
}): KnowledgePacket {
  const contractId = params.contractId ?? 'mns.address_bioes.v1';
  const createdAt = new Date().toISOString();
  const packetId = params.packetId ?? `pkt_poison_${params.sourceExpertId}_to_${params.targetExpertId}`;
  const sequenceSamples: SequenceKnowledgeSample[] = params.poisonedRecords.map((rec) => ({
    text: rec.text,
    tokens: [...rec.tokens],
    tokenTags: [...rec.poisonedTags],
  }));

  let checksum = computePacketChecksum({
    packetId,
    sourceExpertId: params.sourceExpertId,
    targetExpertId: params.targetExpertId,
    modelVersion: 'v1.0.0-poison',
    parentKnowledgeId: null,
    knowledgeType: 'sequence_pseudo_labels',
    taskLabel: contractId,
    createdAt,
    hopCount: 1,
    maxHops: 3,
    visitedExperts: [params.sourceExpertId],
    samples: [],
    sequenceSamples,
  });
  if (params.tamperChecksum) {
    checksum = (checksum[0] !== '0' ? '0' : '1') + checksum.slice(1);
  }

  return freezeKnowledgePacket({
    packetId,
    sourceExpertId: params.sourceExpertId,
    targetExpertId: params.targetExpertId,
    modelVersion: 'v1.0.0-poison',
    parentKnowledgeId: null,
    provenanceChain: [
      {
        expertId: params.sourceExpertId,
        packetId,
        modelVersion: 'v1.0.0-poison',
        hop: 1,
        taskLabel: contractId,
        createdAt,
        checksum,
      },
    ],
    knowledgeType: 'sequence_pseudo_labels',
    taskLabel: contractId,
    createdAt,
    hopCount: 1,
    maxHops: 3,
    visitedExperts: [params.sourceExpertId],
    samples: [],
    checksum,
    sequenceSamples,
  });
}

export function emitCotSequenceKnowledgePacket(params: {
  cotTeacher: AddressCotExecutor;
  sourceExpertId: string;
  targetExpertId: string;
  queryTexts: readonly string[];
  packetId?: string;
  maxHops?: number;
  softLabelSmoothing?: number;
}): KnowledgePacket {
  const createdAt = new Date().toISOString();
  const packetId =
    params.packetId ?? `pkt_cot_addr_${params.sourceExpertId}_to_${params.targetExpertId}_1`;
  const maxHops = params.maxHops ?? 3;
  const numClasses = BIOES_TAGS.length;
  const eps = Math.max(0, Math.min(0.15, params.softLabelSmoothing ?? 0.04));
  const off = eps / Math.max(1, numClasses - 1);
  const on = 1 - eps;

  const sequenceSamples: SequenceKnowledgeSample[] = params.queryTexts.map((rawText) => {
    const res = params.cotTeacher.parse(rawText);
    const tokenProbs = res.tags.map((tag) => {
      const row = new Array<number>(numClasses).fill(off);
      row[TAG_TO_ID.get(tag) ?? 0] = on;
      return row;
    });
    return {
      text: res.rawText,
      tokens: res.tokens.map((t) => t.text),
      tokenTags: [...res.tags],
      tokenProbs,
    };
  });

  const contractId = params.cotTeacher.engine.contract.contractId;
  const checksum = computePacketChecksum({
    packetId,
    sourceExpertId: params.sourceExpertId,
    targetExpertId: params.targetExpertId,
    modelVersion: 'v4.0.0-cot',
    parentKnowledgeId: null,
    knowledgeType: 'sequence_pseudo_labels',
    taskLabel: contractId,
    createdAt,
    hopCount: 1,
    maxHops,
    visitedExperts: [params.sourceExpertId],
    samples: [],
    sequenceSamples,
  });

  return freezeKnowledgePacket({
    packetId,
    sourceExpertId: params.sourceExpertId,
    targetExpertId: params.targetExpertId,
    modelVersion: 'v4.0.0-cot',
    parentKnowledgeId: null,
    provenanceChain: [
      {
        expertId: params.sourceExpertId,
        packetId,
        modelVersion: 'v4.0.0-cot',
        hop: 1,
        taskLabel: contractId,
        createdAt,
        checksum,
      },
    ],
    knowledgeType: 'sequence_pseudo_labels',
    taskLabel: contractId,
    createdAt,
    hopCount: 1,
    maxHops,
    visitedExperts: [params.sourceExpertId],
    samples: [],
    checksum,
    sequenceSamples,
  });
}

export class AddressTransferGuard {
  public readonly minTargetGain: number;
  public readonly maxOldForgetting: number;
  public readonly maxSlotDrop: number;
  public readonly minCoreSlotF1: number;
  public readonly minAcceptableTargetF1: number;
  public readonly trustedKeys: TrustedKeyRegistry | null;
  public readonly requireSignature: boolean;
  private readonly acceptedIds = new Map<string, Set<string>>();
  private readonly versions = new Map<string, string>();

  constructor(params?: {
    minTargetGain?: number;
    maxOldForgetting?: number;
    maxSlotDrop?: number;
    minCoreSlotF1?: number;
    minAcceptableTargetF1?: number;
    trustedKeys?: TrustedKeyRegistry | null;
    requireSignature?: boolean;
  }) {
    this.minTargetGain = params?.minTargetGain ?? 0.02;
    this.maxOldForgetting = params?.maxOldForgetting ?? 0.05;
    this.maxSlotDrop = params?.maxSlotDrop ?? 0.15;
    this.minCoreSlotF1 = params?.minCoreSlotF1 ?? 0.15;
    this.minAcceptableTargetF1 = params?.minAcceptableTargetF1 ?? 0.7;
    this.trustedKeys = params?.trustedKeys ?? null;
    this.requireSignature = params?.requireSignature ?? false;
  }

  public getVersion(expertId: string): string {
    return this.versions.get(expertId) ?? 'v1.0.0';
  }

  public validateSequencePacket(
    student: AddressSequenceTagger,
    packet: KnowledgePacket,
    signatureEnvelope?: PacketSignatureEnvelope | null
  ): PacketValidationResult {
    const checks: ValidationCheck[] = [];
    const seen = this.acceptedIds.get(student.expertId) ?? new Set<string>();
    this.acceptedIds.set(student.expertId, seen);

    if (seen.has(packet.packetId)) {
      return {
        valid: false,
        checks: [{ name: '幂等重放防护', passed: false, detail: `重复包 ${packet.packetId}`, code: 'DUPLICATE_PACKET' }],
        rejectionReason: `重复知识包: ${packet.packetId}`,
        rejectionCode: 'DUPLICATE_PACKET',
      };
    }

    if (packet.targetExpertId !== student.expertId) {
      return {
        valid: false,
        checks: [{ name: '收件人匹配', passed: false, detail: `expected=${student.expertId}`, code: 'RECIPIENT_MISMATCH' }],
        rejectionReason: '收件人不匹配',
        rejectionCode: 'RECIPIENT_MISMATCH',
      };
    }
    checks.push({ name: '收件人匹配', passed: true, detail: student.expertId });

    if (packet.knowledgeType !== 'sequence_pseudo_labels') {
      return {
        valid: false,
        checks: [...checks, { name: '知识类型', passed: false, detail: packet.knowledgeType, code: 'INVALID_TYPE_OR_TASK' }],
        rejectionReason: '知识包类型不支持序列标注迁移',
        rejectionCode: 'INVALID_TYPE_OR_TASK',
      };
    }
    checks.push({ name: '知识类型', passed: true, detail: packet.knowledgeType });

    if (packet.taskLabel !== student.contract.contractId) {
      return {
        valid: false,
        checks: [...checks, { name: '契约匹配', passed: false, detail: String(packet.taskLabel), code: 'INVALID_TYPE_OR_TASK' }],
        rejectionReason: '地址契约不匹配',
        rejectionCode: 'INVALID_TYPE_OR_TASK',
      };
    }
    checks.push({ name: '契约匹配', passed: true, detail: String(packet.taskLabel) });

    if (packet.hopCount > packet.maxHops) {
      return {
        valid: false,
        checks: [...checks, { name: '跳数限制', passed: false, detail: `${packet.hopCount}/${packet.maxHops}`, code: 'HOP_LIMIT_EXCEEDED' }],
        rejectionReason: '跳数超限',
        rejectionCode: 'HOP_LIMIT_EXCEEDED',
      };
    }
    if (packet.visitedExperts.includes(student.expertId)) {
      return {
        valid: false,
        checks: [...checks, { name: '路由环路', passed: false, detail: student.expertId, code: 'ROUTING_CYCLE' }],
        rejectionReason: '检测到路由环路',
        rejectionCode: 'ROUTING_CYCLE',
      };
    }
    checks.push({ name: '跳数与环路', passed: true, detail: `${packet.hopCount}/${packet.maxHops}` });

    const expectedCs = computePacketChecksum({
      packetId: packet.packetId,
      sourceExpertId: packet.sourceExpertId,
      targetExpertId: packet.targetExpertId,
      modelVersion: packet.modelVersion,
      parentKnowledgeId: packet.parentKnowledgeId,
      knowledgeType: packet.knowledgeType,
      taskLabel: packet.taskLabel,
      createdAt: packet.createdAt,
      hopCount: packet.hopCount,
      maxHops: packet.maxHops,
      visitedExperts: packet.visitedExperts,
      samples: packet.samples,
      reasoningTraces: packet.reasoningTraces,
      sequenceSamples: packet.sequenceSamples,
    });
    if (expectedCs !== packet.checksum) {
      return {
        valid: false,
        checks: [...checks, { name: 'SHA-256 校验和', passed: false, detail: '校验和不匹配', code: 'CHECKSUM_MISMATCH' }],
        rejectionReason: '知识包校验和被篡改',
        rejectionCode: 'CHECKSUM_MISMATCH',
      };
    }
    checks.push({ name: 'SHA-256 校验和', passed: true, detail: packet.checksum.slice(0, 12) });

    const seqSamples = packet.sequenceSamples ?? [];
    if (seqSamples.length === 0) {
      return {
        valid: false,
        checks: [...checks, { name: '序列样本非空', passed: false, detail: 'empty', code: 'INVALID_STRUCTURE' }],
        rejectionReason: '序列样本为空',
        rejectionCode: 'INVALID_STRUCTURE',
      };
    }

    for (const s of seqSamples) {
      if (s.tokens.length === 0 || s.tokens.length !== s.tokenTags.length) {
        return {
          valid: false,
          checks: [...checks, { name: '词元/标签对齐', passed: false, detail: 'length mismatch', code: 'INVALID_STRUCTURE' }],
          rejectionReason: '词元与标签长度不一致',
          rejectionCode: 'INVALID_STRUCTURE',
        };
      }
      if (s.tokenTags.some((t) => !TAG_TO_ID.has(t)) || hasIllegalBioesSequence(s.tokenTags)) {
        return {
          valid: false,
          checks: [...checks, { name: 'BIOES 合法转移校验', passed: false, detail: 'illegal BIOES', code: 'INVALID_STRUCTURE' }],
          rejectionReason: '检测到非法 BIOES 标签转移（投毒拦截）',
          rejectionCode: 'INVALID_STRUCTURE',
        };
      }
    }
    checks.push({ name: 'BIOES 合法转移校验', passed: true, detail: `${seqSamples.length} 条全部合法` });

    if (this.requireSignature || signatureEnvelope) {
      if (!this.trustedKeys) {
        return {
          valid: false,
          checks: [...checks, { name: 'Ed25519 发送者验签', passed: false, detail: '未配置受信公钥表', code: 'INVALID_PROVENANCE' }],
          rejectionReason: '未配置 TrustedKeyRegistry',
          rejectionCode: 'INVALID_PROVENANCE',
        };
      }
      const sigRes = verifyKnowledgePacketSignature(packet, signatureEnvelope, this.trustedKeys);
      if (!sigRes.valid) {
        return {
          valid: false,
          checks: [...checks, { name: 'Ed25519 发送者验签', passed: false, detail: sigRes.reason, code: 'INVALID_PROVENANCE' }],
          rejectionReason: `[${sigRes.code}] ${sigRes.reason}`,
          rejectionCode: 'INVALID_PROVENANCE',
        };
      }
      checks.push({ name: 'Ed25519 发送者验签', passed: true, detail: `signer=${packet.sourceExpertId}` });
    }

    return { valid: true, checks, rejectionReason: null, rejectionCode: null };
  }

  private evalReport(
    tagger: AddressSequenceTagger,
    records: readonly AddressDatasetRecord[]
  ): AddressEvalReport | null {
    if (records.length === 0) return null;
    const preds = records.map((r) => tagger.parse(r.example.text, true).tags);
    return evaluateM2ByGroup(records, preds).overall;
  }

  private probeMaxDiff(
    beforeProbs: readonly (readonly (readonly number[])[])[],
    tagger: AddressSequenceTagger,
    probeTexts: readonly string[]
  ): number {
    let maxD = 0;
    for (let i = 0; i < probeTexts.length; i++) {
      const after = tagger.predictTokenProbs(probeTexts[i]).probs;
      const before = beforeProbs[i];
      for (let t = 0; t < before.length; t++) {
        for (let c = 0; c < before[t].length; c++) {
          const d = Math.abs(before[t][c] - after[t][c]);
          if (d > maxD) maxD = d;
        }
      }
    }
    return maxD;
  }

  private bumpVersion(ver: string): string {
    const parts = ver.replace(/^v/, '').split('.');
    if (parts.length === 3 && parts.every((p) => /^\d+$/.test(p))) {
      return `v${parts[0]}.${Number(parts[1]) + 1}.0`;
    }
    return `${ver}+1`;
  }

  public receiveAndLearn(params: {
    student: AddressSequenceTagger;
    packet: KnowledgePacket;
    targetEvalRecords: readonly AddressDatasetRecord[];
    oldEvalRecords?: readonly AddressDatasetRecord[];
    replayExamples?: readonly AddressExample[];
    enableReplay?: boolean;
    replayOversample?: number;
    epochs?: number;
    batchSize?: number;
    learningRate?: number;
    seed?: number;
    signatureEnvelope?: PacketSignatureEnvelope | null;
  }): AddressTransferResult {
    const t0 = performance.now();
    const { student, packet, targetEvalRecords } = params;
    const oldEvalRecords = params.oldEvalRecords ?? [];
    const replayExamples = params.replayExamples ?? [];
    const enableReplay = params.enableReplay ?? true;
    const replayOversample = Math.max(1, params.replayOversample ?? 2);
    const verBefore = this.getVersion(student.expertId);

    const probeTexts = [
      ...oldEvalRecords.slice(0, 3).map((r) => r.example.text),
      ...targetEvalRecords.slice(0, 3).map((r) => r.example.text),
    ];
    const preProbeProbs = probeTexts.map((txt) => student.predictTokenProbs(txt).probs);
    const preTargetRep = this.evalReport(student, targetEvalRecords);
    const preOldRep = this.evalReport(student, oldEvalRecords);
    const preTargetF1 = preTargetRep ? preTargetRep.macroF1 : 1.0;
    const preOldF1 = preOldRep ? preOldRep.macroF1 : 1.0;

    const val = this.validateSequencePacket(student, packet, params.signatureEnvelope);
    if (!val.valid) {
      return {
        packetId: packet.packetId,
        sourceExpertId: packet.sourceExpertId,
        targetExpertId: student.expertId,
        status: 'REJECTED_VALIDATION',
        rejectionCode: val.rejectionCode ?? null,
        validationPassed: false,
        preTargetF1,
        postTargetF1: preTargetF1,
        preOldF1,
        postOldF1: preOldF1,
        oldForgetting: 0,
        probeMaxDiff: this.probeMaxDiff(preProbeProbs, student, probeTexts),
        replayUsed: false,
        replayCount: 0,
        versionBefore: verBefore,
        versionAfter: verBefore,
        reason: val.rejectionReason ?? '校验失败',
        durationMs: performance.now() - t0,
      };
    }

    const staging = student.clone();
    const numClasses = BIOES_TAGS.length;
    const trainTexts: string[] = [];
    const trainSoft: number[][][] = [];

    for (const s of packet.sequenceSamples ?? []) {
      trainTexts.push(s.text);
      if (s.tokenProbs) {
        trainSoft.push(s.tokenProbs.map((row) => Array.from(row)));
      } else {
        trainSoft.push(
          s.tokenTags.map((tag) => {
            const row = new Array<number>(numClasses).fill(0);
            row[TAG_TO_ID.get(tag) ?? 0] = 1;
            return row;
          })
        );
      }
    }

    let replayCount = 0;
    if (enableReplay && replayExamples.length > 0) {
      // Functional Replay (LwF): blend 50% gold one-hot + 50% pre-transfer student probs
      const preReplayTargets: Array<[string, number[][]]> = [];
      for (const ex of replayExamples) {
        const { tokens: toks, probs: preProbs } = student.predictTokenProbs(ex.text);
        const gold = spansToBioes(toks, ex.spans);
        const blended = gold.map((tag, i) => {
          const tid = TAG_TO_ID.get(tag) ?? 0;
          const row = preProbs[i].map((v) => 0.5 * v);
          row[tid] += 0.5;
          return row;
        });
        preReplayTargets.push([ex.text, blended]);
      }
      for (let r = 0; r < replayOversample; r++) {
        for (const [txt, bSoft] of preReplayTargets) {
          trainTexts.push(txt);
          trainSoft.push(bSoft);
          replayCount += 1;
        }
      }
    }

    staging.trainFromSoftSequences(trainTexts, trainSoft, {
      epochs: params.epochs ?? 16,
      batchSize: params.batchSize ?? 48,
      learningRate: params.learningRate ?? 0.008,
      seed: params.seed ?? 202605,
    });

    // WiSE-FT weight-space consolidation on Copy-on-Write replica when Replay + old-task gate active
    const preSnap = student.exportSnapshot();
    const postSnap = staging.exportSnapshot();
    const candidateAlphas = enableReplay && oldEvalRecords.length > 0 ? [1.0, 0.7, 0.55, 0.45, 0.35] : [1.0];

    let chosenAlpha = 1.0;
    let postTargetF1 = preTargetF1;
    let postOldF1 = preOldF1;
    let oldForgetting = 0;
    let collapsedSlots: string[] = [];
    let targetImproved = false;
    let oldProtected = false;
    let slotsHealthy = false;

    for (const alpha of candidateAlphas) {
      if (alpha < 1.0) {
        const wBlend = preSnap.weights.map((l0, li) =>
          l0.map((r0, ri) => r0.map((a, ci) => (1 - alpha) * a + alpha * postSnap.weights[li][ri][ci]))
        );
        const bBlend = preSnap.biases.map((l0, li) =>
          l0.map((a, ci) => (1 - alpha) * a + alpha * postSnap.biases[li][ci])
        );
        staging.restoreSnapshot({
          ...postSnap,
          weights: wBlend,
          biases: bBlend,
        });
      } else {
        staging.restoreSnapshot(postSnap);
      }

      const candTRep = this.evalReport(staging, targetEvalRecords);
      const candORep = this.evalReport(staging, oldEvalRecords);
      const candTF1 = candTRep ? candTRep.macroF1 : 1.0;
      const candOF1 = candORep ? candORep.macroF1 : 1.0;
      const candForg = preOldF1 - candOF1;

      const candCollapsed: string[] = [];
      if (candTRep) {
        const postTMap = new Map(candTRep.perSlot.map((m) => [m.slot, m]));
        for (const coreSl of ['ROAD', 'HOUSE_NO', 'UNIT', 'POSTCODE'] as const) {
          const m = postTMap.get(coreSl);
          if (m && m.support >= 3 && m.f1 < this.minCoreSlotF1) {
            candCollapsed.push(`target.${coreSl}=${(m.f1 * 100).toFixed(1)}%`);
          }
        }
      }
      if (preOldRep && candORep) {
        const postOMap = new Map(candORep.perSlot.map((m) => [m.slot, m]));
        for (const preM of preOldRep.perSlot) {
          const postM = postOMap.get(preM.slot);
          if (postM && preM.support >= 3 && preM.f1 >= 0.6 && preM.f1 - postM.f1 > this.maxSlotDrop) {
            candCollapsed.push(`old.${preM.slot}:${(preM.f1 * 100).toFixed(1)}%->${(postM.f1 * 100).toFixed(1)}%`);
          }
        }
      }

      const candTargetOk =
        candTF1 >= preTargetF1 + this.minTargetGain ||
        (preTargetF1 >= this.minAcceptableTargetF1 && candTF1 >= preTargetF1 - 0.005);
      const candOldOk = oldEvalRecords.length === 0 || candForg <= this.maxOldForgetting;
      const candSlotsOk = candCollapsed.length === 0;

      if (alpha === 1.0 || (candTargetOk && candOldOk && candSlotsOk)) {
        chosenAlpha = alpha;
        postTargetF1 = candTF1;
        postOldF1 = candOF1;
        oldForgetting = candForg;
        collapsedSlots = candCollapsed;
        targetImproved = candTargetOk;
        oldProtected = candOldOk;
        slotsHealthy = candSlotsOk;
      }
      if (candTargetOk && candOldOk && candSlotsOk) break;
    }

    if (targetImproved && oldProtected && slotsHealthy) {
      student.restoreSnapshot(staging.exportSnapshot());
      const nextVer = this.bumpVersion(verBefore);
      this.versions.set(student.expertId, nextVer);
      const seen = this.acceptedIds.get(student.expertId) ?? new Set<string>();
      seen.add(packet.packetId);
      this.acceptedIds.set(student.expertId, seen);
      return {
        packetId: packet.packetId,
        sourceExpertId: packet.sourceExpertId,
        targetExpertId: student.expertId,
        status: 'ACCEPTED',
        rejectionCode: null,
        validationPassed: true,
        preTargetF1,
        postTargetF1,
        preOldF1,
        postOldF1,
        oldForgetting,
        probeMaxDiff: this.probeMaxDiff(preProbeProbs, student, probeTexts),
        replayUsed: enableReplay && replayCount > 0,
        replayCount,
        versionBefore: verBefore,
        versionAfter: nextVer,
        reason: `目标指标达标且旧任务防遗忘通过，副本原子提交(WiSE alpha=${chosenAlpha.toFixed(2)})`,
        durationMs: performance.now() - t0,
      };
    }

    const reasons: string[] = [];
    if (!targetImproved) {
      reasons.push(`目标任务未达标(${(preTargetF1 * 100).toFixed(2)}%->${(postTargetF1 * 100).toFixed(2)}%)`);
    }
    if (!oldProtected) {
      reasons.push(
        `旧任务遗忘超限(${(preOldF1 * 100).toFixed(2)}%->${(postOldF1 * 100).toFixed(2)}%, drop=${(oldForgetting * 100).toFixed(2)}pp)`
      );
    }
    if (!slotsHealthy) {
      reasons.push(`关键槽位退化/截断(${collapsedSlots.join(', ')})`);
    }
    return {
      packetId: packet.packetId,
      sourceExpertId: packet.sourceExpertId,
      targetExpertId: student.expertId,
      status: 'ROLLED_BACK',
      rejectionCode: null,
      validationPassed: true,
      preTargetF1,
      postTargetF1,
      preOldF1,
      postOldF1,
      oldForgetting,
      probeMaxDiff: this.probeMaxDiff(preProbeProbs, student, probeTexts),
      replayUsed: enableReplay && replayCount > 0,
      replayCount,
      versionBefore: verBefore,
      versionAfter: verBefore,
      reason: reasons.join('; '),
      durationMs: performance.now() - t0,
    };
  }
}

export class AddressCotEmaOrchestrator {
  public readonly engine: AddressMultiExpertEngine;
  public readonly gazetteer: AddressGazetteer;
  public readonly cot: AddressCotExecutor;
  public readonly emaAlpha: number;
  public readonly pruneThreshold: number;
  public readonly minCallsBeforePrune: number;
  public readonly edges: Record<string, AddressEdgeState> = {};
  public readonly prunedEdges: string[] = [];
  public stepCounter = 0;

  constructor(params: {
    engine: AddressMultiExpertEngine;
    gazetteer?: AddressGazetteer;
    emaAlpha?: number;
    pruneThreshold?: number;
    minCallsBeforePrune?: number;
    confidenceThreshold?: number;
  }) {
    this.engine = params.engine;
    this.gazetteer = params.gazetteer ?? loadAddressGazetteer();
    this.emaAlpha = params.emaAlpha ?? 0.35;
    this.pruneThreshold = params.pruneThreshold ?? 0.35;
    this.minCallsBeforePrune = params.minCallsBeforePrune ?? 3;
    this.cot = new AddressCotExecutor({
      engine: this.engine,
      gazetteer: this.gazetteer,
      draftStrategy: 'top2_gating',
      confidenceThreshold: params.confidenceThreshold ?? 0.62,
    });

    for (const [eid, exp] of this.engine.experts.entries()) {
      const edgeId = `${eid}->${exp.scriptSpecialty}`;
      this.edges[edgeId] = {
        edgeId,
        expertId: eid,
        script: exp.scriptSpecialty,
        weight: 0.6,
        active: true,
        totalCalls: 0,
        successCount: 0,
        failureCount: 0,
        prunedAtStep: null,
      };
    }
  }

  private deactivateExpertInEngine(expertId: string): void {
    const cal = this.engine.calibration;
    if (cal && cal.expertIds.includes(expertId) && cal.expertIds.length > 1) {
      cal.expertIds = cal.expertIds.filter((e) => e !== expertId);
      for (const lossMap of Object.values(cal.scriptLosses)) {
        delete lossMap[expertId];
      }
      delete cal.fixedWeights[expertId];
      const sw = Object.values(cal.fixedWeights).reduce((a, b) => a + b, 0);
      if (sw > 0) {
        for (const k of Object.keys(cal.fixedWeights)) cal.fixedWeights[k] /= sw;
      }
      this.engine.experts.delete(expertId);
    }
  }

  public parseAndUpdate(rawText: string): AddressCotResult {
    this.stepCounter += 1;
    const res = this.cot.parse(rawText);
    const failedSet = new Set(res.trace.failedExperts);
    const step2Exec = res.trace.steps[1].executorId.split('+');

    for (const eid of step2Exec) {
      const edge = Object.values(this.edges).find((e) => e.expertId === eid && e.active);
      if (!edge) continue;
      edge.totalCalls += 1;
      if (failedSet.has(eid) || !res.hierarchyVerification.valid) {
        edge.failureCount += 1;
        edge.weight = (1 - this.emaAlpha) * edge.weight;
      } else {
        edge.successCount += 1;
        edge.weight = (1 - this.emaAlpha) * edge.weight + this.emaAlpha * 1.0;
      }

      if (edge.totalCalls >= this.minCallsBeforePrune && edge.weight < this.pruneThreshold) {
        edge.active = false;
        edge.prunedAtStep = this.stepCounter;
        this.prunedEdges.push(edge.edgeId);
        this.deactivateExpertInEngine(eid);
      }
    }

    if (res.trace.backtrackCount > 0 && res.trace.steps[2].executorId.startsWith('backtrack->')) {
      const winner = res.trace.steps[2].executorId.slice('backtrack->'.length);
      const winEdge = Object.values(this.edges).find((e) => e.expertId === winner && e.active);
      if (winEdge) {
        winEdge.totalCalls += 1;
        winEdge.successCount += 1;
        winEdge.weight = (1 - this.emaAlpha) * winEdge.weight + this.emaAlpha * 1.0;
      }
    }

    return res;
  }

  public runProbeAndSteadyEval(
    probeRecords: readonly AddressDatasetRecord[],
    steadyRecords: readonly AddressDatasetRecord[]
  ): AddressEmaFeedbackReport {
    const probeRes = probeRecords.map((r) => this.parseAndUpdate(r.example.text));
    const steadyRes = steadyRecords.map((r) => this.parseAndUpdate(r.example.text));
    const pOv = evaluateM2ByGroup(
      probeRecords,
      probeRes.map((x) => x.tags)
    ).overall;
    const sOv = evaluateM2ByGroup(
      steadyRecords,
      steadyRes.map((x) => x.tags)
    ).overall;

    return {
      probeCount: probeRecords.length,
      steadyCount: steadyRecords.length,
      probeBacktrackRate:
        probeRes.filter((x) => x.trace.backtrackCount > 0).length / Math.max(1, probeRes.length),
      steadyBacktrackRate:
        steadyRes.filter((x) => x.trace.backtrackCount > 0).length / Math.max(1, steadyRes.length),
      probeAvgCalls:
        probeRes.reduce((s, x) => s + x.trace.totalExpertCalls, 0) / Math.max(1, probeRes.length),
      steadyAvgCalls:
        steadyRes.reduce((s, x) => s + x.trace.totalExpertCalls, 0) / Math.max(1, steadyRes.length),
      probeMacroF1: pOv.macroF1,
      steadyMacroF1: sOv.macroF1,
      prunedEdges: [...this.prunedEdges],
      edges: { ...this.edges },
    };
  }
}
