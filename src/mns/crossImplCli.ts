import fs from 'node:fs';
import { computePacketChecksum } from './crypto';
import { ExpertNetwork } from './expert';
import { KnowledgePacket, ModelSnapshot, Sample, TaskId } from './types';

interface PacketCaseInput {
  caseId: string;
  targetExpertId: string;
  expectedTask?: TaskId;
  preAcceptedPacketIds?: string[];
  packet: KnowledgePacket;
}

interface SnapshotParityInput {
  snapshot: ModelSnapshot;
  samples: Sample[];
}

interface CrossImplPayload {
  packetCases: PacketCaseInput[];
  snapshotParity?: SnapshotParityInput;
}

function main(): void {
  const inputPath = process.argv[2];
  const raw = inputPath ? fs.readFileSync(inputPath, 'utf-8') : fs.readFileSync(0, 'utf-8');
  // Revive string sentinels "__NaN__" / "__Infinity__" used to serialize non-finite floats across JSON
  const payload: CrossImplPayload = JSON.parse(raw, (_k, v) => {
    if (v === '__NaN__') return Number.NaN;
    if (v === '__Infinity__') return Number.POSITIVE_INFINITY;
    return v;
  });

  const packetResults = payload.packetCases.map((item) => {
    const expert = new ExpertNetwork({
      expertId: item.targetExpertId,
      role: 'student_relay',
      primaryTask: item.expectedTask ?? 'multiply',
      oldTask: null,
      layerSizes: [2, 32, 32, 1],
      seed: 42,
    });
    if (item.preAcceptedPacketIds && item.preAcceptedPacketIds.length > 0) {
      // Simulate previously committed packet IDs via internal accepted list for duplicate-ID parity check
      (expert as unknown as { acceptedPacketIds: string[] }).acceptedPacketIds.push(
        ...item.preAcceptedPacketIds
      );
    }

    const canHash =
      Array.isArray(item.packet.samples) &&
      item.packet.samples.every(
        (s) =>
          Array.isArray(s.x) &&
          s.x.length === 2 &&
          Number.isFinite(s.x[0]) &&
          Number.isFinite(s.x[1]) &&
          Number.isFinite(s.y)
      );

    const recomputedChecksum = canHash
      ? computePacketChecksum({
          packetId: item.packet.packetId,
          sourceExpertId: item.packet.sourceExpertId,
          targetExpertId: item.packet.targetExpertId,
          modelVersion: item.packet.modelVersion,
          parentKnowledgeId: item.packet.parentKnowledgeId,
          knowledgeType: item.packet.knowledgeType,
          taskLabel: item.packet.taskLabel,
          createdAt: item.packet.createdAt,
          hopCount: item.packet.hopCount,
          maxHops: item.packet.maxHops,
          visitedExperts: item.packet.visitedExperts,
          samples: item.packet.samples,
          reasoningTraces: item.packet.reasoningTraces,
        })
      : '';

    const val = expert.validateKnowledgePacket(item.packet, item.expectedTask);
    return {
      caseId: item.caseId,
      recomputedChecksum,
      valid: val.valid,
      rejectionCode: val.rejectionCode ?? null,
    };
  });

  let snapshotResult: { predictions: number[]; mse: number } | null = null;
  if (payload.snapshotParity) {
    const expert = new ExpertNetwork({
      expertId: 'parity_eval_expert',
      role: 'teacher',
      primaryTask: 'multiply',
      oldTask: null,
      layerSizes: [2, 32, 32, 1],
      seed: 1,
    });
    expert.restoreSnapshot(payload.snapshotParity.snapshot);
    const predictions = payload.snapshotParity.samples.map((s) => expert.predict(s.x));
    const mse = expert.evaluateMse(payload.snapshotParity.samples);
    snapshotResult = { predictions, mse };
  }

  process.stdout.write(
    JSON.stringify({
      packetResults,
      snapshotResult,
    })
  );
}

main();
