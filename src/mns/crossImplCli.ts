import fs from 'node:fs';
import {
  AddressSystemBundle,
  computeBundleChecksum,
  computeGazetteerChecksum,
  restoreAddressBundle,
} from './addressBundle';
import { AddressCotExecutor } from './addressCot';
import {
  AddressCalibrationState,
  AddressInferenceStrategy,
  AddressMultiExpertEngine,
} from './addressEnsemble';
import { loadAddressGazetteer } from './addressGazetteer';
import { AddressSpan, ScriptLabel } from './addressSchema';
import {
  AddressSequenceTagger,
  extractAddressTokenFeatures,
} from './addressTagger';
import { computePacketChecksum } from './crypto';
import {
  PacketSignatureEnvelope,
  TrustedKeyRegistry,
  verifyKnowledgePacketSignature,
} from './ed25519Auth';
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

interface AddressParityInput {
  snapshot: ModelSnapshot;
  texts: string[];
}

interface GazetteerParityInput {
  postcodes: Array<{ postcode: string; countryHint?: string | null }>;
  bilingualRoads: string[];
  hierarchyCases: Array<{
    caseId: string;
    spans: AddressSpan[];
  }>;
}

interface EnsembleParityInput {
  experts: Array<{
    expertId: string;
    scriptSpecialty: ScriptLabel;
    snapshot: ModelSnapshot;
  }>;
  calibration: AddressCalibrationState;
  strategies: AddressInferenceStrategy[];
  texts: string[];
}

interface CotParityInput {
  experts: Array<{
    expertId: string;
    scriptSpecialty: ScriptLabel;
    snapshot: ModelSnapshot;
  }>;
  calibration: AddressCalibrationState;
  texts: string[];
}

interface BundleParityInput {
  bundlePath: string;
  trustedCoordinatorPubHex: string;
  texts: string[];
  signedPacketCheck?: {
    packet: KnowledgePacket;
    envelope: PacketSignatureEnvelope;
    trustedKeys: Record<string, string>;
  };
}

interface CrossImplPayload {
  packetCases?: PacketCaseInput[];
  snapshotParity?: SnapshotParityInput;
  addressParity?: AddressParityInput;
  gazetteerParity?: GazetteerParityInput;
  ensembleParity?: EnsembleParityInput;
  cotParity?: CotParityInput;
  bundleParity?: BundleParityInput;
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

  const packetResults = (payload.packetCases ?? []).map((item) => {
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

  let addressResult: Array<{
    text: string;
    tokens: string[];
    firstTokenFeatures: number[];
    probs: number[][];
    tags: string[];
    spans: Array<{ slot: string; start: number; end: number; text: string }>;
  }> | null = null;

  if (payload.addressParity) {
    const hiddenDim = payload.addressParity.snapshot.weights[0].length;
    const tagger = new AddressSequenceTagger({ hiddenDim, seed: 1 });
    tagger.restoreSnapshot(payload.addressParity.snapshot);
    addressResult = payload.addressParity.texts.map((text) => {
      const { tokens, probs } = tagger.predictTokenProbs(text);
      const parsed = tagger.parse(text, true);
      return {
        text,
        tokens: tokens.map((t) => t.text),
        firstTokenFeatures: tokens.length > 0 ? extractAddressTokenFeatures(tokens, 0) : [],
        probs,
        tags: parsed.tags,
        spans: parsed.spans.map((sp) => ({
          slot: sp.slot,
          start: sp.start,
          end: sp.end,
          text: sp.text,
        })),
      };
    });
  }

  let gazetteerResult: {
    version: string;
    summary: ReturnType<ReturnType<typeof loadAddressGazetteer>['summary']>;
    postcodeResults: boolean[];
    bilingualResults: Array<string | null>;
    hierarchyResults: Array<{
      caseId: string;
      valid: boolean;
      conflictCount: number;
      inferredMissing: Record<string, string>;
      normalizedSlots: Record<string, string>;
    }>;
  } | null = null;

  if (payload.gazetteerParity) {
    const gaz = loadAddressGazetteer();
    gazetteerResult = {
      version: gaz.version,
      summary: gaz.summary(),
      postcodeResults: payload.gazetteerParity.postcodes.map((p) =>
        gaz.validatePostcode(p.postcode, p.countryHint)
      ),
      bilingualResults: payload.gazetteerParity.bilingualRoads.map((r) =>
        gaz.lookupBilingualRoad(r)
      ),
      hierarchyResults: payload.gazetteerParity.hierarchyCases.map((hc) => {
        const res = gaz.verifyAdminHierarchy(hc.spans);
        return {
          caseId: hc.caseId,
          valid: res.valid,
          conflictCount: res.conflicts.length,
          inferredMissing: res.inferredMissing as Record<string, string>,
          normalizedSlots: res.normalizedSlots as Record<string, string>,
        };
      }),
    };
  }

  let ensembleResult: Record<
    string,
    Array<{
      text: string;
      selectedExperts: string[];
      expertCalls: number;
      tags: string[];
      spans: Array<{ slot: string; start: number; end: number; text: string }>;
    }>
  > | null = null;

  if (payload.ensembleParity) {
    const taggers = payload.ensembleParity.experts.map((e) => {
      const hiddenDim = e.snapshot.weights[0].length;
      const t = new AddressSequenceTagger({
        expertId: e.expertId,
        scriptSpecialty: e.scriptSpecialty,
        hiddenDim,
        seed: 1,
      });
      t.restoreSnapshot(e.snapshot);
      return t;
    });
    const engine = new AddressMultiExpertEngine({
      experts: taggers,
      sparseTop1Threshold: payload.ensembleParity.calibration.sparseTop1Threshold,
    });
    engine.loadCalibration(payload.ensembleParity.calibration);
    ensembleResult = {};
    for (const strat of payload.ensembleParity.strategies) {
      ensembleResult[strat] = payload.ensembleParity.texts.map((text) => {
        const res = engine.predict(text, strat, true);
        return {
          text,
          selectedExperts: res.selectedExperts,
          expertCalls: res.expertCalls,
          tags: res.tags,
          spans: res.spans.map((sp) => ({
            slot: sp.slot,
            start: sp.start,
            end: sp.end,
            text: sp.text,
          })),
        };
      });
    }
  }

  let cotResult: Array<{
    rawText: string;
    normalizedText: string;
    tags: string[];
    spans: Array<{ slot: string; start: number; end: number; text: string }>;
    standardizedFields: Record<string, string>;
    inferredFields: Record<string, string>;
    bilingualRoadAlt: string | null;
    hierarchyValid: boolean;
    adcode: string | null;
    adcodeLevel: string | null;
    disambiguationSource: string | null;
    adcodeCandidates: string[];
    stepIds: string[];
    backtrackCount: number;
  }> | null = null;

  if (payload.cotParity) {
    const taggers = payload.cotParity.experts.map((e) => {
      const hiddenDim = e.snapshot.weights[0].length;
      const t = new AddressSequenceTagger({
        expertId: e.expertId,
        scriptSpecialty: e.scriptSpecialty,
        hiddenDim,
        seed: 1,
      });
      t.restoreSnapshot(e.snapshot);
      return t;
    });
    const engine = new AddressMultiExpertEngine({
      experts: taggers,
      sparseTop1Threshold: payload.cotParity.calibration.sparseTop1Threshold,
    });
    engine.loadCalibration(payload.cotParity.calibration);
    const cot = new AddressCotExecutor({ engine });
    cotResult = payload.cotParity.texts.map((text) => {
      const res = cot.parse(text);
      return {
        rawText: res.rawText,
        normalizedText: res.normalizedText,
        tags: res.tags,
        spans: res.spans.map((sp) => ({
          slot: sp.slot,
          start: sp.start,
          end: sp.end,
          text: sp.text,
        })),
        standardizedFields: res.standardizedFields,
        inferredFields: res.inferredFields,
        bilingualRoadAlt: res.bilingualRoadAlt,
        hierarchyValid: res.hierarchyVerification.valid,
        adcode: res.hierarchyVerification.adcode,
        adcodeLevel: res.hierarchyVerification.adcodeLevel,
        disambiguationSource: res.hierarchyVerification.disambiguationSource,
        adcodeCandidates: res.hierarchyVerification.adcodeCandidates,
        stepIds: res.trace.steps.map((s) => s.stepId),
        backtrackCount: res.trace.backtrackCount,
      };
    });
  }

  let bundleResult: {
    bundleVersion: string;
    bundleChecksum: string;
    gazetteerChecksum: string;
    signatureVerified: boolean;
    restoreMs: number;
    packetSigValid: boolean | null;
    packetTamperSigValid: boolean | null;
    predictions: Array<{
      rawText: string;
      tags: string[];
      spans: Array<{ slot: string; start: number; end: number; text: string }>;
      standardizedFields: Record<string, string>;
      inferredFields: Record<string, string>;
      bilingualRoadAlt: string | null;
      adcode: string | null;
      adcodeLevel: string | null;
      disambiguationSource: string | null;
      adcodeCandidates: string[];
    }>;
  } | null = null;

  if (payload.bundleParity) {
    const rawBundle = JSON.parse(
      fs.readFileSync(payload.bundleParity.bundlePath, 'utf-8')
    ) as AddressSystemBundle;
    const restored = restoreAddressBundle(rawBundle, {
      requireSignature: true,
      trustedCoordinatorPubHex: payload.bundleParity.trustedCoordinatorPubHex,
    });
    let packetSigValid: boolean | null = null;
    let packetTamperSigValid: boolean | null = null;
    if (payload.bundleParity.signedPacketCheck) {
      const spc = payload.bundleParity.signedPacketCheck;
      const reg = new TrustedKeyRegistry(spc.trustedKeys);
      packetSigValid = verifyKnowledgePacketSignature(spc.packet, spc.envelope, reg).valid;
      const forgedEnv: PacketSignatureEnvelope = {
        ...spc.envelope,
        signatureHex:
          (spc.envelope.signatureHex[0] === '0' ? '1' : '0') + spc.envelope.signatureHex.slice(1),
      };
      packetTamperSigValid = verifyKnowledgePacketSignature(spc.packet, forgedEnv, reg).valid;
    }
    bundleResult = {
      bundleVersion: restored.bundleVersion,
      bundleChecksum: computeBundleChecksum(rawBundle),
      gazetteerChecksum: computeGazetteerChecksum(),
      signatureVerified: restored.signatureVerified,
      restoreMs: restored.restoreMs,
      packetSigValid,
      packetTamperSigValid,
      predictions: payload.bundleParity.texts.map((text) => {
        const res = restored.cot.parse(text);
        return {
          rawText: res.rawText,
          tags: res.tags,
          spans: res.spans.map((sp) => ({
            slot: sp.slot,
            start: sp.start,
            end: sp.end,
            text: sp.text,
          })),
          standardizedFields: res.standardizedFields,
          inferredFields: res.inferredFields,
          bilingualRoadAlt: res.bilingualRoadAlt,
          adcode: res.hierarchyVerification.adcode,
          adcodeLevel: res.hierarchyVerification.adcodeLevel,
          disambiguationSource: res.hierarchyVerification.disambiguationSource,
          adcodeCandidates: res.hierarchyVerification.adcodeCandidates,
        };
      }),
    };
  }

  process.stdout.write(
    JSON.stringify({
      packetResults,
      snapshotResult,
      addressResult,
      gazetteerResult,
      ensembleResult,
      cotResult,
      bundleResult,
    })
  );
}

main();
