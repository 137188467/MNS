import { AddressCotExecutor } from './addressCot';
import { AddressCalibrationState, AddressMultiExpertEngine } from './addressEnsemble';
import { AddressGazetteer, loadAddressGazetteer } from './addressGazetteer';
import { AddressCotEmaOrchestrator, AddressEdgeState } from './addressLifecycle';
import { ScriptLabel } from './addressSchema';
import { AddressSequenceTagger } from './addressTagger';
import { sha256Hex } from './crypto';
import {
  Ed25519KeyPair,
  TrustedKeyRegistry,
  signRawMessage,
  verifyRawMessage,
} from './ed25519Auth';
import { ModelSnapshot } from './types';

export const BUNDLE_SCHEMA_VERSION = 'mns.address_bundle.v2';

export interface SerializedExpertEntry {
  expertId: string;
  scriptSpecialty: ScriptLabel;
  modelVersion: string;
  hiddenDim: number;
  snapshot: ModelSnapshot;
}

export interface AddressSystemBundle {
  schemaVersion: string;
  bundleVersion: string;
  createdAt: string;
  contractId: string;
  gazetteerVersion: string;
  gazetteerChecksum: string;
  experts: SerializedExpertEntry[];
  calibration: AddressCalibrationState;
  emaEdges: Record<string, AddressEdgeState>;
  trustedPublicKeys: Record<string, string>;
  bundleChecksum: string;
  bundleSignature: string | null;
  signerExpertId: string | null;
  signerPublicKey: string | null;
}

export interface RestoredAddressRuntime {
  bundleVersion: string;
  bundleChecksum: string;
  signatureVerified: boolean;
  restoreMs: number;
  engine: AddressMultiExpertEngine;
  cot: AddressCotExecutor;
  orchestrator: AddressCotEmaOrchestrator;
  registry: TrustedKeyRegistry;
  rawBundle: AddressSystemBundle;
}

function fmt8(v: number): string {
  const s = Number(v).toFixed(8);
  return s === '-0.00000000' ? '0.00000000' : s;
}

function canonicalJsonSortKeys(value: unknown): string {
  if (value === null || typeof value !== 'object') return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map((x) => canonicalJsonSortKeys(x)).join(',')}]`;
  const obj = value as Record<string, unknown>;
  const keys = Object.keys(obj).sort();
  return `{${keys.map((k) => `${JSON.stringify(k)}:${canonicalJsonSortKeys(obj[k])}`).join(',')}}`;
}

export function computeGazetteerChecksum(gaz?: AddressGazetteer): string {
  const g = gaz ?? loadAddressGazetteer();
  return sha256Hex(canonicalJsonSortKeys(g.raw));
}

export function computeSnapshotWeightDigest(snapshot: ModelSnapshot): string {
  const parts: string[] = [];
  for (const layer of snapshot.weights) {
    for (const row of layer) {
      parts.push(row.map((v) => fmt8(v)).join(','));
    }
  }
  for (const bl of snapshot.biases) {
    parts.push(bl.map((v) => fmt8(v)).join(','));
  }
  return sha256Hex(parts.join('|'));
}

export function computeBundleChecksum(bundle: AddressSystemBundle): string {
  const expertDigests = bundle.experts.map((exp) => ({
    expertId: exp.expertId,
    scriptSpecialty: exp.scriptSpecialty,
    modelVersion: exp.modelVersion,
    hiddenDim: exp.hiddenDim,
    weightDigest: computeSnapshotWeightDigest(exp.snapshot),
  }));
  const sortedKeys: Record<string, string> = {};
  for (const k of Object.keys(bundle.trustedPublicKeys ?? {}).sort()) {
    sortedKeys[k] = bundle.trustedPublicKeys[k];
  }
  const canonicalObj = {
    schemaVersion: bundle.schemaVersion,
    bundleVersion: bundle.bundleVersion,
    contractId: bundle.contractId,
    gazetteerVersion: bundle.gazetteerVersion,
    gazetteerChecksum: bundle.gazetteerChecksum,
    experts: expertDigests,
    calibration: {
      contractId: bundle.calibration.contractId,
      expertIds: bundle.calibration.expertIds,
      gatingTemperature: fmt8(bundle.calibration.gatingTemperature),
      tokenAlpha: fmt8(bundle.calibration.tokenAlpha),
      sparseTop1Threshold: fmt8(bundle.calibration.sparseTop1Threshold),
      calibrationSize: bundle.calibration.calibrationSize,
    },
    trustedPublicKeys: sortedKeys,
  };
  return sha256Hex(JSON.stringify(canonicalObj));
}

export function buildAddressBundle(params: {
  engine: AddressMultiExpertEngine;
  orchestrator?: AddressCotEmaOrchestrator;
  gazetteer?: AddressGazetteer;
  registry?: TrustedKeyRegistry;
  bundleVersion?: string;
  coordinatorKeyPair?: Ed25519KeyPair;
}): AddressSystemBundle {
  const { engine } = params;
  if (!engine.calibration) {
    throw new Error('AddressMultiExpertEngine 必须先完成 calibrate() 才能导出持久化包。');
  }
  const gaz = params.gazetteer ?? loadAddressGazetteer();
  const bundleVersion = params.bundleVersion ?? 'v1.0.0';
  const createdAt = new Date().toISOString();

  const experts: SerializedExpertEntry[] = [];
  for (const [eid, exp] of engine.experts.entries()) {
    const snap = exp.exportSnapshot();
    experts.push({
      expertId: eid,
      scriptSpecialty: exp.scriptSpecialty,
      modelVersion: snap.modelVersion,
      hiddenDim: exp.getLayerSizes()[1],
      snapshot: snap,
    });
  }

  const emaEdges: Record<string, AddressEdgeState> = {};
  if (params.orchestrator) {
    for (const [edgeId, st] of Object.entries(params.orchestrator.edges)) {
      emaEdges[edgeId] = { ...st };
    }
  } else {
    for (const [eid, exp] of engine.experts.entries()) {
      const edgeId = `${eid}->${exp.scriptSpecialty}`;
      emaEdges[edgeId] = {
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

  const trustedPublicKeys = params.registry ? params.registry.exportDict() : {};
  if (params.coordinatorKeyPair && !trustedPublicKeys[params.coordinatorKeyPair.expertId]) {
    trustedPublicKeys[params.coordinatorKeyPair.expertId] = params.coordinatorKeyPair.publicKeyHex;
  }

  const bundle: AddressSystemBundle = {
    schemaVersion: BUNDLE_SCHEMA_VERSION,
    bundleVersion,
    createdAt,
    contractId: engine.contract.contractId,
    gazetteerVersion: gaz.version,
    gazetteerChecksum: computeGazetteerChecksum(gaz),
    experts,
    calibration: {
      ...engine.calibration,
      expertIds: [...engine.calibration.expertIds],
      expertSpecialties: { ...engine.calibration.expertSpecialties },
      fixedWeights: { ...engine.calibration.fixedWeights },
      scriptLosses: Object.fromEntries(
        Object.entries(engine.calibration.scriptLosses).map(([k, v]) => [k, { ...v }])
      ),
    },
    emaEdges,
    trustedPublicKeys,
    bundleChecksum: '',
    bundleSignature: null,
    signerExpertId: params.coordinatorKeyPair ? params.coordinatorKeyPair.expertId : null,
    signerPublicKey: params.coordinatorKeyPair ? params.coordinatorKeyPair.publicKeyHex : null,
  };
  bundle.bundleChecksum = computeBundleChecksum(bundle);
  if (params.coordinatorKeyPair) {
    const sigMsg = `mns.bundle.ed25519.v1|${bundleVersion}|${bundle.bundleChecksum}`;
    bundle.bundleSignature = signRawMessage(params.coordinatorKeyPair, sigMsg);
  }
  return bundle;
}

export function restoreAddressBundle(
  bundle: AddressSystemBundle,
  options?: {
    gazetteer?: AddressGazetteer;
    requireSignature?: boolean;
    trustedCoordinatorPubHex?: string;
  }
): RestoredAddressRuntime {
  const t0 = performance.now();
  if (bundle.schemaVersion !== BUNDLE_SCHEMA_VERSION) {
    throw new Error(`不支持的 bundle schemaVersion: ${bundle.schemaVersion}`);
  }
  const expectedCs = computeBundleChecksum(bundle);
  if (expectedCs !== bundle.bundleChecksum) {
    throw new Error('Bundle SHA-256 校验和不匹配（持久化快照已被篡改或损坏）');
  }

  let signatureVerified = false;
  const signerPub = options?.trustedCoordinatorPubHex ?? bundle.signerPublicKey;
  if (bundle.bundleSignature && signerPub) {
    const sigMsg = `mns.bundle.ed25519.v1|${bundle.bundleVersion}|${expectedCs}`;
    signatureVerified = verifyRawMessage(signerPub, sigMsg, bundle.bundleSignature);
    if (!signatureVerified) {
      throw new Error('Bundle Ed25519 数字签名验签失败！');
    }
  } else if (options?.requireSignature) {
    throw new Error('Bundle 缺少必需的 Ed25519 数字签名！');
  }

  const gaz = options?.gazetteer ?? loadAddressGazetteer();
  const experts = bundle.experts.map((expD) => {
    const tagger = new AddressSequenceTagger({
      expertId: expD.expertId,
      scriptSpecialty: expD.scriptSpecialty,
      hiddenDim: expD.hiddenDim,
      seed: 1,
    });
    tagger.restoreSnapshot(expD.snapshot);
    return tagger;
  });

  const engine = new AddressMultiExpertEngine({
    experts,
    sparseTop1Threshold: bundle.calibration.sparseTop1Threshold ?? 0.85,
  });
  engine.loadCalibration(bundle.calibration);

  const orchestrator = new AddressCotEmaOrchestrator({ engine, gazetteer: gaz });
  if (bundle.emaEdges) {
    for (const k of Object.keys(orchestrator.edges)) delete orchestrator.edges[k];
    orchestrator.prunedEdges.length = 0;
    for (const [edgeId, ed] of Object.entries(bundle.emaEdges)) {
      orchestrator.edges[edgeId] = { ...ed };
      if (!ed.active) orchestrator.prunedEdges.push(edgeId);
    }
  }

  const registry = new TrustedKeyRegistry(bundle.trustedPublicKeys ?? {});
  return {
    bundleVersion: bundle.bundleVersion,
    bundleChecksum: expectedCs,
    signatureVerified,
    restoreMs: performance.now() - t0,
    engine,
    cot: orchestrator.cot,
    orchestrator,
    registry,
    rawBundle: bundle,
  };
}
