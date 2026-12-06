import { computePacketChecksum, freezeKnowledgePacket } from './crypto';
import { evaluateOldTask } from './datasets';
import { ExpertNetwork } from './expert';
import { MultiExpertInferenceEngine, countCoordinateOverlap } from './inference';
import { createSeededRng } from './mlp';
import { CentralOrchestrator } from './orchestrator';
import {
  CotAblationReport,
  CotDistillationMethodResult,
  CotDistillationReport,
  CotEdgeFeedbackReport,
  CotMethodResult,
  InferenceStrategy,
  KnowledgePacket,
  ReasoningStep,
  ReasoningTrace,
  Sample,
  StepContract,
  TaskId,
  TransferOutcome,
  VectorSample,
} from './types';

export type StepPredictor =
  | ExpertNetwork
  | MultiExpertInferenceEngine
  | ((vec: number[]) => number);

export interface StepCandidate {
  candidateId: string;
  predictor: StepPredictor;
  inferenceStrategy?: InferenceStrategy;
}

export interface ChainStepNode {
  contract: StepContract;
  candidates: StepCandidate[];
}

function invokeCandidate(
  cand: StepCandidate,
  vec: number[]
): { value: number; expertId: string; calls: number } {
  if (cand.predictor instanceof ExpertNetwork) {
    return {
      value: cand.predictor.predict(vec),
      expertId: cand.predictor.expertId,
      calls: 1,
    };
  }
  if (cand.predictor instanceof MultiExpertInferenceEngine) {
    if (vec.length !== 2) {
      throw new Error('MultiExpertInferenceEngine expects 2D input.');
    }
    const pred = cand.predictor.predict(
      [vec[0], vec[1]],
      cand.inferenceStrategy ?? 'top1_gating'
    );
    const eid =
      pred.selectedExperts.length === 1
        ? pred.selectedExperts[0]
        : pred.selectedExperts.join('+');
    return {
      value: pred.yPred,
      expertId: `${cand.candidateId}[${eid}]`,
      calls: pred.expertCalls,
    };
  }
  return {
    value: cand.predictor(vec),
    expertId: cand.candidateId,
    calls: 1,
  };
}

export class ChainExecutor {
  public readonly chainId: string;
  public readonly steps: ChainStepNode[];
  private readonly isCandidateActive?: (candidateId: string, stepId: string) => boolean;

  constructor(
    chainId: string,
    steps: ChainStepNode[],
    options: { isCandidateActive?: (candidateId: string, stepId: string) => boolean } = {}
  ) {
    if (steps.length === 0) {
      throw new Error('ChainExecutor requires at least one step.');
    }
    this.chainId = chainId;
    this.steps = [...steps];
    this.isCandidateActive = options.isCandidateActive;
  }

  private validateValue(
    value: number,
    contract: StepContract
  ): { ok: boolean; reason: string | null } {
    if (!Number.isFinite(value)) {
      return { ok: false, reason: `非有限数值 (${value})` };
    }
    const [lo, hi] = contract.valueRange;
    if (value < lo || value > hi) {
      return { ok: false, reason: `越界 ${value.toFixed(4)} ∉ [${lo.toFixed(2)}, ${hi.toFixed(2)}]` };
    }
    return { ok: true, reason: null };
  }

  public run(initialInputs: Record<string, number>): ReasoningTrace {
    const tChainStart = performance.now();
    const scratchpad: Record<string, number> = { ...initialInputs };
    const stepRecords: ReasoningStep[] = [];
    let totalCalls = 0;
    let backtrackCount = 0;
    let allVerified = true;

    for (let idx = 0; idx < this.steps.length; idx++) {
      const tStepStart = performance.now();
      const node = this.steps[idx];
      const { contract } = node;
      const inputValues = contract.inputKeys.map((k) => scratchpad[k]);

      let chosenRaw = Number.NaN;
      let chosenFinal = Number.NaN;
      let chosenExpertId = node.candidates[0].candidateId;
      let stepCalls = 0;
      let verified = false;
      let backtracked = false;
      let fallbackReason: string | null = null;
      const failedCandidates: string[] = [];

      const filtered = this.isCandidateActive
        ? node.candidates.filter((c) => this.isCandidateActive!(c.candidateId, contract.stepId))
        : node.candidates;
      const activeCandidates = filtered.length > 0 ? filtered : node.candidates;

      for (let cIdx = 0; cIdx < activeCandidates.length; cIdx++) {
        const cand = activeCandidates[cIdx];
        const invoked = invokeCandidate(cand, inputValues);
        stepCalls += invoked.calls;
        const finalVal = contract.combineWithKey
          ? scratchpad[contract.combineWithKey] + invoked.value
          : invoked.value;

        const check = this.validateValue(finalVal, contract);
        if (check.ok) {
          chosenRaw = invoked.value;
          chosenFinal = finalVal;
          chosenExpertId = invoked.expertId;
          verified = true;
          if (cIdx > 0) {
            backtracked = true;
            backtrackCount += 1;
          }
          break;
        }

        failedCandidates.push(cand.candidateId);
        if (fallbackReason === null) {
          fallbackReason = `${invoked.expertId}: ${check.reason}`;
        }
        chosenRaw = invoked.value;
        chosenFinal = finalVal;
        chosenExpertId = invoked.expertId;
      }

      if (!verified) {
        allVerified = false;
        const [lo, hi] = contract.valueRange;
        chosenFinal = Number.isFinite(chosenFinal)
          ? Math.max(lo, Math.min(hi, chosenFinal))
          : 0;
      }

      scratchpad[contract.outputKey] = chosenFinal;
      totalCalls += stepCalls;
      const stepLatencyUs = (performance.now() - tStepStart) * 1000;

      stepRecords.push({
        stepIndex: idx + 1,
        stepId: contract.stepId,
        description: contract.description,
        inputKeys: [...contract.inputKeys],
        inputValues,
        outputKey: contract.outputKey,
        rawOutput: chosenRaw,
        finalValue: chosenFinal,
        expertId: chosenExpertId,
        expertCalls: stepCalls,
        verified,
        backtracked,
        fallbackReason,
        latencyUs: Number(stepLatencyUs.toFixed(2)),
        failedCandidates,
      });
    }

    const finalKey = this.steps[this.steps.length - 1].contract.outputKey;
    const totalLatencyUs = (performance.now() - tChainStart) * 1000;

    return {
      chainId: this.chainId,
      initialInputs: { ...initialInputs },
      steps: stepRecords,
      scratchpad,
      finalOutput: scratchpad[finalKey],
      totalExpertCalls: totalCalls,
      backtrackCount,
      allStepsVerified: allVerified,
      totalLatencyUs: Number(totalLatencyUs.toFixed(2)),
    };
  }

  public runBatch(inputsList: Array<Record<string, number>>): ReasoningTrace[] {
    return inputsList.map((inp) => this.run(inp));
  }
}

// ---------------------------------------------------------------------------
// Phase 2 Structured CoT Benchmarks (TypeScript Mirror)
// ---------------------------------------------------------------------------

function evalWaveConcept(x1: number, x2: number): number {
  return 0.8 * Math.sin(Math.PI * x1) * Math.cos(0.5 * Math.PI * x2);
}

function evalQuadConcept(x1: number, x2: number): number {
  return 0.7 * x1 * x1 - 0.5 * x2 * x2 + 0.3 * x1 * x2;
}

function evalHierarchicalTarget(s1: number, s2: number): number {
  return 0.8 * s1 * s2 + 0.35 * Math.sin(Math.PI * (s1 - s2));
}

function sample2dPoints(count: number, seed: number): Array<[number, number]> {
  const rng = createSeededRng(seed);
  const pts: Array<[number, number]> = [];
  for (let i = 0; i < count; i++) {
    pts.push([-1 + rng() * 2, -1 + rng() * 2]);
  }
  return pts;
}

function evaluateDirectModel(
  method: string,
  model: ExpertNetwork,
  holdout: Sample[],
  directRefMse?: number
): CotMethodResult {
  const t0 = performance.now();
  let sqErr = 0;
  let absErr = 0;
  for (const s of holdout) {
    const diff = model.predict(s.x) - s.y;
    sqErr += diff * diff;
    absErr += Math.abs(diff);
  }
  const elapsedMs = performance.now() - t0;
  const n = holdout.length;
  const mse = sqErr / n;
  const ref = directRefMse ?? mse;
  const gain = ref > 0 ? ((ref - mse) / ref) * 100 : 0;

  return {
    method,
    holdoutMse: mse,
    rmse: Math.sqrt(mse),
    mae: absErr / n,
    gainVsDirectPct: gain,
    avgExpertCalls: 1,
    avgSteps: 1,
    backtrackRatePct: 0,
    latencyMs: Number(elapsedMs.toFixed(3)),
    usPerSample: Number(((elapsedMs * 1000) / n).toFixed(2)),
    parameterCount: model.getParameterCount(),
  };
}

function evaluateChain(
  method: string,
  executor: ChainExecutor,
  holdout: Sample[],
  directRefMse: number,
  parameterCount: number,
  captureTraces = 0
): { result: CotMethodResult; traces: ReasoningTrace[] } {
  const t0 = performance.now();
  let sqErr = 0;
  let absErr = 0;
  let totalCalls = 0;
  let totalSteps = 0;
  let backtrackedSamples = 0;
  const traces: ReasoningTrace[] = [];

  for (let i = 0; i < holdout.length; i++) {
    const s = holdout[i];
    const trace = executor.run({ x1: s.x[0], x2: s.x[1] });
    const diff = trace.finalOutput - s.y;
    sqErr += diff * diff;
    absErr += Math.abs(diff);
    totalCalls += trace.totalExpertCalls;
    totalSteps += trace.steps.length;
    if (trace.backtrackCount > 0) backtrackedSamples += 1;
    if (i < captureTraces) traces.push(trace);
  }

  const elapsedMs = performance.now() - t0;
  const n = holdout.length;
  const mse = sqErr / n;
  const gain = directRefMse > 0 ? ((directRefMse - mse) / directRefMse) * 100 : 0;

  return {
    result: {
      method,
      holdoutMse: mse,
      rmse: Math.sqrt(mse),
      mae: absErr / n,
      gainVsDirectPct: gain,
      avgExpertCalls: totalCalls / n,
      avgSteps: totalSteps / n,
      backtrackRatePct: (backtrackedSamples / n) * 100,
      latencyMs: Number(elapsedMs.toFixed(3)),
      usPerSample: Number(((elapsedMs * 1000) / n).toFixed(2)),
      parameterCount,
    },
    traces,
  };
}

export function runHierarchicalCotAblation(
  options: {
    seed?: number;
    e2eTrainCount?: number;
    holdoutCount?: number;
    specialistTrainCount?: number;
    epochs?: number;
  } = {}
): CotAblationReport {
  const seed = options.seed ?? 202603;
  const e2eTrainCount = options.e2eTrainCount ?? 200;
  const holdoutCount = options.holdoutCount ?? 600;
  const specialistTrainCount = options.specialistTrainCount ?? 700;
  const epochs = options.epochs ?? 75;

  const e2ePts = sample2dPoints(e2eTrainCount, seed + 2001);
  const holdoutPts = sample2dPoints(holdoutCount, seed + 2002);
  const specWavePts = sample2dPoints(specialistTrainCount, seed + 2003);
  const specQuadPts = sample2dPoints(specialistTrainCount, seed + 2004);

  const e2eSamples: Sample[] = [];
  const synthGtSamples: Sample[] = [];
  for (const [x1, x2] of e2ePts) {
    const s1 = evalWaveConcept(x1, x2);
    const s2 = evalQuadConcept(x1, x2);
    const y = evalHierarchicalTarget(s1, s2);
    e2eSamples.push({ x: [x1, x2], y });
    synthGtSamples.push({ x: [s1, s2], y });
  }

  const holdoutSamples: Sample[] = holdoutPts.map(([x1, x2]) => {
    const s1 = evalWaveConcept(x1, x2);
    const s2 = evalQuadConcept(x1, x2);
    return { x: [x1, x2], y: evalHierarchicalTarget(s1, s2) };
  });

  if (countCoordinateOverlap(e2eSamples, holdoutSamples) !== 0) {
    throw new Error('Train/Holdout coordinate overlap detected in hierarchical CoT benchmark.');
  }

  const directMlp = new ExpertNetwork({
    expertId: 'direct_mlp',
    role: 'teacher',
    primaryTask: 'sin_cos_wave',
    oldTask: null,
    layerSizes: [2, 32, 32, 1],
    seed: seed + 10,
  });
  directMlp.trainLocal(e2eSamples, epochs, 0.015, seed + 11, undefined, 'cosine');

  const directDeep = new ExpertNetwork({
    expertId: 'direct_deep_mlp',
    role: 'teacher',
    primaryTask: 'sin_cos_wave',
    oldTask: null,
    layerSizes: [2, 48, 48, 32, 1],
    seed: seed + 20,
  });
  directDeep.trainLocal(e2eSamples, epochs, 0.012, seed + 21, undefined, 'cosine');

  const eWave = new ExpertNetwork({
    expertId: 'expert_wave_step1',
    role: 'teacher',
    primaryTask: 'sin_cos_wave',
    oldTask: null,
    layerSizes: [2, 32, 32, 1],
    seed: seed + 30,
  });
  eWave.trainLocal(
    specWavePts.map((pt) => ({ x: pt, y: evalWaveConcept(pt[0], pt[1]) })),
    epochs,
    0.015,
    seed + 31,
    undefined,
    'cosine'
  );

  const eQuad = new ExpertNetwork({
    expertId: 'expert_quad_step2',
    role: 'student_relay',
    primaryTask: 'quadratic_mix',
    oldTask: null,
    layerSizes: [2, 32, 32, 1],
    seed: seed + 40,
  });
  eQuad.trainLocal(
    specQuadPts.map((pt) => ({ x: pt, y: evalQuadConcept(pt[0], pt[1]) })),
    epochs,
    0.015,
    seed + 41,
    undefined,
    'cosine'
  );

  const eSynthNaive = new ExpertNetwork({
    expertId: 'expert_synth_naive',
    role: 'student_leaf',
    primaryTask: 'multiply',
    oldTask: null,
    layerSizes: [2, 32, 32, 1],
    seed: seed + 50,
  });
  eSynthNaive.trainLocal(synthGtSamples, epochs, 0.015, seed + 51, undefined, 'cosine');

  const synthPredSamples: Sample[] = e2eSamples.map((s) => ({
    x: [eWave.predict(s.x), eQuad.predict(s.x)],
    y: s.y,
  }));
  const eSynthSched = new ExpertNetwork({
    expertId: 'expert_synth_scheduled',
    role: 'student_leaf',
    primaryTask: 'multiply',
    oldTask: null,
    layerSizes: [2, 32, 32, 1],
    seed: seed + 60,
  });
  eSynthSched.trainLocal(
    [...synthGtSamples, ...synthPredSamples],
    epochs,
    0.015,
    seed + 61,
    undefined,
    'cosine'
  );

  const step1Contract: StepContract = {
    stepId: 'step_1_wave',
    description: '计算正余弦调和中间概念 s1 = 0.8·sin(πx1)·cos(0.5πx2)',
    inputKeys: ['x1', 'x2'],
    outputKey: 's1',
    valueRange: [-1.15, 1.15],
  };
  const step2Contract: StepContract = {
    stepId: 'step_2_quad',
    description: '计算二次混合中间概念 s2 = 0.7x1² - 0.5x2² + 0.3x1x2',
    inputKeys: ['x1', 'x2'],
    outputKey: 's2',
    valueRange: [-1.25, 1.25],
  };
  const step3Contract: StepContract = {
    stepId: 'step_3_synth',
    description: '基于中间草稿 (s1, s2) 推理合成最终目标 y',
    inputKeys: ['s1', 's2'],
    outputKey: 'y',
    valueRange: [-2.5, 2.5],
  };

  const chainNaive = new ChainExecutor('hierarchical_cot_naive', [
    { contract: step1Contract, candidates: [{ candidateId: 'expert_wave_step1', predictor: eWave }] },
    { contract: step2Contract, candidates: [{ candidateId: 'expert_quad_step2', predictor: eQuad }] },
    {
      contract: step3Contract,
      candidates: [{ candidateId: 'expert_synth_naive', predictor: eSynthNaive }],
    },
  ]);

  const chainSched = new ChainExecutor('hierarchical_cot_scheduled', [
    { contract: step1Contract, candidates: [{ candidateId: 'expert_wave_step1', predictor: eWave }] },
    { contract: step2Contract, candidates: [{ candidateId: 'expert_quad_step2', predictor: eQuad }] },
    {
      contract: step3Contract,
      candidates: [{ candidateId: 'expert_synth_scheduled', predictor: eSynthSched }],
    },
  ]);

  const chainFallback = new ChainExecutor('hierarchical_cot_verified_fallback', [
    {
      contract: step1Contract,
      candidates: [
        {
          candidateId: 'expert_wave_faulty_primary',
          predictor: (vec) => (vec[0] > 0.35 ? 4.75 : eWave.predict(vec)),
        },
        { candidateId: 'expert_wave_step1', predictor: eWave },
      ],
    },
    { contract: step2Contract, candidates: [{ candidateId: 'expert_quad_step2', predictor: eQuad }] },
    {
      contract: step3Contract,
      candidates: [{ candidateId: 'expert_synth_scheduled', predictor: eSynthSched }],
    },
  ]);

  const cotParams =
    eWave.getParameterCount() + eQuad.getParameterCount() + eSynthSched.getParameterCount();

  const resDirect = evaluateDirectModel('direct_mlp', directMlp, holdoutSamples);
  const resDeep = evaluateDirectModel(
    'direct_deep_mlp',
    directDeep,
    holdoutSamples,
    resDirect.holdoutMse
  );
  const { result: resNaive } = evaluateChain(
    'cot_naive',
    chainNaive,
    holdoutSamples,
    resDirect.holdoutMse,
    cotParams
  );
  const { result: resSched, traces: schedTraces } = evaluateChain(
    'cot_scheduled',
    chainSched,
    holdoutSamples,
    resDirect.holdoutMse,
    cotParams,
    2
  );
  const { result: resFallback } = evaluateChain(
    'cot_verified_fallback',
    chainFallback,
    holdoutSamples,
    resDirect.holdoutMse,
    cotParams
  );

  const btSample = holdoutSamples.find((s) => s.x[0] > 0.35);
  const sampleTraces = [...schedTraces];
  if (btSample) {
    sampleTraces.push(chainFallback.run({ x1: btSample.x[0], x2: btSample.x[1] }));
  }

  return {
    timestamp: new Date().toISOString(),
    benchmarkName: 'hierarchical_composition',
    seed,
    trainSamples: e2eTrainCount,
    holdoutSamples: holdoutCount,
    methods: [resDirect, resDeep, resNaive, resSched, resFallback],
    sampleTraces,
  };
}

function evalRadialCue(x1: number, x2: number): number {
  return Math.tanh(3.0 * (x1 * x1 + x2 * x2 - 0.65));
}

function evalSelfRefineTarget(x1: number, x2: number): { s1: number; y: number } {
  const s1 = evalRadialCue(x1, x2);
  const wave = 0.6 * Math.sin(Math.PI * x1) * Math.cos(0.5 * Math.PI * x2);
  const quad = 0.7 * x1 * x1 - 0.5 * x2 * x2 + 0.3 * x1 * x2;
  const y = 0.5 * (1 - s1) * wave + 0.5 * (1 + s1) * quad + 0.25 * x1 * x2 * s1;
  return { s1, y };
}

export function runSelfRefineCotAblation(
  options: {
    seed?: number;
    trainCount?: number;
    holdoutCount?: number;
    epochs?: number;
  } = {}
): CotAblationReport {
  const seed = options.seed ?? 202603;
  const trainCount = options.trainCount ?? 360;
  const holdoutCount = options.holdoutCount ?? 600;
  const epochs = options.epochs ?? 75;

  const trainPts = sample2dPoints(trainCount, seed + 3001);
  const holdoutPts = sample2dPoints(holdoutCount, seed + 3002);

  const trainSamples: Sample[] = [];
  const cueSamples: Sample[] = [];
  for (const [x1, x2] of trainPts) {
    const { s1, y } = evalSelfRefineTarget(x1, x2);
    trainSamples.push({ x: [x1, x2], y });
    cueSamples.push({ x: [x1, x2], y: s1 });
  }

  const holdoutSamples: Sample[] = holdoutPts.map(([x1, x2]) => ({
    x: [x1, x2],
    y: evalSelfRefineTarget(x1, x2).y,
  }));

  if (countCoordinateOverlap(trainSamples, holdoutSamples) !== 0) {
    throw new Error('Train/Holdout overlap detected in self-refine CoT benchmark.');
  }

  const directMlp = new ExpertNetwork({
    expertId: 'direct_mlp',
    role: 'teacher',
    primaryTask: 'sin_cos_wave',
    oldTask: null,
    layerSizes: [2, 32, 32, 1],
    seed: seed + 110,
  });
  directMlp.trainLocal(trainSamples, epochs, 0.015, seed + 111, undefined, 'cosine');

  const directDeep = new ExpertNetwork({
    expertId: 'direct_deep_mlp',
    role: 'teacher',
    primaryTask: 'sin_cos_wave',
    oldTask: null,
    layerSizes: [2, 48, 48, 32, 1],
    seed: seed + 120,
  });
  directDeep.trainLocal(trainSamples, epochs, 0.012, seed + 121, undefined, 'cosine');

  const eCue = new ExpertNetwork({
    expertId: 'expert_cue_step1',
    role: 'teacher',
    primaryTask: 'quadratic_mix',
    oldTask: null,
    layerSizes: [2, 24, 24, 1],
    seed: seed + 130,
  });
  eCue.trainLocal(cueSamples, epochs, 0.016, seed + 131, undefined, 'cosine');

  const draftTrain3d: VectorSample[] = trainSamples.map((s) => ({
    x: [s.x[0], s.x[1], eCue.predict(s.x)],
    y: s.y,
  }));
  const draftEpochs = Math.max(20, Math.floor(epochs * 0.55));
  const eDraft = new ExpertNetwork({
    expertId: 'expert_draft_step2',
    role: 'student_relay',
    primaryTask: 'sin_cos_wave',
    oldTask: null,
    layerSizes: [3, 32, 32, 1],
    seed: seed + 140,
  });
  eDraft.trainLocal(draftTrain3d, draftEpochs, 0.014, seed + 141, undefined, 'cosine');

  const mid = Math.floor(draftTrain3d.length / 2);
  const folds: Array<[VectorSample[], VectorSample[]]> = [
    [draftTrain3d.slice(0, mid), draftTrain3d.slice(mid)],
    [draftTrain3d.slice(mid), draftTrain3d.slice(0, mid)],
  ];
  const oofRefineSamples: VectorSample[] = [];
  for (let f = 0; f < folds.length; f++) {
    const [fitSlc, valSlc] = folds[f];
    const foldDraft = new ExpertNetwork({
      expertId: `fold_draft_${f}`,
      role: 'student_relay',
      primaryTask: 'sin_cos_wave',
      oldTask: null,
      layerSizes: [3, 32, 32, 1],
      seed: seed + 145 + f,
    });
    foldDraft.trainLocal(fitSlc, draftEpochs, 0.014, seed + 147 + f, undefined, 'cosine');
    for (const s3 of valSlc) {
      const y0Oof = foldDraft.predict(s3.x);
      oofRefineSamples.push({
        x: [s3.x[0], s3.x[1], s3.x[2], y0Oof],
        y: s3.y - y0Oof,
      });
    }
  }

  const insampleRefineSamples: VectorSample[] = draftTrain3d.map((s3) => {
    const y0 = eDraft.predict(s3.x);
    return {
      x: [s3.x[0], s3.x[1], s3.x[2], y0],
      y: s3.y - y0,
    };
  });

  const eRefine = new ExpertNetwork({
    expertId: 'expert_refine_step3',
    role: 'student_leaf',
    primaryTask: 'multiply',
    oldTask: null,
    layerSizes: [4, 32, 32, 1],
    seed: seed + 160,
  });
  eRefine.trainLocal(
    [...oofRefineSamples, ...insampleRefineSamples],
    epochs,
    0.012,
    seed + 161,
    undefined,
    'cosine'
  );

  const cStep1: StepContract = {
    stepId: 'step_1_cue',
    description: '提取径向隐含模态线索 s1 = tanh(3·(r² - 0.65))',
    inputKeys: ['x1', 'x2'],
    outputKey: 's1',
    valueRange: [-1.25, 1.25],
  };
  const cStep2: StepContract = {
    stepId: 'step_2_draft',
    description: '基于 (x1, x2, s1) 生成初稿预测 y0',
    inputKeys: ['x1', 'x2', 's1'],
    outputKey: 'y0',
    valueRange: [-2.5, 2.5],
  };
  const cStep3: StepContract = {
    stepId: 'step_3_refine',
    description: '读取 4D 草稿 (x1, x2, s1, y0) 预测残差 Δy 并输出 y = y0 + Δy',
    inputKeys: ['x1', 'x2', 's1', 'y0'],
    outputKey: 'y',
    valueRange: [-2.5, 2.5],
    combineWithKey: 'y0',
  };

  const chainDraft = new ChainExecutor('self_refine_draft_only', [
    { contract: cStep1, candidates: [{ candidateId: 'expert_cue_step1', predictor: eCue }] },
    { contract: cStep2, candidates: [{ candidateId: 'expert_draft_step2', predictor: eDraft }] },
  ]);
  const chainFull = new ChainExecutor('self_refine_cot_full', [
    { contract: cStep1, candidates: [{ candidateId: 'expert_cue_step1', predictor: eCue }] },
    { contract: cStep2, candidates: [{ candidateId: 'expert_draft_step2', predictor: eDraft }] },
    { contract: cStep3, candidates: [{ candidateId: 'expert_refine_step3', predictor: eRefine }] },
  ]);

  const resDirect = evaluateDirectModel('direct_mlp', directMlp, holdoutSamples);
  const resDeep = evaluateDirectModel(
    'direct_deep_mlp',
    directDeep,
    holdoutSamples,
    resDirect.holdoutMse
  );
  const { result: resDraft } = evaluateChain(
    'step2_draft_only',
    chainDraft,
    holdoutSamples,
    resDirect.holdoutMse,
    eCue.getParameterCount() + eDraft.getParameterCount()
  );
  const { result: resRefine, traces } = evaluateChain(
    'cot_self_refine',
    chainFull,
    holdoutSamples,
    resDirect.holdoutMse,
    eCue.getParameterCount() + eDraft.getParameterCount() + eRefine.getParameterCount(),
    2
  );

  return {
    timestamp: new Date().toISOString(),
    benchmarkName: 'conditional_self_refine',
    seed,
    trainSamples: trainCount,
    holdoutSamples: holdoutCount,
    methods: [resDirect, resDeep, resDraft, resRefine],
    sampleTraces: traces,
  };
}

// ---------------------------------------------------------------------------
// Phase 3: CoT Trace KnowledgePacket Distillation & EMA Backtrack Pruning
// ---------------------------------------------------------------------------

export function emitCotKnowledgePacket(params: {
  teacherChain: ChainExecutor;
  sourceExpertId: string;
  targetExpertId: string;
  taskLabel: TaskId;
  queryInputs: Array<[number, number]>;
  includeTraces?: boolean;
  modelVersion?: string;
  maxHops?: number;
  packetId?: string;
}): KnowledgePacket {
  const includeTraces = params.includeTraces ?? true;
  const modelVersion = params.modelVersion ?? 'v1.0.0-cot';
  const maxHops = params.maxHops ?? 3;
  const createdAt = new Date().toISOString();
  const packetId =
    params.packetId ??
    `pkt_${includeTraces ? 'cot' : 'pseudo'}_${params.sourceExpertId}_to_${params.targetExpertId}_1`;

  const traces = params.queryInputs.map((pt) =>
    params.teacherChain.run({ x1: pt[0], x2: pt[1] })
  );
  const samples: Sample[] = params.queryInputs.map((pt, idx) => ({
    x: [pt[0], pt[1]],
    y: traces[idx].finalOutput,
  }));
  const knowledgeType = includeTraces ? 'reasoning_trace' : 'pseudo_labels';
  const attachedTraces = includeTraces ? traces : undefined;

  const checksum = computePacketChecksum({
    packetId,
    sourceExpertId: params.sourceExpertId,
    targetExpertId: params.targetExpertId,
    modelVersion,
    parentKnowledgeId: null,
    knowledgeType,
    taskLabel: params.taskLabel,
    createdAt,
    hopCount: 1,
    maxHops,
    visitedExperts: [params.sourceExpertId],
    samples,
    reasoningTraces: attachedTraces,
  });

  return freezeKnowledgePacket({
    packetId,
    sourceExpertId: params.sourceExpertId,
    targetExpertId: params.targetExpertId,
    modelVersion,
    parentKnowledgeId: null,
    provenanceChain: [
      {
        expertId: params.sourceExpertId,
        packetId,
        modelVersion,
        hop: 1,
        taskLabel: params.taskLabel,
        createdAt,
        checksum,
      },
    ],
    knowledgeType,
    taskLabel: params.taskLabel,
    createdAt,
    hopCount: 1,
    maxHops,
    visitedExperts: [params.sourceExpertId],
    samples,
    checksum,
    reasoningTraces: attachedTraces,
  });
}

function generateLegacyAffineSamples(count: number, seed: number): Sample[] {
  const rng = createSeededRng(seed);
  const out: Sample[] = [];
  for (let i = 0; i < count; i++) {
    const x1 = -2.0 + rng() * 0.9;
    const x2 = -1.0 + rng() * 2.0;
    out.push({ x: [x1, x2], y: evaluateOldTask('linear_affine', [x1, x2]) });
  }
  return out;
}

function trainHierarchicalTeacherChain(
  seed: number,
  specialistTrainCount = 750,
  e2eTrainCount = 300,
  epochs = 75
): {
  chain: ChainExecutor;
  eWave: ExpertNetwork;
  eQuad: ExpertNetwork;
  eSynth: ExpertNetwork;
} {
  const specWavePts = sample2dPoints(specialistTrainCount, seed + 4001);
  const specQuadPts = sample2dPoints(specialistTrainCount, seed + 4002);
  const synthPts = sample2dPoints(e2eTrainCount, seed + 4003);

  const eWave = new ExpertNetwork({
    expertId: 'teacher_wave',
    role: 'teacher',
    primaryTask: 'sin_cos_wave',
    oldTask: null,
    layerSizes: [2, 32, 32, 1],
    seed: seed + 410,
  });
  eWave.trainLocal(
    specWavePts.map((pt) => ({ x: pt, y: evalWaveConcept(pt[0], pt[1]) })),
    epochs,
    0.015,
    seed + 411,
    undefined,
    'cosine'
  );

  const eQuad = new ExpertNetwork({
    expertId: 'teacher_quad',
    role: 'student_relay',
    primaryTask: 'quadratic_mix',
    oldTask: null,
    layerSizes: [2, 32, 32, 1],
    seed: seed + 420,
  });
  eQuad.trainLocal(
    specQuadPts.map((pt) => ({ x: pt, y: evalQuadConcept(pt[0], pt[1]) })),
    epochs,
    0.015,
    seed + 421,
    undefined,
    'cosine'
  );

  const synthGt: Sample[] = synthPts.map((p) => {
    const s1 = evalWaveConcept(p[0], p[1]);
    const s2 = evalQuadConcept(p[0], p[1]);
    return { x: [s1, s2], y: evalHierarchicalTarget(s1, s2) };
  });
  const synthPred: Sample[] = synthPts.map((p) => ({
    x: [eWave.predict(p), eQuad.predict(p)],
    y: evalHierarchicalTarget(evalWaveConcept(p[0], p[1]), evalQuadConcept(p[0], p[1])),
  }));

  const eSynth = new ExpertNetwork({
    expertId: 'teacher_synth',
    role: 'student_leaf',
    primaryTask: 'multiply',
    oldTask: null,
    layerSizes: [2, 32, 32, 1],
    seed: seed + 430,
  });
  eSynth.trainLocal([...synthGt, ...synthPred], epochs, 0.015, seed + 431, undefined, 'cosine');

  const chain = new ChainExecutor('teacher_hierarchical_chain', [
    {
      contract: {
        stepId: 'step_1_wave',
        description: '教师计算正余弦中间态 s1',
        inputKeys: ['x1', 'x2'],
        outputKey: 's1',
        valueRange: [-1.15, 1.15],
      },
      candidates: [{ candidateId: 'teacher_wave', predictor: eWave }],
    },
    {
      contract: {
        stepId: 'step_2_quad',
        description: '教师计算二次混合中间态 s2',
        inputKeys: ['x1', 'x2'],
        outputKey: 's2',
        valueRange: [-1.25, 1.25],
      },
      candidates: [{ candidateId: 'teacher_quad', predictor: eQuad }],
    },
    {
      contract: {
        stepId: 'step_3_synth',
        description: '教师基于 (s1, s2) 合成终值 y',
        inputKeys: ['s1', 's2'],
        outputKey: 'y',
        valueRange: [-2.5, 2.5],
      },
      candidates: [{ candidateId: 'teacher_synth', predictor: eSynth }],
    },
  ]);

  return { chain, eWave, eQuad, eSynth };
}

export function runCotDistillationAblation(
  options: {
    seed?: number;
    queryCount?: number;
    holdoutCount?: number;
    epochs?: number;
    replayRatio?: number;
  } = {}
): CotDistillationReport {
  const seed = options.seed ?? 202603;
  const queryCount = options.queryCount ?? 300;
  const holdoutCount = options.holdoutCount ?? 600;
  const epochs = options.epochs ?? 85;
  const replayRatio = options.replayRatio ?? 0.45;

  const { chain: teacherChain } = trainHierarchicalTeacherChain(seed, 850, 350, epochs);
  const queryPts = sample2dPoints(queryCount, seed + 4101);
  const holdoutPts = sample2dPoints(holdoutCount, seed + 4102);

  const holdoutSamples: Sample[] = holdoutPts.map((pt) => ({
    x: pt,
    y: evalHierarchicalTarget(evalWaveConcept(pt[0], pt[1]), evalQuadConcept(pt[0], pt[1])),
  }));
  const oldTrain = generateLegacyAffineSamples(400, seed + 4103);
  const oldHoldout = generateLegacyAffineSamples(300, seed + 4104);

  let teacherSqErr = 0;
  for (const s of holdoutSamples) {
    const diff = teacherChain.run({ x1: s.x[0], x2: s.x[1] }).finalOutput - s.y;
    teacherSqErr += diff * diff;
  }
  const teacherChainMse = teacherSqErr / holdoutSamples.length;

  const pseudoPktMlp = emitCotKnowledgePacket({
    teacherChain,
    sourceExpertId: 'teacher_chain',
    targetExpertId: 'student_pseudo_mlp',
    taskLabel: 'sin_cos_wave',
    queryInputs: queryPts,
    includeTraces: false,
  });
  const pseudoPktDeep = emitCotKnowledgePacket({
    teacherChain,
    sourceExpertId: 'teacher_chain',
    targetExpertId: 'student_pseudo_deep',
    taskLabel: 'sin_cos_wave',
    queryInputs: queryPts,
    includeTraces: false,
  });
  const tracePkt = emitCotKnowledgePacket({
    teacherChain,
    sourceExpertId: 'teacher_chain',
    targetExpertId: 'student_cot_step2',
    taskLabel: 'sin_cos_wave',
    queryInputs: queryPts,
    includeTraces: true,
  });

  if (countCoordinateOverlap(pseudoPktMlp.samples, holdoutSamples) !== 0) {
    throw new Error('Query/Holdout overlap detected in CoT distillation benchmark.');
  }

  const stPseudo = new ExpertNetwork({
    expertId: 'student_pseudo_mlp',
    role: 'student_relay',
    primaryTask: 'sin_cos_wave',
    oldTask: 'linear_affine',
    layerSizes: [2, 32, 32, 1],
    seed: seed + 510,
  });
  stPseudo.loadOldTaskMemory(oldTrain);
  stPseudo.trainLocal(oldTrain, 45, 0.014, seed + 511, undefined, 'cosine');
  const repPseudo = stPseudo.receiveAndLearn(pseudoPktMlp, {
    newTaskHoldout: holdoutSamples,
    oldTaskHoldout: oldHoldout,
    epochs,
    replayEnabled: true,
    replayRatio,
    maxForgettingRatio: 0.6,
    forgettingAbsTolerance: 0.012,
    minImprovementRatio: 0.1,
    lrDecay: 'cosine',
    seed: seed + 512,
  });

  const stDeep = new ExpertNetwork({
    expertId: 'student_pseudo_deep',
    role: 'student_relay',
    primaryTask: 'sin_cos_wave',
    oldTask: 'linear_affine',
    layerSizes: [2, 48, 48, 32, 1],
    seed: seed + 520,
  });
  stDeep.loadOldTaskMemory(oldTrain);
  stDeep.trainLocal(oldTrain, 45, 0.012, seed + 521, undefined, 'cosine');
  const repDeep = stDeep.receiveAndLearn(pseudoPktDeep, {
    newTaskHoldout: holdoutSamples,
    oldTaskHoldout: oldHoldout,
    epochs,
    replayEnabled: true,
    replayRatio,
    maxForgettingRatio: 0.6,
    forgettingAbsTolerance: 0.012,
    minImprovementRatio: 0.1,
    lrDecay: 'cosine',
    seed: seed + 522,
  });

  const stS1 = new ExpertNetwork({
    expertId: 'student_cot_step1',
    role: 'student_relay',
    primaryTask: 'sin_cos_wave',
    oldTask: null,
    layerSizes: [2, 32, 32, 1],
    seed: seed + 530,
  });
  const stS2 = new ExpertNetwork({
    expertId: 'student_cot_step2',
    role: 'student_relay',
    primaryTask: 'quadratic_mix',
    oldTask: 'linear_affine',
    layerSizes: [2, 32, 32, 1],
    seed: seed + 540,
  });
  stS2.loadOldTaskMemory(oldTrain);
  stS2.trainLocal(oldTrain, 45, 0.014, seed + 541, undefined, 'cosine');

  const stS3 = new ExpertNetwork({
    expertId: 'student_cot_step3',
    role: 'student_leaf',
    primaryTask: 'multiply',
    oldTask: null,
    layerSizes: [2, 32, 32, 1],
    seed: seed + 550,
  });

  // Security check: tamper with intermediate step s1 without modifying final y
  const tamperedPkt: KnowledgePacket = {
    ...tracePkt,
    reasoningTraces: tracePkt.reasoningTraces?.map((tr, i) =>
      i === 0
        ? {
            ...tr,
            steps: tr.steps.map((st, sIdx) =>
              sIdx === 0 ? { ...st, finalValue: st.finalValue + 0.25 } : st
            ),
          }
        : tr
    ),
  };
  const tamperedVal = stS2.validateKnowledgePacket(tamperedPkt, 'sin_cos_wave');

  const traceVal = stS2.validateKnowledgePacket(tracePkt, 'sin_cos_wave');
  const oldBeforeCot = stS2.evaluateMse(oldHoldout);
  const snapS1 = stS1.createSnapshot();
  const snapS2 = stS2.createSnapshot();
  const snapS3 = stS3.createSnapshot();

  const studentChain = new ChainExecutor('student_cot_distilled_chain', [
    {
      contract: {
        stepId: 'step_1_wave',
        description: '学生蒸馏 s1',
        inputKeys: ['x1', 'x2'],
        outputKey: 's1',
        valueRange: [-1.15, 1.15],
      },
      candidates: [{ candidateId: 'student_cot_step1', predictor: stS1 }],
    },
    {
      contract: {
        stepId: 'step_2_quad',
        description: '学生蒸馏 s2',
        inputKeys: ['x1', 'x2'],
        outputKey: 's2',
        valueRange: [-1.25, 1.25],
      },
      candidates: [{ candidateId: 'student_cot_step2', predictor: stS2 }],
    },
    {
      contract: {
        stepId: 'step_3_synth',
        description: '学生蒸馏 y',
        inputKeys: ['s1', 's2'],
        outputKey: 'y',
        valueRange: [-2.5, 2.5],
      },
      candidates: [{ candidateId: 'student_cot_step3', predictor: stS3 }],
    },
  ]);

  const evalChainMse = () => {
    let sq = 0;
    for (const s of holdoutSamples) {
      const diff = studentChain.run({ x1: s.x[0], x2: s.x[1] }).finalOutput - s.y;
      sq += diff * diff;
    }
    return sq / holdoutSamples.length;
  };
  const mseBeforeCot = evalChainMse();

  let cotOutcome: TransferOutcome = 'REJECTED_VALIDATION';
  let cotHoldoutMse = mseBeforeCot;
  let oldAfterCot = oldBeforeCot;

  if (traceVal.valid && tracePkt.reasoningTraces) {
    const traces = tracePkt.reasoningTraces;
    const s1Targets: Sample[] = tracePkt.samples.map((samp, idx) => ({
      x: [samp.x[0], samp.x[1]],
      y: traces[idx].scratchpad.s1,
    }));
    const s2Targets: Sample[] = tracePkt.samples.map((samp, idx) => ({
      x: [samp.x[0], samp.x[1]],
      y: traces[idx].scratchpad.s2,
    }));

    const replayCount = Math.max(
      1,
      Math.round((s2Targets.length * replayRatio) / Math.max(0.05, 1 - replayRatio))
    );
    const rngR = createSeededRng(seed + 543);
    const replaySubset: Sample[] = [];
    for (let i = 0; i < replayCount; i++) {
      replaySubset.push(oldTrain[Math.floor(rngR() * oldTrain.length)]);
    }

    stS1.trainLocal(s1Targets, epochs, 0.015, seed + 534, undefined, 'cosine');
    // Match transactional replica semantics (fresh Adam state) just like receiveAndLearn()
    stS2.restoreSnapshot(snapS2);
    stS2.trainLocal([...s2Targets, ...replaySubset], epochs, 0.014, seed + 544, undefined, 'cosine');

    const s3Teacher: Sample[] = traces.map((tr) => ({
      x: [tr.scratchpad.s1, tr.scratchpad.s2],
      y: tr.finalOutput,
    }));
    const s3Student: Sample[] = tracePkt.samples.map((samp, idx) => ({
      x: [stS1.predict(samp.x), stS2.predict(samp.x)],
      y: traces[idx].finalOutput,
    }));
    stS3.trainLocal([...s3Teacher, ...s3Student], epochs, 0.015, seed + 554, undefined, 'cosine');

    cotHoldoutMse = evalChainMse();
    oldAfterCot = stS2.evaluateMse(oldHoldout);

    const improvedOk = cotHoldoutMse <= mseBeforeCot * 0.9;
    const forgettingOk = oldAfterCot <= oldBeforeCot * 1.6 + 0.012;
    if (improvedOk && forgettingOk) {
      cotOutcome = 'ACCEPTED';
    } else {
      stS1.restoreSnapshot(snapS1);
      stS2.restoreSnapshot(snapS2);
      stS3.restoreSnapshot(snapS3);
      cotOutcome = 'ROLLED_BACK';
      cotHoldoutMse = mseBeforeCot;
      oldAfterCot = oldBeforeCot;
    }
  }

  const refMse = repPseudo.newTaskMseAfter;
  const gain = (m: number) => (refMse > 0 ? ((refMse - m) / refMse) * 100 : 0);

  const methods: CotDistillationMethodResult[] = [
    {
      method: 'student_pseudo_mlp',
      knowledgeType: 'pseudo_labels',
      packetValid: repPseudo.validation.valid,
      outcome: repPseudo.outcome,
      holdoutMse: repPseudo.newTaskMseAfter,
      rmse: Math.sqrt(repPseudo.newTaskMseAfter),
      gainVsPseudoPct: 0,
      oldTaskMseBefore: repPseudo.oldTaskMseBefore,
      oldTaskMseAfter: repPseudo.oldTaskMseAfter,
      oldTaskProtected:
        repPseudo.oldTaskMseAfter !== null &&
        repPseudo.oldTaskMseBefore !== null &&
        repPseudo.oldTaskMseAfter <= repPseudo.oldTaskMseBefore * 1.6 + 0.012,
      avgSteps: 1,
      parameterCount: stPseudo.getParameterCount(),
      checksumPrefix: pseudoPktMlp.checksum.slice(0, 12),
    },
    {
      method: 'student_pseudo_deep',
      knowledgeType: 'pseudo_labels',
      packetValid: repDeep.validation.valid,
      outcome: repDeep.outcome,
      holdoutMse: repDeep.newTaskMseAfter,
      rmse: Math.sqrt(repDeep.newTaskMseAfter),
      gainVsPseudoPct: gain(repDeep.newTaskMseAfter),
      oldTaskMseBefore: repDeep.oldTaskMseBefore,
      oldTaskMseAfter: repDeep.oldTaskMseAfter,
      oldTaskProtected:
        repDeep.oldTaskMseAfter !== null &&
        repDeep.oldTaskMseBefore !== null &&
        repDeep.oldTaskMseAfter <= repDeep.oldTaskMseBefore * 1.6 + 0.012,
      avgSteps: 1,
      parameterCount: stDeep.getParameterCount(),
      checksumPrefix: pseudoPktDeep.checksum.slice(0, 12),
    },
    {
      method: 'student_cot_distill',
      knowledgeType: 'reasoning_trace',
      packetValid: traceVal.valid,
      outcome: cotOutcome,
      holdoutMse: cotHoldoutMse,
      rmse: Math.sqrt(cotHoldoutMse),
      gainVsPseudoPct: gain(cotHoldoutMse),
      oldTaskMseBefore: oldBeforeCot,
      oldTaskMseAfter: oldAfterCot,
      oldTaskProtected: oldAfterCot <= oldBeforeCot * 1.6 + 0.012,
      avgSteps: 3,
      parameterCount:
        stS1.getParameterCount() + stS2.getParameterCount() + stS3.getParameterCount(),
      checksumPrefix: tracePkt.checksum.slice(0, 12),
    },
  ];

  return {
    timestamp: new Date().toISOString(),
    seed,
    querySamples: queryCount,
    holdoutSamples: holdoutCount,
    teacherChainMse,
    methods,
    tamperedPacketRejected: !tamperedVal.valid,
    tamperedRejectionReason: tamperedVal.rejectionReason,
  };
}

export function runCotEdgeFeedbackAblation(
  options: {
    seed?: number;
    probeCount?: number;
    steadyCount?: number;
    epochs?: number;
  } = {}
): CotEdgeFeedbackReport {
  const seed = options.seed ?? 202603;
  const probeCount = options.probeCount ?? 30;
  const steadyCount = options.steadyCount ?? 370;
  const epochs = options.epochs ?? 70;

  const { eWave, eQuad, eSynth } = trainHierarchicalTeacherChain(seed, 700, 280, epochs);
  const allPts = sample2dPoints(probeCount + steadyCount, seed + 4201);
  const allSamples: Sample[] = allPts.map((pt) => ({
    x: pt,
    y: evalHierarchicalTarget(evalWaveConcept(pt[0], pt[1]), evalQuadConcept(pt[0], pt[1])),
  }));
  const probeSamples = allSamples.slice(0, probeCount);
  const steadySamples = allSamples.slice(probeCount);

  const orch = new CentralOrchestrator({
    taskLabel: 'sin_cos_wave',
    seed,
    pruneThreshold: 0.25,
  });
  orch.registerEdge('expert_wave_faulty_primary', 'step_1_wave', 0.35);
  orch.registerEdge('teacher_wave', 'step_1_wave', 0.5);

  const adaptiveChain = new ChainExecutor(
    'adaptive_ema_cot_chain',
    [
      {
        contract: {
          stepId: 'step_1_wave',
          description: '自适应门控 s1',
          inputKeys: ['x1', 'x2'],
          outputKey: 's1',
          valueRange: [-1.15, 1.15],
        },
        candidates: [
          {
            candidateId: 'expert_wave_faulty_primary',
            predictor: (vec) => (vec[0] > 0.2 ? 4.75 : eWave.predict(vec)),
          },
          { candidateId: 'teacher_wave', predictor: eWave },
        ],
      },
      {
        contract: {
          stepId: 'step_2_quad',
          description: '计算二次概念 s2',
          inputKeys: ['x1', 'x2'],
          outputKey: 's2',
          valueRange: [-1.25, 1.25],
        },
        candidates: [{ candidateId: 'teacher_quad', predictor: eQuad }],
      },
      {
        contract: {
          stepId: 'step_3_synth',
          description: '合成最终输出 y',
          inputKeys: ['s1', 's2'],
          outputKey: 'y',
          valueRange: [-2.5, 2.5],
        },
        candidates: [{ candidateId: 'teacher_synth', predictor: eSynth }],
      },
    ],
    { isCandidateActive: (from, to) => orch.isEdgeActive(from, to) }
  );

  const prunedEdges: string[] = [];
  const runPhase = (samples: Sample[]) => {
    let sq = 0;
    let bt = 0;
    let calls = 0;
    for (const s of samples) {
      const tr = adaptiveChain.run({ x1: s.x[0], x2: s.x[1] });
      prunedEdges.push(...orch.recordCotStepFeedback(tr));
      const diff = tr.finalOutput - s.y;
      sq += diff * diff;
      calls += tr.totalExpertCalls;
      if (tr.backtrackCount > 0) bt += 1;
    }
    const n = Math.max(1, samples.length);
    return { mse: sq / n, btPct: (bt / n) * 100, avgCalls: calls / n };
  };

  const probe = runPhase(probeSamples);
  const steady = runPhase(steadySamples);
  const finalEdges = orch
    .getConnections()
    .filter((e) => e.to === 'step_1_wave' || e.to === 'step_2_quad' || e.to === 'step_3_synth');

  return {
    timestamp: new Date().toISOString(),
    seed,
    probeSamples: probeSamples.length,
    steadySamples: steadySamples.length,
    prunedEdges,
    probeBacktrackRatePct: Number(probe.btPct.toFixed(2)),
    steadyBacktrackRatePct: Number(steady.btPct.toFixed(2)),
    probeAvgCalls: Number(probe.avgCalls.toFixed(3)),
    steadyAvgCalls: Number(steady.avgCalls.toFixed(3)),
    probeMse: probe.mse,
    steadyMse: steady.mse,
    finalEdges,
  };
}
