import { ExpertNetwork } from './expert';
import { MultiExpertInferenceEngine, countCoordinateOverlap } from './inference';
import { createSeededRng } from './mlp';
import {
  CotAblationReport,
  CotMethodResult,
  InferenceStrategy,
  ReasoningStep,
  ReasoningTrace,
  Sample,
  StepContract,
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

  constructor(chainId: string, steps: ChainStepNode[]) {
    if (steps.length === 0) {
      throw new Error('ChainExecutor requires at least one step.');
    }
    this.chainId = chainId;
    this.steps = [...steps];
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

      for (let cIdx = 0; cIdx < node.candidates.length; cIdx++) {
        const cand = node.candidates[cIdx];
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
