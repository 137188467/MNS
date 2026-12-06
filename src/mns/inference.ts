import { ExpertNetwork } from './expert';
import { createSeededRng } from './mlp';
import {
  ContractValidationResult,
  ExpertOutputContract,
  InferencePrediction,
  InferenceStrategy,
  JointInferenceReport,
  Sample,
  StrategyEvaluation,
  StrategyRegimeMetric,
  TaskId,
} from './types';

export const ALL_INFERENCE_STRATEGIES: InferenceStrategy[] = [
  'best_single',
  'fixed_weight',
  'soft_gating',
  'top1_gating',
  'top2_gating',
];

export const DEFAULT_SOFT_TEMPERATURES = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.04];
export const DEFAULT_CANDIDATE_CLUSTERS = [3, 6, 9];
export const DEFAULT_FIXED_TEMPERATURES = [0.005, 0.02, 0.05, 0.1, 0.25, 0.5];

export function defaultOutputContract(taskLabel: TaskId): ExpertOutputContract {
  return {
    contractId: 'mns.scalar_regression.v1',
    taskLabel,
    inputDim: 2,
    outputDim: 1,
    targetRange: [-2.5, 2.5],
    maxAbsOutput: 10.0,
    scaleUnit: 'raw_scalar',
  };
}

export function countCoordinateOverlap(
  samplesA: readonly Sample[],
  samplesB: readonly Sample[]
): number {
  const keysA = new Set(samplesA.map((s) => `${s.x[0].toFixed(6)},${s.x[1].toFixed(6)}`));
  let overlap = 0;
  for (const s of samplesB) {
    if (keysA.has(`${s.x[0].toFixed(6)},${s.x[1].toFixed(6)}`)) {
      overlap += 1;
    }
  }
  return overlap;
}

function softmaxFromMses(mses: number[], temperature: number): number[] {
  const temp = Math.max(1e-6, temperature);
  const minMse = Math.min(...mses);
  const exps = mses.map((m) => Math.exp(-Math.max(0, m - minMse) / temp));
  const denom = Math.max(
    1e-12,
    exps.reduce((acc, v) => acc + v, 0)
  );
  return exps.map((v) => v / denom);
}

function squaredDist2d(a: [number, number], b: [number, number]): number {
  const dx = a[0] - b[0];
  const dy = a[1] - b[1];
  return dx * dx + dy * dy;
}

function fitDeterministicKMeans2d(
  samples: Sample[],
  numClusters: number,
  maxIters = 12
): { centroids: Array<[number, number]>; buckets: Sample[][] } {
  const k = Math.max(1, Math.min(numClusters, samples.length));
  const sorted = [...samples].sort((a, b) =>
    a.x[0] !== b.x[0] ? a.x[0] - b.x[0] : a.x[1] - b.x[1]
  );
  const chunk = Math.max(1, Math.ceil(sorted.length / k));

  let centroids: Array<[number, number]> = [];
  for (let c = 0; c < k; c++) {
    const slice = sorted.slice(c * chunk, (c + 1) * chunk);
    if (slice.length > 0) {
      const mx = slice.reduce((acc, s) => acc + s.x[0], 0) / slice.length;
      const my = slice.reduce((acc, s) => acc + s.x[1], 0) / slice.length;
      centroids.push([mx, my]);
    } else {
      centroids.push([...sorted[sorted.length - 1].x] as [number, number]);
    }
  }

  let buckets: Sample[][] = Array.from({ length: k }, () => []);
  for (let iter = 0; iter < maxIters; iter++) {
    buckets = Array.from({ length: k }, () => []);
    for (const s of samples) {
      let bestIdx = 0;
      let bestDist = Infinity;
      for (let i = 0; i < k; i++) {
        const d = squaredDist2d(s.x, centroids[i]);
        if (d < bestDist) {
          bestDist = d;
          bestIdx = i;
        }
      }
      buckets[bestIdx].push(s);
    }

    let changed = false;
    const nextCentroids: Array<[number, number]> = [];
    for (let i = 0; i < k; i++) {
      if (buckets[i].length > 0) {
        const cx = buckets[i].reduce((acc, s) => acc + s.x[0], 0) / buckets[i].length;
        const cy = buckets[i].reduce((acc, s) => acc + s.x[1], 0) / buckets[i].length;
        if (Math.abs(cx - centroids[i][0]) > 1e-6 || Math.abs(cy - centroids[i][1]) > 1e-6) {
          changed = true;
        }
        nextCentroids.push([cx, cy]);
      } else {
        nextCentroids.push(centroids[i]);
      }
    }
    centroids = nextCentroids;
    if (!changed) break;
  }

  return { centroids, buckets };
}

export class MultiExpertInferenceEngine {
  private readonly experts: ExpertNetwork[];
  private readonly expertIds: string[];
  public readonly contract: ExpertOutputContract;
  public readonly numClusters: number;
  public readonly seed: number;

  private calibrated = false;
  private calibrationCount = 0;
  private bestSingleIdx = 0;
  private selectedFixedTemp = 0.05;
  private selectedSoftTemp = 0.002;
  private fixedWeights: number[];
  private centroids: Array<[number, number]> = [];
  private clusterWeights: number[][] = [];

  constructor(
    experts: ExpertNetwork[],
    contract: ExpertOutputContract,
    options: { numClusters?: number; seed?: number } = {}
  ) {
    if (experts.length === 0) {
      throw new Error('MultiExpertInferenceEngine requires at least one expert.');
    }
    this.experts = [...experts];
    this.expertIds = this.experts.map((e) => e.expertId);
    this.contract = contract;
    this.numClusters = Math.max(1, options.numClusters ?? 3);
    this.seed = options.seed ?? 202603;
    this.fixedWeights = this.experts.map(() => 1 / this.experts.length);
  }

  public isCalibrated(): boolean {
    return this.calibrated;
  }

  public getCalibratedBestSingleExpertId(): string {
    return this.expertIds[this.bestSingleIdx];
  }

  public verifyOutputContract(probeSamples: Sample[]): ContractValidationResult {
    const issues: string[] = [];
    const checkedExperts: string[] = [];
    const probes = probeSamples.slice(0, 60);

    for (const expert of this.experts) {
      checkedExperts.push(expert.expertId);
      if (expert.getInputDim() !== this.contract.inputDim) {
        issues.push(
          `${expert.expertId}: inputDim=${expert.getInputDim()} != ${this.contract.inputDim}`
        );
      }
      if (expert.getOutputDim() !== this.contract.outputDim) {
        issues.push(
          `${expert.expertId}: outputDim=${expert.getOutputDim()} != ${this.contract.outputDim}`
        );
      }
      if (expert.primaryTask !== this.contract.taskLabel) {
        issues.push(
          `${expert.expertId}: primaryTask=${expert.primaryTask} != ${this.contract.taskLabel}`
        );
      }
      for (const s of probes) {
        if (s.x.length !== this.contract.inputDim) {
          issues.push(`sample inputDim=${s.x.length} != ${this.contract.inputDim}`);
          break;
        }
        const pred = expert.predict(s.x);
        if (!Number.isFinite(pred)) {
          issues.push(`${expert.expertId}: produced non-finite output ${pred}`);
          break;
        }
        if (Math.abs(pred) > this.contract.maxAbsOutput) {
          issues.push(
            `${expert.expertId}: output magnitude ${Math.abs(pred).toFixed(3)} exceeds ${this.contract.maxAbsOutput}`
          );
          break;
        }
      }
    }

    return {
      valid: issues.length === 0,
      checkedExperts,
      issues,
    };
  }

  private assignCluster(
    x: [number, number],
    centroids: Array<[number, number]> = this.centroids
  ): number {
    let bestIdx = 0;
    let bestDist = Infinity;
    for (let i = 0; i < centroids.length; i++) {
      const d = squaredDist2d(x, centroids[i]);
      if (d < bestDist) {
        bestDist = d;
        bestIdx = i;
      }
    }
    return bestIdx;
  }

  public calibrate(
    calibrationSamples: Sample[],
    options: {
      softTemperatures?: number[];
      fixedTemperatures?: number[];
      candidateClusters?: number[];
    } = {}
  ): ContractValidationResult {
    if (calibrationSamples.length < 12) {
      throw new Error('At least 12 calibration samples are required.');
    }

    const contractRes = this.verifyOutputContract(calibrationSamples);
    if (!contractRes.valid) {
      throw new Error(`Expert output contract violation: ${contractRes.issues.join('; ')}`);
    }

    const softTemps = options.softTemperatures ?? DEFAULT_SOFT_TEMPERATURES;
    const fixedTemps = options.fixedTemperatures ?? DEFAULT_FIXED_TEMPERATURES;

    // Deterministic 75/25 split inside calibration data to tune cluster resolution & temperature without holdout leakage
    const rng = createSeededRng(this.seed + 909);
    const shuffled = [...calibrationSamples];
    for (let i = shuffled.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
    }
    const valSize = Math.max(3, Math.floor(shuffled.length / 4));
    const calVal = shuffled.slice(0, valSize);
    const calFit = shuffled.slice(valSize);

    const valPreds = calVal.map((s) => this.experts.map((e) => e.predict(s.x)));

    // 1) Fixed-weight temperature selection
    const fitGlobalMses = this.experts.map((e) => e.evaluateMse(calFit));
    let bestFixedTemp = fixedTemps[0];
    let bestFixedValMse = Infinity;
    for (const temp of fixedTemps) {
      const w = softmaxFromMses(fitGlobalMses, temp);
      let sqErr = 0;
      for (let i = 0; i < calVal.length; i++) {
        let yHat = 0;
        for (let m = 0; m < this.experts.length; m++) {
          yHat += w[m] * valPreds[i][m];
        }
        const diff = yHat - calVal[i].y;
        sqErr += diff * diff;
      }
      const valMse = sqErr / calVal.length;
      if (valMse < bestFixedValMse) {
        bestFixedValMse = valMse;
        bestFixedTemp = temp;
      }
    }

    // 2) Select (numClusters, softTemperature) on calFit -> calVal
    const maxK = Math.max(1, Math.floor(calFit.length / 8));
    const rawKs =
      options.candidateClusters ??
      Array.from(new Set([this.numClusters, ...DEFAULT_CANDIDATE_CLUSTERS])).sort((a, b) => a - b);
    const validKs = rawKs.filter((k) => k >= 1 && k <= maxK);
    const ksToTry = validKs.length > 0 ? validKs : [Math.min(this.numClusters, maxK)];

    let bestK = ksToTry[0];
    let bestSoftTemp = softTemps[0];
    let bestSoftValMse = Infinity;
    for (const kCand of ksToTry) {
      const { centroids: fitCentroids, buckets: fitBuckets } = fitDeterministicKMeans2d(
        calFit,
        kCand
      );
      const fitClusterMses = fitBuckets.map((bucket) =>
        this.experts.map((e, i) => (bucket.length > 0 ? e.evaluateMse(bucket) : fitGlobalMses[i]))
      );
      const valClusters = calVal.map((s) => this.assignCluster(s.x, fitCentroids));
      for (const temp of softTemps) {
        const cWeights = fitClusterMses.map((mses) => softmaxFromMses(mses, temp));
        let sqErr = 0;
        for (let i = 0; i < calVal.length; i++) {
          const w = cWeights[valClusters[i]];
          let yHat = 0;
          for (let m = 0; m < this.experts.length; m++) {
            yHat += w[m] * valPreds[i][m];
          }
          const diff = yHat - calVal[i].y;
          sqErr += diff * diff;
        }
        const valMse = sqErr / calVal.length;
        if (valMse < bestSoftValMse) {
          bestSoftValMse = valMse;
          bestSoftTemp = temp;
          bestK = kCand;
        }
      }
    }

    // 3) Refit final parameters on full calibration split
    const fullGlobalMses = this.experts.map((e) => e.evaluateMse(calibrationSamples));
    let bestIdx = 0;
    for (let i = 1; i < fullGlobalMses.length; i++) {
      if (fullGlobalMses[i] < fullGlobalMses[bestIdx]) bestIdx = i;
    }
    this.bestSingleIdx = bestIdx;
    this.selectedFixedTemp = bestFixedTemp;
    this.fixedWeights = softmaxFromMses(fullGlobalMses, bestFixedTemp);

    const { centroids: fullCentroids, buckets: fullBuckets } = fitDeterministicKMeans2d(
      calibrationSamples,
      bestK
    );
    this.centroids = fullCentroids;
    this.selectedSoftTemp = bestSoftTemp;
    this.clusterWeights = fullBuckets.map((bucket) =>
      softmaxFromMses(
        this.experts.map((e, i) => (bucket.length > 0 ? e.evaluateMse(bucket) : fullGlobalMses[i])),
        bestSoftTemp
      )
    );

    this.calibrationCount = calibrationSamples.length;
    this.calibrated = true;
    return contractRes;
  }

  public predict(
    x: [number, number],
    strategy: InferenceStrategy = 'soft_gating'
  ): InferencePrediction {
    if (!this.calibrated) {
      throw new Error('Inference engine must be calibrated before calling predict().');
    }

    if (strategy === 'best_single') {
      const expert = this.experts[this.bestSingleIdx];
      return {
        yPred: expert.predict(x),
        strategy,
        selectedExperts: [expert.expertId],
        weights: [1],
        expertCalls: 1,
        clusterIndex: null,
      };
    }

    if (strategy === 'fixed_weight') {
      let yPred = 0;
      for (let i = 0; i < this.experts.length; i++) {
        yPred += this.fixedWeights[i] * this.experts[i].predict(x);
      }
      return {
        yPred,
        strategy,
        selectedExperts: [...this.expertIds],
        weights: [...this.fixedWeights],
        expertCalls: this.experts.length,
        clusterIndex: null,
      };
    }

    const cIdx = this.assignCluster(x);
    const rawWeights = this.clusterWeights[cIdx];

    if (strategy === 'soft_gating') {
      let yPred = 0;
      for (let i = 0; i < this.experts.length; i++) {
        yPred += rawWeights[i] * this.experts[i].predict(x);
      }
      return {
        yPred,
        strategy,
        selectedExperts: [...this.expertIds],
        weights: [...rawWeights],
        expertCalls: this.experts.length,
        clusterIndex: cIdx,
      };
    }

    if (strategy === 'top1_gating') {
      let bestI = 0;
      for (let i = 1; i < rawWeights.length; i++) {
        if (rawWeights[i] > rawWeights[bestI]) bestI = i;
      }
      const expert = this.experts[bestI];
      return {
        yPred: expert.predict(x),
        strategy,
        selectedExperts: [expert.expertId],
        weights: [1],
        expertCalls: 1,
        clusterIndex: cIdx,
      };
    }

    if (strategy === 'top2_gating') {
      const k = Math.min(2, this.experts.length);
      const ranked = rawWeights
        .map((w, idx) => ({ w, idx }))
        .sort((a, b) => b.w - a.w)
        .slice(0, k);
      const wSum = Math.max(
        1e-12,
        ranked.reduce((acc, item) => acc + item.w, 0)
      );
      const normWeights = ranked.map((item) => item.w / wSum);
      let yPred = 0;
      const selectedExperts: string[] = [];
      for (let i = 0; i < ranked.length; i++) {
        const expert = this.experts[ranked[i].idx];
        yPred += normWeights[i] * expert.predict(x);
        selectedExperts.push(expert.expertId);
      }
      return {
        yPred,
        strategy,
        selectedExperts,
        weights: normWeights,
        expertCalls: ranked.length,
        clusterIndex: cIdx,
      };
    }

    throw new Error(`Unsupported inference strategy: ${String(strategy)}`);
  }

  public predictBatch(
    inputs: Array<[number, number]>,
    strategy: InferenceStrategy = 'soft_gating'
  ): InferencePrediction[] {
    return inputs.map((x) => this.predict(x, strategy));
  }

  public evaluateStrategy(
    holdoutSamples: Sample[],
    regimes: Array<{ label: string; samples: Sample[] }>,
    strategy: InferenceStrategy,
    referenceBestSingleMse?: number
  ): StrategyEvaluation {
    if (!this.calibrated) {
      throw new Error('Inference engine must be calibrated before evaluation.');
    }
    if (holdoutSamples.length === 0) {
      throw new Error('Holdout samples cannot be empty.');
    }

    const t0 = performance.now();
    let sqErr = 0;
    let absErr = 0;
    let totalCalls = 0;

    for (const s of holdoutSamples) {
      const pred = this.predict(s.x, strategy);
      const diff = pred.yPred - s.y;
      sqErr += diff * diff;
      absErr += Math.abs(diff);
      totalCalls += pred.expertCalls;
    }

    const elapsedMs = performance.now() - t0;
    const n = holdoutSamples.length;
    const mse = sqErr / n;
    const rmse = Math.sqrt(mse);
    const mae = absErr / n;
    const refMse =
      referenceBestSingleMse ??
      Math.min(...this.experts.map((e) => e.evaluateMse(holdoutSamples)));
    const gainPct = refMse > 0 ? ((refMse - mse) / refMse) * 100 : 0;

    const regimeMetrics: StrategyRegimeMetric[] = regimes
      .filter((r) => r.samples.length > 0)
      .map((reg) => {
        let rSqErr = 0;
        let rCalls = 0;
        const weightTotals = new Map<string, number>();
        for (const id of this.expertIds) weightTotals.set(id, 0);

        for (const s of reg.samples) {
          const pred = this.predict(s.x, strategy);
          const diff = pred.yPred - s.y;
          rSqErr += diff * diff;
          rCalls += pred.expertCalls;
          for (let i = 0; i < pred.selectedExperts.length; i++) {
            const eid = pred.selectedExperts[i];
            weightTotals.set(eid, (weightTotals.get(eid) ?? 0) + pred.weights[i]);
          }
        }

        let dominantId = this.expertIds[0];
        let bestTotal = -1;
        for (const [eid, total] of weightTotals.entries()) {
          if (total > bestTotal) {
            bestTotal = total;
            dominantId = eid;
          }
        }
        const regBestSingle = Math.min(...this.experts.map((e) => e.evaluateMse(reg.samples)));
        return {
          regimeLabel: reg.label,
          mse: rSqErr / reg.samples.length,
          bestSingleMse: regBestSingle,
          dominantExpertId: dominantId,
          avgExpertCalls: rCalls / reg.samples.length,
          sampleCount: reg.samples.length,
        };
      });

    let selectedTemperature: number | null = null;
    if (strategy === 'fixed_weight') selectedTemperature = this.selectedFixedTemp;
    else if (
      strategy === 'soft_gating' ||
      strategy === 'top1_gating' ||
      strategy === 'top2_gating'
    ) {
      selectedTemperature = this.selectedSoftTemp;
    }

    return {
      strategy,
      holdoutMse: mse,
      rmse,
      mae,
      gainVsBestSinglePct: gainPct,
      avgExpertCalls: totalCalls / n,
      totalExpertCalls: totalCalls,
      latencyMs: Number(elapsedMs.toFixed(3)),
      usPerSample: Number(((elapsedMs * 1000) / n).toFixed(2)),
      selectedTemperature,
      regimeMetrics,
    };
  }

  public evaluateAllStrategies(
    holdoutSamples: Sample[],
    regimes: Array<{ label: string; samples: Sample[] }>,
    benchmarkMode = 'disjoint_3regime',
    strategies: InferenceStrategy[] = ALL_INFERENCE_STRATEGIES
  ): JointInferenceReport {
    const singleMses = this.experts
      .map((e) => ({ id: e.expertId, mse: e.evaluateMse(holdoutSamples) }))
      .sort((a, b) => a.mse - b.mse);
    const oracleBest = singleMses[0];

    const evaluations = strategies.map((strat) =>
      this.evaluateStrategy(holdoutSamples, regimes, strat, oracleBest.mse)
    );

    return {
      timestamp: new Date().toISOString(),
      taskLabel: this.contract.taskLabel,
      seed: this.seed,
      benchmarkMode,
      contract: this.contract,
      calibrationSamples: this.calibrationCount,
      holdoutSamples: holdoutSamples.length,
      calibratedBestSingleExpertId: this.getCalibratedBestSingleExpertId(),
      oracleBestSingleExpertId: oracleBest.id,
      oracleBestSingleMse: oracleBest.mse,
      selectedSoftTemperature: this.selectedSoftTemp,
      selectedFixedTemperature: this.selectedFixedTemp,
      strategies: evaluations,
      expertIds: [...this.expertIds],
    };
  }
}
