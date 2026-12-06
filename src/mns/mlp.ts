import { EpochMetric, Sample } from './types';

export function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function gaussianRandom(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

export interface MlpParametersSnapshot {
  weights: number[][][];
  biases: number[][];
}

export interface TrainOptions {
  epochs: number;
  batchSize?: number;
  learningRate?: number;
  lrDecay?: 'cosine' | 'constant';
  seed?: number;
  onEvaluateEpoch?: (epoch: number, trainLoss: number) => { newTaskMse?: number; oldTaskMse?: number } | void;
}

/**
 * Pure CPU Multi-Layer Perceptron with tanh hidden layers, linear output layer,
 * and Adam optimizer. Zero GPU or external runtime dependencies.
 */
export class CpuMlp {
  public readonly layerSizes: number[];
  private weights: number[][][];
  private biases: number[][];

  // Adam state
  private mW: number[][][];
  private vW: number[][][];
  private mB: number[][];
  private vB: number[][];
  private adamStep = 0;

  constructor(layerSizes: number[] = [2, 32, 32, 1], seed = 42) {
    this.layerSizes = [...layerSizes];
    const rng = createSeededRng(seed);

    this.weights = [];
    this.biases = [];
    this.mW = [];
    this.vW = [];
    this.mB = [];
    this.vB = [];

    for (let l = 0; l < layerSizes.length - 1; l++) {
      const inDim = layerSizes[l];
      const outDim = layerSizes[l + 1];
      const scale = Math.sqrt(2.0 / (inDim + outDim));

      const wLayer: number[][] = [];
      const bLayer: number[] = new Array(outDim).fill(0);
      const mwLayer: number[][] = [];
      const vwLayer: number[][] = [];

      for (let o = 0; o < outDim; o++) {
        const row: number[] = [];
        const mRow: number[] = new Array(inDim).fill(0);
        const vRow: number[] = new Array(inDim).fill(0);
        for (let i = 0; i < inDim; i++) {
          row.push(gaussianRandom(rng) * scale);
        }
        wLayer.push(row);
        mwLayer.push(mRow);
        vwLayer.push(vRow);
      }

      this.weights.push(wLayer);
      this.biases.push(bLayer);
      this.mW.push(mwLayer);
      this.vW.push(vwLayer);
      this.mB.push(new Array(outDim).fill(0));
      this.vB.push(new Array(outDim).fill(0));
    }
  }

  public get parameterCount(): number {
    let total = 0;
    for (let l = 0; l < this.weights.length; l++) {
      total += this.weights[l].length * this.weights[l][0].length + this.biases[l].length;
    }
    return total;
  }

  public resetOptimizerState(): void {
    this.adamStep = 0;
    for (let l = 0; l < this.weights.length; l++) {
      for (let o = 0; o < this.weights[l].length; o++) {
        this.mW[l][o].fill(0);
        this.vW[l][o].fill(0);
      }
      this.mB[l].fill(0);
      this.vB[l].fill(0);
    }
  }

  public exportParameters(): MlpParametersSnapshot {
    return {
      weights: this.weights.map((layer) => layer.map((row) => [...row])),
      biases: this.biases.map((layer) => [...layer]),
    };
  }

  public importParameters(snapshot: MlpParametersSnapshot): void {
    this.weights = snapshot.weights.map((layer) => layer.map((row) => [...row]));
    this.biases = snapshot.biases.map((layer) => [...layer]);
    this.resetOptimizerState();
  }

  public clone(): CpuMlp {
    const replica = new CpuMlp(this.layerSizes, 1);
    replica.importParameters(this.exportParameters());
    return replica;
  }

  private forwardWithCache(input: readonly number[]): { activations: number[][]; output: number } {
    const vec = Array.from(input);
    const activations: number[][] = [vec];
    let current: number[] = vec;

    const numLayers = this.weights.length;
    for (let l = 0; l < numLayers; l++) {
      const w = this.weights[l];
      const b = this.biases[l];
      const isOutput = l === numLayers - 1;
      const next = new Array<number>(w.length);

      for (let o = 0; o < w.length; o++) {
        const wRow = w[o];
        let sum = b[o];
        for (let i = 0; i < current.length; i++) {
          sum += wRow[i] * current[i];
        }
        next[o] = isOutput ? sum : Math.tanh(sum);
      }

      activations.push(next);
      current = next;
    }

    return { activations, output: current[0] };
  }

  public predict(input: readonly number[]): number {
    let current: number[] = Array.from(input);
    const numLayers = this.weights.length;
    for (let l = 0; l < numLayers; l++) {
      const w = this.weights[l];
      const b = this.biases[l];
      const isOutput = l === numLayers - 1;
      const next = new Array<number>(w.length);

      for (let o = 0; o < w.length; o++) {
        const wRow = w[o];
        let sum = b[o];
        for (let i = 0; i < current.length; i++) {
          sum += wRow[i] * current[i];
        }
        next[o] = isOutput ? sum : Math.tanh(sum);
      }
      current = next;
    }
    return current[0];
  }

  public evaluateMse(samples: ReadonlyArray<{ x: readonly number[]; y: number }>): number {
    if (samples.length === 0) return 0;
    let totalSqErr = 0;
    for (let i = 0; i < samples.length; i++) {
      const pred = this.predict(samples[i].x);
      const diff = pred - samples[i].y;
      totalSqErr += diff * diff;
    }
    return totalSqErr / samples.length;
  }

  public fit(samples: ReadonlyArray<{ x: readonly number[]; y: number }>, options: TrainOptions): EpochMetric[] {
    if (samples.length === 0) return [];
    const epochs = options.epochs;
    const batchSize = Math.min(options.batchSize ?? 64, samples.length);
    const baseLr = options.learningRate ?? 0.012;
    const lrDecay = options.lrDecay ?? 'cosine';
    const rng = createSeededRng(options.seed ?? 1001);

    const numLayers = this.weights.length;
    const indices = Array.from({ length: samples.length }, (_, i) => i);

    // Pre-allocate gradient accumulators
    const gradW: number[][][] = this.weights.map((l) => l.map((r) => new Array(r.length).fill(0)));
    const gradB: number[][] = this.biases.map((l) => new Array(l.length).fill(0));
    const deltas: number[][] = this.biases.map((l) => new Array(l.length).fill(0));

    const beta1 = 0.9;
    const beta2 = 0.999;
    const eps = 1e-8;
    const curve: EpochMetric[] = [];

    for (let epoch = 1; epoch <= epochs; epoch++) {
      const lr =
        lrDecay === 'cosine' && epochs > 1
          ? baseLr * 0.12 +
            0.5 * (baseLr - baseLr * 0.12) * (1 + Math.cos((Math.PI * (epoch - 1)) / (epochs - 1)))
          : baseLr;

      // Deterministic Fisher-Yates shuffle
      for (let i = indices.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        const tmp = indices[i];
        indices[i] = indices[j];
        indices[j] = tmp;
      }

      let epochLossSum = 0;

      for (let start = 0; start < indices.length; start += batchSize) {
        const end = Math.min(start + batchSize, indices.length);
        const currentBatchCount = end - start;

        // Zero gradients
        for (let l = 0; l < numLayers; l++) {
          for (let o = 0; o < gradW[l].length; o++) {
            gradW[l][o].fill(0);
          }
          gradB[l].fill(0);
        }

        // Accumulate batch gradients
        for (let idx = start; idx < end; idx++) {
          const sample = samples[indices[idx]];
          const { activations, output } = this.forwardWithCache(sample.x);
          const err = output - sample.y;
          epochLossSum += err * err;

          // Output layer delta: d(err^2)/d_z = 2 * err
          deltas[numLayers - 1][0] = 2 * err;

          // Backpropagate hidden layers
          for (let l = numLayers - 2; l >= 0; l--) {
            const nextW = this.weights[l + 1];
            const nextDelta = deltas[l + 1];
            const act = activations[l + 1];
            const curDelta = deltas[l];

            for (let o = 0; o < curDelta.length; o++) {
              let backSum = 0;
              for (let k = 0; k < nextDelta.length; k++) {
                backSum += nextW[k][o] * nextDelta[k];
              }
              const a = act[o];
              curDelta[o] = backSum * (1 - a * a);
            }
          }

          // Accumulate parameter gradients
          for (let l = 0; l < numLayers; l++) {
            const prevAct = activations[l];
            const curDelta = deltas[l];
            for (let o = 0; o < curDelta.length; o++) {
              const d = curDelta[o];
              gradB[l][o] += d;
              const gwRow = gradW[l][o];
              for (let i = 0; i < prevAct.length; i++) {
                gwRow[i] += d * prevAct[i];
              }
            }
          }
        }

        // Adam step
        this.adamStep += 1;
        const bc1 = 1 - Math.pow(beta1, this.adamStep);
        const bc2 = 1 - Math.pow(beta2, this.adamStep);
        const invBatch = 1 / currentBatchCount;

        for (let l = 0; l < numLayers; l++) {
          const wLayer = this.weights[l];
          const bLayer = this.biases[l];
          const mwLayer = this.mW[l];
          const vwLayer = this.vW[l];
          const mbLayer = this.mB[l];
          const vbLayer = this.vB[l];
          const gwLayer = gradW[l];
          const gbLayer = gradB[l];

          for (let o = 0; o < wLayer.length; o++) {
            const gb = gbLayer[o] * invBatch;
            mbLayer[o] = beta1 * mbLayer[o] + (1 - beta1) * gb;
            vbLayer[o] = beta2 * vbLayer[o] + (1 - beta2) * gb * gb;
            const mHatB = mbLayer[o] / bc1;
            const vHatB = vbLayer[o] / bc2;
            bLayer[o] -= (lr * mHatB) / (Math.sqrt(vHatB) + eps);

            const wRow = wLayer[o];
            const mwRow = mwLayer[o];
            const vwRow = vwLayer[o];
            const gwRow = gwLayer[o];

            for (let i = 0; i < wRow.length; i++) {
              const gw = gwRow[i] * invBatch;
              mwRow[i] = beta1 * mwRow[i] + (1 - beta1) * gw;
              vwRow[i] = beta2 * vwRow[i] + (1 - beta2) * gw * gw;
              const mHatW = mwRow[i] / bc1;
              const vHatW = vwRow[i] / bc2;
              wRow[i] -= (lr * mHatW) / (Math.sqrt(vHatW) + eps);
            }
          }
        }
      }

      const trainLoss = epochLossSum / samples.length;
      const evalExtra = options.onEvaluateEpoch ? options.onEvaluateEpoch(epoch, trainLoss) : undefined;
      curve.push({
        epoch,
        trainLoss,
        ...(evalExtra || {}),
      });
    }

    return curve;
  }

  // ------------------------------------------------------------------
  // M1 Multi-Class Softmax / Cross-Entropy Support (for Sequence NER)
  // ------------------------------------------------------------------

  public predictLogits(input: readonly number[]): number[] {
    let current: number[] = Array.from(input);
    const numLayers = this.weights.length;
    for (let l = 0; l < numLayers; l++) {
      const w = this.weights[l];
      const b = this.biases[l];
      const isOutput = l === numLayers - 1;
      const next = new Array<number>(w.length);
      for (let o = 0; o < w.length; o++) {
        const wRow = w[o];
        let sum = b[o];
        for (let i = 0; i < current.length; i++) {
          sum += wRow[i] * current[i];
        }
        next[o] = isOutput ? sum : Math.tanh(sum);
      }
      current = next;
    }
    return current;
  }

  private static softmaxVec(logits: readonly number[]): number[] {
    let maxV = logits[0];
    for (let i = 1; i < logits.length; i++) {
      if (logits[i] > maxV) maxV = logits[i];
    }
    const exps = new Array<number>(logits.length);
    let sum = 0;
    for (let i = 0; i < logits.length; i++) {
      const e = Math.exp(logits[i] - maxV);
      exps[i] = e;
      sum += e;
    }
    const denom = Math.max(1e-12, sum);
    return exps.map((e) => e / denom);
  }

  public predictProba(input: readonly number[]): number[] {
    return CpuMlp.softmaxVec(this.predictLogits(input));
  }

  public predictProbaBatch(inputs: ReadonlyArray<readonly number[]>): number[][] {
    return inputs.map((pt) => this.predictProba(pt));
  }

  public fitClassification(
    inputs: ReadonlyArray<readonly number[]>,
    targets: ReadonlyArray<number | readonly number[]>,
    options: TrainOptions
  ): EpochMetric[] {
    if (inputs.length === 0) return [];
    const numClasses = this.layerSizes[this.layerSizes.length - 1];
    const softTargets: number[][] = targets.map((t) => {
      if (typeof t === 'number') {
        const vec = new Array<number>(numClasses).fill(0);
        vec[t] = 1;
        return vec;
      }
      return Array.from(t);
    });

    const epochs = options.epochs;
    const batchSize = Math.min(options.batchSize ?? 64, inputs.length);
    const baseLr = options.learningRate ?? 0.012;
    const lrDecay = options.lrDecay ?? 'cosine';
    const rng = createSeededRng(options.seed ?? 1001);

    const numLayers = this.weights.length;
    const indices = Array.from({ length: inputs.length }, (_, i) => i);
    const gradW: number[][][] = this.weights.map((l) => l.map((r) => new Array(r.length).fill(0)));
    const gradB: number[][] = this.biases.map((l) => new Array(l.length).fill(0));
    const deltas: number[][] = this.biases.map((l) => new Array(l.length).fill(0));

    const beta1 = 0.9;
    const beta2 = 0.999;
    const eps = 1e-8;
    const curve: EpochMetric[] = [];

    for (let epoch = 1; epoch <= epochs; epoch++) {
      const lr =
        lrDecay === 'cosine' && epochs > 1
          ? baseLr * 0.12 +
            0.5 * (baseLr - baseLr * 0.12) * (1 + Math.cos((Math.PI * (epoch - 1)) / (epochs - 1)))
          : baseLr;

      for (let i = indices.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        const tmp = indices[i];
        indices[i] = indices[j];
        indices[j] = tmp;
      }

      let epochLossSum = 0;

      for (let start = 0; start < indices.length; start += batchSize) {
        const end = Math.min(start + batchSize, indices.length);
        const curBs = end - start;

        for (let l = 0; l < numLayers; l++) {
          for (let o = 0; o < gradW[l].length; o++) gradW[l][o].fill(0);
          gradB[l].fill(0);
        }

        for (let idx = start; idx < end; idx++) {
          const sampleIdx = indices[idx];
          const vec = Array.from(inputs[sampleIdx]);
          const activations: number[][] = [vec];
          let current = vec;

          for (let l = 0; l < numLayers; l++) {
            const w = this.weights[l];
            const b = this.biases[l];
            const isOutput = l === numLayers - 1;
            const next = new Array<number>(w.length);
            for (let o = 0; o < w.length; o++) {
              const wRow = w[o];
              let sum = b[o];
              for (let i = 0; i < current.length; i++) sum += wRow[i] * current[i];
              next[o] = isOutput ? sum : Math.tanh(sum);
            }
            activations.push(next);
            current = next;
          }

          const probs = CpuMlp.softmaxVec(current);
          const yVec = softTargets[sampleIdx];
          for (let c = 0; c < probs.length; c++) {
            if (yVec[c] > 0) epochLossSum += -yVec[c] * Math.log(Math.max(1e-12, probs[c]));
            deltas[numLayers - 1][c] = probs[c] - yVec[c];
          }

          for (let l = numLayers - 2; l >= 0; l--) {
            const nextW = this.weights[l + 1];
            const nextDelta = deltas[l + 1];
            const act = activations[l + 1];
            const curDelta = deltas[l];
            for (let o = 0; o < curDelta.length; o++) {
              let backSum = 0;
              for (let k = 0; k < nextDelta.length; k++) backSum += nextW[k][o] * nextDelta[k];
              curDelta[o] = backSum * (1 - act[o] * act[o]);
            }
          }

          for (let l = 0; l < numLayers; l++) {
            const prevAct = activations[l];
            const curDelta = deltas[l];
            for (let o = 0; o < curDelta.length; o++) {
              const d = curDelta[o];
              gradB[l][o] += d;
              const gwRow = gradW[l][o];
              for (let i = 0; i < prevAct.length; i++) gwRow[i] += d * prevAct[i];
            }
          }
        }

        this.adamStep += 1;
        const bc1 = 1 - Math.pow(beta1, this.adamStep);
        const bc2 = 1 - Math.pow(beta2, this.adamStep);
        const invBs = 1 / curBs;

        for (let l = 0; l < numLayers; l++) {
          const wLayer = this.weights[l];
          const bLayer = this.biases[l];
          const mwLayer = this.mW[l];
          const vwLayer = this.vW[l];
          const mbLayer = this.mB[l];
          const vbLayer = this.vB[l];
          const gwLayer = gradW[l];
          const gbLayer = gradB[l];
          for (let o = 0; o < wLayer.length; o++) {
            const gb = gbLayer[o] * invBs;
            mbLayer[o] = beta1 * mbLayer[o] + (1 - beta1) * gb;
            vbLayer[o] = beta2 * vbLayer[o] + (1 - beta2) * gb * gb;
            bLayer[o] -= (lr * (mbLayer[o] / bc1)) / (Math.sqrt(vbLayer[o] / bc2) + eps);
            const wRow = wLayer[o];
            const mwRow = mwLayer[o];
            const vwRow = vwLayer[o];
            const gwRow = gwLayer[o];
            for (let i = 0; i < wRow.length; i++) {
              const gw = gwRow[i] * invBs;
              mwRow[i] = beta1 * mwRow[i] + (1 - beta1) * gw;
              vwRow[i] = beta2 * vwRow[i] + (1 - beta2) * gw * gw;
              wRow[i] -= (lr * (mwRow[i] / bc1)) / (Math.sqrt(vwRow[i] / bc2) + eps);
            }
          }
        }
      }

      const trainLoss = epochLossSum / inputs.length;
      const evalExtra = options.onEvaluateEpoch ? options.onEvaluateEpoch(epoch, trainLoss) : undefined;
      curve.push({ epoch, trainLoss, ...(evalExtra || {}) });
    }
    return curve;
  }
}
