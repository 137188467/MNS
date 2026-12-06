import {
  buildCompositeBenchmark,
  buildDatasetBundle,
  buildNoisyCandidateSamples,
  buildOverlappingCompositeBenchmark,
  buildPoisonedPacket,
} from './datasets';
import { ExpertNetwork } from './expert';
import {
  ALL_INFERENCE_STRATEGIES,
  MultiExpertInferenceEngine,
  defaultOutputContract,
} from './inference';
import {
  CandidateRouteScore,
  CompositionReport,
  ConnectionEdge,
  DatasetBundle,
  DynamicRouteDecision,
  EpochMetric,
  ExpertContribution,
  ExpertSummary,
  InferencePrediction,
  InferenceStrategy,
  JointInferenceReport,
  KnowledgePacket,
  MnsConfig,
  ReasoningTrace,
  RegimeBreakdown,
  Sample,
  TransferReport,
  UnlabeledInput,
} from './types';

export const DEFAULT_MNS_CONFIG: MnsConfig = {
  taskLabel: 'multiply',
  seed: 202603,
  teacherEpochs: 75,
  studentTransferEpochs: 60,
  replayEnabled: true,
  replayRatio: 0.3,
  maxForgettingRatio: 0.6,
  forgettingAbsTolerance: 0.008,
  minImprovementRatio: 0.1,
  maxHops: 3,
  emaAlpha: 0.35,
  pruneThreshold: 0.25,
  lrDecay: 'cosine',
};

export interface BaselineTrainingSummary {
  teacherCurve: EpochMetric[];
  teacherHoldoutMse: number;
  studentBNewBeforeMse: number;
  studentBOldBeforeMse: number;
  studentCNewBeforeMse: number;
  studentCOldBeforeMse: number;
  durationMs: number;
}

export class CentralOrchestrator {
  public config: MnsConfig;
  public datasets: DatasetBundle;
  private experts: Map<string, ExpertNetwork> = new Map();
  private edges: Map<string, ConnectionEdge> = new Map();
  private packets: KnowledgePacket[] = [];
  private reports: TransferReport[] = [];
  private routeDecisions: DynamicRouteDecision[] = [];
  private lastComposition: CompositionReport | null = null;
  private inferenceEngine: MultiExpertInferenceEngine | null = null;
  private lastJointInference: JointInferenceReport | null = null;
  private baselineTrained = false;
  private baselineSummary: BaselineTrainingSummary | null = null;

  constructor(config: Partial<MnsConfig> = {}) {
    this.config = { ...DEFAULT_MNS_CONFIG, ...config };
    this.datasets = buildDatasetBundle(this.config.taskLabel, this.config.seed);
    this.initializeNetwork();
  }

  private initializeNetwork(): void {
    this.experts.clear();
    this.edges.clear();
    this.packets = [];
    this.reports = [];
    this.routeDecisions = [];
    this.lastComposition = null;
    this.inferenceEngine = null;
    this.lastJointInference = null;
    this.baselineTrained = false;
    this.baselineSummary = null;

    const expertA = new ExpertNetwork({
      expertId: 'network_A',
      role: 'teacher',
      primaryTask: this.config.taskLabel,
      oldTask: null,
      layerSizes: [2, 32, 32, 1],
      seed: this.config.seed + 101,
    });

    const expertB = new ExpertNetwork({
      expertId: 'network_B',
      role: 'student_relay',
      primaryTask: this.config.taskLabel,
      oldTask: 'linear_affine',
      layerSizes: [2, 32, 32, 1],
      seed: this.config.seed + 202,
    });
    expertB.loadOldTaskMemory(this.datasets.studentBOldTrain);

    const expertC = new ExpertNetwork({
      expertId: 'network_C',
      role: 'student_leaf',
      primaryTask: this.config.taskLabel,
      oldTask: 'radial_norm',
      layerSizes: [2, 32, 32, 1],
      seed: this.config.seed + 303,
    });
    expertC.loadOldTaskMemory(this.datasets.studentCOldTrain);

    this.experts.set(expertA.expertId, expertA);
    this.experts.set(expertB.expertId, expertB);
    this.experts.set(expertC.expertId, expertC);

    this.registerEdge('network_A', 'network_B', 0.5);
    this.registerEdge('network_B', 'network_C', 0.4);
  }

  public reset(newConfig?: Partial<MnsConfig>): void {
    if (newConfig) {
      this.config = { ...this.config, ...newConfig };
    }
    this.datasets = buildDatasetBundle(this.config.taskLabel, this.config.seed);
    this.initializeNetwork();
  }

  public updateRuntimeConfig(partial: Partial<MnsConfig>): void {
    const needsRebuild =
      (partial.taskLabel && partial.taskLabel !== this.config.taskLabel) ||
      (partial.seed !== undefined && partial.seed !== this.config.seed);

    this.config = { ...this.config, ...partial };
    if (needsRebuild) {
      this.reset();
    }
  }

  private edgeKey(from: string, to: string): string {
    return `${from}->${to}`;
  }

  public registerEdge(from: string, to: string, initialWeight = 0.5): void {
    const key = this.edgeKey(from, to);
    if (!this.edges.has(key)) {
      this.edges.set(key, {
        from,
        to,
        weight: initialWeight,
        active: true,
        avgUtility: initialWeight,
        prunedReason: null,
        transfersAttempted: 0,
        transfersAccepted: 0,
        transfersRolledBack: 0,
        transfersRejected: 0,
        lastUpdated: new Date().toISOString(),
      });
    }
  }

  public getExpert(expertId: string): ExpertNetwork {
    const expert = this.experts.get(expertId);
    if (!expert) {
      throw new Error(`Unknown expert: ${expertId}`);
    }
    return expert;
  }

  public hasExpert(expertId: string): boolean {
    return this.experts.has(expertId);
  }

  public isBaselineTrained(): boolean {
    return this.baselineTrained;
  }

  public getBaselineSummary(): BaselineTrainingSummary | null {
    return this.baselineSummary;
  }

  public trainBaselines(): BaselineTrainingSummary {
    const startMs = performance.now();
    const expertA = this.getExpert('network_A');
    const expertB = this.getExpert('network_B');
    const expertC = this.getExpert('network_C');

    const teacherCurve = expertA.trainLocal(
      this.datasets.teacherTrain,
      this.config.teacherEpochs,
      0.015,
      this.config.seed + 11,
      this.datasets.independentHoldout,
      this.config.lrDecay
    );

    const bBaselineData: Sample[] = [
      ...this.datasets.studentBOldTrain,
      ...this.datasets.studentBWarmStart,
    ];
    expertB.trainLocal(
      bBaselineData,
      50,
      0.014,
      this.config.seed + 22,
      undefined,
      this.config.lrDecay
    );

    const cBaselineData: Sample[] = [
      ...this.datasets.studentCOldTrain,
      ...this.datasets.studentCWarmStart,
    ];
    expertC.trainLocal(
      cBaselineData,
      50,
      0.014,
      this.config.seed + 33,
      undefined,
      this.config.lrDecay
    );

    const summary: BaselineTrainingSummary = {
      teacherCurve,
      teacherHoldoutMse: expertA.evaluateMse(this.datasets.independentHoldout),
      studentBNewBeforeMse: expertB.evaluateMse(this.datasets.independentHoldout),
      studentBOldBeforeMse: expertB.evaluateMse(this.datasets.studentBOldHoldout),
      studentCNewBeforeMse: expertC.evaluateMse(this.datasets.independentHoldout),
      studentCOldBeforeMse: expertC.evaluateMse(this.datasets.studentCOldHoldout),
      durationMs: Math.round(performance.now() - startMs),
    };

    this.baselineTrained = true;
    this.baselineSummary = summary;
    return summary;
  }

  private getOldTaskHoldoutFor(expertId: string): Sample[] | null {
    if (expertId === 'network_B') return this.datasets.studentBOldHoldout;
    if (expertId === 'network_C') return this.datasets.studentCOldHoldout;
    return null;
  }

  private updateEdgeEma(from: string, to: string, report: TransferReport): void {
    this.registerEdge(from, to, 0.5);
    const edge = this.edges.get(this.edgeKey(from, to))!;
    edge.transfersAttempted += 1;

    let reward = 0;
    if (report.outcome === 'ACCEPTED') {
      edge.transfersAccepted += 1;
      reward = Math.max(0.2, Math.min(1.0, report.newTaskImprovementPct / 100));
    } else if (report.outcome === 'ROLLED_BACK') {
      edge.transfersRolledBack += 1;
      reward = 0.02;
    } else {
      edge.transfersRejected += 1;
      reward = 0.0;
    }

    const alpha = this.config.emaAlpha;
    edge.weight = Number(((1 - alpha) * edge.weight + alpha * reward).toFixed(4));
    edge.avgUtility = Number(
      (
        (edge.avgUtility * (edge.transfersAttempted - 1) + reward) /
        edge.transfersAttempted
      ).toFixed(4)
    );
    edge.lastUpdated = new Date().toISOString();

    if (
      edge.transfersAttempted >= 1 &&
      report.outcome !== 'ACCEPTED' &&
      edge.weight < this.config.pruneThreshold
    ) {
      edge.active = false;
      edge.prunedReason = `边权 ${edge.weight.toFixed(3)} 低于剪枝阈值 ${this.config.pruneThreshold.toFixed(2)}（${report.outcome}）`;
    }
  }

  public isEdgeActive(from: string, to: string): boolean {
    const edge = this.edges.get(this.edgeKey(from, to));
    return edge ? edge.active : true;
  }

  public recordCotStepFeedback(trace: ReasoningTrace): string[] {
    const newlyPruned: string[] = [];
    const alpha = this.config.emaAlpha;
    const nowIso = new Date().toISOString();

    for (const step of trace.steps) {
      const targetNode = step.stepId;

      for (const failedId of step.failedCandidates) {
        const key = this.edgeKey(failedId, targetNode);
        this.registerEdge(failedId, targetNode, 0.35);
        const edge = this.edges.get(key)!;
        const wasActive = edge.active;
        edge.transfersAttempted += 1;
        edge.transfersRolledBack += 1;
        const reward = 0.02;
        const failAlpha = Math.max(alpha, 0.55);
        edge.weight = Number(((1 - failAlpha) * edge.weight + failAlpha * reward).toFixed(4));
        edge.avgUtility = Number(
          (
            (edge.avgUtility * (edge.transfersAttempted - 1) + reward) /
            edge.transfersAttempted
          ).toFixed(4)
        );
        edge.lastUpdated = nowIso;
        if (edge.weight < this.config.pruneThreshold) {
          edge.active = false;
          edge.prunedReason = `思维链步级回溯惩罚：边权 ${edge.weight.toFixed(3)} 低于剪枝阈值 ${this.config.pruneThreshold.toFixed(2)}（${step.fallbackReason ?? '步级契约失败'}）`;
          if (wasActive) newlyPruned.push(key);
        }
      }

      if (step.verified) {
        const winKey = this.edgeKey(step.expertId, targetNode);
        this.registerEdge(step.expertId, targetNode, 0.5);
        const winEdge = this.edges.get(winKey)!;
        winEdge.transfersAttempted += 1;
        winEdge.transfersAccepted += 1;
        const reward = 0.88;
        const posAlpha = Math.min(alpha, 0.2);
        winEdge.weight = Number(((1 - posAlpha) * winEdge.weight + posAlpha * reward).toFixed(4));
        winEdge.avgUtility = Number(
          (
            (winEdge.avgUtility * (winEdge.transfersAttempted - 1) + reward) /
            winEdge.transfersAttempted
          ).toFixed(4)
        );
        winEdge.lastUpdated = nowIso;
      }
    }

    return newlyPruned;
  }

  public applyCotTracesToGraph(traces: ReasoningTrace[]): string[] {
    const pruned: string[] = [];
    for (const tr of traces) {
      pruned.push(...this.recordCotStepFeedback(tr));
    }
    return pruned;
  }

  public transferKnowledge(params: {
    sourceExpertId: string;
    targetExpertId: string;
    queryInputs?: UnlabeledInput[];
    parentPacket?: KnowledgePacket | null;
    customPacket?: KnowledgePacket;
  }): { packet: KnowledgePacket; report: TransferReport } {
    const source = this.getExpert(params.sourceExpertId);
    const target = this.getExpert(params.targetExpertId);

    const packet =
      params.customPacket ??
      source.emitKnowledgePacket({
        targetExpertId: target.expertId,
        taskLabel: this.config.taskLabel,
        queryInputs: params.queryInputs ?? this.datasets.transferQueryAB,
        maxHops: this.config.maxHops,
        parentPacket: params.parentPacket ?? null,
      });

    this.packets.push(packet);

    const report = target.receiveAndLearn(packet, {
      newTaskHoldout: this.datasets.independentHoldout,
      oldTaskHoldout: this.getOldTaskHoldoutFor(target.expertId),
      epochs: this.config.studentTransferEpochs,
      replayEnabled: this.config.replayEnabled,
      replayRatio: this.config.replayRatio,
      maxForgettingRatio: this.config.maxForgettingRatio,
      forgettingAbsTolerance: this.config.forgettingAbsTolerance,
      minImprovementRatio: this.config.minImprovementRatio,
      lrDecay: this.config.lrDecay,
      seed: this.config.seed + this.reports.length * 19 + 77,
    });

    this.reports.push(report);
    this.updateEdgeEma(packet.sourceExpertId, target.expertId, report);

    return { packet, report };
  }

  public runMultiHopPropagation(): {
    hop1: { packet: KnowledgePacket; report: TransferReport };
    hop2: { packet: KnowledgePacket; report: TransferReport } | null;
  } {
    if (!this.baselineTrained) {
      this.trainBaselines();
    }

    const hop1 = this.transferKnowledge({
      sourceExpertId: 'network_A',
      targetExpertId: 'network_B',
      queryInputs: this.datasets.transferQueryAB,
      parentPacket: null,
    });

    if (hop1.report.outcome !== 'ACCEPTED') {
      return { hop1, hop2: null };
    }

    const hop2 = this.transferKnowledge({
      sourceExpertId: 'network_B',
      targetExpertId: 'network_C',
      queryInputs: this.datasets.transferQueryBC,
      parentPacket: hop1.packet,
    });

    return { hop1, hop2 };
  }

  public injectPoisonedTransfer(targetExpertId = 'network_B'): {
    packet: KnowledgePacket;
    report: TransferReport;
  } {
    if (!this.baselineTrained) {
      this.trainBaselines();
    }
    const packet = buildPoisonedPacket(
      'network_A',
      targetExpertId,
      this.config.taskLabel,
      this.datasets.transferQueryAB,
      this.config.maxHops
    );
    return this.transferKnowledge({
      sourceExpertId: 'network_A',
      targetExpertId,
      customPacket: packet,
    });
  }

  /**
   * MNS 0.4 Dynamic Communication & Edge Pruning:
   * Registers an uncalibrated/noisy candidate expert network_D -> network_C (initial w=0.32),
   * evaluates candidate routes, prunes low-utility degraded links (< pruneThreshold),
   * and dynamically routes to the highest-utility active teacher without hardcoding A->B->C.
   */
  public registerDynamicCandidateAndRoute(targetExpertId = 'network_C'): DynamicRouteDecision {
    if (!this.baselineTrained) {
      this.trainBaselines();
    }

    if (!this.experts.has('network_D')) {
      const noisyD = new ExpertNetwork({
        expertId: 'network_D',
        role: 'candidate_unreliable',
        primaryTask: this.config.taskLabel,
        oldTask: null,
        layerSizes: [2, 32, 32, 1],
        seed: this.config.seed + 404,
      });
      const noisySamples = buildNoisyCandidateSamples(this.config.taskLabel, this.config.seed);
      noisyD.trainLocal(noisySamples, 30, 0.014, this.config.seed + 44, undefined, this.config.lrDecay);
      this.experts.set('network_D', noisyD);
    }

    // Ensure candidate edges exist
    this.registerEdge('network_D', targetExpertId, 0.32);
    this.registerEdge('network_A', targetExpertId, 0.48);

    const prunedEdges: string[] = [];

    // Probe unproven candidate network_D -> target if still active
    const dEdge = this.edges.get(this.edgeKey('network_D', targetExpertId));
    if (dEdge && dEdge.active && dEdge.transfersAttempted === 0) {
      const probe = this.transferKnowledge({
        sourceExpertId: 'network_D',
        targetExpertId,
        queryInputs: this.datasets.transferQueryBC,
      });
      if (probe.report.outcome !== 'ACCEPTED' && !dEdge.active) {
        prunedEdges.push(`network_D->${targetExpertId}`);
      }
    }

    // Score remaining active incoming edges to targetExpertId
    const incoming = Array.from(this.edges.values()).filter((e) => e.to === targetExpertId);
    const candidateScores: CandidateRouteScore[] = incoming.map((edge) => {
      const reliability =
        edge.transfersAttempted === 0
          ? 0.85
          : (edge.transfersAccepted + 0.5) / (edge.transfersAttempted + 1);
      const score = edge.active ? Number((edge.weight * reliability).toFixed(4)) : 0;
      return {
        sourceId: edge.from,
        edgeWeight: edge.weight,
        avgUtility: edge.avgUtility,
        score,
        active: edge.active,
        prunedReason: edge.prunedReason,
      };
    });

    candidateScores.sort((a, b) => b.score - a.score);
    const winner = candidateScores.find((c) => c.active);
    const selectedSourceId = winner ? winner.sourceId : 'network_A';

    // Find parent packet if routing through relay B
    const latestPacketForB = [...this.packets]
      .reverse()
      .find((p) => p.targetExpertId === selectedSourceId);

    const transferRes = this.transferKnowledge({
      sourceExpertId: selectedSourceId,
      targetExpertId,
      queryInputs: this.datasets.transferQueryBC,
      parentPacket: latestPacketForB ?? null,
    });

    const decision: DynamicRouteDecision = {
      timestamp: new Date().toISOString(),
      targetExpertId,
      selectedSourceId,
      outcome: transferRes.report.outcome,
      prunedEdges,
      candidateScores,
      summary: `已剪枝低效边 [${prunedEdges.length > 0 ? prunedEdges.join(', ') : '无新增'}]，动态选择最优教师 ${selectedSourceId} → ${targetExpertId}（结果：${transferRes.report.outcome}）`,
    };
    this.routeDecisions.push(decision);
    return decision;
  }

  /**
   * MNS 0.4 Automatic Expert Composition & Collaboration Gain Evaluation:
   * Calibrates competence gating weights on a small calibration split (never touching holdout),
   * then evaluates Best Single Expert vs Automatically Composed Multi-Expert System
   * on the disjoint 900-sample multi-domain holdout benchmark.
   */
  public evaluateCollaborationComposition(): CompositionReport {
    if (!this.baselineTrained) {
      this.trainBaselines();
    }

    const benchmark = buildCompositeBenchmark(this.config.taskLabel, this.config.seed);
    const activeExperts = ['network_A', 'network_B', 'network_C'].filter((id) =>
      this.experts.has(id)
    );

    // Partition calibration samples into 3 spatial clusters by x1 coordinate quantiles/regions
    // learned purely from calibration input distribution (no expert names hardcoded).
    const calClusters: Array<{ centroid: [number, number]; samples: Sample[] }> = [
      { centroid: [0, 0], samples: [] },
      { centroid: [0, 0], samples: [] },
      { centroid: [0, 0], samples: [] },
    ];
    const sortedCal = [...benchmark.calibration].sort((a, b) => a.x[0] - b.x[0]);
    const chunkSize = Math.ceil(sortedCal.length / 3);
    for (let c = 0; c < 3; c++) {
      const slice = sortedCal.slice(c * chunkSize, (c + 1) * chunkSize);
      calClusters[c].samples = slice;
      if (slice.length > 0) {
        const meanX1 = slice.reduce((acc, s) => acc + s.x[0], 0) / slice.length;
        const meanX2 = slice.reduce((acc, s) => acc + s.x[1], 0) / slice.length;
        calClusters[c].centroid = [meanX1, meanX2];
      }
    }

    // Compute competence softmax gating weights per cluster purely from calibration MSE
    const temperature = 0.04;
    const clusterGatingWeights: number[][] = calClusters.map((cluster) => {
      const mses = activeExperts.map((id) => this.getExpert(id).evaluateMse(cluster.samples));
      const minMse = Math.min(...mses);
      const exps = mses.map((m) => Math.exp(-(m - minMse) / temperature));
      const sumExp = exps.reduce((a, b) => a + b, 0);
      return exps.map((v) => v / Math.max(1e-12, sumExp));
    });

    const assignCluster = (x: [number, number]): number => {
      let bestIdx = 0;
      let bestDist = Infinity;
      for (let c = 0; c < calClusters.length; c++) {
        const dx = x[0] - calClusters[c].centroid[0];
        const dy = x[1] - calClusters[c].centroid[1];
        const dist = dx * dx + dy * dy;
        if (dist < bestDist) {
          bestDist = dist;
          bestIdx = c;
        }
      }
      return bestIdx;
    };

    // Single expert holdout MSE on full composite holdout
    const singleMses = activeExperts.map((id) => ({
      id,
      mse: this.getExpert(id).evaluateMse(benchmark.holdout),
    }));
    singleMses.sort((a, b) => a.mse - b.mse);
    const bestSingleExpertId = singleMses[0].id;
    const bestSingleMse = singleMses[0].mse;

    // Evaluate Composed Multi-Expert predictions on disjoint holdout
    let totalComposedSqErr = 0;
    const weightSums = new Array<number>(activeExperts.length).fill(0);

    for (const s of benchmark.holdout) {
      const cIdx = assignCluster(s.x);
      const weights = clusterGatingWeights[cIdx];
      let yComposed = 0;
      for (let i = 0; i < activeExperts.length; i++) {
        yComposed += weights[i] * this.getExpert(activeExperts[i]).predict(s.x);
        weightSums[i] += weights[i];
      }
      const err = yComposed - s.y;
      totalComposedSqErr += err * err;
    }

    const composedMse = totalComposedSqErr / benchmark.holdout.length;
    const collaborationGainPct =
      bestSingleMse > 0 ? ((bestSingleMse - composedMse) / bestSingleMse) * 100 : 0;

    // Regime breakdown
    const regimeBreakdown: RegimeBreakdown[] = benchmark.regimes.map((reg) => {
      let regSqErr = 0;
      const regWeightSums = new Array<number>(activeExperts.length).fill(0);
      for (const s of reg.samples) {
        const cIdx = assignCluster(s.x);
        const weights = clusterGatingWeights[cIdx];
        let yComp = 0;
        for (let i = 0; i < activeExperts.length; i++) {
          yComp += weights[i] * this.getExpert(activeExperts[i]).predict(s.x);
          regWeightSums[i] += weights[i];
        }
        const err = yComp - s.y;
        regSqErr += err * err;
      }

      let maxExpertIdx = 0;
      for (let i = 1; i < regWeightSums.length; i++) {
        if (regWeightSums[i] > regWeightSums[maxExpertIdx]) maxExpertIdx = i;
      }
      const regSingleBest = Math.min(
        ...activeExperts.map((id) => this.getExpert(id).evaluateMse(reg.samples))
      );

      return {
        regimeLabel: reg.label,
        assignedExpertId: activeExperts[maxExpertIdx],
        assignedWeight: regWeightSums[maxExpertIdx] / Math.max(1, reg.samples.length),
        composedMse: regSqErr / Math.max(1, reg.samples.length),
        bestSingleMse: regSingleBest,
        sampleCount: reg.samples.length,
      };
    });

    const contributions: ExpertContribution[] = activeExperts.map((id, i) => ({
      expertId: id,
      singleHoldoutMse: this.getExpert(id).evaluateMse(benchmark.holdout),
      avgGatingWeight: weightSums[i] / benchmark.holdout.length,
      dominantRegimes: regimeBreakdown.filter((r) => r.assignedExpertId === id).length,
    }));

    const report: CompositionReport = {
      timestamp: new Date().toISOString(),
      evaluationSamples: benchmark.holdout.length,
      bestSingleExpertId,
      bestSingleMse,
      composedMse,
      collaborationGainPct,
      positiveGain: composedMse < bestSingleMse,
      contributions,
      regimeBreakdown,
    };
    this.lastComposition = report;
    return report;
  }

  public getRouteDecisions(): DynamicRouteDecision[] {
    return [...this.routeDecisions];
  }

  public getLastCompositionReport(): CompositionReport | null {
    return this.lastComposition;
  }

  public getLastJointInferenceReport(): JointInferenceReport | null {
    return this.lastJointInference;
  }

  public getInferenceEngine(): MultiExpertInferenceEngine | null {
    return this.inferenceEngine;
  }

  public buildInferenceEngine(
    calibrationSamples?: Sample[],
    options: { numClusters?: number; expertIds?: string[] } = {}
  ): MultiExpertInferenceEngine {
    if (!this.baselineTrained) {
      this.trainBaselines();
    }
    const selectedIds =
      options.expertIds ??
      ['network_A', 'network_B', 'network_C'].filter((id) => this.experts.has(id));
    const experts = selectedIds.map((id) => this.getExpert(id));
    const contract = defaultOutputContract(this.config.taskLabel);
    const engine = new MultiExpertInferenceEngine(experts, contract, {
      numClusters: options.numClusters ?? 3,
      seed: this.config.seed,
    });
    const calData =
      calibrationSamples ??
      buildCompositeBenchmark(this.config.taskLabel, this.config.seed).calibration;
    engine.calibrate(calData);
    this.inferenceEngine = engine;
    return engine;
  }

  public predictJoint(
    x: [number, number],
    strategy: InferenceStrategy = 'soft_gating'
  ): InferencePrediction {
    if (!this.inferenceEngine || !this.inferenceEngine.isCalibrated()) {
      this.buildInferenceEngine();
    }
    return this.inferenceEngine!.predict(x, strategy);
  }

  public evaluateJointInference(
    options: {
      benchmarkMode?: 'disjoint_3regime' | 'boundary_blend';
      numClusters?: number;
      strategies?: InferenceStrategy[];
    } = {}
  ): JointInferenceReport {
    if (!this.baselineTrained) {
      this.trainBaselines();
    }
    const mode = options.benchmarkMode ?? 'disjoint_3regime';
    const benchmark =
      mode === 'boundary_blend'
        ? buildOverlappingCompositeBenchmark(this.config.taskLabel, this.config.seed)
        : buildCompositeBenchmark(this.config.taskLabel, this.config.seed);
    const k = options.numClusters ?? (mode === 'boundary_blend' ? 5 : 3);
    const engine = this.buildInferenceEngine(benchmark.calibration, { numClusters: k });
    const report = engine.evaluateAllStrategies(
      benchmark.holdout,
      benchmark.regimes,
      mode,
      options.strategies ?? ALL_INFERENCE_STRATEGIES
    );
    this.lastJointInference = report;
    return report;
  }

  public getExpertSummaries(): ExpertSummary[] {
    return Array.from(this.experts.keys()).map((id) => {
      const expert = this.getExpert(id);
      return expert.getSummary(
        this.datasets.independentHoldout,
        this.getOldTaskHoldoutFor(id)
      );
    });
  }

  public getConnections(): ConnectionEdge[] {
    return Array.from(this.edges.values());
  }

  public exportConnectionsJson(): string {
    return JSON.stringify(this.getConnections(), null, 2);
  }

  public getPackets(): KnowledgePacket[] {
    return [...this.packets];
  }

  public getReports(): TransferReport[] {
    return [...this.reports];
  }

  public getHoldoutParitySample(
    expertId: string,
    limit = 160
  ): Array<{ actual: number; predicted: number }> {
    const expert = this.getExpert(expertId);
    const holdout = this.datasets.independentHoldout;
    const step = Math.max(1, Math.floor(holdout.length / limit));
    const points: Array<{ actual: number; predicted: number }> = [];
    for (let i = 0; i < holdout.length && points.length < limit; i += step) {
      points.push({
        actual: holdout[i].y,
        predicted: expert.predict(holdout[i].x),
      });
    }
    return points;
  }
}
