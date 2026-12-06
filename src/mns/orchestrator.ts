import { buildDatasetBundle, buildPoisonedPacket } from './datasets';
import { ExpertNetwork } from './expert';
import {
  ConnectionEdge,
  DatasetBundle,
  EpochMetric,
  ExpertSummary,
  KnowledgePacket,
  MnsConfig,
  Sample,
  TransferReport,
  UnlabeledInput,
} from './types';

export const DEFAULT_MNS_CONFIG: MnsConfig = {
  taskLabel: 'multiply',
  seed: 202603,
  teacherEpochs: 75,
  studentTransferEpochs: 55,
  replayEnabled: true,
  replayRatio: 0.3,
  maxForgettingRatio: 0.6,
  forgettingAbsTolerance: 0.008,
  minImprovementRatio: 0.1,
  maxHops: 3,
  emaAlpha: 0.35,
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

  public isBaselineTrained(): boolean {
    return this.baselineTrained;
  }

  public getBaselineSummary(): BaselineTrainingSummary | null {
    return this.baselineSummary;
  }

  /**
   * Trains Teacher A on full task dataset, and initializes Students B & C
   * on their respective protected legacy tasks plus sparse local warm-start samples.
   */
  public trainBaselines(): BaselineTrainingSummary {
    const startMs = performance.now();
    const expertA = this.getExpert('network_A');
    const expertB = this.getExpert('network_B');
    const expertC = this.getExpert('network_C');

    // Train Teacher A on full target task
    const teacherCurve = expertA.trainLocal(
      this.datasets.teacherTrain,
      this.config.teacherEpochs,
      0.015,
      this.config.seed + 11,
      this.datasets.independentHoldout
    );

    // Train Student B on its legacy old task + sparse warm-start samples
    const bBaselineData: Sample[] = [
      ...this.datasets.studentBOldTrain,
      ...this.datasets.studentBWarmStart,
    ];
    expertB.trainLocal(bBaselineData, 50, 0.014, this.config.seed + 22);

    // Train Student C on its legacy old task + sparse warm-start samples
    const cBaselineData: Sample[] = [
      ...this.datasets.studentCOldTrain,
      ...this.datasets.studentCWarmStart,
    ];
    expertC.trainLocal(cBaselineData, 50, 0.014, this.config.seed + 33);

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
      reward = 0.05;
    } else {
      edge.transfersRejected += 1;
      reward = 0.0;
    }

    const alpha = this.config.emaAlpha;
    edge.weight = Number(((1 - alpha) * edge.weight + alpha * reward).toFixed(4));
    edge.lastUpdated = new Date().toISOString();
  }

  /**
   * Executes a single controlled knowledge transfer hop from sourceExpertId -> targetExpertId.
   */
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
      seed: this.config.seed + this.reports.length * 19 + 77,
    });

    this.reports.push(report);
    this.updateEdgeEma(packet.sourceExpertId, target.expertId, report);

    return { packet, report };
  }

  /**
   * Controlled Multi-Hop Propagation: A -> B -> C.
   * B must first validate & accept P1 before independently querying its own
   * updated parameters and repackaging P2 with continuous provenanceChain.
   */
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

  /**
   * Injects a poisoned packet from an external or degraded source to verify
   * MNS 0.3 automatic snapshot rollback without corrupting student weights.
   */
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

  public getExpertSummaries(): ExpertSummary[] {
    return ['network_A', 'network_B', 'network_C'].map((id) => {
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

  /**
   * Samples predicted vs ground-truth points on the independent holdout set
   * for visualization in the parity plot.
   */
  public getHoldoutParitySample(expertId: string, limit = 160): Array<{ actual: number; predicted: number }> {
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
