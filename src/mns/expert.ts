import { computePacketChecksum, freezeKnowledgePacket } from './crypto';
import { CpuMlp, MlpParametersSnapshot, createSeededRng } from './mlp';
import {
  EpochMetric,
  ExpertSummary,
  KnowledgePacket,
  ModelSnapshot,
  OldTaskId,
  PacketValidationResult,
  ProvenanceEntry,
  RejectionCode,
  Sample,
  TaskId,
  TransactionStats,
  TransferReport,
  UnlabeledInput,
  ValidationCheck,
} from './types';

export interface ExpertInitConfig {
  expertId: string;
  role: 'teacher' | 'student_relay' | 'student_leaf' | 'candidate_unreliable';
  primaryTask: string;
  oldTask: OldTaskId | null;
  layerSizes?: number[];
  seed?: number;
}

export interface ReceiveLearnOptions {
  newTaskHoldout: Sample[];
  oldTaskHoldout: Sample[] | null;
  epochs: number;
  replayEnabled: boolean;
  replayRatio: number;
  maxForgettingRatio: number;
  forgettingAbsTolerance: number;
  minImprovementRatio: number;
  lrDecay?: 'cosine' | 'constant';
  seed?: number;
  onEpochHook?: (epoch: number, trainLoss: number) => void;
}

export class ExpertNetwork {
  public readonly expertId: string;
  public readonly role: 'teacher' | 'student_relay' | 'student_leaf' | 'candidate_unreliable';
  public readonly primaryTask: string;
  public readonly oldTask: OldTaskId | null;

  // Strictly isolated internal model parameters (never mutated directly by peers)
  private mlp: CpuMlp;
  private modelVersion = 'v1.0.0';
  private versionMinor = 0;
  private versionPatch = 0;

  private knownTasks: Set<string> = new Set();
  private replayBuffer: Sample[] = [];
  private acceptedPacketIds: string[] = [];
  private packetCounter = 0;
  private txActive = false;
  private txStats: TransactionStats = {
    committed: 0,
    rolledBack: 0,
    rejected: 0,
    abortedExceptions: 0,
  };

  constructor(config: ExpertInitConfig) {
    this.expertId = config.expertId;
    this.role = config.role;
    this.primaryTask = config.primaryTask;
    this.oldTask = config.oldTask;
    this.mlp = new CpuMlp(config.layerSizes ?? [2, 32, 32, 1], config.seed ?? 42);
    if (config.oldTask) {
      this.knownTasks.add(config.oldTask);
    }
  }

  public getModelVersion(): string {
    return this.modelVersion;
  }

  public getInputDim(): number {
    return this.mlp.layerSizes[0];
  }

  public getOutputDim(): number {
    return this.mlp.layerSizes[this.mlp.layerSizes.length - 1];
  }

  public getArchitecture(): string {
    return this.mlp.layerSizes.join('-');
  }

  public getParameterCount(): number {
    return this.mlp.parameterCount;
  }

  public getReplayBufferSize(): number {
    return this.replayBuffer.length;
  }

  public getAcceptedPacketIds(): string[] {
    return [...this.acceptedPacketIds];
  }

  public getTransactionStats(): TransactionStats {
    return { ...this.txStats };
  }

  public loadOldTaskMemory(samples: Sample[]): void {
    this.replayBuffer = samples.map((s) => ({ x: [s.x[0], s.x[1]], y: s.y }));
  }

  public trainLocal(
    samples: ReadonlyArray<{ x: readonly number[]; y: number }>,
    epochs: number,
    learningRate = 0.014,
    seed = 1001,
    holdoutForCurve?: ReadonlyArray<{ x: readonly number[]; y: number }>,
    lrDecay: 'cosine' | 'constant' = 'cosine'
  ): EpochMetric[] {
    return this.mlp.fit(samples, {
      epochs,
      batchSize: 64,
      learningRate,
      lrDecay,
      seed,
      onEvaluateEpoch: holdoutForCurve
        ? (epoch) => {
            if (epoch === 1 || epoch === epochs || epoch % 10 === 0) {
              return { newTaskMse: this.mlp.evaluateMse(holdoutForCurve) };
            }
            return undefined;
          }
        : undefined,
    });
  }

  public predict(input: readonly number[]): number {
    return this.mlp.predict(input);
  }

  public evaluateMse(samples: ReadonlyArray<{ x: readonly number[]; y: number }>): number {
    return this.mlp.evaluateMse(samples);
  }

  public createSnapshot(): ModelSnapshot {
    const exported: MlpParametersSnapshot = this.mlp.exportParameters();
    return {
      weights: exported.weights,
      biases: exported.biases,
      modelVersion: this.modelVersion,
      knownTasks: Array.from(this.knownTasks),
      createdAt: new Date().toISOString(),
    };
  }

  public restoreSnapshot(snapshot: ModelSnapshot): void {
    this.mlp.importParameters({
      weights: snapshot.weights,
      biases: snapshot.biases,
    });
    this.modelVersion = snapshot.modelVersion;
    this.knownTasks = new Set(snapshot.knownTasks);
  }

  /**
   * Emits a new KnowledgePacket by querying THIS expert's own isolated model.
   * For multi-hop propagation (B -> C), parentPacket must be supplied so provenance is continuous.
   */
  public emitKnowledgePacket(params: {
    targetExpertId: string;
    taskLabel: TaskId;
    queryInputs: UnlabeledInput[];
    maxHops: number;
    parentPacket?: KnowledgePacket | null;
  }): KnowledgePacket {
    this.packetCounter += 1;
    const createdAt = new Date().toISOString();
    const packetId = `pkt_${this.expertId}_to_${params.targetExpertId}_${this.packetCounter}`;

    const parent = params.parentPacket ?? null;
    const hopCount = parent ? parent.hopCount + 1 : 1;
    const visitedExperts = parent
      ? Array.from(new Set([...parent.visitedExperts, this.expertId]))
      : [this.expertId];

    const samples: Sample[] = params.queryInputs.map((item) => ({
      x: [item.x[0], item.x[1]],
      y: this.mlp.predict(item.x),
    }));

    const basePayload = {
      packetId,
      sourceExpertId: this.expertId,
      targetExpertId: params.targetExpertId,
      modelVersion: this.modelVersion,
      parentKnowledgeId: parent ? parent.packetId : null,
      knowledgeType: 'pseudo_labels' as const,
      taskLabel: params.taskLabel,
      createdAt,
      hopCount,
      maxHops: parent ? Math.min(parent.maxHops, params.maxHops) : params.maxHops,
      visitedExperts,
      samples,
    };

    const checksum = computePacketChecksum(basePayload);

    const newEntry: ProvenanceEntry = {
      expertId: this.expertId,
      packetId,
      modelVersion: this.modelVersion,
      hop: hopCount,
      taskLabel: params.taskLabel,
      createdAt,
      checksum,
    };

    const provenanceChain: ProvenanceEntry[] = parent
      ? [...parent.provenanceChain, newEntry]
      : [newEntry];

    return freezeKnowledgePacket({
      ...basePayload,
      checksum,
      provenanceChain,
    });
  }

  /**
   * Validates incoming KnowledgePacket structure, recipient, numeric bounds,
   * duplicate rate, SHA-256 checksum integrity, and multi-hop loop/hop limits.
   */
  public validateKnowledgePacket(
    packet: KnowledgePacket,
    expectedTask?: TaskId
  ): PacketValidationResult {
    const checks: ValidationCheck[] = [];

    // 1. 收件人校验
    const recipientOk = packet.targetExpertId === this.expertId;
    checks.push({
      name: '收件人匹配',
      passed: recipientOk,
      detail: recipientOk
        ? `目标专家匹配 ${this.expertId}`
        : `预期收件人 ${this.expertId}，实际为 ${packet.targetExpertId}`,
      code: recipientOk ? null : 'RECIPIENT_MISMATCH',
    });

    // 2. 知识类型与任务匹配校验
    const typeOk =
      packet.knowledgeType === 'pseudo_labels' ||
      packet.knowledgeType === 'supervised_samples' ||
      packet.knowledgeType === 'reasoning_trace';
    const taskOk = expectedTask ? packet.taskLabel === expectedTask : Boolean(packet.taskLabel);
    checks.push({
      name: '知识类型与任务匹配',
      passed: typeOk && taskOk,
      detail:
        typeOk && taskOk
          ? `${packet.knowledgeType} · 任务 ${packet.taskLabel}`
          : `非法类型 (${packet.knowledgeType}) 或任务 (${packet.taskLabel})`,
      code: typeOk && taskOk ? null : 'INVALID_TYPE_OR_TASK',
    });

    // 3. 输入维度与样本数量校验
    const countOk = Array.isArray(packet.samples) && packet.samples.length >= 20 && packet.samples.length <= 10000;
    const dimOk =
      countOk &&
      packet.samples.every(
        (s) => Array.isArray(s.x) && s.x.length === 2 && typeof s.y === 'number'
      );
    checks.push({
      name: '输入结构与样本数',
      passed: countOk && dimOk,
      detail:
        countOk && dimOk
          ? `${packet.samples.length} 条有效二维样本`
          : `样本数量 (${packet.samples?.length ?? 0}) 或向量维度不合法`,
      code: countOk && dimOk ? null : 'INVALID_STRUCTURE',
    });

    // 4. 数值有效性及范围校验
    let finiteOk = dimOk;
    let rangeOk = dimOk;
    if (dimOk) {
      for (const s of packet.samples) {
        if (!Number.isFinite(s.x[0]) || !Number.isFinite(s.x[1]) || !Number.isFinite(s.y)) {
          finiteOk = false;
          break;
        }
        if (Math.abs(s.x[0]) > 1.25 || Math.abs(s.x[1]) > 1.25 || Math.abs(s.y) > 3.0) {
          rangeOk = false;
          break;
        }
      }
    }
    checks.push({
      name: '数值有效性及范围',
      passed: finiteOk && rangeOk,
      detail:
        finiteOk && rangeOk
          ? '输入均在 [-1.25, 1.25]，目标均在 [-3.0, 3.0]'
          : !finiteOk
            ? '包含 NaN 或 Infinity 非法数值'
            : '样本数值超出允许作用域边界',
      code: finiteOk && rangeOk ? null : 'INVALID_NUMERIC_OR_RANGE',
    });

    // 5. 重复样本比例校验
    let dupOk = false;
    let dupRatio = 1;
    if (dimOk && packet.samples.length > 0) {
      const seen = new Set<string>();
      for (const s of packet.samples) {
        seen.add(`${s.x[0].toFixed(5)}_${s.x[1].toFixed(5)}`);
      }
      dupRatio = 1 - seen.size / packet.samples.length;
      dupOk = dupRatio <= 0.15;
    }
    checks.push({
      name: '样本重复率检查',
      passed: dupOk,
      detail: `重复率 ${(dupRatio * 100).toFixed(2)}%（阈值 ≤ 15.00%）`,
      code: dupOk ? null : 'EXCESSIVE_DUPLICATES',
    });

    // 6. SHA-256 内容校验和完整性检查
    const recomputed = dimOk
      ? computePacketChecksum({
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
        })
      : '';
    const checksumOk = Boolean(recomputed) && recomputed === packet.checksum;
    checks.push({
      name: '内容校验和完整性',
      passed: checksumOk,
      detail: checksumOk
        ? `SHA-256 校验通过 (${packet.checksum.slice(0, 12)}...)`
        : '校验和不匹配 — 知识包内容已被修改或损坏',
      code: checksumOk ? null : 'CHECKSUM_MISMATCH',
    });

    // 7. 跳数上限与环路保护
    const hopLimitOk = packet.hopCount >= 1 && packet.hopCount <= packet.maxHops;
    const noCycleOk = !packet.visitedExperts.includes(this.expertId);
    const notDuplicatePacket = !this.acceptedPacketIds.includes(packet.packetId);
    const provenanceOk =
      Array.isArray(packet.provenanceChain) &&
      packet.provenanceChain.length === packet.hopCount &&
      (packet.hopCount === 1 ? packet.parentKnowledgeId === null : Boolean(packet.parentKnowledgeId));

    const guardOk = hopLimitOk && noCycleOk && notDuplicatePacket && provenanceOk;
    let guardCode: RejectionCode | null = null;
    if (!hopLimitOk) guardCode = 'HOP_LIMIT_EXCEEDED';
    else if (!noCycleOk) guardCode = 'ROUTING_CYCLE';
    else if (!notDuplicatePacket) guardCode = 'DUPLICATE_PACKET';
    else if (!provenanceOk) guardCode = 'INVALID_PROVENANCE';

    checks.push({
      name: '跳数限制与环路保护',
      passed: guardOk,
      detail: guardOk
        ? `第 ${packet.hopCount}/${packet.maxHops} 跳，无环路径 [${packet.visitedExperts.join(' -> ')}]`
        : !hopLimitOk
          ? `跳数 ${packet.hopCount} 超过上限 maxHops ${packet.maxHops}`
          : !noCycleOk
            ? `检测到路由环路：${this.expertId} 已在 visitedExperts 中`
            : !notDuplicatePacket
              ? `知识包 ${packet.packetId} 已处理过`
              : '来源链元数据不完整',
      code: guardCode,
    });

    // 8. 思维链轨迹完整性（仅 knowledgeType === 'reasoning_trace' 时强制校验）
    if (packet.knowledgeType === 'reasoning_trace') {
      const traces = packet.reasoningTraces;
      const tracesAligned =
        Array.isArray(traces) && traces.length === packet.samples.length && traces.length > 0;
      let stepsOk = tracesAligned;
      let consistencyOk = tracesAligned;
      if (tracesAligned && traces) {
        for (let i = 0; i < traces.length; i++) {
          const tr = traces[i];
          const samp = packet.samples[i];
          if (tr.steps.length < 2 || !tr.allStepsVerified) {
            stepsOk = false;
            break;
          }
          for (const st of tr.steps) {
            if (!Number.isFinite(st.finalValue) || Math.abs(st.finalValue) > 3.0) {
              stepsOk = false;
              break;
            }
          }
          if (!stepsOk) break;
          if (Math.abs(tr.finalOutput - samp.y) > 1e-4) {
            consistencyOk = false;
            break;
          }
        }
      }
      const traceOk = tracesAligned && stepsOk && consistencyOk;
      checks.push({
        name: '思维链轨迹完整性',
        passed: traceOk,
        detail: traceOk
          ? `${traces?.length ?? 0} 条已校验思维链轨迹（每条 ${traces?.[0]?.steps.length ?? 0} 步，终值与样本一致）`
          : !tracesAligned
            ? '思维链轨迹缺失或数量与样本数不匹配'
            : !stepsOk
              ? '存在未通过步级契约校验或数值越界的中间步骤'
              : '思维链终值与样本标签 y 不一致',
        code: traceOk ? null : 'INVALID_REASONING_TRACE',
      });
    }

    const failed = checks.find((c) => !c.passed);
    return {
      valid: !failed,
      checks,
      rejectionReason: failed ? `${failed.name}：${failed.detail}` : null,
      rejectionCode: failed ? (failed.code ?? null) : null,
    };
  }

  /**
   * MNS 0.3 Controlled Knowledge Assimilation:
   * 1) Validate packet
   * 2) Save model parameter snapshot
   * 3) Evaluate baseline MSE on independent new & old task holdout sets
   * 4) Mix incoming packet samples with local Replay memory
   * 5) Train isolated MLP parameters
   * 6) Re-evaluate holdout sets; accept only if new task improved & old task stays within threshold
   * 7) Otherwise automatically roll back to snapshot!
   */
  public receiveAndLearn(
    packet: KnowledgePacket,
    options: ReceiveLearnOptions
  ): TransferReport {
    const startMs = performance.now();
    if (this.txActive) {
      throw new Error(`Concurrent re-entrant transaction detected on expert ${this.expertId}`);
    }
    this.txActive = true;
    try {
      const validation = this.validateKnowledgePacket(packet);

      const newMseBefore = this.mlp.evaluateMse(options.newTaskHoldout);
      const oldMseBefore =
        options.oldTaskHoldout && options.oldTaskHoldout.length > 0
          ? this.mlp.evaluateMse(options.oldTaskHoldout)
          : null;

      if (!validation.valid) {
        this.txStats.rejected += 1;
        return {
          id: `rep_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
          timestamp: new Date().toISOString(),
          packetId: packet.packetId,
          parentKnowledgeId: packet.parentKnowledgeId,
          sourceExpertId: packet.sourceExpertId,
          targetExpertId: packet.targetExpertId,
          taskLabel: packet.taskLabel,
          hopCount: packet.hopCount,
          maxHops: packet.maxHops,
          provenanceChain: packet.provenanceChain,
          sampleCount: packet.samples?.length ?? 0,
          replaySampleCount: 0,
          replayRatio: options.replayEnabled ? options.replayRatio : 0,
          outcome: 'REJECTED_VALIDATION',
          validation,
          newTaskMseBefore: newMseBefore,
          newTaskMseAfter: newMseBefore,
          newTaskImprovementPct: 0,
          oldTaskMseBefore: oldMseBefore,
          oldTaskMseAfter: oldMseBefore,
          oldTaskDriftRatio: 0,
          rollbackReason: validation.rejectionReason,
          epochCurve: [],
          durationMs: Math.round(performance.now() - startMs),
        };
      }

      // MNS 0.6: Train exclusively on an isolated staging replica (never mutate live this.mlp)
      const stagingMlp = this.mlp.clone();

      const rng = createSeededRng(options.seed ?? 4242);
      const replaySamples: Sample[] = [];
      if (options.replayEnabled && this.replayBuffer.length > 0 && options.replayRatio > 0) {
        const targetReplayCount = Math.max(
          1,
          Math.round((packet.samples.length * options.replayRatio) / Math.max(0.05, 1 - options.replayRatio))
        );
        for (let i = 0; i < targetReplayCount; i++) {
          const pick = this.replayBuffer[Math.floor(rng() * this.replayBuffer.length)];
          replaySamples.push(pick);
        }
      }

      const mixedTrainData = [...packet.samples, ...replaySamples];

      let epochCurve: EpochMetric[];
      try {
        epochCurve = stagingMlp.fit(mixedTrainData, {
          epochs: options.epochs,
          batchSize: 64,
          learningRate: 0.012,
          lrDecay: options.lrDecay ?? 'cosine',
          seed: (options.seed ?? 4242) + 7,
          onEvaluateEpoch: (epoch, trainLoss) => {
            options.onEpochHook?.(epoch, trainLoss);
            if (epoch === 1 || epoch === options.epochs || epoch % 8 === 0) {
              return {
                newTaskMse: stagingMlp.evaluateMse(options.newTaskHoldout),
                oldTaskMse:
                  options.oldTaskHoldout && options.oldTaskHoldout.length > 0
                    ? stagingMlp.evaluateMse(options.oldTaskHoldout)
                    : undefined,
              };
            }
            return undefined;
          },
        });
      } catch (err) {
        this.txStats.abortedExceptions += 1;
        this.txStats.rolledBack += 1;
        const msg = err instanceof Error ? err.message : String(err);
        return {
          id: `rep_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
          timestamp: new Date().toISOString(),
          packetId: packet.packetId,
          parentKnowledgeId: packet.parentKnowledgeId,
          sourceExpertId: packet.sourceExpertId,
          targetExpertId: packet.targetExpertId,
          taskLabel: packet.taskLabel,
          hopCount: packet.hopCount,
          maxHops: packet.maxHops,
          provenanceChain: packet.provenanceChain,
          sampleCount: packet.samples.length,
          replaySampleCount: replaySamples.length,
          replayRatio: options.replayEnabled ? options.replayRatio : 0,
          outcome: 'ROLLED_BACK',
          validation,
          newTaskMseBefore: newMseBefore,
          newTaskMseAfter: newMseBefore,
          newTaskImprovementPct: 0,
          oldTaskMseBefore: oldMseBefore,
          oldTaskMseAfter: oldMseBefore,
          oldTaskDriftRatio: 0,
          rollbackReason: `训练中途异常中止（事务已回滚，主模型未受影响）：${msg}`,
          epochCurve: [],
          durationMs: Math.round(performance.now() - startMs),
        };
      }

      // Evaluate staging replica on independent holdouts
      const newMseAfter = stagingMlp.evaluateMse(options.newTaskHoldout);
      const oldMseAfter =
        options.oldTaskHoldout && options.oldTaskHoldout.length > 0
          ? stagingMlp.evaluateMse(options.oldTaskHoldout)
          : null;

      const newImprovementPct =
        newMseBefore > 0 ? ((newMseBefore - newMseAfter) / newMseBefore) * 100 : 0;

      const improvedEnough =
        newMseAfter <= newMseBefore * (1 - options.minImprovementRatio);

      let oldTaskWithinThreshold = true;
      let oldDriftRatio: number | null = null;
      if (oldMseBefore !== null && oldMseAfter !== null) {
        oldDriftRatio = oldMseBefore > 1e-9 ? (oldMseAfter - oldMseBefore) / oldMseBefore : 0;
        const allowedOldMse =
          oldMseBefore * (1 + options.maxForgettingRatio) + options.forgettingAbsTolerance;
        oldTaskWithinThreshold = oldMseAfter <= allowedOldMse;
      }

      if (!improvedEnough || !oldTaskWithinThreshold) {
        this.txStats.rolledBack += 1;
        const reasons: string[] = [];
        if (!improvedEnough) {
          reasons.push(
            `新任务 MSE 未达改善阈值 (${newMseBefore.toFixed(5)} -> ${newMseAfter.toFixed(5)})`
          );
        }
        if (!oldTaskWithinThreshold && oldMseBefore !== null && oldMseAfter !== null) {
          reasons.push(
            `旧任务遗忘幅度超过阈值 (${oldMseBefore.toFixed(5)} -> ${oldMseAfter.toFixed(5)})`
          );
        }

        return {
          id: `rep_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
          timestamp: new Date().toISOString(),
          packetId: packet.packetId,
          parentKnowledgeId: packet.parentKnowledgeId,
          sourceExpertId: packet.sourceExpertId,
          targetExpertId: packet.targetExpertId,
          taskLabel: packet.taskLabel,
          hopCount: packet.hopCount,
          maxHops: packet.maxHops,
          provenanceChain: packet.provenanceChain,
          sampleCount: packet.samples.length,
          replaySampleCount: replaySamples.length,
          replayRatio: options.replayEnabled ? options.replayRatio : 0,
          outcome: 'ROLLED_BACK',
          validation,
          newTaskMseBefore: newMseBefore,
          newTaskMseAfter: newMseAfter,
          newTaskImprovementPct: newImprovementPct,
          oldTaskMseBefore: oldMseBefore,
          oldTaskMseAfter: oldMseAfter,
          oldTaskDriftRatio: oldDriftRatio,
          rollbackReason: reasons.join('; '),
          epochCurve,
          durationMs: Math.round(performance.now() - startMs),
        };
      }

      // Atomic commit of verified staging replica
      this.mlp = stagingMlp;
      this.versionMinor += 1;
      this.versionPatch = 0;
      this.modelVersion = `v1.${this.versionMinor}.${this.versionPatch}`;
      this.knownTasks.add(packet.taskLabel);
      this.acceptedPacketIds.push(packet.packetId);
      this.txStats.committed += 1;

      return {
        id: `rep_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
        timestamp: new Date().toISOString(),
        packetId: packet.packetId,
        parentKnowledgeId: packet.parentKnowledgeId,
        sourceExpertId: packet.sourceExpertId,
        targetExpertId: packet.targetExpertId,
        taskLabel: packet.taskLabel,
        hopCount: packet.hopCount,
        maxHops: packet.maxHops,
        provenanceChain: packet.provenanceChain,
        sampleCount: packet.samples.length,
        replaySampleCount: replaySamples.length,
        replayRatio: options.replayEnabled ? options.replayRatio : 0,
        outcome: 'ACCEPTED',
        validation,
        newTaskMseBefore: newMseBefore,
        newTaskMseAfter: newMseAfter,
        newTaskImprovementPct: newImprovementPct,
        oldTaskMseBefore: oldMseBefore,
        oldTaskMseAfter: oldMseAfter,
        oldTaskDriftRatio: oldDriftRatio,
        rollbackReason: null,
        epochCurve,
        durationMs: Math.round(performance.now() - startMs),
      };
    } finally {
      this.txActive = false;
    }
  }

  public getSummary(
    newTaskHoldout: Sample[] | null,
    oldTaskHoldout: Sample[] | null
  ): ExpertSummary {
    return {
      expertId: this.expertId,
      role: this.role,
      modelVersion: this.modelVersion,
      architecture: this.getArchitecture(),
      parameterCount: this.getParameterCount(),
      primaryTask: this.primaryTask,
      oldTask: this.oldTask,
      replayBufferSize: this.replayBuffer.length,
      newTaskHoldoutMse: newTaskHoldout ? this.mlp.evaluateMse(newTaskHoldout) : null,
      oldTaskHoldoutMse: oldTaskHoldout ? this.mlp.evaluateMse(oldTaskHoldout) : null,
      acceptedPackets: [...this.acceptedPacketIds],
    };
  }
}
