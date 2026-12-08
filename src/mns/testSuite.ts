import { buildAddressBundle, restoreAddressBundle } from './addressBundle';
import { AddressCotExecutor } from './addressCot';
import {
  buildM2AddressDataset,
  evaluateM2ByGroup,
  hasIllegalBioesSequence,
} from './addressDataset';
import { AddressMultiExpertEngine } from './addressEnsemble';
import { loadAddressGazetteer } from './addressGazetteer';
import {
  AddressCotEmaOrchestrator,
  AddressTransferGuard,
  buildPoisonedSequencePacket,
  emitCotSequenceKnowledgePacket,
} from './addressLifecycle';
import {
  TrustedKeyRegistry,
  ed25519PublicKey,
  ed25519Sign,
  ed25519Verify,
  hexToBytes,
  bytesToHex,
  keyPairFromDeterministicLabel,
  signKnowledgePacket,
  verifyKnowledgePacketSignature,
} from './ed25519Auth';
import {
  bioesToSpans,
  detectScriptProfile,
  evaluateAddressPredictions,
  spansToBioes,
  tokenizeAddress,
} from './addressSchema';
import {
  AddressSequenceTagger,
  buildM1StarterAddressCorpus,
  emitSequenceKnowledgePacket,
  isLegalBioesEnd,
  isLegalBioesStart,
  isLegalBioesTransition,
  viterbiDecodeBioes,
} from './addressTagger';
import { computePacketChecksum } from './crypto';
import {
  ChainExecutor,
  runCotDistillationAblation,
  runCotEdgeFeedbackAblation,
  runHierarchicalCotAblation,
  runSelfRefineCotAblation,
} from './cot';
import {
  buildCompositeBenchmark,
  buildDatasetBundle,
  buildOverlappingCompositeBenchmark,
  buildPoisonedPacket,
} from './datasets';
import { ExpertNetwork } from './expert';
import {
  MultiExpertInferenceEngine,
  countCoordinateOverlap,
  defaultOutputContract,
} from './inference';
import { CentralOrchestrator } from './orchestrator';
import { KnowledgePacket, StepContract, TestCaseResult } from './types';

function measureTest(
  id: string,
  name: string,
  category: string,
  fn: () => { passed: boolean; expected: string; actual: string; detail: string }
): TestCaseResult {
  const start = performance.now();
  try {
    const res = fn();
    return {
      id,
      name,
      category,
      passed: res.passed,
      durationMs: Math.round(performance.now() - start),
      expected: res.expected,
      actual: res.actual,
      detail: res.detail,
    };
  } catch (err) {
    return {
      id,
      name,
      category,
      passed: false,
      durationMs: Math.round(performance.now() - start),
      expected: '无运行时异常',
      actual: err instanceof Error ? err.message : String(err),
      detail: '测试执行期间抛出了未预期异常。',
    };
  }
}

export function buildMnsTestTasks(): Array<{ id: string; name: string; run: () => TestCaseResult }> {
  let baseOrch: CentralOrchestrator | null = null;
  let baseTeacherHoldoutMse = 0;

  const ensureBase = () => {
    if (!baseOrch) {
      baseOrch = new CentralOrchestrator({
        taskLabel: 'multiply',
        seed: 202603,
        teacherEpochs: 70,
        studentTransferEpochs: 50,
        replayEnabled: true,
        replayRatio: 0.3,
      });
      const summary = baseOrch.trainBaselines();
      baseTeacherHoldoutMse = summary.teacherHoldoutMse;
    }
    return baseOrch;
  };

  return [
    {
      id: 'test_valid_packet_accepted',
      name: '合法 KnowledgePacket 可被接受并显著降低学生 B 留出集误差',
      run: () =>
        measureTest(
          'test_valid_packet_accepted',
          '合法 KnowledgePacket 可被接受并显著降低学生 B 留出集误差',
          '校验与迁移',
          () => {
            const orch = new CentralOrchestrator({
              taskLabel: 'multiply',
              seed: 202603,
              teacherEpochs: 70,
              studentTransferEpochs: 50,
              replayEnabled: true,
              replayRatio: 0.3,
            });
            orch.trainBaselines();
            const { packet, report } = orch.transferKnowledge({
              sourceExpertId: 'network_A',
              targetExpertId: 'network_B',
              queryInputs: orch.datasets.transferQueryAB,
            });
            const passed =
              report.validation.valid &&
              report.outcome === 'ACCEPTED' &&
              report.newTaskMseAfter < 0.005 &&
              report.newTaskImprovementPct > 90 &&
              packet.checksum.length === 64;

            return {
              passed,
              expected: '结果=ACCEPTED，留出集 MSE < 0.005，改善幅度 > 90%',
              actual: `结果=${report.outcome}，MSE=${report.newTaskMseBefore.toFixed(5)} -> ${report.newTaskMseAfter.toFixed(5)} (${report.newTaskImprovementPct.toFixed(2)}%)`,
              detail: `知识包 ${packet.packetId} 携带 ${packet.samples.length} 条伪标签，全部 7 项接收端校验通过。`,
            };
          }
        ),
    },
    {
      id: 'test_wrong_recipient_rejected',
      name: '错误收件人的知识包被拒绝且不修改学生参数',
      run: () =>
        measureTest(
          'test_wrong_recipient_rejected',
          '错误收件人的知识包被拒绝且不修改学生参数',
          '安全与校验',
          () => {
            const orch = ensureBase();
            const expertA = orch.getExpert('network_A');
            const expertB = orch.getExpert('network_B');
            const beforeMse = expertB.evaluateMse(orch.datasets.independentHoldout);
            const wrongTargetPacket = expertA.emitKnowledgePacket({
              targetExpertId: 'network_C',
              taskLabel: 'multiply',
              queryInputs: orch.datasets.transferQueryAB.slice(0, 100),
              maxHops: 3,
            });

            const report = expertB.receiveAndLearn(wrongTargetPacket, {
              newTaskHoldout: orch.datasets.independentHoldout,
              oldTaskHoldout: orch.datasets.studentBOldHoldout,
              epochs: 10,
              replayEnabled: true,
              replayRatio: 0.3,
              maxForgettingRatio: 0.6,
              forgettingAbsTolerance: 0.008,
              minImprovementRatio: 0.1,
            });
            const afterMse = expertB.evaluateMse(orch.datasets.independentHoldout);
            const passed =
              report.outcome === 'REJECTED_VALIDATION' &&
              !report.validation.valid &&
              Math.abs(beforeMse - afterMse) < 1e-12;

            return {
              passed,
              expected: '结果=REJECTED_VALIDATION，模型 MSE 保持完全不变',
              actual: `结果=${report.outcome}，原因="${report.validation.rejectionReason}"`,
              detail: '在快照与训练前即拦截了收件人不匹配的知识包，模型权重未发生任何改变。',
            };
          }
        ),
    },
    {
      id: 'test_corrupted_packets_rejected',
      name: 'NaN、越界、重复样本及篡改校验和的非法知识包被全部拒绝',
      run: () =>
        measureTest(
          'test_corrupted_packets_rejected',
          'NaN、越界、重复样本及篡改校验和的非法知识包被全部拒绝',
          '安全与校验',
          () => {
            const orch = ensureBase();
            const expertA = orch.getExpert('network_A');
            const expertB = orch.getExpert('network_B');
            const validBase = expertA.emitKnowledgePacket({
              targetExpertId: 'network_B',
              taskLabel: 'multiply',
              queryInputs: orch.datasets.transferQueryAB.slice(0, 80),
              maxHops: 3,
            });

            type MutablePacket = {
              -readonly [K in keyof KnowledgePacket]: K extends 'samples'
                ? Array<{ x: [number, number]; y: number }>
                : KnowledgePacket[K];
            };
            const makeVariant = (
              mutate: (p: MutablePacket) => void,
              recomputeHash = false
            ): KnowledgePacket => {
              const clone: MutablePacket = JSON.parse(JSON.stringify(validBase));
              mutate(clone);
              if (recomputeHash) {
                clone.checksum = computePacketChecksum({
                  packetId: clone.packetId,
                  sourceExpertId: clone.sourceExpertId,
                  targetExpertId: clone.targetExpertId,
                  modelVersion: clone.modelVersion,
                  parentKnowledgeId: clone.parentKnowledgeId,
                  knowledgeType: clone.knowledgeType,
                  taskLabel: clone.taskLabel,
                  createdAt: clone.createdAt,
                  hopCount: clone.hopCount,
                  maxHops: clone.maxHops,
                  visitedExperts: clone.visitedExperts,
                  samples: clone.samples,
                });
              }
              return clone;
            };

            const nanPacket = makeVariant((p) => {
              p.samples[0].y = Number.NaN;
            });
            const rangePacket = makeVariant((p) => {
              p.samples[0].x = [9.5, 0.2];
            }, true);
            const dupPacket = makeVariant((p) => {
              for (let i = 1; i < 40; i++) {
                p.samples[i] = { ...p.samples[0] };
              }
            }, true);
            const tamperedPacket = makeVariant((p) => {
              p.samples[5].y += 0.25;
            }, false);

            const checks = [nanPacket, rangePacket, dupPacket, tamperedPacket].map((pkt) =>
              expertB.validateKnowledgePacket(pkt)
            );
            const allRejected = checks.every((c) => !c.valid);

            return {
              passed: allRejected,
              expected: '4 类构造异常/篡改知识包全部被拒绝',
              actual: `已拦截 ${checks.filter((c) => !c.valid).length}/4 个非法知识包`,
              detail: checks.map((c) => c.rejectionReason).join(' | '),
            };
          }
        ),
    },
    {
      id: 'test_snapshot_rollback_on_degradation',
      name: '性能退化时自动回滚至学习前快照且参数位级一致',
      run: () =>
        measureTest(
          'test_snapshot_rollback_on_degradation',
          '性能退化时自动回滚至学习前快照且参数位级一致',
          '快照与回滚',
          () => {
            const orch = new CentralOrchestrator({
              taskLabel: 'multiply',
              seed: 202603,
              teacherEpochs: 60,
              studentTransferEpochs: 40,
              replayEnabled: true,
              replayRatio: 0.3,
            });
            orch.trainBaselines();
            const expertB = orch.getExpert('network_B');
            const versionBefore = expertB.getModelVersion();
            const probeBefore = expertB.predict([0.45, -0.65]);

            const poisoned = buildPoisonedPacket(
              'network_A',
              'network_B',
              'multiply',
              orch.datasets.transferQueryAB,
              3
            );

            const { report } = orch.transferKnowledge({
              sourceExpertId: 'network_A',
              targetExpertId: 'network_B',
              customPacket: poisoned,
            });

            const versionAfter = expertB.getModelVersion();
            const probeAfter = expertB.predict([0.45, -0.65]);
            const bitExactRestore = Math.abs(probeBefore - probeAfter) < 1e-12;
            const passed =
              report.outcome === 'ROLLED_BACK' &&
              versionBefore === versionAfter &&
              bitExactRestore;

            return {
              passed,
              expected: '结果=ROLLED_BACK，版本号不变，探针预测值完全还原',
              actual: `结果=${report.outcome}，版本=${versionBefore}->${versionAfter}，探针误差=${Math.abs(probeBefore - probeAfter).toExponential(2)}`,
              detail: report.rollbackReason ?? '快照恢复成功。',
            };
          }
        ),
    },
    {
      id: 'test_replay_protects_old_task',
      name: 'Replay 混合训练将旧任务遗忘控制在阈值以内（对比无 Replay 遗忘）',
      run: () =>
        measureTest(
          'test_replay_protects_old_task',
          'Replay 混合训练将旧任务遗忘控制在阈值以内（对比无 Replay 遗忘）',
          'Replay 遗忘保护',
          () => {
            const noReplayOrch = new CentralOrchestrator({
              taskLabel: 'multiply',
              seed: 202603,
              teacherEpochs: 65,
              studentTransferEpochs: 50,
              replayEnabled: false,
              replayRatio: 0,
            });
            noReplayOrch.trainBaselines();
            const noReplayRes = noReplayOrch.transferKnowledge({
              sourceExpertId: 'network_A',
              targetExpertId: 'network_B',
              queryInputs: noReplayOrch.datasets.transferQueryAB,
            });

            const replayOrch = new CentralOrchestrator({
              taskLabel: 'multiply',
              seed: 202603,
              teacherEpochs: 65,
              studentTransferEpochs: 50,
              replayEnabled: true,
              replayRatio: 0.3,
            });
            replayOrch.trainBaselines();
            const replayRes = replayOrch.transferKnowledge({
              sourceExpertId: 'network_A',
              targetExpertId: 'network_B',
              queryInputs: replayOrch.datasets.transferQueryAB,
            });

            const oldAfterReplay = replayRes.report.oldTaskMseAfter ?? 999;
            const oldBeforeReplay = replayRes.report.oldTaskMseBefore ?? 0;
            const newAfterReplay = replayRes.report.newTaskMseAfter;
            const passed =
              replayRes.report.outcome === 'ACCEPTED' &&
              newAfterReplay < 0.005 &&
              oldAfterReplay <= oldBeforeReplay * 1.6 + 0.008 &&
              noReplayRes.report.outcome === 'ROLLED_BACK';

            return {
              passed,
              expected: '开启 Replay 时接受更新且旧任务受控；关闭 Replay 时因遗忘超限触发回滚',
              actual: `开启 Replay：旧任务 ${oldBeforeReplay.toFixed(5)}->${oldAfterReplay.toFixed(5)}，新任务=${newAfterReplay.toFixed(5)} (${replayRes.report.outcome}) | 关闭 Replay：${noReplayRes.report.outcome}`,
              detail: `Replay 将 ${replayRes.report.replaySampleCount} 条旧任务记忆样本与 ${replayRes.report.sampleCount} 条新传入伪标签混合训练。`,
            };
          }
        ),
    },
    {
      id: 'test_multihop_provenance_chain',
      name: '受控多跳 A → B → C 传播保证来源链连续可追溯',
      run: () =>
        measureTest(
          'test_multihop_provenance_chain',
          '受控多跳 A → B → C 传播保证来源链连续可追溯',
          '多跳传播与溯源',
          () => {
            const orch = new CentralOrchestrator({
              taskLabel: 'multiply',
              seed: 202603,
              teacherEpochs: 75,
              studentTransferEpochs: 55,
              replayEnabled: true,
              replayRatio: 0.3,
              maxHops: 3,
            });
            orch.trainBaselines();
            const { hop1, hop2 } = orch.runMultiHopPropagation();

            const p1 = hop1.packet;
            const p2 = hop2?.packet ?? null;
            const r2 = hop2?.report ?? null;

            const chainContinuous =
              p2 !== null &&
              r2 !== null &&
              hop1.report.outcome === 'ACCEPTED' &&
              r2.outcome === 'ACCEPTED' &&
              p1.hopCount === 1 &&
              p1.parentKnowledgeId === null &&
              p2.hopCount === 2 &&
              p2.parentKnowledgeId === p1.packetId &&
              p2.provenanceChain.length === 2 &&
              p2.provenanceChain[0].expertId === 'network_A' &&
              p2.provenanceChain[0].packetId === p1.packetId &&
              p2.provenanceChain[1].expertId === 'network_B' &&
              p2.provenanceChain[1].packetId === p2.packetId &&
              r2.newTaskMseAfter < 0.008 &&
              (r2.oldTaskMseAfter ?? 999) < 0.015;

            return {
              passed: chainContinuous,
              expected: 'A→B→C 均被接受，parentKnowledgeId 连续，C 新任务 MSE < 0.008 且旧任务 < 0.015',
              actual:
                p2 && r2
                  ? `P1→P2 已链接 (${p1.packetId} -> ${p2.packetId})，C 新任务 MSE=${r2.newTaskMseAfter.toFixed(5)}，旧任务 MSE=${(r2.oldTaskMseAfter ?? 0).toFixed(5)}`
                  : '第 2 跳未执行',
              detail: p2
                ? `来源链：${p2.provenanceChain.map((e) => `${e.expertId}(第${e.hop}跳, ${e.modelVersion})`).join(' -> ')}`
                : '第 1 跳失败，未进入第 2 跳。',
            };
          }
        ),
    },
    {
      id: 'test_loop_and_max_hop_guard',
      name: '路由环路 (B → A) 与超过最大跳数 (> maxHops) 被强制拦截',
      run: () =>
        measureTest(
          'test_loop_and_max_hop_guard',
          '路由环路 (B → A) 与超过最大跳数 (> maxHops) 被强制拦截',
          '多跳传播与溯源',
          () => {
            const orch = ensureBase();
            const expertA = orch.getExpert('network_A');
            const expertB = orch.getExpert('network_B');
            const p1 = expertA.emitKnowledgePacket({
              targetExpertId: 'network_B',
              taskLabel: 'multiply',
              queryInputs: orch.datasets.transferQueryAB.slice(0, 60),
              maxHops: 2,
            });
            const cyclePacket = expertB.emitKnowledgePacket({
              targetExpertId: 'network_A',
              taskLabel: 'multiply',
              queryInputs: orch.datasets.transferQueryBC.slice(0, 60),
              maxHops: 2,
              parentPacket: p1,
            });
            const cycleValidation = expertA.validateKnowledgePacket(cyclePacket);

            const overflowPacket = expertB.emitKnowledgePacket({
              targetExpertId: 'network_C',
              taskLabel: 'multiply',
              queryInputs: orch.datasets.transferQueryBC.slice(0, 60),
              maxHops: 2,
              parentPacket: cyclePacket,
            });
            const expertC = orch.getExpert('network_C');
            const overflowValidation = expertC.validateKnowledgePacket(overflowPacket);

            const passed = !cycleValidation.valid && !overflowValidation.valid;

            return {
              passed,
              expected: '环路回传（A 已访问）与超跳数（3 > maxHops 2）均被拒绝',
              actual: `环路校验=${cycleValidation.valid}，超跳校验=${overflowValidation.valid}`,
              detail: `环路拦截：${cycleValidation.rejectionReason} | 超跳拦截：${overflowValidation.rejectionReason}`,
            };
          }
        ),
    },
    {
      id: 'test_holdout_disjoint_and_ema',
      name: '独立留出集与训练集零重叠，且协调器 EMA 连接权重正常更新',
      run: () =>
        measureTest(
          'test_holdout_disjoint_and_ema',
          '独立留出集与训练集零重叠，且协调器 EMA 连接权重正常更新',
          '数据隔离与协调器',
          () => {
            ensureBase();
            const bundle = buildDatasetBundle('multiply', 202603);
            const trainKeys = new Set(
              bundle.teacherTrain.map((s) => `${s.x[0].toFixed(6)},${s.x[1].toFixed(6)}`)
            );
            const overlap = bundle.independentHoldout.filter((s) =>
              trainKeys.has(`${s.x[0].toFixed(6)},${s.x[1].toFixed(6)}`)
            ).length;

            const orch = new CentralOrchestrator({ taskLabel: 'multiply', seed: 202603 });
            orch.trainBaselines();
            const initialEdge = orch
              .getConnections()
              .find((e) => e.from === 'network_A' && e.to === 'network_B');
            const initialWeight = initialEdge?.weight ?? 0;
            orch.runMultiHopPropagation();
            const updatedEdge = orch
              .getConnections()
              .find((e) => e.from === 'network_A' && e.to === 'network_B');
            const updatedWeight = updatedEdge?.weight ?? 0;
            const jsonExport = orch.exportConnectionsJson();

            const passed =
              overlap === 0 &&
              updatedWeight > initialWeight &&
              jsonExport.includes('network_A') &&
              baseTeacherHoldoutMse < 0.002;

            return {
              passed,
              expected: '留出集重叠=0，EMA 边权提升，连接图 JSON 导出有效',
              actual: `重叠数=${overlap}，边权=${initialWeight} -> ${updatedWeight}，教师留出集 MSE=${baseTeacherHoldoutMse.toFixed(6)}`,
              detail: `已比对 ${bundle.independentHoldout.length} 条留出测试样本与 ${bundle.teacherTrain.length} 条训练样本。`,
            };
          }
        ),
    },
    {
      id: 'test_cosine_lr_improves_convergence',
      name: '余弦学习率衰减压平后期震荡并提升教师/学生精度',
      run: () =>
        measureTest(
          'test_cosine_lr_improves_convergence',
          '余弦学习率衰减压平后期震荡并提升教师/学生精度',
          'MNS 0.4 优化与调度',
          () => {
            const cosOrch = new CentralOrchestrator({
              taskLabel: 'multiply',
              seed: 202603,
              teacherEpochs: 75,
              studentTransferEpochs: 60,
              lrDecay: 'cosine',
            });
            const cosBase = cosOrch.trainBaselines();
            const tailLosses = cosBase.teacherCurve.slice(-10).map((m) => m.trainLoss);
            const maxTail = Math.max(...tailLosses);

            const passed = cosBase.teacherHoldoutMse < 0.0005 && maxTail < 0.0004;
            return {
              passed,
              expected: '余弦调度下教师留出集 MSE < 0.0005 且尾轮训练损失尖峰 < 0.0004',
              actual: `教师留出集 MSE=${cosBase.teacherHoldoutMse.toFixed(6)}，末 10 轮最大损失=${maxTail.toFixed(6)}`,
              detail: 'Cosine Annealing 从 lr_max 平滑衰减至 0.12*lr_max，消除小批量过冲尖峰。',
            };
          }
        ),
    },
    {
      id: 'test_dynamic_routing_and_pruning',
      name: '动态通信图自动剪枝低收益噪声边并路由至最优教师',
      run: () =>
        measureTest(
          'test_dynamic_routing_and_pruning',
          '动态通信图自动剪枝低收益噪声边并路由至最优教师',
          'MNS 0.4 动态路由',
          () => {
            const orch = new CentralOrchestrator({
              taskLabel: 'multiply',
              seed: 202603,
              teacherEpochs: 70,
              studentTransferEpochs: 55,
              pruneThreshold: 0.25,
            });
            orch.trainBaselines();
            orch.runMultiHopPropagation();
            const decision = orch.registerDynamicCandidateAndRoute('network_C');
            const prunedD = orch
              .getConnections()
              .find((e) => e.from === 'network_D' && e.to === 'network_C');

            const passed =
              prunedD !== undefined &&
              !prunedD.active &&
              prunedD.weight < 0.25 &&
              decision.prunedEdges.includes('network_D->network_C') &&
              decision.selectedSourceId !== 'network_D' &&
              decision.outcome === 'ACCEPTED';

            return {
              passed,
              expected: 'network_D->network_C 被自动剪枝 (active=false)，路由选择最优有效教师并被接受',
              actual: `剪枝边=${decision.prunedEdges.join(',')} (w=${prunedD?.weight ?? 0})，最终选中=${decision.selectedSourceId} (${decision.outcome})`,
              detail: decision.summary,
            };
          }
        ),
    },
    {
      id: 'test_expert_composition_collaboration_gain',
      name: '自动专家组合在多域留出集上显著超越最佳单专家并产生正协作收益',
      run: () =>
        measureTest(
          'test_expert_composition_collaboration_gain',
          '自动专家组合在多域留出集上显著超越最佳单专家并产生正协作收益',
          'MNS 0.4 专家组合',
          () => {
            const orch = new CentralOrchestrator({
              taskLabel: 'multiply',
              seed: 202603,
              teacherEpochs: 70,
              studentTransferEpochs: 55,
            });
            orch.trainBaselines();
            orch.runMultiHopPropagation();
            const comp = orch.evaluateCollaborationComposition();

            const passed =
              comp.positiveGain &&
              comp.composedMse < 0.015 &&
              comp.collaborationGainPct > 80 &&
              comp.regimeBreakdown.length === 3;

            return {
              passed,
              expected: '正协作收益 > 80%，自动组合 MSE < 0.015 且优于最佳单专家',
              actual: `最佳单专家 ${comp.bestSingleExpertId} MSE=${comp.bestSingleMse.toFixed(5)} -> 组合 MSE=${comp.composedMse.toFixed(5)} (净收益 +${comp.collaborationGainPct.toFixed(2)}%)`,
              detail: comp.regimeBreakdown
                .map((r) => `${r.regimeLabel}->${r.assignedExpertId}(w=${r.assignedWeight.toFixed(2)})`)
                .join(' | '),
            };
          }
        ),
    },
    {
      id: 'test_output_contract_verification',
      name: '共享输出契约校验：合法专家放行、不匹配专家被拦截',
      run: () =>
        measureTest(
          'test_output_contract_verification',
          '共享输出契约校验：合法专家放行、不匹配专家被拦截',
          'MNS 0.5 输出契约',
          () => {
            const orch = new CentralOrchestrator({ taskLabel: 'multiply', seed: 202603 });
            const bm = buildCompositeBenchmark('multiply', 202603);
            const contract = defaultOutputContract('multiply');
            const validEngine = new MultiExpertInferenceEngine(
              [
                orch.getExpert('network_A'),
                orch.getExpert('network_B'),
                orch.getExpert('network_C'),
              ],
              contract,
              { seed: 202603 }
            );
            const validRes = validEngine.verifyOutputContract(bm.calibration);

            const badExpert = new ExpertNetwork({
              expertId: 'network_bad_contract',
              role: 'student_leaf',
              primaryTask: 'sin_cos_wave',
              oldTask: null,
              layerSizes: [2, 16, 1],
              seed: 999,
            });
            const badEngine = new MultiExpertInferenceEngine(
              [orch.getExpert('network_A'), badExpert],
              contract,
              { seed: 202603 }
            );
            const badRes = badEngine.verifyOutputContract(bm.calibration);
            let threw = false;
            try {
              badEngine.calibrate(bm.calibration);
            } catch {
              threw = true;
            }

            const passed = validRes.valid && !badRes.valid && threw;
            return {
              passed,
              expected: '合法专家通过契约校验，任务/维度不匹配专家校准时抛出异常',
              actual: `valid=${validRes.valid}, badValid=${badRes.valid}, calibrateThrew=${threw}`,
              detail: badRes.issues.join('; '),
            };
          }
        ),
    },
    {
      id: 'test_joint_inference_strategies_and_sparse_calls',
      name: 'MNS 0.5 联合推理策略对照（固定/软门控/Top-1/Top-2）与稀疏调用验证',
      run: () =>
        measureTest(
          'test_joint_inference_strategies_and_sparse_calls',
          'MNS 0.5 联合推理策略对照（固定/软门控/Top-1/Top-2）与稀疏调用验证',
          'MNS 0.5 联合推理',
          () => {
            const orch = new CentralOrchestrator({
              taskLabel: 'multiply',
              seed: 202603,
              teacherEpochs: 70,
              studentTransferEpochs: 55,
            });
            orch.trainBaselines();
            orch.runMultiHopPropagation();

            const bm = buildCompositeBenchmark('multiply', 202603);
            const overlap = countCoordinateOverlap(bm.calibration, bm.holdout);
            const report = orch.evaluateJointInference({ benchmarkMode: 'disjoint_3regime' });
            const byStrat = new Map(report.strategies.map((s) => [s.strategy, s]));

            const bestSingle = byStrat.get('best_single')!;
            const fixed = byStrat.get('fixed_weight')!;
            const soft = byStrat.get('soft_gating')!;
            const top1 = byStrat.get('top1_gating')!;
            const top2 = byStrat.get('top2_gating')!;

            const callsOk =
              Math.abs(bestSingle.avgExpertCalls - 1) < 1e-6 &&
              Math.abs(fixed.avgExpertCalls - 3) < 1e-6 &&
              Math.abs(soft.avgExpertCalls - 3) < 1e-6 &&
              Math.abs(top1.avgExpertCalls - 1) < 1e-6 &&
              Math.abs(top2.avgExpertCalls - 2) < 1e-6;

            const gainOk =
              soft.gainVsBestSinglePct > 85 &&
              top1.gainVsBestSinglePct > 85 &&
              top2.gainVsBestSinglePct > 85 &&
              soft.holdoutMse < 0.01 &&
              top1.holdoutMse < 0.01;

            const predTop1 = orch.predictJoint([0.5, -0.5], 'top1_gating');
            const predTop2 = orch.predictJoint([0.5, -0.5], 'top2_gating');
            const apiOk =
              predTop1.expertCalls === 1 &&
              predTop2.expertCalls === 2 &&
              Math.abs(predTop2.weights.reduce((a, b) => a + b, 0) - 1) < 1e-6;

            const passed = overlap === 0 && callsOk && gainOk && apiOk;
            return {
              passed,
              expected: '校准/留出零重叠，Top-1/Top-2 调用次数为 1/2，三种输入条件门控净收益 > 85%',
              actual: `soft=${soft.holdoutMse.toFixed(5)}(+${soft.gainVsBestSinglePct.toFixed(2)}%, 3 calls), top1=${top1.holdoutMse.toFixed(5)}(+${top1.gainVsBestSinglePct.toFixed(2)}%, 1 call), top2=${top2.holdoutMse.toFixed(5)}(+${top2.gainVsBestSinglePct.toFixed(2)}%, 2 calls)`,
              detail: `自动校准温度 T_soft=${report.selectedSoftTemperature}, overlap=${overlap}`,
            };
          }
        ),
    },
    {
      id: 'test_boundary_blend_joint_inference',
      name: '边界过渡混合域基准下输入条件门控稳定优于最佳单专家',
      run: () =>
        measureTest(
          'test_boundary_blend_joint_inference',
          '边界过渡混合域基准下输入条件门控稳定优于最佳单专家',
          'MNS 0.5 边界泛化',
          () => {
            const orch = new CentralOrchestrator({
              taskLabel: 'multiply',
              seed: 202603,
              teacherEpochs: 70,
              studentTransferEpochs: 55,
            });
            orch.trainBaselines();
            orch.runMultiHopPropagation();

            const bm = buildOverlappingCompositeBenchmark('multiply', 202603);
            const overlap = countCoordinateOverlap(bm.calibration, bm.holdout);
            const report = orch.evaluateJointInference({ benchmarkMode: 'boundary_blend' });
            const byStrat = new Map(report.strategies.map((s) => [s.strategy, s]));
            const soft = byStrat.get('soft_gating')!;
            const top2 = byStrat.get('top2_gating')!;

            const passed =
              overlap === 0 &&
              soft.regimeMetrics.length === 4 &&
              soft.gainVsBestSinglePct > 70 &&
              top2.gainVsBestSinglePct > 70;

            return {
              passed,
              expected: '4 个子域（含边界过渡混合域）下 soft_gating 与 top2_gating 净收益均 > 70%',
              actual: `soft=${soft.holdoutMse.toFixed(5)}(+${soft.gainVsBestSinglePct.toFixed(2)}%), top2=${top2.holdoutMse.toFixed(5)}(+${top2.gainVsBestSinglePct.toFixed(2)}%)`,
              detail: soft.regimeMetrics
                .map((r) => `${r.regimeLabel}:${r.mse.toFixed(4)}`)
                .join(' | '),
            };
          }
        ),
    },
    {
      id: 'test_cot_step_verification_and_backtracking',
      name: '结构化思维链步级契约校验、草稿残差叠加与越界自动回溯',
      run: () =>
        measureTest(
          'test_cot_step_verification_and_backtracking',
          '结构化思维链步级契约校验、草稿残差叠加与越界自动回溯',
          'CoT 推理链',
          () => {
            const c1: StepContract = {
              stepId: 'step_1',
              description: 'produce s1',
              inputKeys: ['x1', 'x2'],
              outputKey: 's1',
              valueRange: [-2.0, 2.0],
            };
            const c2: StepContract = {
              stepId: 'step_2',
              description: 'residual add',
              inputKeys: ['x1', 's1'],
              outputKey: 'y',
              valueRange: [-4.0, 4.0],
              combineWithKey: 's1',
            };
            const executor = new ChainExecutor('unit_test_chain', [
              {
                contract: c1,
                candidates: [
                  {
                    candidateId: 'bad_primary',
                    predictor: (v) => (v[0] > 0 ? 9.9 : v[0] * v[1]),
                  },
                  { candidateId: 'safe_fallback', predictor: (v) => v[0] * v[1] },
                ],
              },
              {
                contract: c2,
                candidates: [{ candidateId: 'delta_expert', predictor: (v) => 0.5 * v[0] }],
              },
            ]);

            const tOk = executor.run({ x1: -0.5, x2: 0.4 });
            const tBt = executor.run({ x1: 0.6, x2: 0.5 });

            const passed =
              tOk.allStepsVerified &&
              tOk.backtrackCount === 0 &&
              tOk.totalExpertCalls === 2 &&
              Math.abs(tOk.finalOutput - (-0.2 - 0.25)) < 1e-6 &&
              tBt.allStepsVerified &&
              tBt.backtrackCount === 1 &&
              tBt.totalExpertCalls === 3 &&
              tBt.steps[0].backtracked &&
              tBt.steps[0].expertId === 'safe_fallback' &&
              Math.abs(tBt.finalOutput - (0.3 + 0.3)) < 1e-6;

            return {
              passed,
              expected: '正常输入无回溯(2调用)；越界主候选被拦截并自动回溯至备选专家(3调用)',
              actual: `okCalls=${tOk.totalExpertCalls}(bt=${tOk.backtrackCount}), btCalls=${tBt.totalExpertCalls}(bt=${tBt.backtrackCount}, winner=${tBt.steps[0].expertId})`,
              detail: tBt.steps[0].fallbackReason ?? '无',
            };
          }
        ),
    },
    {
      id: 'test_hierarchical_cot_beats_direct',
      name: '分层 3 步复合思维链（Scheduled Sampling + 回溯）显著优于单步 Direct 基线',
      run: () =>
        measureTest(
          'test_hierarchical_cot_beats_direct',
          '分层 3 步复合思维链（Scheduled Sampling + 回溯）显著优于单步 Direct 基线',
          'CoT 消融基准',
          () => {
            const rep = runHierarchicalCotAblation({
              seed: 202603,
              e2eTrainCount: 200,
              holdoutCount: 500,
              specialistTrainCount: 600,
              epochs: 70,
            });
            const byM = new Map(rep.methods.map((m) => [m.method, m]));
            const direct = byM.get('direct_mlp')!;
            const deep = byM.get('direct_deep_mlp')!;
            const sched = byM.get('cot_scheduled')!;
            const fb = byM.get('cot_verified_fallback')!;

            const passed =
              sched.holdoutMse < direct.holdoutMse &&
              sched.holdoutMse < deep.holdoutMse &&
              sched.gainVsDirectPct > 50 &&
              fb.backtrackRatePct > 10 &&
              Math.abs(fb.holdoutMse - sched.holdoutMse) < 1e-5;

            return {
              passed,
              expected: 'cot_scheduled 显著优于 direct_mlp 与 direct_deep_mlp (>50%改善)，且越界回溯后精度完全恢复',
              actual: `direct=${direct.holdoutMse.toFixed(5)}, deep=${deep.holdoutMse.toFixed(5)}, cot_scheduled=${sched.holdoutMse.toFixed(5)}(+${sched.gainVsDirectPct.toFixed(2)}%), btRate=${fb.backtrackRatePct.toFixed(1)}%`,
              detail: `参数量：direct_deep=${deep.parameterCount} vs CoT总计=${sched.parameterCount}`,
            };
          }
        ),
    },
    {
      id: 'test_self_refine_cot_improves_draft_and_direct',
      name: '同数据 3 步迭代残差精修链（Self-Refinement CoT）优于初稿与 Direct 基线',
      run: () =>
        measureTest(
          'test_self_refine_cot_improves_draft_and_direct',
          '同数据 3 步迭代残差精修链（Self-Refinement CoT）优于初稿与 Direct 基线',
          'CoT 消融基准',
          () => {
            const rep = runSelfRefineCotAblation({
              seed: 202603,
              trainCount: 360,
              holdoutCount: 500,
              epochs: 70,
            });
            const byM = new Map(rep.methods.map((m) => [m.method, m]));
            const direct = byM.get('direct_mlp')!;
            const draft = byM.get('step2_draft_only')!;
            const refine = byM.get('cot_self_refine')!;

            const passed =
              refine.holdoutMse < draft.holdoutMse &&
              refine.holdoutMse < direct.holdoutMse &&
              rep.sampleTraces.length > 0 &&
              rep.sampleTraces[0].steps.length === 3;

            return {
              passed,
              expected: 'cot_self_refine 留出集 MSE 同时低于 step2_draft_only 与 direct_mlp',
              actual: `direct=${direct.holdoutMse.toFixed(5)} -> draft=${draft.holdoutMse.toFixed(5)} -> self_refine=${refine.holdoutMse.toFixed(5)} (+${refine.gainVsDirectPct.toFixed(2)}%)`,
              detail: `3 步显式轨迹：s1 -> y0 -> y0 + Δy（同 360 条样本，零外部数据）`,
            };
          }
        ),
    },
    {
      id: 'test_cot_trace_packet_distillation_and_tamper_guard',
      name: 'CoT 轨迹知识包蒸馏（reasoning_trace）优于终值伪标签，且篡改中间步被 SHA-256 拦截',
      run: () =>
        measureTest(
          'test_cot_trace_packet_distillation_and_tamper_guard',
          'CoT 轨迹知识包蒸馏（reasoning_trace）优于终值伪标签，且篡改中间步被 SHA-256 拦截',
          'CoT Phase 3 蒸馏',
          () => {
            const rep = runCotDistillationAblation({
              seed: 202603,
              queryCount: 300,
              holdoutCount: 500,
              epochs: 85,
              replayRatio: 0.45,
            });
            const byM = new Map(rep.methods.map((m) => [m.method, m]));
            const stPseudo = byM.get('student_pseudo_mlp')!;
            const stDeep = byM.get('student_pseudo_deep')!;
            const stCot = byM.get('student_cot_distill')!;

            const passed =
              rep.tamperedPacketRejected &&
              stCot.packetValid &&
              stCot.outcome === 'ACCEPTED' &&
              stCot.oldTaskProtected &&
              stCot.holdoutMse < stPseudo.holdoutMse &&
              stCot.holdoutMse < stDeep.holdoutMse &&
              stCot.gainVsPseudoPct > 40;

            return {
              passed,
              expected: '篡改轨迹包被拒绝，CoT 轨迹蒸馏 ACCEPTED 且同时优于 pseudo_mlp 与 pseudo_deep (>40%)，旧任务受保护',
              actual: `pseudo=${stPseudo.holdoutMse.toFixed(5)}, deep=${stDeep.holdoutMse.toFixed(5)} -> cot_distill=${stCot.holdoutMse.toFixed(5)}(+${stCot.gainVsPseudoPct.toFixed(2)}%), tamperBlocked=${rep.tamperedPacketRejected}`,
              detail: `旧任务 MSE=${stCot.oldTaskMseBefore?.toFixed(5)}->${stCot.oldTaskMseAfter?.toFixed(5)} | 拦截原因=${rep.tamperedRejectionReason ?? '无'}`,
            };
          }
        ),
    },
    {
      id: 'test_cot_backtrack_feeds_ema_and_prunes_faulty_edge',
      name: '思维链步级回溯失败联动协调器 EMA 边权，自动剪枝故障边使稳态回溯归零',
      run: () =>
        measureTest(
          'test_cot_backtrack_feeds_ema_and_prunes_faulty_edge',
          '思维链步级回溯失败联动协调器 EMA 边权，自动剪枝故障边使稳态回溯归零',
          'CoT Phase 3 闭环剪枝',
          () => {
            const rep = runCotEdgeFeedbackAblation({
              seed: 202603,
              probeCount: 30,
              steadyCount: 300,
              epochs: 70,
            });
            const passed =
              rep.prunedEdges.includes('expert_wave_faulty_primary->step_1_wave') &&
              rep.probeBacktrackRatePct > 0 &&
              rep.steadyBacktrackRatePct === 0 &&
              Math.abs(rep.steadyAvgCalls - 3.0) < 1e-4 &&
              rep.steadyMse < 0.008;

            return {
              passed,
              expected: '探测期剪除故障边 expert_wave_faulty_primary->step_1_wave，稳态期回溯率=0%、调用=3.00',
              actual: `pruned=[${rep.prunedEdges.join(',')}], bt=${rep.probeBacktrackRatePct.toFixed(1)}%->${rep.steadyBacktrackRatePct.toFixed(1)}%, calls=${rep.probeAvgCalls.toFixed(2)}->${rep.steadyAvgCalls.toFixed(2)}, steadyMSE=${rep.steadyMse.toFixed(5)}`,
              detail: rep.finalEdges
                .map((e) => `${e.from}->${e.to}:${e.active ? `w=${e.weight.toFixed(3)}` : `剪枝(${e.weight.toFixed(3)})`}`)
                .join(' | '),
            };
          }
        ),
    },
    {
      id: 'test_knowledge_packet_immutability',
      name: 'MNS 0.6 不可变知识包：顶层字段与嵌套样本均深度冻结禁止篡改',
      run: () =>
        measureTest(
          'test_knowledge_packet_immutability',
          'MNS 0.6 不可变知识包：顶层字段与嵌套样本均深度冻结禁止篡改',
          'MNS 0.6 协作可靠性',
          () => {
            const orch = ensureBase();
            const pkt = orch.getExpert('network_A').emitKnowledgePacket({
              targetExpertId: 'network_B',
              taskLabel: 'multiply',
              queryInputs: orch.datasets.transferQueryAB.slice(0, 40),
              maxHops: 3,
            });
            let fieldFrozen = false;
            let sampleFrozen = false;
            try {
              (pkt as unknown as Record<string, unknown>).checksum = '0'.repeat(64);
            } catch {
              fieldFrozen = true;
            }
            try {
              (pkt.samples as unknown as Array<unknown>)[0] = { x: [0, 0], y: 0 };
            } catch {
              sampleFrozen = true;
            }
            const passed =
              Object.isFrozen(pkt) &&
              Object.isFrozen(pkt.samples) &&
              Object.isFrozen(pkt.samples[0]) &&
              fieldFrozen &&
              sampleFrozen;
            return {
              passed,
              expected: 'KnowledgePacket 与嵌套 samples/provenance 深度冻结，写入抛出 TypeError',
              actual: `isFrozen=${Object.isFrozen(pkt)}, fieldBlocked=${fieldFrozen}, sampleBlocked=${sampleFrozen}`,
              detail: '通过 freezeKnowledgePacket 强制同进程内存只读隔离。',
            };
          }
        ),
    },
    {
      id: 'test_transactional_abort_and_duplicate_idempotency',
      name: 'MNS 0.6 事务式副本提交：中途异常自动中止无污染，重复包幂等拦截',
      run: () =>
        measureTest(
          'test_transactional_abort_and_duplicate_idempotency',
          'MNS 0.6 事务式副本提交：中途异常自动中止无污染，重复包幂等拦截',
          'MNS 0.6 协作可靠性',
          () => {
            const orch = ensureBase();
            const expertA = orch.getExpert('network_A');
            const expertB = orch.getExpert('network_B');
            const pkt = expertA.emitKnowledgePacket({
              targetExpertId: 'network_B',
              taskLabel: 'multiply',
              queryInputs: orch.datasets.transferQueryAB,
              maxHops: 3,
            });

            const verBefore = expertB.getModelVersion();
            const probeBefore = expertB.predict([0.42, -0.57]);

            const abortedRep = expertB.receiveAndLearn(pkt, {
              newTaskHoldout: orch.datasets.independentHoldout,
              oldTaskHoldout: orch.datasets.studentBOldHoldout,
              epochs: 20,
              replayEnabled: true,
              replayRatio: 0.3,
              maxForgettingRatio: 0.6,
              forgettingAbsTolerance: 0.008,
              minImprovementRatio: 0.1,
              onEpochHook: (epoch) => {
                if (epoch === 3) throw new Error('simulated mid-training crash');
              },
            });

            const untouchedAfterCrash =
              abortedRep.outcome === 'ROLLED_BACK' &&
              expertB.getModelVersion() === verBefore &&
              Math.abs(expertB.predict([0.42, -0.57]) - probeBefore) < 1e-12 &&
              expertB.getTransactionStats().abortedExceptions === 1;

            const okRep = expertB.receiveAndLearn(pkt, {
              newTaskHoldout: orch.datasets.independentHoldout,
              oldTaskHoldout: orch.datasets.studentBOldHoldout,
              epochs: 55,
              replayEnabled: true,
              replayRatio: 0.3,
              maxForgettingRatio: 0.6,
              forgettingAbsTolerance: 0.008,
              minImprovementRatio: 0.1,
            });
            const verCommitted = expertB.getModelVersion();
            const probeCommitted = expertB.predict([0.42, -0.57]);

            const dupRep = expertB.receiveAndLearn(pkt, {
              newTaskHoldout: orch.datasets.independentHoldout,
              oldTaskHoldout: orch.datasets.studentBOldHoldout,
              epochs: 10,
              replayEnabled: true,
              replayRatio: 0.3,
              maxForgettingRatio: 0.6,
              forgettingAbsTolerance: 0.008,
              minImprovementRatio: 0.1,
            });

            const passed =
              untouchedAfterCrash &&
              okRep.outcome === 'ACCEPTED' &&
              dupRep.outcome === 'REJECTED_VALIDATION' &&
              dupRep.validation.rejectionCode === 'DUPLICATE_PACKET' &&
              expertB.getModelVersion() === verCommitted &&
              Math.abs(expertB.predict([0.42, -0.57]) - probeCommitted) < 1e-12;

            return {
              passed,
              expected: '异常中止后主模型零变化；重试提交 ACCEPTED；重复包返回 DUPLICATE_PACKET',
              actual: `abort=${abortedRep.outcome}, retry=${okRep.outcome}, dup=${dupRep.validation.rejectionCode}`,
              detail: `txStats=${JSON.stringify(expertB.getTransactionStats())}`,
            };
          }
        ),
    },
    {
      id: 'test_reentrant_transaction_guard_and_live_isolation',
      name: 'MNS 0.6 重入并发保护与训练期主模型预测隔离（不暴露半训练权重）',
      run: () =>
        measureTest(
          'test_reentrant_transaction_guard_and_live_isolation',
          'MNS 0.6 重入并发保护与训练期主模型预测隔离（不暴露半训练权重）',
          'MNS 0.6 协作可靠性',
          () => {
            const orch = ensureBase();
            const expertA = orch.getExpert('network_A');
            const expertB = orch.getExpert('network_B');
            const pkt = expertA.emitKnowledgePacket({
              targetExpertId: 'network_B',
              taskLabel: 'multiply',
              queryInputs: orch.datasets.transferQueryAB,
              maxHops: 3,
            });

            const probeX: [number, number] = [0.6, -0.5];
            const preVal = expertB.predict(probeX);
            let sawConsistentLiveDuringTrain = true;
            let reentrantBlocked = false;

            const rep = expertB.receiveAndLearn(pkt, {
              newTaskHoldout: orch.datasets.independentHoldout,
              oldTaskHoldout: orch.datasets.studentBOldHoldout,
              epochs: 55,
              replayEnabled: true,
              replayRatio: 0.3,
              maxForgettingRatio: 0.6,
              forgettingAbsTolerance: 0.008,
              minImprovementRatio: 0.1,
              onEpochHook: (epoch) => {
                // During staging training, live predict() must STILL return exact preVal!
                if (Math.abs(expertB.predict(probeX) - preVal) >= 1e-12) {
                  sawConsistentLiveDuringTrain = false;
                }
                if (epoch === 2) {
                  try {
                    expertB.receiveAndLearn(pkt, {
                      newTaskHoldout: orch.datasets.independentHoldout,
                      oldTaskHoldout: orch.datasets.studentBOldHoldout,
                      epochs: 5,
                      replayEnabled: true,
                      replayRatio: 0.3,
                      maxForgettingRatio: 0.6,
                      forgettingAbsTolerance: 0.008,
                      minImprovementRatio: 0.1,
                    });
                  } catch {
                    reentrantBlocked = true;
                  }
                }
              },
            });

            const postVal = expertB.predict(probeX);
            const passed =
              rep.outcome === 'ACCEPTED' &&
              sawConsistentLiveDuringTrain &&
              reentrantBlocked &&
              Math.abs(postVal - preVal) > 1e-4;

            return {
              passed,
              expected: '训练副本期间 live predict 保持 preVal 不变，重入事务被阻断，提交后原子切换为 postVal',
              actual: `liveIsolated=${sawConsistentLiveDuringTrain}, reentrantBlocked=${reentrantBlocked}, pre=${preVal.toFixed(4)}->post=${postVal.toFixed(4)}`,
              detail: '验证 Copy-on-Write 副本训练与原子提交隔离性。',
            };
          }
        ),
    },
    {
      id: 'test_address_m0_m1_multilingual_sequence_tagger',
      name: '地址识别 M0+M1：简/繁/英/混写分词、多分类 Softmax 标注、Viterbi 合法解码与序列知识包',
      run: () =>
        measureTest(
          'test_address_m0_m1_multilingual_sequence_tagger',
          '地址识别 M0+M1：简/繁/英/混写分词、多分类 Softmax 标注、Viterbi 合法解码与序列知识包',
          '地址识别 M0+M1',
          () => {
            const scriptsOk =
              detectScriptProfile('广东省深圳市南山区粤海街道高新南一道9号').dominant === 'zh_hans' &&
              detectScriptProfile('臺灣臺北市信義區市府路1號3樓').dominant === 'zh_hant' &&
              detectScriptProfile('Apt 4B, 350 Fifth Ave, New York, NY 10118, USA').dominant === 'en' &&
              detectScriptProfile('HK 九龍 Nathan Rd 688號 Flat 12A').dominant === 'mixed';

            const { train, holdout } = buildM1StarterAddressCorpus(202603);
            const tagger = new AddressSequenceTagger({
              expertId: 'addr_teacher_ts',
              scriptSpecialty: 'mixed',
              hiddenDim: 48,
              seed: 202603,
            });
            tagger.train(train, { epochs: 24, batchSize: 64, learningRate: 0.015, seed: 202603 });

            const t0 = performance.now();
            const preds = holdout.map((ex) => tagger.parse(ex.text, true).tags);
            const elapsedMs = performance.now() - t0;
            const report = evaluateAddressPredictions(holdout, preds, elapsedMs);

            // Check Viterbi legality on every predicted sequence
            const allLegal = preds.every((seq) => {
              if (seq.length === 0) return true;
              if (!isLegalBioesStart(seq[0]) || !isLegalBioesEnd(seq[seq.length - 1])) return false;
              for (let i = 0; i < seq.length - 1; i++) {
                if (!isLegalBioesTransition(seq[i], seq[i + 1])) return false;
              }
              return true;
            });

            // Check immutable sequence_pseudo_labels packet
            const seqPkt = emitSequenceKnowledgePacket({
              teacher: tagger,
              targetExpertId: 'addr_student_ts',
              queryTexts: train.slice(0, 12).map((e) => e.text),
              includeSoftProbs: true,
            });
            const pktOk =
              seqPkt.knowledgeType === 'sequence_pseudo_labels' &&
              Object.isFrozen(seqPkt) &&
              seqPkt.checksum.length === 64 &&
              (seqPkt.sequenceSamples?.length ?? 0) === 12;

            // Sanity check Viterbi blocks illegal greedy path
            const { probs: sampleProbs } = tagger.predictTokenProbs(holdout[0].text);
            const viterbiOut = viterbiDecodeBioes(sampleProbs);
            const tokCountOk = viterbiOut.length === tokenizeAddress(holdout[0].text).length;

            const passed =
              scriptsOk &&
              allLegal &&
              pktOk &&
              tokCountOk &&
              report.macroF1 > 0.88 &&
              report.fullAddressEm > 0.75 &&
              report.avgLatencyMs < 5.0;

            return {
              passed,
              expected: '四语脚本识别正确，Viterbi 100% 合法，Macro-F1 > 0.88，整条 EM > 0.75，单条延迟 < 5ms',
              actual: `Macro-F1=${(report.macroF1 * 100).toFixed(2)}%, Full-EM=${(report.fullAddressEm * 100).toFixed(2)}%, latency=${report.avgLatencyMs.toFixed(2)}ms/addr`,
              detail: `样本=${holdout.length}条, 序列包=${seqPkt.checksum.slice(0, 12)}...`,
            };
          }
        ),
    },
    {
      id: 'test_address_m2_gazetteer_and_zero_leakage_dataset',
      name: '地址识别 M2：多语行政区划字典校验、四语零泄漏切分与三类投毒对抗集',
      run: () =>
        measureTest(
          'test_address_m2_gazetteer_and_zero_leakage_dataset',
          '地址识别 M2：多语行政区划字典校验、四语零泄漏切分与三类投毒对抗集',
          '地址识别 M2',
          () => {
            const gaz = loadAddressGazetteer();
            const summary = gaz.summary();
            const postcodesOk =
              gaz.validatePostcode('518057', '中国') &&
              gaz.validatePostcode('110', '臺灣') &&
              gaz.validatePostcode('10118', 'USA') &&
              gaz.validatePostcode('10016-2401', 'US') &&
              gaz.validatePostcode('SW1A 1AA', 'UK') &&
              gaz.validatePostcode('M5V 2T6', 'Canada') &&
              gaz.validatePostcode('2000', 'Australia') &&
              !gaz.validatePostcode('9999999', 'USA');

            const bilingualOk =
              gaz.lookupBilingualRoad('彌敦道') === 'Nathan Rd' &&
              gaz.lookupBilingualRoad('Nathan Rd') === '彌敦道';

            // Hierarchy conflict & missing parent inference
            const inferRes = gaz.verifyAdminHierarchy([
              { slot: 'ADMIN2', start: 0, end: 3, text: '深圳市' },
              { slot: 'ADMIN3', start: 3, end: 6, text: '南山区' },
            ]);
            const conflictRes = gaz.verifyAdminHierarchy([
              { slot: 'ADMIN1', start: 0, end: 3, text: '浙江省' },
              { slot: 'ADMIN2', start: 3, end: 6, text: '深圳市' },
              { slot: 'POSTCODE', start: 6, end: 12, text: '310012' },
            ]);
            const hierarchyOk =
              inferRes.valid &&
              inferRes.inferredMissing.ADMIN1 === '广东省' &&
              inferRes.inferredMissing.COUNTRY === '中国' &&
              !conflictRes.valid &&
              conflictRes.conflicts.length >= 2;

            // Zero-leakage M2 dataset
            const ds = buildM2AddressDataset({
              seed: 202604,
              trainPerScript: 60,
              calPerScript: 20,
              holdoutPerScript: 28,
              gazetteer: gaz,
            });

            // Roundtrip lossless BIOES check on holdout
            const roundtripOk = ds.independentHoldout.every((rec) => {
              const toks = tokenizeAddress(rec.example.text);
              const tags = spansToBioes(toks, rec.example.spans);
              const recon = bioesToSpans(rec.example.text, toks, tags);
              return recon.length === rec.example.spans.length;
            });

            // Poisoned sets check
            const illegalDetected = ds.poisonedSets.illegal_bioes.every((p) =>
              hasIllegalBioesSequence(p.poisonedTags)
            );
            const labelFlipChanged = ds.poisonedSets.label_flip.every(
              (p) => p.poisonedTags.join(',') !== p.cleanTags.join(',')
            );
            const truncChanged = ds.poisonedSets.slot_truncation.some(
              (p) => p.poisonedTags.join(',') !== p.cleanTags.join(',')
            );

            const passed =
              postcodesOk &&
              bilingualOk &&
              hierarchyOk &&
              ds.isolation.zeroLeakage &&
              roundtripOk &&
              illegalDetected &&
              labelFlipChanged &&
              truncChanged;

            return {
              passed,
              expected: '多国邮编/层级校验/中英双语准确，train/cal/holdout 文本+道路+城市区县全零泄漏，三类投毒集有效',
              actual: `zeroLeakage=${ds.isolation.zeroLeakage}, train=${ds.train.length}/cal=${ds.calibration.length}/holdout=${ds.independentHoldout.length}, conflicts=${conflictRes.conflicts.length}`,
              detail: `字典: CN=${summary.zhHansCities}市, 港澳台=${summary.zhHantRegions}区, EN=${summary.enCities}市, 道路=${summary.totalRoads}, 双语街名=${summary.hkBilingualRoads}`,
            };
          }
        ),
    },
    {
      id: 'test_address_m3_specialist_sparse_joint_inference',
      name: '地址识别 M3：三语专长专家隔离、独立校准与 MNS 0.5 稀疏门控联合推理',
      run: () =>
        measureTest(
          'test_address_m3_specialist_sparse_joint_inference',
          '地址识别 M3：三语专长专家隔离、独立校准与 MNS 0.5 稀疏门控联合推理',
          '地址识别 M3',
          () => {
            const ds = buildM2AddressDataset({
              seed: 202604,
              trainPerScript: 48,
              calPerScript: 16,
              holdoutPerScript: 24,
            });
            const scripts = ['zh_hans', 'zh_hant', 'en', 'mixed'] as const;
            const experts = scripts.map((sc, idx) => {
              const t = new AddressSequenceTagger({
                expertId: `expert_${sc}_ts`,
                scriptSpecialty: sc,
                hiddenDim: 40,
                seed: 202604 + idx * 17,
              });
              t.train(
                ds.train.filter((r) => r.example.script === sc).map((r) => r.example),
                { epochs: 22, batchSize: 32, learningRate: 0.015, seed: 202604 + idx * 17 }
              );
              return t;
            });

            // Single mixed baseline on same training data
            const singleMixed = new AddressSequenceTagger({
              expertId: 'single_mixed_ts',
              scriptSpecialty: 'mixed',
              hiddenDim: 40,
              seed: 202604,
            });
            singleMixed.train(
              ds.train.map((r) => r.example),
              { epochs: 22, batchSize: 64, learningRate: 0.015, seed: 202604 }
            );
            const singlePreds = ds.independentHoldout.map(
              (r) => singleMixed.parse(r.example.text, true).tags
            );
            const singleEval = evaluateM2ByGroup(ds.independentHoldout, singlePreds).overall;

            const engine = new AddressMultiExpertEngine({ experts });
            const cal = engine.calibrate(ds.calibration);
            const report = engine.evaluateAllStrategies(ds.independentHoldout, true);
            const top1 = report.strategies.top1_gating;
            const top2 = report.strategies.top2_gating;
            const soft = report.strategies.soft_gating;

            // Check sparse call savings vs full soft gating
            const sparseCallsOk =
              top1.avgExpertCalls === 1.0 &&
              top2.avgExpertCalls < 1.5 &&
              top2.avgExpertCalls < soft.avgExpertCalls;

            const beatsSingle =
              top2.overall.macroF1 > singleEval.macroF1 &&
              top2.overall.fullAddressEm > singleEval.fullAddressEm &&
              top2.collaborationGainMacroF1 > 0.2;

            const latencyOk = top2.avgLatencyMs < 5.0;
            const passed = ds.isolation.zeroLeakage && cal.calibrationSize > 0 && sparseCallsOk && beatsSingle && latencyOk;

            return {
              passed,
              expected: '稀疏 Top-1/Top-2 调用数 < 1.5，Macro-F1 与 Full-EM 显著优于单一混合基线，延迟 < 5ms',
              actual: `single=${(singleEval.macroF1 * 100).toFixed(2)}%/${(singleEval.fullAddressEm * 100).toFixed(2)}% -> M3 top2=${(top2.overall.macroF1 * 100).toFixed(2)}%/${(top2.overall.fullAddressEm * 100).toFixed(2)}% (calls=${top2.avgExpertCalls.toFixed(2)}, lat=${top2.avgLatencyMs.toFixed(2)}ms)`,
              detail: `bestSingleSpec=${report.bestSingleExpertId}(${(report.bestSingleMacroF1 * 100).toFixed(1)}%), 协作净增益=+${(top2.collaborationGainMacroF1 * 100).toFixed(1)}pp, T=${cal.gatingTemperature}`,
            };
          }
        ),
    },
    {
      id: 'test_address_m4_four_step_cot_and_backtracking',
      name: '地址识别 M4：4 步结构化思维链（去噪/初稿/层级纠错回溯/标准化）与 EM 增益',
      run: () =>
        measureTest(
          'test_address_m4_four_step_cot_and_backtracking',
          '地址识别 M4：4 步结构化思维链（去噪/初稿/层级纠错回溯/标准化）与 EM 增益',
          '地址识别 M4',
          () => {
            const ds = buildM2AddressDataset({
              seed: 202604,
              trainPerScript: 56,
              calPerScript: 18,
              holdoutPerScript: 28,
            });
            const scripts = ['zh_hans', 'zh_hant', 'en', 'mixed'] as const;
            const experts = scripts.map((sc, idx) => {
              const t = new AddressSequenceTagger({
                expertId: `expert_${sc}_m4`,
                scriptSpecialty: sc,
                hiddenDim: 48,
                seed: 202604 + idx * 17,
              });
              t.train(
                ds.train.filter((r) => r.example.script === sc).map((r) => r.example),
                { epochs: 22, batchSize: 32, learningRate: 0.015, seed: 202604 + idx * 17 }
              );
              return t;
            });

            const engine = new AddressMultiExpertEngine({ experts });
            engine.calibrate(ds.calibration);
            const m3Direct = engine.evaluateStrategy(ds.independentHoldout, 'top2_gating', 0, true);

            const cot = new AddressCotExecutor({ engine });
            const t0 = performance.now();
            const cotResults = ds.independentHoldout.map((r) => cot.parse(r.example.text));
            const elapsedMs = performance.now() - t0;
            const cotGrouped = evaluateM2ByGroup(
              ds.independentHoldout,
              cotResults.map((x) => x.tags),
              elapsedMs
            );

            // Check 4-step trace structure + missing-parent inference + typo normalization
            const missingSample = cot.parse('南山区粤海街道高新南一道9号3冻502室518057');
            const inferOk =
              missingSample.trace.steps.length === 4 &&
              missingSample.standardizedFields.ADMIN1 === '广东省' &&
              missingSample.standardizedFields.ADMIN2 === '深圳市' &&
              missingSample.normalizedText.includes('3栋');

            // Check faulty-primary backtracking
            const faultyHans = new AddressSequenceTagger({
              expertId: 'faulty_zh_hans',
              scriptSpecialty: 'zh_hans',
              hiddenDim: 48,
              seed: 99999,
            });
            const btEngine = new AddressMultiExpertEngine({
              experts: [faultyHans, experts[0], experts[1], experts[2]],
            });
            btEngine.loadCalibration({
              contractId: engine.contract.contractId,
              expertIds: ['faulty_zh_hans', 'expert_zh_hans_m4', 'expert_zh_hant_m4', 'expert_en_m4'],
              expertSpecialties: {
                faulty_zh_hans: 'zh_hans',
                expert_zh_hans_m4: 'zh_hans',
                expert_zh_hant_m4: 'zh_hant',
                expert_en_m4: 'en',
              },
              fixedWeights: {
                faulty_zh_hans: 0.25,
                expert_zh_hans_m4: 0.25,
                expert_zh_hant_m4: 0.25,
                expert_en_m4: 0.25,
              },
              scriptLosses: {
                zh_hans: { faulty_zh_hans: 0.05, expert_zh_hans_m4: 1.5, expert_zh_hant_m4: 2.0, expert_en_m4: 3.0 },
                zh_hant: { faulty_zh_hans: 2.0, expert_zh_hans_m4: 2.0, expert_zh_hant_m4: 0.1, expert_en_m4: 3.0 },
                en: { faulty_zh_hans: 3.0, expert_zh_hans_m4: 3.0, expert_zh_hant_m4: 3.0, expert_en_m4: 0.1 },
                mixed: { faulty_zh_hans: 1.5, expert_zh_hans_m4: 1.0, expert_zh_hant_m4: 1.0, expert_en_m4: 1.0 },
              },
              gatingTemperature: 0.1,
              tokenAlpha: 0.35,
              sparseTop1Threshold: 0.85,
              calibrationSize: 16,
            });
            const btCot = new AddressCotExecutor({ engine: btEngine });
            const btRes = btCot.parse('江苏省南京市鼓楼区湖南路街道中山北路18号3栋502室210009');
            const backtrackOk =
              btRes.trace.backtrackCount === 1 &&
              btRes.trace.failedExperts.includes('faulty_zh_hans') &&
              btRes.fields.ADMIN2?.[0] === '南京市';

            const emGain = cotGrouped.overall.fullAddressEm - m3Direct.overall.fullAddressEm;
            const passed =
              inferOk &&
              backtrackOk &&
              cotGrouped.overall.macroF1 > m3Direct.overall.macroF1 &&
              emGain > 0.1 &&
              cotGrouped.overall.avgLatencyMs < 5.0;

            return {
              passed,
              expected: '4 步 CoT 显著提升 Macro-F1 与 Full-EM (>+10pp)，支持缺省省市补全、错别字规整与故障主专家自动回溯，延迟 < 5ms',
              actual: `M3=${(m3Direct.overall.macroF1 * 100).toFixed(2)}%/${(m3Direct.overall.fullAddressEm * 100).toFixed(2)}% -> M4 CoT=${(cotGrouped.overall.macroF1 * 100).toFixed(2)}%/${(cotGrouped.overall.fullAddressEm * 100).toFixed(2)}% (EM +${(emGain * 100).toFixed(1)}pp, lat=${cotGrouped.overall.avgLatencyMs.toFixed(2)}ms)`,
              detail: `inferOk=${inferOk}, backtrackOk=${backtrackOk}, failed=${btRes.trace.failedExperts.join(',')}`,
            };
          }
        ),
    },
    {
      id: 'test_address_m5_transfer_cot_distill_and_ema_pruning',
      name: '地址识别 M5：简→繁受控迁移、投毒零漂移回滚、CoT 轨迹蒸馏与 EMA 自动剪枝',
      run: () =>
        measureTest(
          'test_address_m5_transfer_cot_distill_and_ema_pruning',
          '地址识别 M5：简→繁受控迁移、投毒零漂移回滚、CoT 轨迹蒸馏与 EMA 自动剪枝',
          '地址识别 M5',
          () => {
            const ds = buildM2AddressDataset({
              seed: 202604,
              trainPerScript: 80,
              calPerScript: 20,
              holdoutPerScript: 32,
            });
            const hansTrain = ds.train.filter((r) => r.example.script === 'zh_hans').map((r) => r.example);
            const hantTrain = ds.train.filter((r) => r.example.script === 'zh_hant').map((r) => r.example);
            const enTrain = ds.train.filter((r) => r.example.script === 'en').map((r) => r.example);
            const hansHo = ds.independentHoldout.filter((r) => r.example.script === 'zh_hans');
            const hantHo = ds.independentHoldout.filter((r) => r.example.script === 'zh_hant');

            const teacherHans = new AddressSequenceTagger({
              expertId: 'expert_zh_hans_m5',
              scriptSpecialty: 'zh_hans',
              hiddenDim: 56,
              seed: 202604,
            });
            teacherHans.train(hansTrain, { epochs: 28, batchSize: 24, learningRate: 0.015, seed: 202604 });

            const baseHant = new AddressSequenceTagger({
              expertId: 'student_zh_hant_m5',
              scriptSpecialty: 'zh_hant',
              hiddenDim: 48,
              seed: 202605,
            });
            baseHant.train(hantTrain, { epochs: 22, batchSize: 32, learningRate: 0.015, seed: 202605 });

            const expertEn = new AddressSequenceTagger({
              expertId: 'expert_en_m5',
              scriptSpecialty: 'en',
              hiddenDim: 48,
              seed: 202606,
            });
            expertEn.train(enTrain, { epochs: 22, batchSize: 32, learningRate: 0.015, seed: 202606 });

            // 1. Controlled transfer zh_hans -> zh_hant (Replay ON accepted vs Replay OFF rolled back)
            const pktTransfer = emitSequenceKnowledgePacket({
              teacher: teacherHans,
              targetExpertId: 'student_zh_hant_m5',
              queryTexts: [
                ...hansTrain.slice(0, 40).map((e) => e.text),
                ...ds.calibration.filter((r) => r.example.script === 'zh_hans').map((r) => r.example.text),
              ],
              includeSoftProbs: true,
              packetId: 'pkt_m5_ts_hans_to_hant',
            });

            const stOn = baseHant.clone();
            const guardOn = new AddressTransferGuard({ minTargetGain: 0.04, maxOldForgetting: 0.05 });
            const resOn = guardOn.receiveAndLearn({
              student: stOn,
              packet: pktTransfer,
              targetEvalRecords: hansHo,
              oldEvalRecords: hantHo,
              replayExamples: hantTrain.slice(0, 48),
              enableReplay: true,
              epochs: 20,
              seed: 202604,
            });

            const stOff = baseHant.clone();
            const guardOff = new AddressTransferGuard({ minTargetGain: 0.04, maxOldForgetting: 0.05 });
            const resOff = guardOff.receiveAndLearn({
              student: stOff,
              packet: pktTransfer,
              targetEvalRecords: hansHo,
              oldEvalRecords: hantHo,
              replayExamples: [],
              enableReplay: false,
              epochs: 20,
              seed: 202604,
            });

            // 2. Poison defense (illegal_bioes rejected + label_flip rolled back with 0.0 drift)
            const pGuard = new AddressTransferGuard({ minTargetGain: 0.03, maxOldForgetting: 0.04 });
            const pIllegal = pGuard.receiveAndLearn({
              student: stOff,
              packet: buildPoisonedSequencePacket({
                sourceExpertId: 'rogue_illegal',
                targetExpertId: 'student_zh_hant_m5',
                poisonedRecords: ds.poisonedSets.illegal_bioes,
                packetId: 'pkt_ts_illegal',
              }),
              targetEvalRecords: hansHo,
              oldEvalRecords: hantHo,
            });
            const pFlip = pGuard.receiveAndLearn({
              student: stOff,
              packet: buildPoisonedSequencePacket({
                sourceExpertId: 'rogue_flip',
                targetExpertId: 'student_zh_hant_m5',
                poisonedRecords: ds.poisonedSets.label_flip,
                packetId: 'pkt_ts_flip',
              }),
              targetEvalRecords: hansHo,
              oldEvalRecords: hantHo,
              replayExamples: hantTrain.slice(0, 20),
              enableReplay: true,
              epochs: 14,
              seed: 202604,
            });

            // 3. 4-step CoT distillation into lightweight edge student
            const cotEng = new AddressMultiExpertEngine({ experts: [teacherHans, baseHant, expertEn] });
            cotEng.calibrate(ds.calibration);
            const cotTeacher = new AddressCotExecutor({ engine: cotEng });
            const edgeCold = new AddressSequenceTagger({
              expertId: 'edge_ts_32',
              scriptSpecialty: 'mixed',
              hiddenDim: 32,
              seed: 202604,
            });
            const seedReplay = ds.train.slice(0, 36).map((r) => r.example);
            edgeCold.train(seedReplay, { epochs: 14, batchSize: 32, learningRate: 0.015, seed: 202604 });
            const coldEval = ds.independentHoldout.slice(Math.floor(ds.independentHoldout.length / 2));
            const adaptQueries = [
              ...ds.calibration.map((r) => r.example.text),
              ...ds.independentHoldout.slice(0, Math.floor(ds.independentHoldout.length / 2)).map((r) => r.example.text),
            ];
            const pktCot = emitCotSequenceKnowledgePacket({
              cotTeacher,
              sourceExpertId: 'cot_teacher_4step',
              targetExpertId: 'edge_ts_32',
              queryTexts: adaptQueries,
              packetId: 'pkt_ts_cot_distill',
            });
            const edgeDistilled = edgeCold.clone();
            const distillRes = new AddressTransferGuard({ minTargetGain: 0.03, maxOldForgetting: 0.1 }).receiveAndLearn({
              student: edgeDistilled,
              packet: pktCot,
              targetEvalRecords: coldEval,
              replayExamples: seedReplay.slice(0, 20),
              enableReplay: true,
              epochs: 18,
              batchSize: 48,
              learningRate: 0.014,
              seed: 202604,
            });

            // 4. Step-3 backtrack -> EMA pruning of faulty canary primary
            const faulty = new AddressSequenceTagger({
              expertId: 'faulty_canary_hans_ts',
              scriptSpecialty: 'zh_hans',
              hiddenDim: 48,
              seed: 99999,
            });
            const emaEng = new AddressMultiExpertEngine({
              experts: [faulty, teacherHans, baseHant, expertEn],
            });
            emaEng.loadCalibration({
              contractId: emaEng.contract.contractId,
              expertIds: ['faulty_canary_hans_ts', 'expert_zh_hans_m5', 'student_zh_hant_m5', 'expert_en_m5'],
              expertSpecialties: {
                faulty_canary_hans_ts: 'zh_hans',
                expert_zh_hans_m5: 'zh_hans',
                student_zh_hant_m5: 'zh_hant',
                expert_en_m5: 'en',
              },
              fixedWeights: {
                faulty_canary_hans_ts: 0.25,
                expert_zh_hans_m5: 0.25,
                student_zh_hant_m5: 0.25,
                expert_en_m5: 0.25,
              },
              scriptLosses: {
                zh_hans: { faulty_canary_hans_ts: 0.05, expert_zh_hans_m5: 0.8, student_zh_hant_m5: 2.0, expert_en_m5: 3.0 },
                zh_hant: { faulty_canary_hans_ts: 2.0, expert_zh_hans_m5: 2.0, student_zh_hant_m5: 0.1, expert_en_m5: 3.0 },
                en: { faulty_canary_hans_ts: 3.0, expert_zh_hans_m5: 3.0, student_zh_hant_m5: 3.0, expert_en_m5: 0.1 },
                mixed: { faulty_canary_hans_ts: 1.5, expert_zh_hans_m5: 1.0, student_zh_hant_m5: 1.0, expert_en_m5: 1.0 },
              },
              gatingTemperature: 0.1,
              tokenAlpha: 0.35,
              sparseTop1Threshold: 0.85,
              calibrationSize: 18,
            });
            const emaOrch = new AddressCotEmaOrchestrator({ engine: emaEng });
            const emaRep = emaOrch.runProbeAndSteadyEval(hansHo.slice(0, 14), hansHo.slice(14, 30));

            const transferOk =
              resOn.status === 'ACCEPTED' &&
              resOn.postTargetF1 > resOn.preTargetF1 + 0.08 &&
              resOff.status === 'ROLLED_BACK' &&
              resOff.probeMaxDiff === 0;
            const poisonOk =
              pIllegal.status === 'REJECTED_VALIDATION' &&
              pFlip.status === 'ROLLED_BACK' &&
              pIllegal.probeMaxDiff === 0 &&
              pFlip.probeMaxDiff === 0;
            const distillOk =
              distillRes.status === 'ACCEPTED' &&
              distillRes.postTargetF1 > distillRes.preTargetF1 + 0.05;
            const emaOk =
              emaRep.prunedEdges.includes('faulty_canary_hans_ts->zh_hans') &&
              emaRep.steadyBacktrackRate === 0 &&
              emaRep.steadyAvgCalls < emaRep.probeAvgCalls &&
              emaRep.steadyAvgCalls <= 1.35;

            const passed = transferOk && poisonOk && distillOk && emaOk;
            return {
              passed,
              expected: '简→繁迁移接受且无 Replay 回滚，投毒 100% 零漂移拦截，CoT 蒸馏提升边缘学生，EMA 自动剪除故障边使稳态回溯=0%',
              actual: `transfer=${(resOn.preTargetF1 * 100).toFixed(1)}%->${(resOn.postTargetF1 * 100).toFixed(1)}% (off=${resOff.status}), distill=${(distillRes.preTargetF1 * 100).toFixed(1)}%->${(distillRes.postTargetF1 * 100).toFixed(1)}%, emaSteadyBt=${(emaRep.steadyBacktrackRate * 100).toFixed(1)}%`,
              detail: `poisonBlocked=${poisonOk}, pruned=[${emaRep.prunedEdges.join(',')}], steadyCalls=${emaRep.steadyAvgCalls.toFixed(2)}`,
            };
          }
        ),
    },
    {
      id: 'test_address_m6_ed25519_signed_bundle_and_fast_restore',
      name: '地址识别 M6 (MNS 1.0)：RFC 8032 Ed25519 非对称验签、防冒充与版本化持久化秒级恢复',
      run: () =>
        measureTest(
          'test_address_m6_ed25519_signed_bundle_and_fast_restore',
          '地址识别 M6 (MNS 1.0)：RFC 8032 Ed25519 非对称验签、防冒充与版本化持久化秒级恢复',
          '地址识别 M6',
          () => {
            // 1. Official RFC 8032 Section 7.1 Test Vector 1
            const rfcSeed = hexToBytes('9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60');
            const rfcPub = ed25519PublicKey(rfcSeed);
            const rfcSig = ed25519Sign(rfcSeed, new Uint8Array());
            const rfcOk =
              bytesToHex(rfcPub) === 'd75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a' &&
              bytesToHex(rfcSig) ===
                'e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b' &&
              ed25519Verify(rfcPub, new Uint8Array(), rfcSig) &&
              !ed25519Verify(rfcPub, new Uint8Array([1]), rfcSig);

            // 2. Packet sender authentication (valid vs unsigned vs spoofed sender vs forged sig)
            const teacher = new AddressSequenceTagger({
              expertId: 'expert_zh_hans_auth',
              scriptSpecialty: 'zh_hans',
              hiddenDim: 32,
              seed: 11,
            });
            const student = new AddressSequenceTagger({
              expertId: 'student_zh_hant_auth',
              scriptSpecialty: 'zh_hant',
              hiddenDim: 32,
              seed: 12,
            });
            const pkt = emitSequenceKnowledgePacket({
              teacher,
              targetExpertId: student.expertId,
              queryTexts: ['广东省深圳市南山区粤海街道高新南一道9号'],
              includeSoftProbs: false,
            });
            const kpTeacher = keyPairFromDeterministicLabel(teacher.expertId);
            const kpRogue = keyPairFromDeterministicLabel('rogue_impostor');
            const registry = new TrustedKeyRegistry();
            registry.register(teacher.expertId, kpTeacher.publicKeyHex);

            const validEnv = signKnowledgePacket(pkt, kpTeacher);
            const forgedEnv = {
              ...validEnv,
              signatureHex: (validEnv.signatureHex[0] === '0' ? '1' : '0') + validEnv.signatureHex.slice(1),
            };
            const spoofEnv = signKnowledgePacket(pkt, kpRogue);

            const authOk =
              verifyKnowledgePacketSignature(pkt, validEnv, registry).valid &&
              verifyKnowledgePacketSignature(pkt, null, registry).code === 'UNSIGNED_PACKET' &&
              verifyKnowledgePacketSignature(pkt, spoofEnv, registry).code === 'UNTRUSTED_SENDER' &&
              verifyKnowledgePacketSignature(pkt, forgedEnv, registry).code === 'INVALID_SIGNATURE';

            // Guard enforces Ed25519 when requireSignature=true
            const guard = new AddressTransferGuard({ trustedKeys: registry, requireSignature: true });
            const guardBlocksUnsigned = !guard.validateSequencePacket(student, pkt, null).valid;
            const guardAcceptsSigned = guard.validateSequencePacket(student, pkt, validEnv).valid;

            // 3. Versioned Bundle Export + Ed25519 Sign + Fast Sub-Second Restore + Tamper Detection
            const ds = buildM2AddressDataset({
              seed: 202604,
              trainPerScript: 20,
              calPerScript: 12,
              holdoutPerScript: 12,
            });
            const coordKp = keyPairFromDeterministicLabel('coordinator_mns');
            const eng = new AddressMultiExpertEngine({ experts: [teacher, student] });
            eng.calibrate(ds.calibration);
            const bundle = buildAddressBundle({
              engine: eng,
              registry,
              bundleVersion: 'v1.0.0',
              coordinatorKeyPair: coordKp,
            });
            const restored = restoreAddressBundle(bundle, {
              requireSignature: true,
              trustedCoordinatorPubHex: coordKp.publicKeyHex,
            });

            // Tampering any weight must throw checksum error
            const tamperedBundle = JSON.parse(JSON.stringify(bundle));
            tamperedBundle.experts[0].snapshot.weights[0][0][0] += 0.12345;
            let tamperBlocked = false;
            try {
              restoreAddressBundle(tamperedBundle, {
                requireSignature: true,
                trustedCoordinatorPubHex: coordKp.publicKeyHex,
              });
            } catch {
              tamperBlocked = true;
            }

            const probe = '广东省深圳市南山区粤海街道高新南一道9号';
            const samePred =
              JSON.stringify(eng.predict(probe, 'top2_gating').tags) ===
              JSON.stringify(restored.engine.predict(probe, 'top2_gating').tags);

            const passed =
              rfcOk &&
              authOk &&
              guardBlocksUnsigned &&
              guardAcceptsSigned &&
              restored.signatureVerified &&
              restored.restoreMs < 500 &&
              tamperBlocked &&
              samePred;

            return {
              passed,
              expected: 'RFC 8032 Ed25519 通过，区分完整性与身份认证，Bundle 验签秒级恢复 (<500ms) 且篡改 100% 拦截',
              actual: `rfc8032=${rfcOk}, auth=${authOk}, sigVerified=${restored.signatureVerified}, restore=${restored.restoreMs.toFixed(1)}ms, tamperBlocked=${tamperBlocked}`,
              detail: `bundle=${restored.bundleVersion}, sha256=${restored.bundleChecksum.slice(0, 12)}...`,
            };
          }
        ),
    },
    {
      id: 'test_address_m7_13slot_contact_virtual_and_masking',
      name: '地址识别 M7 (MNS 2.0)：13 槽位收件人/虚拟号/700/95013/固话分机与全字段脱敏',
      run: () =>
        measureTest(
          'test_address_m7_13slot_contact_virtual_and_masking',
          '地址识别 M7 (MNS 2.0)：13 槽位收件人/虚拟号/700/95013/固话分机与全字段脱敏',
          '地址识别 M7',
          () => {
            const ds = buildM2AddressDataset({
              seed: 202604,
              trainPerScript: 75,
              calPerScript: 20,
              holdoutPerScript: 25,
            });
            const experts: AddressSequenceTagger[] = [];
            const scripts = ['zh_hans', 'zh_hant', 'en', 'mixed'] as const;
            scripts.forEach((sc, idx) => {
              const t = new AddressSequenceTagger({
                expertId: `expert_m7_${sc}`,
                scriptSpecialty: sc,
                hiddenDim: 56,
                seed: 202604 + idx * 17,
              });
              t.train(
                ds.train.filter((r) => r.example.script === sc).map((r) => r.example),
                { epochs: 22, batchSize: 32, learningRate: 0.015, seed: 202604 + idx * 17 }
              );
              experts.push(t);
            });
            const eng = new AddressMultiExpertEngine({ experts });
            eng.calibrate(ds.calibration);
            const cot = new AddressCotExecutor({ engine: eng });

            const maskToks = tokenizeAddress('张*明 138****5678 高新南一道**号').filter(
              (t) => t.kind === 'mask'
            );
            const maskOk = maskToks.length === 3 && maskToks[1].text === '****';

            const r1 = cot.parse(
              '收件人:陈小明 手机:13987654321转8821 固话:0755-86661234转801 地址:广东省深圳市南山区粤海街道高新南一道**号3栋***室'
            );
            const r2 = cot.parse('李女士 700-12345678-4521 浙江省杭州市西湖区文新街道文三西路700号');
            const r3 = cot.parse('周杰 95013-8888-1234 四川省成都市武侯区玉林街道天府大道400号');
            const r4 = cot.parse(
              'Attn: John S***, Suite ***, 350 Fifth Ave., New York, NY 10016-2401, USA Tel: (415) ***-0192'
            );

            const vOk =
              r1.standardizedFields.MOBILE === '13987654321-8821' &&
              r1.standardizedFields.LANDLINE === '0755-86661234-801' &&
              r1.standardizedFields.RECIPIENT === '陈小明';
            const n700Ok =
              r2.standardizedFields.MOBILE === '70012345678-4521' &&
              r2.standardizedFields.HOUSE_NO === '700号';
            const n95013Ok =
              r3.standardizedFields.MOBILE === '95013-8888-1234' &&
              r3.standardizedFields.HOUSE_NO === '400号';
            const enOk =
              r4.standardizedFields.POSTCODE === '10016-2401' &&
              r4.standardizedFields.LANDLINE === '(415) ***-0192';

            const passed = maskOk && vOk && n700Ok && n95013Ok && enOk;
            return {
              passed,
              expected: '13 槽位(53标签) + mask 分词正确，虚拟号/700/95013/固话分机/海外默认 LANDLINE 及 700号/400号/ZIP+4 防误杀全部通过',
              actual: `mask=${maskOk}, virtual=${vOk}, 700=${n700Ok}, 95013=${n95013Ok}, en=${enOk}`,
              detail: `r1=${r1.standardizedFields.MOBILE}/${r1.standardizedFields.LANDLINE}, r2=${r2.standardizedFields.MOBILE}/${r2.standardizedFields.HOUSE_NO}`,
            };
          }
        ),
    },
    {
      id: 'test_address_m77_p01_multiline_market_and_adcode_disambiguation',
      name: '地址识别 M7.7 & P0.1：多行电商表单、直筒子市、批发市场棚号与 GB/T 2260 同名消歧',
      run: () =>
        measureTest(
          'test_address_m77_p01_multiline_market_and_adcode_disambiguation',
          '地址识别 M7.7 & P0.1：多行电商表单、直筒子市、批发市场棚号与 GB/T 2260 同名消歧',
          '地址识别 M7.7/P0.1',
          () => {
            const gaz = loadAddressGazetteer();
            // P0.1: Homonym disambiguation via postcode, landline area code, and honest ambiguous fallback
            const cyBj = gaz.verifyAdminHierarchy([
              { slot: 'ADMIN3', start: 0, end: 3, text: '朝阳区' },
              { slot: 'LANDLINE', start: 4, end: 16, text: '010-62345678' },
            ]);
            const cyCc = gaz.verifyAdminHierarchy([
              { slot: 'ADMIN3', start: 0, end: 3, text: '朝阳区' },
              { slot: 'POSTCODE', start: 4, end: 10, text: '130012' },
            ]);
            const glFz = gaz.verifyAdminHierarchy([
              { slot: 'ADMIN3', start: 0, end: 3, text: '鼓楼区' },
              { slot: 'LANDLINE', start: 4, end: 17, text: '0591-87654321' },
            ]);
            const cyAmb = gaz.verifyAdminHierarchy([
              { slot: 'ADMIN3', start: 0, end: 3, text: '朝阳区' },
            ]);
            const zsDirect = gaz.verifyAdminHierarchy([
              { slot: 'ADMIN1', start: 0, end: 3, text: '广东省' },
              { slot: 'ADMIN2', start: 3, end: 6, text: '中山市' },
              { slot: 'TOWN', start: 6, end: 9, text: '小榄镇' },
            ]);

            const adcodeOk =
              cyBj.adcode === '110105' &&
              cyBj.disambiguationSource === 'landline_area_code' &&
              cyBj.inferredMissing.ADMIN2 === '北京市' &&
              cyCc.adcode === '220104' &&
              cyCc.disambiguationSource === 'postcode' &&
              cyCc.inferredMissing.ADMIN2 === '长春市' &&
              glFz.adcode === '350102' &&
              glFz.disambiguationSource === 'landline_area_code' &&
              glFz.inferredMissing.ADMIN2 === '福州市' &&
              cyAmb.adcode === null &&
              cyAmb.disambiguationSource === 'ambiguous' &&
              cyAmb.adcodeCandidates.length === 2 &&
              zsDirect.adcode === '442000' &&
              zsDirect.adcodeLevel === 'ADMIN2';

            // M7.7: End-to-end multi-line e-commerce form + direct-town + wholesale market booth
            const ds = buildM2AddressDataset({
              seed: 202604,
              trainPerScript: 75,
              calPerScript: 20,
              holdoutPerScript: 25,
            });
            const tHans = new AddressSequenceTagger({
              expertId: 'expert_m77_zh_hans',
              scriptSpecialty: 'zh_hans',
              hiddenDim: 56,
              seed: 202604,
            });
            tHans.train(
              ds.train.filter((r) => r.example.script === 'zh_hans').map((r) => r.example),
              { epochs: 22, batchSize: 32, learningRate: 0.015, seed: 202604 }
            );
            const eng = new AddressMultiExpertEngine({ experts: [tHans] });
            eng.calibrate(ds.calibration.filter((r) => r.example.script === 'zh_hans'));
            const cot = new AddressCotExecutor({ engine: eng });

            const zs = cot.parse(
              '收件人：杨志勇\n手机号码：18318957688\n所在地区：广东省中山市小榄镇\n详细地址：文田蔬菜批发市场A棚16号'
            );
            const multilineOk =
              zs.standardizedFields.RECIPIENT === '杨志勇' &&
              zs.standardizedFields.MOBILE === '18318957688' &&
              zs.standardizedFields.ADMIN1 === '广东省' &&
              zs.standardizedFields.ADMIN2 === '中山市' &&
              zs.standardizedFields.TOWN === '小榄镇' &&
              zs.standardizedFields.HOUSE_NO === '16号' &&
              zs.standardizedFields.POSTCODE === undefined &&
              zs.hierarchyVerification.adcode === '442000';

            const passed = adcodeOk && multilineOk;
            return {
              passed,
              expected: 'P0.1 同名消歧(邮编/区号/诚实歧义)+adcode 与 M7.7 多行表单/直筒子市/批发市场棚号全通过',
              actual: `adcodeOk=${adcodeOk}, multilineOk=${multilineOk}`,
              detail: `zs=${JSON.stringify(zs.standardizedFields)}, adcode=${zs.hierarchyVerification.adcode}`,
            };
          }
        ),
    },
    {
      id: 'test_address_commercial_robustness_phase1_phase2',
      name: '地址识别商用鲁棒性 (Phase 1+2)：多分隔符/紧贴表单键/乱序重排/直辖市与园区修复及偏移回映',
      run: () =>
        measureTest(
          'test_address_commercial_robustness_phase1_phase2',
          '地址识别商用鲁棒性 (Phase 1+2)：多分隔符/紧贴表单键/乱序重排/直辖市与园区修复及偏移回映',
          '地址识别 M7',
          () => {
            const ds = buildM2AddressDataset({
              seed: 202604,
              trainPerScript: 75,
              calPerScript: 20,
              holdoutPerScript: 25,
            });
            const experts: AddressSequenceTagger[] = [];
            const scripts = ['zh_hans', 'zh_hant', 'en', 'mixed'] as const;
            scripts.forEach((sc, idx) => {
              const t = new AddressSequenceTagger({
                expertId: `expert_rob_${sc}`,
                scriptSpecialty: sc,
                hiddenDim: 56,
                seed: 202604 + idx * 17,
              });
              t.train(
                ds.train.filter((r) => r.example.script === sc).map((r) => r.example),
                { epochs: 22, batchSize: 32, learningRate: 0.015, seed: 202604 + idx * 17 }
              );
              experts.push(t);
            });
            const eng = new AddressMultiExpertEngine({ experts });
            eng.calibrate(ds.calibration);
            const cot = new AddressCotExecutor({ engine: eng });

            const seps = [' ', '，', ',', '；', '|', '、', '/', ' - ', '\n'];
            const blocks = ['林晓明', '13812345678', '广东省深圳市南山区', '粤海街道高新南一道18号A座302室'];
            const base = cot.parse(blocks.join(' '));
            const sigOf = (r: ReturnType<AddressCotExecutor['parse']>) =>
              [
                r.standardizedFields.RECIPIENT,
                r.standardizedFields.MOBILE,
                r.standardizedFields.ADMIN1,
                r.standardizedFields.ADMIN2,
                r.standardizedFields.ADMIN3,
                r.standardizedFields.ROAD,
                r.standardizedFields.HOUSE_NO,
              ].join('|');
            const baseSig = sigOf(base);

            let sepAllOk = true;
            let revAllOk = true;
            let offsetAllOk = true;
            const checkOffsets = (txt: string, r: ReturnType<AddressCotExecutor['parse']>) => {
              let prevEnd = -1;
              for (const sp of r.spans) {
                if (sp.start < 0 || sp.end > txt.length || sp.start >= sp.end) return false;
                if (txt.slice(sp.start, sp.end) !== sp.text) return false;
                if (sp.start < prevEnd) return false;
                prevEnd = sp.end;
              }
              return true;
            };

            for (const sep of seps) {
              const fwdTxt = blocks.join(sep);
              const fwdRes = cot.parse(fwdTxt);
              if (sigOf(fwdRes) !== baseSig) sepAllOk = false;
              if (!checkOffsets(fwdTxt, fwdRes)) offsetAllOk = false;

              const revTxt = [...blocks].reverse().join(sep);
              const revRes = cot.parse(revTxt);
              if (sigOf(revRes) !== baseSig) revAllOk = false;
              if (!checkOffsets(revTxt, revRes)) offsetAllOk = false;
            }

            const tightFkTxt =
              '收件人：林晓明联系电话：13812345678所在地区：广东省深圳市南山区详细地址：粤海街道高新南一道18号A座302室';
            const tightFkRes = cot.parse(tightFkTxt);
            const tightFkOk = sigOf(tightFkRes) === baseSig && checkOffsets(tightFkTxt, tightFkRes);

            const bjRes = cot.parse('王刚，13811112222，北京市海淀区中关村街道中关村大街27号');
            const bjOk =
              bjRes.standardizedFields.ADMIN2 === '北京市' &&
              bjRes.standardizedFields.ADMIN3 === '海淀区' &&
              bjRes.standardizedFields.RECIPIENT === '王刚';

            const passed = sepAllOk && revAllOk && offsetAllOk && tightFkOk && bjOk;
            return {
              passed,
              expected: '9种分隔符正向/逆序 100% 一致、紧贴表单键正确切分、直辖市无误降级、所有预测 Span 精确回映原文偏移',
              actual: `sep=${sepAllOk}, rev=${revAllOk}, offset=${offsetAllOk}, tightFk=${tightFkOk}, bj=${bjOk}`,
              detail: `baseSig=${baseSig}`,
            };
          }
        ),
    },
  ];
}

export function runMnsAutomatedTests(): TestCaseResult[] {
  return buildMnsTestTasks().map((task) => task.run());
}

export async function runMnsAutomatedTestsAsync(
  onTestComplete?: (result: TestCaseResult, index: number, total: number) => void
): Promise<TestCaseResult[]> {
  const tasks = buildMnsTestTasks();
  const results: TestCaseResult[] = [];
  for (let i = 0; i < tasks.length; i++) {
    await new Promise((resolve) => setTimeout(resolve, 16));
    const result = tasks[i].run();
    results.push(result);
    onTestComplete?.(result, i + 1, tasks.length);
  }
  return results;
}
