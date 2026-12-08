import React, { useCallback, useEffect, useRef, useState } from 'react';
import { AddressParserView } from './components/AddressParserView';
import { CotReasoningView } from './components/CotReasoningView';
import { DatasetsView } from './components/DatasetsView';
import { ProvenanceView } from './components/ProvenanceView';
import { TelemetryCharts } from './components/TelemetryCharts';
import { TestSuiteView } from './components/TestSuiteView';
import { TopologyGraph } from './components/TopologyGraph';
import {
  runCotDistillationAblation,
  runCotEdgeFeedbackAblation,
  runHierarchicalCotAblation,
  runSelfRefineCotAblation,
} from './mns/cot';
import { TASK_METADATA } from './mns/datasets';
import { BaselineTrainingSummary, CentralOrchestrator, DEFAULT_MNS_CONFIG } from './mns/orchestrator';
import { runMnsAutomatedTestsAsync } from './mns/testSuite';
import {
  CompositionReport,
  ConnectionEdge,
  CotAblationReport,
  CotDistillationReport,
  CotEdgeFeedbackReport,
  DynamicRouteDecision,
  ExpertSummary,
  JointInferenceReport,
  KnowledgePacket,
  MnsConfig,
  TaskId,
  TestCaseResult,
  TransferReport,
} from './mns/types';

type ActiveTab = 'experiment' | 'address' | 'cot' | 'provenance' | 'datasets' | 'tests';

interface SnapshotState {
  experts: ExpertSummary[];
  edges: ConnectionEdge[];
  packets: KnowledgePacket[];
  reports: TransferReport[];
  routeDecisions: DynamicRouteDecision[];
  composition: CompositionReport | null;
  jointInference: JointInferenceReport | null;
  baseline: BaselineTrainingSummary | null;
  baselineTrained: boolean;
}

function readOrchestratorState(orch: CentralOrchestrator): SnapshotState {
  return {
    experts: orch.getExpertSummaries(),
    edges: orch.getConnections(),
    packets: orch.getPackets(),
    reports: orch.getReports(),
    routeDecisions: orch.getRouteDecisions(),
    composition: orch.getLastCompositionReport(),
    jointInference: orch.getLastJointInferenceReport(),
    baseline: orch.getBaselineSummary(),
    baselineTrained: orch.isBaselineTrained(),
  };
}

export default function App() {
  const orchRef = useRef<CentralOrchestrator>(
    new CentralOrchestrator({
      ...DEFAULT_MNS_CONFIG,
      teacherEpochs: 70,
      studentTransferEpochs: 55,
    })
  );

  const [activeTab, setActiveTab] = useState<ActiveTab>('experiment');
  const [config, setConfig] = useState<MnsConfig>(orchRef.current.config);
  const [state, setState] = useState<SnapshotState>(() => readOrchestratorState(orchRef.current));
  const [selectedExpertId, setSelectedExpertId] = useState<string>('network_B');
  const [isBusy, setIsBusy] = useState<boolean>(false);
  const [busyLabel, setBusyLabel] = useState<string>('');
  const [lastActionNotice, setLastActionNotice] = useState<string>(
    '已初始化参数隔离的 CPU 专家网络（余弦学习率调度 + MNS 0.4 动态协作路由）。'
  );

  const [testResults, setTestResults] = useState<TestCaseResult[]>([]);
  const [testsRunning, setTestsRunning] = useState<boolean>(false);
  const [testProgress, setTestProgress] = useState<{ current: number; total: number }>({
    current: 0,
    total: 30,
  });
  const [cotRunning, setCotRunning] = useState<boolean>(false);
  const [cotHierarchical, setCotHierarchical] = useState<CotAblationReport | null>(null);
  const [cotSelfRefine, setCotSelfRefine] = useState<CotAblationReport | null>(null);
  const [cotDistillation, setCotDistillation] = useState<CotDistillationReport | null>(null);
  const [cotEdgeFeedback, setCotEdgeFeedback] = useState<CotEdgeFeedbackReport | null>(null);

  const syncFromOrch = useCallback(() => {
    setState(readOrchestratorState(orchRef.current));
  }, []);

  const yieldFrame = () => new Promise((resolve) => setTimeout(resolve, 16));

  const handleRunFullPipeline = useCallback(async () => {
    setIsBusy(true);
    setBusyLabel('运行完整流水线...');
    try {
      await yieldFrame();
      orchRef.current.reset(config);
      const base = orchRef.current.trainBaselines();
      syncFromOrch();
      await yieldFrame();
      const { hop1, hop2 } = orchRef.current.runMultiHopPropagation();
      syncFromOrch();
      await yieldFrame();
      const comp = orchRef.current.evaluateCollaborationComposition();
      orchRef.current.evaluateJointInference({ benchmarkMode: 'disjoint_3regime' });
      syncFromOrch();

      const bReport = hop1.report;
      const cReport = hop2?.report;
      if (bReport.outcome === 'ACCEPTED' && cReport?.outcome === 'ACCEPTED') {
        setLastActionNotice(
          `流水线完成（${base.durationMs + bReport.durationMs + cReport.durationMs} ms）· B MSE ${bReport.newTaskMseAfter.toFixed(5)} · C MSE ${cReport.newTaskMseAfter.toFixed(5)} · 多专家组合净收益 +${comp.collaborationGainPct.toFixed(2)}%`
        );
      } else {
        setLastActionNotice(
          `流水线触发保护机制：${bReport.rollbackReason ?? cReport?.rollbackReason ?? '校验未通过'}`
        );
      }
    } finally {
      setIsBusy(false);
      setBusyLabel('');
    }
  }, [config, syncFromOrch]);

  useEffect(() => {
    const timer = setTimeout(() => {
      void handleRunFullPipeline();
    }, 60);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleTrainBaselines = async () => {
    setIsBusy(true);
    setBusyLabel('训练基线模型...');
    try {
      await yieldFrame();
      orchRef.current.reset(config);
      const base = orchRef.current.trainBaselines();
      syncFromOrch();
      setLastActionNotice(
        `基线训练完成（${base.durationMs} ms）· 教师 A 留出集 MSE ${base.teacherHoldoutMse.toFixed(5)}`
      );
    } finally {
      setIsBusy(false);
      setBusyLabel('');
    }
  };

  const handleTransferAB = async () => {
    setIsBusy(true);
    setBusyLabel('执行 A → B 迁移...');
    try {
      await yieldFrame();
      orchRef.current.updateRuntimeConfig(config);
      if (!orchRef.current.isBaselineTrained()) {
        orchRef.current.trainBaselines();
      }
      const { report } = orchRef.current.transferKnowledge({
        sourceExpertId: 'network_A',
        targetExpertId: 'network_B',
        queryInputs: orchRef.current.datasets.transferQueryAB,
      });
      syncFromOrch();
      const statusText =
        report.outcome === 'ACCEPTED'
          ? '已接受'
          : report.outcome === 'ROLLED_BACK'
            ? '已回滚'
            : '已拒绝';
      setLastActionNotice(
        `A → B ${statusText}：新任务 MSE ${report.newTaskMseBefore.toFixed(5)} -> ${report.newTaskMseAfter.toFixed(5)}`
      );
    } finally {
      setIsBusy(false);
      setBusyLabel('');
    }
  };

  const handlePropagateBC = async () => {
    setIsBusy(true);
    setBusyLabel('执行 B → C 传播...');
    try {
      await yieldFrame();
      orchRef.current.updateRuntimeConfig(config);
      const packets = orchRef.current.getPackets();
      const acceptedB = [...packets]
        .reverse()
        .find((p) => p.targetExpertId === 'network_B');

      if (!acceptedB) {
        setLastActionNotice('请先完成 A → B 知识迁移，再执行 B → C 多跳传播。');
        return;
      }

      const { report } = orchRef.current.transferKnowledge({
        sourceExpertId: 'network_B',
        targetExpertId: 'network_C',
        queryInputs: orchRef.current.datasets.transferQueryBC,
        parentPacket: acceptedB,
      });
      syncFromOrch();
      const statusText =
        report.outcome === 'ACCEPTED'
          ? '已接受'
          : report.outcome === 'ROLLED_BACK'
            ? '已回滚'
            : '已拒绝';
      setLastActionNotice(
        `B → C ${statusText}：新任务 MSE ${report.newTaskMseBefore.toFixed(5)} -> ${report.newTaskMseAfter.toFixed(5)}`
      );
    } finally {
      setIsBusy(false);
      setBusyLabel('');
    }
  };

  const handleInjectPoison = async () => {
    setIsBusy(true);
    setBusyLabel('注入投毒测试回滚...');
    try {
      await yieldFrame();
      orchRef.current.updateRuntimeConfig(config);
      const { report } = orchRef.current.injectPoisonedTransfer('network_B');
      syncFromOrch();
      setLastActionNotice(
        `已向 network_B 注入投毒知识包 · 处理结果：${report.outcome === 'ROLLED_BACK' ? '已自动回滚快照' : report.outcome}（${report.rollbackReason ?? '未触发回滚'}）`
      );
    } finally {
      setIsBusy(false);
      setBusyLabel('');
    }
  };

  const handleDynamicRoutingAndPrune = async () => {
    setIsBusy(true);
    setBusyLabel('执行动态路由与剪枝...');
    try {
      await yieldFrame();
      orchRef.current.updateRuntimeConfig(config);
      const decision = orchRef.current.registerDynamicCandidateAndRoute('network_C');
      syncFromOrch();
      setLastActionNotice(decision.summary);
    } finally {
      setIsBusy(false);
      setBusyLabel('');
    }
  };

  const handleEvaluateComposition = async () => {
    setIsBusy(true);
    setBusyLabel('评估专家组合与联合推理...');
    try {
      await yieldFrame();
      orchRef.current.updateRuntimeConfig(config);
      const comp = orchRef.current.evaluateCollaborationComposition();
      const joint = orchRef.current.evaluateJointInference({ benchmarkMode: 'disjoint_3regime' });
      const top1 = joint.strategies.find((s) => s.strategy === 'top1_gating');
      syncFromOrch();
      setLastActionNotice(
        `多专家联合推理评估完成：最佳单专家 ${comp.bestSingleExpertId} (${comp.bestSingleMse.toFixed(5)}) -> 组合 (${comp.composedMse.toFixed(5)})，Top-1 稀疏门控 MSE ${top1?.holdoutMse.toFixed(5) ?? '—'}（仅 1 次专家调用/样本）`
      );
    } finally {
      setIsBusy(false);
      setBusyLabel('');
    }
  };

  const handleReset = () => {
    orchRef.current.reset(config);
    syncFromOrch();
    setLastActionNotice('已重置全部专家参数、快照记录、动态路由与 EMA 连接图权重。');
  };

  const handleExportGraph = () => {
    const json = orchRef.current.exportConnectionsJson();
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `mns_0_4_connections_${config.taskLabel}.json`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const handleRunTests = async () => {
    setTestsRunning(true);
    setTestResults([]);
    setTestProgress({ current: 0, total: 23 });
    try {
      await runMnsAutomatedTestsAsync((result, current, total) => {
        setTestProgress({ current, total });
        setTestResults((prev) => [...prev, result]);
      });
    } finally {
      setTestsRunning(false);
    }
  };

  const handleRunCotAblation = async () => {
    setCotRunning(true);
    try {
      await yieldFrame();
      setCotDistillation(runCotDistillationAblation({ seed: config.seed }));
      await yieldFrame();
      setCotEdgeFeedback(runCotEdgeFeedbackAblation({ seed: config.seed }));
      await yieldFrame();
      setCotHierarchical(runHierarchicalCotAblation({ seed: config.seed }));
      await yieldFrame();
      setCotSelfRefine(runSelfRefineCotAblation({ seed: config.seed }));
    } finally {
      setCotRunning(false);
    }
  };

  const expertA = state.experts.find((e) => e.expertId === 'network_A');
  const expertB = state.experts.find((e) => e.expertId === 'network_B');
  const expertC = state.experts.find((e) => e.expertId === 'network_C');

  const latestBReport = [...state.reports]
    .reverse()
    .find((r) => r.targetExpertId === 'network_B' && r.outcome === 'ACCEPTED');
  const latestCReport = [...state.reports]
    .reverse()
    .find((r) => r.targetExpertId === 'network_C' && r.outcome === 'ACCEPTED');

  const parityPoints = orchRef.current.getHoldoutParitySample(selectedExpertId, 160);

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      <header className="bg-white border-b border-slate-200 px-6 py-3.5 flex items-center justify-between gap-8">
        <a
          href="#experiment"
          onClick={(e) => {
            e.preventDefault();
            setActiveTab('experiment');
          }}
          className="text-base font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
        >
          MNS 实验台
        </a>

        <nav className="flex items-center gap-6 text-sm font-medium text-slate-600">
          {(
            [
              { id: 'experiment', label: '实验控制台' },
              { id: 'address', label: '地址解析' },
              { id: 'cot', label: '思维链推理' },
              { id: 'provenance', label: '知识溯源' },
              { id: 'datasets', label: '训练数据' },
              { id: 'tests', label: '自动测试' },
            ] as Array<{ id: ActiveTab; label: string }>
          ).map((item) => {
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                className={`py-1 border-b-2 transition-colors whitespace-nowrap shrink-0 ${
                  active
                    ? 'border-blue-600 text-slate-900 font-semibold'
                    : 'border-transparent hover:text-slate-900'
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </nav>

        <div className="shrink-0">
          <button
            type="button"
            disabled={isBusy}
            onClick={() => void handleRunFullPipeline()}
            className="px-4 py-2 text-xs font-medium bg-blue-600 text-white rounded-md hover:bg-blue-700 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
          >
            {isBusy ? busyLabel : '运行完整流水线'}
          </button>
        </div>
      </header>

      <main className="flex-1 max-w-[1440px] w-full mx-auto px-6 py-6">
        {activeTab === 'experiment' && (
          <div className="flex flex-col lg:flex-row gap-6 items-start">
            <aside className="w-full lg:w-[340px] shrink-0 bg-white border border-slate-200 rounded-lg divide-y divide-slate-200">
              <div className="p-5">
                <h1 className="text-sm font-semibold text-slate-900">
                  01. 实验参数配置
                </h1>
                <p className="text-xs text-slate-500 mt-1">
                  调整目标函数、学习率衰减、Replay 混合比例及动态剪枝阈值。
                </p>

                <div className="mt-4 space-y-4 text-xs">
                  <div>
                    <label htmlFor="task-select" className="block font-medium text-slate-700 mb-1">
                      目标数学任务
                    </label>
                    <select
                      id="task-select"
                      value={config.taskLabel}
                      disabled={isBusy}
                      onChange={(e) => {
                        const nextTask = e.target.value as TaskId;
                        const updated = { ...config, taskLabel: nextTask };
                        setConfig(updated);
                        orchRef.current.reset(updated);
                        syncFromOrch();
                      }}
                      className="w-full px-3 py-2 bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600"
                    >
                      <option value="multiply">乘法任务 · x1 * x2</option>
                      <option value="quadratic_mix">二次混合 · 0.7x1² - 0.5x2² + 0.3x1x2</option>
                      <option value="sin_cos_wave">正余弦曲面 · 0.6sin(πx1)cos(πx2/2)</option>
                    </select>
                    <div className="mt-1 font-mono text-[11px] text-slate-500">
                      {TASK_METADATA[config.taskLabel].formula}
                    </div>
                  </div>

                  <div className="flex items-center justify-between">
                    <label htmlFor="lr-decay-toggle" className="font-medium text-slate-700">
                      余弦学习率衰减
                    </label>
                    <button
                      id="lr-decay-toggle"
                      type="button"
                      disabled={isBusy}
                      onClick={() =>
                        setConfig((prev) => ({
                          ...prev,
                          lrDecay: prev.lrDecay === 'cosine' ? 'constant' : 'cosine',
                        }))
                      }
                      className={`px-3 py-1 rounded text-xs font-medium border transition-colors whitespace-nowrap ${
                        config.lrDecay === 'cosine'
                          ? 'bg-slate-900 text-white border-slate-900'
                          : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-50'
                      }`}
                    >
                      {config.lrDecay === 'cosine' ? '余弦衰减' : '恒定步长'}
                    </button>
                  </div>

                  <div className="flex items-center justify-between">
                    <label htmlFor="replay-toggle" className="font-medium text-slate-700">
                      Replay 混合训练
                    </label>
                    <button
                      id="replay-toggle"
                      type="button"
                      disabled={isBusy}
                      onClick={() =>
                        setConfig((prev) => ({ ...prev, replayEnabled: !prev.replayEnabled }))
                      }
                      className={`px-3 py-1 rounded text-xs font-medium border transition-colors whitespace-nowrap ${
                        config.replayEnabled
                          ? 'bg-slate-900 text-white border-slate-900'
                          : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-50'
                      }`}
                    >
                      {config.replayEnabled ? '已开启' : '已关闭'}
                    </button>
                  </div>

                  <div>
                    <div className="flex justify-between mb-1">
                      <label htmlFor="replay-ratio" className="font-medium text-slate-700">
                        Replay 旧任务混合比例
                      </label>
                      <span className="font-mono tabular-nums text-slate-900">
                        {Math.round(config.replayRatio * 100)}%
                      </span>
                    </div>
                    <input
                      id="replay-ratio"
                      type="range"
                      min={0}
                      max={0.5}
                      step={0.05}
                      disabled={isBusy || !config.replayEnabled}
                      value={config.replayRatio}
                      onChange={(e) =>
                        setConfig((prev) => ({
                          ...prev,
                          replayRatio: Number.parseFloat(e.target.value),
                        }))
                      }
                      className="w-full accent-blue-600"
                    />
                  </div>

                  <div className="grid grid-cols-2 gap-3">
                    <div>
                      <label htmlFor="prune-thresh" className="block font-medium text-slate-700 mb-1">
                        边权剪枝阈值
                      </label>
                      <input
                        id="prune-thresh"
                        type="number"
                        step={0.05}
                        min={0.05}
                        max={0.6}
                        disabled={isBusy}
                        value={config.pruneThreshold}
                        onChange={(e) =>
                          setConfig((prev) => ({
                            ...prev,
                            pruneThreshold: Number.parseFloat(e.target.value) || 0.25,
                          }))
                        }
                        className="w-full px-2.5 py-1.5 font-mono tabular-nums border border-slate-300 rounded-md"
                      />
                    </div>
                    <div>
                      <label htmlFor="max-hops" className="block font-medium text-slate-700 mb-1">
                        最大传播跳数
                      </label>
                      <input
                        id="max-hops"
                        type="number"
                        min={1}
                        max={4}
                        disabled={isBusy}
                        value={config.maxHops}
                        onChange={(e) =>
                          setConfig((prev) => ({
                            ...prev,
                            maxHops: Number.parseInt(e.target.value, 10) || 3,
                          }))
                        }
                        className="w-full px-2.5 py-1.5 font-mono tabular-nums border border-slate-300 rounded-md"
                      />
                    </div>
                  </div>
                </div>
              </div>

              <div className="p-5 space-y-2">
                <h2 className="text-xs font-semibold text-slate-900 mb-2">
                  02. 分步与动态协作执行
                </h2>
                <button
                  type="button"
                  disabled={isBusy}
                  onClick={() => void handleTrainBaselines()}
                  className="w-full py-2 px-3 text-xs font-medium text-slate-900 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors text-left flex items-center justify-between"
                >
                  <span>1. 训练教师与学生基线模型</span>
                  <span className="font-mono text-slate-500">
                    {state.baselineTrained ? '就绪' : '待训练'}
                  </span>
                </button>
                <button
                  type="button"
                  disabled={isBusy}
                  onClick={() => void handleTransferAB()}
                  className="w-full py-2 px-3 text-xs font-medium text-slate-900 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors text-left flex items-center justify-between"
                >
                  <span>2. 知识迁移 (A → B)</span>
                  <span className="font-mono text-slate-500">第 1 跳</span>
                </button>
                <button
                  type="button"
                  disabled={isBusy}
                  onClick={() => void handlePropagateBC()}
                  className="w-full py-2 px-3 text-xs font-medium text-slate-900 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors text-left flex items-center justify-between"
                >
                  <span>3. 多跳重封装传播 (B → C)</span>
                  <span className="font-mono text-slate-500">第 2 跳</span>
                </button>
                <button
                  type="button"
                  disabled={isBusy}
                  onClick={() => void handleDynamicRoutingAndPrune()}
                  className="w-full py-2 px-3 text-xs font-medium text-blue-900 bg-blue-50 hover:bg-blue-100 border border-blue-200 rounded-md transition-colors text-left flex items-center justify-between"
                >
                  <span>4. 动态路由与噪声边剪枝 (含 D)</span>
                  <span className="font-mono text-blue-700">MNS 0.4</span>
                </button>
                <button
                  type="button"
                  disabled={isBusy}
                  onClick={() => void handleEvaluateComposition()}
                  className="w-full py-2 px-3 text-xs font-medium text-emerald-900 bg-emerald-50 hover:bg-emerald-100 border border-emerald-200 rounded-md transition-colors text-left flex items-center justify-between"
                >
                  <span>5. 自动组合与联合推理策略对比</span>
                  <span className="font-mono text-emerald-700">MNS 0.5</span>
                </button>
                <button
                  type="button"
                  disabled={isBusy}
                  onClick={() => void handleInjectPoison()}
                  className="w-full py-2 px-3 text-xs font-medium text-amber-900 bg-amber-50 hover:bg-amber-100 border border-amber-200 rounded-md transition-colors text-left flex items-center justify-between"
                >
                  <span>6. 注入投毒知识包（验证回滚）</span>
                  <span className="font-mono text-amber-700">保护测试</span>
                </button>
                <button
                  type="button"
                  disabled={isBusy}
                  onClick={handleReset}
                  className="w-full py-2 px-3 text-xs font-medium text-slate-600 hover:text-slate-900 border border-slate-200 hover:bg-slate-50 rounded-md transition-colors"
                >
                  重置网络状态
                </button>
              </div>

              <div className="p-5">
                <div className="flex items-center justify-between mb-3">
                  <h2 className="text-xs font-semibold text-slate-900">
                    03. EMA 连接图与剪枝状态
                  </h2>
                  <button
                    type="button"
                    onClick={handleExportGraph}
                    className="text-xs font-medium text-blue-600 hover:text-blue-800 whitespace-nowrap"
                  >
                    导出 JSON
                  </button>
                </div>
                <div className="space-y-2 text-xs font-mono tabular-nums">
                  {state.edges.map((edge) => (
                    <div
                      key={`${edge.from}-${edge.to}`}
                      className="flex items-center justify-between py-1.5 border-b last:border-b-0 border-slate-100"
                    >
                      <span className={edge.active ? 'text-slate-700' : 'text-rose-700 line-through'}>
                        {edge.from} → {edge.to}
                      </span>
                      <span className={`font-semibold ${edge.active ? 'text-slate-900' : 'text-rose-700'}`}>
                        {edge.active ? `w=${edge.weight.toFixed(3)}` : `剪枝 (${edge.weight.toFixed(3)})`}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </aside>

            <div className="flex-1 min-w-0 space-y-6">
              <div className="bg-white border border-slate-200 rounded-lg px-5 py-3 flex flex-col sm:flex-row sm:items-center justify-between gap-2 text-xs">
                <span className="text-slate-700 font-medium">{lastActionNotice}</span>
                <span className="font-mono tabular-nums text-slate-500 whitespace-nowrap shrink-0">
                  种子 {config.seed} · 留出集 1,500 条
                </span>
              </div>

              <div className="bg-white border border-slate-200 rounded-lg grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 divide-y sm:divide-y-0 sm:divide-x divide-slate-200">
                <div className="p-4">
                  <div className="text-xs text-slate-500">教师 A 留出集 MSE</div>
                  <div className="text-2xl font-mono tabular-nums font-semibold text-slate-900 mt-1">
                    {expertA?.newTaskHoldoutMse !== null && expertA?.newTaskHoldoutMse !== undefined
                      ? expertA.newTaskHoldoutMse.toFixed(5)
                      : '—'}
                  </div>
                  <div className="text-xs font-mono text-slate-500 mt-1">
                    {expertA?.modelVersion ?? 'v1.0.0'} · {config.lrDecay === 'cosine' ? '余弦衰减' : '恒定步长'}
                  </div>
                </div>

                <div className="p-4">
                  <div className="text-xs text-slate-500">学生 B 新任务 MSE</div>
                  <div className="text-2xl font-mono tabular-nums font-semibold text-slate-900 mt-1">
                    {expertB?.newTaskHoldoutMse !== null && expertB?.newTaskHoldoutMse !== undefined
                      ? expertB.newTaskHoldoutMse.toFixed(5)
                      : '—'}
                  </div>
                  <div className="text-xs font-mono tabular-nums text-emerald-700 mt-1">
                    {latestBReport
                      ? `第 1 跳下降 ${latestBReport.newTaskImprovementPct.toFixed(2)}%`
                      : '等待第 1 跳迁移'}
                  </div>
                </div>

                <div className="p-4">
                  <div className="text-xs text-slate-500">学生 C 多跳 MSE</div>
                  <div className="text-2xl font-mono tabular-nums font-semibold text-slate-900 mt-1">
                    {expertC?.newTaskHoldoutMse !== null && expertC?.newTaskHoldoutMse !== undefined
                      ? expertC.newTaskHoldoutMse.toFixed(5)
                      : '—'}
                  </div>
                  <div className="text-xs font-mono tabular-nums text-slate-600 mt-1">
                    {latestCReport
                      ? `第 2 跳下降 ${latestCReport.newTaskImprovementPct.toFixed(2)}%`
                      : '等待第 2 跳传播'}
                  </div>
                </div>

                <div className="p-4">
                  <div className="text-xs text-slate-500">多专家协作净收益 (MNS 0.4)</div>
                  <div className="text-2xl font-mono tabular-nums font-semibold text-slate-900 mt-1">
                    {state.composition ? `+${state.composition.collaborationGainPct.toFixed(2)}%` : '—'}
                  </div>
                  <div className="text-xs font-mono tabular-nums text-blue-700 mt-1">
                    {state.composition
                      ? `组合 ${state.composition.composedMse.toFixed(5)} vs 单专家 ${state.composition.bestSingleMse.toFixed(5)}`
                      : '待运行组合评估'}
                  </div>
                </div>
              </div>

              <TopologyGraph
                experts={state.experts}
                edges={state.edges}
                reports={state.reports}
                selectedExpertId={selectedExpertId}
                onSelectExpert={setSelectedExpertId}
              />

              {/* MNS 0.4 自动专家组合与协作收益评估面板 */}
              {state.composition && (
                <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
                  <div className="px-5 py-3.5 border-b border-slate-200 flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                    <div>
                      <h3 className="text-sm font-semibold text-slate-900">
                        自动专家组合与协作收益评估（多域 900 条独立留出集）
                      </h3>
                      <p className="text-xs text-slate-500 mt-0.5">
                        协调器基于校准子集误差自动生成分域门控权重，对比单专家独立完成与多专家协作的误差改善
                      </p>
                    </div>
                    <div className="text-xs font-mono tabular-nums text-emerald-700 font-semibold whitespace-nowrap">
                      净收益 +{state.composition.collaborationGainPct.toFixed(2)}%
                    </div>
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left border-collapse text-xs">
                      <thead>
                        <tr className="bg-slate-50 border-b border-slate-200 text-slate-600 font-medium">
                          <th className="py-2.5 px-4">子任务域</th>
                          <th className="py-2.5 px-4">自动路由主专家</th>
                          <th className="py-2.5 px-4 text-right">门控分配权重</th>
                          <th className="py-2.5 px-4 text-right">最佳单专家 MSE</th>
                          <th className="py-2.5 px-4 text-right">多专家组合 MSE</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-200">
                        {state.composition.regimeBreakdown.map((reg) => (
                          <tr key={reg.regimeLabel} className="hover:bg-slate-50/70">
                            <td className="py-2.5 px-4 font-medium text-slate-900">{reg.regimeLabel}</td>
                            <td className="py-2.5 px-4 font-mono text-blue-700">{reg.assignedExpertId}</td>
                            <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700">
                              {(reg.assignedWeight * 100).toFixed(1)}%
                            </td>
                            <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-600">
                              {reg.bestSingleMse.toFixed(5)}
                            </td>
                            <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-900 font-semibold">
                              {reg.composedMse.toFixed(5)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* MNS 0.5 多专家联合推理策略对照面板 */}
              {state.jointInference && (
                <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
                  <div className="px-5 py-3.5 border-b border-slate-200 flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                    <div>
                      <h3 className="text-sm font-semibold text-slate-900">
                        多专家联合推理策略对照（MNS 0.5 · 独立校准集 {state.jointInference.calibrationSamples} 条 / 留出集 {state.jointInference.holdoutSamples} 条）
                      </h3>
                      <p className="text-xs text-slate-500 mt-0.5">
                        共享输出契约 {state.jointInference.contract.contractId} · 自动校准温度 T_soft={state.jointInference.selectedSoftTemperature} · 对比误差、调用次数与延迟
                      </p>
                    </div>
                    <div className="text-xs font-mono tabular-nums text-blue-700 font-semibold whitespace-nowrap">
                      最优单专家 {state.jointInference.oracleBestSingleExpertId} ({state.jointInference.oracleBestSingleMse.toFixed(5)})
                    </div>
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left border-collapse text-xs">
                      <thead>
                        <tr className="bg-slate-50 border-b border-slate-200 text-slate-600 font-medium">
                          <th className="py-2.5 px-4">推理策略</th>
                          <th className="py-2.5 px-4 text-right">留出集 MSE</th>
                          <th className="py-2.5 px-4 text-right">相对最佳单专家</th>
                          <th className="py-2.5 px-4 text-right">平均专家调用</th>
                          <th className="py-2.5 px-4 text-right">批延迟 (ms)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-200">
                        {state.jointInference.strategies.map((st) => (
                          <tr key={st.strategy} className="hover:bg-slate-50/70">
                            <td className="py-2.5 px-4 font-mono font-medium text-slate-900">
                              {st.strategy}
                            </td>
                            <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-900 font-semibold">
                              {st.holdoutMse.toFixed(5)}
                            </td>
                            <td
                              className={`py-2.5 px-4 text-right font-mono tabular-nums font-medium ${
                                st.gainVsBestSinglePct > 0 ? 'text-emerald-700' : 'text-slate-600'
                              }`}
                            >
                              {st.gainVsBestSinglePct >= 0 ? '+' : ''}
                              {st.gainVsBestSinglePct.toFixed(2)}%
                            </td>
                            <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700">
                              {st.avgExpertCalls.toFixed(2)} / 样本
                            </td>
                            <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-600">
                              {st.latencyMs.toFixed(2)} ms
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              <TelemetryCharts
                teacherCurve={state.baseline?.teacherCurve ?? []}
                reports={state.reports}
                parityPoints={parityPoints}
                selectedExpertId={selectedExpertId}
              />

              {state.reports.length > 0 && (
                <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
                  <div className="px-5 py-3.5 border-b border-slate-200 flex items-center justify-between">
                    <h3 className="text-sm font-semibold text-slate-900">
                      知识传输与快照回滚审计记录
                    </h3>
                    <button
                      type="button"
                      onClick={() => setActiveTab('provenance')}
                      className="text-xs font-medium text-blue-600 hover:text-blue-800 whitespace-nowrap"
                    >
                      查看完整溯源链 →
                    </button>
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left border-collapse text-xs">
                      <thead>
                        <tr className="bg-slate-50 border-b border-slate-200 text-slate-600 font-medium">
                          <th className="py-2.5 px-4">传输路径</th>
                          <th className="py-2.5 px-4">知识包 ID</th>
                          <th className="py-2.5 px-4">父包 ID</th>
                          <th className="py-2.5 px-4">处理结果</th>
                          <th className="py-2.5 px-4 text-right">新任务 MSE（前 → 后）</th>
                          <th className="py-2.5 px-4 text-right">旧任务 MSE（前 → 后）</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-200">
                        {state.reports.map((r) => (
                          <tr key={r.id} className="hover:bg-slate-50/70">
                            <td className="py-2.5 px-4 font-mono text-slate-900 whitespace-nowrap">
                              {r.sourceExpertId} → {r.targetExpertId} (第 {r.hopCount} 跳)
                            </td>
                            <td className="py-2.5 px-4 font-mono text-slate-600 whitespace-nowrap">
                              {r.packetId}
                            </td>
                            <td className="py-2.5 px-4 font-mono text-slate-500 whitespace-nowrap">
                              {r.parentKnowledgeId ?? 'null'}
                            </td>
                            <td className="py-2.5 px-4 font-medium whitespace-nowrap">
                              {r.outcome === 'ACCEPTED' && (
                                <span className="text-emerald-700">● 已接受</span>
                              )}
                              {r.outcome === 'ROLLED_BACK' && (
                                <span className="text-amber-700">↺ 已回滚</span>
                              )}
                              {r.outcome === 'REJECTED_VALIDATION' && (
                                <span className="text-rose-700">✕ 已拒绝</span>
                              )}
                            </td>
                            <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-800 whitespace-nowrap">
                              {r.newTaskMseBefore.toFixed(5)} → {r.newTaskMseAfter.toFixed(5)}
                            </td>
                            <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-600 whitespace-nowrap">
                              {r.oldTaskMseBefore !== null && r.oldTaskMseAfter !== null
                                ? `${r.oldTaskMseBefore.toFixed(5)} → ${r.oldTaskMseAfter.toFixed(5)}`
                                : '无'}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          </div>
        )}

        {activeTab === 'address' && <AddressParserView />}

        {activeTab === 'cot' && (
          <CotReasoningView
            hierarchicalReport={cotHierarchical}
            selfRefineReport={cotSelfRefine}
            distillationReport={cotDistillation}
            edgeFeedbackReport={cotEdgeFeedback}
            isRunning={cotRunning}
            onRunAblation={() => void handleRunCotAblation()}
          />
        )}

        {activeTab === 'provenance' && (
          <ProvenanceView packets={state.packets} reports={state.reports} />
        )}

        {activeTab === 'datasets' && (
          <DatasetsView
            bundle={orchRef.current.datasets}
            onRegenerateSeed={(newSeed) => {
              const updated = { ...config, seed: newSeed };
              setConfig(updated);
              orchRef.current.reset(updated);
              syncFromOrch();
              setLastActionNotice(`已使用种子 ${newSeed} 重新生成全部训练与留出数据集。`);
            }}
          />
        )}

        {activeTab === 'tests' && (
          <TestSuiteView
            results={testResults}
            isRunning={testsRunning}
            progressCurrent={testProgress.current}
            progressTotal={testProgress.total}
            onRunTests={() => void handleRunTests()}
          />
        )}
      </main>
    </div>
  );
}
