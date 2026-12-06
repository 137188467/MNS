import React from 'react';
import {
  CotAblationReport,
  CotDistillationReport,
  CotEdgeFeedbackReport,
  ReasoningTrace,
} from '../mns/types';

interface CotReasoningViewProps {
  hierarchicalReport: CotAblationReport | null;
  selfRefineReport: CotAblationReport | null;
  distillationReport: CotDistillationReport | null;
  edgeFeedbackReport: CotEdgeFeedbackReport | null;
  isRunning: boolean;
  onRunAblation: () => void;
}

const TraceCard: React.FC<{ trace: ReasoningTrace; title: string }> = ({ trace, title }) => (
  <div className="border border-slate-200 rounded-lg p-4 bg-slate-50/60 space-y-3">
    <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
      <div className="font-semibold text-slate-900">
        {title}{' '}
        <span className="font-mono font-normal text-slate-500">({trace.chainId})</span>
      </div>
      <div className="flex items-center gap-3 font-mono tabular-nums text-slate-600">
        <span>输入 ({Object.entries(trace.initialInputs).map(([k, v]) => `${k}=${v.toFixed(2)}`).join(', ')})</span>
        <span className="text-blue-700 font-semibold">终值 y={trace.finalOutput.toFixed(4)}</span>
        <span>调用 {trace.totalExpertCalls} 次</span>
        {trace.backtrackCount > 0 && (
          <span className="px-1.5 py-0.5 rounded bg-amber-100 text-amber-800 font-semibold">
            ↺ 回溯 {trace.backtrackCount} 次
          </span>
        )}
      </div>
    </div>

    <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
      {trace.steps.map((st) => (
        <div
          key={`${trace.chainId}-${st.stepIndex}`}
          className={`rounded-md border p-3 bg-white text-xs space-y-1.5 ${
            st.backtracked ? 'border-amber-300 ring-1 ring-amber-200' : 'border-slate-200'
          }`}
        >
          <div className="flex items-center justify-between gap-2">
            <span className="font-semibold text-slate-900">
              Step {st.stepIndex}: {st.outputKey}
            </span>
            <span
              className={`font-mono text-[11px] px-1.5 py-0.5 rounded ${
                st.backtracked
                  ? 'bg-amber-50 text-amber-800'
                  : st.verified
                    ? 'bg-emerald-50 text-emerald-700'
                    : 'bg-rose-50 text-rose-700'
              }`}
            >
              {st.backtracked ? '校验回溯通过' : st.verified ? '契约通过' : '已截断'}
            </span>
          </div>
          <p className="text-[11px] text-slate-500 leading-relaxed">{st.description}</p>
          <div className="font-mono tabular-nums text-[11px] text-slate-700 pt-1 border-t border-slate-100 space-y-0.5">
            <div>专家：{st.expertId}</div>
            <div>
              输入：[{st.inputKeys.map((k, i) => `${k}=${st.inputValues[i].toFixed(3)}`).join(', ')}]
            </div>
            <div className="text-slate-900 font-semibold">
              写入草稿 {st.outputKey} = {st.finalValue.toFixed(4)}
            </div>
            {st.fallbackReason && (
              <div className="text-amber-700">拦截主候选：{st.fallbackReason}</div>
            )}
          </div>
        </div>
      ))}
    </div>
  </div>
);

const ReportTable: React.FC<{ title: string; subtitle: string; report: CotAblationReport }> = ({
  title,
  subtitle,
  report,
}) => (
  <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
    <div className="px-5 py-3.5 border-b border-slate-200 flex flex-col sm:flex-row sm:items-center justify-between gap-2">
      <div>
        <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
        <p className="text-xs text-slate-500 mt-0.5">{subtitle}</p>
      </div>
      <span className="text-xs font-mono tabular-nums text-slate-500">
        训练 {report.trainSamples} 条 · 留出 {report.holdoutSamples} 条 · seed {report.seed}
      </span>
    </div>
    <div className="overflow-x-auto">
      <table className="w-full text-left border-collapse text-xs">
        <thead>
          <tr className="bg-slate-50 border-b border-slate-200 text-slate-600 font-medium">
            <th className="py-2.5 px-4">方法</th>
            <th className="py-2.5 px-4 text-right">留出集 MSE</th>
            <th className="py-2.5 px-4 text-right">相对 Direct 改善</th>
            <th className="py-2.5 px-4 text-right">步数 / 调用</th>
            <th className="py-2.5 px-4 text-right">步级回溯率</th>
            <th className="py-2.5 px-4 text-right">参数量</th>
            <th className="py-2.5 px-4 text-right">延迟 (us/样本)</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-200">
          {report.methods.map((m) => (
            <tr key={m.method} className="hover:bg-slate-50/70">
              <td className="py-2.5 px-4 font-mono font-medium text-slate-900">{m.method}</td>
              <td className="py-2.5 px-4 text-right font-mono tabular-nums font-semibold text-slate-900">
                {m.holdoutMse.toFixed(5)}
              </td>
              <td
                className={`py-2.5 px-4 text-right font-mono tabular-nums font-semibold ${
                  m.gainVsDirectPct > 20 ? 'text-emerald-700' : 'text-slate-600'
                }`}
              >
                {m.gainVsDirectPct >= 0 ? '+' : ''}
                {m.gainVsDirectPct.toFixed(2)}%
              </td>
              <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700">
                {m.avgSteps.toFixed(0)} 步 / {m.avgExpertCalls.toFixed(2)} 次
              </td>
              <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-600">
                {m.backtrackRatePct.toFixed(1)}%
              </td>
              <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-600">
                {m.parameterCount.toLocaleString()}
              </td>
              <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-600">
                {m.usPerSample.toFixed(1)} us
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  </div>
);

export const CotReasoningView: React.FC<CotReasoningViewProps> = ({
  hierarchicalReport,
  selfRefineReport,
  distillationReport,
  edgeFeedbackReport,
  isRunning,
  onRunAblation,
}) => {
  return (
    <div className="space-y-6">
      <div className="bg-white border border-slate-200 rounded-lg p-5 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            结构化多步专家思维链（CoT Phase 1–3：多步推理 · 轨迹蒸馏 · EMA 回溯剪枝）
          </h2>
          <p className="text-xs text-slate-500 mt-1">
            覆盖显式草稿纸、步级契约回溯、KnowledgePacket(reasoning_trace) 轨迹蒸馏对比，以及步级故障联动协调器 EMA 边权自动剪枝闭环。
          </p>
        </div>
        <button
          type="button"
          disabled={isRunning}
          onClick={onRunAblation}
          className="px-4 py-2 text-xs font-semibold text-white bg-slate-900 hover:bg-slate-800 disabled:opacity-50 rounded-md whitespace-nowrap"
        >
          {isRunning ? '正在运行 CoT 全流程实验...' : '运行 CoT Phase 1–3 全流程实验'}
        </button>
      </div>

      {!hierarchicalReport && !selfRefineReport && !distillationReport && !edgeFeedbackReport ? (
        <div className="bg-white border border-dashed border-slate-300 rounded-lg p-10 text-center text-xs text-slate-500">
          点击右上角按钮即可在浏览器 CPU 中运行分层复合链、迭代自精修链、CoT 轨迹蒸馏对比与步级回溯 EMA 闭环剪枝实验。
        </div>
      ) : (
        <>
          {distillationReport && (
            <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
              <div className="px-5 py-3.5 border-b border-slate-200 flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">
                    Phase 3.1：CoT 轨迹知识包蒸馏 vs 终值伪标签蒸馏（{distillationReport.querySamples} 条同源查询）
                  </h3>
                  <p className="text-xs text-slate-500 mt-0.5">
                    教师链留出集 MSE={distillationReport.teacherChainMse.toFixed(5)} · 所有学生均携带 Replay 旧任务保护与快照回滚护栏
                  </p>
                </div>
                <span
                  className={`text-xs font-mono px-2 py-1 rounded whitespace-nowrap ${
                    distillationReport.tamperedPacketRejected
                      ? 'bg-emerald-50 text-emerald-700'
                      : 'bg-rose-50 text-rose-700'
                  }`}
                >
                  {distillationReport.tamperedPacketRejected
                    ? '✓ 中间步篡改包已被 SHA-256 拦截'
                    : '✕ 篡改包未拦截'}
                </span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="bg-slate-50 border-b border-slate-200 text-slate-600 font-medium">
                      <th className="py-2.5 px-4">学生方案</th>
                      <th className="py-2.5 px-4">知识包类型</th>
                      <th className="py-2.5 px-4">结果</th>
                      <th className="py-2.5 px-4 text-right">新任务留出 MSE</th>
                      <th className="py-2.5 px-4 text-right">相对伪标签改善</th>
                      <th className="py-2.5 px-4 text-right">旧任务 MSE（前 → 后）</th>
                      <th className="py-2.5 px-4 text-right">参数量</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200">
                    {distillationReport.methods.map((m) => (
                      <tr key={m.method} className="hover:bg-slate-50/70">
                        <td className="py-2.5 px-4 font-mono font-medium text-slate-900">{m.method}</td>
                        <td className="py-2.5 px-4 font-mono text-blue-700">{m.knowledgeType}</td>
                        <td className="py-2.5 px-4 font-medium">
                          <span
                            className={
                              m.outcome === 'ACCEPTED' ? 'text-emerald-700' : 'text-amber-700'
                            }
                          >
                            {m.outcome}
                          </span>
                        </td>
                        <td className="py-2.5 px-4 text-right font-mono tabular-nums font-semibold text-slate-900">
                          {m.holdoutMse.toFixed(5)}
                        </td>
                        <td
                          className={`py-2.5 px-4 text-right font-mono tabular-nums font-semibold ${
                            m.gainVsPseudoPct > 20 ? 'text-emerald-700' : 'text-slate-600'
                          }`}
                        >
                          {m.gainVsPseudoPct >= 0 ? '+' : ''}
                          {m.gainVsPseudoPct.toFixed(2)}%
                        </td>
                        <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-600">
                          {m.oldTaskMseBefore !== null && m.oldTaskMseAfter !== null
                            ? `${m.oldTaskMseBefore.toFixed(5)} → ${m.oldTaskMseAfter.toFixed(5)}`
                            : '—'}
                        </td>
                        <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-600">
                          {m.parameterCount.toLocaleString()}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {edgeFeedbackReport && (
            <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">
                    Phase 3.2：步级回溯失败联动协调器 EMA 边权剪枝闭环
                  </h3>
                  <p className="text-xs text-slate-500 mt-0.5">
                    探测期（{edgeFeedbackReport.probeSamples} 条）捕获越界故障边并惩罚 EMA 权重至阈值以下，稳态期（{edgeFeedbackReport.steadySamples} 条）自动跳过已剪枝故障专家
                  </p>
                </div>
                <span className="text-xs font-mono text-emerald-700 font-semibold whitespace-nowrap">
                  已剪枝：{edgeFeedbackReport.prunedEdges.join(', ') || '无'}
                </span>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
                <div className="border border-slate-200 rounded-md p-3 bg-slate-50">
                  <div className="text-slate-500">步级回溯率（探测 → 稳态）</div>
                  <div className="text-lg font-mono font-semibold text-slate-900 mt-1">
                    {edgeFeedbackReport.probeBacktrackRatePct.toFixed(1)}% →{' '}
                    <span className="text-emerald-700">
                      {edgeFeedbackReport.steadyBacktrackRatePct.toFixed(1)}%
                    </span>
                  </div>
                </div>
                <div className="border border-slate-200 rounded-md p-3 bg-slate-50">
                  <div className="text-slate-500">平均专家调用（探测 → 稳态）</div>
                  <div className="text-lg font-mono font-semibold text-slate-900 mt-1">
                    {edgeFeedbackReport.probeAvgCalls.toFixed(2)} →{' '}
                    <span className="text-blue-700">
                      {edgeFeedbackReport.steadyAvgCalls.toFixed(2)}
                    </span>
                  </div>
                </div>
                <div className="border border-slate-200 rounded-md p-3 bg-slate-50">
                  <div className="text-slate-500">稳态期留出集 MSE</div>
                  <div className="text-lg font-mono font-semibold text-slate-900 mt-1">
                    {edgeFeedbackReport.steadyMse.toFixed(5)}
                  </div>
                </div>
              </div>
              <div className="flex flex-wrap gap-2 text-[11px] font-mono">
                {edgeFeedbackReport.finalEdges.map((e) => (
                  <span
                    key={`${e.from}-${e.to}`}
                    className={`px-2 py-1 rounded border ${
                      e.active
                        ? 'bg-emerald-50 border-emerald-200 text-emerald-800'
                        : 'bg-rose-50 border-rose-200 text-rose-800 line-through'
                    }`}
                  >
                    {e.from} → {e.to} (w={e.weight.toFixed(3)})
                  </span>
                ))}
              </div>
            </div>
          )}
          {hierarchicalReport && (
            <div className="space-y-4">
              <ReportTable
                title="基准 1：分层 3 步复合思维链（Hierarchical Composition CoT）"
                subtitle="Step 1 正余弦概念 s1 → Step 2 二次概念 s2 → Step 3 合成 y；验证 Scheduled Sampling 消除误差累积及步级越界自动回溯"
                report={hierarchicalReport}
              />
              <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
                <h4 className="text-xs font-semibold text-slate-900">
                  推理轨迹抽样（含步级契约拦截与自动回溯案例）
                </h4>
                {hierarchicalReport.sampleTraces.map((tr, idx) => (
                  <TraceCard
                    key={`h-${idx}`}
                    trace={tr}
                    title={tr.backtrackCount > 0 ? '越界拦截 + 自动回溯样本' : `标准推理轨迹 #${idx + 1}`}
                  />
                ))}
              </div>
            </div>
          )}

          {selfRefineReport && (
            <div className="space-y-4">
              <ReportTable
                title="基准 2：隐含模态 + 迭代残差精修链（Self-Refinement CoT）"
                subtitle="所有方法使用完全相同的 360 条样本（零外部专家数据）：Step 1 径向模态 s1 → Step 2 初稿 y0 → Step 3 读取 4D 草稿输出 y0 + Δy"
                report={selfRefineReport}
              />
              <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
                <h4 className="text-xs font-semibold text-slate-900">
                  迭代精修轨迹抽样（初稿 y0 → 残差修正 y0 + Δy）
                </h4>
                {selfRefineReport.sampleTraces.map((tr, idx) => (
                  <TraceCard key={`r-${idx}`} trace={tr} title={`自精修轨迹 #${idx + 1}`} />
                ))}
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
};
