import React, { useState } from 'react';
import { KnowledgePacket, TransferReport } from '../mns/types';

interface ProvenanceViewProps {
  packets: KnowledgePacket[];
  reports: TransferReport[];
}

export const ProvenanceView: React.FC<ProvenanceViewProps> = ({ packets, reports }) => {
  const [selectedReportId, setSelectedReportId] = useState<string | null>(
    reports.length > 0 ? reports[reports.length - 1].id : null
  );

  const activeReport =
    reports.find((r) => r.id === selectedReportId) ??
    (reports.length > 0 ? reports[reports.length - 1] : null);

  const activePacket = activeReport
    ? packets.find((p) => p.packetId === activeReport.packetId) ?? null
    : null;

  const outcomeDisplay = (outcome: TransferReport['outcome']) => {
    if (outcome === 'ACCEPTED') {
      return { glyph: '●', label: '已接受', cls: 'text-emerald-700' };
    }
    if (outcome === 'ROLLED_BACK') {
      return { glyph: '↺', label: '已回滚', cls: 'text-amber-700' };
    }
    return { glyph: '✕', label: '已拒绝', cls: 'text-rose-700' };
  };

  return (
    <div className="space-y-6">
      <div className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-4 border-b border-slate-200">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              知识溯源与验证审计台账
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              查看多跳来源链（parentKnowledgeId）、SHA-256 内容校验和、7 项接收端校验门控及快照回滚决策记录。
            </p>
          </div>
          <div className="text-xs font-mono tabular-nums text-slate-500">
            {reports.length} 条传输记录 · {packets.length} 个知识包
          </div>
        </div>

        {reports.length === 0 ? (
          <div className="py-12 text-center text-sm text-slate-500">
            暂无知识迁移记录。请在“实验控制台”中点击运行完整流水线或分步执行传输。
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 pt-5">
            <div className="lg:col-span-5 border border-slate-200 rounded-md overflow-hidden">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="bg-slate-50 border-b border-slate-200 text-slate-600 font-medium">
                    <th className="py-2.5 px-3">传输路径</th>
                    <th className="py-2.5 px-3">跳数</th>
                    <th className="py-2.5 px-3">结果</th>
                    <th className="py-2.5 px-3 text-right">新任务 MSE 改善</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {reports.map((rep) => {
                    const st = outcomeDisplay(rep.outcome);
                    const isSelected = activeReport?.id === rep.id;
                    return (
                      <tr
                        key={rep.id}
                        onClick={() => setSelectedReportId(rep.id)}
                        className={`cursor-pointer transition-colors ${
                          isSelected ? 'bg-blue-50/70' : 'hover:bg-slate-50'
                        }`}
                      >
                        <td className="py-2.5 px-3 font-mono text-slate-900">
                          {rep.sourceExpertId} → {rep.targetExpertId}
                        </td>
                        <td className="py-2.5 px-3 font-mono tabular-nums text-slate-600">
                          {rep.hopCount}/{rep.maxHops}
                        </td>
                        <td className={`py-2.5 px-3 font-medium ${st.cls}`}>
                          <span aria-hidden="true">{st.glyph}</span> {st.label}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                          {rep.outcome === 'ACCEPTED'
                            ? `-${rep.newTaskImprovementPct.toFixed(1)}%`
                            : '0.0%'}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {activeReport && (
              <div className="lg:col-span-7 space-y-5">
                <div className="border border-slate-200 rounded-md p-4">
                  <div className="flex items-center justify-between gap-4 pb-3 border-b border-slate-200">
                    <div>
                      <div className="text-xs text-slate-500">知识包唯一标识 (packetId)</div>
                      <div className="text-sm font-mono font-semibold text-slate-900 mt-0.5">
                        {activeReport.packetId}
                      </div>
                    </div>
                    <div className={`text-xs font-semibold ${outcomeDisplay(activeReport.outcome).cls}`}>
                      {outcomeDisplay(activeReport.outcome).glyph}{' '}
                      {outcomeDisplay(activeReport.outcome).label}
                    </div>
                  </div>

                  <div className="grid grid-cols-2 sm:grid-cols-3 gap-4 pt-3 text-xs">
                    <div>
                      <div className="text-slate-500">父知识包 ID (parentKnowledgeId)</div>
                      <div className="font-mono text-slate-900 mt-0.5 break-all">
                        {activeReport.parentKnowledgeId ?? 'null（源头教师节点）'}
                      </div>
                    </div>
                    <div>
                      <div className="text-slate-500">任务 · 传入样本 · Replay 样本</div>
                      <div className="font-mono tabular-nums text-slate-900 mt-0.5">
                        {activeReport.taskLabel} · {activeReport.sampleCount} + {activeReport.replaySampleCount}
                      </div>
                    </div>
                    <div>
                      <div className="text-slate-500">当前跳数 / 最大跳数</div>
                      <div className="font-mono tabular-nums text-slate-900 mt-0.5">
                        {activeReport.hopCount} / {activeReport.maxHops}
                      </div>
                    </div>
                    <div>
                      <div className="text-slate-500">新任务留出集 MSE（前后）</div>
                      <div className="font-mono tabular-nums text-slate-900 mt-0.5">
                        {activeReport.newTaskMseBefore.toFixed(5)} → {activeReport.newTaskMseAfter.toFixed(5)}
                      </div>
                    </div>
                    <div>
                      <div className="text-slate-500">旧任务留出集 MSE（前后）</div>
                      <div className="font-mono tabular-nums text-slate-900 mt-0.5">
                        {activeReport.oldTaskMseBefore !== null && activeReport.oldTaskMseAfter !== null
                          ? `${activeReport.oldTaskMseBefore.toFixed(5)} → ${activeReport.oldTaskMseAfter.toFixed(5)}`
                          : '无旧任务'}
                      </div>
                    </div>
                    <div>
                      <div className="text-slate-500">SHA-256 内容校验和</div>
                      <div className="font-mono text-slate-900 mt-0.5 truncate" title={activePacket?.checksum ?? ''}>
                        {activePacket ? `${activePacket.checksum.slice(0, 18)}...` : '—'}
                      </div>
                    </div>
                  </div>

                  {activeReport.rollbackReason && (
                    <div className="mt-3 pt-3 border-t border-slate-200 text-xs text-amber-800">
                      <span className="font-semibold">保护触发原因：</span> {activeReport.rollbackReason}
                    </div>
                  )}
                </div>

                <div className="border border-slate-200 rounded-md p-4">
                  <h3 className="text-xs font-semibold text-slate-900 mb-3">
                    多跳知识来源链 (Provenance Chain)
                  </h3>
                  <div className="space-y-2">
                    {activeReport.provenanceChain.map((entry, idx) => (
                      <div
                        key={`${entry.packetId}-${idx}`}
                        className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 py-2 border-b last:border-b-0 border-slate-100 text-xs"
                      >
                        <div className="font-mono text-slate-900">
                          第 {entry.hop} 跳 · {entry.expertId} ({entry.modelVersion})
                        </div>
                        <div className="font-mono text-slate-500 truncate max-w-xs">
                          {entry.packetId} · {entry.checksum.slice(0, 12)}...
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="border border-slate-200 rounded-md overflow-hidden">
                  <div className="px-4 py-2.5 bg-slate-50 border-b border-slate-200 text-xs font-semibold text-slate-900">
                    接收端 7 项校验门控审计
                  </div>
                  <div className="divide-y divide-slate-100">
                    {activeReport.validation.checks.map((chk) => (
                      <div
                        key={chk.name}
                        className="px-4 py-2 flex items-center justify-between gap-4 text-xs"
                      >
                        <span className="font-medium text-slate-800">{chk.name}</span>
                        <span className="text-slate-500 font-mono truncate flex-1 text-right">
                          {chk.detail}
                        </span>
                        <span
                          className={`font-mono font-semibold shrink-0 ${
                            chk.passed ? 'text-emerald-700' : 'text-rose-700'
                          }`}
                        >
                          {chk.passed ? '通过' : '拦截'}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      <div className="bg-white border border-slate-200 rounded-lg p-5 text-xs text-slate-600 leading-relaxed">
        <div className="font-semibold text-slate-900 mb-1">
          工程边界与安全说明（MNS 0.3）
        </div>
        SHA-256 内容哈希仅用于检测知识包在传输过程中的内容完整性与篡改风险，不等价于非对称数字签名或身份认证（PKI）。所有实验均基于 CPU MLP 合成函数逼近与独立留出集评估，不代表通用人工智能能力。
      </div>
    </div>
  );
};
