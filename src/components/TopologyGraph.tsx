import React from 'react';
import { ConnectionEdge, ExpertSummary, TransferReport } from '../mns/types';

interface TopologyGraphProps {
  experts: ExpertSummary[];
  edges: ConnectionEdge[];
  reports: TransferReport[];
  selectedExpertId: string;
  onSelectExpert: (expertId: string) => void;
}

const NODE_POSITIONS: Record<string, { x: number; y: number; title: string; subtitle: string }> = {
  network_A: { x: 120, y: 110, title: 'network_A', subtitle: '教师专家节点' },
  network_B: { x: 390, y: 110, title: 'network_B', subtitle: '中继学生节点' },
  network_C: { x: 660, y: 110, title: 'network_C', subtitle: '末端学生节点' },
  network_D: { x: 390, y: 235, title: 'network_D', subtitle: '噪声候选节点' },
};

export const TopologyGraph: React.FC<TopologyGraphProps> = ({
  experts,
  edges,
  reports,
  selectedExpertId,
  onSelectExpert,
}) => {
  const latestReportForEdge = (from: string, to: string): TransferReport | undefined => {
    for (let i = reports.length - 1; i >= 0; i--) {
      if (reports[i].sourceExpertId === from && reports[i].targetExpertId === to) {
        return reports[i];
      }
    }
    return undefined;
  };

  const selectedExpert = experts.find((e) => e.expertId === selectedExpertId) ?? experts[0];
  const hasD = experts.some((e) => e.expertId === 'network_D');
  const svgHeight = hasD ? 305 : 220;

  return (
    <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
      <div className="px-5 py-3.5 border-b border-slate-200 flex items-center justify-between gap-4">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">
            动态受控协作拓扑图
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            参数隔离的 CPU 专家网络，支持 EMA 权重动态路由与低收益边自动剪枝
          </p>
        </div>
        <div className="text-xs font-mono tabular-nums text-slate-500 whitespace-nowrap shrink-0">
          {experts.length} 个专家 · {edges.filter((e) => e.active).length}/{edges.length} 条活跃连接
        </div>
      </div>

      <div className="px-5 py-4 bg-slate-50/60 border-b border-slate-200">
        <svg
          viewBox={`0 0 780 ${svgHeight}`}
          className={`w-full ${hasD ? 'h-64' : 'h-52'} select-none`}
          role="img"
          aria-label="MNS 0.4 动态专家协作拓扑图"
        >
          <defs>
            <marker
              id="arrow-nominal"
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#2563eb" />
            </marker>
            <marker
              id="arrow-idle"
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#94a3b8" />
            </marker>
            <marker
              id="arrow-rollback"
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#d97706" />
            </marker>
            <marker
              id="arrow-pruned"
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#dc2626" />
            </marker>
          </defs>

          <line x1="20" y1="110" x2="760" y2="110" stroke="#e2e8f0" strokeDasharray="3 4" strokeWidth="1" />

          {edges.map((edge) => {
            const from = NODE_POSITIONS[edge.from];
            const to = NODE_POSITIONS[edge.to];
            if (!from || !to) return null;

            const latest = latestReportForEdge(edge.from, edge.to);
            const isPruned = !edge.active;
            const isAccepted = !isPruned && latest?.outcome === 'ACCEPTED';
            const isRolledBack = !isPruned && latest?.outcome === 'ROLLED_BACK';

            const strokeColor = isPruned
              ? '#dc2626'
              : isAccepted
                ? '#2563eb'
                : isRolledBack
                  ? '#d97706'
                  : '#94a3b8';
            const markerId = isPruned
              ? 'url(#arrow-pruned)'
              : isAccepted
                ? 'url(#arrow-nominal)'
                : isRolledBack
                  ? 'url(#arrow-rollback)'
                  : 'url(#arrow-idle)';

            // Handle curved arc for A->C bypass edge so it doesn't overlap node B
            const isBypassAC = edge.from === 'network_A' && edge.to === 'network_C';
            if (isBypassAC) {
              return (
                <g key={`${edge.from}-${edge.to}`}>
                  <path
                    d="M 194 74 Q 390 10 584 74"
                    fill="none"
                    stroke={strokeColor}
                    strokeWidth={1.5 + edge.weight * 1.5}
                    strokeDasharray={isPruned ? '4 4' : undefined}
                    markerEnd={markerId}
                  />
                  <text
                    x="390"
                    y="32"
                    textAnchor="middle"
                    className="fill-slate-700 text-[10px] font-mono tabular-nums"
                  >
                    直连 {edge.from}→{edge.to} · EMA w={edge.weight.toFixed(3)}
                  </text>
                </g>
              );
            }

            const dx = to.x - from.x;
            const dy = to.y - from.y;
            const len = Math.hypot(dx, dy) || 1;
            const ux = dx / len;
            const uy = dy / len;

            const startX = from.x + ux * 80;
            const startY = from.y + uy * 48;
            const endX = to.x - ux * 84;
            const endY = to.y - uy * 52;
            const midX = (startX + endX) / 2;
            const midY = (startY + endY) / 2;

            return (
              <g key={`${edge.from}-${edge.to}`}>
                <line
                  x1={startX}
                  y1={startY}
                  x2={endX}
                  y2={endY}
                  stroke={strokeColor}
                  strokeWidth={isPruned ? 1.5 : 1.5 + edge.weight * 2}
                  strokeDasharray={isPruned ? '5 4' : undefined}
                  markerEnd={markerId}
                />
                <text
                  x={midX}
                  y={midY - 12}
                  textAnchor="middle"
                  className={`text-[11px] font-mono tabular-nums ${isPruned ? 'fill-rose-700' : 'fill-slate-700'}`}
                >
                  w = {edge.weight.toFixed(3)}
                </text>
                <text
                  x={midX}
                  y={midY + 18}
                  textAnchor="middle"
                  className={`text-[10px] font-mono ${
                    isPruned
                      ? 'fill-rose-700'
                      : isAccepted
                        ? 'fill-blue-700'
                        : isRolledBack
                          ? 'fill-amber-700'
                          : 'fill-slate-500'
                  }`}
                >
                  {isPruned
                    ? '已自动剪枝'
                    : latest
                      ? `${latest.outcome === 'ACCEPTED' ? '第 ' + latest.hopCount + ' 跳已接受' : '已自动回滚'}`
                      : '待路由'}
                </text>
              </g>
            );
          })}

          {experts.map((expert) => {
            const pos = NODE_POSITIONS[expert.expertId];
            if (!pos) return null;
            const isSelected = expert.expertId === selectedExpertId;

            return (
              <g
                key={expert.expertId}
                transform={`translate(${pos.x - 74}, ${pos.y - 46})`}
                onClick={() => onSelectExpert(expert.expertId)}
                className="cursor-pointer"
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    onSelectExpert(expert.expertId);
                  }
                }}
              >
                <rect
                  width="148"
                  height="92"
                  rx="8"
                  fill="#ffffff"
                  stroke={isSelected ? '#2563eb' : expert.role === 'candidate_unreliable' ? '#fca5a5' : '#cbd5e1'}
                  strokeWidth={isSelected ? 2 : 1}
                />
                <text
                  x="12"
                  y="22"
                  className="fill-slate-900 text-[12px] font-semibold"
                >
                  {expert.expertId}
                </text>
                <text
                  x="136"
                  y="22"
                  textAnchor="end"
                  className="fill-slate-500 text-[10px] font-mono tabular-nums"
                >
                  {expert.modelVersion}
                </text>
                <text x="12" y="39" className="fill-slate-500 text-[10px]">
                  {pos.subtitle}
                </text>
                <line x1="12" y1="49" x2="136" y2="49" stroke="#f1f5f9" strokeWidth="1" />
                <text x="12" y="65" className="fill-slate-500 text-[10px]">
                  新任务 MSE
                </text>
                <text
                  x="136"
                  y="65"
                  textAnchor="end"
                  className="fill-slate-900 text-[11px] font-mono tabular-nums font-medium"
                >
                  {expert.newTaskHoldoutMse !== null ? expert.newTaskHoldoutMse.toFixed(5) : '—'}
                </text>
                <text x="12" y="81" className="fill-slate-500 text-[10px]">
                  旧任务 MSE
                </text>
                <text
                  x="136"
                  y="81"
                  textAnchor="end"
                  className="fill-slate-900 text-[11px] font-mono tabular-nums font-medium"
                >
                  {expert.oldTaskHoldoutMse !== null ? expert.oldTaskHoldoutMse.toFixed(5) : '无'}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      {selectedExpert && (
        <div className="px-5 py-3.5 grid grid-cols-2 md:grid-cols-5 gap-4 text-xs">
          <div>
            <div className="text-slate-500">当前选中专家</div>
            <div className="font-semibold text-slate-900 mt-0.5 font-mono">
              {selectedExpert.expertId} · {selectedExpert.modelVersion}
            </div>
          </div>
          <div>
            <div className="text-slate-500">MLP 网络结构</div>
            <div className="font-mono tabular-nums text-slate-900 mt-0.5">
              [{selectedExpert.architecture}] ({selectedExpert.parameterCount} 参数)
            </div>
          </div>
          <div>
            <div className="text-slate-500">本地 Replay 记忆库</div>
            <div className="font-mono tabular-nums text-slate-900 mt-0.5">
              {selectedExpert.replayBufferSize} 条样本
              {selectedExpert.oldTask ? ` · ${selectedExpert.oldTask}` : ' · 无'}
            </div>
          </div>
          <div>
            <div className="text-slate-500">留出集新任务 MSE</div>
            <div className="font-mono tabular-nums text-slate-900 mt-0.5">
              {selectedExpert.newTaskHoldoutMse !== null
                ? selectedExpert.newTaskHoldoutMse.toFixed(6)
                : '—'}
            </div>
          </div>
          <div>
            <div className="text-slate-500">已接收知识包</div>
            <div className="font-mono tabular-nums text-slate-900 mt-0.5 truncate">
              {selectedExpert.acceptedPackets.length > 0
                ? selectedExpert.acceptedPackets.join(', ')
                : '暂无'}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
