import React, { useState } from 'react';
import { EpochMetric, TransferReport } from '../mns/types';

interface TelemetryChartsProps {
  teacherCurve: EpochMetric[];
  reports: TransferReport[];
  parityPoints: Array<{ actual: number; predicted: number }>;
  selectedExpertId: string;
}

export const TelemetryCharts: React.FC<TelemetryChartsProps> = ({
  teacherCurve,
  reports,
  parityPoints,
  selectedExpertId,
}) => {
  const [hoverEpochIdx, setHoverEpochIdx] = useState<number | null>(null);

  const hop1Curve =
    reports.find((r) => r.targetExpertId === 'network_B' && r.epochCurve.length > 0)?.epochCurve ??
    [];
  const hop2Curve =
    reports.find((r) => r.targetExpertId === 'network_C' && r.epochCurve.length > 0)?.epochCurve ??
    [];

  const maxEpochs = Math.max(teacherCurve.length, hop1Curve.length, hop2Curve.length, 10);
  const allLossValues = [
    ...teacherCurve.map((p) => p.trainLoss),
    ...hop1Curve.map((p) => p.trainLoss),
    ...hop2Curve.map((p) => p.trainLoss),
  ].filter((v) => Number.isFinite(v) && v > 0);

  const maxLoss = allLossValues.length > 0 ? Math.max(...allLossValues, 0.05) : 0.25;
  const minLoss = allLossValues.length > 0 ? Math.min(...allLossValues, 0.0001) : 0.0001;

  const chartW = 460;
  const chartH = 210;
  const padL = 48;
  const padR = 16;
  const padT = 16;
  const padB = 30;
  const plotW = chartW - padL - padR;
  const plotH = chartH - padT - padB;

  const logMin = Math.log10(Math.max(1e-5, minLoss));
  const logMax = Math.log10(Math.max(1e-3, maxLoss));

  const toX = (epoch: number) => padL + ((epoch - 1) / Math.max(1, maxEpochs - 1)) * plotW;
  const toY = (loss: number) => {
    const clamped = Math.max(1e-5, loss);
    const norm = (Math.log10(clamped) - logMin) / Math.max(0.1, logMax - logMin);
    return padT + plotH - Math.max(0, Math.min(1, norm)) * plotH;
  };

  const buildPath = (curve: EpochMetric[]) =>
    curve
      .map((pt, idx) => `${idx === 0 ? 'M' : 'L'} ${toX(pt.epoch).toFixed(1)} ${toY(pt.trainLoss).toFixed(1)}`)
      .join(' ');

  const parityW = 420;
  const parityH = 210;
  const pPadL = 44;
  const pPadR = 18;
  const pPadT = 16;
  const pPadB = 30;
  const pPlotW = parityW - pPadL - pPadR;
  const pPlotH = parityH - pPadT - pPadB;

  const parityDomainMin = -1.15;
  const parityDomainMax = 1.15;
  const mapParityX = (v: number) =>
    pPadL + ((Math.max(parityDomainMin, Math.min(parityDomainMax, v)) - parityDomainMin) / (parityDomainMax - parityDomainMin)) * pPlotW;
  const mapParityY = (v: number) =>
    pPadT + pPlotH - ((Math.max(parityDomainMin, Math.min(parityDomainMax, v)) - parityDomainMin) / (parityDomainMax - parityDomainMin)) * pPlotH;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
      <div className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex items-start justify-between gap-4 mb-3">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              训练损失收敛曲线（对数 MSE）
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              教师 A 训练与学生 B / C 知识同化过程中的逐轮 MSE 变化
            </p>
          </div>
        </div>

        <div className="flex items-center gap-4 text-xs text-slate-600 mb-2">
          <span className="inline-flex items-center gap-1.5">
            <span className="w-3 h-0.5 bg-slate-900 inline-block" /> 教师 A
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-3 h-0.5 bg-blue-600 inline-block" /> 学生 B（第 1 跳）
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-3 h-0.5 bg-emerald-600 inline-block" /> 学生 C（第 2 跳）
          </span>
        </div>

        {teacherCurve.length === 0 && hop1Curve.length === 0 ? (
          <div className="h-52 flex items-center justify-center border border-dashed border-slate-200 rounded text-xs text-slate-500">
            请先运行基线训练或完整流水线以绘制收敛曲线。
          </div>
        ) : (
          <svg
            viewBox={`0 0 ${chartW} ${chartH}`}
            className="w-full h-52 cursor-crosshair"
            onMouseLeave={() => setHoverEpochIdx(null)}
            onMouseMove={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const relX = ((e.clientX - rect.left) / rect.width) * chartW;
              const estEpoch = Math.round(
                1 + ((relX - padL) / plotW) * Math.max(1, maxEpochs - 1)
              );
              if (estEpoch >= 1 && estEpoch <= maxEpochs) {
                setHoverEpochIdx(estEpoch);
              }
            }}
          >
            {[0.0001, 0.001, 0.01, 0.1].map((tick) => {
              if (tick < minLoss * 0.5 || tick > maxLoss * 1.5) return null;
              const y = toY(tick);
              return (
                <g key={tick}>
                  <line x1={padL} y1={y} x2={chartW - padR} y2={y} stroke="#f1f5f9" strokeWidth="1" />
                  <text
                    x={padL - 6}
                    y={y + 3}
                    textAnchor="end"
                    className="fill-slate-400 text-[10px] font-mono tabular-nums"
                  >
                    {tick}
                  </text>
                </g>
              );
            })}

            <line x1={padL} y1={padT} x2={padL} y2={chartH - padB} stroke="#cbd5e1" strokeWidth="1" />
            <line
              x1={padL}
              y1={chartH - padB}
              x2={chartW - padR}
              y2={chartH - padB}
              stroke="#cbd5e1"
              strokeWidth="1"
            />

            {teacherCurve.length > 0 && (
              <path d={buildPath(teacherCurve)} fill="none" stroke="#0f172a" strokeWidth="1.75" />
            )}
            {hop1Curve.length > 0 && (
              <path d={buildPath(hop1Curve)} fill="none" stroke="#2563eb" strokeWidth="1.75" />
            )}
            {hop2Curve.length > 0 && (
              <path
                d={buildPath(hop2Curve)}
                fill="none"
                stroke="#16a34a"
                strokeWidth="1.75"
                strokeDasharray="4 2"
              />
            )}

            {hoverEpochIdx !== null && (
              <line
                x1={toX(hoverEpochIdx)}
                y1={padT}
                x2={toX(hoverEpochIdx)}
                y2={chartH - padB}
                stroke="#94a3b8"
                strokeDasharray="2 2"
                strokeWidth="1"
              />
            )}

            <text
              x={chartW / 2}
              y={chartH - 6}
              textAnchor="middle"
              className="fill-slate-500 text-[10px] font-mono"
            >
              训练轮次 Epoch (1 – {maxEpochs})
            </text>
          </svg>
        )}

        <div className="mt-2 h-4 text-[11px] font-mono tabular-nums text-slate-600">
          {hoverEpochIdx !== null ? (
            <span>
              第 {hoverEpochIdx} 轮：A=
              {teacherCurve[hoverEpochIdx - 1]?.trainLoss.toFixed(5) ?? '—'} · B=
              {hop1Curve[hoverEpochIdx - 1]?.trainLoss.toFixed(5) ?? '—'} · C=
              {hop2Curve[hoverEpochIdx - 1]?.trainLoss.toFixed(5) ?? '—'}
            </span>
          ) : (
            <span className="text-slate-400">悬停图表可查看各轮次精确 MSE 数值</span>
          )}
        </div>
      </div>

      <div className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex items-start justify-between gap-4 mb-3">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              独立留出测试集拟合散点图 ({selectedExpertId})
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              在 1,500 条不相交独立留出样本上的真实目标 y 与模型预测值 ŷ 对比
            </p>
          </div>
        </div>

        <div className="flex items-center gap-4 text-xs text-slate-600 mb-2">
          <span className="inline-flex items-center gap-1.5">
            <span className="w-3 h-0.5 bg-slate-400 inline-block border-b border-dashed" /> 理想基准线 y = ŷ
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2 h-2 rounded-full bg-blue-600 inline-block" /> 留出集预测采样
          </span>
        </div>

        {parityPoints.length === 0 ? (
          <div className="h-52 flex items-center justify-center border border-dashed border-slate-200 rounded text-xs text-slate-500">
            暂无留出集预测样本。
          </div>
        ) : (
          <svg viewBox={`0 0 ${parityW} ${parityH}`} className="w-full h-52">
            <line x1={pPadL} y1={pPadT} x2={pPadL} y2={parityH - pPadB} stroke="#cbd5e1" strokeWidth="1" />
            <line
              x1={pPadL}
              y1={parityH - pPadB}
              x2={parityW - pPadR}
              y2={parityH - pPadB}
              stroke="#cbd5e1"
              strokeWidth="1"
            />
            {[-1, -0.5, 0, 0.5, 1].map((tick) => (
              <g key={tick}>
                <line
                  x1={pPadL}
                  y1={mapParityY(tick)}
                  x2={parityW - pPadR}
                  y2={mapParityY(tick)}
                  stroke="#f1f5f9"
                  strokeWidth="1"
                />
                <text
                  x={pPadL - 6}
                  y={mapParityY(tick) + 3}
                  textAnchor="end"
                  className="fill-slate-400 text-[10px] font-mono tabular-nums"
                >
                  {tick.toFixed(1)}
                </text>
              </g>
            ))}

            <line
              x1={mapParityX(-1)}
              y1={mapParityY(-1)}
              x2={mapParityX(1)}
              y2={mapParityY(1)}
              stroke="#64748b"
              strokeDasharray="4 3"
              strokeWidth="1.25"
            />

            {parityPoints.map((pt, i) => (
              <circle
                key={i}
                cx={mapParityX(pt.actual)}
                cy={mapParityY(pt.predicted)}
                r="2.2"
                fill="#2563eb"
                fillOpacity="0.6"
              />
            ))}

            <text
              x={parityW / 2}
              y={parityH - 6}
              textAnchor="middle"
              className="fill-slate-500 text-[10px] font-mono"
            >
              真实值 y（独立留出集）
            </text>
          </svg>
        )}

        <div className="mt-2 h-4 text-[11px] font-mono tabular-nums text-slate-500">
          当前展示 {selectedExpertId} 的 {parityPoints.length} 个留出集抽样评估点
        </div>
      </div>
    </div>
  );
};
