import React, { useState } from 'react';
import { DatasetBundle, DatasetDescriptor, Sample } from '../mns/types';

interface DatasetsViewProps {
  bundle: DatasetBundle;
  onRegenerateSeed: (seed: number) => void;
}

export const DatasetsView: React.FC<DatasetsViewProps> = ({ bundle, onRegenerateSeed }) => {
  const [selectedId, setSelectedId] = useState<string>(bundle.descriptors[0]?.id ?? 'teacher_train');
  const [seedInput, setSeedInput] = useState<string>(String(bundle.seed));

  const activeDescriptor: DatasetDescriptor =
    bundle.descriptors.find((d) => d.id === selectedId) ?? bundle.descriptors[0];

  const getFullSamplesForExport = (id: string): Sample[] => {
    switch (id) {
      case 'teacher_train':
        return bundle.teacherTrain;
      case 'query_ab':
        return bundle.transferQueryAB.map((u) => ({ x: u.x, y: 0 }));
      case 'query_bc':
        return bundle.transferQueryBC.map((u) => ({ x: u.x, y: 0 }));
      case 'student_b_warm':
        return bundle.studentBWarmStart;
      case 'student_b_old':
        return bundle.studentBOldTrain;
      case 'student_c_old':
        return bundle.studentCOldTrain;
      case 'independent_holdout':
        return bundle.independentHoldout;
      default:
        return bundle.teacherTrain;
    }
  };

  const handleDownloadCsv = (desc: DatasetDescriptor) => {
    const rows = getFullSamplesForExport(desc.id);
    const header = 'x1,x2,y\n';
    const body = rows.map((r) => `${r.x[0].toFixed(6)},${r.x[1].toFixed(6)},${r.y.toFixed(6)}`).join('\n');
    const blob = new Blob([header + body], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `mns_0_3_${desc.id}_${bundle.taskLabel}_seed_${bundle.seed}.csv`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const totalSamples = bundle.descriptors.reduce((acc, d) => acc + d.sampleCount, 0);

  return (
    <div className="space-y-6">
      <div className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-4 border-b border-slate-200">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              训练、Replay 记忆与独立留出测试数据集
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              基于固定随机种子生成的确定性数据集，严格隔离训练集、查询集与留出测试集（共 {totalSamples.toLocaleString()} 条样本）。
            </p>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <label htmlFor="dataset-seed" className="text-xs text-slate-600 whitespace-nowrap">
              随机种子
            </label>
            <input
              id="dataset-seed"
              type="number"
              value={seedInput}
              onChange={(e) => setSeedInput(e.target.value)}
              className="w-28 px-2.5 py-1.5 text-xs font-mono tabular-nums border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600"
            />
            <button
              type="button"
              onClick={() => {
                const parsed = Number.parseInt(seedInput, 10);
                if (Number.isFinite(parsed)) {
                  onRegenerateSeed(parsed);
                }
              }}
              className="px-3.5 py-1.5 text-xs font-medium bg-slate-900 text-white rounded-md hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0"
            >
              重新生成
            </button>
          </div>
        </div>

        <div className="mt-5 border border-slate-200 rounded-md overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200 text-slate-600 font-medium">
                <th className="py-2.5 px-4">数据集名称</th>
                <th className="py-2.5 px-4">在流程中的作用</th>
                <th className="py-2.5 px-4">目标函数 / 标签来源</th>
                <th className="py-2.5 px-4">输入范围</th>
                <th className="py-2.5 px-4 text-right">样本数</th>
                <th className="py-2.5 px-4 text-right">导出</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200">
              {bundle.descriptors.map((desc) => {
                const isSelected = desc.id === activeDescriptor.id;
                return (
                  <tr
                    key={desc.id}
                    onClick={() => setSelectedId(desc.id)}
                    className={`cursor-pointer transition-colors ${
                      isSelected ? 'bg-blue-50/70' : 'hover:bg-slate-50'
                    }`}
                  >
                    <td className="py-2.5 px-4 font-medium text-slate-900 whitespace-nowrap">
                      {desc.name}
                    </td>
                    <td className="py-2.5 px-4 text-slate-600">{desc.role}</td>
                    <td className="py-2.5 px-4 font-mono text-slate-800 whitespace-nowrap">
                      {desc.formula}
                    </td>
                    <td className="py-2.5 px-4 font-mono text-slate-600 whitespace-nowrap">
                      {desc.inputRange}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-900">
                      {desc.sampleCount.toLocaleString()}
                    </td>
                    <td className="py-2.5 px-4 text-right">
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          handleDownloadCsv(desc);
                        }}
                        className="text-blue-600 hover:text-blue-800 font-medium whitespace-nowrap"
                      >
                        下载 CSV
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        {activeDescriptor && (
          <div className="mt-5 border border-slate-200 rounded-md overflow-hidden">
            <div className="px-4 py-2.5 bg-slate-50 border-b border-slate-200 flex items-center justify-between text-xs">
              <span className="font-semibold text-slate-900">
                样本预览 — {activeDescriptor.name}
              </span>
              <span className="font-mono tabular-nums text-slate-500">
                种子 {activeDescriptor.seed} · 展示前 5 条 / 共 {activeDescriptor.sampleCount.toLocaleString()} 条
              </span>
            </div>
            <table className="w-full text-left border-collapse text-xs font-mono tabular-nums">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-2 px-4">#</th>
                  <th className="py-2 px-4 text-right">x1</th>
                  <th className="py-2 px-4 text-right">x2</th>
                  <th className="py-2 px-4 text-right">目标值 y</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {activeDescriptor.preview.map((row, idx) => (
                  <tr key={idx}>
                    <td className="py-2 px-4 text-slate-400">{idx + 1}</td>
                    <td className="py-2 px-4 text-right text-slate-800">{row.x[0].toFixed(6)}</td>
                    <td className="py-2 px-4 text-right text-slate-800">{row.x[1].toFixed(6)}</td>
                    <td className="py-2 px-4 text-right text-slate-900 font-medium">
                      {row.y.toFixed(6)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};
