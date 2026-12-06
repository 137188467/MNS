import React from 'react';
import { TestCaseResult } from '../mns/types';

interface TestSuiteViewProps {
  results: TestCaseResult[];
  isRunning: boolean;
  progressCurrent: number;
  progressTotal: number;
  onRunTests: () => void;
}

export const TestSuiteView: React.FC<TestSuiteViewProps> = ({
  results,
  isRunning,
  progressCurrent,
  progressTotal,
  onRunTests,
}) => {
  const passedCount = results.filter((r) => r.passed).length;
  const totalDurationMs = results.reduce((acc, r) => acc + r.durationMs, 0);

  return (
    <div className="space-y-6">
      <div className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-4 border-b border-slate-200">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              MNS 0.3 自动化验证测试套件
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              使用真实 CPU MLP 训练流程，逐项验证知识包校验、快照自动回滚、Replay 防遗忘及 A→B→C 多跳溯源。
            </p>
          </div>
          <div className="flex items-center gap-4 shrink-0">
            {results.length > 0 && (
              <div className="text-xs font-mono tabular-nums text-slate-700">
                {passedCount}/{results.length} 通过 · {totalDurationMs} ms
              </div>
            )}
            <button
              type="button"
              onClick={onRunTests}
              disabled={isRunning}
              className="px-4 py-2 text-xs font-medium bg-blue-600 text-white rounded-md hover:bg-blue-700 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
            >
              {isRunning
                ? `正在运行 (${progressCurrent}/${progressTotal})...`
                : '运行自动化测试'}
            </button>
          </div>
        </div>

        {results.length === 0 && !isRunning ? (
          <div className="py-12 text-center space-y-3">
            <p className="text-sm text-slate-600">
              点击下方按钮，在全新初始化的 CPU 神经网络实例上运行全部 8 项 MNS 0.3 自动化测试。
            </p>
            <button
              type="button"
              onClick={onRunTests}
              className="px-4 py-2 text-xs font-medium bg-slate-900 text-white rounded-md hover:bg-slate-800 transition-colors"
            >
              开始测试
            </button>
          </div>
        ) : (
          <div className="mt-5 border border-slate-200 rounded-md overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="bg-slate-50 border-b border-slate-200 text-slate-600 font-medium">
                  <th className="py-2.5 px-4">状态</th>
                  <th className="py-2.5 px-4">测试类别</th>
                  <th className="py-2.5 px-4">测试断言与详情</th>
                  <th className="py-2.5 px-4">预期结果与实际输出</th>
                  <th className="py-2.5 px-4 text-right">耗时</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200">
                {results.map((tc) => (
                  <tr key={tc.id} className="align-top hover:bg-slate-50/70">
                    <td className="py-3 px-4 font-mono font-semibold whitespace-nowrap">
                      <span className={tc.passed ? 'text-emerald-700' : 'text-rose-700'}>
                        {tc.passed ? '✓ 通过' : '✕ 失败'}
                      </span>
                    </td>
                    <td className="py-3 px-4 text-slate-600 whitespace-nowrap">{tc.category}</td>
                    <td className="py-3 px-4">
                      <div className="font-medium text-slate-900">{tc.name}</div>
                      <div className="text-slate-500 mt-1">{tc.detail}</div>
                    </td>
                    <td className="py-3 px-4 font-mono text-slate-700">
                      <div>
                        <span className="text-slate-400">预期：</span> {tc.expected}
                      </div>
                      <div className="mt-1">
                        <span className="text-slate-400">实际：</span> {tc.actual}
                      </div>
                    </td>
                    <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-600 whitespace-nowrap">
                      {tc.durationMs} ms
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
