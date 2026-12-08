import React, { useEffect, useMemo, useState } from 'react';
import {
  AddressSystemBundle,
  RestoredAddressRuntime,
  buildAddressBundle,
  restoreAddressBundle,
} from '../mns/addressBundle';
import { AddressCotResult } from '../mns/addressCot';
import { buildM2AddressDataset } from '../mns/addressDataset';
import { AddressInferenceStrategy, AddressMultiExpertEngine } from '../mns/addressEnsemble';
import { AddressSlot, AddressSpan } from '../mns/addressSchema';
import { AddressSequenceTagger } from '../mns/addressTagger';
import { TrustedKeyRegistry, keyPairFromDeterministicLabel } from '../mns/ed25519Auth';

interface PresetSample {
  label: string;
  tag: string;
  text: string;
}

const PRESET_SAMPLES: readonly PresetSample[] = [
  {
    label: '多行电商表单·直筒子市+批发市场棚号',
    tag: 'zh_hans',
    text: '收件人：杨志勇\n手机号码：18318957688\n所在地区：广东省中山市小榄镇\n详细地址：文田蔬菜批发市场A棚16号',
  },
  {
    label: '同名区消歧·固话区号/邮编定 adcode',
    tag: 'zh_hans',
    text: '鼓楼区五四路66号 0591-87654321',
  },
  {
    label: '简体·脱敏姓名+手机+县级市+开发区',
    tag: 'zh_hans',
    text: '张*明 138****5678 广东省茂名市高州市金山街道金山开发区金辉路29号',
  },
  {
    label: '电商虚拟号+固话分机+脱敏门牌',
    tag: 'zh_hans',
    text: '收件人:陈小明 手机:13987654321转8821 固话:0755-86661234转801 地址:广东省深圳市南山区粤海街道高新南一道**号3栋***室',
  },
  {
    label: '700专号+700号门牌防误杀',
    tag: 'zh_hans',
    text: '李女士 700-12345678-4521 浙江省杭州市西湖区文新街道文三西路700号',
  },
  {
    label: '95013隐私号+400号门牌防误杀',
    tag: 'zh_hans',
    text: '周杰 95013-8888-1234 四川省成都市武侯区玉林街道天府大道400号',
  },
  {
    label: '香港繁体·屋邨+脱敏收件人手机',
    tag: 'zh_hant',
    text: '香港新界荃灣區青山公路68號嘉湖山莊翠湖居3座11樓E室 林先生收 +852 9*** 5678',
  },
  {
    label: '英文·脱敏姓名+门牌+海外固话',
    tag: 'en',
    text: 'Attn: John S***, Suite ***, 350 Fifth Ave., New York, NY 10118, USA Tel: (415) ***-0192',
  },
  {
    label: '跨境混写·香港中英双语',
    tag: 'mixed',
    text: 'HK 新界 屯門區 Castle Peak Rd 388號 Block 2 Flat 16C 999077',
  },
];

const SLOT_META: Record<AddressSlot, { label: string; bg: string; border: string; text: string }> = {
  COUNTRY: { label: '国家/地区', bg: 'bg-purple-100', border: 'border-purple-300', text: 'text-purple-900' },
  ADMIN1: { label: '省/州', bg: 'bg-indigo-100', border: 'border-indigo-300', text: 'text-indigo-900' },
  ADMIN2: { label: '市/地区', bg: 'bg-blue-100', border: 'border-blue-300', text: 'text-blue-900' },
  ADMIN3: { label: '区/县/堂区', bg: 'bg-sky-100', border: 'border-sky-300', text: 'text-sky-900' },
  TOWN: { label: '街道/里', bg: 'bg-cyan-100', border: 'border-cyan-300', text: 'text-cyan-900' },
  ROAD: { label: '路/街/道', bg: 'bg-emerald-100', border: 'border-emerald-300', text: 'text-emerald-900' },
  HOUSE_NO: { label: '门牌/巷弄', bg: 'bg-amber-100', border: 'border-amber-300', text: 'text-amber-900' },
  UNIT: { label: '楼栋/单元/室', bg: 'bg-orange-100', border: 'border-orange-300', text: 'text-orange-900' },
  POSTCODE: { label: '邮编/ZIP', bg: 'bg-rose-100', border: 'border-rose-300', text: 'text-rose-900' },
  POI_NOISE: { label: '园区/备注', bg: 'bg-slate-200', border: 'border-slate-300', text: 'text-slate-700' },
  RECIPIENT: { label: '收件人', bg: 'bg-fuchsia-100', border: 'border-fuchsia-300', text: 'text-fuchsia-900' },
  MOBILE: { label: '手机/虚拟/700', bg: 'bg-teal-100', border: 'border-teal-300', text: 'text-teal-900' },
  LANDLINE: { label: '固话/400/海外', bg: 'bg-lime-100', border: 'border-lime-300', text: 'text-lime-900' },
};

type ParseMode = 'cot_4step' | AddressInferenceStrategy;

function renderHighlightedText(rawText: string, spans: readonly AddressSpan[]): React.ReactNode {
  if (spans.length === 0) return <span>{rawText}</span>;
  const sorted = [...spans].sort((a, b) => a.start - b.start);
  const nodes: React.ReactNode[] = [];
  let cursor = 0;

  sorted.forEach((sp, idx) => {
    if (sp.start > cursor) {
      nodes.push(
        <span key={`gap-${idx}`} className="text-slate-400">
          {rawText.slice(cursor, sp.start)}
        </span>
      );
    }
    const style = SLOT_META[sp.slot];
    nodes.push(
      <span
        key={`sp-${idx}`}
        className={`inline-flex items-baseline gap-1 px-1.5 py-0.5 mx-0.5 my-0.5 rounded border ${style.bg} ${style.border} ${style.text}`}
      >
        <span className="font-medium">{sp.text}</span>
        <span className="text-[10px] font-mono opacity-75">{sp.slot}</span>
      </span>
    );
    cursor = Math.max(cursor, sp.end);
  });

  if (cursor < rawText.length) {
    nodes.push(
      <span key="tail" className="text-slate-400">
        {rawText.slice(cursor)}
      </span>
    );
  }
  return <div className="flex flex-wrap items-center leading-relaxed text-sm">{nodes}</div>;
}

export const AddressParserView: React.FC = () => {
  const [runtime, setRuntime] = useState<RestoredAddressRuntime | null>(null);
  const [statusMsg, setStatusMsg] = useState<string>('正在加载 Python 导出的 MNS 2.0（13 槽位）签名地址模型包...');
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [inputText, setInputText] = useState<string>(PRESET_SAMPLES[0].text);
  const [mode, setMode] = useState<ParseMode>('cot_4step');
  const [batchMode, setBatchMode] = useState<boolean>(false);
  const [batchInput, setBatchInput] = useState<string>(
    PRESET_SAMPLES.map((s) => s.text).join('\n')
  );

  // Auto-load Python-trained Ed25519-signed bundle on mount
  useEffect(() => {
    let cancelled = false;
    async function loadPretrained() {
      try {
        const resp = await fetch('/assets/mns_address_bundle_v2.json');
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const bundleJson = (await resp.json()) as AddressSystemBundle;
        const coordKp = keyPairFromDeterministicLabel('coordinator_mns');
        const restored = restoreAddressBundle(bundleJson, {
          requireSignature: true,
          trustedCoordinatorPubHex: coordKp.publicKeyHex,
        });
        if (!cancelled) {
          setRuntime(restored);
          setStatusMsg(
            `已从 Python 持久化快照恢复 ${restored.bundleVersion}（耗时 ${restored.restoreMs.toFixed(1)} ms · SHA-256 & Ed25519 验签通过）`
          );
          setIsLoading(false);
        }
      } catch (err) {
        if (!cancelled) {
          setStatusMsg(
            `未能加载预导出快照（${err instanceof Error ? err.message : String(err)}），可点击右侧「浏览器端现场训练」。`
          );
          setIsLoading(false);
        }
      }
    }
    void loadPretrained();
    return () => {
      cancelled = true;
    };
  }, []);

  const handleTrainInBrowser = async () => {
    setIsLoading(true);
    setStatusMsg('正在浏览器端 CPU 现场训练 4 个 13 槽位专长专家并签署 MNS 2.0 Bundle...');
    await new Promise((r) => setTimeout(r, 30));
    try {
      const ds = buildM2AddressDataset({
        seed: 202604,
        trainPerScript: 56,
        calPerScript: 18,
        holdoutPerScript: 24,
      });
      const scripts = ['zh_hans', 'zh_hant', 'en', 'mixed'] as const;
      const registry = new TrustedKeyRegistry();
      const experts = scripts.map((sc, idx) => {
        const t = new AddressSequenceTagger({
          expertId: `expert_${sc}`,
          scriptSpecialty: sc,
          hiddenDim: 48,
          seed: 202604 + idx * 17,
        });
        t.train(
          ds.train.filter((r) => r.example.script === sc).map((r) => r.example),
          { epochs: 22, batchSize: 32, learningRate: 0.015, seed: 202604 + idx * 17 }
        );
        const kp = keyPairFromDeterministicLabel(t.expertId);
        registry.register(t.expertId, kp.publicKeyHex);
        return t;
      });
      const coordKp = keyPairFromDeterministicLabel('coordinator_mns');
      registry.register(coordKp.expertId, coordKp.publicKeyHex);
      const engine = new AddressMultiExpertEngine({ experts });
      engine.calibrate(ds.calibration);
      const bundle = buildAddressBundle({
        engine,
        registry,
        bundleVersion: 'v1.0.0-browser',
        coordinatorKeyPair: coordKp,
      });
      const restored = restoreAddressBundle(bundle, {
        requireSignature: true,
        trustedCoordinatorPubHex: coordKp.publicKeyHex,
      });
      setRuntime(restored);
      setStatusMsg(
        `浏览器端训练与 Ed25519 签发完成（${restored.bundleVersion} · 恢复 ${restored.restoreMs.toFixed(1)} ms）`
      );
    } finally {
      setIsLoading(false);
    }
  };

  const singleResult = useMemo<{
    cot: AddressCotResult | null;
    direct: ReturnType<AddressMultiExpertEngine['predict']> | null;
  }>(() => {
    if (!runtime || !inputText.trim()) return { cot: null, direct: null };
    if (mode === 'cot_4step') {
      return { cot: runtime.cot.parse(inputText), direct: null };
    }
    return { cot: null, direct: runtime.engine.predict(inputText, mode, true) };
  }, [runtime, inputText, mode]);

  const batchResults = useMemo(() => {
    if (!runtime || !batchMode) return [];
    const lines = batchInput
      .split('\n')
      .map((l) => l.trim())
      .filter((l) => l.length > 0);
    return lines.map((line) => runtime.cot.parse(line));
  }, [runtime, batchMode, batchInput]);

  const activeSpans = singleResult.cot
    ? singleResult.cot.spans
    : singleResult.direct?.spans ?? [];
  const activeLatency = singleResult.cot
    ? singleResult.cot.trace.totalLatencyMs
    : singleResult.direct?.latencyMs ?? 0;

  return (
    <div className="space-y-5">
      {/* Header & MNS 1.0 Bundle Security Banner */}
      <div className="bg-white border border-slate-200 rounded-lg p-5 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div>
          <div className="flex items-center gap-2.5 flex-wrap">
            <h1 className="text-base font-bold text-slate-900">
              简 / 繁 / 英多神经网络地址识别与 4 步思维链解析台
            </h1>
            {runtime && (
              <span className="px-2 py-0.5 text-[11px] font-semibold rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200">
                {runtime.signatureVerified ? 'Ed25519 验签通过' : 'SHA-256 校验通过'} · {runtime.bundleVersion}
              </span>
            )}
          </div>
          <p className="text-xs text-slate-500 mt-1">{statusMsg}</p>
          {runtime && (
            <div className="mt-2 flex flex-wrap gap-3 text-[11px] text-slate-600 font-mono">
              <span>Bundle SHA-256: {runtime.bundleChecksum.slice(0, 14)}...</span>
              <span>专家数: {runtime.engine.experts.size}（{Array.from(runtime.engine.experts.keys()).join(', ')}）</span>
              <span>字典版本: {runtime.cot.gazetteer.version}</span>
            </div>
          )}
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => setBatchMode((v) => !v)}
            className={`px-3 py-1.5 text-xs font-medium rounded-md border transition-colors ${
              batchMode
                ? 'bg-slate-900 text-white border-slate-900'
                : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-50'
            }`}
          >
            {batchMode ? '切回单条调试' : '批量解析模式'}
          </button>
          <button
            type="button"
            disabled={isLoading}
            onClick={() => void handleTrainInBrowser()}
            className="px-3 py-1.5 text-xs font-medium bg-blue-600 text-white rounded-md hover:bg-blue-700 disabled:opacity-50"
          >
            {isLoading ? '加载中...' : '浏览器端现场训练'}
          </button>
        </div>
      </div>

      {!batchMode ? (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          {/* Left: Input + Presets + Highlighted Spans + Standardized Fields */}
          <div className="lg:col-span-7 space-y-5">
            <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
              <div className="flex items-center justify-between gap-3 flex-wrap">
                <span className="text-xs font-semibold text-slate-800">输入待解析地址（支持简 / 繁 / 英 / 混写 / 错别字 / 备注）</span>
                <select
                  value={mode}
                  onChange={(e) => setMode(e.target.value as ParseMode)}
                  className="text-xs px-2.5 py-1.5 bg-white border border-slate-300 rounded-md text-slate-800"
                >
                  <option value="cot_4step">M4 完整 4 步 CoT（推荐）</option>
                  <option value="top2_gating">M3 自适应稀疏 Top-2 门控</option>
                  <option value="top1_gating">M3 极速稀疏 Top-1 门控</option>
                  <option value="soft_gating">M3 全专家软门控融合</option>
                </select>
              </div>

              <textarea
                rows={4}
                value={inputText}
                onChange={(e) => setInputText(e.target.value)}
                placeholder="输入任意简体、繁体（港澳台）、英文、多行电商表单或中英混写地址..."
                className="w-full px-3 py-2 text-sm border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600 font-mono"
              />

              <div className="flex flex-wrap gap-1.5">
                {PRESET_SAMPLES.map((sample) => (
                  <button
                    key={sample.label}
                    type="button"
                    onClick={() => setInputText(sample.text)}
                    className="px-2.5 py-1 text-[11px] rounded-md bg-slate-100 hover:bg-blue-50 hover:text-blue-700 text-slate-700 border border-slate-200 transition-colors"
                  >
                    {sample.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Highlighted Field Segmentation */}
            <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
              <div className="flex items-center justify-between">
                <h2 className="text-xs font-semibold text-slate-900">字段切分高亮（无损字符偏移）</h2>
                <span className="text-[11px] font-mono text-slate-500">
                  端到端延迟: <strong className="text-slate-900">{activeLatency.toFixed(2)} ms</strong>
                  {singleResult.cot && (
                    <>
                      {' · '}脚本: <strong>{singleResult.cot.scriptProfile.dominant}</strong>
                      {' · '}专家调用: <strong>{singleResult.cot.trace.totalExpertCalls}</strong>
                    </>
                  )}
                  {singleResult.direct && (
                    <>
                      {' · '}选中专家: <strong>{singleResult.direct.selectedExperts.join(' + ')}</strong>
                    </>
                  )}
                </span>
              </div>

              <div className="p-3 bg-slate-50 border border-slate-200 rounded-md min-h-[56px]">
                {renderHighlightedText(inputText, activeSpans)}
              </div>

              {/* Standardized Output & Hierarchy Completion */}
              {singleResult.cot && (
                <div className="space-y-3">
                  <div className="flex items-center justify-between gap-2 flex-wrap">
                    <h3 className="text-xs font-semibold text-slate-800">
                      Step 4 标准化结构化输出（含缺省上级补全、GB/T 2260 adcode & 同名消歧）
                    </h3>
                    <div className="flex items-center gap-1.5 flex-wrap">
                      {singleResult.cot.hierarchyVerification.adcode && (
                        <span className="text-[11px] px-2 py-0.5 rounded-full font-mono font-semibold bg-blue-50 text-blue-700 border border-blue-200">
                          adcode {singleResult.cot.hierarchyVerification.adcode}
                          {singleResult.cot.hierarchyVerification.disambiguationSource
                            ? ` · ${singleResult.cot.hierarchyVerification.disambiguationSource}`
                            : ''}
                        </span>
                      )}
                      {singleResult.cot.hierarchyVerification.disambiguationSource === 'ambiguous' && (
                        <span className="text-[11px] px-2 py-0.5 rounded-full font-medium bg-amber-50 text-amber-800 border border-amber-300">
                          同名区县歧义（{singleResult.cot.hierarchyVerification.adcodeCandidates.length} 候选）
                        </span>
                      )}
                      <span
                        className={`text-[11px] px-2 py-0.5 rounded-full font-medium ${
                          singleResult.cot.hierarchyVerification.valid
                            ? 'bg-emerald-50 text-emerald-700 border border-emerald-200'
                            : 'bg-rose-50 text-rose-700 border border-rose-200'
                        }`}
                      >
                        {singleResult.cot.hierarchyVerification.valid ? '行政层级校验通过' : '存在层级冲突'}
                      </span>
                    </div>
                  </div>
                  {singleResult.cot.hierarchyVerification.adcodeCandidates.length > 0 && (
                    <div className="text-[11px] bg-amber-50 border border-amber-200 text-amber-900 px-3 py-1.5 rounded-md font-mono">
                      同名区县候选（补充省/市/邮编/固话区号可自动消歧）：
                      {singleResult.cot.hierarchyVerification.adcodeCandidates.join(' | ')}
                    </div>
                  )}

                  <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
                    {Object.entries(singleResult.cot.standardizedFields).map(([slot, val]) => {
                      const isInferred = slot in singleResult.cot!.inferredFields;
                      const style = SLOT_META[slot as AddressSlot];
                      return (
                        <div
                          key={slot}
                          className={`p-2 rounded border text-xs ${style?.bg ?? 'bg-slate-50'} ${style?.border ?? 'border-slate-200'}`}
                        >
                          <div className="flex items-center justify-between text-[10px] opacity-80">
                            <span className="font-mono font-semibold">{slot}</span>
                            <span>{isInferred ? 'CoT 推断补全' : style?.label}</span>
                          </div>
                          <div className="font-semibold mt-0.5 break-all">{val}</div>
                        </div>
                      );
                    })}
                  </div>

                  {singleResult.cot.bilingualRoadAlt && (
                    <div className="text-xs bg-indigo-50 border border-indigo-200 text-indigo-800 px-3 py-2 rounded-md">
                      香港中英双语街名对照：<strong>{singleResult.cot.standardizedFields.ROAD}</strong> ↔{' '}
                      <strong>{singleResult.cot.bilingualRoadAlt}</strong>
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>

          {/* Right: 4-Step Auditable CoT Trace & EMA Edges */}
          <div className="lg:col-span-5 space-y-5">
            <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
              <div className="flex items-center justify-between">
                <h2 className="text-xs font-semibold text-slate-900">4 步结构化思维链（CoT Trace）</h2>
                {singleResult.cot && (
                  <span className="text-[11px] font-mono text-slate-500">
                    回溯次数: {singleResult.cot.trace.backtrackCount}
                  </span>
                )}
              </div>

              {singleResult.cot ? (
                <div className="space-y-2.5">
                  {singleResult.cot.trace.steps.map((step, idx) => (
                    <div
                      key={step.stepId}
                      className={`p-3 rounded-md border text-xs ${
                        step.backtracked
                          ? 'bg-amber-50 border-amber-300'
                          : step.passed
                            ? 'bg-slate-50 border-slate-200'
                            : 'bg-rose-50 border-rose-200'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-semibold text-slate-900">
                          Step {idx + 1} · {step.stepName}
                        </span>
                        <span className="font-mono text-[11px] text-slate-500">
                          {step.durationMs.toFixed(2)} ms · conf {(step.confidence * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="mt-1 text-[11px] font-mono text-slate-600">
                        执行器: <strong className="text-slate-800">{step.executorId}</strong>
                        {step.backtracked && (
                          <span className="ml-2 px-1.5 py-0.5 rounded bg-amber-200 text-amber-900 font-semibold">
                            已触发步级回溯
                          </span>
                        )}
                      </div>
                      <div className="mt-1 text-[11px] text-slate-600 break-all">{step.summary}</div>
                      {step.warnings.length > 0 && (
                        <ul className="mt-1.5 space-y-0.5 text-[11px] text-amber-800 list-disc list-inside">
                          {step.warnings.map((w, wi) => (
                            <li key={wi}>{w}</li>
                          ))}
                        </ul>
                      )}
                    </div>
                  ))}
                </div>
              ) : (
                <p className="text-xs text-slate-500">
                  当前为 M3 单步稀疏门控模式；切换回「M4 完整 4 步 CoT」即可查看 4 步草稿、层级校验与回溯轨迹。
                </p>
              )}
            </div>

            {runtime && (
              <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-2.5">
                <h2 className="text-xs font-semibold text-slate-900">MNS 1.0 专长专家与 EMA 路由边状态</h2>
                <div className="space-y-1.5">
                  {Object.values(runtime.orchestrator.edges).map((ed) => (
                    <div
                      key={ed.edgeId}
                      className="flex items-center justify-between text-xs px-3 py-2 rounded bg-slate-50 border border-slate-200 font-mono"
                    >
                      <span className="text-slate-800">{ed.edgeId}</span>
                      <div className="flex items-center gap-2">
                        <span className="text-slate-600">EMA={ed.weight.toFixed(3)}</span>
                        <span
                          className={`px-1.5 py-0.5 rounded text-[10px] font-semibold ${
                            ed.active ? 'bg-emerald-100 text-emerald-800' : 'bg-rose-100 text-rose-700'
                          }`}
                        >
                          {ed.active ? 'ACTIVE' : 'PRUNED'}
                        </span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      ) : (
        /* Batch Parsing Panel */
        <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-xs font-semibold text-slate-900">批量多语地址解析（每行一条）</h2>
            <span className="text-xs font-mono text-slate-600">
              共 {batchResults.length} 条 · 总耗时{' '}
              {batchResults.reduce((s, r) => s + r.trace.totalLatencyMs, 0).toFixed(2)} ms
            </span>
          </div>
          <textarea
            rows={6}
            value={batchInput}
            onChange={(e) => setBatchInput(e.target.value)}
            className="w-full px-3 py-2 text-xs font-mono border border-slate-300 rounded-md"
          />
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-2 pr-3">脚本</th>
                  <th className="py-2 pr-3">原始地址 & 高亮切分</th>
                  <th className="py-2 pr-3">补全后省/市</th>
                  <th className="py-2 pr-3">层级</th>
                  <th className="py-2 text-right">延迟</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {batchResults.map((r, idx) => (
                  <tr key={idx}>
                    <td className="py-2 pr-3 font-mono text-[11px]">{r.scriptProfile.dominant}</td>
                    <td className="py-2 pr-3">{renderHighlightedText(r.rawText, r.spans)}</td>
                    <td className="py-2 pr-3 font-mono text-[11px]">
                      {[r.standardizedFields.ADMIN1, r.standardizedFields.ADMIN2].filter(Boolean).join(' / ') || '—'}
                    </td>
                    <td className="py-2 pr-3">
                      <span
                        className={`px-1.5 py-0.5 rounded text-[10px] ${
                          r.hierarchyVerification.valid
                            ? 'bg-emerald-50 text-emerald-700'
                            : 'bg-rose-50 text-rose-700'
                        }`}
                      >
                        {r.hierarchyVerification.valid ? 'OK' : 'CONFLICT'}
                      </span>
                    </td>
                    <td className="py-2 text-right font-mono text-[11px]">
                      {r.trace.totalLatencyMs.toFixed(2)} ms
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
