import { AddressDatasetRecord, evaluateM2ByGroup } from './addressDataset';
import {
  AddressContract,
  AddressEvalReport,
  AddressSpan,
  AddressToken,
  BIOES_TAGS,
  DEFAULT_ADDRESS_CONTRACT,
  ScriptLabel,
  ScriptProfile,
  TAG_TO_ID,
  bioesToSpans,
  detectScriptProfile,
  spansToBioes,
  tokenizeAddress,
} from './addressSchema';
import {
  ADDRESS_FEATURE_DIM,
  AddressSequenceTagger,
  viterbiDecodeBioes,
} from './addressTagger';

export type AddressInferenceStrategy =
  | 'fixed_weights'
  | 'soft_gating'
  | 'top1_gating'
  | 'top2_gating';

export const ALL_ADDRESS_STRATEGIES: readonly AddressInferenceStrategy[] = [
  'fixed_weights',
  'soft_gating',
  'top1_gating',
  'top2_gating',
];

const ALL_SCRIPTS: readonly ScriptLabel[] = ['zh_hans', 'zh_hant', 'en', 'mixed'];

export interface AddressContractCheck {
  expertId: string;
  valid: boolean;
  reasons: string[];
}

export interface AddressCalibrationState {
  contractId: string;
  expertIds: string[];
  expertSpecialties: Record<string, ScriptLabel>;
  fixedWeights: Record<string, number>;
  scriptLosses: Record<string, Record<string, number>>;
  gatingTemperature: number;
  tokenAlpha: number;
  sparseTop1Threshold: number;
  calibrationSize: number;
}

export interface AddressJointPrediction {
  text: string;
  strategy: AddressInferenceStrategy;
  scriptProfile: ScriptProfile;
  selectedExperts: string[];
  expertWeights: Record<string, number>;
  expertCalls: number;
  tokens: AddressToken[];
  tags: string[];
  spans: AddressSpan[];
  fields: Record<string, string[]>;
  avgConfidence: number;
  latencyMs: number;
}

export interface AddressStrategyEvaluation {
  strategy: AddressInferenceStrategy;
  overall: AddressEvalReport;
  byScript: Partial<Record<ScriptLabel, AddressEvalReport>>;
  byRegime: Record<string, AddressEvalReport>;
  avgExpertCalls: number;
  avgLatencyMs: number;
  collaborationGainMacroF1: number;
}

export interface AddressJointInferenceReport {
  contractId: string;
  expertIds: string[];
  calibrationSize: number;
  holdoutSize: number;
  bestSingleExpertId: string;
  bestSingleMacroF1: number;
  bestSingleFullEm: number;
  strategies: Record<AddressInferenceStrategy, AddressStrategyEvaluation>;
}

function softmaxWeights(losses: Record<string, number>, temperature: number): Record<string, number> {
  const ids = Object.keys(losses);
  if (ids.length === 0) return {};
  const temp = Math.max(1e-4, temperature);
  const scores: Record<string, number> = {};
  let maxS = -Infinity;
  for (const eid of ids) {
    const s = -losses[eid] / temp;
    scores[eid] = s;
    if (s > maxS) maxS = s;
  }
  const exps: Record<string, number> = {};
  let sum = 0;
  for (const eid of ids) {
    const e = Math.exp(scores[eid] - maxS);
    exps[eid] = e;
    sum += e;
  }
  const denom = Math.max(1e-12, sum);
  const out: Record<string, number> = {};
  for (const eid of ids) out[eid] = exps[eid] / denom;
  return out;
}

function tokenCrossEntropy(probsSeq: readonly (readonly number[])[], goldTags: readonly string[]): number {
  if (goldTags.length === 0) return 0;
  let total = 0;
  for (let i = 0; i < goldTags.length; i++) {
    const tid = TAG_TO_ID.get(goldTags[i]) ?? 0;
    const p = Math.max(1e-6, probsSeq[i][tid]);
    total += -Math.log(p);
  }
  return total / goldTags.length;
}

export class AddressMultiExpertEngine {
  public readonly contract: AddressContract;
  public readonly sparseTop1Threshold: number;
  public readonly experts = new Map<string, AddressSequenceTagger>();
  public calibration: AddressCalibrationState | null = null;

  constructor(params?: {
    experts?: readonly AddressSequenceTagger[];
    contract?: AddressContract;
    sparseTop1Threshold?: number;
  }) {
    this.contract = params?.contract ?? DEFAULT_ADDRESS_CONTRACT;
    this.sparseTop1Threshold = params?.sparseTop1Threshold ?? 0.85;
    if (params?.experts) {
      for (const exp of params.experts) this.registerExpert(exp);
    }
  }

  public registerExpert(expert: AddressSequenceTagger): void {
    this.experts.set(expert.expertId, expert);
  }

  public verifyExpertContract(expert: AddressSequenceTagger): AddressContractCheck {
    const reasons: string[] = [];
    if (expert.contract.contractId !== this.contract.contractId) {
      reasons.push(
        `contractId 不匹配: expected=${this.contract.contractId}, got=${expert.contract.contractId}`
      );
    }
    if (expert.contract.numClasses !== this.contract.numClasses) {
      reasons.push(
        `numClasses 不匹配: expected=${this.contract.numClasses}, got=${expert.contract.numClasses}`
      );
    }
    const ls = expert.getLayerSizes();
    if (ls[0] !== ADDRESS_FEATURE_DIM) {
      reasons.push(
        `输入特征维度不匹配: expected=${ADDRESS_FEATURE_DIM}, got=${ls[0]}`
      );
    }
    if (ls[ls.length - 1] !== this.contract.numClasses) {
      reasons.push(
        `输出类别维度不匹配: expected=${this.contract.numClasses}, got=${ls[ls.length - 1]}`
      );
    }
    return {
      expertId: expert.expertId,
      valid: reasons.length === 0,
      reasons,
    };
  }

  public verifyAllContracts(): AddressContractCheck[] {
    return Array.from(this.experts.values()).map((e) => this.verifyExpertContract(e));
  }

  private ensureValidContracts(): void {
    if (this.experts.size === 0) {
      throw new Error('AddressMultiExpertEngine 未注册任何专家。');
    }
    const failed = this.verifyAllContracts().filter((c) => !c.valid);
    if (failed.length > 0) {
      const msg = failed.map((c) => `${c.expertId}: ${c.reasons.join(', ')}`).join('; ');
      throw new Error(`地址专家输出契约校验失败: ${msg}`);
    }
  }

  private computeTokenWeights(
    baseWeights: Record<string, number>,
    tokens: readonly AddressToken[],
    index: number,
    profile: ScriptProfile,
    tokenAlpha: number
  ): Record<string, number> {
    const ids = Object.keys(baseWeights);
    if (tokenAlpha <= 1e-9 || ids.length <= 1) return baseWeights;

    let tokKind = tokens[index].kind;
    if (tokKind === 'digit') {
      const prevK = index > 0 ? tokens[index - 1].kind : '';
      const nextK = index + 1 < tokens.length ? tokens[index + 1].kind : '';
      if (prevK === 'alpha' && nextK !== 'cjk') tokKind = 'alpha';
      else if (nextK === 'cjk' || prevK === 'cjk') tokKind = 'cjk';
    }

    const adjusted: Record<string, number> = {};
    let sum = 0;
    for (const eid of ids) {
      const spec = this.experts.get(eid)!.scriptSpecialty;
      let mult = 1.0;
      if (tokKind === 'alpha') {
        if (spec === 'en') mult = 1.0 + tokenAlpha * 2.0;
        else if (spec === 'mixed') mult = 1.0 + tokenAlpha * 0.5;
        else mult = Math.max(0.15, 1.0 - tokenAlpha * 0.85);
      } else if (tokKind === 'cjk') {
        const preferredCjk: ScriptLabel =
          profile.tradMarkers > profile.simpMarkers ? 'zh_hant' : 'zh_hans';
        if (spec === preferredCjk) mult = 1.0 + tokenAlpha * 2.0;
        else if (spec === 'zh_hans' || spec === 'zh_hant' || spec === 'mixed') {
          mult = 1.0 + tokenAlpha * 0.5;
        } else if (spec === 'en') {
          mult = Math.max(0.15, 1.0 - tokenAlpha * 0.9);
        }
      }
      adjusted[eid] = baseWeights[eid] * mult;
      sum += adjusted[eid];
    }
    const denom = Math.max(1e-12, sum);
    for (const eid of ids) adjusted[eid] /= denom;
    return adjusted;
  }

  private selectActiveExperts(
    strategy: AddressInferenceStrategy,
    profile: ScriptProfile,
    cal: AddressCalibrationState
  ): [string[], Record<string, number>] {
    const expertIds = cal.expertIds;
    if (strategy === 'fixed_weights') {
      return [[...expertIds], { ...cal.fixedWeights }];
    }
    const dom = profile.dominant;
    const losses = cal.scriptLosses[dom] ?? cal.scriptLosses.mixed;
    const baseWeights = softmaxWeights(losses, cal.gatingTemperature);

    if (strategy === 'soft_gating') {
      return [[...expertIds], baseWeights];
    }

    const ranked = [...expertIds].sort((a, b) => baseWeights[b] - baseWeights[a]);
    if (strategy === 'top1_gating') {
      const best = ranked[0];
      return [[best], { [best]: 1.0 }];
    }

    if (dom !== 'mixed' && baseWeights[ranked[0]] >= cal.sparseTop1Threshold) {
      const best = ranked[0];
      return [[best], { [best]: 1.0 }];
    }

    const hasMixedSpec = expertIds.some((eid) => cal.expertSpecialties[eid] === 'mixed');
    if (dom === 'mixed' && !hasMixedSpec && ranked.length >= 2) {
      const preferredCjk: ScriptLabel =
        profile.tradMarkers > profile.simpMarkers ? 'zh_hant' : 'zh_hans';
      let cjkCands = ranked.filter((eid) => cal.expertSpecialties[eid] === preferredCjk);
      if (cjkCands.length === 0) {
        cjkCands = ranked.filter(
          (eid) => cal.expertSpecialties[eid] === 'zh_hans' || cal.expertSpecialties[eid] === 'zh_hant'
        );
      }
      const enCands = ranked.filter((eid) => cal.expertSpecialties[eid] === 'en');
      if (cjkCands.length > 0 && enCands.length > 0) {
        const pair = [cjkCands[0], enCands[0]];
        return [pair, { [pair[0]]: 0.55, [pair[1]]: 0.45 }];
      }
    }

    const top2 = ranked.slice(0, Math.min(2, ranked.length));
    const subSum = Math.max(
      1e-12,
      top2.reduce((s, eid) => s + baseWeights[eid], 0)
    );
    const outW: Record<string, number> = {};
    for (const eid of top2) outW[eid] = baseWeights[eid] / subSum;
    return [top2, outW];
  }

  public calibrate(calibrationRecords: readonly AddressDatasetRecord[]): AddressCalibrationState {
    this.ensureValidContracts();
    if (calibrationRecords.length === 0) {
      throw new Error('calibrationRecords 不能为空。');
    }

    const expertIds = Array.from(this.experts.keys());
    const expertSpecialties: Record<string, ScriptLabel> = {};
    for (const eid of expertIds) {
      expertSpecialties[eid] = this.experts.get(eid)!.scriptSpecialty;
    }

    const calTokens: AddressToken[][] = [];
    const calGold: string[][] = [];
    const calProfiles: ScriptProfile[] = [];
    const probCache: Record<string, number[][][]> = {};
    for (const eid of expertIds) probCache[eid] = [];

    for (const rec of calibrationRecords) {
      const toks = tokenizeAddress(rec.example.text);
      const gold = spansToBioes(toks, rec.example.spans);
      const prof = detectScriptProfile(rec.example.text);
      calTokens.push(toks);
      calGold.push(gold);
      calProfiles.push(prof);
      for (const eid of expertIds) {
        const { probs } = this.experts.get(eid)!.predictTokenProbs(rec.example.text);
        probCache[eid].push(probs);
      }
    }

    const globalSums: Record<string, number> = {};
    for (const eid of expertIds) globalSums[eid] = 0;
    for (let i = 0; i < calibrationRecords.length; i++) {
      for (const eid of expertIds) {
        globalSums[eid] += tokenCrossEntropy(probCache[eid][i], calGold[i]);
      }
    }
    const globalLosses: Record<string, number> = {};
    for (const eid of expertIds) globalLosses[eid] = globalSums[eid] / calibrationRecords.length;
    const fixedWeights = softmaxWeights(globalLosses, 0.5);

    const scriptLosses: Record<string, Record<string, number>> = {};
    for (const sc of ALL_SCRIPTS) {
      const idxs: number[] = [];
      calibrationRecords.forEach((r, idx) => {
        if (r.example.script === sc) idxs.push(idx);
      });
      const scMap: Record<string, number> = {};
      for (const eid of expertIds) {
        if (idxs.length > 0) {
          scMap[eid] =
            idxs.reduce((s, idx) => s + tokenCrossEntropy(probCache[eid][idx], calGold[idx]), 0) /
            idxs.length;
        } else {
          scMap[eid] = globalLosses[eid];
        }
      }
      scriptLosses[sc] = scMap;
    }

    let bestTemp = 0.12;
    let bestTempLoss = Infinity;
    for (const candTemp of [0.05, 0.12, 0.25, 0.5]) {
      let totalL = 0;
      for (let idx = 0; idx < calibrationRecords.length; idx++) {
        const dom = calProfiles[idx].dominant;
        const w = softmaxWeights(scriptLosses[dom], candTemp);
        const tLen = calTokens[idx].length;
        const blended: number[][] = [];
        for (let t = 0; t < tLen; t++) {
          const row = new Array<number>(BIOES_TAGS.length).fill(0);
          for (const eid of expertIds) {
            const we = w[eid];
            const pe = probCache[eid][idx][t];
            for (let c = 0; c < BIOES_TAGS.length; c++) row[c] += we * pe[c];
          }
          blended.push(row);
        }
        totalL += tokenCrossEntropy(blended, calGold[idx]);
      }
      const avgL = totalL / calibrationRecords.length;
      if (avgL < bestTempLoss) {
        bestTempLoss = avgL;
        bestTemp = candTemp;
      }
    }

    const mixedIdxs: number[] = [];
    calibrationRecords.forEach((r, idx) => {
      if (r.example.script === 'mixed') mixedIdxs.push(idx);
    });
    let bestAlpha = 0.45;
    if (mixedIdxs.length > 0) {
      let bestAlphaLoss = Infinity;
      const tempState: AddressCalibrationState = {
        contractId: this.contract.contractId,
        expertIds,
        expertSpecialties,
        fixedWeights,
        scriptLosses,
        gatingTemperature: bestTemp,
        tokenAlpha: 0,
        sparseTop1Threshold: this.sparseTop1Threshold,
        calibrationSize: calibrationRecords.length,
      };
      for (const candAlpha of [0.0, 0.35, 0.65, 0.9]) {
        let totalL = 0;
        for (const idx of mixedIdxs) {
          const prof = calProfiles[idx];
          const [selIds, baseW] = this.selectActiveExperts('top2_gating', prof, tempState);
          const tLen = calTokens[idx].length;
          const blended: number[][] = [];
          for (let t = 0; t < tLen; t++) {
            const tw = this.computeTokenWeights(baseW, calTokens[idx], t, prof, candAlpha);
            const row = new Array<number>(BIOES_TAGS.length).fill(0);
            for (const eid of selIds) {
              const we = tw[eid];
              const pe = probCache[eid][idx][t];
              for (let c = 0; c < BIOES_TAGS.length; c++) row[c] += we * pe[c];
            }
            blended.push(row);
          }
          totalL += tokenCrossEntropy(blended, calGold[idx]);
        }
        const avgL = totalL / mixedIdxs.length;
        if (avgL < bestAlphaLoss) {
          bestAlphaLoss = avgL;
          bestAlpha = candAlpha;
        }
      }
    }

    this.calibration = {
      contractId: this.contract.contractId,
      expertIds,
      expertSpecialties,
      fixedWeights,
      scriptLosses,
      gatingTemperature: bestTemp,
      tokenAlpha: bestAlpha,
      sparseTop1Threshold: this.sparseTop1Threshold,
      calibrationSize: calibrationRecords.length,
    };
    return this.calibration;
  }

  public loadCalibration(state: AddressCalibrationState): AddressCalibrationState {
    this.ensureValidContracts();
    this.calibration = {
      ...state,
      expertIds: [...state.expertIds],
      expertSpecialties: { ...state.expertSpecialties },
      fixedWeights: { ...state.fixedWeights },
      scriptLosses: Object.fromEntries(
        Object.entries(state.scriptLosses).map(([k, v]) => [k, { ...v }])
      ),
    };
    return this.calibration;
  }

  public predict(
    text: string,
    strategy: AddressInferenceStrategy = 'top2_gating',
    useViterbi = true,
    constraints?: {
      forceOMask?: readonly boolean[] | null;
      hardBoundaryBefore?: readonly boolean[] | null;
    }
  ): AddressJointPrediction {
    if (!this.calibration) {
      throw new Error('请先调用 calibrate() 或 loadCalibration() 再进行联合推理。');
    }
    const t0 = performance.now();
    const profile = detectScriptProfile(text);
    const tokens = tokenizeAddress(text);
    const [selectedIds, baseWeights] = this.selectActiveExperts(strategy, profile, this.calibration);

    const expertProbs: Record<string, number[][]> = {};
    for (const eid of selectedIds) {
      expertProbs[eid] = this.experts.get(eid)!.predictTokenProbs(text).probs;
    }

    const useTokenAlpha =
      (strategy === 'top2_gating' || strategy === 'soft_gating') && profile.dominant === 'mixed'
        ? this.calibration.tokenAlpha
        : 0.0;

    const numClasses = BIOES_TAGS.length;
    const fusedProbs: number[][] = [];
    for (let idx = 0; idx < tokens.length; idx++) {
      if (selectedIds.length === 1) {
        fusedProbs.push(expertProbs[selectedIds[0]][idx]);
      } else {
        const tw = this.computeTokenWeights(baseWeights, tokens, idx, profile, useTokenAlpha);
        const row = new Array<number>(numClasses).fill(0);
        for (const eid of selectedIds) {
          const we = tw[eid];
          const pe = expertProbs[eid][idx];
          for (let c = 0; c < numClasses; c++) row[c] += we * pe[c];
        }
        fusedProbs.push(row);
      }
    }

    const tags = useViterbi
      ? viterbiDecodeBioes(fusedProbs, constraints)
      : fusedProbs.map((p) => {
          let bestC = 0;
          for (let c = 1; c < numClasses; c++) if (p[c] > p[bestC]) bestC = c;
          return BIOES_TAGS[bestC];
        });

    const spans = bioesToSpans(text, tokens, tags);
    const fields: Record<string, string[]> = {};
    for (const sp of spans) {
      if (!fields[sp.slot]) fields[sp.slot] = [];
      fields[sp.slot].push(sp.text);
    }

    const avgConfidence =
      tokens.length > 0
        ? tags.reduce((s, tg, i) => s + fusedProbs[i][TAG_TO_ID.get(tg) ?? 0], 0) / tokens.length
        : 1.0;

    return {
      text,
      strategy,
      scriptProfile: profile,
      selectedExperts: selectedIds,
      expertWeights: baseWeights,
      expertCalls: selectedIds.length,
      tokens,
      tags,
      spans,
      fields,
      avgConfidence,
      latencyMs: performance.now() - t0,
    };
  }

  public evaluateStrategy(
    records: readonly AddressDatasetRecord[],
    strategy: AddressInferenceStrategy,
    bestSingleMacroF1 = 0,
    useViterbi = true
  ): AddressStrategyEvaluation {
    const t0 = performance.now();
    const predTags: string[][] = [];
    let totalCalls = 0;
    for (const rec of records) {
      const res = this.predict(rec.example.text, strategy, useViterbi);
      predTags.push(res.tags);
      totalCalls += res.expertCalls;
    }
    const elapsedMs = performance.now() - t0;
    const grouped = evaluateM2ByGroup(records, predTags, elapsedMs);
    return {
      strategy,
      overall: grouped.overall,
      byScript: grouped.byScript,
      byRegime: grouped.byRegime,
      avgExpertCalls: totalCalls / Math.max(1, records.length),
      avgLatencyMs: elapsedMs / Math.max(1, records.length),
      collaborationGainMacroF1: grouped.overall.macroF1 - bestSingleMacroF1,
    };
  }

  public evaluateAllStrategies(
    holdoutRecords: readonly AddressDatasetRecord[],
    useViterbi = true
  ): AddressJointInferenceReport {
    if (!this.calibration) {
      throw new Error('请先调用 calibrate()。');
    }
    let bestSingleExpertId = '';
    let bestSingleMacroF1 = -1;
    let bestSingleFullEm = 0;

    for (const [eid, exp] of this.experts.entries()) {
      const preds = holdoutRecords.map((r) => exp.parse(r.example.text, useViterbi).tags);
      const ov = evaluateM2ByGroup(holdoutRecords, preds).overall;
      if (ov.macroF1 > bestSingleMacroF1) {
        bestSingleMacroF1 = ov.macroF1;
        bestSingleFullEm = ov.fullAddressEm;
        bestSingleExpertId = eid;
      }
    }

    const strategies = {} as Record<AddressInferenceStrategy, AddressStrategyEvaluation>;
    for (const strat of ALL_ADDRESS_STRATEGIES) {
      strategies[strat] = this.evaluateStrategy(holdoutRecords, strat, bestSingleMacroF1, useViterbi);
    }

    return {
      contractId: this.contract.contractId,
      expertIds: Array.from(this.experts.keys()),
      calibrationSize: this.calibration.calibrationSize,
      holdoutSize: holdoutRecords.length,
      bestSingleExpertId,
      bestSingleMacroF1,
      bestSingleFullEm,
      strategies,
    };
  }
}
