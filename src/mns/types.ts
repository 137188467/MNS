export type TaskId = 'multiply' | 'quadratic_mix' | 'sin_cos_wave';
export type OldTaskId = 'linear_affine' | 'radial_norm';

export interface Sample {
  x: [number, number];
  y: number;
}

export interface UnlabeledInput {
  x: [number, number];
}

export interface ProvenanceEntry {
  expertId: string;
  packetId: string;
  modelVersion: string;
  hop: number;
  taskLabel: string;
  createdAt: string;
  checksum: string;
}

export type RejectionCode =
  | 'RECIPIENT_MISMATCH'
  | 'INVALID_TYPE_OR_TASK'
  | 'INVALID_STRUCTURE'
  | 'INVALID_NUMERIC_OR_RANGE'
  | 'EXCESSIVE_DUPLICATES'
  | 'CHECKSUM_MISMATCH'
  | 'HOP_LIMIT_EXCEEDED'
  | 'ROUTING_CYCLE'
  | 'DUPLICATE_PACKET'
  | 'INVALID_PROVENANCE'
  | 'INVALID_REASONING_TRACE';

export interface SequenceKnowledgeSample {
  readonly text: string;
  readonly tokens: readonly string[];
  readonly tokenTags: readonly string[];
  readonly tokenProbs?: ReadonlyArray<readonly number[]>;
}

export interface KnowledgePacket {
  readonly packetId: string;
  readonly sourceExpertId: string;
  readonly targetExpertId: string;
  readonly modelVersion: string;
  readonly parentKnowledgeId: string | null;
  readonly provenanceChain: readonly ProvenanceEntry[];
  readonly knowledgeType:
    | 'pseudo_labels'
    | 'supervised_samples'
    | 'reasoning_trace'
    | 'sequence_pseudo_labels';
  readonly taskLabel: TaskId | string;
  readonly createdAt: string;
  readonly hopCount: number;
  readonly maxHops: number;
  readonly visitedExperts: readonly string[];
  readonly samples: readonly Sample[];
  readonly checksum: string;
  readonly reasoningTraces?: readonly ReasoningTrace[];
  readonly sequenceSamples?: readonly SequenceKnowledgeSample[];
}

export interface ValidationCheck {
  name: string;
  passed: boolean;
  detail: string;
  code?: RejectionCode | null;
}

export interface PacketValidationResult {
  valid: boolean;
  checks: ValidationCheck[];
  rejectionReason: string | null;
  rejectionCode?: RejectionCode | null;
}

export interface TransactionStats {
  committed: number;
  rolledBack: number;
  rejected: number;
  abortedExceptions: number;
}

export interface ModelSnapshot {
  weights: number[][][];
  biases: number[][];
  modelVersion: string;
  knownTasks: string[];
  createdAt: string;
}

export type TransferOutcome = 'ACCEPTED' | 'REJECTED_VALIDATION' | 'ROLLED_BACK';

export interface EpochMetric {
  epoch: number;
  trainLoss: number;
  newTaskMse?: number;
  oldTaskMse?: number;
}

export interface TransferReport {
  id: string;
  timestamp: string;
  packetId: string;
  parentKnowledgeId: string | null;
  sourceExpertId: string;
  targetExpertId: string;
  taskLabel: TaskId | string;
  hopCount: number;
  maxHops: number;
  provenanceChain: readonly ProvenanceEntry[];
  sampleCount: number;
  replaySampleCount: number;
  replayRatio: number;
  outcome: TransferOutcome;
  validation: PacketValidationResult;
  newTaskMseBefore: number;
  newTaskMseAfter: number;
  newTaskImprovementPct: number;
  oldTaskMseBefore: number | null;
  oldTaskMseAfter: number | null;
  oldTaskDriftRatio: number | null;
  rollbackReason: string | null;
  epochCurve: EpochMetric[];
  durationMs: number;
}

export interface ConnectionEdge {
  from: string;
  to: string;
  weight: number;
  active: boolean;
  avgUtility: number;
  prunedReason: string | null;
  transfersAttempted: number;
  transfersAccepted: number;
  transfersRolledBack: number;
  transfersRejected: number;
  lastUpdated: string;
}

export interface ExpertSummary {
  expertId: string;
  role: 'teacher' | 'student_relay' | 'student_leaf' | 'candidate_unreliable';
  modelVersion: string;
  architecture: string;
  parameterCount: number;
  primaryTask: string;
  oldTask: OldTaskId | null;
  replayBufferSize: number;
  newTaskHoldoutMse: number | null;
  oldTaskHoldoutMse: number | null;
  acceptedPackets: string[];
}

export interface DatasetDescriptor {
  id: string;
  name: string;
  role: string;
  taskLabel: string;
  formula: string;
  sampleCount: number;
  inputRange: string;
  seed: number;
  preview: Sample[];
}

export interface DatasetBundle {
  taskLabel: TaskId;
  seed: number;
  teacherTrain: Sample[];
  transferQueryAB: UnlabeledInput[];
  transferQueryBC: UnlabeledInput[];
  studentBWarmStart: Sample[];
  studentCWarmStart: Sample[];
  studentBOldTrain: Sample[];
  studentBOldHoldout: Sample[];
  studentCOldTrain: Sample[];
  studentCOldHoldout: Sample[];
  independentHoldout: Sample[];
  descriptors: DatasetDescriptor[];
}

export interface MnsConfig {
  taskLabel: TaskId;
  seed: number;
  teacherEpochs: number;
  studentTransferEpochs: number;
  replayEnabled: boolean;
  replayRatio: number;
  maxForgettingRatio: number;
  forgettingAbsTolerance: number;
  minImprovementRatio: number;
  maxHops: number;
  emaAlpha: number;
  pruneThreshold: number;
  lrDecay: 'cosine' | 'constant';
}

export interface CandidateRouteScore {
  sourceId: string;
  edgeWeight: number;
  avgUtility: number;
  score: number;
  active: boolean;
  prunedReason: string | null;
}

export interface DynamicRouteDecision {
  timestamp: string;
  targetExpertId: string;
  selectedSourceId: string;
  outcome: TransferOutcome;
  prunedEdges: string[];
  candidateScores: CandidateRouteScore[];
  summary: string;
}

export interface ExpertContribution {
  expertId: string;
  singleHoldoutMse: number;
  avgGatingWeight: number;
  dominantRegimes: number;
}

export interface RegimeBreakdown {
  regimeLabel: string;
  assignedExpertId: string;
  assignedWeight: number;
  composedMse: number;
  bestSingleMse: number;
  sampleCount: number;
}

export interface CompositionReport {
  timestamp: string;
  evaluationSamples: number;
  bestSingleExpertId: string;
  bestSingleMse: number;
  composedMse: number;
  collaborationGainPct: number;
  positiveGain: boolean;
  contributions: ExpertContribution[];
  regimeBreakdown: RegimeBreakdown[];
}

export type InferenceStrategy =
  | 'best_single'
  | 'fixed_weight'
  | 'soft_gating'
  | 'top1_gating'
  | 'top2_gating';

export interface ExpertOutputContract {
  contractId: string;
  taskLabel: TaskId;
  inputDim: number;
  outputDim: number;
  targetRange: [number, number];
  maxAbsOutput: number;
  scaleUnit: string;
}

export interface ContractValidationResult {
  valid: boolean;
  checkedExperts: string[];
  issues: string[];
}

export interface InferencePrediction {
  yPred: number;
  strategy: InferenceStrategy;
  selectedExperts: string[];
  weights: number[];
  expertCalls: number;
  clusterIndex: number | null;
}

export interface StrategyRegimeMetric {
  regimeLabel: string;
  mse: number;
  bestSingleMse: number;
  dominantExpertId: string;
  avgExpertCalls: number;
  sampleCount: number;
}

export interface StrategyEvaluation {
  strategy: InferenceStrategy;
  holdoutMse: number;
  rmse: number;
  mae: number;
  gainVsBestSinglePct: number;
  avgExpertCalls: number;
  totalExpertCalls: number;
  latencyMs: number;
  usPerSample: number;
  selectedTemperature: number | null;
  regimeMetrics: StrategyRegimeMetric[];
}

export interface JointInferenceReport {
  timestamp: string;
  taskLabel: TaskId;
  seed: number;
  benchmarkMode: string;
  contract: ExpertOutputContract;
  calibrationSamples: number;
  holdoutSamples: number;
  calibratedBestSingleExpertId: string;
  oracleBestSingleExpertId: string;
  oracleBestSingleMse: number;
  selectedSoftTemperature: number;
  selectedFixedTemperature: number;
  strategies: StrategyEvaluation[];
  expertIds: string[];
}

export interface VectorSample {
  x: number[];
  y: number;
}

export interface StepContract {
  stepId: string;
  description: string;
  inputKeys: string[];
  outputKey: string;
  valueRange: [number, number];
  combineWithKey?: string | null;
}

export interface ReasoningStep {
  stepIndex: number;
  stepId: string;
  description: string;
  inputKeys: string[];
  inputValues: number[];
  outputKey: string;
  rawOutput: number;
  finalValue: number;
  expertId: string;
  expertCalls: number;
  verified: boolean;
  backtracked: boolean;
  fallbackReason: string | null;
  latencyUs: number;
  failedCandidates: string[];
}

export interface ReasoningTrace {
  chainId: string;
  initialInputs: Record<string, number>;
  steps: ReasoningStep[];
  scratchpad: Record<string, number>;
  finalOutput: number;
  totalExpertCalls: number;
  backtrackCount: number;
  allStepsVerified: boolean;
  totalLatencyUs: number;
}

export interface CotMethodResult {
  method: string;
  holdoutMse: number;
  rmse: number;
  mae: number;
  gainVsDirectPct: number;
  avgExpertCalls: number;
  avgSteps: number;
  backtrackRatePct: number;
  latencyMs: number;
  usPerSample: number;
  parameterCount: number;
}

export interface CotAblationReport {
  timestamp: string;
  benchmarkName: string;
  seed: number;
  trainSamples: number;
  holdoutSamples: number;
  methods: CotMethodResult[];
  sampleTraces: ReasoningTrace[];
}

export interface CotDistillationMethodResult {
  method: string;
  knowledgeType: string;
  packetValid: boolean;
  outcome: TransferOutcome;
  holdoutMse: number;
  rmse: number;
  gainVsPseudoPct: number;
  oldTaskMseBefore: number | null;
  oldTaskMseAfter: number | null;
  oldTaskProtected: boolean;
  avgSteps: number;
  parameterCount: number;
  checksumPrefix: string;
}

export interface CotDistillationReport {
  timestamp: string;
  seed: number;
  querySamples: number;
  holdoutSamples: number;
  teacherChainMse: number;
  methods: CotDistillationMethodResult[];
  tamperedPacketRejected: boolean;
  tamperedRejectionReason: string | null;
}

export interface CotEdgeFeedbackReport {
  timestamp: string;
  seed: number;
  probeSamples: number;
  steadySamples: number;
  prunedEdges: string[];
  probeBacktrackRatePct: number;
  steadyBacktrackRatePct: number;
  probeAvgCalls: number;
  steadyAvgCalls: number;
  probeMse: number;
  steadyMse: number;
  finalEdges: ConnectionEdge[];
}

export interface TestCaseResult {
  id: string;
  name: string;
  category: string;
  passed: boolean;
  durationMs: number;
  expected: string;
  actual: string;
  detail: string;
}
