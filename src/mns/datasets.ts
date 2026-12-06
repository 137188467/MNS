import { createSeededRng } from './mlp';
import {
  DatasetBundle,
  DatasetDescriptor,
  KnowledgePacket,
  OldTaskId,
  Sample,
  TaskId,
  UnlabeledInput,
} from './types';
import { computePacketChecksum, freezeKnowledgePacket } from './crypto';

export const TASK_METADATA: Record<
  TaskId,
  { label: string; formula: string; targetRange: [number, number] }
> = {
  multiply: {
    label: '双线性乘法任务',
    formula: 'f(x1, x2) = x1 * x2',
    targetRange: [-1.1, 1.1],
  },
  quadratic_mix: {
    label: '二次混合函数',
    formula: 'f(x1, x2) = 0.7 * x1^2 - 0.5 * x2^2 + 0.3 * x1 * x2',
    targetRange: [-1.2, 1.2],
  },
  sin_cos_wave: {
    label: '正余弦调和曲面',
    formula: 'f(x1, x2) = 0.6 * sin(pi * x1) * cos(0.5 * pi * x2)',
    targetRange: [-0.8, 0.8],
  },
};

export const OLD_TASK_METADATA: Record<
  OldTaskId,
  { label: string; formula: string; domain: string }
> = {
  linear_affine: {
    label: '学生 B 历史仿射任务',
    formula: 'gB(x1, x2) = 0.5 * x1 - 0.4 * x2 + 0.2',
    domain: 'x1 ∈ [-2.0, -1.1], x2 ∈ [-1.0, 1.0]',
  },
  radial_norm: {
    label: '学生 C 历史二次任务',
    formula: 'gC(x1, x2) = 0.35 * x1^2 - 0.45 * x2 - 0.3',
    domain: 'x1 ∈ [1.1, 2.0], x2 ∈ [-1.0, 1.0]',
  },
};

export function evaluateTargetTask(taskLabel: TaskId, x: [number, number]): number {
  const [x1, x2] = x;
  switch (taskLabel) {
    case 'multiply':
      return x1 * x2;
    case 'quadratic_mix':
      return 0.7 * x1 * x1 - 0.5 * x2 * x2 + 0.3 * x1 * x2;
    case 'sin_cos_wave':
      return 0.6 * Math.sin(Math.PI * x1) * Math.cos(0.5 * Math.PI * x2);
  }
}

export function evaluateOldTask(oldTask: OldTaskId, x: [number, number]): number {
  const [x1, x2] = x;
  if (oldTask === 'linear_affine') {
    return 0.5 * x1 - 0.4 * x2 + 0.2;
  }
  return 0.35 * x1 * x1 - 0.45 * x2 - 0.3;
}

function sampleRange(rng: () => number, min: number, max: number): number {
  return min + rng() * (max - min);
}

function generateTaskSamples(
  taskLabel: TaskId,
  count: number,
  seed: number,
  range: [number, number] = [-1.0, 1.0]
): Sample[] {
  const rng = createSeededRng(seed);
  const samples: Sample[] = [];
  for (let i = 0; i < count; i++) {
    const x: [number, number] = [
      sampleRange(rng, range[0], range[1]),
      sampleRange(rng, range[0], range[1]),
    ];
    samples.push({ x, y: evaluateTargetTask(taskLabel, x) });
  }
  return samples;
}

function generateUnlabeledInputs(
  count: number,
  seed: number,
  range: [number, number] = [-1.0, 1.0]
): UnlabeledInput[] {
  const rng = createSeededRng(seed);
  const inputs: UnlabeledInput[] = [];
  for (let i = 0; i < count; i++) {
    inputs.push({
      x: [sampleRange(rng, range[0], range[1]), sampleRange(rng, range[0], range[1])],
    });
  }
  return inputs;
}

function generateOldTaskSamples(
  oldTask: OldTaskId,
  count: number,
  seed: number
): Sample[] {
  const rng = createSeededRng(seed);
  const x1Range: [number, number] = oldTask === 'linear_affine' ? [-2.0, -1.1] : [1.1, 2.0];
  const samples: Sample[] = [];
  for (let i = 0; i < count; i++) {
    const x: [number, number] = [sampleRange(rng, x1Range[0], x1Range[1]), sampleRange(rng, -1.0, 1.0)];
    samples.push({ x, y: evaluateOldTask(oldTask, x) });
  }
  return samples;
}

export function buildDatasetBundle(taskLabel: TaskId = 'multiply', baseSeed = 202603): DatasetBundle {
  const teacherTrain = generateTaskSamples(taskLabel, 1600, baseSeed + 1);
  const transferQueryAB = generateUnlabeledInputs(1200, baseSeed + 2);
  const transferQueryBC = generateUnlabeledInputs(1200, baseSeed + 3);
  const studentBWarmStart = generateTaskSamples(taskLabel, 24, baseSeed + 4);
  const studentCWarmStart = generateTaskSamples(taskLabel, 20, baseSeed + 5);
  const studentBOldTrain = generateOldTaskSamples('linear_affine', 600, baseSeed + 6);
  const studentBOldHoldout = generateOldTaskSamples('linear_affine', 500, baseSeed + 7);
  const studentCOldTrain = generateOldTaskSamples('radial_norm', 600, baseSeed + 8);
  const studentCOldHoldout = generateOldTaskSamples('radial_norm', 500, baseSeed + 9);
  const independentHoldout = generateTaskSamples(taskLabel, 1500, baseSeed + 10);

  const taskMeta = TASK_METADATA[taskLabel];

  const descriptors: DatasetDescriptor[] = [
    {
      id: 'teacher_train',
      name: '教师 A 有监督训练集',
      role: '用于从零训练教师专家 network_A',
      taskLabel,
      formula: taskMeta.formula,
      sampleCount: teacherTrain.length,
      inputRange: 'x1, x2 ∈ [-1.0, 1.0]',
      seed: baseSeed + 1,
      preview: teacherTrain.slice(0, 5),
    },
    {
      id: 'query_ab',
      name: '知识迁移查询集 (A → B)',
      role: '教师 A 对无标签输入生成伪标签并封装为知识包 P1',
      taskLabel,
      formula: '由 network_A 推理生成伪标签',
      sampleCount: transferQueryAB.length,
      inputRange: 'x1, x2 ∈ [-1.0, 1.0]',
      seed: baseSeed + 2,
      preview: transferQueryAB.slice(0, 5).map((u) => ({
        x: u.x,
        y: evaluateTargetTask(taskLabel, u.x),
      })),
    },
    {
      id: 'query_bc',
      name: '多跳传播查询集 (B → C)',
      role: '学生 B 独立验证后重新采样并封装为知识包 P2',
      taskLabel,
      formula: '由已验证的 network_B 推理生成伪标签',
      sampleCount: transferQueryBC.length,
      inputRange: 'x1, x2 ∈ [-1.0, 1.0]',
      seed: baseSeed + 3,
      preview: transferQueryBC.slice(0, 5).map((u) => ({
        x: u.x,
        y: evaluateTargetTask(taskLabel, u.x),
      })),
    },
    {
      id: 'student_b_warm',
      name: '学生 B 本地少量冷启动样本',
      role: '少量本地样本，使学生 B 初始基线处于较弱状态',
      taskLabel,
      formula: taskMeta.formula,
      sampleCount: studentBWarmStart.length,
      inputRange: 'x1, x2 ∈ [-1.0, 1.0]',
      seed: baseSeed + 4,
      preview: studentBWarmStart.slice(0, 5),
    },
    {
      id: 'student_b_old',
      name: '学生 B 旧任务与 Replay 记忆集',
      role: '用于 Replay 混合训练与旧任务遗忘率审计',
      taskLabel: 'linear_affine',
      formula: OLD_TASK_METADATA.linear_affine.formula,
      sampleCount: studentBOldTrain.length,
      inputRange: OLD_TASK_METADATA.linear_affine.domain,
      seed: baseSeed + 6,
      preview: studentBOldTrain.slice(0, 5),
    },
    {
      id: 'student_c_old',
      name: '学生 C 旧任务与 Replay 记忆集',
      role: '用于 Replay 混合训练与旧任务遗忘率审计',
      taskLabel: 'radial_norm',
      formula: OLD_TASK_METADATA.radial_norm.formula,
      sampleCount: studentCOldTrain.length,
      inputRange: OLD_TASK_METADATA.radial_norm.domain,
      seed: baseSeed + 8,
      preview: studentCOldTrain.slice(0, 5),
    },
    {
      id: 'independent_holdout',
      name: '独立留出测试集',
      role: '完全不参与训练和查询的独立泛化评估基准',
      taskLabel,
      formula: taskMeta.formula,
      sampleCount: independentHoldout.length,
      inputRange: 'x1, x2 ∈ [-1.0, 1.0]',
      seed: baseSeed + 10,
      preview: independentHoldout.slice(0, 5),
    },
  ];

  return {
    taskLabel,
    seed: baseSeed,
    teacherTrain,
    transferQueryAB,
    transferQueryBC,
    studentBWarmStart,
    studentCWarmStart,
    studentBOldTrain,
    studentBOldHoldout,
    studentCOldTrain,
    studentCOldHoldout,
    independentHoldout,
    descriptors,
  };
}

/**
 * Generates an adversarial poisoned KnowledgePacket (inverted/corrupted labels)
 * that passes syntactic validation but degrades holdout performance to test MNS 0.3 rollback.
 */
export function buildPoisonedPacket(
  sourceExpertId: string,
  targetExpertId: string,
  taskLabel: TaskId,
  inputs: UnlabeledInput[],
  maxHops = 3
): KnowledgePacket {
  const createdAt = new Date().toISOString();
  const packetId = `pkt_poison_${Date.now().toString(36)}`;
  const samples: Sample[] = inputs.slice(0, 800).map((item, idx) => ({
    x: item.x,
    // Inverted sign + oscillating bias designed to poison the student model
    y: -evaluateTargetTask(taskLabel, item.x) + (idx % 2 === 0 ? 0.45 : -0.45),
  }));

  const payloadWithoutChecksum = {
    packetId,
    sourceExpertId,
    targetExpertId,
    modelVersion: 'v0.9.9-corrupt',
    parentKnowledgeId: null,
    knowledgeType: 'pseudo_labels' as const,
    taskLabel,
    createdAt,
    hopCount: 1,
    maxHops,
    visitedExperts: [sourceExpertId],
    samples,
  };

  const checksum = computePacketChecksum(payloadWithoutChecksum);

  return freezeKnowledgePacket({
    ...payloadWithoutChecksum,
    checksum,
    provenanceChain: [
      {
        expertId: sourceExpertId,
        packetId,
        modelVersion: 'v0.9.9-corrupt',
        hop: 1,
        taskLabel,
        createdAt,
        checksum,
      },
    ],
  });
}

export interface CompositeBenchmark {
  calibration: Sample[];
  holdout: Sample[];
  regimes: Array<{ label: string; samples: Sample[] }>;
}

/**
 * Generates disjoint calibration and holdout sets spanning 3 specialist domains:
 * 1) Shared Target Task: x1, x2 in [-1.0, 1.0]
 * 2) Student B Legacy Affine: x1 in [-2.0, -1.1], x2 in [-1.0, 1.0]
 * 3) Student C Legacy Quadratic: x1 in [1.1, 2.0], x2 in [-1.0, 1.0]
 */
export function buildCompositeBenchmark(taskLabel: TaskId = 'multiply', baseSeed = 202603): CompositeBenchmark {
  const calShared = generateTaskSamples(taskLabel, 60, baseSeed + 501);
  const calBOld = generateOldTaskSamples('linear_affine', 60, baseSeed + 502);
  const calCOld = generateOldTaskSamples('radial_norm', 60, baseSeed + 503);

  const holdShared = generateTaskSamples(taskLabel, 300, baseSeed + 601);
  const holdBOld = generateOldTaskSamples('linear_affine', 300, baseSeed + 602);
  const holdCOld = generateOldTaskSamples('radial_norm', 300, baseSeed + 603);

  return {
    calibration: [...calShared, ...calBOld, ...calCOld],
    holdout: [...holdShared, ...holdBOld, ...holdCOld],
    regimes: [
      { label: `主任务域 (${taskLabel})`, samples: holdShared },
      { label: '左区仿射域 (linear_affine)', samples: holdBOld },
      { label: '右区二次域 (radial_norm)', samples: holdCOld },
    ],
  };
}

function generateBoundaryBlendSamples(
  taskLabel: TaskId,
  count: number,
  seed: number
): Sample[] {
  const rng = createSeededRng(seed);
  const samples: Sample[] = [];
  for (let i = 0; i < count; i++) {
    const x2 = -1 + rng() * 2;
    let x1: number;
    let y: number;
    if (i % 2 === 0) {
      x1 = -1.15 + rng() * 0.3;
      const alpha = (x1 - -1.15) / 0.3;
      y =
        (1 - alpha) * evaluateOldTask('linear_affine', [x1, x2]) +
        alpha * evaluateTargetTask(taskLabel, [x1, x2]);
    } else {
      x1 = 0.85 + rng() * 0.3;
      const alpha = (x1 - 0.85) / 0.3;
      y =
        (1 - alpha) * evaluateTargetTask(taskLabel, [x1, x2]) +
        alpha * evaluateOldTask('radial_norm', [x1, x2]);
    }
    samples.push({ x: [x1, x2], y });
  }
  return samples;
}

export function buildOverlappingCompositeBenchmark(
  taskLabel: TaskId = 'multiply',
  baseSeed = 202603
): CompositeBenchmark {
  const calShared = generateTaskSamples(taskLabel, 60, baseSeed + 801, [-0.85, 0.85]);
  const calBOld = generateOldTaskSamples('linear_affine', 60, baseSeed + 802);
  const calCOld = generateOldTaskSamples('radial_norm', 60, baseSeed + 803);
  const calBlend = generateBoundaryBlendSamples(taskLabel, 60, baseSeed + 804);

  const holdShared = generateTaskSamples(taskLabel, 250, baseSeed + 901, [-0.85, 0.85]);
  const holdBOld = generateOldTaskSamples('linear_affine', 250, baseSeed + 902);
  const holdCOld = generateOldTaskSamples('radial_norm', 250, baseSeed + 903);
  const holdBlend = generateBoundaryBlendSamples(taskLabel, 250, baseSeed + 904);

  return {
    calibration: [...calShared, ...calBOld, ...calCOld, ...calBlend],
    holdout: [...holdShared, ...holdBOld, ...holdCOld, ...holdBlend],
    regimes: [
      { label: `主任务核心域 (${taskLabel})`, samples: holdShared },
      { label: '左区仿射域 (linear_affine)', samples: holdBOld },
      { label: '右区二次域 (radial_norm)', samples: holdCOld },
      { label: '边界过渡混合域 (boundary_blend)', samples: holdBlend },
    ],
  };
}

/**
 * Generates noisy/inverted training data for candidate expert network_D
 * so dynamic routing can detect unreliable teachers and prune low-utility links.
 */
export function buildNoisyCandidateSamples(taskLabel: TaskId = 'multiply', baseSeed = 202603): Sample[] {
  const rng = createSeededRng(baseSeed + 701);
  const samples: Sample[] = [];
  for (let i = 0; i < 400; i++) {
    const x: [number, number] = [-1 + rng() * 2, -1 + rng() * 2];
    const noisyY = -0.8 * evaluateTargetTask(taskLabel, x) + (rng() - 0.5) * 0.9;
    samples.push({ x, y: noisyY });
  }
  return samples;
}

