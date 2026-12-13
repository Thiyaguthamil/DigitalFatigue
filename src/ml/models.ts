import {
  ConfusionMatrixResult,
  DatasetAnalysisBundle,
  ErrorSampleRow,
  FactorContribution,
  FatigueTier3,
  FatigueTier5,
  FeatureImportanceItem,
  FeatureSpec,
  ModelBenchmarkResult,
  ParsedRecord,
  PipelineMode,
  PrCurveSeries,
  PredictionOutput,
  RocCurveSeries,
  StandardBounds,
  TIER3_COLORS,
  TIER3_DESCRIPTIONS,
  TIER3_LABELS,
  TIER5_COLORS,
  TIER5_DESCRIPTIONS,
  TIER5_LABELS,
  TrainedPipelineBundle,
} from '../types/fatigue';
import { computeFatigueIndex, minMaxScale } from './statistics';

function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state += 0x6d2b79f5;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function fitStandardScaler(X: number[][], numFeatures: number): StandardBounds[] {
  const n = Math.max(1, X.length);
  const bounds: StandardBounds[] = [];
  for (let j = 0; j < numFeatures; j++) {
    let sum = 0;
    for (let i = 0; i < n; i++) sum += X[i][j];
    const mean = sum / n;
    let sq = 0;
    for (let i = 0; i < n; i++) {
      const d = X[i][j] - mean;
      sq += d * d;
    }
    const std = Math.sqrt(sq / n);
    bounds.push({ mean, std: std > 1e-9 ? std : 1 });
  }
  return bounds;
}

function applyStandardScaler(X: number[][], bounds: StandardBounds[]): number[][] {
  return X.map((row) => row.map((v, j) => (v - bounds[j].mean) / bounds[j].std));
}

// ============================================================================
// CART Decision Tree & Random Forest Classifier
// ============================================================================

interface TreeNode {
  isLeaf: boolean;
  probs: number[];
  predictedClass: number;
  featureIdx?: number;
  threshold?: number;
  left?: TreeNode;
  right?: TreeNode;
}

function giniFromCounts(counts: number[], total: number): number {
  if (total === 0) return 0;
  let sumSq = 0;
  for (let c = 0; c < counts.length; c++) {
    const p = counts[c] / total;
    sumSq += p * p;
  }
  return 1 - sumSq;
}

function buildDecisionTree(
  X: number[][],
  y: number[],
  indices: number[],
  numClasses: number,
  numFeatures: number,
  maxDepth: number,
  minSamplesLeaf: number,
  maxFeaturesPerSplit: number,
  rng: () => number,
  featureGiniGain: number[],
  depth = 0
): TreeNode {
  const counts = new Array<number>(numClasses).fill(0);
  for (let i = 0; i < indices.length; i++) {
    counts[y[indices[i]]] += 1;
  }
  const n = indices.length;
  let bestClass = 0;
  for (let c = 1; c < numClasses; c++) {
    if (counts[c] > counts[bestClass]) bestClass = c;
  }
  const probs = counts.map((cnt) => (n > 0 ? cnt / n : 1 / numClasses));

  const parentGini = giniFromCounts(counts, n);
  if (depth >= maxDepth || n < minSamplesLeaf * 2 || parentGini <= 1e-7) {
    return { isLeaf: true, probs, predictedClass: bestClass };
  }

  // Feature subset selection
  const featureOrder: number[] = [];
  for (let f = 0; f < numFeatures; f++) featureOrder.push(f);
  if (maxFeaturesPerSplit < numFeatures) {
    for (let i = featureOrder.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = featureOrder[i];
      featureOrder[i] = featureOrder[j];
      featureOrder[j] = tmp;
    }
  }
  const candidateFeatures = featureOrder.slice(0, maxFeaturesPerSplit);

  let bestGain = 0;
  let bestFeat = -1;
  let bestThreshold = 0;

  for (let fi = 0; fi < candidateFeatures.length; fi++) {
    const feat = candidateFeatures[fi];
    const pairs = indices.map((idx) => ({ val: X[idx][feat], cls: y[idx] }));
    pairs.sort((a, b) => a.val - b.val);

    // Sample up to 20 candidate split points evenly across sorted values
    const leftCounts = new Array<number>(numClasses).fill(0);
    const rightCounts = [...counts];

    const maxSplits = 20;
    const step = Math.max(1, Math.floor(n / maxSplits));

    let ptr = 0;
    while (ptr < n - minSamplesLeaf) {
      const nextStep = Math.min(n - minSamplesLeaf, ptr + step);
      while (ptr < nextStep) {
        const cls = pairs[ptr].cls;
        leftCounts[cls] += 1;
        rightCounts[cls] -= 1;
        ptr++;
      }
      // Advance past equal values
      while (ptr < n - minSamplesLeaf && pairs[ptr].val === pairs[ptr - 1].val) {
        const cls = pairs[ptr].cls;
        leftCounts[cls] += 1;
        rightCounts[cls] -= 1;
        ptr++;
      }
      if (ptr < minSamplesLeaf || n - ptr < minSamplesLeaf) continue;

      const threshold = (pairs[ptr - 1].val + pairs[ptr].val) * 0.5;
      const gLeft = giniFromCounts(leftCounts, ptr);
      const gRight = giniFromCounts(rightCounts, n - ptr);
      const weightedGini = (ptr / n) * gLeft + ((n - ptr) / n) * gRight;
      const gain = parentGini - weightedGini;

      if (gain > bestGain) {
        bestGain = gain;
        bestFeat = feat;
        bestThreshold = threshold;
      }
    }
  }

  if (bestFeat === -1 || bestGain <= 1e-6) {
    return { isLeaf: true, probs, predictedClass: bestClass };
  }

  featureGiniGain[bestFeat] += bestGain * n;

  const leftIdx: number[] = [];
  const rightIdx: number[] = [];
  for (let i = 0; i < n; i++) {
    const idx = indices[i];
    if (X[idx][bestFeat] <= bestThreshold) {
      leftIdx.push(idx);
    } else {
      rightIdx.push(idx);
    }
  }

  if (leftIdx.length === 0 || rightIdx.length === 0) {
    return { isLeaf: true, probs, predictedClass: bestClass };
  }

  return {
    isLeaf: false,
    probs,
    predictedClass: bestClass,
    featureIdx: bestFeat,
    threshold: bestThreshold,
    left: buildDecisionTree(
      X,
      y,
      leftIdx,
      numClasses,
      numFeatures,
      maxDepth,
      minSamplesLeaf,
      maxFeaturesPerSplit,
      rng,
      featureGiniGain,
      depth + 1
    ),
    right: buildDecisionTree(
      X,
      y,
      rightIdx,
      numClasses,
      numFeatures,
      maxDepth,
      minSamplesLeaf,
      maxFeaturesPerSplit,
      rng,
      featureGiniGain,
      depth + 1
    ),
  };
}

function predictTreeProba(node: TreeNode, x: number[]): number[] {
  let curr = node;
  while (!curr.isLeaf && curr.featureIdx !== undefined && curr.threshold !== undefined) {
    curr = x[curr.featureIdx] <= curr.threshold ? curr.left! : curr.right!;
  }
  return curr.probs;
}

class RandomForestModel {
  private trees: TreeNode[] = [];
  public featureImportances: number[] = [];

  constructor(
    private numTrees: number,
    private maxDepth: number,
    private minSamplesLeaf: number,
    private numClasses: number,
    private numFeatures: number,
    private seed: number
  ) {}

  fit(X: number[][], y: number[]): void {
    const rng = createRng(this.seed);
    const n = X.length;
    const maxFeaturesPerSplit =
      this.numTrees === 1
        ? this.numFeatures
        : Math.max(2, Math.round(Math.sqrt(this.numFeatures)));
    const gains = new Array<number>(this.numFeatures).fill(0);

    this.trees = [];
    for (let t = 0; t < this.numTrees; t++) {
      const sampleIndices: number[] = [];
      if (this.numTrees === 1) {
        for (let i = 0; i < n; i++) sampleIndices.push(i);
      } else {
        for (let i = 0; i < n; i++) {
          sampleIndices.push(Math.floor(rng() * n));
        }
      }
      const tree = buildDecisionTree(
        X,
        y,
        sampleIndices,
        this.numClasses,
        this.numFeatures,
        this.maxDepth,
        this.minSamplesLeaf,
        maxFeaturesPerSplit,
        rng,
        gains
      );
      this.trees.push(tree);
    }

    const totalGain = gains.reduce((acc, g) => acc + g, 0);
    this.featureImportances =
      totalGain > 0
        ? gains.map((g) => g / totalGain)
        : new Array<number>(this.numFeatures).fill(1 / this.numFeatures);
  }

  predictProbaRow(x: number[]): number[] {
    const sum = new Array<number>(this.numClasses).fill(0);
    for (let t = 0; t < this.trees.length; t++) {
      const p = predictTreeProba(this.trees[t], x);
      for (let c = 0; c < this.numClasses; c++) sum[c] += p[c];
    }
    const denom = Math.max(1, this.trees.length);
    return sum.map((s) => s / denom);
  }

  predictProba(X: number[][]): number[][] {
    return X.map((row) => this.predictProbaRow(row));
  }
}

// ============================================================================
// Multinomial Logistic Regression (Softmax + L2)
// ============================================================================

class MultinomialLogisticRegression {
  private weights: number[][] = [];
  private biases: number[] = [];

  constructor(
    private numClasses: number,
    private numFeatures: number,
    private learningRate = 0.25,
    private l2 = 0.002,
    private epochs = 220
  ) {}

  fit(X: number[][], y: number[]): void {
    const n = X.length;
    this.weights = Array.from({ length: this.numClasses }, () =>
      new Array<number>(this.numFeatures).fill(0)
    );
    this.biases = new Array<number>(this.numClasses).fill(0);

    for (let epoch = 0; epoch < this.epochs; epoch++) {
      const gradW = Array.from({ length: this.numClasses }, () =>
        new Array<number>(this.numFeatures).fill(0)
      );
      const gradB = new Array<number>(this.numClasses).fill(0);

      for (let i = 0; i < n; i++) {
        const logits = new Array<number>(this.numClasses);
        let maxLogit = -Infinity;
        for (let c = 0; c < this.numClasses; c++) {
          let z = this.biases[c];
          const wc = this.weights[c];
          const xi = X[i];
          for (let j = 0; j < this.numFeatures; j++) {
            z += wc[j] * xi[j];
          }
          logits[c] = z;
          if (z > maxLogit) maxLogit = z;
        }
        let expSum = 0;
        const probs = new Array<number>(this.numClasses);
        for (let c = 0; c < this.numClasses; c++) {
          const e = Math.exp(logits[c] - maxLogit);
          probs[c] = e;
          expSum += e;
        }
        for (let c = 0; c < this.numClasses; c++) {
          const p = probs[c] / expSum;
          const err = p - (y[i] === c ? 1 : 0);
          gradB[c] += err;
          const xi = X[i];
          const gwc = gradW[c];
          for (let j = 0; j < this.numFeatures; j++) {
            gwc[j] += err * xi[j];
          }
        }
      }

      const invN = 1 / Math.max(1, n);
      for (let c = 0; c < this.numClasses; c++) {
        this.biases[c] -= this.learningRate * gradB[c] * invN;
        for (let j = 0; j < this.numFeatures; j++) {
          const grad = gradW[c][j] * invN + this.l2 * this.weights[c][j];
          this.weights[c][j] -= this.learningRate * grad;
        }
      }
    }
  }

  predictProba(X: number[][]): number[][] {
    return X.map((xi) => {
      const logits = new Array<number>(this.numClasses);
      let maxLogit = -Infinity;
      for (let c = 0; c < this.numClasses; c++) {
        let z = this.biases[c];
        const wc = this.weights[c];
        for (let j = 0; j < this.numFeatures; j++) z += wc[j] * xi[j];
        logits[c] = z;
        if (z > maxLogit) maxLogit = z;
      }
      let expSum = 0;
      const probs = new Array<number>(this.numClasses);
      for (let c = 0; c < this.numClasses; c++) {
        const e = Math.exp(logits[c] - maxLogit);
        probs[c] = e;
        expSum += e;
      }
      return probs.map((p) => p / expSum);
    });
  }
}

// ============================================================================
// RBF-Approximated SVM (Random Fourier Features + One-vs-Rest Hinge SGD)
// ============================================================================

class RbfApproxSvmClassifier {
  private rffWeights: number[][] = [];
  private rffOffsets: number[] = [];
  private svmWeights: number[][] = [];
  private svmBiases: number[] = [];
  private rffDim = 48;

  constructor(
    private numClasses: number,
    private numFeatures: number,
    private seed = 42
  ) {}

  private initRff(): void {
    const rng = createRng(this.seed);
    const gamma = 1 / Math.max(1, this.numFeatures);
    const scale = Math.sqrt(2 * gamma);

    this.rffWeights = Array.from({ length: this.rffDim }, () => {
      const row = new Array<number>(this.numFeatures);
      for (let j = 0; j < this.numFeatures; j++) {
        // Box-Muller normal sample
        const u1 = Math.max(1e-8, rng());
        const u2 = rng();
        const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
        row[j] = z * scale;
      }
      return row;
    });
    this.rffOffsets = Array.from({ length: this.rffDim }, () => rng() * 2 * Math.PI);
  }

  private transformRff(X: number[][]): number[][] {
    const norm = Math.sqrt(2 / this.rffDim);
    return X.map((xi) => {
      const z = new Array<number>(this.rffDim + this.numFeatures);
      // Include both linear scaled features and RBF Fourier features for strong stability
      for (let j = 0; j < this.numFeatures; j++) {
        z[j] = xi[j] * 0.5;
      }
      for (let d = 0; d < this.rffDim; d++) {
        let dot = this.rffOffsets[d];
        const wd = this.rffWeights[d];
        for (let j = 0; j < this.numFeatures; j++) dot += wd[j] * xi[j];
        z[this.numFeatures + d] = norm * Math.cos(dot);
      }
      return z;
    });
  }

  fit(X: number[][], y: number[]): void {
    this.initRff();
    const Z = this.transformRff(X);
    const dim = Z[0]?.length ?? this.numFeatures + this.rffDim;
    const n = Z.length;

    this.svmWeights = Array.from({ length: this.numClasses }, () => new Array<number>(dim).fill(0));
    this.svmBiases = new Array<number>(this.numClasses).fill(0);

    const lambda = 0.005;
    const epochs = 45;
    const rng = createRng(this.seed + 7);
    const order = Array.from({ length: n }, (_, i) => i);

    let stepCount = 0;
    for (let ep = 0; ep < epochs; ep++) {
      for (let i = n - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        const tmp = order[i];
        order[i] = order[j];
        order[j] = tmp;
      }
      for (let idx = 0; idx < n; idx++) {
        stepCount++;
        const lr = 0.15 / (1 + 0.001 * stepCount);
        const rowIdx = order[idx];
        const zi = Z[rowIdx];
        const trueClass = y[rowIdx];

        for (let c = 0; c < this.numClasses; c++) {
          const target = trueClass === c ? 1 : -1;
          const wc = this.svmWeights[c];
          let score = this.svmBiases[c];
          for (let j = 0; j < dim; j++) score += wc[j] * zi[j];

          if (target * score < 1) {
            for (let j = 0; j < dim; j++) {
              wc[j] = (1 - lr * lambda) * wc[j] + lr * target * zi[j];
            }
            this.svmBiases[c] += lr * target;
          } else {
            for (let j = 0; j < dim; j++) {
              wc[j] = (1 - lr * lambda) * wc[j];
            }
          }
        }
      }
    }
  }

  predictProba(X: number[][]): number[][] {
    const Z = this.transformRff(X);
    return Z.map((zi) => {
      const scores = new Array<number>(this.numClasses);
      let maxS = -Infinity;
      for (let c = 0; c < this.numClasses; c++) {
        let s = this.svmBiases[c];
        const wc = this.svmWeights[c];
        for (let j = 0; j < zi.length; j++) s += wc[j] * zi[j];
        scores[c] = s;
        if (s > maxS) maxS = s;
      }
      let sumE = 0;
      const probs = scores.map((s) => {
        const e = Math.exp(s - maxS);
        sumE += e;
        return e;
      });
      return probs.map((e) => e / sumE);
    });
  }
}

// ============================================================================
// Evaluation Metrics, ROC, and Precision-Recall Curves
// ============================================================================

function argmax(arr: number[]): number {
  let best = 0;
  for (let i = 1; i < arr.length; i++) {
    if (arr[i] > arr[best]) best = i;
  }
  return best;
}

function evaluatePredictions(
  yTrue: number[],
  yPred: number[],
  labels: string[]
): {
  accuracy: number;
  macroF1: number;
  macroPrecision: number;
  macroRecall: number;
  confusionMatrix: ConfusionMatrixResult;
} {
  const k = labels.length;
  const matrix = Array.from({ length: k }, () => new Array<number>(k).fill(0));
  let correct = 0;

  for (let i = 0; i < yTrue.length; i++) {
    const t = yTrue[i];
    const p = yPred[i];
    matrix[t][p] += 1;
    if (t === p) correct += 1;
  }

  let sumPrec = 0;
  let sumRec = 0;
  let sumF1 = 0;
  let activeClasses = 0;

  for (let c = 0; c < k; c++) {
    const tp = matrix[c][c];
    let fp = 0;
    let fn = 0;
    for (let r = 0; r < k; r++) {
      if (r !== c) {
        fp += matrix[r][c];
        fn += matrix[c][r];
      }
    }
    if (tp + fn === 0 && tp + fp === 0) continue;
    activeClasses++;
    const prec = tp + fp > 0 ? tp / (tp + fp) : 0;
    const rec = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;
    sumPrec += prec;
    sumRec += rec;
    sumF1 += f1;
  }

  const denom = Math.max(1, activeClasses);
  return {
    accuracy: yTrue.length > 0 ? correct / yTrue.length : 0,
    macroPrecision: sumPrec / denom,
    macroRecall: sumRec / denom,
    macroF1: sumF1 / denom,
    confusionMatrix: {
      labels,
      matrix,
      total: yTrue.length,
    },
  };
}

function computeRocAndPrCurves(
  yTrue: number[],
  probs: number[][],
  labels: string[],
  colors: Record<string, string>
): { rocCurves: RocCurveSeries[]; prCurves: PrCurveSeries[] } {
  const rocCurves: RocCurveSeries[] = [];
  const prCurves: PrCurveSeries[] = [];

  for (let c = 0; c < labels.length; c++) {
    const pairs = yTrue.map((labelIdx, i) => ({
      score: probs[i][c] ?? 0,
      isPos: labelIdx === c ? 1 : 0,
    }));
    pairs.sort((a, b) => b.score - a.score);

    const totalPos = pairs.reduce((acc, p) => acc + p.isPos, 0);
    const totalNeg = pairs.length - totalPos;

    if (totalPos === 0 || totalNeg === 0) {
      rocCurves.push({
        label: labels[c],
        auc: 0.5,
        color: colors[labels[c]] ?? '#2563EB',
        points: [
          { fpr: 0, tpr: 0 },
          { fpr: 1, tpr: 1 },
        ],
      });
      prCurves.push({
        label: labels[c],
        averagePrecision: 0,
        color: colors[labels[c]] ?? '#2563EB',
        points: [
          { recall: 0, precision: 1 },
          { recall: 1, precision: 0 },
        ],
      });
      continue;
    }

    const rocPts: { fpr: number; tpr: number }[] = [{ fpr: 0, tpr: 0 }];
    const prPts: { recall: number; precision: number }[] = [{ recall: 0, precision: 1 }];

    let tp = 0;
    let fp = 0;
    let ap = 0;
    let prevRecall = 0;

    for (let i = 0; i < pairs.length; i++) {
      if (pairs[i].isPos === 1) tp++;
      else fp++;

      // Emit at tie boundaries or end
      if (i === pairs.length - 1 || pairs[i].score !== pairs[i + 1].score) {
        const fpr = fp / totalNeg;
        const tpr = tp / totalPos;
        const precision = tp / (tp + fp);
        const recall = tpr;

        rocPts.push({ fpr, tpr });
        prPts.push({ recall, precision });
        ap += (recall - prevRecall) * precision;
        prevRecall = recall;
      }
    }

    let auc = 0;
    for (let i = 1; i < rocPts.length; i++) {
      const dx = rocPts[i].fpr - rocPts[i - 1].fpr;
      const avgY = (rocPts[i].tpr + rocPts[i - 1].tpr) * 0.5;
      auc += dx * avgY;
    }

    // Downsample points slightly for crisp SVG rendering while preserving endpoints
    const downsample = <T,>(arr: T[], maxPts = 45): T[] => {
      if (arr.length <= maxPts) return arr;
      const out: T[] = [arr[0]];
      const step = (arr.length - 2) / (maxPts - 2);
      for (let i = 1; i < maxPts - 1; i++) {
        out.push(arr[Math.round(i * step)]);
      }
      out.push(arr[arr.length - 1]);
      return out;
    };

    rocCurves.push({
      label: labels[c],
      auc,
      color: colors[labels[c]] ?? '#2563EB',
      points: downsample(rocPts),
    });

    prCurves.push({
      label: labels[c],
      averagePrecision: ap,
      color: colors[labels[c]] ?? '#2563EB',
      points: downsample(prPts),
    });
  }

  return { rocCurves, prCurves };
}

// ============================================================================
// Pipeline Runner (Supports model7 5-Tier & model6 3-Tier)
// ============================================================================

export function trainEvaluationPipeline(
  analysis: DatasetAnalysisBundle,
  mode: PipelineMode
): TrainedPipelineBundle {
  const { records, datasetId } = analysis;
  const specs: FeatureSpec[] =
    mode === 'model7_5tier' ? analysis.features9 : analysis.features12;
  const bounds = mode === 'model7_5tier' ? analysis.bounds9 : analysis.bounds12;
  const cutBounds = mode === 'model7_5tier' ? analysis.cutBounds5 : analysis.cutBounds3;

  const classes: string[] =
    mode === 'model7_5tier' ? [...TIER5_LABELS] : [...TIER3_LABELS];
  const colorMap: Record<string, string> =
    mode === 'model7_5tier' ? TIER5_COLORS : TIER3_COLORS;
  const descMap: Record<string, string> =
    mode === 'model7_5tier' ? TIER5_DESCRIPTIONS : TIER3_DESCRIPTIONS;

  const classToIndex = new Map<string, number>();
  classes.forEach((cls, idx) => classToIndex.set(cls, idx));

  const n = records.length;
  const indices = Array.from({ length: n }, (_, i) => i);
  const rng = createRng(42);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = indices[i];
    indices[i] = indices[j];
    indices[j] = tmp;
  }

  const splitAt = Math.floor(n * 0.8);
  const trainRecords: ParsedRecord[] = [];
  const testRecords: ParsedRecord[] = [];

  for (let i = 0; i < n; i++) {
    if (i < splitAt) trainRecords.push(records[indices[i]]);
    else testRecords.push(records[indices[i]]);
  }

  const extractX = (rows: ParsedRecord[]) =>
    rows.map((r) => specs.map((s) => r.features[s.key] ?? 0));
  const extractY = (rows: ParsedRecord[]) =>
    rows.map((r) => {
      const label = mode === 'model7_5tier' ? r.fatigueTier5 : r.fatigueTier3;
      return classToIndex.get(label) ?? 0;
    });

  const XTrain = extractX(trainRecords);
  const yTrain = extractY(trainRecords);
  const XTest = extractX(testRecords);
  const yTest = extractY(testRecords);

  const stdBounds = fitStandardScaler(XTrain, specs.length);
  const XTrainStd = applyStandardScaler(XTrain, stdBounds);
  const XTestStd = applyStandardScaler(XTest, stdBounds);

  // 1. Random Forest (Primary model in model7, benchmarked alongside others in model6)
  const tRf0 = performance.now();
  const rfModel = new RandomForestModel(
    mode === 'model7_5tier' ? 50 : 40,
    mode === 'model7_5tier' ? 8 : 7,
    3,
    classes.length,
    specs.length,
    42
  );
  rfModel.fit(XTrain, yTrain);
  const rfProbs = rfModel.predictProba(XTest);
  const rfPred = rfProbs.map(argmax);
  const rfEval = evaluatePredictions(yTest, rfPred, classes);
  const tRf1 = performance.now();

  // 2. Multinomial Logistic Regression
  const tLr0 = performance.now();
  const lrModel = new MultinomialLogisticRegression(classes.length, specs.length, 0.35, 0.001, 220);
  lrModel.fit(XTrainStd, yTrain);
  const lrProbs = lrModel.predictProba(XTestStd);
  const lrPred = lrProbs.map(argmax);
  const lrEval = evaluatePredictions(yTest, lrPred, classes);
  const tLr1 = performance.now();

  // 3. Single Decision Tree
  const tDt0 = performance.now();
  const dtModel = new RandomForestModel(1, 5, 4, classes.length, specs.length, 42);
  dtModel.fit(XTrain, yTrain);
  const dtProbs = dtModel.predictProba(XTest);
  const dtPred = dtProbs.map(argmax);
  const dtEval = evaluatePredictions(yTest, dtPred, classes);
  const tDt1 = performance.now();

  // 4. RBF-Approximated SVM
  const tSvm0 = performance.now();
  const svmModel = new RbfApproxSvmClassifier(classes.length, specs.length, 42);
  svmModel.fit(XTrainStd, yTrain);
  const svmProbs = svmModel.predictProba(XTestStd);
  const svmPred = svmProbs.map(argmax);
  const svmEval = evaluatePredictions(yTest, svmPred, classes);
  const tSvm1 = performance.now();

  const benchmarks: ModelBenchmarkResult[] = [
    {
      modelName: 'Random Forest',
      algorithmKey: 'random_forest',
      accuracy: rfEval.accuracy,
      macroF1: rfEval.macroF1,
      macroPrecision: rfEval.macroPrecision,
      macroRecall: rfEval.macroRecall,
      trainTimeMs: Math.max(1, Math.round(tRf1 - tRf0)),
      confusionMatrix: rfEval.confusionMatrix,
      notes:
        mode === 'model7_5tier'
          ? '50 bootstrap CART trees (max depth 8, sqrt feature sampling)'
          : '40 bootstrap CART trees (max depth 7, sqrt feature sampling)',
    },
    {
      modelName: 'Logistic Regression',
      algorithmKey: 'logistic_regression',
      accuracy: lrEval.accuracy,
      macroF1: lrEval.macroF1,
      macroPrecision: lrEval.macroPrecision,
      macroRecall: lrEval.macroRecall,
      trainTimeMs: Math.max(1, Math.round(tLr1 - tLr0)),
      confusionMatrix: lrEval.confusionMatrix,
      notes: 'Multinomial softmax regression on StandardScaled features',
    },
    {
      modelName: 'SVM (RBF Kernel)',
      algorithmKey: 'svm',
      accuracy: svmEval.accuracy,
      macroF1: svmEval.macroF1,
      macroPrecision: svmEval.macroPrecision,
      macroRecall: svmEval.macroRecall,
      trainTimeMs: Math.max(1, Math.round(tSvm1 - tSvm0)),
      confusionMatrix: svmEval.confusionMatrix,
      notes: 'Random Fourier RBF kernel approximation with hinge-loss optimization',
    },
    {
      modelName: 'Decision Tree',
      algorithmKey: 'decision_tree',
      accuracy: dtEval.accuracy,
      macroF1: dtEval.macroF1,
      macroPrecision: dtEval.macroPrecision,
      macroRecall: dtEval.macroRecall,
      trainTimeMs: Math.max(1, Math.round(tDt1 - tDt0)),
      confusionMatrix: dtEval.confusionMatrix,
      notes: 'Single CART tree (max depth 5, Gini impurity)',
    },
  ];

  const featureImportances: FeatureImportanceItem[] = specs
    .map((spec, idx) => ({
      key: spec.key,
      label: spec.label,
      importance: rfModel.featureImportances[idx] ?? 0,
    }))
    .sort((a, b) => b.importance - a.importance);

  const { rocCurves, prCurves } = computeRocAndPrCurves(yTest, rfProbs, classes, colorMap);

  const errorSamples: ErrorSampleRow[] = testRecords.slice(0, 120).map((rec, i) => {
    const actual = classes[yTest[i]];
    const predIdx = rfPred[i];
    const predicted = classes[predIdx];
    const confidence = rfProbs[i][predIdx] ?? 0;

    return {
      recordId: rec.id,
      subjectName: rec.name,
      actual,
      predicted,
      actualDescription: descMap[actual] ?? actual,
      predictedDescription: descMap[predicted] ?? predicted,
      confidence,
      isMatch: actual === predicted,
      fatigueIndex: mode === 'model7_5tier' ? rec.fatigueIndex5 : rec.fatigueIndex3,
      dailyUsage:
        datasetId === 'data2'
          ? rec.features['daily_usage_hours']
          : rec.features['device_hours_per_day'],
      sleepHours: rec.features['sleep_hours'],
      anxiety:
        datasetId === 'data2' ? rec.features['anxiety_level'] : rec.features['anxiety_score'],
    };
  });

  const predictSingle = (input: Record<string, number>): PredictionOutput => {
    const xVec = specs.map((s) => input[s.key] ?? s.defaultValue);
    const probs = rfModel.predictProbaRow(xVec);
    const predIdx = argmax(probs);
    const predictedTier = classes[predIdx] as FatigueTier5 | FatigueTier3;
    const fatigueIndex = computeFatigueIndex(input, specs, bounds);
    const span = Math.max(1e-6, cutBounds.max - cutBounds.min);
    const normalizedRiskPct = Math.min(
      100,
      Math.max(0, ((fatigueIndex - cutBounds.min) / span) * 100)
    );

    const contributions: FactorContribution[] = specs.map((spec) => {
      const rawValue = input[spec.key] ?? spec.defaultValue;
      const scaled = Math.min(1.2, Math.max(-0.2, minMaxScale(rawValue, bounds[spec.key])));
      return {
        key: spec.key,
        label: spec.label,
        rawValue,
        unit: spec.unit,
        scaledContribution: spec.direction === 'strain' ? scaled : -scaled,
        direction: spec.direction,
      };
    });

    return {
      predictedTier,
      description: descMap[predictedTier] ?? predictedTier,
      fatigueIndex,
      normalizedRiskPct,
      probabilities: classes.map((cls, cIdx) => ({
        tier: cls,
        probability: probs[cIdx] ?? 0,
        color: colorMap[cls] ?? '#2563EB',
      })),
      contributions: contributions.sort(
        (a, b) => Math.abs(b.scaledContribution) - Math.abs(a.scaledContribution)
      ),
    };
  };

  return {
    datasetId,
    mode,
    trainCount: trainRecords.length,
    testCount: testRecords.length,
    classes,
    primaryAccuracy: rfEval.accuracy,
    primaryMacroF1: rfEval.macroF1,
    benchmarks,
    featureImportances,
    confusionMatrix: rfEval.confusionMatrix,
    rocCurves,
    prCurves,
    errorSamples,
    predictSingle,
  };
}
