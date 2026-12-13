import {
  BoxPlotStats,
  CorrelationMatrixData,
  DatasetAnalysisBundle,
  DatasetId,
  FatigueTier3,
  FatigueTier5,
  FeatureSpec,
  GroupBreakdownItem,
  MinMaxBounds,
  ParsedRecord,
  TIER3_COLORS,
  TIER3_DESCRIPTIONS,
  TIER3_LABELS,
  TIER5_COLORS,
  TIER5_DESCRIPTIONS,
  TIER5_LABELS,
  TierCount,
} from '../types/fatigue';
import { getFeatureSpecs, RawCsvDataset } from './csvParser';

export function computeMinMaxBounds(
  records: { features: Record<string, number> }[],
  specs: FeatureSpec[]
): Record<string, MinMaxBounds> {
  const bounds: Record<string, MinMaxBounds> = {};
  for (const spec of specs) {
    let min = Infinity;
    let max = -Infinity;
    for (const r of records) {
      const val = r.features[spec.key];
      if (val < min) min = val;
      if (val > max) max = val;
    }
    bounds[spec.key] = {
      min: Number.isFinite(min) ? min : 0,
      max: Number.isFinite(max) ? max : 1,
    };
  }
  return bounds;
}

export function minMaxScale(value: number, bound: MinMaxBounds): number {
  const span = bound.max - bound.min;
  if (span <= 1e-12) return 0;
  return (value - bound.min) / span;
}

export function computeFatigueIndex(
  features: Record<string, number>,
  specs: FeatureSpec[],
  bounds: Record<string, MinMaxBounds>
): number {
  let score = 0;
  for (const spec of specs) {
    const scaled = minMaxScale(features[spec.key] ?? 0, bounds[spec.key]);
    score += spec.direction === 'strain' ? scaled : -scaled;
  }
  return score;
}

export function assignFixedCutBin<T extends string>(
  value: number,
  minVal: number,
  maxVal: number,
  labels: T[]
): T {
  const bins = labels.length;
  const span = maxVal - minVal;
  if (span <= 1e-12) return labels[0];
  // Matches pandas.cut(x, bins=N): lower bound slightly extended by 0.1%
  const normalized = (value - minVal) / span;
  const idx = Math.min(bins - 1, Math.max(0, Math.floor(normalized * bins)));
  return labels[idx];
}

export function computeBoxPlotStats(values: number[]): BoxPlotStats {
  if (values.length === 0) {
    return {
      min: 0,
      whiskerLow: 0,
      q1: 0,
      median: 0,
      q3: 0,
      whiskerHigh: 0,
      max: 0,
      mean: 0,
      iqr: 0,
      outliers: [],
      count: 0,
    };
  }
  const sorted = [...values].sort((a, b) => a - b);
  const n = sorted.length;
  const quantile = (p: number) => {
    const pos = (n - 1) * p;
    const base = Math.floor(pos);
    const rest = pos - base;
    if (sorted[base + 1] !== undefined) {
      return sorted[base] + rest * (sorted[base + 1] - sorted[base]);
    }
    return sorted[base];
  };

  const q1 = quantile(0.25);
  const median = quantile(0.5);
  const q3 = quantile(0.75);
  const iqr = q3 - q1;
  const lowerFence = q1 - 1.5 * iqr;
  const upperFence = q3 + 1.5 * iqr;

  let whiskerLow = sorted[n - 1];
  let whiskerHigh = sorted[0];
  const outliers: number[] = [];

  for (const v of sorted) {
    if (v < lowerFence || v > upperFence) {
      outliers.push(v);
    } else {
      if (v < whiskerLow) whiskerLow = v;
      if (v > whiskerHigh) whiskerHigh = v;
    }
  }

  let sum = 0;
  for (const v of sorted) sum += v;

  return {
    min: sorted[0],
    whiskerLow,
    q1,
    median,
    q3,
    whiskerHigh,
    max: sorted[n - 1],
    mean: sum / n,
    iqr,
    outliers,
    count: n,
  };
}

export function computeCorrelationMatrix(
  records: ParsedRecord[],
  specs: FeatureSpec[]
): CorrelationMatrixData {
  const n = records.length;
  const m = specs.length;
  const means = new Array<number>(m).fill(0);

  for (let i = 0; i < n; i++) {
    for (let j = 0; j < m; j++) {
      means[j] += records[i].features[specs[j].key] ?? 0;
    }
  }
  for (let j = 0; j < m; j++) {
    means[j] /= Math.max(1, n);
  }

  const stds = new Array<number>(m).fill(0);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < m; j++) {
      const d = (records[i].features[specs[j].key] ?? 0) - means[j];
      stds[j] += d * d;
    }
  }
  for (let j = 0; j < m; j++) {
    stds[j] = Math.sqrt(stds[j]);
  }

  const matrix: number[][] = Array.from({ length: m }, () => new Array<number>(m).fill(0));
  for (let a = 0; a < m; a++) {
    matrix[a][a] = 1;
    for (let b = a + 1; b < m; b++) {
      let cov = 0;
      const keyA = specs[a].key;
      const keyB = specs[b].key;
      for (let i = 0; i < n; i++) {
        const da = (records[i].features[keyA] ?? 0) - means[a];
        const db = (records[i].features[keyB] ?? 0) - means[b];
        cov += da * db;
      }
      const denom = stds[a] * stds[b];
      const r = denom > 1e-12 ? cov / denom : 0;
      matrix[a][b] = r;
      matrix[b][a] = r;
    }
  }

  return {
    featureKeys: specs.map((s) => s.key),
    featureLabels: specs.map((s) => s.shortLabel),
    matrix,
  };
}

function buildGroupBreakdown(
  records: ParsedRecord[],
  accessor: (r: ParsedRecord) => string
): GroupBreakdownItem[] {
  const groups = new Map<
    string,
    { count: number; fatigueSum: number; highRiskCount: number }
  >();

  for (const r of records) {
    const key = accessor(r) || 'Unknown';
    const entry = groups.get(key) ?? { count: 0, fatigueSum: 0, highRiskCount: 0 };
    entry.count += 1;
    entry.fatigueSum += r.fatigueIndex5;
    if (r.fatigueTier5 === 'High' || r.fatigueTier5 === 'Very High') {
      entry.highRiskCount += 1;
    }
    groups.set(key, entry);
  }

  return Array.from(groups.entries())
    .map(([label, stats]) => ({
      label,
      count: stats.count,
      avgFatigueIndex: stats.fatigueSum / stats.count,
      highRiskPct: (stats.highRiskCount / stats.count) * 100,
    }))
    .sort((a, b) => b.count - a.count)
    .slice(0, 8);
}

export function analyzeRawDataset(raw: RawCsvDataset): DatasetAnalysisBundle {
  const { datasetId, rows } = raw;
  const { features9, features12 } = getFeatureSpecs(datasetId);

  const intermediate: {
    id: number;
    name: string;
    age: number;
    gender: string;
    groupLabel: string;
    categoryLabel: string;
    regionLabel: string;
    features: Record<string, number>;
    totalSpentMinutes: number;
    rawObj: Record<string, string | number>;
  }[] = [];

  for (let i = 0; i < rows.length; i++) {
    const row = rows[i];
    const featureVals: Record<string, number> = {};
    let valid = true;

    for (const spec of features12) {
      const num = Number(row[spec.key]);
      if (!Number.isFinite(num)) {
        valid = false;
        break;
      }
      featureVals[spec.key] = num;
    }
    if (!valid) continue;

    const id = Number(row['id']) || i + 1;
    const age = Number(row['age']) || 0;
    const name = datasetId === 'data2' ? row['name'] || `Subject #${id}` : `Participant #${id}`;
    const gender = row['gender'] || 'Unknown';
    const groupLabel = datasetId === 'data2' ? row['school_grade'] || 'Unknown' : row['daily_role'] || 'Unknown';
    const categoryLabel =
      datasetId === 'data2' ? row['phone_usage_purpose'] || 'General' : row['device_type'] || 'Device';
    const regionLabel = datasetId === 'data2' ? row['location'] || 'Unknown' : row['region'] || 'Unknown';

    const totalSpentMinutes =
      datasetId === 'data2'
        ? (featureVals['daily_usage_hours'] +
            featureVals['screen_time_before_bed'] +
            featureVals['time_on_social_media']) *
          60
        : featureVals['device_hours_per_day'] * 60 + featureVals['social_media_mins'];

    intermediate.push({
      id,
      name,
      age,
      gender,
      groupLabel,
      categoryLabel,
      regionLabel,
      features: featureVals,
      totalSpentMinutes,
      rawObj: row,
    });
  }

  const bounds9 = computeMinMaxBounds(intermediate, features9);
  const bounds12 = computeMinMaxBounds(intermediate, features12);

  const idx5Arr: number[] = [];
  const idx3Arr: number[] = [];

  let min5 = Infinity;
  let max5 = -Infinity;
  let min3 = Infinity;
  let max3 = -Infinity;

  for (const item of intermediate) {
    const f5 = computeFatigueIndex(item.features, features9, bounds9);
    const f3 = computeFatigueIndex(item.features, features12, bounds12);
    idx5Arr.push(f5);
    idx3Arr.push(f3);
    if (f5 < min5) min5 = f5;
    if (f5 > max5) max5 = f5;
    if (f3 < min3) min3 = f3;
    if (f3 > max3) max3 = f3;
  }

  const records: ParsedRecord[] = intermediate.map((item, idx) => {
    const fatigueIndex5 = idx5Arr[idx];
    const fatigueIndex3 = idx3Arr[idx];
    const fatigueTier5 = assignFixedCutBin<FatigueTier5>(fatigueIndex5, min5, max5, TIER5_LABELS);
    const fatigueTier3 = assignFixedCutBin<FatigueTier3>(fatigueIndex3, min3, max3, TIER3_LABELS);

    return {
      id: item.id,
      name: item.name,
      age: item.age,
      gender: item.gender,
      groupLabel: item.groupLabel,
      categoryLabel: item.categoryLabel,
      regionLabel: item.regionLabel,
      features: item.features,
      fatigueIndex5,
      fatigueTier5,
      fatigueDescription5: TIER5_DESCRIPTIONS[fatigueTier5],
      fatigueIndex3,
      fatigueTier3,
      totalSpentMinutes: item.totalSpentMinutes,
      raw: item.rawObj,
    };
  });

  const counts5Map = new Map<FatigueTier5, number>();
  TIER5_LABELS.forEach((t) => counts5Map.set(t, 0));
  const counts3Map = new Map<FatigueTier3, number>();
  TIER3_LABELS.forEach((t) => counts3Map.set(t, 0));

  let sumFatigue = 0;
  let sumScreen = 0;
  let sumSleep = 0;
  let highRiskCount = 0;

  for (const r of records) {
    counts5Map.set(r.fatigueTier5, (counts5Map.get(r.fatigueTier5) ?? 0) + 1);
    counts3Map.set(r.fatigueTier3, (counts3Map.get(r.fatigueTier3) ?? 0) + 1);
    sumFatigue += r.fatigueIndex5;
    sumScreen +=
      datasetId === 'data2' ? r.features['daily_usage_hours'] : r.features['device_hours_per_day'];
    sumSleep += r.features['sleep_hours'];
    if (r.fatigueTier5 === 'High' || r.fatigueTier5 === 'Very High') {
      highRiskCount += 1;
    }
  }

  const total = Math.max(1, records.length);

  const tierCounts5: TierCount[] = TIER5_LABELS.map((tier) => {
    const count = counts5Map.get(tier) ?? 0;
    return {
      tier,
      description: TIER5_DESCRIPTIONS[tier],
      count,
      percentage: (count / total) * 100,
      color: TIER5_COLORS[tier],
    };
  });

  const tierCounts3: TierCount[] = TIER3_LABELS.map((tier) => {
    const count = counts3Map.get(tier) ?? 0;
    return {
      tier,
      description: TIER3_DESCRIPTIONS[tier],
      count,
      percentage: (count / total) * 100,
      color: TIER3_COLORS[tier],
    };
  });

  const boxPlotMinutes = computeBoxPlotStats(records.map((r) => r.totalSpentMinutes));
  const correlation9 = computeCorrelationMatrix(records, features9);
  const correlation12 = computeCorrelationMatrix(records, features12);

  return {
    datasetId,
    datasetName:
      datasetId === 'data2' ? 'Student Digital Wellness Cohort' : 'General Population Cohort',
    datasetSubtitle:
      datasetId === 'data2'
        ? 'Primary model7 & model6 cohort (teen digital usage, sleep, anxiety, social habits)'
        : 'Extended adult cohort (daily device exposure, notifications, sleep quality, stress)',
    sourceFile: datasetId === 'data2' ? 'Data2.csv' : 'Data1.csv',
    records,
    features9,
    features12,
    bounds9,
    bounds12,
    cutBounds5: { min: min5, max: max5 },
    cutBounds3: { min: min3, max: max3 },
    tierCounts5,
    tierCounts3,
    boxPlotMinutes,
    correlation9,
    correlation12,
    demographicByGroup: buildGroupBreakdown(records, (r) => r.groupLabel),
    demographicByCategory: buildGroupBreakdown(records, (r) => r.categoryLabel),
    summaryStats: {
      totalRows: records.length,
      meanFatigueIndex: sumFatigue / total,
      meanScreenHours: sumScreen / total,
      meanSleepHours: sumSleep / total,
      highRiskSharePct: (highRiskCount / total) * 100,
    },
  };
}
