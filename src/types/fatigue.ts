export type DatasetId = 'data2' | 'data1';

export type FatigueTier5 = 'Very Low' | 'Low' | 'Medium' | 'High' | 'Very High';
export type FatigueTier3 = 'Low' | 'Medium' | 'High';

export type PipelineMode = 'model7_5tier' | 'model6_3tier';

export interface FeatureSpec {
  key: string;
  label: string;
  shortLabel: string;
  unit: string;
  min: number;
  max: number;
  step: number;
  defaultValue: number;
  direction: 'strain' | 'protective';
  description: string;
}

export interface ParsedRecord {
  id: number;
  name: string;
  age: number;
  gender: string;
  groupLabel: string; // school_grade (Data2) or daily_role (Data1)
  categoryLabel: string; // phone_usage_purpose (Data2) or device_type (Data1)
  regionLabel: string; // location (Data2) or region (Data1)
  features: Record<string, number>;
  fatigueIndex5: number;
  fatigueTier5: FatigueTier5;
  fatigueDescription5: string;
  fatigueIndex3: number;
  fatigueTier3: FatigueTier3;
  totalSpentMinutes: number;
  raw: Record<string, string | number>;
}

export interface MinMaxBounds {
  min: number;
  max: number;
}

export interface StandardBounds {
  mean: number;
  std: number;
}

export interface BoxPlotStats {
  min: number;
  whiskerLow: number;
  q1: number;
  median: number;
  q3: number;
  whiskerHigh: number;
  max: number;
  mean: number;
  iqr: number;
  outliers: number[];
  count: number;
}

export interface CorrelationMatrixData {
  featureKeys: string[];
  featureLabels: string[];
  matrix: number[][];
}

export interface TierCount {
  tier: string;
  description: string;
  count: number;
  percentage: number;
  color: string;
}

export interface GroupBreakdownItem {
  label: string;
  count: number;
  avgFatigueIndex: number;
  highRiskPct: number;
}

export interface ConfusionMatrixResult {
  labels: string[];
  matrix: number[][];
  total: number;
}

export interface RocPoint {
  fpr: number;
  tpr: number;
}

export interface RocCurveSeries {
  label: string;
  auc: number;
  color: string;
  points: RocPoint[];
}

export interface PrPoint {
  recall: number;
  precision: number;
}

export interface PrCurveSeries {
  label: string;
  averagePrecision: number;
  color: string;
  points: PrPoint[];
}

export interface FeatureImportanceItem {
  key: string;
  label: string;
  importance: number;
}

export interface ErrorSampleRow {
  recordId: number;
  subjectName: string;
  actual: string;
  predicted: string;
  actualDescription: string;
  predictedDescription: string;
  confidence: number;
  isMatch: boolean;
  fatigueIndex: number;
  dailyUsage: number;
  sleepHours: number;
  anxiety: number;
}

export interface ModelBenchmarkResult {
  modelName: string;
  algorithmKey: 'logistic_regression' | 'decision_tree' | 'random_forest' | 'svm';
  accuracy: number;
  macroF1: number;
  macroPrecision: number;
  macroRecall: number;
  trainTimeMs: number;
  confusionMatrix: ConfusionMatrixResult;
  notes: string;
}

export interface TrainedPipelineBundle {
  datasetId: DatasetId;
  mode: PipelineMode;
  trainCount: number;
  testCount: number;
  classes: string[];
  primaryAccuracy: number;
  primaryMacroF1: number;
  benchmarks: ModelBenchmarkResult[];
  featureImportances: FeatureImportanceItem[];
  confusionMatrix: ConfusionMatrixResult;
  rocCurves: RocCurveSeries[];
  prCurves: PrCurveSeries[];
  errorSamples: ErrorSampleRow[];
  predictSingle: (input: Record<string, number>) => PredictionOutput;
}

export interface FactorContribution {
  key: string;
  label: string;
  rawValue: number;
  unit: string;
  scaledContribution: number; // positive adds fatigue, negative relieves fatigue
  direction: 'strain' | 'protective';
}

export interface PredictionOutput {
  predictedTier: string;
  description: string;
  fatigueIndex: number;
  normalizedRiskPct: number;
  probabilities: { tier: string; probability: number; color: string }[];
  contributions: FactorContribution[];
}

export interface DatasetAnalysisBundle {
  datasetId: DatasetId;
  datasetName: string;
  datasetSubtitle: string;
  sourceFile: string;
  records: ParsedRecord[];
  features9: FeatureSpec[];
  features12: FeatureSpec[];
  bounds9: Record<string, MinMaxBounds>;
  bounds12: Record<string, MinMaxBounds>;
  cutBounds5: { min: number; max: number };
  cutBounds3: { min: number; max: number };
  tierCounts5: TierCount[];
  tierCounts3: TierCount[];
  boxPlotMinutes: BoxPlotStats;
  correlation9: CorrelationMatrixData;
  correlation12: CorrelationMatrixData;
  demographicByGroup: GroupBreakdownItem[];
  demographicByCategory: GroupBreakdownItem[];
  summaryStats: {
    totalRows: number;
    meanFatigueIndex: number;
    meanScreenHours: number;
    meanSleepHours: number;
    highRiskSharePct: number;
  };
}

export const TIER5_LABELS: FatigueTier5[] = ['Very Low', 'Low', 'Medium', 'High', 'Very High'];
export const TIER3_LABELS: FatigueTier3[] = ['Low', 'Medium', 'High'];

export const TIER5_DESCRIPTIONS: Record<FatigueTier5, string> = {
  'Very Low': 'Very Relaxed / Well Rested',
  Low: 'Slightly Tired',
  Medium: 'Moderately Fatigued',
  High: 'Tired / Struggling',
  'Very High': 'Exhausted / Burnt Out',
};

export const TIER3_DESCRIPTIONS: Record<FatigueTier3, string> = {
  Low: 'Low Digital Strain',
  Medium: 'Moderate Digital Fatigue',
  High: 'Elevated Burnout Risk',
};

export const TIER5_COLORS: Record<FatigueTier5, string> = {
  'Very Low': '#16A34A',
  Low: '#0284C7',
  Medium: '#D97706',
  High: '#EA580C',
  'Very High': '#DC2626',
};

export const TIER3_COLORS: Record<FatigueTier3, string> = {
  Low: '#16A34A',
  Medium: '#D97706',
  High: '#DC2626',
};

export const DATA2_FEATURES_9: FeatureSpec[] = [
  {
    key: 'daily_usage_hours',
    label: 'Daily Usage Hours',
    shortLabel: 'Daily Usage',
    unit: 'hrs/day',
    min: 0,
    max: 14,
    step: 0.1,
    defaultValue: 5.0,
    direction: 'strain',
    description: 'Total active smartphone and screen hours per day',
  },
  {
    key: 'screen_time_before_bed',
    label: 'Screen Time Before Bed',
    shortLabel: 'Bedtime Screen',
    unit: 'hrs',
    min: 0,
    max: 5,
    step: 0.1,
    defaultValue: 1.0,
    direction: 'strain',
    description: 'Pre-sleep screen exposure window',
  },
  {
    key: 'sleep_hours',
    label: 'Sleep Hours',
    shortLabel: 'Sleep',
    unit: 'hrs/night',
    min: 3,
    max: 12,
    step: 0.1,
    defaultValue: 6.5,
    direction: 'protective',
    description: 'Average nightly restorative sleep duration',
  },
  {
    key: 'phone_checks_per_day',
    label: 'Phone Checks Per Day',
    shortLabel: 'Phone Checks',
    unit: 'checks',
    min: 0,
    max: 200,
    step: 1,
    defaultValue: 85,
    direction: 'strain',
    description: 'Frequency of daily device pickups and unlocks',
  },
  {
    key: 'anxiety_level',
    label: 'Anxiety Level',
    shortLabel: 'Anxiety',
    unit: '/ 10',
    min: 1,
    max: 10,
    step: 1,
    defaultValue: 5,
    direction: 'strain',
    description: 'Self-reported cognitive anxiety rating',
  },
  {
    key: 'depression_level',
    label: 'Depression Level',
    shortLabel: 'Depression',
    unit: '/ 10',
    min: 1,
    max: 10,
    step: 1,
    defaultValue: 5,
    direction: 'strain',
    description: 'Self-reported mood depletion score',
  },
  {
    key: 'addiction_level',
    label: 'Addiction Level',
    shortLabel: 'Addiction',
    unit: '/ 10',
    min: 1,
    max: 10,
    step: 0.1,
    defaultValue: 7.0,
    direction: 'strain',
    description: 'Compulsive digital engagement severity',
  },
  {
    key: 'time_on_social_media',
    label: 'Time on Social Media',
    shortLabel: 'Social Media',
    unit: 'hrs/day',
    min: 0,
    max: 8,
    step: 0.1,
    defaultValue: 2.5,
    direction: 'strain',
    description: 'Daily hours spent on social platforms',
  },
  {
    key: 'exercise_hours',
    label: 'Exercise Hours',
    shortLabel: 'Exercise',
    unit: 'hrs/day',
    min: 0,
    max: 5,
    step: 0.1,
    defaultValue: 1.0,
    direction: 'protective',
    description: 'Physical activity mitigating digital strain',
  },
];

export const DATA2_EXTRA_3: FeatureSpec[] = [
  {
    key: 'academic_performance',
    label: 'Academic Performance',
    shortLabel: 'Academics',
    unit: '/ 100',
    min: 40,
    max: 100,
    step: 1,
    defaultValue: 75,
    direction: 'protective',
    description: 'Academic standing index included in 12-feature models',
  },
  {
    key: 'self_esteem',
    label: 'Self Esteem',
    shortLabel: 'Self Esteem',
    unit: '/ 10',
    min: 1,
    max: 10,
    step: 1,
    defaultValue: 6,
    direction: 'protective',
    description: 'Psychological resilience and self-regard rating',
  },
  {
    key: 'family_communication',
    label: 'Family Communication',
    shortLabel: 'Family Comm',
    unit: '/ 10',
    min: 1,
    max: 10,
    step: 1,
    defaultValue: 6,
    direction: 'protective',
    description: 'Offline household support quality',
  },
];

export const DATA1_FEATURES_9: FeatureSpec[] = [
  {
    key: 'device_hours_per_day',
    label: 'Device Hours Per Day',
    shortLabel: 'Device Hours',
    unit: 'hrs/day',
    min: 0,
    max: 16,
    step: 0.1,
    defaultValue: 6.5,
    direction: 'strain',
    description: 'Total daily connected device screen time',
  },
  {
    key: 'notifications_per_day',
    label: 'Notifications Per Day',
    shortLabel: 'Notifications',
    unit: 'alerts',
    min: 0,
    max: 800,
    step: 5,
    defaultValue: 260,
    direction: 'strain',
    description: 'Daily attention interruptions across devices',
  },
  {
    key: 'sleep_hours',
    label: 'Sleep Hours',
    shortLabel: 'Sleep',
    unit: 'hrs/night',
    min: 3,
    max: 12,
    step: 0.1,
    defaultValue: 7.2,
    direction: 'protective',
    description: 'Average nightly sleep duration',
  },
  {
    key: 'phone_unlocks',
    label: 'Phone Unlocks Per Day',
    shortLabel: 'Phone Unlocks',
    unit: 'unlocks',
    min: 0,
    max: 300,
    step: 1,
    defaultValue: 110,
    direction: 'strain',
    description: 'Frequency of device unlock checks per day',
  },
  {
    key: 'anxiety_score',
    label: 'Anxiety Score',
    shortLabel: 'Anxiety',
    unit: 'pts',
    min: 0,
    max: 25,
    step: 0.5,
    defaultValue: 7.0,
    direction: 'strain',
    description: 'Measured anxiety intensity score',
  },
  {
    key: 'depression_score',
    label: 'Depression Score',
    shortLabel: 'Depression',
    unit: 'pts',
    min: 0,
    max: 25,
    step: 0.5,
    defaultValue: 7.0,
    direction: 'strain',
    description: 'Measured mood strain index',
  },
  {
    key: 'digital_dependence_score',
    label: 'Digital Dependence Score',
    shortLabel: 'Dependence',
    unit: 'pts',
    min: 0,
    max: 100,
    step: 0.5,
    defaultValue: 35.0,
    direction: 'strain',
    description: 'Composite digital habit dependence rating',
  },
  {
    key: 'social_media_mins',
    label: 'Social Media Minutes',
    shortLabel: 'Social Mins',
    unit: 'min/day',
    min: 0,
    max: 600,
    step: 5,
    defaultValue: 140,
    direction: 'strain',
    description: 'Minutes per day spent on social media feeds',
  },
  {
    key: 'physical_activity_days',
    label: 'Physical Activity Days',
    shortLabel: 'Active Days',
    unit: 'days/wk',
    min: 0,
    max: 7,
    step: 1,
    defaultValue: 3,
    direction: 'protective',
    description: 'Weekly physical exercise frequency',
  },
];

export const DATA1_EXTRA_3: FeatureSpec[] = [
  {
    key: 'sleep_quality',
    label: 'Sleep Quality Index',
    shortLabel: 'Sleep Quality',
    unit: '/ 5',
    min: 1,
    max: 5,
    step: 0.1,
    defaultValue: 3.0,
    direction: 'protective',
    description: 'Subjective restorative sleep quality',
  },
  {
    key: 'happiness_score',
    label: 'Happiness Score',
    shortLabel: 'Happiness',
    unit: '/ 10',
    min: 0,
    max: 10,
    step: 0.1,
    defaultValue: 7.0,
    direction: 'protective',
    description: 'Reported subjective well-being rating',
  },
  {
    key: 'focus_score',
    label: 'Focus Score',
    shortLabel: 'Focus',
    unit: '/ 100',
    min: 0,
    max: 100,
    step: 1,
    defaultValue: 50,
    direction: 'protective',
    description: 'Sustained cognitive attention capacity',
  },
];
