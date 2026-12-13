/** Typed shapes of the build-time dashboard data (all generated from the real
 * PyTorch project artifacts by scripts/p3_gen_data.py) and the FastAPI payloads. */

export interface Record_ {
  id: number;
  dist: number;
  dist_min: number;
  dist_max: number;
  v_rel: number;
  h: number;
  year: number;
  month: number;
  day: number;
}

export interface ColumnStat {
  mean: number;
  median: number;
  std: number;
  min: number;
  max: number;
  q1: number;
  q3: number;
  missing: number;
  distinct: number;
}

export interface HistBin {
  bin: string;
  lo: number;
  count: number;
}

export interface CorrCell {
  row: string;
  col: string;
  value: number;
}

export interface BoxStat {
  group: string;
  min: number;
  q1: number;
  median: number;
  q3: number;
  max: number;
  count: number;
}

export interface DatasetData {
  rows: number;
  columns: string[];
  features: string[];
  target: string;
  missingTotal: number;
  exactDuplicates: number;
  nearDuplicates: number;
  stats: Record<string, ColumnStat>;
  corrMatrix: CorrCell[];
  histograms: Record<string, HistBin[]>;
  boxVRel: BoxStat[];
  records: Record_[];
}

/* ---- experiments ---- */
export interface VelocityGroup {
  group: string;
  [key: string]: number | string;
}

export interface ExperimentsData {
  architectureSummary: { architecture: string; mean: string; std: string; min: string; max: string }[];
  architectureIndividual: { architecture: string; seed: string; hidden_layers: string; best_validation_rmse: string; best_epoch: string }[];
  regularizationSummary: { experiment: string; mean: string; std: string; min: string; max: string }[];
  regularizationIndividual: { experiment: string; seed: string; dropout_rate: string; weight_decay: string; best_validation_rmse: string; best_epoch: string }[];
  distanceFeature: { experiment: string; feature_count: string; features: string; best_validation_loss: string; best_validation_rmse: string; best_epoch: string }[];
  distanceRobustness: { configuration: string; mean: string; std: string; min: string; max: string }[];
  featureAblation: { experiment: string; features: string; number_of_features: string; best_validation_loss: string; best_validation_rmse: string; best_epoch: string }[];
  robustnessSummary: { configuration: string; mean: string; std: string; min: string; max: string }[];
  velocityRangeError: { model: string; velocity_range: string; sample_count: string; mae: string }[];
  errorFeatureCorrelations: Record<string, string>[];
  largestErrors: Record<string, string>[];
  baselineLargestErrors: { test_record: string; actual_v_rel: string; predicted_v_rel: string; residual: string; absolute_error: string }[];
  mutualInformation: { Feature: string; "Mutual Information": string }[];
  featureCorrelationWithTarget: Record<string, string>[];
  targetDistribution: { Dataset: string; Records: string; Mean: string; Median: string; Minimum: string; Maximum: string; "Standard Deviation": string; "Above 20": string; "Above 25": string; "Above 30": string }[];
  velocityGroupStatistics: VelocityGroup[];
  velocityGroupCorrelations: Record<string, string>[];
}

/* ---- optuna ---- */
export interface OptunaTrial {
  number: number;
  state: string;
  params: Record<string, number>;
  value: number | null;
}
export interface OptunaData {
  study: string;
  direction: string;
  nTrials: number;
  trials: OptunaTrial[];
  best: OptunaTrial;
}

/* ---- mlflow ---- */
export interface MlflowRun {
  runId: string;
  name: string;
  status: string;
  metrics: Record<string, number>;
  params: Record<string, string>;
}
export interface MlflowData {
  experiment: string;
  nRuns: number;
  runs: MlflowRun[];
  finalRun: {
    runId: string;
    valLoss: { epoch: number; loss: number }[];
    bestEpoch: number;
    bestValLoss: number;
  };
}

/* ---- model ---- */
export interface LayerSpec {
  index: number;
  type: string;
  in?: number;
  out?: number;
  params?: number;
  rate?: number;
}
export interface ModelData {
  metadata: {
    model_name: string;
    architecture: number[];
    input_features: string[];
    target: string;
    dropout_rate: number;
    weight_decay: number;
    best_epoch: number;
    random_state: number;
    prediction_units: string;
    test_metrics: { MAE: number; MSE: number; RMSE: number; R2: number };
  };
  layers: LayerSpec[];
  totalParams: number;
  training: { epochs: number; batchSize: number; learningRate: number; optimizer: string; lossFunction: string; randomState: number };
  scaler: { features: string[]; mean: number[]; scale: number[] };
  split: { method: string; train: number; val: number; test: number };
}

/* ---- predictions ---- */
export interface PredPoint {
  [key: string]: number;
  actual: number;
  predicted: number;
  residual: number;
  h: number;
  dist_min: number;
}
export interface PredictionsData {
  nTest: number;
  maeCheck: number;
  points: PredPoint[];
  residualMean: number;
  residualStd: number;
}

/* ---- FastAPI payloads (src/api/main.py schemas) ---- */
export interface AsteroidInput {
  dist: number;
  dist_min: number;
  dist_max: number;
  h: number;
  year: number;
  month: number;
  day: number;
}

export interface PredictResponse {
  success: boolean;
  prediction: number;
  target: string;
  model: string;
}

export interface BatchPredictResponse {
  success: boolean;
  total_records: number;
  predictions: (AsteroidInput & { predicted_v_rel: number })[];
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  scaler_loaded: boolean;
}

export interface ModelInfoResponse {
  model_name: string;
  architecture: number[];
  input_features: string[];
  target: string;
  dropout_rate: number;
  weight_decay: number;
  best_epoch: number;
  random_state: number;
  prediction_units: string;
  test_metrics: { MAE: number; MSE: number; RMSE: number; R2: number };
}
