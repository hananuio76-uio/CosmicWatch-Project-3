/** Build-time dashboard data — generated from the real PyTorch project artifacts
 * (reports CSVs, optuna.db, mlflow.db, model metadata, saved model) by
 * scripts/p3_gen_data.py. Imported at build time: no runtime filesystem reads,
 * which keeps the frontend Vercel-deployable with zero local dependencies. */

import datasetJson from "./dashboard-data/dataset.json";
import experimentsJson from "./dashboard-data/experiments.json";
import optunaJson from "./dashboard-data/optuna.json";
import mlflowJson from "./dashboard-data/mlflow.json";
import modelJson from "./dashboard-data/model.json";
import predictionsJson from "./dashboard-data/predictions.json";

import type {
  DatasetData,
  ExperimentsData,
  MlflowData,
  ModelData,
  OptunaData,
  PredictionsData,
} from "./types";

export const dataset = datasetJson as unknown as DatasetData;
export const experiments = experimentsJson as unknown as ExperimentsData;
export const optuna = optunaJson as unknown as OptunaData;
export const mlflow = mlflowJson as unknown as MlflowData;
export const model = modelJson as unknown as ModelData;
export const predictions = predictionsJson as unknown as PredictionsData;

/** Convenience accessors */
export const testMetrics = model.metadata.test_metrics;
export const yearRange = {
  min: Math.min(...dataset.records.map((r) => r.year)),
  max: Math.max(...dataset.records.map((r) => r.year)),
};
