/** Typed API service layer for the CosmicWatch FastAPI backend.
 * Base URL comes from NEXT_PUBLIC_API_URL (never hardcoded localhost in code —
 * .env.local sets the dev default; Vercel sets the production URL). */

import type {
  AsteroidInput,
  BatchPredictResponse,
  HealthResponse,
  ModelInfoResponse,
  PredictResponse,
} from "./types";

export const API_BASE = (process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000").replace(/\/$/, "");

/** Public URL of the backend — shown in the UI and used for direct calls in production. */
export const PUBLIC_API_URL = API_BASE;

/**
 * When the backend target is localhost, the browser cannot reach it directly:
 * the fetch would execute on the *visitor's* machine, not on the server where
 * the FastAPI service runs. In that case all calls go through the same-origin
 * server-side proxy (/api/proxy/*). Hosted https URLs (production) are called
 * directly.
 */
const IS_LOCAL = /^https?:\/\/(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$/.test(API_BASE);
const BASE = IS_LOCAL ? "/api/proxy" : API_BASE;

export class ApiError extends Error {
  status: number;
  detail: unknown;
  constructor(message: string, status: number, detail: unknown) {
    super(message);
    this.status = status;
    this.detail = detail;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${BASE}${path}`, {
      ...init,
      headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
      signal: AbortSignal.timeout(20_000),
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "TimeoutError") {
      throw new ApiError("The backend did not respond within 20 seconds.", 0, null);
    }
    throw new ApiError(
      `Cannot reach the CosmicWatch API at ${API_BASE}. Is the FastAPI service running?`,
      0,
      null,
    );
  }
  const payload = await res.json().catch(() => null);
  if (!res.ok) {
    const detail =
      payload && typeof payload === "object" && "detail" in payload ? payload.detail : payload;
    const msg =
      Array.isArray(detail) && detail[0]?.msg
        ? detail.map((d: { msg: string }) => d.msg).join("; ")
        : typeof detail === "string"
          ? detail
          : `Request failed with status ${res.status}.`;
    throw new ApiError(msg, res.status, detail);
  }
  return payload as T;
}

export function getHealth(): Promise<HealthResponse> {
  return request<HealthResponse>("/health");
}

export function getModelInfo(): Promise<ModelInfoResponse> {
  return request<ModelInfoResponse>("/model-info");
}

export function postPredict(record: AsteroidInput): Promise<PredictResponse> {
  return request<PredictResponse>("/predict", { method: "POST", body: JSON.stringify(record) });
}

export function postPredictBatch(records: AsteroidInput[]): Promise<BatchPredictResponse> {
  return request<BatchPredictResponse>("/predict/batch", {
    method: "POST",
    body: JSON.stringify({ records }),
  });
}
