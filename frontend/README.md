# CosmicWatch — Deep Learning Observatory

Premium multi-page analytics dashboard for the **CosmicWatch PyTorch asteroid
relative-velocity model**, built with Next.js 16 · React 19 · TypeScript ·
Tailwind CSS 4 · Recharts · Lucide.

The dashboard integrates with the **existing Python project** (FastAPI service at
`src/api/main.py`, model at `models/final_model.pth`) rather than replacing it:
read-only analytics ship as build-time JSON generated from the real artifacts;
all predictions go through the live FastAPI backend.

> **Honest disclaimer baked into the UI:** the model has R² ≈ 0.1755 (modest).
> The dashboard states this everywhere, discloses that the test partition was
> inspected during exploratory experimentation, and is not a hazard-assessment
> system.

## Pages

| Route | Contents |
| --- | --- |
| `/overview` | Hero, 5 KPI cards (records, features, MAE, RMSE, R²), model summary, real loss curve (MLflow), actual-vs-predicted scatter, distributions, experiment highlights |
| `/dataset` | Full 3,461-record browser (search, year/velocity filters, pagination, column selection, CSV copy), feature distributions, box plots, correlation heatmap, missing/duplicate analysis |
| `/architecture` | Interactive SVG network diagram (7→128→64→1, hover to highlight), exact layer/parameter table (9,345 params from the real state dict), StandardScaler table, training config, data-flow explanation |
| `/experiments` | Training experiments, architecture + regularization comparisons (5 seeds), Optuna progress (20 trials from `optuna.db`), MLflow runs explorer (79 runs from `mlflow.db`), feature ablation, robustness, velocity-range error |
| `/evaluation` | Full metrics, residual trio (distribution, vs-predicted, error-vs-feature scatters), velocity-range MAE, largest errors, metric interpretation, honest-limitations disclosure |
| `/prediction` | Single + batch inference via `POST /predict` and `POST /predict/batch`, full validation, loading/error states, example & reset, live `/health` + `/model-info` |
| `/about` | Objectives, dataset docs, workflow visual, methodology, tech stack, results, limitations, future work |

## Project structure

```
cosmicwatch-dashboard/
├── src/app/                     one route per page (+ layout, globals.css)
├── src/components/
│   ├── layout/                  Sidebar (collapsible + mobile), Topbar (breadcrumbs, API status)
│   ├── ui/primitives.tsx        Panel, KpiCard, StatTile, Badge, loading/empty/unavailable states
│   └── charts/frames.tsx        Recharts wrappers: scatter, line, bars, correlation heatmap
├── src/lib/
│   ├── api.ts                   typed FastAPI client (base URL from NEXT_PUBLIC_API_URL)
│   ├── data.ts                  build-time analytics JSON (imports lib JSON, no runtime fs)
│   ├── dashboard-data/*.json    GENERATED from the real artifacts by scripts/p3_gen_data.py
│   ├── types.ts                 dataset/experiment/API types
│   └── utils.ts                 formatters, feature metadata
├── public/reports/*.png         original pipeline figures (loss curves, diagnostics…)
├── backend_additions/           optional read-only FastAPI router + integration notes
├── package.json · tsconfig.json · next.config.ts · postcss.config.mjs
└── .env.example
```

## Installation & local running

```bash
# 1. Frontend
npm install
cp .env.example .env.local      # NEXT_PUBLIC_API_URL=http://127.0.0.1:8000
npm run dev                     # http://localhost:3000

# 2. Backend — from the existing PyTorch project root (needed for the Prediction Lab)
pip install -r requirements.txt          # torch, fastapi, uvicorn, pandas, scikit-learn, joblib…
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Production build (verified):

```bash
npm run build && npm start
```

Without the backend the entire dashboard still works — the Prediction Lab shows a
clear "backend not reachable" state and the topbar chip turns "API offline".

## Environment variables

| Variable | Scope | Default | Purpose |
| --- | --- | --- | --- |
| `NEXT_PUBLIC_API_URL` | frontend (build) | `http://127.0.0.1:8000` | Base URL of the FastAPI service. **Set it in Vercel Project Settings → Environment Variables** for production; localhost is only the dev default. |
| `API_URL` | server (proxy route) | `http://127.0.0.1:8000` | Where the Next server forwards requests when the target is localhost (see below). |

### Localhost auto-proxy (why the API chip can show "offline" and how it's fixed)

If `NEXT_PUBLIC_API_URL` is a **localhost** address (dev/sandbox default), browser
calls cannot reach the Python service directly — the fetch would run on the
*visitor's* machine, not on the server where FastAPI runs, and the chip correctly
reports "API offline". The app therefore routes all API calls through a same-origin
server-side proxy: `src/app/api/proxy/[...path]/route.ts`
(browser → Next server → FastAPI). Remote preview visitors get a working
Prediction Lab with zero configuration.

When `NEXT_PUBLIC_API_URL` is a **hosted https URL** (production/Vercel), the proxy
is bypassed and the browser calls the FastAPI service directly — which is why the
CORS middleware in `src/api/main.py` is required. Tighten `allow_origins` to your
Vercel domain in production.

If you still see "API offline" locally, the FastAPI service itself is not running:

```bash
# from the PyTorch project root
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
# then check: curl http://127.0.0.1:8000/health
```

## Regenerating the analytics data

`scripts/p3_gen_data.py` (in the parent workspace) reads `data/asteroid_ml_dataset.csv`,
`reports/*.csv`, `optuna.db`, `mlflow.db`, `models/final_model_metadata.json` and the
saved model itself, and writes `src/lib/dashboard-data/*.json`. It also re-runs the
saved model on the test split as a sanity check (MAE reproduces 3.4639). Run it after
any pipeline change — never hand-edit the JSON.

## Vercel deployment (frontend only)

1. Push this folder to a Git repo and import it in Vercel (Next.js auto-detected).
2. Set `NEXT_PUBLIC_API_URL` to the **public URL of the deployed FastAPI service**.
3. Deploy — all routes are prerendered static; no Python, SQLite or filesystem
   dependencies at runtime.

**FastAPI hosting (separate):** any Python host (Render, Railway, Fly.io, VPS):

```bash
pip install -r requirements.txt
uvicorn src.api.main:app --host 0.0.0.0 --port $PORT
```

Keep the `models/` and `data/` directories next to `src/` on the host. Endpoints:
`GET /`, `GET /health`, `POST /predict`, `POST /predict/batch` (≤500 records),
`GET /model-info`. Do **not** claim the whole product is deployed when only the
frontend is — the two services deploy independently.

### Optional read-only backend additions

`backend_additions/dashboard_router.py` adds `GET /dataset/summary`,
`GET /dataset/records` (paginated + filters) and `GET /evaluation/metrics`. Enable
with two lines in `src/api/main.py`:

```python
from src.api.dashboard_router import router as dashboard_router
app.include_router(dashboard_router)
```

The shipped dashboard does not require them (it uses build-time JSON), but they are
tested and available if you prefer the backend to serve dataset data.

## Testing results (performed)

- `npm run build` — clean; all pages prerendered static plus the dynamic `/api/proxy` route, zero TypeScript errors.
- All 7 pages rendered in Chromium: panels, charts (SVG), tables and report images verified.
- Live single prediction through the browser: example input → `POST /predict` →
  **8.8722 km/s** (matches direct `curl` to the API exactly) — verified both via
  direct API calls and via the localhost proxy used by remote preview visitors.
- Batch prediction: 3 rows → 3 predictions from `/predict/batch`.
- Validation: empty submit → "All seven features are required (missing: dist).";
  malformed batch lines rejected with line numbers.
- Backend status chip: live polling of `/health` (online/offline states verified).
- Responsive: no horizontal scroll at 375 px viewport on Overview and Dataset Explorer.

## Known limitations

- The model itself (R² 0.1755) limits what the Evaluation page can celebrate — the
  dashboard reports it honestly rather than inflating it.
- Chart points are downsampled for rendering (every 2nd–4th test record; full
  statistics computed on all 520).
- The Network diagram subsamples the 128/64-neuron layers for legibility (true sizes
  labelled everywhere).
- `mlflow.db`/`optuna.db` snapshots are read at data-generation time; re-run the
  generator script after new experiments.
- The parallel-coordinates view for Optuna was intentionally omitted (20 trials × 6
  params add little beyond the table + progress chart); nothing is fabricated.
