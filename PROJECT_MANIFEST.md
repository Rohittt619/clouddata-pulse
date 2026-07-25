# 📋 Project Manifest

Full inventory of every file in CloudData-Pulse and what it does.

## Documentation

| File | Purpose |
|---|---|
| `README.md` | Architecture overview, feature list, learning paths |
| `QUICKSTART.md` | Step-by-step setup with a troubleshooting table |
| `SETUP_SUMMARY.md` | Launch checklist, expected performance, next steps |
| `CHANGELOG.md` | Summary of the production-hardening pass (security, tuning, retries, tests, logging) |
| `PROJECT_MANIFEST.md` | This file — a detailed reference for every file |

## Source modules (`src/`)

| File | Lines (approx) | Purpose |
|---|---|---|
| `__init__.py` | 1 | Marks `src` as a package |
| `logging_config.py` | ~65 | Shared logger factory: console + rotating-file handlers, level from `LOG_LEVEL` env var |
| `generate_sample_data.py` | ~120 | Generates a synthetic customer dataset with a hand-tuned churn signal, so the downstream ML model has real structure to learn |
| `column_mapping.py` | ~190 | Maps arbitrary real-data CSV column names onto the CloudData-Pulse schema, validates required columns, backfills sensible defaults for missing optional ones; raises clear errors on bad/missing mapping files |
| `etl_pipeline.py` | ~250 | Loads raw CSV (optionally via `column_mapping.py`), cleans it (dedupe, clip, impute), engineers features (tenure buckets, spend ratios, value segments, charge volatility, usage efficiency, add-on count), downcasts dtypes, writes Parquet; validates inputs and handles empty/malformed CSVs and tiny/degenerate datasets |
| `train_ml_model.py` | ~280 | Encodes categorical features, balances classes with SMOTENC, trains an XGBoost classifier — either fixed params or `--tune` via `RandomizedSearchCV` over 9 hyperparameters — reports ROC-AUC/precision/recall/F1, saves artifacts (incl. the actual feature list used) with joblib |
| `explainability_shap.py` | ~130 | Wraps the trained model in a SHAP `TreeExplainer`; provides global feature importance and per-customer top-N driver explanations; raises a clear error if model artifacts are missing |
| `gemini_retention_engine.py` | ~200 | Builds a grounded prompt from a customer's profile + SHAP drivers, calls Gemini, parses a strict JSON response, double-checks it against a discount-policy guardrail, and has a full CLI (`--customer_id`, `--send`, `--to`, `--dry-run`) that can email the result via `email_sender.py` |
| `email_sender.py` | ~150 | SMTP email delivery for generated campaigns; validates the recipient address and SMTP port up front; supports a `--dry-run` mode requiring no SMTP config, and raises clear config/send errors instead of raw tracebacks |
| `ai_copilot_agent.py` | ~200 | Defines four callable tools (top-risk customers, customer summary, draft campaign, segment churn rate) and a bounded agent loop that lets Gemini invoke them via function calling |
| `postgres_loader.py` | ~330 | Loads processed data into the star schema on a real Postgres instance: upserts `dim_customer`, get-or-creates `dim_service_plan` combinations, populates `dim_date`, and inserts dated `fact_customer_activity` snapshots — every DB call wrapped in `tenacity` exponential-backoff retries |
| `database_schemas.sql` | ~90 | Star-schema DDL: `dim_customer`, `dim_service_plan`, `dim_date`, `fact_customer_activity`, `fact_retention_campaign`, plus indexes and an example analytical query |

## Dashboard (`streamlit_app/`)

| File | Purpose |
|---|---|
| `app.py` | 6-page Streamlit dashboard: Overview, Customer Analytics, Churn Predictions, Retention Campaigns, AI Copilot, Model Performance. Uses `@st.cache_data`/`@st.cache_resource` to avoid recomputation, and degrades gracefully (with a readable error banner instead of a stack trace) when data, models, or the Gemini key aren't set up yet, or an individual call fails |

## Configuration

| File | Purpose |
|---|---|
| `requirements.txt` | Pinned dependency versions across data engineering, ML (incl. `scipy` for tuning), database (`sqlalchemy`/`psycopg2-binary`/`tenacity` for retries), explainability, GenAI, and dashboard layers |
| `setup.py` | Packaging metadata + console-script entry points (`cdp-generate-data`, `cdp-etl`, `cdp-train`) |
| `config/.env.example` | Template for `GEMINI_API_KEY`, database (`DATABASE_URL`), SMTP (`SMTP_*`), `LOG_LEVEL`, and Streamlit settings. **Placeholder values only** — copy to `config/.env` and fill in real secrets there |
| `config/column_mapping.example.json` | Template for mapping a real customer CSV's column names onto the CloudData-Pulse schema |
| `pyrightconfig.json` | Tells Pylance/Pyright about the `src/` import path so editor static analysis matches the runtime `sys.path` setup in `app.py` |
| `.gitignore` | Excludes `config/.env`, generated data/models, logs, virtual envs, and caches from version control |

## Containerization

| File | Purpose |
|---|---|
| `Dockerfile` | Multi-stage build: installs dependencies in a builder stage, copies only the runtime artifacts into a slim final image, exposes port 8501, runs Streamlit, includes a healthcheck |
| `docker-compose.yml` | Orchestrates the app container plus a Postgres service pre-loaded with `database_schemas.sql`; run `postgres_loader.py` afterward to actually populate it |

## Tests

| File | Purpose |
|---|---|
| `tests/test_pipeline.py` | 25+ tests covering: synthetic data generation (shape, reproducibility, value bounds); cleaning/feature-engineering edge cases (duplicates, missing values, a degenerate near-constant dataset); column-mapping validation (rename, defaults, missing-required errors, collision detection, bad mapping files, end-to-end load); model-training failure modes (missing target, single-class target, unseen categorical values); email validation (bad address, missing config, bad port); and the pure Postgres helper functions (`clean_record`, `build_dim_date_rows`, `_date_key`) with no real database needed |

## Data & model & log directories (created at runtime, not committed)

```
data/raw/customers.csv
data/processed/customers_clean.parquet
models/xgb_churn_model.joblib
models/label_encoders.joblib
models/feature_columns.joblib
models/metrics.joblib
logs/clouddata_pulse.log
```

## Total footprint

~28 tracked files, roughly 2,600 lines of Python/SQL and ~1,300 lines of
documentation — small enough to read end-to-end in an afternoon, complete
enough to run as a real (if synthetic) retention-analytics platform, and
hardened with structured logging, retry logic, input validation, and a
broader test suite for closer-to-production use.
