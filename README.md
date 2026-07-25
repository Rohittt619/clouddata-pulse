# ⚡ CloudData-Pulse

**AI-Native Data Lakehouse · XGBoost Churn ML · Gemini Agentic Retention Copilot**

CloudData-Pulse is an end-to-end reference project that shows how to combine
classic data engineering, machine learning, explainability, and generative
AI into one coherent customer-retention platform.

```
Raw CSV → ETL (Pandas/Parquet) → XGBoost model → SHAP explanations
                                                        ↓
                                          Gemini retention copywriter
                                                        ↓
                                     Streamlit dashboard + AI Copilot chat
```

> See [CHANGELOG.md](CHANGELOG.md) for a summary of the production-hardening
> pass (security, tuning, retries, tests, logging) applied to this codebase.

## Architecture

| Layer | Technology | File |
|---|---|---|
| Data generation | NumPy/Pandas | `src/generate_sample_data.py` |
| Real-data ingestion | Column mapping/validation | `src/column_mapping.py` |
| ETL / lakehouse | Pandas, Parquet | `src/etl_pipeline.py` |
| Warehouse schema | SQL (star schema) | `src/database_schemas.sql` |
| Warehouse loading | SQLAlchemy/psycopg2 + retries | `src/postgres_loader.py` |
| ML training | XGBoost + SMOTE + tuning | `src/train_ml_model.py` |
| Explainability | SHAP (TreeExplainer) | `src/explainability_shap.py` |
| Generative retention copy | Gemini | `src/gemini_retention_engine.py` |
| Email delivery | SMTP | `src/email_sender.py` |
| Autonomous agent | Gemini function calling | `src/ai_copilot_agent.py` |
| Dashboard | Streamlit + Plotly | `streamlit_app/app.py` |
| Logging | stdlib `logging` (console + rotating file) | `src/logging_config.py` |

## Features

- **Vectorized ETL** — cleans, imputes, and engineers features on a synthetic
  customer dataset, writing a compressed Parquet lakehouse table.
- **XGBoost churn model** — trained with SMOTE to handle class imbalance;
  reports ROC-AUC, precision, recall, F1, and a confusion matrix.
- **SHAP explainability** — global feature importance and per-customer local
  explanations (top-N drivers of each prediction).
- **Gemini retention copilot** — generates personalized retention emails
  grounded in a customer's actual SHAP drivers, with a policy-compliance
  guardrail on discount size that double-checks the model's own claim.
- **Agentic AI copilot** — a chat agent that can call tools (query top-risk
  customers, explain a prediction, draft a campaign, or break down churn by
  segment) to answer open-ended questions, with a bounded tool-call loop so a
  misbehaving response can't spin forever.
- **6-page Streamlit dashboard** — Overview, Customer Analytics, Churn
  Predictions, Retention Campaigns, AI Copilot, and Model Performance, each
  page degrading gracefully with a clear message instead of a stack trace
  when data/models/keys aren't ready.
- **Real customer data ingestion** — map any source CSV's columns onto the
  CloudData-Pulse schema with a small JSON config; missing optional columns
  are backfilled with sensible defaults, missing required columns fail fast
  with a clear message. See `src/column_mapping.py`.
- **Postgres warehouse loading** — `src/postgres_loader.py` loads processed
  data into the `database_schemas.sql` star schema (upserts customers,
  dedupes service plans, builds a proper daily fact-table time series), with
  exponential-backoff retries around every DB call so a container that's
  still starting up doesn't fail the whole load.
- **Hyperparameter tuning** — `train_ml_model.py --tune` runs
  `RandomizedSearchCV` over 9 XGBoost hyperparameters with stratified CV,
  on top of 5 additional engineered features (charge volatility, usage
  efficiency, add-on service count, new-customer flag, low-satisfaction flag).
- **Retention email delivery** — `gemini_retention_engine.py --customer_id
  <id> --send --to <email>` generates a campaign and sends it via SMTP in one
  step (with a `--dry-run` mode that needs no SMTP config), plus a "Send
  Email" button in the dashboard's Retention Campaigns page.
- **Structured logging** — every module logs to both the console and a
  rotating `logs/clouddata_pulse.log` file; level is configurable via
  `LOG_LEVEL` in `config/.env`.
- **Expanded test suite** — `tests/test_pipeline.py` covers data generation,
  cleaning/feature engineering edge cases, column mapping, model training
  failure modes, email validation, and the Postgres helper functions.

## Getting started

See [QUICKSTART.md](QUICKSTART.md) for the fastest path to a running dashboard.

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp config/.env.example config/.env   # add your GEMINI_API_KEY
python src/generate_sample_data.py
python src/etl_pipeline.py
python src/train_ml_model.py
streamlit run streamlit_app/app.py
```

## Learning paths

- **Just want the dashboard?** Follow QUICKSTART.md top to bottom.
- **Interested in the ML?** Read `train_ml_model.py` and
  `explainability_shap.py`, then open the "Model Performance" and "Churn
  Predictions" dashboard pages.
- **Interested in the GenAI/agentic pieces?** Read
  `gemini_retention_engine.py` and `ai_copilot_agent.py`, set your
  `GEMINI_API_KEY`, and try the "Retention Campaigns" and "AI Copilot" pages.
- **Interested in data engineering?** Read `etl_pipeline.py` and
  `database_schemas.sql` for the Pandas → Parquet → star-schema flow.

## Extending to real data & production use

### 1. Ingest real customer data
```bash
cp config/column_mapping.example.json config/column_mapping.json
# edit config/column_mapping.json: map your CSV's column names to CloudData-Pulse's
python src/etl_pipeline.py --input data/raw/my_export.csv --mapping config/column_mapping.json
```
Missing optional columns get sensible defaults; missing required columns
(`customer_id`, `tenure_months`, `monthly_charges`, `total_charges`,
`contract`, `churn`) raise a clear error telling you what to map.

### 2. Load into a real Postgres warehouse
```bash
docker compose up -d postgres          # starts Postgres, auto-applies database_schemas.sql
pip install sqlalchemy psycopg2-binary
# set DATABASE_URL in config/.env (defaults match docker-compose.yml)
python src/postgres_loader.py --data data/processed/customers_clean.parquet
```
Safe to re-run — customers are upserted, service plans are deduped, and
each run adds a new dated snapshot to `fact_customer_activity` rather than
overwriting history. Every DB call retries with exponential backoff on
transient connection errors before failing.

### 3. Tune the model
```bash
python src/train_ml_model.py --tune --n_iter 50 --cv_folds 5
```
Runs `RandomizedSearchCV` over n_estimators, max_depth, learning_rate,
subsample, colsample_bytree, min_child_weight, gamma, and L1/L2
regularization, optimizing for ROC-AUC.

### 4. Send retention emails
```bash
cp config/.env.example config/.env    # fill in SMTP_* settings
python src/gemini_retention_engine.py --customer_id CUST-000123 --send --to customer@example.com --dry-run   # preview
python src/gemini_retention_engine.py --customer_id CUST-000123 --send --to customer@example.com              # actually send
```
Or use the "Send Email" section on the dashboard's Retention Campaigns page.

## Docker

```bash
docker compose up --build
```

This starts the Streamlit app on port 8501 and, optionally, a local Postgres
instance pre-loaded with the star schema from `database_schemas.sql`.

## Logging

Every script and the dashboard log through `src/logging_config.py`:

- Console output (also shown in `docker logs` / CI output).
- A rotating file at `logs/clouddata_pulse.log` (3 backups, 5 MB each).
- Level controlled by `LOG_LEVEL` in `config/.env` (default `INFO`).

## Security notes

- `config/.env` holds real secrets and is **git-ignored** — never commit it.
  Only `config/.env.example` (placeholder values) is tracked.
- If real credentials were ever committed to this repo's history, rotate them
  (regenerate the Gemini key, regenerate the SMTP app password) and scrub
  git history (e.g. `git filter-repo` or BFG Repo-Cleaner) before treating
  the repo as clean.

## Project layout

```
clouddata-pulse/
├── src/
│   ├── generate_sample_data.py
│   ├── column_mapping.py
│   ├── etl_pipeline.py
│   ├── train_ml_model.py
│   ├── explainability_shap.py
│   ├── gemini_retention_engine.py
│   ├── email_sender.py
│   ├── ai_copilot_agent.py
│   ├── postgres_loader.py
│   ├── logging_config.py
│   └── database_schemas.sql
├── streamlit_app/
│   └── app.py
├── config/
│   ├── .env.example
│   └── column_mapping.example.json
├── tests/
│   └── test_pipeline.py
├── requirements.txt
├── setup.py
├── Dockerfile
├── docker-compose.yml
├── pyrightconfig.json
├── .gitignore
├── README.md
├── QUICKSTART.md
├── SETUP_SUMMARY.md
├── CHANGELOG.md
└── PROJECT_MANIFEST.md
```

## Notes on the synthetic data

The dataset generated by `generate_sample_data.py` is entirely synthetic; it
is built from a hand-tuned logistic churn model so the resulting XGBoost
classifier has real signal to learn (ROC-AUC in the 0.85-0.93 range depending
on random seed), but no real customers are represented.

## License

MIT — use freely as a learning reference or a starting point for your own
retention-analytics project.
