# Changelog

## Production-hardening pass

Applied after the initial code review. Summary of what changed and why.

### 🔴 Security (done first, by the project owner)
- Real Gemini API key and Gmail app password were previously committed in
  `config/.env`. That file has been removed from the tracked project;
  `config/.env.example` (placeholder values only) is committed instead, and
  `config/.env` is listed in `.gitignore`.
- **Action required if this repo has git history with the old `.env`:**
  rotate both credentials (new Gemini key, new Gmail app password) and scrub
  them from git history — a `.gitignore` entry alone does not remove
  secrets already committed in past commits.

### ⚙️ Hyperparameter tuning
- `src/train_ml_model.py` now supports `--tune [--n_iter N] [--cv_folds K]`,
  running `RandomizedSearchCV` over 9 XGBoost hyperparameters
  (`n_estimators`, `max_depth`, `learning_rate`, `subsample`,
  `colsample_bytree`, `min_child_weight`, `gamma`, `reg_alpha`, `reg_lambda`)
  with stratified K-fold CV, optimizing ROC-AUC. Previously this flag was
  documented in the README but not implemented.

### 🛡️ Error handling
- `etl_pipeline.py`, `column_mapping.py`, `train_ml_model.py`,
  `explainability_shap.py`, `gemini_retention_engine.py`, `email_sender.py`
  now validate inputs up front (missing files, empty CSVs, missing model
  artifacts, invalid email addresses, non-integer SMTP ports, single-class
  training targets) and raise/report clear, actionable error messages
  instead of raw tracebacks.
- `streamlit_app/app.py` wraps every page's risky calls (model scoring, SHAP
  explanation, Gemini calls, email sending) in targeted `except` blocks so
  the dashboard shows a readable error banner instead of crashing.
- `gemini_retention_engine.py` gained a real CLI (`--customer_id`, `--send`,
  `--to`, `--dry-run`) — the README documented this usage, but the function
  wasn't previously wired up to `argparse`.
- `ai_copilot_agent.py`'s tool-calling loop is now bounded
  (`MAX_TOOL_CALL_ROUNDS`) so a misbehaving model response can't loop forever.

### 🔁 Database retry logic
- `postgres_loader.py` wraps engine connection and every write/read
  operation (`apply_schema`, `upsert_dim_customer`,
  `get_or_create_dim_service_plan`, `load_dim_date`,
  `load_fact_customer_activity`) with `tenacity`-based exponential-backoff
  retries (4 attempts, 1–10s backoff) on transient `OperationalError` /
  `DBAPIError` / connection failures — useful when the Postgres container is
  still starting up or a network blip occurs mid-load.
- `get_engine()` now does an immediate `SELECT 1` connectivity check (also
  retried) so failures surface early with a clear message rather than on the
  first real write.

### 🧪 Expanded tests
- `tests/test_pipeline.py` grew from 5 to 25+ tests, covering:
  - data generation reproducibility and value bounds
  - duplicate/missing-value cleaning edge cases
  - a degenerate (near-constant) dataset that previously could crash
    `value_segment` quantile binning
  - column-mapping error paths (missing file, bad JSON comments, full
    load-and-map round trip)
  - `train_ml_model.py` failure modes (missing target column, single-class
    target, unseen categorical values at inference time)
  - `email_sender.py` validation (invalid address, missing config,
    non-integer port)
  - `postgres_loader.py` pure helper functions (`clean_record`,
    `build_dim_date_rows`, `_date_key`) — no real database required.

### 📝 Logging
- New `src/logging_config.py`: a shared logger factory used by every module.
  Logs go to the console and to a rotating file at
  `logs/clouddata_pulse.log` (5 MB × 3 backups). Level is configurable via
  `LOG_LEVEL` in `config/.env` (default `INFO`).
- Key pipeline steps (rows cleaned, columns imputed, model metrics, Gemini
  calls, email sends, DB retries) now emit structured log lines in addition
  to the existing `print()` output used for interactive CLI runs.

### Other small fixes bundled in
- `.gitignore` added (excludes `config/.env`, generated `data/`/`models/`,
  `logs/`, venvs, caches).
- `Dockerfile` added (multi-stage build referenced by `docker-compose.yml`
  but missing from the original file set).
- `setup.py` version bumped to `1.1.0` and `tenacity` added as a dependency.
