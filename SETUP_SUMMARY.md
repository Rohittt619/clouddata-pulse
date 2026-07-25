# ✅ Setup Summary

## What this project is

CloudData-Pulse is a complete, runnable reference implementation of an
AI-native customer-retention platform: synthetic data → ETL/Parquet lakehouse
→ XGBoost churn model → SHAP explainability → Gemini-generated retention
campaigns → an agentic AI copilot → a 6-page Streamlit dashboard.

## Launch checklist

- [ ] Python 3.11+ installed
- [ ] Virtual environment created and activated
- [ ] `pip install -r requirements.txt` completed without errors
- [ ] `config/.env` created from `config/.env.example` (real secrets go only
      in `config/.env`, which is git-ignored)
- [ ] `GEMINI_API_KEY` added to `config/.env` (optional, needed for AI features)
- [ ] `python src/generate_sample_data.py` run successfully
- [ ] `python src/etl_pipeline.py` run successfully
- [ ] `python src/train_ml_model.py` run successfully (check ROC-AUC printed)
- [ ] `streamlit run streamlit_app/app.py` launches and opens in browser
- [ ] `pytest tests/` passes

## What gets created on disk as you go

```
data/raw/customers.csv                 ← after generate_sample_data.py
data/processed/customers_clean.parquet ← after etl_pipeline.py
models/xgb_churn_model.joblib          ← after train_ml_model.py
models/label_encoders.joblib           ← after train_ml_model.py
models/feature_columns.joblib          ← after train_ml_model.py
models/metrics.joblib                  ← after train_ml_model.py
logs/clouddata_pulse.log               ← as soon as any script runs
```

None of these are committed to git (see `.gitignore`).

## Expected performance

With the default 10,000-row synthetic dataset and default hyperparameters,
you should see approximately:

- ROC-AUC: 0.85 – 0.93
- Precision: 0.65 – 0.80
- Recall: 0.60 – 0.78
- ETL runtime: a few seconds
- Model training runtime: under a minute on a laptop CPU (default params);
  several minutes with `--tune`, depending on `--n_iter`/`--cv_folds`

Exact numbers vary with the random seed used in `generate_sample_data.py`.

## Recommended next steps after setup

1. Explore the **Overview** and **Customer Analytics** pages to get a feel
   for the dataset.
2. Open **Churn Predictions**, pick a high-risk customer, and read their
   SHAP explanation.
3. If you've set a Gemini key, go to **Retention Campaigns**, paste that
   customer's ID, and generate a personalized email.
4. Try the **AI Copilot** page with a question like *"Which 5 customers are
   most likely to churn?"* or *"What's the churn rate by contract type?"*
5. Check **Model Performance** for the global SHAP feature-importance chart.
6. Tail `logs/clouddata_pulse.log` while you use the dashboard to see what's
   happening behind each page.

## Extending the project

- Swap `generate_sample_data.py` for a real data source (point `etl_pipeline.py`
  at your own CSV/warehouse export via `--input`/`--mapping`).
- Wire `database_schemas.sql` into a real Postgres/Snowflake/BigQuery instance
  via the provided `docker-compose.yml` service; `postgres_loader.py` retries
  transient connection failures automatically.
- Run `train_ml_model.py --tune` for a hyperparameter-searched model instead
  of the fixed defaults.
- Add MLflow or a similar tracker around `train_ml_model.py` for experiment
  tracking across hyperparameter runs.
- Replace the manual JSON-schema prompting in `gemini_retention_engine.py`
  with structured-output mode if/when you upgrade the SDK.

See [CHANGELOG.md](CHANGELOG.md) for the full list of hardening changes
already applied (security, tuning, error handling, retries, tests, logging).
