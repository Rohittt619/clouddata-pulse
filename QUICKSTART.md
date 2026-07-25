# 🚀 QUICKSTART

Get CloudData-Pulse running in about 5 minutes.

## 0. Prerequisites

- Python 3.11+
- (Optional, for the AI features) a Google Gemini API key from
  https://aistudio.google.com/app/apikey

## 1. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
# venv\Scripts\activate         # Windows
```

## 2. Install dependencies

```bash
pip install -r requirements.txt
```

## 3. Configure your API key (optional but recommended)

```bash
cp config/.env.example config/.env
```

Open `config/.env` and set:

```
GEMINI_API_KEY=your_actual_key_here
```

Without this key, the dashboard and pipeline still work — you just won't be
able to generate retention emails or use the AI Copilot chat.

`config/.env` is git-ignored, so your real key never gets committed. Never
put real secrets in `config/.env.example` — that file is tracked in version
control.

## 4. Generate sample data

```bash
python src/generate_sample_data.py
```

This writes `data/raw/customers.csv` (10,000 synthetic customers by default).

## 5. Run the ETL pipeline

```bash
python src/etl_pipeline.py
```

This cleans the data, engineers features, and writes
`data/processed/customers_clean.parquet`.

## 6. Train the ML model

```bash
python src/train_ml_model.py
```

This trains an XGBoost classifier (with SMOTE balancing) and saves it plus
its encoders to `models/`. You should see ROC-AUC, precision, recall, and F1
printed to the console.

Want a better model? Add `--tune` to run hyperparameter search instead of
the default fixed parameters (takes longer):

```bash
python src/train_ml_model.py --tune --n_iter 30 --cv_folds 5
```

## 7. Launch the dashboard

```bash
streamlit run streamlit_app/app.py
```

Open http://localhost:8501 in your browser.

## 8. Run the tests (optional, good sanity check)

```bash
pytest tests/
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: xgboost` (or shap, imblearn, tenacity, etc.) | Re-run `pip install -r requirements.txt` inside the activated venv |
| Dashboard shows "No processed data found" | Run steps 4 and 5 again |
| Dashboard shows "Train the model first" | Run step 6 |
| Retention Campaigns / AI Copilot pages say the API key isn't set | Double-check `config/.env` has `GEMINI_API_KEY=...` with no quotes |
| `google.api_core.exceptions.PermissionDenied` | Your API key is invalid or the Gemini API isn't enabled for your project |
| SHAP explanation is slow on first run | TreeExplainer builds a background dataset the first time; subsequent calls are much faster |
| `postgres_loader.py` fails with a connection error | Make sure `docker compose up -d postgres` is running and `DATABASE_URL` in `config/.env` matches its credentials. The loader retries 4x with backoff before giving up. |
| `gemini_retention_engine.py --send` fails with missing SMTP settings | Fill in `SMTP_*` in `config/.env` (see `config/.env.example`), or add `--dry-run` to preview without sending |
| Want more detail on what's happening under the hood | Check `logs/clouddata_pulse.log`, or set `LOG_LEVEL=DEBUG` in `config/.env` |

See the README's "Extending to real data & production use" section for
details on real-data ingestion, Postgres loading, hyperparameter tuning,
and email delivery.

## One-liner (all steps)

```bash
python -m venv venv && source venv/bin/activate && \
pip install -r requirements.txt && \
cp config/.env.example config/.env && \
python src/generate_sample_data.py && \
python src/etl_pipeline.py && \
python src/train_ml_model.py && \
streamlit run streamlit_app/app.py
```

(Remember to add your `GEMINI_API_KEY` to `config/.env` before or after this
runs — the dashboard will pick it up on the next restart.)
