"""
explainability_shap.py
------------------------
SHAP-based (TreeSHAP) explainability layer for the XGBoost churn model.
Produces global feature-importance summaries and per-customer local
explanations (top-N drivers of a churn prediction).
"""

import argparse
import os
import joblib
import numpy as np
import pandas as pd
import shap

from train_ml_model import FEATURE_COLUMNS, encode_features

try:
    from logging_config import get_logger
except ImportError:  # pragma: no cover
    import sys
    sys.path.append(os.path.dirname(__file__))
    from logging_config import get_logger

logger = get_logger(__name__)


def _to_scalar_float(x):
    """
    Robustly coerce a SHAP expected_value (or similar) to a plain float,
    regardless of whether the installed shap/xgboost version returns it as
    a numpy scalar, a list/array of per-class values, or - as seen with
    some shap/xgboost version combinations - a literal string like "[5E-1]"
    (XGBoost's internal text form of base_score leaking through unparsed).
    """
    if isinstance(x, str):
        cleaned = x.strip().strip("[]")
        parts = [p for p in cleaned.replace(",", " ").split() if p]
        if not parts:
            raise ValueError(f"Could not parse SHAP base value from string: {x!r}")
        # For a multi-class string like "[0.3, 0.7]", the positive class is last.
        return float(parts[-1])
    if isinstance(x, (list, np.ndarray)):
        arr = np.asarray(x).ravel()
        return float(arr[1]) if len(arr) > 1 else float(arr[0])
    return float(x)


MODEL_DIR = "models"
DATA_PATH = os.path.join("data", "processed", "customers_clean.parquet")

_REQUIRED_ARTIFACTS = ["xgb_churn_model.joblib", "label_encoders.joblib", "feature_columns.joblib"]


def load_artifacts(model_dir: str = MODEL_DIR):
    missing = [f for f in _REQUIRED_ARTIFACTS if not os.path.exists(os.path.join(model_dir, f))]
    if missing:
        raise FileNotFoundError(
            f"Missing model artifact(s) in {model_dir}/: {missing}. "
            "Run `python src/train_ml_model.py` first."
        )
    model = joblib.load(os.path.join(model_dir, "xgb_churn_model.joblib"))
    encoders = joblib.load(os.path.join(model_dir, "label_encoders.joblib"))
    feature_columns = joblib.load(
        os.path.join(model_dir, "feature_columns.joblib")
    )
    return model, encoders, feature_columns


class ChurnExplainer:
    """Wraps a fitted XGBoost model with a SHAP TreeExplainer."""

    def __init__(self, model_dir: str = MODEL_DIR):
        self.model, self.encoders, self.feature_columns = load_artifacts(
            model_dir
        )
        self.explainer = shap.TreeExplainer(self.model)
        logger.info("Loaded ChurnExplainer with %d feature(s) from %s", len(self.feature_columns), model_dir)

    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        missing_cols = [c for c in self.feature_columns if c not in df.columns]
        if missing_cols:
            raise ValueError(
                f"Input data is missing feature column(s) required by the model: {missing_cols}"
            )
        X = df[self.feature_columns].copy()
        X_encoded, _ = encode_features(X, encoders=self.encoders)
        return X_encoded

    def global_importance(
        self, df: pd.DataFrame, top_n: int = 10
    ) -> pd.DataFrame:
        X_encoded = self._prepare(df)
        shap_values = self.explainer.shap_values(X_encoded)

        # Safer list indexing with length verification
        if isinstance(shap_values, list):
            if len(shap_values) < 2:
                raise ValueError(
                    f"Expected 2-class SHAP values for binary classification, "
                    f"got {len(shap_values)} classes"
                )
            shap_values = shap_values[1]

        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        importance = (
            pd.DataFrame(
                {
                    "feature": self.feature_columns,
                    "mean_abs_shap": mean_abs_shap,
                }
            )
            .sort_values("mean_abs_shap", ascending=False)
            .reset_index(drop=True)
        )
        return importance.head(top_n)

    def explain_customer(self, row: pd.Series, top_n: int = 3) -> dict:
        """Return top-N SHAP drivers for a single customer row."""
        X_encoded = self._prepare(pd.DataFrame([row]))
        shap_vals = self.explainer.shap_values(X_encoded)

        # Safer list indexing with length verification
        if isinstance(shap_vals, list):
            if len(shap_vals) < 2:
                raise ValueError(
                    f"Expected 2-class SHAP values for binary classification, "
                    f"got {len(shap_vals)} classes"
                )
            shap_vals = shap_vals[1]

        shap_values = shap_vals[0]

        base_value = _to_scalar_float(self.explainer.expected_value)

        contributions = pd.DataFrame(
            {
                "feature": self.feature_columns,
                "value": row[self.feature_columns].values,
                "shap_value": shap_values,
            }
        )
        contributions["abs_shap"] = contributions["shap_value"].abs()
        top_drivers = contributions.sort_values(
            "abs_shap", ascending=False
        ).head(top_n)

        pred_proba = self.model.predict_proba(X_encoded)[0, 1]

        return {
            "customer_id": str(row.get("customer_id", "N/A")),
            "churn_probability": float(pred_proba),
            "base_value": float(base_value),
            "top_drivers": [
                {
                    "feature": str(r["feature"]),
                    "value": str(r["value"]),
                    "shap_value": float(r["shap_value"]),
                    "direction": (
                        "increases risk"
                        if r["shap_value"] > 0
                        else "decreases risk"
                    ),
                }
                for _, r in top_drivers.iterrows()
            ],
        }


# --- Singleton Caching Helper ---
_EXPLAINER_CACHE = None


def get_explainer(model_dir: str = MODEL_DIR) -> ChurnExplainer:
    """Singleton getter to prevent loading heavy model artifacts repeatedly."""
    global _EXPLAINER_CACHE
    if _EXPLAINER_CACHE is None:
        _EXPLAINER_CACHE = ChurnExplainer(model_dir=model_dir)
    return _EXPLAINER_CACHE


def main():
    parser = argparse.ArgumentParser(
        description="Generate SHAP explanations for churn predictions"
    )
    parser.add_argument("--data", type=str, default=DATA_PATH)
    parser.add_argument("--customer_id", type=str, default=None)
    parser.add_argument("--top_n", type=int, default=5)
    args = parser.parse_args()

    if not os.path.exists(args.data):
        logger.error("Processed data not found at %s", args.data)
        print(f"Error: processed data not found at {args.data}. Run `python src/etl_pipeline.py` first.")
        raise SystemExit(1)

    df = pd.read_parquet(args.data)

    try:
        explainer = get_explainer()
    except FileNotFoundError as e:
        logger.error(str(e))
        print(f"Error: {e}")
        raise SystemExit(1)

    print("=== Global Feature Importance (mean |SHAP|) ===")
    print(
        explainer.global_importance(df, top_n=args.top_n).to_string(
            index=False
        )
    )

    if args.customer_id:
        row = df[df["customer_id"] == args.customer_id]
        if row.empty:
            print(f"\nCustomer {args.customer_id} not found.")
            return
        result = explainer.explain_customer(row.iloc[0], top_n=3)
        print(f"\n=== Explanation for {result['customer_id']} ===")
        print(f"Churn probability: {result['churn_probability']:.2%}")
        for d in result["top_drivers"]:
            print(
                f"  - {d['feature']} = {d['value']}  ({d['direction']},"
                f" shap={d['shap_value']:.3f})"
            )


if __name__ == "__main__":
    main()