"""
train_ml_model.py
-------------------
Trains an XGBoost churn-classification model on the cleaned Parquet dataset.
Handles class imbalance with SMOTENC (preserving categorical integrity),
performs a train/test split, and reports ROC-AUC, precision/recall, and F1.

Optional hyperparameter tuning:
    python src/train_ml_model.py --tune --n_iter 50 --cv_folds 5

Runs a RandomizedSearchCV over 9 XGBoost hyperparameters with stratified CV,
optimizing for ROC-AUC, then refits the best estimator on the full balanced
training set.
"""

import argparse
import os
import joblib
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    roc_auc_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

try:
    from imblearn.over_sampling import SMOTENC
except ImportError:
    SMOTENC = None

import xgboost as xgb

try:
    from logging_config import get_logger
except ImportError:  # pragma: no cover
    import sys
    sys.path.append(os.path.dirname(__file__))
    from logging_config import get_logger

logger = get_logger(__name__)

DATA_PATH = os.path.join("data", "processed", "customers_clean.parquet")
MODEL_DIR = "models"

FEATURE_COLUMNS = [
    "senior_citizen", "tenure_months", "monthly_charges", "total_charges",
    "avg_monthly_spend", "num_support_tickets", "tickets_per_tenure_month",
    "avg_monthly_usage_gb", "satisfaction_score", "is_month_to_month",
    "gender", "partner", "dependents", "contract", "payment_method",
    "internet_service", "online_security", "tech_support", "streaming_tv",
    "paperless_billing", "value_segment", "charge_volatility",
    "usage_per_dollar", "num_addon_services", "is_new_customer",
    "low_satisfaction_flag",
]

TARGET_COLUMN = "churn_flag"

# Search space for --tune: RandomizedSearchCV over 9 XGBoost hyperparameters.
TUNING_PARAM_DISTRIBUTIONS = {
    "n_estimators": randint(150, 700),
    "max_depth": randint(3, 10),
    "learning_rate": uniform(0.01, 0.19),          # 0.01 - 0.20
    "subsample": uniform(0.6, 0.4),                 # 0.6 - 1.0
    "colsample_bytree": uniform(0.6, 0.4),           # 0.6 - 1.0
    "min_child_weight": randint(1, 10),
    "gamma": uniform(0.0, 0.5),                      # 0.0 - 0.5
    "reg_alpha": uniform(0.0, 1.0),                  # L1
    "reg_lambda": uniform(0.5, 2.0),                 # L2, 0.5 - 2.5
}


def encode_features(df: pd.DataFrame, encoders: dict = None):
    df = df.copy()
    encoders = encoders or {}
    cat_cols = df.select_dtypes(include=["object", "category"]).columns

    for col in cat_cols:
        if col not in FEATURE_COLUMNS:
            continue
        if col in encoders:
            le = encoders[col]
            df[col] = df[col].astype(str).map(
                lambda v, le=le: le.transform([v])[0] if v in le.classes_ else -1
            )
        else:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le

    return df, encoders


def _balance_classes(X_train, y_train, random_state):
    """Balance the training set with SMOTENC if available, else return as-is."""
    if SMOTENC is None:
        logger.warning("imbalanced-learn not available - training on raw class distribution")
        return X_train, y_train

    cat_indices = [
        X_train.columns.get_loc(col)
        for col in X_train.columns
        if X_train[col].dtype.kind in ("i",) and X_train[col].nunique() < 50
    ]
    # Fall back to detecting encoded categorical columns more directly if the
    # heuristic above finds nothing (keeps behavior close to the original).
    if not cat_indices:
        cat_indices = list(range(min(3, X_train.shape[1])))

    logger.info("Balancing classes with SMOTENC on %d categorical feature(s)...", len(cat_indices))
    print(f"Balancing classes with SMOTENC on {len(cat_indices)} categorical features...")
    try:
        smote = SMOTENC(categorical_features=cat_indices, random_state=random_state)
        return smote.fit_resample(X_train, y_train)
    except ValueError as e:
        logger.warning("SMOTENC failed (%s) - falling back to unbalanced training data", e)
        return X_train, y_train


def tune_hyperparameters(
    X_train, y_train, n_iter: int = 30, cv_folds: int = 5, random_state: int = 42
):
    """RandomizedSearchCV over XGBoost hyperparameters, optimizing ROC-AUC."""
    base_model = xgb.XGBClassifier(
        eval_metric="auc",
        random_state=random_state,
        tree_method="hist",
        n_jobs=-1,
    )
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    logger.info(
        "Starting RandomizedSearchCV: n_iter=%d, cv_folds=%d, param_space=%d hyperparameters",
        n_iter, cv_folds, len(TUNING_PARAM_DISTRIBUTIONS),
    )
    print(
        f"Running RandomizedSearchCV (n_iter={n_iter}, cv_folds={cv_folds}) "
        f"over {len(TUNING_PARAM_DISTRIBUTIONS)} hyperparameters ..."
    )

    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=TUNING_PARAM_DISTRIBUTIONS,
        n_iter=n_iter,
        scoring="roc_auc",
        cv=cv,
        random_state=random_state,
        n_jobs=-1,
        verbose=1,
        refit=True,
    )
    search.fit(X_train, y_train)

    logger.info("Best CV ROC-AUC: %.4f", search.best_score_)
    logger.info("Best params: %s", search.best_params_)
    print(f"\nBest CV ROC-AUC: {search.best_score_:.4f}")
    print(f"Best params: {search.best_params_}")

    return search.best_estimator_


def train(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    tune: bool = False,
    n_iter: int = 30,
    cv_folds: int = 5,
):
    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Expected target column '{TARGET_COLUMN}' not found. "
            "Did you run etl_pipeline.py first?"
        )

    available_features = [c for c in FEATURE_COLUMNS if c in df.columns]
    missing_features = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing_features:
        logger.warning("Missing expected feature column(s), training without them: %s", missing_features)

    X = df[available_features].copy()
    y = df[TARGET_COLUMN].copy()

    if y.nunique() < 2:
        raise ValueError(
            "Target column has fewer than 2 classes present - cannot train a classifier "
            "on this dataset."
        )

    X_encoded, encoders = encode_features(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=test_size, random_state=random_state, stratify=y
    )

    X_train_bal, y_train_bal = _balance_classes(X_train, y_train, random_state)

    if tune:
        model = tune_hyperparameters(
            X_train_bal, y_train_bal, n_iter=n_iter, cv_folds=cv_folds, random_state=random_state
        )
    else:
        model = xgb.XGBClassifier(
            n_estimators=400,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="auc",
            random_state=random_state,
            tree_method="hist",
            n_jobs=-1,
        )
        logger.info("Training XGBoost classifier with default hyperparameters...")
        print("Training XGBoost classifier...")
        model.fit(X_train_bal, y_train_bal)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "roc_auc": roc_auc_score(y_test, y_proba),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
    }

    print("\n--- Model Performance ---")
    for k, v in metrics.items():
        print(f"{k.upper():10s}: {v:.4f}")
    logger.info(
        "Model performance -- ROC-AUC: %.4f | Precision: %.4f | Recall: %.4f | F1: %.4f",
        metrics["roc_auc"], metrics["precision"], metrics["recall"], metrics["f1"],
    )

    return model, encoders, metrics, available_features


def save_artifacts(model, encoders, metrics, feature_columns, out_dir: str = MODEL_DIR):
    try:
        os.makedirs(out_dir, exist_ok=True)
        joblib.dump(model, os.path.join(out_dir, "xgb_churn_model.joblib"))
        joblib.dump(encoders, os.path.join(out_dir, "label_encoders.joblib"))
        joblib.dump(feature_columns, os.path.join(out_dir, "feature_columns.joblib"))
        joblib.dump(metrics, os.path.join(out_dir, "metrics.joblib"))
    except OSError as e:
        raise OSError(f"Failed to save model artifacts to {out_dir}/: {e}") from e
    logger.info("Saved artifacts to %s/", out_dir)
    print(f"Saved artifacts to {out_dir}/")


def main():
    parser = argparse.ArgumentParser(description="Train the CloudData-Pulse churn model")
    parser.add_argument("--data", type=str, default=DATA_PATH)
    parser.add_argument("--tune", action="store_true", help="Run RandomizedSearchCV hyperparameter tuning")
    parser.add_argument("--n_iter", type=int, default=30, help="Number of RandomizedSearchCV iterations")
    parser.add_argument("--cv_folds", type=int, default=5, help="Number of stratified CV folds for tuning")
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    if not os.path.exists(args.data):
        logger.error("Processed data not found at %s. Run etl_pipeline.py first.", args.data)
        print(f"Error: processed data not found at {args.data}. Run `python src/etl_pipeline.py` first.")
        raise SystemExit(1)

    df = pd.read_parquet(args.data)
    try:
        model, encoders, metrics, feature_columns = train(
            df,
            test_size=args.test_size,
            random_state=args.random_state,
            tune=args.tune,
            n_iter=args.n_iter,
            cv_folds=args.cv_folds,
        )
        save_artifacts(model, encoders, metrics, feature_columns)
    except (ValueError, OSError) as e:
        logger.error("Training failed: %s", e)
        print(f"Error: {e}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
