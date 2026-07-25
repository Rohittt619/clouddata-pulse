"""Test suite for the CloudData-Pulse pipeline."""
import os
import sys
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from generate_sample_data import generate_customers
from etl_pipeline import clean_data, engineer_features, load_raw
from column_mapping import (
    apply_column_mapping,
    validate_and_fill_schema,
    load_mapping,
    load_and_map,
    SchemaValidationError,
)
from train_ml_model import encode_features, train, FEATURE_COLUMNS, TARGET_COLUMN
from email_sender import send_email, EmailSendError, EmailConfigError, _get_smtp_config
from postgres_loader import clean_record, build_dim_date_rows, _date_key


# ---------------------------------------------------------------------------
# generate_sample_data.py
# ---------------------------------------------------------------------------

def test_generate_customers_shape():
    df = generate_customers(n_customers=200, seed=1)
    assert len(df) == 200
    assert "churn" in df.columns


def test_generate_customers_reproducible_with_seed():
    df1 = generate_customers(n_customers=50, seed=7)
    df2 = generate_customers(n_customers=50, seed=7)
    pd.testing.assert_frame_equal(df1, df2)


def test_generate_customers_no_negative_charges():
    df = generate_customers(n_customers=300, seed=3)
    assert (df["monthly_charges"] >= 0).all()
    assert (df["total_charges"] >= 0).all()


# ---------------------------------------------------------------------------
# etl_pipeline.py
# ---------------------------------------------------------------------------

def test_clean_and_engineer():
    df = generate_customers(n_customers=200, seed=1)
    df = clean_data(df)
    df = engineer_features(df)
    assert "churn_flag" in df.columns
    assert df["churn_flag"].isin([0, 1]).all()
    assert (df["monthly_charges"] >= 0).all()


def test_new_engineered_features_present():
    df = generate_customers(n_customers=200, seed=1)
    df = clean_data(df)
    df = engineer_features(df)
    for col in [
        "charge_volatility", "usage_per_dollar", "num_addon_services",
        "is_new_customer", "low_satisfaction_flag",
    ]:
        assert col in df.columns


def test_clean_data_drops_duplicate_customer_ids():
    df = generate_customers(n_customers=10, seed=1)
    dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    assert len(dup) == 11
    cleaned = clean_data(dup)
    assert len(cleaned) == 10
    assert cleaned["customer_id"].is_unique


def test_clean_data_imputes_missing_numeric_values():
    df = generate_customers(n_customers=20, seed=1)
    df.loc[0, "monthly_charges"] = np.nan
    cleaned = clean_data(df)
    assert not cleaned["monthly_charges"].isna().any()


def test_engineer_features_handles_tiny_uniform_dataset():
    """A near-constant, tiny dataset shouldn't crash value_segment quantile binning."""
    df = generate_customers(n_customers=3, seed=1)
    df["monthly_charges"] = 50.0  # force a degenerate distribution
    df = clean_data(df)
    df = engineer_features(df)
    assert "value_segment" in df.columns
    assert not df["value_segment"].isna().any()


def test_load_raw_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_raw("data/raw/does_not_exist.csv")


# ---------------------------------------------------------------------------
# column_mapping.py
# ---------------------------------------------------------------------------

def test_column_mapping_renames_and_fills_defaults():
    raw = pd.DataFrame({
        "acct_id": ["A1", "A2"],
        "months_active": [5, 10],
        "mrr": [50.0, 60.0],
        "total_charges": [250.0, 600.0],
        "contract": ["Month-to-month", "Two year"],
        "churn": ["No", "Yes"],
    })
    mapping = {"acct_id": "customer_id", "months_active": "tenure_months", "mrr": "monthly_charges"}
    mapped = apply_column_mapping(raw, mapping)
    assert "customer_id" in mapped.columns
    filled = validate_and_fill_schema(mapped)
    assert "gender" in filled.columns  # optional column backfilled with default


def test_column_mapping_missing_required_column_raises():
    raw = pd.DataFrame({"acct_id": ["A1"], "mrr": [50.0]})
    with pytest.raises(SchemaValidationError):
        validate_and_fill_schema(raw)


def test_column_mapping_collision_detected():
    raw = pd.DataFrame({"contract_type": ["Month-to-month"], "contract": ["ignored"]})
    with pytest.raises(SchemaValidationError):
        apply_column_mapping(raw, {"contract_type": "contract"})


def test_load_mapping_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_mapping("config/does_not_exist.json")


def test_load_mapping_ignores_comment_keys(tmp_path):
    mapping_file = tmp_path / "mapping.json"
    mapping_file.write_text('{"_comment": "ignore me", "acct_id": "customer_id"}')
    mapping = load_mapping(str(mapping_file))
    assert mapping == {"acct_id": "customer_id"}


def test_load_and_map_end_to_end(tmp_path):
    csv_path = tmp_path / "raw.csv"
    pd.DataFrame({
        "acct_id": ["A1", "A2"],
        "tenure_months": [3, 20],
        "monthly_charges": [40.0, 90.0],
        "total_charges": [120.0, 1800.0],
        "contract": ["Month-to-month", "One year"],
        "churn": ["No", "No"],
    }).rename(columns={"acct_id": "acct_id"}).to_csv(csv_path, index=False)

    mapping_path = tmp_path / "mapping.json"
    mapping_path.write_text('{"acct_id": "customer_id"}')

    df = load_and_map(str(csv_path), str(mapping_path))
    assert "customer_id" in df.columns
    assert len(df) == 2


# ---------------------------------------------------------------------------
# train_ml_model.py
# ---------------------------------------------------------------------------

def _make_training_frame(n=300, seed=1):
    df = generate_customers(n_customers=n, seed=seed)
    df = clean_data(df)
    df = engineer_features(df)
    return df


def test_encode_features_returns_numeric_columns():
    df = _make_training_frame(n=50)
    available = [c for c in FEATURE_COLUMNS if c in df.columns]
    X = df[available]
    X_encoded, encoders = encode_features(X)
    obj_cols = X_encoded.select_dtypes(include=["object", "category"]).columns
    assert len(obj_cols) == 0
    assert len(encoders) > 0


def test_encode_features_unseen_category_maps_to_minus_one():
    df = _make_training_frame(n=50)
    available = [c for c in FEATURE_COLUMNS if c in df.columns]
    X = df[available]
    _, encoders = encode_features(X)

    unseen = X.iloc[[0]].copy()
    cat_col = next(iter(encoders.keys()))
    unseen[cat_col] = "___never_seen_category___"
    unseen_encoded, _ = encode_features(unseen, encoders=encoders)
    assert unseen_encoded[cat_col].iloc[0] == -1


def test_train_raises_on_missing_target_column():
    df = _make_training_frame(n=30).drop(columns=[TARGET_COLUMN])
    with pytest.raises(ValueError):
        train(df)


def test_train_raises_on_single_class_target():
    df = _make_training_frame(n=30)
    df[TARGET_COLUMN] = 0  # force a single class
    with pytest.raises(ValueError):
        train(df)


# ---------------------------------------------------------------------------
# email_sender.py
# ---------------------------------------------------------------------------

def test_send_email_dry_run_requires_no_smtp_config(monkeypatch):
    for var in ["SMTP_HOST", "SMTP_PORT", "SMTP_USERNAME", "SMTP_PASSWORD"]:
        monkeypatch.delenv(var, raising=False)
    result = send_email("someone@example.com", "Subject", "Body", dry_run=True)
    assert result["dry_run"] is True
    assert result["sent"] is False


def test_send_email_rejects_invalid_address():
    with pytest.raises(EmailSendError):
        send_email("not-an-email", "Subject", "Body", dry_run=True)


def test_send_email_missing_config_raises(monkeypatch):
    for var in ["SMTP_HOST", "SMTP_PORT", "SMTP_USERNAME", "SMTP_PASSWORD"]:
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(EmailConfigError):
        send_email("someone@example.com", "Subject", "Body", dry_run=False)


def test_get_smtp_config_rejects_non_integer_port(monkeypatch):
    monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("SMTP_PORT", "not-a-number")
    monkeypatch.setenv("SMTP_USERNAME", "user")
    monkeypatch.setenv("SMTP_PASSWORD", "pass")
    with pytest.raises(EmailConfigError):
        _get_smtp_config()


# ---------------------------------------------------------------------------
# postgres_loader.py (pure helper functions - no real DB needed)
# ---------------------------------------------------------------------------

def test_clean_record_converts_nan_and_nat_to_none():
    record = {"a": np.nan, "b": pd.NaT, "c": 5, "d": "ok"}
    cleaned = clean_record(record)
    assert cleaned["a"] is None
    assert cleaned["b"] is None
    assert cleaned["c"] == 5
    assert cleaned["d"] == "ok"


def test_build_dim_date_rows_dedupes_and_shapes_correctly():
    dates = [date(2024, 1, 1), date(2024, 1, 1), date(2024, 2, 15), pd.NaT]
    dim_date_df = build_dim_date_rows(dates)
    assert len(dim_date_df) == 2
    assert set(dim_date_df["date_key"]) == {20240101, 20240215}
    assert (dim_date_df["month_name"].isin(["January", "February"])).all()


def test_date_key_handles_nat():
    key = _date_key(pd.NaT)
    assert key == int(date.today().strftime("%Y%m%d"))


def test_date_key_handles_datetime():
    key = _date_key(datetime(2024, 3, 5))
    assert key == 20240305
