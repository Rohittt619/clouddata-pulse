"""
etl_pipeline.py
----------------
Vectorized Pandas ETL pipeline that cleans raw customer data, engineers
features, and writes a compressed Parquet "lakehouse" table.

Usage:
    python src/etl_pipeline.py --input data/raw/customers.csv \
                                --output data/processed/customers_clean.parquet
"""

import argparse
import os
import time
import numpy as np
import pandas as pd

from column_mapping import load_mapping, apply_column_mapping, validate_and_fill_schema, SchemaValidationError

try:
    from logging_config import get_logger
except ImportError:  # pragma: no cover
    import sys
    sys.path.append(os.path.dirname(__file__))
    from logging_config import get_logger

logger = get_logger(__name__)

RAW_PATH = os.path.join("data", "raw", "customers.csv")
PROCESSED_PATH = os.path.join("data", "processed", "customers_clean.parquet")

REQUIRED_NUMERIC_COLUMNS = ["monthly_charges", "total_charges", "tenure_months"]


def load_raw(path: str, mapping_path: str = None, strict: bool = False) -> pd.DataFrame:
    """
    Load raw customer data. If mapping_path is given, source columns are
    renamed to CloudData-Pulse's canonical schema first (see column_mapping.py),
    which lets this pipeline ingest real customer exports, not just the
    synthetic generator's output. Missing optional columns are auto-filled;
    missing required columns raise a clear SchemaValidationError.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Raw input file not found: {path}. "
            "Run `python src/generate_sample_data.py` first, or pass --input."
        )

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as e:
        raise ValueError(f"Input file {path} is empty.") from e
    except pd.errors.ParserError as e:
        raise ValueError(f"Input file {path} could not be parsed as CSV: {e}") from e

    if df.empty:
        raise ValueError(f"Input file {path} contains no rows.")

    mapping = load_mapping(mapping_path) if mapping_path else {}
    if mapping:
        df = apply_column_mapping(df, mapping)

    df = validate_and_fill_schema(df, strict=strict)

    if "signup_date" in df.columns:
        df["signup_date"] = pd.to_datetime(df["signup_date"], errors="coerce")

    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    before = len(df)
    # Drop exact duplicates
    df = df.drop_duplicates(subset="customer_id")
    dropped = before - len(df)
    if dropped:
        logger.info("Dropped %d duplicate customer_id row(s)", dropped)

    # Fix negative / impossible values
    df["monthly_charges"] = df["monthly_charges"].clip(lower=0)
    df["total_charges"] = df["total_charges"].clip(lower=0)
    df["tenure_months"] = df["tenure_months"].clip(lower=0)

    # Impute missing numeric values with median (vectorized)
    numeric_cols = ["monthly_charges", "total_charges", "avg_monthly_usage_gb", "satisfaction_score"]
    for col in numeric_cols:
        if col in df.columns and df[col].isna().any():
            n_missing = int(df[col].isna().sum())
            df[col] = df[col].fillna(df[col].median())
            logger.info("Imputed %d missing value(s) in '%s' with the column median", n_missing, col)

    # Standardize categorical text
    cat_cols = df.select_dtypes(include="object").columns
    for col in cat_cols:
        if col != "customer_id":
            df[col] = df[col].astype(str).str.strip()

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Average revenue per tenure month (avoid div by zero)
    df["avg_monthly_spend"] = np.where(
        df["tenure_months"] > 0, df["total_charges"] / df["tenure_months"], df["monthly_charges"]
    )

    # Tenure buckets
    df["tenure_bucket"] = pd.cut(
        df["tenure_months"],
        bins=[-1, 6, 12, 24, 48, 1000],
        labels=["0-6mo", "6-12mo", "1-2yr", "2-4yr", "4yr+"],
    )

    # High-risk contract flag
    df["is_month_to_month"] = (df["contract"] == "Month-to-month").astype(int)

    # Support burden ratio
    df["tickets_per_tenure_month"] = df["num_support_tickets"] / (df["tenure_months"] + 1)

    # Value segment (quartile of monthly charges)
    try:
        df["value_segment"] = pd.qcut(
            df["monthly_charges"], q=4, labels=["Low", "Mid", "High", "Premium"], duplicates="drop"
        )
    except ValueError:
        # Not enough distinct values to form 4 quantile bins (e.g. a tiny or
        # near-constant sample) - fall back to a single segment rather than crash.
        logger.warning(
            "Could not compute 4 distinct value_segment quantiles (dataset too small "
            "or too uniform) - assigning all rows to 'Mid'."
        )
        df["value_segment"] = "Mid"

    # --- Additional engineered features ---

    # Charge volatility: how far current monthly rate has drifted from the
    # customer's own lifetime average - spikes often precede churn.
    df["charge_volatility"] = np.where(
        df["avg_monthly_spend"] > 0,
        (df["monthly_charges"] - df["avg_monthly_spend"]) / df["avg_monthly_spend"],
        0.0,
    )

    # Usage-to-spend efficiency: GB delivered per dollar billed (if usage data present)
    if "avg_monthly_usage_gb" in df.columns:
        df["usage_per_dollar"] = np.where(
            df["monthly_charges"] > 0,
            df["avg_monthly_usage_gb"].fillna(0) / df["monthly_charges"],
            0.0,
        )

    # Service adoption count: how many "sticky" add-on services the customer has
    addon_cols = [c for c in ["online_security", "tech_support", "streaming_tv"] if c in df.columns]
    if addon_cols:
        df["num_addon_services"] = sum((df[c] == "Yes").astype(int) for c in addon_cols)

    # New-customer flag: highest-risk window per the synthetic churn model (<=3 months)
    df["is_new_customer"] = (df["tenure_months"] <= 3).astype(int)

    # Satisfaction-to-tickets mismatch: low satisfaction despite few tickets can
    # signal silent dissatisfaction that support-ticket-based features miss.
    if "satisfaction_score" in df.columns:
        df["low_satisfaction_flag"] = (df["satisfaction_score"] <= 2).astype(int)

    # Binary target
    if "churn" not in df.columns:
        raise SchemaValidationError("Expected a 'churn' column to derive 'churn_flag' from.")
    df["churn_flag"] = (df["churn"] == "Yes").astype(int)

    return df


def optimize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast numeric dtypes to reduce memory footprint before writing Parquet."""
    df = df.copy()
    for col in df.select_dtypes(include=["int64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="integer")
    for col in df.select_dtypes(include=["float64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="float")
    for col in df.select_dtypes(include="object").columns:
        if col != "customer_id" and df[col].nunique() / max(len(df), 1) < 0.5:
            df[col] = df[col].astype("category")
    return df


def run_pipeline(
    input_path: str = RAW_PATH,
    output_path: str = PROCESSED_PATH,
    mapping_path: str = None,
    strict: bool = False,
) -> pd.DataFrame:
    start = time.time()

    logger.info("[1/4] Loading raw data from %s ...", input_path)
    print(f"[1/4] Loading raw data from {input_path} ...")
    if mapping_path:
        logger.info("Applying column mapping: %s", mapping_path)
        print(f"       Applying column mapping: {mapping_path}")
    df = load_raw(input_path, mapping_path=mapping_path, strict=strict)
    raw_memory_mb = df.memory_usage(deep=True).sum() / 1e6

    logger.info("[2/4] Cleaning data ...")
    print("[2/4] Cleaning data ...")
    df = clean_data(df)

    logger.info("[3/4] Engineering features ...")
    print("[3/4] Engineering features ...")
    df = engineer_features(df)
    df = optimize_dtypes(df)

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    logger.info("[4/4] Writing Parquet -> %s", output_path)
    print(f"[4/4] Writing Parquet -> {output_path}")
    try:
        df.to_parquet(output_path, index=False, compression="snappy")
    except OSError as e:
        raise OSError(
            f"Failed to write output Parquet file to {output_path}: {e}. "
            "Check that the directory is writable and there is free disk space."
        ) from e

    processed_memory_mb = df.memory_usage(deep=True).sum() / 1e6
    elapsed = time.time() - start

    csv_size_mb = os.path.getsize(input_path) / 1e6 if os.path.exists(input_path) else 0
    parquet_size_mb = os.path.getsize(output_path) / 1e6

    summary_lines = [
        "--- ETL Summary ---",
        f"Rows processed:        {len(df):,}",
        f"Raw in-memory size:    {raw_memory_mb:.2f} MB",
        f"Processed in-mem size: {processed_memory_mb:.2f} MB",
        f"CSV file size:         {csv_size_mb:.2f} MB",
        f"Parquet file size:     {parquet_size_mb:.2f} MB",
    ]
    if csv_size_mb > 0:
        summary_lines.append(f"Compression ratio:     {(1 - parquet_size_mb / csv_size_mb):.1%} smaller")
    summary_lines.append(f"Elapsed time:          {elapsed:.2f}s")

    print("\n" + "\n".join(summary_lines))
    logger.info("ETL complete: %d rows in %.2fs", len(df), elapsed)

    return df


def main():
    parser = argparse.ArgumentParser(description="Run the CloudData-Pulse ETL pipeline")
    parser.add_argument("--input", type=str, default=RAW_PATH)
    parser.add_argument("--output", type=str, default=PROCESSED_PATH)
    parser.add_argument(
        "--mapping", type=str, default=None,
        help="Path to a column-mapping JSON (see config/column_mapping.example.json) "
             "for ingesting real customer data with different column names.",
    )
    parser.add_argument(
        "--strict", action="store_true",
        help="Fail if any optional column is missing after mapping, instead of filling defaults.",
    )
    args = parser.parse_args()

    try:
        run_pipeline(args.input, args.output, mapping_path=args.mapping, strict=args.strict)
    except (FileNotFoundError, ValueError, SchemaValidationError, OSError) as e:
        logger.error("ETL pipeline failed: %s", e)
        print(f"Error: {e}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
