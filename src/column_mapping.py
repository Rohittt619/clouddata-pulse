"""
column_mapping.py
------------------
Lets the ETL pipeline ingest real customer CSVs that don't already match the
synthetic dataset's column names/shape. You provide a small JSON mapping file
(source column -> CloudData-Pulse column) plus can override defaults for any
optional columns your source data doesn't have.

See config/column_mapping.example.json for a template.

Usage (standalone check):
    python src/column_mapping.py --input data/raw/my_export.csv \
                                  --mapping config/column_mapping.json
"""

import argparse
import json
import os
import numpy as np
import pandas as pd

try:
    from logging_config import get_logger
except ImportError:  # pragma: no cover
    import sys
    sys.path.append(os.path.dirname(__file__))
    from logging_config import get_logger

logger = get_logger(__name__)

# Columns the rest of the pipeline (etl_pipeline.py, train_ml_model.py) hard-
# requires. Missing any of these with no default -> fail fast with a clear error.
REQUIRED_COLUMNS = [
    "customer_id",
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "contract",
    "churn",
]

# Optional columns: if missing after mapping, they're filled with these
# defaults so the pipeline still runs (features derived from them will just
# be less informative).
OPTIONAL_COLUMN_DEFAULTS = {
    "gender": "Unknown",
    "senior_citizen": 0,
    "partner": "No",
    "dependents": "No",
    "signup_date": pd.NaT,
    "payment_method": "Unknown",
    "internet_service": "Unknown",
    "online_security": "No internet service",
    "tech_support": "No internet service",
    "streaming_tv": "No internet service",
    "paperless_billing": "No",
    "num_support_tickets": 0,
    "avg_monthly_usage_gb": np.nan,
    "satisfaction_score": np.nan,
}

ALL_KNOWN_COLUMNS = set(REQUIRED_COLUMNS) | set(OPTIONAL_COLUMN_DEFAULTS)


class SchemaValidationError(ValueError):
    """Raised when a real-data source is missing required columns after mapping."""


def load_mapping(mapping_path: str) -> dict:
    """Load a {source_column: target_column} JSON mapping file."""
    if not mapping_path:
        return {}
    if not os.path.exists(mapping_path):
        raise FileNotFoundError(f"Column mapping file not found: {mapping_path}")
    try:
        with open(mapping_path, "r") as f:
            mapping = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"Column mapping file at {mapping_path} is not valid JSON: {e}") from e
    if not isinstance(mapping, dict):
        raise ValueError("Column mapping file must contain a top-level JSON object.")
    # Allow "_comment"-style keys in the JSON for human-readable docs without
    # treating them as real source->target column mappings.
    mapping = {k: v for k, v in mapping.items() if not k.startswith("_")}
    logger.debug("Loaded column mapping with %d entries from %s", len(mapping), mapping_path)
    return mapping


def apply_column_mapping(df: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    """Rename source columns to CloudData-Pulse's canonical schema."""
    df = df.copy()
    unknown_targets = [v for v in mapping.values() if v not in ALL_KNOWN_COLUMNS]
    if unknown_targets:
        raise SchemaValidationError(
            "Column mapping targets unrecognized CloudData-Pulse columns: "
            f"{unknown_targets}. Valid targets are: {sorted(ALL_KNOWN_COLUMNS)}"
        )
    missing_sources = [k for k in mapping if k not in df.columns]
    missing_required = [k for k in missing_sources if mapping[k] in REQUIRED_COLUMNS]
    if missing_required:
        raise SchemaValidationError(
            "Mapping references source column(s) not present in the input file, "
            f"and they map to REQUIRED columns: {missing_required}"
        )
    if missing_sources:
        # Optional target columns whose source isn't in this export - just skip
        # them; validate_and_fill_schema() will backfill defaults later.
        logger.info(
            "Skipping mapping for source column(s) not found in input "
            "(will use defaults instead): %s", missing_sources,
        )
        mapping = {k: v for k, v in mapping.items() if k not in missing_sources}

    # Guard against the rename producing duplicate column names, e.g. mapping
    # "contract_type" -> "contract" when a literal "contract" column already
    # exists unmapped. A silent duplicate would corrupt every downstream
    # single-column selection (df[col] returns a DataFrame, not a Series).
    unmapped_existing = [c for c in df.columns if c not in mapping]
    collisions = set(mapping.values()) & set(unmapped_existing)
    if collisions:
        raise SchemaValidationError(
            f"Column mapping would create duplicate column(s): {sorted(collisions)}. "
            "These target names already exist in the input file unmapped - "
            "rename or drop the source column(s) causing the collision."
        )

    df = df.rename(columns=mapping)
    logger.info("Applied column mapping: renamed %d column(s)", len(mapping))
    return df


def validate_and_fill_schema(df: pd.DataFrame, strict: bool = False) -> pd.DataFrame:
    """
    Ensure all columns the pipeline needs are present.
    - Required columns missing -> raises SchemaValidationError with a clear list.
    - Optional columns missing -> filled with sensible defaults (unless strict=True).

    Returns the validated/filled DataFrame.
    """
    df = df.copy()

    missing_required = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_required:
        raise SchemaValidationError(
            "Input data is missing required column(s): "
            f"{missing_required}. Map your source columns to these names via "
            "--mapping, e.g. {\"acct_id\": \"customer_id\"}."
        )

    missing_optional = [c for c in OPTIONAL_COLUMN_DEFAULTS if c not in df.columns]
    if missing_optional:
        if strict:
            raise SchemaValidationError(
                f"Strict mode: missing optional column(s): {missing_optional}"
            )
        for col in missing_optional:
            df[col] = OPTIONAL_COLUMN_DEFAULTS[col]
        logger.info(
            "Filled %d missing optional column(s) with defaults: %s",
            len(missing_optional), missing_optional,
        )

    if "signup_date" in df.columns:
        df["signup_date"] = pd.to_datetime(df["signup_date"], errors="coerce")

    return df


def load_and_map(input_path: str, mapping_path: str = None, strict: bool = False) -> pd.DataFrame:
    """One-shot helper: read CSV, apply mapping, validate/fill schema."""
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input CSV not found: {input_path}")
    df = pd.read_csv(input_path)
    mapping = load_mapping(mapping_path)
    if mapping:
        df = apply_column_mapping(df, mapping)
    df = validate_and_fill_schema(df, strict=strict)
    return df


def main():
    parser = argparse.ArgumentParser(
        description="Validate a real customer CSV against the CloudData-Pulse schema"
    )
    parser.add_argument("--input", required=True, help="Path to raw customer CSV")
    parser.add_argument("--mapping", default=None, help="Path to column mapping JSON")
    parser.add_argument("--strict", action="store_true", help="Fail on any missing optional column")
    args = parser.parse_args()

    try:
        df = load_and_map(args.input, args.mapping, strict=args.strict)
    except (FileNotFoundError, SchemaValidationError, ValueError) as e:
        logger.error("Schema validation failed: %s", e)
        raise SystemExit(1)

    logger.info("OK: %s rows validated against CloudData-Pulse schema.", f"{len(df):,}")
    print(f"OK: {len(df):,} rows validated against CloudData-Pulse schema.")
    print(f"Columns: {list(df.columns)}")


if __name__ == "__main__":
    main()
