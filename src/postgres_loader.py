"""
postgres_loader.py
--------------------
Loads processed customer data and syncs facts/dimensions into PostgreSQL.

Network resilience: connecting to (or writing into) a real Postgres instance
can transiently fail (container still starting, brief network blip, etc.).
The engine-creation and write helpers below retry with exponential backoff
via `tenacity` before giving up.
"""

import argparse
from datetime import date, datetime
import os
import sys

import numpy as np
import pandas as pd
from dotenv import load_dotenv

try:
    from sqlalchemy import create_engine, text
    from sqlalchemy.exc import OperationalError, DBAPIError
except ImportError:  # pragma: no cover
    create_engine = None
    text = None
    OperationalError = DBAPIError = Exception

try:
    from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
except ImportError:  # pragma: no cover
    # Minimal no-op fallback so the module still imports if tenacity isn't
    # installed yet - retries simply won't happen.
    def retry(*a, **k):
        def _decorator(fn):
            return fn
        return _decorator

    def stop_after_attempt(*a, **k):
        return None

    def wait_exponential(*a, **k):
        return None

    def retry_if_exception_type(*a, **k):
        return None

try:
    from logging_config import get_logger
except ImportError:  # pragma: no cover
    sys.path.append(os.path.dirname(__file__))
    from logging_config import get_logger

logger = get_logger(__name__)

load_dotenv(os.path.join("config", ".env"))

DATA_PATH = os.path.join("data", "processed", "customers_clean.parquet")
SCHEMA_SQL_PATH = os.path.join("src", "database_schemas.sql")

_RETRYABLE_EXCEPTIONS = (OperationalError, DBAPIError, ConnectionError, TimeoutError)
_RETRY_ATTEMPTS = 4
_RETRY_WAIT_MIN_SECONDS = 1
_RETRY_WAIT_MAX_SECONDS = 10


class PostgresLoaderError(RuntimeError):
    pass


def _log_retry(retry_state):
    exc = retry_state.outcome.exception()
    logger.warning(
        "Postgres operation failed (attempt %d/%d): %s - retrying in %.1fs ...",
        retry_state.attempt_number, _RETRY_ATTEMPTS, exc,
        retry_state.next_action.sleep if retry_state.next_action else 0,
    )


def get_engine():
    if create_engine is None:
        raise ImportError(
            "sqlalchemy/psycopg2-binary are not installed. Run: "
            "pip install sqlalchemy psycopg2-binary"
        )
    db_url = os.environ.get("DATABASE_URL")
    if not db_url:
        raise PostgresLoaderError(
            "DATABASE_URL not set. Add it to config/.env, e.g.:\n"
            "  DATABASE_URL=postgresql://cdp_user:cdp_password@localhost:5432/clouddata_pulse"
        )
    engine = create_engine(db_url, pool_pre_ping=True)
    _verify_connection(engine)
    return engine


@retry(
    retry=retry_if_exception_type(_RETRYABLE_EXCEPTIONS),
    stop=stop_after_attempt(_RETRY_ATTEMPTS),
    wait=wait_exponential(multiplier=_RETRY_WAIT_MIN_SECONDS, max=_RETRY_WAIT_MAX_SECONDS),
    before_sleep=_log_retry,
    reraise=True,
)
def _verify_connection(engine):
    """Fail fast (with retries) if the DB isn't reachable yet, e.g. container still starting."""
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
    logger.info("Connected to Postgres successfully")


@retry(
    retry=retry_if_exception_type(_RETRYABLE_EXCEPTIONS),
    stop=stop_after_attempt(_RETRY_ATTEMPTS),
    wait=wait_exponential(multiplier=_RETRY_WAIT_MIN_SECONDS, max=_RETRY_WAIT_MAX_SECONDS),
    before_sleep=_log_retry,
    reraise=True,
)
def apply_schema(engine, schema_path: str = SCHEMA_SQL_PATH):
    """Run database_schemas.sql against target DB safely."""
    if not os.path.exists(schema_path):
        raise PostgresLoaderError(f"Schema file not found: {schema_path}")

    with open(schema_path, "r") as f:
        sql = f.read()

    statements = [
        s.strip()
        for s in sql.split(";")
        if s.strip()
        and not all(
            line.strip().startswith("--")
            for line in s.strip().splitlines()
            if line.strip()
        )
    ]

    with engine.begin() as conn:
        for statement in statements:
            conn.execute(text(statement))
    logger.info("Applied schema from %s (%d statements)", schema_path, len(statements))
    print(f"[postgres_loader] Applied schema from {schema_path}")


def _date_key(d) -> int:
    if pd.isna(d):
        d = date.today()
    if isinstance(d, (pd.Timestamp, datetime)):
        d = d.date()
    return int(d.strftime("%Y%m%d"))


def _to_date(d):
    if isinstance(d, (pd.Timestamp, datetime)):
        return d.date()
    return d


def build_dim_date_rows(dates) -> pd.DataFrame:
    normalized = [_to_date(d) for d in dates if pd.notna(d)]
    unique_dates = sorted(set(normalized))
    rows = []
    for d in unique_dates:
        rows.append(
            {
                "date_key": int(d.strftime("%Y%m%d")),
                "full_date": d,
                "year": d.year,
                "quarter": (d.month - 1) // 3 + 1,
                "month": d.month,
                "month_name": d.strftime("%B"),
                "day_of_week": d.strftime("%A"),
            }
        )
    return pd.DataFrame(rows)


def clean_record(d: dict) -> dict:
    """Helper to ensure NaNs, NaTs, and numpy types become pure Python None / native values."""
    cleaned = {}
    for k, v in d.items():
        if pd.isna(v) or v is np.nan:
            cleaned[k] = None
        else:
            cleaned[k] = v
    return cleaned


@retry(
    retry=retry_if_exception_type(_RETRYABLE_EXCEPTIONS),
    stop=stop_after_attempt(_RETRY_ATTEMPTS),
    wait=wait_exponential(multiplier=_RETRY_WAIT_MIN_SECONDS, max=_RETRY_WAIT_MAX_SECONDS),
    before_sleep=_log_retry,
    reraise=True,
)
def upsert_dim_customer(engine, df: pd.DataFrame) -> dict:
    """Upsert customers on customer_id; returns {customer_id: customer_key}."""
    cols = [
        "customer_id",
        "gender",
        "senior_citizen",
        "partner",
        "dependents",
        "signup_date",
        "contract",
        "payment_method",
        "internet_service",
        "value_segment",
    ]
    payload = df[[c for c in cols if c in df.columns]].copy()

    if "senior_citizen" in payload.columns:
        payload["senior_citizen"] = payload["senior_citizen"].astype(bool)
    else:
        payload["senior_citizen"] = False

    if "signup_date" in payload.columns:
        payload["signup_date"] = pd.to_datetime(
            payload["signup_date"], errors="coerce"
        ).dt.date

    records = [
        clean_record(r) for r in payload.to_dict(orient="records")
    ]

    upsert_sql = text(
        """
        INSERT INTO dim_customer (customer_id, gender, senior_citizen, partner,
                                   dependents, signup_date, contract, payment_method,
                                   internet_service, value_segment, updated_at)
        VALUES (:customer_id, :gender, :senior_citizen, :partner,
                :dependents, :signup_date, :contract, :payment_method,
                :internet_service, :value_segment, CURRENT_TIMESTAMP)
        ON CONFLICT (customer_id) DO UPDATE SET
            gender = EXCLUDED.gender,
            senior_citizen = EXCLUDED.senior_citizen,
            partner = EXCLUDED.partner,
            dependents = EXCLUDED.dependents,
            contract = EXCLUDED.contract,
            payment_method = EXCLUDED.payment_method,
            internet_service = EXCLUDED.internet_service,
            value_segment = EXCLUDED.value_segment,
            updated_at = CURRENT_TIMESTAMP
        RETURNING customer_key, customer_id
        """
    )

    key_map = {}
    with engine.begin() as conn:
        for rec in records:
            result = conn.execute(upsert_sql, rec)
            row = result.fetchone()
            if row is not None:
                key_map[row.customer_id] = row.customer_key

    logger.info("Upserted %d rows into dim_customer", len(key_map))
    print(f"[postgres_loader] Upserted {len(key_map):,} rows into dim_customer")
    return key_map


@retry(
    retry=retry_if_exception_type(_RETRYABLE_EXCEPTIONS),
    stop=stop_after_attempt(_RETRY_ATTEMPTS),
    wait=wait_exponential(multiplier=_RETRY_WAIT_MIN_SECONDS, max=_RETRY_WAIT_MAX_SECONDS),
    before_sleep=_log_retry,
    reraise=True,
)
def get_or_create_dim_service_plan(engine, df: pd.DataFrame) -> dict:
    plan_cols = [
        "online_security",
        "tech_support",
        "streaming_tv",
        "paperless_billing",
    ]
    for c in plan_cols:
        if c not in df.columns:
            df[c] = "Unknown"
    combos = df[plan_cols].drop_duplicates()

    select_sql = text(
        """
        SELECT plan_key FROM dim_service_plan
        WHERE online_security IS NOT DISTINCT FROM :online_security
          AND tech_support IS NOT DISTINCT FROM :tech_support
          AND streaming_tv IS NOT DISTINCT FROM :streaming_tv
          AND paperless_billing IS NOT DISTINCT FROM :paperless_billing
        """
    )
    insert_sql = text(
        """
        INSERT INTO dim_service_plan (online_security, tech_support, streaming_tv, paperless_billing)
        VALUES (:online_security, :tech_support, :streaming_tv, :paperless_billing)
        RETURNING plan_key
        """
    )

    plan_key_map = {}
    with engine.begin() as conn:
        for _, row in combos.iterrows():
            params = clean_record(row.to_dict())
            existing = conn.execute(select_sql, params).fetchone()
            if existing:
                plan_key = existing.plan_key
            else:
                plan_key = (
                    conn.execute(insert_sql, params).fetchone().plan_key
                )
            plan_key_map[tuple(row[c] for c in plan_cols)] = plan_key

    logger.info("Resolved %d distinct service-plan combination(s)", len(plan_key_map))
    print(
        f"[postgres_loader] Resolved {len(plan_key_map):,} distinct"
        " service-plan combinations"
    )
    return plan_key_map


@retry(
    retry=retry_if_exception_type(_RETRYABLE_EXCEPTIONS),
    stop=stop_after_attempt(_RETRY_ATTEMPTS),
    wait=wait_exponential(multiplier=_RETRY_WAIT_MIN_SECONDS, max=_RETRY_WAIT_MAX_SECONDS),
    before_sleep=_log_retry,
    reraise=True,
)
def load_dim_date(engine, df: pd.DataFrame, snapshot_date: date):
    dates = list(
        pd.to_datetime(df.get("signup_date"), errors="coerce")
    ) + [snapshot_date]
    dim_date_df = build_dim_date_rows(dates)

    insert_sql = text(
        """
        INSERT INTO dim_date (date_key, full_date, year, quarter, month, month_name, day_of_week)
        VALUES (:date_key, :full_date, :year, :quarter, :month, :month_name, :day_of_week)
        ON CONFLICT (date_key) DO NOTHING
        """
    )
    with engine.begin() as conn:
        for _, row in dim_date_df.iterrows():
            conn.execute(insert_sql, clean_record(row.to_dict()))

    logger.info("Ensured %d dim_date row(s)", len(dim_date_df))
    print(f"[postgres_loader] Ensured {len(dim_date_df):,} dim_date rows")


@retry(
    retry=retry_if_exception_type(_RETRYABLE_EXCEPTIONS),
    stop=stop_after_attempt(_RETRY_ATTEMPTS),
    wait=wait_exponential(multiplier=_RETRY_WAIT_MIN_SECONDS, max=_RETRY_WAIT_MAX_SECONDS),
    before_sleep=_log_retry,
    reraise=True,
)
def load_fact_customer_activity(
    engine,
    df: pd.DataFrame,
    customer_key_map: dict,
    plan_key_map: dict,
    snapshot_date: date,
):
    plan_cols = [
        "online_security",
        "tech_support",
        "streaming_tv",
        "paperless_billing",
    ]
    for c in plan_cols:
        if c not in df.columns:
            df[c] = "Unknown"

    insert_sql = text(
        """
        INSERT INTO fact_customer_activity
            (customer_key, plan_key, date_key, tenure_months, monthly_charges,
             total_charges, avg_monthly_usage_gb, num_support_tickets,
             satisfaction_score, churn_flag, churn_probability, predicted_at)
        VALUES
            (:customer_key, :plan_key, :date_key, :tenure_months, :monthly_charges,
             :total_charges, :avg_monthly_usage_gb, :num_support_tickets,
             :satisfaction_score, :churn_flag, :churn_probability, CURRENT_TIMESTAMP)
        """
    )

    date_key = _date_key(snapshot_date)
    rows = []
    skipped = 0
    for _, row in df.iterrows():
        customer_key = customer_key_map.get(row["customer_id"])
        if customer_key is None:
            skipped += 1
            continue
        plan_key = plan_key_map.get(tuple(row[c] for c in plan_cols))

        rows.append(
            clean_record(
                {
                    "customer_key": customer_key,
                    "plan_key": plan_key,
                    "date_key": date_key,
                    "tenure_months": int(row.get("tenure_months") or 0),
                    "monthly_charges": float(row.get("monthly_charges") or 0),
                    "total_charges": float(row.get("total_charges") or 0),
                    "avg_monthly_usage_gb": (
                        float(row["avg_monthly_usage_gb"])
                        if pd.notna(row.get("avg_monthly_usage_gb"))
                        else None
                    ),
                    "num_support_tickets": int(
                        row.get("num_support_tickets") or 0
                    ),
                    "satisfaction_score": (
                        int(row["satisfaction_score"])
                        if pd.notna(row.get("satisfaction_score"))
                        else None
                    ),
                    "churn_flag": bool(row.get("churn_flag", 0)),
                    "churn_probability": (
                        float(row["churn_probability"])
                        if pd.notna(row.get("churn_probability"))
                        else None
                    ),
                }
            )
        )

    if skipped:
        logger.warning("Skipped %d row(s) with no matching dim_customer key", skipped)

    if rows:
        with engine.begin() as conn:
            conn.execute(insert_sql, rows)

    logger.info("Inserted %d fact_customer_activity row(s) in 1 batch", len(rows))
    print(
        f"[postgres_loader] Inserted {len(rows):,} fact_customer_activity rows"
        " in 1 batch."
    )


def run_load(
    data_path: str = DATA_PATH,
    apply_schema_first: bool = False,
    snapshot_date: date = None,
):
    snapshot_date = snapshot_date or date.today()

    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Processed data not found at {data_path}. Run `python src/etl_pipeline.py` first."
        )

    engine = get_engine()

    if apply_schema_first:
        apply_schema(engine)

    logger.info("Reading %s ...", data_path)
    print(f"[postgres_loader] Reading {data_path} ...")
    df = pd.read_parquet(data_path)

    load_dim_date(engine, df, snapshot_date)
    customer_key_map = upsert_dim_customer(engine, df)
    plan_key_map = get_or_create_dim_service_plan(engine, df)
    load_fact_customer_activity(
        engine, df, customer_key_map, plan_key_map, snapshot_date
    )

    logger.info("Postgres load complete")
    print("[postgres_loader] Done.")


def main():
    parser = argparse.ArgumentParser(
        description="Load processed customer data into Postgres"
    )
    parser.add_argument("--data", type=str, default=DATA_PATH)
    parser.add_argument(
        "--apply-schema",
        action="store_true",
        help="Run database_schemas.sql against DB before loading.",
    )
    args = parser.parse_args()

    try:
        run_load(args.data, apply_schema_first=args.apply_schema)
    except (PostgresLoaderError, ImportError, FileNotFoundError) as e:
        logger.error("Postgres load failed: %s", e)
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except _RETRYABLE_EXCEPTIONS as e:
        logger.error("Postgres load failed after retries: %s", e)
        print(f"Error: could not reach the database after retries: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
