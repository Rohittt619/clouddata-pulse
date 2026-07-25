-- ============================================================================
-- CloudData-Pulse: Star Schema for the Customer Churn Data Lakehouse
-- Compatible with PostgreSQL / Snowflake / BigQuery (minor dialect edits may
-- be needed for BigQuery, e.g. remove SERIAL, use GENERATE_UUID()).
-- ============================================================================

-- ---------------------------------------------------------------------------
-- DIMENSION: dim_customer
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS dim_customer (
    customer_key        SERIAL PRIMARY KEY,
    customer_id         VARCHAR(20) UNIQUE NOT NULL,
    gender              VARCHAR(10),
    senior_citizen      BOOLEAN,
    partner             VARCHAR(3),
    dependents          VARCHAR(3),
    signup_date         DATE,
    contract            VARCHAR(20),
    payment_method      VARCHAR(30),
    internet_service    VARCHAR(20),
    value_segment       VARCHAR(10),
    created_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ---------------------------------------------------------------------------
-- DIMENSION: dim_service_plan
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS dim_service_plan (
    plan_key            SERIAL PRIMARY KEY,
    online_security     VARCHAR(20),
    tech_support        VARCHAR(20),
    streaming_tv        VARCHAR(20),
    paperless_billing   VARCHAR(3)
);

-- ---------------------------------------------------------------------------
-- DIMENSION: dim_date
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS dim_date (
    date_key            INT PRIMARY KEY,       -- YYYYMMDD
    full_date           DATE NOT NULL,
    year                INT,
    quarter             INT,
    month               INT,
    month_name          VARCHAR(10),
    day_of_week         VARCHAR(10)
);

-- ---------------------------------------------------------------------------
-- FACT: fact_customer_activity  (one row per customer per snapshot month)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS fact_customer_activity (
    activity_key            BIGSERIAL PRIMARY KEY,
    customer_key             INT REFERENCES dim_customer(customer_key),
    plan_key                 INT REFERENCES dim_service_plan(plan_key),
    date_key                 INT REFERENCES dim_date(date_key),
    tenure_months             INT,
    monthly_charges           NUMERIC(10, 2),
    total_charges             NUMERIC(12, 2),
    avg_monthly_usage_gb      NUMERIC(10, 2),
    num_support_tickets        INT,
    satisfaction_score        SMALLINT,
    churn_flag                 BOOLEAN,
    churn_probability          NUMERIC(5, 4),
    predicted_at              TIMESTAMP
);

-- ---------------------------------------------------------------------------
-- FACT: fact_retention_campaign (Gemini-generated campaigns + outcomes)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS fact_retention_campaign (
    campaign_key         BIGSERIAL PRIMARY KEY,
    customer_key         INT REFERENCES dim_customer(customer_key),
    generated_at         TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    subject_line         TEXT,
    email_body           TEXT,
    offer_type           VARCHAR(50),
    offer_value          VARCHAR(50),
    policy_compliant     BOOLEAN,
    sent                 BOOLEAN DEFAULT FALSE,
    customer_responded   BOOLEAN,
    churn_averted        BOOLEAN
);

-- ---------------------------------------------------------------------------
-- Indexes for common analytical queries
-- ---------------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_fact_activity_customer ON fact_customer_activity(customer_key);
CREATE INDEX IF NOT EXISTS idx_fact_activity_date ON fact_customer_activity(date_key);
CREATE INDEX IF NOT EXISTS idx_fact_activity_churn_prob ON fact_customer_activity(churn_probability DESC);
CREATE INDEX IF NOT EXISTS idx_campaign_customer ON fact_retention_campaign(customer_key);

-- ---------------------------------------------------------------------------
-- Example analytical query: top 10 highest-risk customers this month
-- ---------------------------------------------------------------------------
-- SELECT c.customer_id, c.contract, f.churn_probability, f.monthly_charges
-- FROM fact_customer_activity f
-- JOIN dim_customer c ON f.customer_key = c.customer_key
-- WHERE f.date_key = (SELECT MAX(date_key) FROM fact_customer_activity)
-- ORDER BY f.churn_probability DESC
-- LIMIT 10;
