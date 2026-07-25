"""
CloudData-Pulse Streamlit Dashboard
-------------------------------------
Interactive dashboard with 6 pages:
  1. Overview / KPIs
  2. Customer Analytics
  3. Churn Predictions
  4. Retention Campaigns (Gemini)
  5. AI Copilot Chat
  6. Model Performance

Run with:
    streamlit run streamlit_app/app.py
"""
import os
import sys

import pandas as pd
import streamlit as st
import plotly.express as px
from dotenv import load_dotenv

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

# Load config/.env explicitly and early - relying on a lazy import of
# gemini_retention_engine.py (which calls load_dotenv itself) meant the
# env vars weren't populated yet when this page's own status checks ran,
# so GEMINI_API_KEY/SMTP settings showed as "not set" even when they were.
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "config", ".env"))

from logging_config import get_logger  # noqa: E402  (needs sys.path append above)

logger = get_logger("streamlit_app")

st.set_page_config(page_title="CloudData-Pulse", page_icon="⚡", layout="wide")

DATA_PATH = os.path.join("data", "processed", "customers_clean.parquet")
MODEL_DIR = "models"


@st.cache_data
def load_data():
    if not os.path.exists(DATA_PATH):
        return None
    try:
        return pd.read_parquet(DATA_PATH)
    except Exception as e:
        logger.error("Failed to load processed data: %s", e)
        st.error(f"Could not read processed data at `{DATA_PATH}`: {e}")
        return None


@st.cache_resource
def load_explainer():
    try:
        from explainability_shap import ChurnExplainer
        return ChurnExplainer()
    except FileNotFoundError as e:
        logger.warning("Model artifacts not found: %s", e)
        return None
    except Exception as e:
        logger.error("Failed to load ChurnExplainer: %s", e)
        return None


def sidebar_nav():
    st.sidebar.title("⚡ CloudData-Pulse")
    st.sidebar.caption("AI-Native Churn & Retention Platform")
    page = st.sidebar.radio(
        "Navigate",
        [
            "📊 Overview",
            "👥 Customer Analytics",
            "🎯 Churn Predictions",
            "✉️ Retention Campaigns",
            "🤖 AI Copilot",
            "📈 Model Performance",
        ],
    )
    st.sidebar.divider()
    st.sidebar.markdown(
        "**Setup status**\n\n"
        f"- Data loaded: {'✅' if os.path.exists(DATA_PATH) else '❌ run etl_pipeline.py'}\n"
        f"- Model trained: {'✅' if os.path.exists(os.path.join(MODEL_DIR, 'xgb_churn_model.joblib')) else '❌ run train_ml_model.py'}\n"
        f"- Gemini key set: {'✅' if os.environ.get('GEMINI_API_KEY') else '❌ set in config/.env'}"
    )
    return page


def page_overview(df):
    st.title("📊 Overview")
    if df is None:
        st.warning("No processed data found. Run `python src/generate_sample_data.py` then `python src/etl_pipeline.py`.")
        return

    required_cols = {"churn_flag", "tenure_months", "monthly_charges", "contract", "churn"}
    missing = required_cols - set(df.columns)
    if missing:
        st.error(f"Processed data is missing expected column(s): {sorted(missing)}. Try re-running the ETL pipeline.")
        return

    total_customers = len(df)
    churn_rate = df["churn_flag"].mean()
    avg_tenure = df["tenure_months"].mean()
    at_risk_revenue = df.loc[df["churn_flag"] == 1, "monthly_charges"].sum()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Customers", f"{total_customers:,}")
    c2.metric("Churn Rate", f"{churn_rate:.1%}")
    c3.metric("Avg. Tenure", f"{avg_tenure:.1f} mo")
    c4.metric("Monthly Revenue at Risk", f"${at_risk_revenue:,.0f}")

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        churn_by_contract = df.groupby("contract")["churn_flag"].mean().reset_index()
        fig = px.bar(
            churn_by_contract, x="contract", y="churn_flag",
            title="Churn Rate by Contract Type", labels={"churn_flag": "Churn Rate"},
            color="churn_flag", color_continuous_scale="Reds",
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = px.histogram(
            df, x="tenure_months", color="churn", nbins=30,
            title="Tenure Distribution by Churn Status", barmode="overlay", opacity=0.7,
        )
        st.plotly_chart(fig2, use_container_width=True)


def page_customer_analytics(df):
    st.title("👥 Customer Analytics")
    if df is None:
        st.warning("No processed data found. Run `python src/generate_sample_data.py` then `python src/etl_pipeline.py`.")
        return

    required_cols = {"contract", "value_segment", "customer_id", "tenure_months",
                      "monthly_charges", "satisfaction_score", "churn", "churn_flag"}
    missing = required_cols - set(df.columns)
    if missing:
        st.error(f"Processed data is missing expected column(s): {sorted(missing)}. Try re-running the ETL pipeline.")
        return

    with st.expander("🔍 Filters", expanded=True):
        c1, c2, c3 = st.columns(3)
        contract_filter = c1.multiselect("Contract", df["contract"].unique(), default=list(df["contract"].unique()))
        segment_filter = c2.multiselect(
            "Value segment", df["value_segment"].dropna().unique(),
            default=list(df["value_segment"].dropna().unique())
        )
        churn_filter = c3.selectbox("Churn status", ["All", "Churned", "Retained"])

    filtered = df[df["contract"].isin(contract_filter) & df["value_segment"].isin(segment_filter)]
    if churn_filter == "Churned":
        filtered = filtered[filtered["churn_flag"] == 1]
    elif churn_filter == "Retained":
        filtered = filtered[filtered["churn_flag"] == 0]

    st.caption(f"Showing {len(filtered):,} of {len(df):,} customers")

    if filtered.empty:
        st.info("No customers match the selected filters.")
        return

    st.dataframe(
        filtered[
            ["customer_id", "tenure_months", "contract", "monthly_charges",
             "value_segment", "satisfaction_score", "churn"]
        ].head(500),
        use_container_width=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        fig = px.scatter(
            filtered, x="tenure_months", y="monthly_charges", color="churn",
            title="Tenure vs Monthly Charges", opacity=0.6,
        )
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig2 = px.box(filtered, x="value_segment", y="satisfaction_score", color="churn",
                      title="Satisfaction Score by Value Segment")
        st.plotly_chart(fig2, use_container_width=True)


def page_churn_predictions(df):
    st.title("🎯 Churn Predictions")
    explainer = load_explainer()

    if df is None:
        st.warning("No processed data found. Run `python src/generate_sample_data.py` then `python src/etl_pipeline.py`.")
        return
    if explainer is None:
        st.warning("Train the model first: `python src/train_ml_model.py`")
        return

    try:
        X = explainer._prepare(df)
        df = df.copy()
        df["churn_probability"] = explainer.model.predict_proba(X)[:, 1]
    except ValueError as e:
        st.error(f"Could not score customers with the trained model: {e}")
        st.caption("This usually means the processed data schema changed since the model was trained. Re-run the ETL pipeline and retrain.")
        return

    st.subheader("Top At-Risk Customers")
    top_n = st.slider("Number of customers to show", 5, 50, 15)
    top_risk = df.sort_values("churn_probability", ascending=False).head(top_n)
    st.dataframe(
        top_risk[["customer_id", "churn_probability", "tenure_months", "contract", "monthly_charges"]],
        use_container_width=True,
    )

    st.divider()
    st.subheader("Explain an Individual Prediction (SHAP)")
    selected_id = st.selectbox("Select a customer", top_risk["customer_id"].tolist())

    if selected_id:
        row = df[df["customer_id"] == selected_id].iloc[0]
        try:
            explanation = explainer.explain_customer(row, top_n=5)
        except Exception as e:
            st.error(f"Could not generate a SHAP explanation for {selected_id}: {e}")
            return

        st.metric("Predicted churn probability", f"{explanation['churn_probability']:.1%}")

        drivers_df = pd.DataFrame(explanation["top_drivers"])
        fig = px.bar(
            drivers_df, x="shap_value", y="feature", orientation="h",
            color="shap_value", color_continuous_scale="RdBu_r",
            title=f"Top SHAP Drivers for {selected_id}",
        )
        st.plotly_chart(fig, use_container_width=True)


def page_retention_campaigns(df):
    st.title("✉️ Retention Campaigns (Gemini-powered)")

    if df is None:
        st.warning("No processed data found. Run `python src/generate_sample_data.py` then `python src/etl_pipeline.py`.")
        return

    if not os.environ.get("GEMINI_API_KEY"):
        st.info("Set `GEMINI_API_KEY` in `config/.env` to enable AI-generated campaigns.")
        return

    customer_id = st.text_input("Customer ID", placeholder="e.g. CUST-000123")
    if st.button("Generate Campaign") and customer_id:
        try:
            from gemini_retention_engine import generate_campaign
            with st.spinner("Calling Gemini ..."):
                campaign = generate_campaign(customer_id)
            st.session_state.last_campaign = campaign
            st.session_state.last_campaign_customer_id = customer_id
        except ValueError as e:
            st.error(f"{e}")
        except (EnvironmentError, ImportError) as e:
            st.error(f"Gemini isn't configured correctly: {e}")
        except Exception as e:
            logger.error("Campaign generation failed for %s: %s", customer_id, e)
            st.error(f"Error generating campaign: {e}")

    campaign = st.session_state.get("last_campaign")
    if campaign:
        st.success(f"Campaign generated for {st.session_state.get('last_campaign_customer_id')}")
        st.markdown(f"**Subject:** {campaign.get('subject_line')}")
        st.write(campaign.get("email_body"))
        c1, c2, c3 = st.columns(3)
        c1.metric("Offer type", campaign.get("offer_type", "n/a"))
        c2.metric("Offer value", campaign.get("offer_value", "n/a"))
        c3.metric("Policy compliant", "✅" if campaign.get("policy_compliant") else "⚠️")

        with st.expander("Churn drivers used to personalize this email"):
            st.json(campaign.get("top_drivers", []))

        st.divider()
        st.subheader("📤 Send this campaign")
        send_col1, send_col2 = st.columns([3, 1])
        recipient_email = send_col1.text_input(
            "Recipient email", placeholder="customer@example.com", key="send_email_to"
        )
        dry_run = send_col2.checkbox("Dry run", value=True, help="Preview only - no email actually sent, no SMTP config needed.")

        if st.button("Send Email", type="primary"):
            if not recipient_email:
                st.warning("Enter a recipient email address first.")
            else:
                try:
                    from email_sender import send_campaign_email, EmailConfigError, EmailSendError
                    with st.spinner("Sending ..." if not dry_run else "Composing ..."):
                        result = send_campaign_email(recipient_email, campaign, dry_run=dry_run)
                    if result["dry_run"]:
                        st.info(f"🔍 Dry run: would send to **{recipient_email}**. No email was actually sent.")
                    else:
                        st.success(f"✅ Email sent to {recipient_email}")
                except (EmailConfigError, EmailSendError) as e:
                    st.error(f"Send failed: {e}")
                    st.caption("Tip: set SMTP_HOST/PORT/USERNAME/PASSWORD in config/.env, or check 'Dry run' to preview without sending.")


def page_ai_copilot():
    st.title("🤖 AI Copilot")
    st.caption("Ask questions in natural language — the agent can query data, run SHAP, and draft campaigns.")

    if not os.environ.get("GEMINI_API_KEY"):
        st.info("Set `GEMINI_API_KEY` in `config/.env` to enable the copilot.")
        return

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for role, msg in st.session_state.chat_history:
        with st.chat_message(role):
            st.write(msg)

    prompt = st.chat_input("e.g. Which 5 customers are most likely to churn?")
    if prompt:
        st.session_state.chat_history.append(("user", prompt))
        with st.chat_message("user"):
            st.write(prompt)

        try:
            from ai_copilot_agent import ChurnCopilotAgent
            if "agent" not in st.session_state:
                st.session_state.agent = ChurnCopilotAgent()
            with st.spinner("Thinking ..."):
                answer = st.session_state.agent.ask(prompt)
        except (EnvironmentError, ImportError) as e:
            answer = f"The AI Copilot isn't configured correctly: {e}"
        except Exception as e:
            logger.error("AI Copilot request failed: %s", e)
            answer = f"Sorry, something went wrong: {e}"

        st.session_state.chat_history.append(("assistant", answer))
        with st.chat_message("assistant"):
            st.write(answer)


def page_model_performance():
    st.title("📈 Model Performance")

    metrics_path = os.path.join(MODEL_DIR, "metrics.joblib")
    if not os.path.exists(metrics_path):
        st.warning("Train the model first: `python src/train_ml_model.py`")
        return

    import joblib
    try:
        metrics = joblib.load(metrics_path)
    except Exception as e:
        st.error(f"Could not load model metrics from `{metrics_path}`: {e}")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
    c2.metric("Precision", f"{metrics['precision']:.3f}")
    c3.metric("Recall", f"{metrics['recall']:.3f}")
    c4.metric("F1 Score", f"{metrics['f1']:.3f}")

    st.divider()
    df = load_data()
    explainer = load_explainer()
    if df is not None and explainer is not None:
        st.subheader("Global Feature Importance")
        try:
            importance = explainer.global_importance(df, top_n=15)
            fig = px.bar(importance, x="mean_abs_shap", y="feature", orientation="h",
                         title="Mean |SHAP value| across all customers")
            st.plotly_chart(fig, use_container_width=True)
        except ValueError as e:
            st.error(f"Could not compute global feature importance: {e}")


def main():
    df = load_data()
    page = sidebar_nav()

    if page == "📊 Overview":
        page_overview(df)
    elif page == "👥 Customer Analytics":
        page_customer_analytics(df)
    elif page == "🎯 Churn Predictions":
        page_churn_predictions(df)
    elif page == "✉️ Retention Campaigns":
        page_retention_campaigns(df)
    elif page == "🤖 AI Copilot":
        page_ai_copilot()
    elif page == "📈 Model Performance":
        page_model_performance()


if __name__ == "__main__":
    main()
