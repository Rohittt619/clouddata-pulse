"""
ai_copilot_agent.py
---------------------
An autonomous "AI Copilot" that answers natural-language questions about the
churn dataset by calling tools (function calling) through Gemini: querying
the data, running SHAP explanations, and drafting retention campaigns.

Usage:
    python src/ai_copilot_agent.py --query "Which 5 customers are most likely to churn?"
"""

import argparse
import json
import os
import pandas as pd

try:
    import google.generativeai as genai
except ImportError:  # pragma: no cover
    genai = None

from dotenv import load_dotenv

from explainability_shap import ChurnExplainer, get_explainer
from gemini_retention_engine import generate_campaign

try:
    from logging_config import get_logger
except ImportError:  # pragma: no cover
    import sys
    sys.path.append(os.path.dirname(__file__))
    from logging_config import get_logger

logger = get_logger(__name__)

load_dotenv(os.path.join("config", ".env"))

DATA_PATH = os.path.join("data", "processed", "customers_clean.parquet")
MODEL_NAME = "gemini-2.5-flash"
MAX_TOOL_CALL_ROUNDS = 8  # guards against a runaway tool-calling loop


def tool_top_risk_customers(n: int = 5, data_path: str = DATA_PATH) -> str:
    """Return top N customers with the highest predicted churn probability."""
    try:
        df = pd.read_parquet(data_path)
        explainer = get_explainer()  # Uses cached singleton instance
        X = explainer._prepare(df)
        df = df.copy()
        df["churn_probability"] = explainer.model.predict_proba(X)[:, 1]
        top = df.sort_values("churn_probability", ascending=False).head(n)
        cols = [
            "customer_id",
            "churn_probability",
            "tenure_months",
            "contract",
            "monthly_charges",
        ]
        return top[cols].to_json(orient="records")
    except (FileNotFoundError, ValueError) as e:
        logger.error("tool_top_risk_customers failed: %s", e)
        return json.dumps({"error": str(e)})


def tool_customer_summary(customer_id: str, data_path: str = DATA_PATH) -> str:
    """Return a profile summary + SHAP explanation for a single customer."""
    try:
        df = pd.read_parquet(data_path)
        row_df = df[df["customer_id"] == customer_id]
        if row_df.empty:
            return json.dumps({"error": f"Customer {customer_id} not found"})
        explainer = get_explainer()  # Reuses cached singleton instance
        explanation = explainer.explain_customer(row_df.iloc[0], top_n=3)
        return json.dumps(explanation)
    except (FileNotFoundError, ValueError) as e:
        logger.error("tool_customer_summary failed for %s: %s", customer_id, e)
        return json.dumps({"error": str(e)})


def tool_draft_retention_campaign(
    customer_id: str, data_path: str = DATA_PATH
) -> str:
    """Generate a personalized retention email for a customer via Gemini."""
    try:
        campaign = generate_campaign(customer_id, data_path)
        return json.dumps(campaign)
    except (FileNotFoundError, ValueError, RuntimeError, EnvironmentError) as e:
        logger.error("tool_draft_retention_campaign failed for %s: %s", customer_id, e)
        return json.dumps({"error": str(e)})


def tool_segment_churn_rate(
    segment_column: str, data_path: str = DATA_PATH
) -> str:
    """Return the churn rate broken down by a categorical column (e.g. 'contract')."""
    try:
        df = pd.read_parquet(data_path)
        if segment_column not in df.columns:
            return json.dumps({"error": f"Unknown column {segment_column}"})
        rates = (
            df.groupby(segment_column)["churn_flag"]
            .mean()
            .sort_values(ascending=False)
        )
        return rates.to_json()
    except FileNotFoundError as e:
        logger.error("tool_segment_churn_rate failed: %s", e)
        return json.dumps({"error": str(e)})


TOOLS = {
    "top_risk_customers": tool_top_risk_customers,
    "customer_summary": tool_customer_summary,
    "draft_retention_campaign": tool_draft_retention_campaign,
    "segment_churn_rate": tool_segment_churn_rate,
}

TOOL_DECLARATIONS = [
    {
        "name": "top_risk_customers",
        "description": (
            "Get the N customers with the highest predicted churn probability."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "n": {
                    "type": "integer",
                    "description": "Number of customers to return",
                }
            },
        },
    },
    {
        "name": "customer_summary",
        "description": (
            "Get a profile summary and top SHAP churn drivers for one customer."
        ),
        "parameters": {
            "type": "object",
            "properties": {"customer_id": {"type": "string"}},
            "required": ["customer_id"],
        },
    },
    {
        "name": "draft_retention_campaign",
        "description": (
            "Draft a personalized retention email campaign for one customer."
        ),
        "parameters": {
            "type": "object",
            "properties": {"customer_id": {"type": "string"}},
            "required": ["customer_id"],
        },
    },
    {
        "name": "segment_churn_rate",
        "description": (
            "Get churn rate grouped by a categorical column such as 'contract'"
            " or 'internet_service'."
        ),
        "parameters": {
            "type": "object",
            "properties": {"segment_column": {"type": "string"}},
            "required": ["segment_column"],
        },
    },
]


class ChurnCopilotAgent:
    """A thin agent loop that lets Gemini call tools via function declarations."""

    def __init__(self):
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GEMINI_API_KEY not set. Add it to config/.env"
            )
        if genai is None:
            raise ImportError("pip install google-generativeai")
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(
            MODEL_NAME, tools=[{"function_declarations": TOOL_DECLARATIONS}]
        )
        self.chat = self.model.start_chat()

    def ask(self, query: str) -> str:
        try:
            response = self.chat.send_message(query)
        except Exception as e:
            logger.error("Gemini chat request failed: %s", e)
            return f"Sorry, the AI Copilot couldn't reach Gemini right now: {e}"

        # Loop until all tool requests from Gemini are resolved, bounded so a
        # misbehaving model can't spin forever.
        rounds = 0
        while rounds < MAX_TOOL_CALL_ROUNDS:
            function_call = None
            if hasattr(response, "parts"):
                for part in response.parts:
                    if fn_call := getattr(part, "function_call", None):
                        function_call = fn_call
                        break

            if not function_call:
                break

            fn_name = function_call.name
            fn_args = {k: v for k, v in function_call.args.items()}
            logger.info("Copilot tool call: %s(%s)", fn_name, fn_args)

            if fn_name in TOOLS:
                result = TOOLS[fn_name](**fn_args)
                try:
                    response = self.chat.send_message(
                        genai.protos.Content(
                            parts=[
                                genai.protos.Part(
                                    function_response=genai.protos.FunctionResponse(
                                        name=fn_name, response={"result": result}
                                    )
                                )
                            ]
                        )
                    )
                except Exception as e:
                    logger.error("Gemini follow-up call failed after tool %s: %s", fn_name, e)
                    return f"Sorry, something went wrong while processing the '{fn_name}' result: {e}"
            else:
                logger.warning("Model requested unknown tool: %s", fn_name)
                break

            rounds += 1

        if rounds >= MAX_TOOL_CALL_ROUNDS:
            logger.warning("Copilot hit the max tool-call round limit (%d)", MAX_TOOL_CALL_ROUNDS)

        return response.text


def main():
    parser = argparse.ArgumentParser(
        description="Chat with the CloudData-Pulse AI Copilot"
    )
    parser.add_argument("--query", type=str, required=True)
    args = parser.parse_args()

    try:
        agent = ChurnCopilotAgent()
    except (EnvironmentError, ImportError) as e:
        logger.error("Could not start AI Copilot: %s", e)
        print(f"Error: {e}")
        raise SystemExit(1)

    answer = agent.ask(args.query)
    print(answer)


if __name__ == "__main__":
    main()
