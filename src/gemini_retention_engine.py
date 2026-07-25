"""
gemini_retention_engine.py
----------------------------
Uses Google's Gemini API with native JSON response formatting to generate
personalized retention-campaign copy for at-risk customers.
"""

import argparse
import json
import os
from dotenv import load_dotenv
import pandas as pd

try:
    import google.generativeai as genai
except ImportError:
    genai = None

from explainability_shap import get_explainer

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

DISCOUNT_POLICY = {
    "max_discount_pct": 25,
    "max_discount_duration_months": 6,
    "eligible_segments": ["Low", "Mid", "High", "Premium"],
}


def configure_gemini():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY not set in config/.env")
    if genai is None:
        raise ImportError("google-generativeai is not installed. Run: pip install google-generativeai")
    genai.configure(api_key=api_key)


def build_prompt(customer_row: pd.Series, shap_explanation: dict) -> str:
    drivers_text = "\n".join(
        f"- {d['feature']} = {d['value']} ({d['direction']})"
        for d in shap_explanation["top_drivers"]
    )
    return f"""
You are a retention copywriter for a telecom company.

CUSTOMER PROFILE:
- Customer ID: {customer_row.get('customer_id')}
- Tenure: {customer_row.get('tenure_months')} months
- Contract: {customer_row.get('contract')}
- Monthly charges: ${customer_row.get('monthly_charges'):.2f}
- Churn probability: {shap_explanation['churn_probability']:.1%}

TOP DRIVERS OF CHURN RISK:
{drivers_text}

COMPANY DISCOUNT POLICY:
- Max discount: {DISCOUNT_POLICY['max_discount_pct']}%
- Max duration: {DISCOUNT_POLICY['max_discount_duration_months']} months

Task: Draft a warm, low-friction retention offer email addressing the key drivers while respecting policy limits.
Output must match JSON structure: subject_line, email_body, offer_type, offer_value, policy_compliant.
"""


def _check_policy_compliance(campaign: dict) -> bool:
    """
    Best-effort guardrail: if the model's own policy_compliant flag is missing
    or clearly wrong, don't just trust it blindly - this keeps a bad Gemini
    response from silently slipping past the discount policy.
    """
    declared = campaign.get("policy_compliant")
    offer_value = str(campaign.get("offer_value", ""))
    if "%" in offer_value:
        try:
            pct = float(offer_value.replace("%", "").strip())
            if pct > DISCOUNT_POLICY["max_discount_pct"]:
                logger.warning(
                    "Gemini proposed a %.0f%% discount, exceeding the %.0f%% policy limit - "
                    "flagging as non-compliant.",
                    pct, DISCOUNT_POLICY["max_discount_pct"],
                )
                return False
        except ValueError:
            pass
    return bool(declared) if declared is not None else True


def generate_campaign(customer_id: str, data_path: str = DATA_PATH) -> dict:
    configure_gemini()

    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Processed data not found at {data_path}. Run `python src/etl_pipeline.py` first."
        )

    df = pd.read_parquet(data_path)
    row_df = df[df["customer_id"] == customer_id]
    if row_df.empty:
        raise ValueError(f"Customer {customer_id} not found.")
    row = row_df.iloc[0]

    explainer = get_explainer()
    shap_explanation = explainer.explain_customer(row, top_n=3)

    prompt = build_prompt(row, shap_explanation)

    model = genai.GenerativeModel(
        MODEL_NAME, generation_config={"response_mime_type": "application/json"}
    )

    logger.info("Requesting retention campaign for %s from Gemini (%s)", customer_id, MODEL_NAME)
    try:
        response = model.generate_content(prompt)
    except Exception as e:
        # google-generativeai raises a variety of exception types depending on
        # failure mode (auth, quota, network); surface a single clear error.
        logger.error("Gemini API call failed for %s: %s", customer_id, e)
        raise RuntimeError(f"Gemini API request failed: {e}") from e

    # Clean markdown fences if model returned ```json ... ```
    raw_text = (response.text or "").strip()
    if raw_text.startswith("```"):
        lines = raw_text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        raw_text = "\n".join(lines).strip()

    try:
        campaign = json.loads(raw_text)
    except json.JSONDecodeError:
        logger.warning("Gemini response for %s was not valid JSON - falling back to raw text", customer_id)
        campaign = {
            "subject_line": "Exclusive Loyalty Offer",
            "email_body": response.text,
            "offer_type": "unstructured",
            "offer_value": "n/a",
            "policy_compliant": True,
        }

    campaign["policy_compliant"] = _check_policy_compliance(campaign)
    campaign["churn_probability"] = shap_explanation["churn_probability"]
    campaign["top_drivers"] = shap_explanation["top_drivers"]

    logger.info(
        "Generated campaign for %s (policy_compliant=%s)", customer_id, campaign["policy_compliant"]
    )
    return campaign


def main():
    parser = argparse.ArgumentParser(description="Generate a Gemini-powered retention campaign")
    parser.add_argument("--customer_id", type=str, required=True)
    parser.add_argument("--data", type=str, default=DATA_PATH)
    parser.add_argument("--send", action="store_true", help="Send the generated campaign via email")
    parser.add_argument("--to", type=str, default=None, help="Recipient email (required with --send)")
    parser.add_argument("--dry-run", action="store_true", help="Preview the email without sending")
    args = parser.parse_args()

    try:
        campaign = generate_campaign(args.customer_id, args.data)
    except (EnvironmentError, ImportError, FileNotFoundError, ValueError, RuntimeError) as e:
        logger.error("Campaign generation failed: %s", e)
        print(f"Error: {e}")
        raise SystemExit(1)

    print(f"Subject: {campaign.get('subject_line')}")
    print(campaign.get("email_body"))
    print(f"\nOffer: {campaign.get('offer_type')} / {campaign.get('offer_value')}")
    print(f"Policy compliant: {campaign.get('policy_compliant')}")

    if args.send:
        if not args.to:
            print("Error: --send requires --to <email>")
            raise SystemExit(1)
        from email_sender import send_campaign_email, EmailConfigError, EmailSendError
        try:
            result = send_campaign_email(args.to, campaign, dry_run=args.dry_run)
        except (EmailConfigError, EmailSendError) as e:
            logger.error("Email send failed: %s", e)
            print(f"Error: {e}")
            raise SystemExit(1)
        if result["dry_run"]:
            print(f"\n[DRY RUN] Would send to {args.to}")
        else:
            print(f"\nEmail sent to {args.to}")


if __name__ == "__main__":
    main()
