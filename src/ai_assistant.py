import os
import pandas as pd
from dotenv import load_dotenv
from groq import Groq

# Load environment variables from .env file
load_dotenv()

DEFAULT_MODEL = "openai/gpt-oss-120b"


def get_groq_client() -> Groq:
    """Initializes and returns a secure Groq API client."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or api_key.strip() == "":
        raise ValueError(
            "GROQ_API_KEY is missing. Please add it to your .env file (locally) "
            "or Colab Secrets (in Google Colab)."
        )
    return Groq(api_key=api_key.strip())


def build_financial_context(
    kpis: dict,
    monthly_df: pd.DataFrame,
    quarterly_df: pd.DataFrame,
    expense_breakdown_df: pd.DataFrame,
    anomalies_df: pd.DataFrame,
    forecast_result: dict,
) -> str:
    """
    Converts validated Python/Pandas/ML outputs into a compact, token-efficient
    text briefing for the LLM.
    """
    gross_profit_str = (
        f"₹{kpis['gross_profit']:,.2f}" if kpis.get("gross_profit") is not None else "Not Available (no COGS data)"
    )

    lines = [
        "=== VERIFIED FINANCIAL SUMMARY (CALCULATED BY PYTHON) ===",
        f"- Total Revenue: ₹{kpis['total_revenue']:,.2f}",
        f"- Total Expenses: ₹{kpis['total_expenses']:,.2f}",
        f"- Gross Profit: {gross_profit_str}",
        f"- Net Profit: ₹{kpis['net_profit']:,.2f}",
        f"- Profit Margin: {kpis['profit_margin_pct']}%",
        f"- Net Cash Flow: ₹{kpis['net_cash_flow']:,.2f}",
        f"- Opening Cash Balance: ₹{kpis['opening_balance']:,.2f}",
        f"- Closing Cash Balance: ₹{kpis['closing_balance']:,.2f}",
        f"- Total Transactions Analysed: {kpis['total_transactions']}",
        "",
        "=== MONTHLY PERFORMANCE (ACTUALS) ===",
        monthly_df.to_string(index=False) if not monthly_df.empty else "No monthly data.",
        "",
        "=== QUARTERLY PERFORMANCE (ACTUALS) ===",
        quarterly_df.to_string(index=False) if not quarterly_df.empty else "No quarterly data.",
        "",
        "=== EXPENSE CATEGORY BREAKDOWN (ACTUALS) ===",
        expense_breakdown_df.to_string(index=False) if not expense_breakdown_df.empty else "No expense breakdown.",
        "",
        "=== DETECTED SPENDING ANOMALIES (ML: ISOLATION FOREST) ===",
    ]

    if not anomalies_df.empty:
        top_anomalies = anomalies_df[["Transaction ID", "Transaction Date", "Category", "Expense", "Reason"]].head(8)
        lines.append(top_anomalies.to_string(index=False))
    else:
        lines.append("No unusual spending anomalies were detected.")

    lines.append("")
    lines.append("=== FUTURE FINANCIAL FORECAST (ML: LINEAR REGRESSION - PREDICTED VALUES) ===")
    if forecast_result.get("status") == "success":
        lines.append(forecast_result["forecast_df"].to_string(index=False))
        lines.append(f"Cash Shortage Alert: {forecast_result['cash_shortage_alert']}")
        if forecast_result["cash_shortage_months"]:
            lines.append(f"Potential Shortage Months: {', '.join(forecast_result['cash_shortage_months'])}")
    else:
        lines.append(forecast_result.get("message", "Forecast unavailable."))

    return "\n".join(lines)


def _call_groq(system_prompt: str, user_prompt: str, model: str = DEFAULT_MODEL) -> str:
    """Internal helper to call Groq API with error handling and response validation."""
    try:
        client = get_groq_client()
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,  # Low temperature keeps financial answers factual and consistent
            max_tokens=900,
        )
        content = response.choices[0].message.content
        if not content or not content.strip():
            return "The AI returned an empty response. Please try asking again."
        return content.strip()
    except Exception as e:
        return f"AI Assistant Error: Unable to reach Groq API ({str(e)}). Please check your API key and internet connection."


SYSTEM_GUARDRAIL = (
    "You are a Senior Financial Intelligence Advisor for small and medium businesses in India. "
    "You MUST base every number strictly on the VERIFIED FINANCIAL SUMMARY provided to you. "
    "RULES:\n"
    "1. NEVER invent, estimate, or alter any financial figure.\n"
    "2. If a number is not in the provided data, clearly say that the data does not contain it.\n"
    "3. Always format currency in Indian Rupees (₹).\n"
    "4. Clearly distinguish between ACTUAL historical figures and PREDICTED ML forecasts.\n"
    "5. Keep explanations clear, practical, and easy for a business owner to act on."
)


def answer_financial_question(user_question: str, financial_context: str) -> str:
    """Answers any user question grounded strictly in the uploaded financial data."""
    if not user_question or not user_question.strip():
        return "Please enter a financial question."

    user_prompt = (
        f"Here is the business's verified financial data:\n\n"
        f"{financial_context}\n\n"
        f"Business Owner's Question: {user_question}\n\n"
        f"Answer clearly using exact figures from the data above. Include 1–2 actionable tips if relevant."
    )
    return _call_groq(SYSTEM_GUARDRAIL, user_prompt)


def generate_executive_summary(financial_context: str, report_type: str = "Monthly & Quarterly") -> str:
    """Generates a structured executive financial summary and actionable recommendations."""
    user_prompt = (
        f"Here is the business's verified financial data:\n\n"
        f"{financial_context}\n\n"
        f"Write a concise, executive-level {report_type} Financial Intelligence Report covering:\n"
        f"1. Overall Financial Health (Revenue, Expenses, Net Profit, Margin)\n"
        f"2. Key Profit & Expense Drivers (best/worst periods and biggest cost categories)\n"
        f"3. Unusual Spending & Cash Flow Risk (anomalies and forecasted cash position)\n"
        f"4. Top 3 Actionable Recommendations to improve profit and reduce operational costs."
    )
    return _call_groq(SYSTEM_GUARDRAIL, user_prompt)


# Quick local test block
if __name__ == "__main__":
    from src.data_loader import load_financial_document
    from src.data_cleaner import clean_financial_data
    from src.financial_calc import calculate_financial_kpis
    from src.financial_analysis import (
        get_monthly_summary,
        get_quarterly_summary,
        get_expense_category_breakdown,
    )
    from src.ml_models import forecast_financials, detect_anomalies

    print("Loading data and running analytics + ML...")
    raw_df, _ = load_financial_document("data/sample_financial_data.csv")
    clean_df, _ = clean_financial_data(raw_df)
    kpis = calculate_financial_kpis(clean_df)
    monthly_df = get_monthly_summary(clean_df)
    quarterly_df = get_quarterly_summary(clean_df)
    exp_df = get_expense_category_breakdown(clean_df)
    anomalies_df, _ = detect_anomalies(clean_df)
    forecast_res = forecast_financials(monthly_df, current_closing_balance=kpis["closing_balance"])

    context = build_financial_context(kpis, monthly_df, quarterly_df, exp_df, anomalies_df, forecast_res)

    print("\n--- Testing AI Q&A via Groq API ---")
    test_q = "Which month had the highest profit, and are there any unusual spending patterns?"
    print(f"Question: {test_q}\n")
    print(answer_financial_question(test_q, context))