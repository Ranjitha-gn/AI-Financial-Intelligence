import pandas as pd


def calculate_financial_kpis(df: pd.DataFrame) -> dict:
    """
    Calculates core financial KPIs from a cleaned financial DataFrame.
    Returns a validated dictionary of financial metrics.
    """
    if df.empty:
        return {
            "total_revenue": 0.0,
            "total_expenses": 0.0,
            "cogs": 0.0,
            "gross_profit": None,
            "net_profit": 0.0,
            "profit_margin_pct": 0.0,
            "cash_inflow": 0.0,
            "cash_outflow": 0.0,
            "net_cash_flow": 0.0,
            "opening_balance": 0.0,
            "closing_balance": 0.0,
            "total_transactions": 0,
        }

    # Ensure chronological order for accurate Opening & Closing Balances
    df_sorted = df.sort_values(by="Transaction Date").reset_index(drop=True)

    total_revenue = round(float(df_sorted["Revenue"].sum()), 2)
    total_expenses = round(float(df_sorted["Expense"].sum()), 2)

    # Calculate Gross Profit only if COGS (Cost of Goods Sold) exists in the data
    cogs_mask = df_sorted["Category"].str.upper().isin(["COGS", "COST OF GOODS SOLD"])
    has_cogs = bool(cogs_mask.any())
    cogs = round(float(df_sorted.loc[cogs_mask, "Expense"].sum()), 2) if has_cogs else 0.0
    gross_profit = round(total_revenue - cogs, 2) if has_cogs else None

    # Net Profit and Profit Margin (with zero-division protection)
    net_profit = round(total_revenue - total_expenses, 2)
    profit_margin_pct = round((net_profit / total_revenue) * 100, 2) if total_revenue > 0 else 0.0

    # Cash Flow metrics
    cash_inflow = total_revenue
    cash_outflow = total_expenses
    net_cash_flow = round(cash_inflow - cash_outflow, 2)

    # Opening & Closing Cash Balances
    opening_balance = round(float(df_sorted.iloc[0]["Opening Balance"]), 2)
    closing_balance = round(float(df_sorted.iloc[-1]["Closing Balance"]), 2)

    # If Closing Balance wasn't provided in the raw file (e.g., PDF), compute it
    if opening_balance == 0.0 and closing_balance == 0.0:
        closing_balance = net_cash_flow

    return {
        "total_revenue": total_revenue,
        "total_expenses": total_expenses,
        "cogs": cogs,
        "gross_profit": gross_profit,
        "net_profit": net_profit,
        "profit_margin_pct": profit_margin_pct,
        "cash_inflow": cash_inflow,
        "cash_outflow": cash_outflow,
        "net_cash_flow": net_cash_flow,
        "opening_balance": opening_balance,
        "closing_balance": closing_balance,
        "total_transactions": int(len(df_sorted)),
    }


# Quick local test block
if __name__ == "__main__":
    from src.data_loader import load_financial_document
    from src.data_cleaner import clean_financial_data

    raw_df, _ = load_financial_document("data/sample_financial_data.csv")
    clean_df, _ = clean_financial_data(raw_df)
    kpis = calculate_financial_kpis(clean_df)

    print("--- Core Financial KPIs ---")
    for key, val in kpis.items():
        print(f"{key}: {val}")