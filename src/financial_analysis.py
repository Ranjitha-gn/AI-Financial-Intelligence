import pandas as pd


def get_monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Groups transactions by Year-Month and computes Revenue, Expense, Net Profit, and Cash Flow."""
    if df.empty:
        return pd.DataFrame(columns=["Month", "Revenue", "Expense", "Net Profit", "Net Cash Flow"])

    temp = df.copy()
    temp["Month"] = temp["Transaction Date"].dt.to_period("M").astype(str)

    monthly = (
        temp.groupby("Month", as_index=False)
        .agg(
            Revenue=("Revenue", "sum"),
            Expense=("Expense", "sum"),
        )
        .sort_values("Month")
    )

    monthly["Net Profit"] = (monthly["Revenue"] - monthly["Expense"]).round(2)
    monthly["Net Cash Flow"] = monthly["Net Profit"]
    monthly["Revenue"] = monthly["Revenue"].round(2)
    monthly["Expense"] = monthly["Expense"].round(2)

    return monthly.reset_index(drop=True)


def get_quarterly_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Groups transactions by Quarter (e.g., 2025Q1) and computes quarterly financial performance."""
    if df.empty:
        return pd.DataFrame(columns=["Quarter", "Revenue", "Expense", "Net Profit", "Profit Margin (%)"])

    temp = df.copy()
    temp["Quarter"] = temp["Transaction Date"].dt.to_period("Q").astype(str)

    quarterly = (
        temp.groupby("Quarter", as_index=False)
        .agg(
            Revenue=("Revenue", "sum"),
            Expense=("Expense", "sum"),
        )
        .sort_values("Quarter")
    )

    quarterly["Net Profit"] = (quarterly["Revenue"] - quarterly["Expense"]).round(2)
    quarterly["Profit Margin (%)"] = quarterly.apply(
        lambda row: round((row["Net Profit"] / row["Revenue"]) * 100, 2) if row["Revenue"] > 0 else 0.0,
        axis=1,
    )
    quarterly["Revenue"] = quarterly["Revenue"].round(2)
    quarterly["Expense"] = quarterly["Expense"].round(2)

    return quarterly.reset_index(drop=True)


def get_expense_category_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Returns total spending and percentage share for each expense category."""
    expenses_df = df[df["Expense"] > 0].copy()
    if expenses_df.empty:
        return pd.DataFrame(columns=["Category", "Total Expense", "Share (%)"])

    breakdown = (
        expenses_df.groupby("Category", as_index=False)
        .agg(Total_Expense=("Expense", "sum"))
        .rename(columns={"Total_Expense": "Total Expense"})
        .sort_values("Total Expense", ascending=False)
    )

    total_exp = breakdown["Total Expense"].sum()
    breakdown["Total Expense"] = breakdown["Total Expense"].round(2)
    breakdown["Share (%)"] = ((breakdown["Total Expense"] / total_exp) * 100).round(2)

    return breakdown.reset_index(drop=True)


def get_key_highlights(monthly_df: pd.DataFrame, expense_breakdown_df: pd.DataFrame) -> dict:
    """Extracts quick business highlights (best/worst month, top expense category)."""
    highlights = {}

    if not monthly_df.empty:
        best_row = monthly_df.loc[monthly_df["Net Profit"].idxmax()]
        worst_row = monthly_df.loc[monthly_df["Net Profit"].idxmin()]
        highlights["best_profit_month"] = str(best_row["Month"])
        highlights["best_profit_value"] = float(best_row["Net Profit"])
        highlights["worst_profit_month"] = str(worst_row["Month"])
        highlights["worst_profit_value"] = float(worst_row["Net Profit"])

    if not expense_breakdown_df.empty:
        top_cat = expense_breakdown_df.iloc[0]
        highlights["top_expense_category"] = str(top_cat["Category"])
        highlights["top_expense_amount"] = float(top_cat["Total Expense"])
        highlights["top_expense_share_pct"] = float(top_cat["Share (%)"])

    return highlights


# Quick local test block
if __name__ == "__main__":
    from src.data_loader import load_financial_document
    from src.data_cleaner import clean_financial_data

    raw_df, _ = load_financial_document("data/sample_financial_data.csv")
    clean_df, _ = clean_financial_data(raw_df)

    monthly = get_monthly_summary(clean_df)
    quarterly = get_quarterly_summary(clean_df)
    exp_cat = get_expense_category_breakdown(clean_df)
    highlights = get_key_highlights(monthly, exp_cat)

    print("--- Monthly Summary (First 5 Months) ---")
    print(monthly.head())

    print("\n--- Quarterly Performance ---")
    print(quarterly)

    print("\n--- Expense Category Breakdown ---")
    print(exp_cat)

    print("\n--- Key Highlights ---")
    for k, v in highlights.items():
        print(f"{k}: {v}")