import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import IsolationForest
from sklearn.metrics import mean_absolute_error, r2_score


def forecast_financials(
    monthly_df: pd.DataFrame,
    current_closing_balance: float = 0.0,
    periods: int = 3,
) -> dict:
    """
    Forecasts future monthly Revenue, Expense, and Net Cash Flow using Linear Regression.
    Requires at least 3 months of historical data to avoid unrealistic predictions.
    """
    if monthly_df.empty or len(monthly_df) < 3:
        return {
            "status": "insufficient_data",
            "message": (
                f"At least 3 months of historical data are required for forecasting "
                f"(currently found {len(monthly_df)} month(s))."
            ),
            "forecast_df": pd.DataFrame(),
            "combined_df": pd.DataFrame(),
            "cash_shortage_alert": False,
            "cash_shortage_months": [],
            "metrics": {},
        }

    df = monthly_df.copy().reset_index(drop=True)
    df["Month_Index"] = np.arange(len(df))

    X = df[["Month_Index"]].values
    y_rev = df["Revenue"].values
    y_exp = df["Expense"].values

    # Train separate Linear Regression models for Revenue and Expense
    rev_model = LinearRegression()
    rev_model.fit(X, y_rev)

    exp_model = LinearRegression()
    exp_model.fit(X, y_exp)

    # Evaluate historical fit (MAE in ₹ and R² score)
    rev_pred_hist = rev_model.predict(X)
    exp_pred_hist = exp_model.predict(X)

    metrics = {
        "revenue_mae": round(float(mean_absolute_error(y_rev, rev_pred_hist)), 2),
        "revenue_r2": round(float(r2_score(y_rev, rev_pred_hist)), 3),
        "expense_mae": round(float(mean_absolute_error(y_exp, exp_pred_hist)), 2),
        "expense_r2": round(float(r2_score(y_exp, exp_pred_hist)), 3),
    }

    # Generate future month labels (e.g., 2026-01, 2026-02, 2026-03)
    last_period = pd.Period(df["Month"].iloc[-1], freq="M")
    future_indices = np.arange(len(df), len(df) + periods).reshape(-1, 1)
    future_months = [str(last_period + i) for i in range(1, periods + 1)]

    # Predict future values (clipped at 0 so revenue/expense are never negative)
    pred_rev = np.maximum(rev_model.predict(future_indices), 0.0)
    pred_exp = np.maximum(exp_model.predict(future_indices), 0.0)
    pred_cash_flow = pred_rev - pred_exp

    # Project future Closing Cash Balance & check for potential cash shortages
    projected_balances = []
    shortage_months = []
    running_balance = float(current_closing_balance)

    for i in range(periods):
        running_balance = round(running_balance + float(pred_cash_flow[i]), 2)
        projected_balances.append(running_balance)
        # Flag shortage if monthly net cash flow is negative OR projected cash drops below ₹50,000
        if pred_cash_flow[i] < 0 or running_balance < 50000:
            shortage_months.append(future_months[i])

    forecast_df = pd.DataFrame({
        "Month": future_months,
        "Revenue": np.round(pred_rev, 2),
        "Expense": np.round(pred_exp, 2),
        "Net Profit": np.round(pred_cash_flow, 2),
        "Net Cash Flow": np.round(pred_cash_flow, 2),
        "Projected Cash Balance": projected_balances,
        "Type": "Predicted",
    })

    # Combine Actual + Predicted into one clean DataFrame for plotting
    actual_df = df[["Month", "Revenue", "Expense", "Net Profit", "Net Cash Flow"]].copy()
    actual_df["Type"] = "Actual"
    combined_df = pd.concat(
        [actual_df, forecast_df[["Month", "Revenue", "Expense", "Net Profit", "Net Cash Flow", "Type"]]],
        ignore_index=True,
    )

    return {
        "status": "success",
        "message": f"Successfully forecasted the next {periods} months using Linear Regression.",
        "forecast_df": forecast_df,
        "combined_df": combined_df,
        "cash_shortage_alert": len(shortage_months) > 0,
        "cash_shortage_months": shortage_months,
        "metrics": metrics,
    }


def detect_anomalies(df: pd.DataFrame, contamination: float = 0.05) -> tuple[pd.DataFrame, str]:
    """
    Detects unusually high expenses using Scikit-learn's Isolation Forest.
    Uses both raw Expense amount and Expense-to-Category-Average ratio as features.
    """
    expenses_df = df[df["Expense"] > 0].copy()

    if len(expenses_df) < 10:
        return (
            pd.DataFrame(),
            "At least 10 expense transactions are required for reliable anomaly detection.",
        )

    # Feature Engineering: compare each expense against its own category's average
    cat_avg = expenses_df.groupby("Category")["Expense"].transform("mean")
    expenses_df["Category Avg"] = cat_avg.round(2)
    expenses_df["Ratio to Avg"] = (expenses_df["Expense"] / cat_avg.replace(0, 1)).round(2)

    features = expenses_df[["Expense", "Ratio to Avg"]].values

    # Train Isolation Forest
    iso_forest = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=42,
    )
    expenses_df["Anomaly_Flag"] = iso_forest.fit_predict(features)

    # Filter only flagged anomalies (-1) that are actually ABOVE average (ignore unusually tiny expenses)
    anomalies = expenses_df[
        (expenses_df["Anomaly_Flag"] == -1) & (expenses_df["Ratio to Avg"] > 1.5)
    ].copy()

    if anomalies.empty:
        return pd.DataFrame(), "No unusual spending spikes were detected."

    anomalies["Reason"] = anomalies.apply(
        lambda r: f"₹{r['Expense']:,.2f} is {r['Ratio to Avg']}x higher than the {r['Category']} average (₹{r['Category Avg']:,.2f})",
        axis=1,
    )

    result_cols = [
        "Transaction ID",
        "Transaction Date",
        "Category",
        "Description",
        "Expense",
        "Category Avg",
        "Ratio to Avg",
        "Reason",
    ]
    anomalies = anomalies[result_cols].sort_values(by="Expense", ascending=False).reset_index(drop=True)

    return anomalies, f"Detected {len(anomalies)} unusual expense transaction(s)."


# Quick local test block
if __name__ == "__main__":
    from src.data_loader import load_financial_document
    from src.data_cleaner import clean_financial_data
    from src.financial_calc import calculate_financial_kpis
    from src.financial_analysis import get_monthly_summary

    raw_df, _ = load_financial_document("data/sample_financial_data.csv")
    clean_df, _ = clean_financial_data(raw_df)
    kpis = calculate_financial_kpis(clean_df)
    monthly_df = get_monthly_summary(clean_df)

    print("--- 1. Financial Forecasting (Next 3 Months) ---")
    forecast_res = forecast_financials(monthly_df, current_closing_balance=kpis["closing_balance"], periods=3)
    print(forecast_res["message"])
    print("Model Metrics:", forecast_res["metrics"])
    print("Cash Shortage Alert:", forecast_res["cash_shortage_alert"])
    print(forecast_res["forecast_df"])

    print("\n--- 2. Anomaly Detection ---")
    anomalies_df, anomaly_msg = detect_anomalies(clean_df)
    print(anomaly_msg)
    if not anomalies_df.empty:
        print(anomalies_df[["Transaction ID", "Category", "Expense", "Ratio to Avg", "Reason"]])