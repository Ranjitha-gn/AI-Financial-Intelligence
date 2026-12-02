import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

# Set a fixed seed so the generated data is consistent every time you run it
np.random.seed(42)
random.seed(42)

def generate_financial_data():
    records = []
    start_date = datetime(2025, 1, 1)
    opening_balance = 500000.0  # Starting business cash balance: ₹5,00,000
    txn_counter = 1001

    income_categories = {
        "Product Sales": (45000, 120000),
        "Consulting Services": (30000, 85000),
        "Subscription Revenue": (20000, 50000),
    }

    expense_categories = {
        "COGS": (20000, 55000),          # Cost of Goods Sold (for Gross Profit)
        "Salaries": (60000, 90000),
        "Rent": (25000, 25000),          # Fixed monthly rent
        "Marketing": (10000, 28000),
        "Software & Cloud": (5000, 15000),
        "Utilities": (4000, 10000),
        "Travel & Operations": (6000, 18000),
    }

    payment_methods = ["UPI", "NEFT", "Bank Transfer", "Credit Card", "Cash"]

    # Generate 12 months of transactions (Jan 2025 to Dec 2025)
    for month in range(1, 13):
        # 1. Fixed monthly Rent & Salaries
        for fixed_cat in ["Rent", "Salaries"]:
            day = 5 if fixed_cat == "Rent" else 1
            date_str = datetime(2025, month, day).strftime("%Y-%m-%d")
            low, high = expense_categories[fixed_cat]
            expense = round(random.uniform(low, high), 2)
            closing_balance = round(opening_balance - expense, 2)

            records.append({
                "Transaction ID": f"TXN{txn_counter}",
                "Transaction Date": date_str,
                "Description": f"Monthly {fixed_cat} Payment",
                "Transaction Type": "Expense",
                "Revenue": 0.0,
                "Expense": expense,
                "Category": fixed_cat,
                "Payment Method": "Bank Transfer",
                "Opening Balance": opening_balance,
                "Closing Balance": closing_balance,
            })
            opening_balance = closing_balance
            txn_counter += 1

        # 2. Variable Income transactions (5 to 7 per month)
        for _ in range(random.randint(5, 7)):
            day = random.randint(2, 28)
            date_str = datetime(2025, month, day).strftime("%Y-%m-%d")
            cat = random.choice(list(income_categories.keys()))
            low, high = income_categories[cat]
            revenue = round(random.uniform(low, high), 2)
            closing_balance = round(opening_balance + revenue, 2)

            records.append({
                "Transaction ID": f"TXN{txn_counter}",
                "Transaction Date": date_str,
                "Description": f"{cat} - Client Invoice #{random.randint(100, 999)}",
                "Transaction Type": "Income",
                "Revenue": revenue,
                "Expense": 0.0,
                "Category": cat,
                "Payment Method": random.choice(["NEFT", "UPI", "Bank Transfer"]),
                "Opening Balance": opening_balance,
                "Closing Balance": closing_balance,
            })
            opening_balance = closing_balance
            txn_counter += 1

        # 3. Variable Expense transactions (6 to 8 per month)
        var_exp_cats = ["COGS", "Marketing", "Software & Cloud", "Utilities", "Travel & Operations"]
        for _ in range(random.randint(6, 8)):
            day = random.randint(2, 28)
            date_str = datetime(2025, month, day).strftime("%Y-%m-%d")
            cat = random.choice(var_exp_cats)
            low, high = expense_categories[cat]
            expense = round(random.uniform(low, high), 2)
            closing_balance = round(opening_balance - expense, 2)

            records.append({
                "Transaction ID": f"TXN{txn_counter}",
                "Transaction Date": date_str,
                "Description": f"{cat} - Vendor Bill #{random.randint(200, 899)}",
                "Transaction Type": "Expense",
                "Revenue": 0.0,
                "Expense": expense,
                "Category": cat,
                "Payment Method": random.choice(payment_methods),
                "Opening Balance": opening_balance,
                "Closing Balance": closing_balance,
            })
            opening_balance = closing_balance
            txn_counter += 1

    # Sort all records chronologically and recalculate running balances cleanly
    df = pd.DataFrame(records)
    df["Transaction Date"] = pd.to_datetime(df["Transaction Date"])
    df = df.sort_values(by="Transaction Date").reset_index(drop=True)

    # Inject 3 realistic financial anomalies (unusual expense spikes) for ML testing
    anomaly_indices = [40, 95, 140]
    for idx in anomaly_indices:
        if idx < len(df) and df.loc[idx, "Transaction Type"] == "Expense":
            df.loc[idx, "Expense"] = round(df.loc[idx, "Expense"] * 4.5, 2)
            df.loc[idx, "Description"] = f"Urgent Bulk {df.loc[idx, 'Category']} Charge"

    # Recalculate exact Opening and Closing Balances after sorting & anomalies
    running_bal = 500000.0
    for i in range(len(df)):
        df.loc[i, "Opening Balance"] = round(running_bal, 2)
        running_bal = running_bal + df.loc[i, "Revenue"] - df.loc[i, "Expense"]
        df.loc[i, "Closing Balance"] = round(running_bal, 2)

    # Format date back to clean YYYY-MM-DD string
    df["Transaction Date"] = df["Transaction Date"].dt.strftime("%Y-%m-%d")

    # Intentionally add 2 missing descriptions & 2 duplicate rows to test Phase 5 cleaning
    df.loc[10, "Description"] = np.nan
    df.loc[50, "Description"] = np.nan
    df = pd.concat([df, df.iloc[[5, 20]]], ignore_index=True)

    # Save to both CSV and Excel formats
    csv_path = "data/sample_financial_data.csv"
    excel_path = "data/sample_financial_data.xlsx"

    df.to_csv(csv_path, index=False)
    df.to_excel(excel_path, index=False, engine="openpyxl")

    print(f"Success! Generated {len(df)} rows.")
    print(f"Saved CSV to:   {csv_path}")
    print(f"Saved Excel to: {excel_path}")

if __name__ == "__main__":
    generate_financial_data()