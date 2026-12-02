import pandas as pd
import numpy as np


# Common column name aliases mapped to our standard 10-column schema
COLUMN_ALIASES = {
    "id": "Transaction ID",
    "txn id": "Transaction ID",
    "transaction_id": "Transaction ID",
    "date": "Transaction Date",
    "txn date": "Transaction Date",
    "transaction_date": "Transaction Date",
    "desc": "Description",
    "details": "Description",
    "narration": "Description",
    "type": "Transaction Type",
    "transaction_type": "Transaction Type",
    "income": "Revenue",
    "credit": "Revenue",
    "sales": "Revenue",
    "debit": "Expense",
    "cost": "Expense",
    "expenses": "Expense",
    "cat": "Category",
    "payment": "Payment Method",
    "payment_method": "Payment Method",
    "mode": "Payment Method",
    "opening_balance": "Opening Balance",
    "closing_balance": "Closing Balance",
}

STANDARD_COLUMNS = [
    "Transaction ID",
    "Transaction Date",
    "Description",
    "Transaction Type",
    "Revenue",
    "Expense",
    "Category",
    "Payment Method",
    "Opening Balance",
    "Closing Balance",
]


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Renames matching column aliases to standard names and adds missing optional columns."""
    df = df.copy()
    new_names = {}
    for col in df.columns:
        clean_key = str(col).strip().lower()
        if clean_key in COLUMN_ALIASES:
            new_names[col] = COLUMN_ALIASES[clean_key]
        else:
            new_names[col] = str(col).strip()

    df.rename(columns=new_names, inplace=True)

    # Ensure all 10 standard columns exist
    for col in STANDARD_COLUMNS:
        if col not in df.columns:
            if col in ["Revenue", "Expense", "Opening Balance", "Closing Balance"]:
                df[col] = 0.0
            elif col == "Transaction ID":
                df[col] = [f"TXN{i+1:04d}" for i in range(len(df))]
            else:
                df[col] = np.nan

    return df


def clean_numeric_series(series: pd.Series, allow_negative: bool = False) -> pd.Series:
    """Removes currency symbols/commas and converts values safely to float."""
    cleaned = (
        series.astype(str)
        .str.replace(r"[₹$,\s]", "", regex=True)
        .replace(["", "nan", "None", "null", "-"], np.nan)
    )
    numeric = pd.to_numeric(cleaned, errors="coerce").fillna(0.0)
    if not allow_negative:
        numeric = numeric.abs()
    return numeric.round(2)


def clean_financial_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Cleans and validates a raw financial DataFrame.
    Returns:
        cleaned_df (pd.DataFrame): Ready for financial calculations and ML.
        report (dict): Summary of all cleaning actions performed.
    """
    initial_rows = len(raw_df)
    df = standardize_columns(raw_df)

    # 1. Remove exact duplicate rows and duplicate Transaction IDs
    before_dedup = len(df)
    df = df.drop_duplicates()
    if df["Transaction ID"].notna().any():
        df = df.drop_duplicates(subset=["Transaction ID"], keep="first")
    duplicates_removed = before_dedup - len(df)

    # 2. Parse Transaction Date and drop rows with invalid dates
    df["Transaction Date"] = pd.to_datetime(df["Transaction Date"], errors="coerce")
    invalid_dates = int(df["Transaction Date"].isna().sum())
    df = df.dropna(subset=["Transaction Date"])

    # 3. Clean numerical columns
    df["Revenue"] = clean_numeric_series(df["Revenue"], allow_negative=False)
    df["Expense"] = clean_numeric_series(df["Expense"], allow_negative=False)
    df["Opening Balance"] = clean_numeric_series(df["Opening Balance"], allow_negative=True)
    df["Closing Balance"] = clean_numeric_series(df["Closing Balance"], allow_negative=True)

    # 4. Handle missing text values
    missing_desc = int(df["Description"].isna().sum())
    df["Description"] = df["Description"].fillna("No Description").astype(str).str.strip()

    missing_cat = int(df["Category"].isna().sum())
    df["Category"] = df["Category"].fillna("Uncategorized").astype(str).str.strip()

    missing_pm = int(df["Payment Method"].isna().sum())
    df["Payment Method"] = df["Payment Method"].fillna("Unknown").astype(str).str.strip()

    # 5. Standardize Category casing (keep acronyms like COGS uppercase)
    def format_category(cat: str) -> str:
        if cat.upper() in ["COGS", "IT", "HR", "GST", "UPI"]:
            return cat.upper()
        return cat.title()

    df["Category"] = df["Category"].apply(format_category)

    # 6. Validate and standardize Transaction Type
    df["Transaction Type"] = np.where(
        df["Revenue"] > 0,
        "Income",
        np.where(df["Expense"] > 0, "Expense", "Unknown")
    )

    # 7. Remove invalid zero-value records (where both Revenue and Expense are 0)
    before_zero_filter = len(df)
    df = df[(df["Revenue"] > 0) | (df["Expense"] > 0)]
    invalid_zero_rows = before_zero_filter - len(df)

    # 8. Sort chronologically and reset index
    df = df.sort_values(by="Transaction Date").reset_index(drop=True)

    cleaning_report = {
        "initial_rows": initial_rows,
        "final_rows": len(df),
        "duplicates_removed": duplicates_removed,
        "invalid_dates_removed": invalid_dates,
        "invalid_zero_rows_removed": invalid_zero_rows,
        "missing_descriptions_filled": missing_desc,
        "missing_categories_filled": missing_cat,
        "missing_payment_methods_filled": missing_pm,
    }

    return df, cleaning_report


# Quick local test block
if __name__ == "__main__":
    from src.data_loader import load_financial_document

    raw_df, load_msg = load_financial_document("data/sample_financial_data.csv")
    print(load_msg)

    cleaned_df, report = clean_financial_data(raw_df)
    print("\n--- Data Cleaning Report ---")
    for key, value in report.items():
        print(f"{key}: {value}")

    print("\n--- First 5 Cleaned Rows ---")
    print(cleaned_df[["Transaction ID", "Transaction Date", "Transaction Type", "Revenue", "Expense", "Category"]].head())