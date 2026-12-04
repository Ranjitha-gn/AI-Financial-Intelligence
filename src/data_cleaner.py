import re
import pandas as pd
import numpy as np


# Exact lowercase aliases mapped to our standard 10-column schema
COLUMN_ALIASES = {
    "id": "Transaction ID",
    "txn id": "Transaction ID",
    "transaction_id": "Transaction ID",
    "transaction id": "Transaction ID",
    "invoice id": "Transaction ID",
    "order id": "Transaction ID",
    "date": "Transaction Date",
    "txn date": "Transaction Date",
    "transaction_date": "Transaction Date",
    "transaction date": "Transaction Date",
    "invoice date": "Transaction Date",
    "order date": "Transaction Date",
    "posting date": "Transaction Date",
    "entry date": "Transaction Date",
    "bill date": "Transaction Date",
    "month": "Transaction Date",
    "period": "Transaction Date",
    "timestamp": "Transaction Date",
    "desc": "Description",
    "description": "Description",
    "details": "Description",
    "narration": "Description",
    "note": "Description",
    "notes": "Description",
    "memo": "Description",
    "particulars": "Description",
    "remark": "Description",
    "remarks": "Description",
    "item": "Description",
    "type": "Transaction Type",
    "transaction_type": "Transaction Type",
    "transaction type": "Transaction Type",
    "income/expense": "Transaction Type",
    "dr/cr": "Transaction Type",
    "credit/debit": "Transaction Type",
    "cash flow type": "Transaction Type",
    "amount": "Amount",
    "amt": "Amount",
    "value": "Amount",
    "transaction amount": "Amount",
    "transaction_amount": "Amount",
    "total amount": "Amount",
    "net amount": "Amount",
    "income": "Revenue",
    "revenue": "Revenue",
    "total revenue": "Revenue",
    "credit": "Revenue",
    "sales": "Revenue",
    "total sales": "Revenue",
    "inflow": "Revenue",
    "cash inflow": "Revenue",
    "expense": "Expense",
    "expenses": "Expense",
    "total expense": "Expense",
    "total expenses": "Expense",
    "debit": "Expense",
    "cost": "Expense",
    "outflow": "Expense",
    "cash outflow": "Expense",
    "cat": "Category",
    "category": "Category",
    "expense category": "Category",
    "department": "Category",
    "payment": "Payment Method",
    "payment_method": "Payment Method",
    "payment method": "Payment Method",
    "payment mode": "Payment Method",
    "mode": "Payment Method",
    "account": "Payment Method",
    "account name": "Payment Method",
    "opening_balance": "Opening Balance",
    "opening balance": "Opening Balance",
    "closing_balance": "Closing Balance",
    "closing balance": "Closing Balance",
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


def normalize_header_key(col_name: str) -> str:
    """Strips currency/unit brackets like (INR) or ($) and normalizes separators."""
    s = str(col_name).strip().lower()
    s = re.sub(r"\(.*?\)|\[.*?\]", "", s)
    s = s.replace("_", " ").replace("-", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def promote_banner_header_if_needed(df: pd.DataFrame) -> pd.DataFrame:
    """If an Excel sheet has a title row above the actual column headers, promote the real header."""
    unnamed_count = sum(str(c).startswith("Unnamed:") for c in df.columns)
    if len(df.columns) > 0 and unnamed_count >= len(df.columns) / 2 and len(df) > 1:
        for idx in range(min(5, len(df))):
            row_vals = df.iloc[idx].dropna().astype(str).str.strip().tolist()
            if len(row_vals) >= 3:
                new_cols = [
                    str(v).strip() if pd.notna(v) and str(v).strip() != "" else f"Col_{i}"
                    for i, v in enumerate(df.iloc[idx])
                ]
                df = df.iloc[idx + 1:].copy()
                df.columns = new_cols
                df.reset_index(drop=True, inplace=True)
                break
    return df


def standardize_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, set[str]]:
    """Maps exact and keyword-matched column names to our standard schema."""
    df = promote_banner_header_if_needed(df.copy())
    new_names = {}
    used_targets = set()

    # Pass 1: Exact alias matching after stripping units like (INR), ($), etc.
    for col in df.columns:
        clean_key = normalize_header_key(col)
        target = COLUMN_ALIASES.get(clean_key)
        if target and target not in used_targets:
            new_names[col] = target
            used_targets.add(target)

    # Pass 2: Keyword fallback matching for any unmapped essential fields
    for col in df.columns:
        if col in new_names:
            continue
        clean_key = normalize_header_key(col)

        if "Transaction Date" not in used_targets and any(
            k in clean_key for k in ["date", "time", "month", "period"]
        ):
            new_names[col] = "Transaction Date"
            used_targets.add("Transaction Date")
        elif "Revenue" not in used_targets and any(
            k in clean_key for k in ["revenue", "income", "credit", "sale", "inflow", "receipt"]
        ):
            new_names[col] = "Revenue"
            used_targets.add("Revenue")
        elif (
            "Expense" not in used_targets
            and "method" not in clean_key
            and "mode" not in clean_key
            and any(k in clean_key for k in ["expense", "debit", "cost", "outflow", "spend", "payment"])
        ):
            new_names[col] = "Expense"
            used_targets.add("Expense")
        elif "Amount" not in used_targets and any(
            k in clean_key for k in ["amount", "amt", "value", "price", "total"]
        ):
            new_names[col] = "Amount"
            used_targets.add("Amount")
        elif "Transaction Type" not in used_targets and any(
            k in clean_key for k in ["type", "flow", "direction", "dr", "cr"]
        ):
            new_names[col] = "Transaction Type"
            used_targets.add("Transaction Type")
        elif "Category" not in used_targets and any(
            k in clean_key for k in ["cat", "dept", "department", "segment", "head"]
        ):
            new_names[col] = "Category"
            used_targets.add("Category")
        elif "Description" not in used_targets and any(
            k in clean_key for k in ["desc", "note", "detail", "narr", "particular", "remark", "item", "vendor", "merchant"]
        ):
            new_names[col] = "Description"
            used_targets.add("Description")
        elif "Payment Method" not in used_targets and any(
            k in clean_key for k in ["method", "mode", "account", "channel"]
        ):
            new_names[col] = "Payment Method"
            used_targets.add("Payment Method")
        else:
            new_names[col] = str(col).strip()

    df.rename(columns=new_names, inplace=True)
    present_in_raw = set(df.columns)

    # Ensure all 10 standard columns exist
    for col in STANDARD_COLUMNS:
        if col not in df.columns:
            if col in ["Revenue", "Expense", "Opening Balance", "Closing Balance"]:
                df[col] = 0.0
            elif col == "Transaction ID":
                df[col] = [f"TXN{i+1:04d}" for i in range(len(df))]
            else:
                df[col] = np.nan

    return df, present_in_raw


def parse_flexible_dates(series: pd.Series) -> pd.Series:
    """Parses string dates, timestamps, YYYY-MM periods, and Excel serial numbers."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series

    # Handle Excel numeric serial dates (e.g., 45292 -> 2024-01-01)
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_datetime(series, unit="D", origin="1899-12-30", errors="coerce")

    parsed = pd.to_datetime(series, format="mixed", dayfirst=True, errors="coerce")

    # Fallback if numeric serial dates were stored as strings
    if parsed.isna().all():
        numeric_dates = pd.to_numeric(series, errors="coerce")
        if numeric_dates.notna().any():
            parsed = pd.to_datetime(numeric_dates, unit="D", origin="1899-12-30", errors="coerce")

    return parsed


def clean_numeric_series(series: pd.Series, allow_negative: bool = False) -> pd.Series:
    """Removes currency symbols/commas and converts values safely to float."""
    cleaned = (
        series.astype(str)
        .str.replace(r"[₹$€£,\s]", "", regex=True)
        .replace(["", "nan", "None", "null", "-"], np.nan)
    )
    numeric = pd.to_numeric(cleaned, errors="coerce").fillna(0.0)
    if not allow_negative:
        numeric = numeric.abs()
    return numeric.round(2)


def clean_financial_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Cleans and validates a raw financial DataFrame (supports both separate
    Revenue/Expense columns and single Amount + Type datasets).
    """
    print("[FinSight Cleaner] Raw columns detected:", list(raw_df.columns))
    initial_rows = len(raw_df)
    df, present_in_raw = standardize_columns(raw_df)
    print("[FinSight Cleaner] Mapped columns:", list(present_in_raw))

    # 1. Remove exact duplicate rows and duplicate Transaction IDs
    before_dedup = len(df)
    df = df.drop_duplicates()
    if "Transaction ID" in present_in_raw and df["Transaction ID"].notna().any():
        df = df.drop_duplicates(subset=["Transaction ID"], keep="first")
    duplicates_removed = before_dedup - len(df)

    # 2. Parse Transaction Date flexibly
    if "Transaction Date" in present_in_raw:
        df["Transaction Date"] = parse_flexible_dates(df["Transaction Date"])
        invalid_dates = int(df["Transaction Date"].isna().sum())
        df = df.dropna(subset=["Transaction Date"])
    else:
        # Assign sequential daily dates if the dataset has no date column
        invalid_dates = 0
        df["Transaction Date"] = pd.date_range(end=pd.Timestamp.today().normalize(), periods=len(df), freq="D")

    # 3. Clean numerical columns or split single 'Amount' column into Revenue / Expense
    has_split_cols = ("Revenue" in present_in_raw) or ("Expense" in present_in_raw)

    if has_split_cols:
        df["Revenue"] = clean_numeric_series(df["Revenue"], allow_negative=False)
        df["Expense"] = clean_numeric_series(df["Expense"], allow_negative=False)
    elif "Amount" in df.columns:
        raw_amount = clean_numeric_series(df["Amount"], allow_negative=True)
        tx_type = (
            df["Transaction Type"]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.lower()
        )

        income_keywords = ("income", "credit", "cr", "inflow", "revenue", "sale", "deposit", "earning", "receipt", "+")
        expense_keywords = ("expense", "debit", "dr", "outflow", "cost", "purchase", "withdrawal", "payment", "spend", "-")

        is_income = tx_type.apply(lambda x: any(k == x or k in x for k in income_keywords))
        is_expense = tx_type.apply(lambda x: any(k == x or k in x for k in expense_keywords))

        df["Revenue"] = np.where(
            is_income,
            raw_amount.abs(),
            np.where(~is_expense & (raw_amount > 0), raw_amount, 0.0)
        )
        df["Expense"] = np.where(
            is_expense,
            raw_amount.abs(),
            np.where(~is_income & (raw_amount < 0), raw_amount.abs(), 0.0)
        )
        df["Revenue"] = pd.Series(df["Revenue"], index=df.index).round(2)
        df["Expense"] = pd.Series(df["Expense"], index=df.index).round(2)

    df["Opening Balance"] = clean_numeric_series(df["Opening Balance"], allow_negative=True)
    df["Closing Balance"] = clean_numeric_series(df["Closing Balance"], allow_negative=True)

    # 4. Handle missing text values
    missing_desc = int(df["Description"].isna().sum())
    df["Description"] = df["Description"].fillna("No Description").astype(str).str.strip()

    missing_cat = int(df["Category"].isna().sum())
    df["Category"] = df["Category"].fillna("Uncategorized").astype(str).str.strip()

    missing_pm = int(df["Payment Method"].isna().sum())
    df["Payment Method"] = df["Payment Method"].fillna("Unknown").astype(str).str.strip()

    # 5. Standardize Category casing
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

    # 7. Remove invalid zero-value records
    before_zero_filter = len(df)
    df = df[(df["Revenue"] > 0) | (df["Expense"] > 0)]
    invalid_zero_rows = before_zero_filter - len(df)

    # 8. Sort chronologically and reset index
    df = df.sort_values(by="Transaction Date").reset_index(drop=True)

    # Compute running Closing Balance if the uploaded dataset did not include balances
    if "Closing Balance" not in present_in_raw and len(df) > 0:
        df["Closing Balance"] = (df["Revenue"] - df["Expense"]).cumsum().round(2)

    df = df[STANDARD_COLUMNS]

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


if __name__ == "__main__":
    from src.data_loader import load_financial_document

    raw_df, load_msg = load_financial_document("data/sample_financial_data.csv")
    print(load_msg)

    cleaned_df, report = clean_financial_data(raw_df)
    print("\n--- Data Cleaning Report ---")
    for key, value in report.items():
        print(f"{key}: {value}")