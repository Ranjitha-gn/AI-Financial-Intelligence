import os
import re
import pandas as pd
from pypdf import PdfReader


def load_csv(file_source) -> pd.DataFrame:
    """Reads a CSV file from a file path or Streamlit UploadedFile."""
    try:
        return pd.read_csv(file_source)
    except UnicodeDecodeError:
        # Fallback encoding for older Windows/Excel-exported CSV files
        if hasattr(file_source, "seek"):
            file_source.seek(0)
        return pd.read_csv(file_source, encoding="latin1")


def load_excel(file_source) -> pd.DataFrame:
    """Reads an Excel (.xlsx / .xls) file using OpenPyXL."""
    return pd.read_excel(file_source, engine="openpyxl")


def parse_pdf_text_to_dataframe(raw_text: str) -> pd.DataFrame:
    """
    Attempts to parse structured transaction lines from digital PDF text.
    Supports lines containing a date (YYYY-MM-DD or DD/MM/YYYY) and numeric amounts.
    """
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    records = []

    # Regex to match dates like 2025-01-15 or 15/01/2025 or 15-01-2025
    date_pattern = re.compile(r"(\d{4}-\d{2}-\d{2}|\d{2}[/-]\d{2}[/-]\d{4})")
    # Regex to match currency numbers like 25,000.00 or 1500.50
    amount_pattern = re.compile(r"\b\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?\b")

    txn_id = 1
    for line in lines:
        date_match = date_pattern.search(line)
        if not date_match:
            continue

        txn_date = date_match.group(1)
        # Remove the date from the line to inspect description and numbers
        remaining = line.replace(txn_date, "", 1).strip()
        amounts = amount_pattern.findall(remaining)

        if not amounts:
            continue

        # Take the last number on the line as the primary amount
        amount_val = float(amounts[-1].replace(",", ""))
        # Clean description by removing trailing numbers
        description = re.sub(r"\b\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?\b", "", remaining).strip(" -|,\t")
        if not description:
            description = "PDF Extracted Transaction"

        # Simple keyword check to classify Income vs Expense
        lower_line = line.lower()
        is_income = any(word in lower_line for word in ["income", "credit", "cr", "sales", "revenue", "invoice", "deposit"])

        records.append({
            "Transaction ID": f"PDF{txn_id:04d}",
            "Transaction Date": txn_date,
            "Description": description,
            "Transaction Type": "Income" if is_income else "Expense",
            "Revenue": amount_val if is_income else 0.0,
            "Expense": 0.0 if is_income else amount_val,
            "Category": "Uncategorized",
            "Payment Method": "Unknown",
            "Opening Balance": 0.0,
            "Closing Balance": 0.0,
        })
        txn_id += 1

    return pd.DataFrame(records)


def load_pdf(file_source) -> tuple[pd.DataFrame, str]:
    """
    Extracts text from a PDF using PyPDF.
    Distinguishes between digitally readable PDFs and scanned (image-based) PDFs.
    Returns: (DataFrame, status_message)
    """
    reader = PdfReader(file_source)
    extracted_pages = []

    for page in reader.pages:
        text = page.extract_text()
        if text:
            extracted_pages.append(text)

    full_text = "\n".join(extracted_pages).strip()

    # If almost no text was extracted, it is likely a scanned/image-based PDF
    if len(full_text) < 20:
        raise ValueError(
            "This PDF appears to be a scanned or image-based document with no selectable text. "
            "OCR (Optical Character Recognition) is required to read scanned PDFs. "
            "Please upload a digitally generated PDF, Excel (.xlsx), or CSV file."
        )

    df = parse_pdf_text_to_dataframe(full_text)

    if df.empty:
        raise ValueError(
            "Text was extracted from the PDF, but no structured financial transaction rows "
            "(dates and amounts) were detected. Please upload a tabular statement in Excel, CSV, or digital PDF format."
        )

    return df, f"Successfully extracted {len(df)} transactions from digital PDF."


def load_financial_document(file_source, filename: str = None) -> tuple[pd.DataFrame, str]:
    """
    Main entry point to load CSV, Excel, or PDF financial documents.
    Works with both local file paths (str) and Streamlit UploadedFile objects.
    Returns: (DataFrame, status_message)
    """
    # Determine the filename and extension
    if filename is None:
        if isinstance(file_source, str):
            filename = os.path.basename(file_source)
        elif hasattr(file_source, "name"):
            filename = file_source.name
        else:
            raise ValueError("Unable to determine the file name or format.")

    ext = os.path.splitext(filename)[1].lower()

    if ext == ".csv":
        df = load_csv(file_source)
        return df, f"Successfully loaded CSV file '{filename}' ({len(df)} rows)."

    elif ext in [".xlsx", ".xls"]:
        if ext == ".xls":
            raise ValueError(
                "Legacy '.xls' format is not supported by OpenPyXL. "
                "Please open the file in Excel and save it as '.xlsx' or '.csv'."
            )
        df = load_excel(file_source)
        return df, f"Successfully loaded Excel file '{filename}' ({len(df)} rows)."

    elif ext == ".pdf":
        return load_pdf(file_source)

    else:
        raise ValueError(
            f"Unsupported file format '{ext}'. Please upload a .csv, .xlsx, or .pdf file."
        )


# Quick local test block (runs only when you execute this file directly)
if __name__ == "__main__":
    print("--- Testing CSV Loader ---")
    df_csv, msg_csv = load_financial_document("data/sample_financial_data.csv")
    print(msg_csv)
    print(df_csv.head(3))

    print("\n--- Testing Excel Loader ---")
    df_xlsx, msg_xlsx = load_financial_document("data/sample_financial_data.xlsx")
    print(msg_xlsx)
    print(df_xlsx.head(3))