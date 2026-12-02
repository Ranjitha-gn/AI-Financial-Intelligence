# FinSight AI — AI-Powered Financial Intelligence & Decision Support System

**FinSight AI** is an end-to-end financial analytics, machine learning forecasting, and Generative AI decision-support web application built for Small and Medium Enterprises (SMEs). It transforms raw financial statements (CSV, Excel, and digital PDFs) into verified KPIs, interactive visual dashboards, cash-flow forecasts, anomaly alerts, natural-language financial Q&A, and boardroom-ready PDF executive reports.

---

## Key Features

- **Multi-Format Data Ingestion & Automated Cleaning:** Supports `.csv`, `.xlsx`, and text-based `.pdf` bank/ledger statements. Automatically standardizes column headers, parses dates, removes duplicate entries, handles missing values, and classifies inflows vs. outflows.
- **Deterministic Financial Calculation Engine:** Computes verified KPIs including Total Revenue, Total Expenses, Gross Profit, Net Profit, Profit Margin (%), Net Cash Flow, and Opening/Closing Cash Balances.
- **Interactive Analytics Dashboard:** Built with **Streamlit** and **Plotly**, featuring Monthly Revenue vs. Expense comparisons, Net Profit trends, Expense Category breakdowns, Cash Flow trajectories, and Quarterly performance charts.
- **Machine Learning Forecasting & Risk Detection:**
  - **3-Month Cash Flow Forecast:** Predicts upcoming revenue, expenses, and projected cash balances using Scikit-learn regression models, flagging potential cash-shortage months early.
  - **Expense Anomaly Detection:** Identifies abnormal spending spikes and flags high-risk transactions with ratio-to-average explanations.
- **Zero-Hallucination GenAI Financial Assistant:** Powered by **Groq API (`openai/gpt-oss-120b`)**, grounded strictly on pre-computed financial summaries so the LLM explains insights and answers business questions without inventing numbers.
- **One-Click Boardroom PDF Reports:** Generates downloadable A4 executive reports using **ReportLab** complete with KPI tables, vector bar charts, anomaly logs, ML forecasts, and AI recommendations.

---

## System Architecture

```text
AI-Financial-Intelligence/
├── app.py                      # Main Streamlit SaaS web dashboard & UI state manager
├── requirements.txt            # Python dependencies
├── data/                       # Sample SME datasets (.csv, .xlsx, .pdf)
├── reports/                    # Generated ReportLab PDF executive reports
└── src/
    ├── data_loader.py          # CSV, Excel, and PyPDF statement parser
    ├── data_cleaner.py         # Schema normalization, deduplication & validation
    ├── financial_calc.py       # Verified KPI & cash-flow arithmetic engine
    ├── financial_analysis.py   # Monthly/Quarterly aggregations & category insights
    ├── ml_models.py            # Scikit-learn 3-month forecasting & anomaly detection
    ├── ai_assistant.py         # Context-grounded Groq LLM assistant & summary generator
    ├── visualizer.py           # Interactive Plotly chart builders
    └── report_generator.py     # ReportLab A4 PDF & vector chart builder