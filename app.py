import streamlit as st
import pandas as pd

from src.data_loader import load_financial_document
from src.data_cleaner import clean_financial_data
from src.financial_calc import calculate_financial_kpis
from src.financial_analysis import (
    get_monthly_summary,
    get_quarterly_summary,
    get_expense_category_breakdown,
    get_key_highlights,
)
from src.ml_models import forecast_financials, detect_anomalies
from src.ai_assistant import (
    build_financial_context,
    answer_financial_question,
    generate_executive_summary,
)
from src.visualizer import (
    plot_monthly_revenue_vs_expense,
    plot_profit_trend,
    plot_expense_breakdown,
    plot_cash_flow_trend,
    plot_quarterly_performance,
    plot_forecast_chart,
)
from src.report_generator import generate_pdf_report

# 1. Page Configuration
st.set_page_config(
    page_title="FinSight AI | Financial Intelligence System",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 2. Custom SaaS CSS Styling
st.markdown(
    """
    <style>
        .main { background-color: #F8FAFC; }
        .kpi-card {
            background-color: #FFFFFF;
            padding: 18px 20px;
            border-radius: 12px;
            border-left: 5px solid #6366F1;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
            margin-bottom: 10px;
        }
        .kpi-title {
            font-size: 13px;
            font-weight: 600;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: 6px;
        }
        .kpi-value {
            font-size: 24px;
            font-weight: 700;
            color: #0F172A;
        }
        .kpi-sub {
            font-size: 12px;
            color: #64748B;
            margin-top: 4px;
        }
        .section-header {
            font-size: 22px;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 12px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_kpi_card(title: str, value: str, subtitle: str = "", border_color: str = "#6366F1"):
    st.markdown(
        f"""
        <div class="kpi-card" style="border-left-color: {border_color};">
            <div class="kpi-title">{title}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def process_uploaded_data(file_source, filename: str):
    """Runs the entire backend pipeline once and stores results in session_state."""
    with st.spinner("Extracting, cleaning, and running ML analytics..."):
        raw_df, load_msg = load_financial_document(file_source, filename=filename)
        clean_df, clean_report = clean_financial_data(raw_df)
        kpis = calculate_financial_kpis(clean_df)
        monthly_df = get_monthly_summary(clean_df)
        quarterly_df = get_quarterly_summary(clean_df)
        expense_df = get_expense_category_breakdown(clean_df)
        highlights = get_key_highlights(monthly_df, expense_df)
        anomalies_df, anomaly_msg = detect_anomalies(clean_df)
        forecast_res = forecast_financials(
            monthly_df,
            current_closing_balance=kpis["closing_balance"],
            periods=3,
        )
        ai_context = build_financial_context(
            kpis, monthly_df, quarterly_df, expense_df, anomalies_df, forecast_res
        )

        st.session_state["data_ready"] = True
        st.session_state["filename"] = filename
        st.session_state["load_msg"] = load_msg
        st.session_state["clean_df"] = clean_df
        st.session_state["clean_report"] = clean_report
        st.session_state["kpis"] = kpis
        st.session_state["monthly_df"] = monthly_df
        st.session_state["quarterly_df"] = quarterly_df
        st.session_state["expense_df"] = expense_df
        st.session_state["highlights"] = highlights
        st.session_state["anomalies_df"] = anomalies_df
        st.session_state["anomaly_msg"] = anomaly_msg
        st.session_state["forecast_res"] = forecast_res
        st.session_state["ai_context"] = ai_context
        st.session_state["chat_history"] = []
        st.session_state["ai_summary"] = None


# 3. Sidebar Navigation & File Upload
with st.sidebar:
    st.title("📊 FinSight AI")
    st.caption("AI-Powered Financial Intelligence & Decision Support System")
    st.divider()

    business_name = st.text_input("Business Name (for Reports)", value="Apex Retail Pvt. Ltd.")
    st.session_state["business_name"] = business_name

    page = st.radio(
        "Navigation",
        [
            "🏠 Home & Upload",
            "📈 Financial Dashboard",
            "📊 Visualizations",
            "🤖 AI Financial Assistant",
            "⚠️ Forecasting & Risk",
            "📄 Financial Reports",
        ],
    )

    st.divider()
    if st.session_state.get("data_ready"):
        st.success(f"Active File: {st.session_state['filename']}")
        st.caption(f"Transactions: {st.session_state['kpis']['total_transactions']}")
    else:
        st.info("Upload a financial file on the Home page to begin.")


# 4. Page Routing
if page == "🏠 Home & Upload":
    st.title("AI-Powered Financial Intelligence & Decision Support System")
    st.write(
        "Upload your business's **Excel (`.xlsx`)**, **CSV (`.csv`)**, or **digital PDF (`.pdf`)** "
        "financial statements to automatically clean data, calculate KPIs, detect spending anomalies, "
        "forecast cash flow, and chat with a Groq-powered AI Financial Advisor."
    )

    col_up, col_demo = st.columns([2, 1])
    with col_up:
        uploaded_file = st.file_uploader(
            "Upload Financial Document",
            type=["csv", "xlsx", "pdf"],
            help="Supported formats: CSV, Excel (.xlsx), and digitally readable PDF.",
        )
        if uploaded_file is not None:
            if st.button("Analyse Uploaded File", type="primary", use_container_width=True):
                try:
                    process_uploaded_data(uploaded_file, uploaded_file.name)
                    st.success("Financial analysis complete! Use the sidebar to explore your dashboard.")
                except Exception as e:
                    st.error(f"Error processing file: {e}")

    with col_demo:
        st.markdown("#### Quick Demo")
        st.write("Want to test immediately? Load the built-in 12-month SME sample dataset.")
        if st.button("Load Sample Dataset", use_container_width=True):
            try:
                process_uploaded_data("data/sample_financial_data.csv", "sample_financial_data.csv")
                st.success("Sample dataset loaded! Explore the tabs on the left.")
            except Exception as e:
                st.error(f"Could not load sample data: {e}")

    if st.session_state.get("data_ready"):
        st.divider()
        st.subheader("Data Cleaning & Validation Summary")
        rep = st.session_state["clean_report"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Raw Rows", rep["initial_rows"])
        c2.metric("Clean Rows", rep["final_rows"])
        c3.metric("Duplicates Removed", rep["duplicates_removed"])
        c4.metric("Missing Fields Fixed", rep["missing_descriptions_filled"] + rep["missing_categories_filled"])

        with st.expander("Preview Cleaned Financial Data (First 15 Rows)"):
            st.dataframe(st.session_state["clean_df"].head(15), use_container_width=True)

elif not st.session_state.get("data_ready"):
    st.warning("No financial data loaded yet. Please go to **🏠 Home & Upload** and upload a file or load the sample dataset.")

elif page == "📈 Financial Dashboard":
    st.title("Executive Financial Dashboard")
    kpis = st.session_state["kpis"]
    highlights = st.session_state["highlights"]

    # Row 1: 5 Core KPI Cards
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Total Revenue", f"₹{kpis['total_revenue']:,.0f}", "Total Cash Inflow", "#10B981")
    with c2:
        render_kpi_card("Total Expenses", f"₹{kpis['total_expenses']:,.0f}", "Total Cash Outflow", "#EF4444")
    with c3:
        profit_color = "#10B981" if kpis["net_profit"] >= 0 else "#EF4444"
        render_kpi_card("Net Profit", f"₹{kpis['net_profit']:,.0f}", "Revenue - Expenses", profit_color)
    with c4:
        render_kpi_card("Profit Margin", f"{kpis['profit_margin_pct']}%", "Net Profit / Revenue", "#6366F1")
    with c5:
        render_kpi_card("Net Cash Flow", f"₹{kpis['net_cash_flow']:,.0f}", f"Closing Bal: ₹{kpis['closing_balance']:,.0f}", "#0EA5E9")

    st.divider()

    # Row 2: Quick Highlights & Overview Chart
    h1, h2, h3 = st.columns(3)
    if highlights:
        h1.info(f"**Best Profit Month:** {highlights.get('best_profit_month')} (₹{highlights.get('best_profit_value', 0):,.0f})")
        h2.warning(f"**Lowest Profit Month:** {highlights.get('worst_profit_month')} (₹{highlights.get('worst_profit_value', 0):,.0f})")
        h3.error(f"**Top Expense Category:** {highlights.get('top_expense_category')} ({highlights.get('top_expense_share_pct')}%)")

    st.plotly_chart(plot_monthly_revenue_vs_expense(st.session_state["monthly_df"]), use_container_width=True)

elif page == "📊 Visualizations":
    st.title("Interactive Financial Visualizations")
    monthly_df = st.session_state["monthly_df"]
    quarterly_df = st.session_state["quarterly_df"]
    expense_df = st.session_state["expense_df"]

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_monthly_revenue_vs_expense(monthly_df), use_container_width=True)
    with col2:
        st.plotly_chart(plot_profit_trend(monthly_df), use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.plotly_chart(plot_expense_breakdown(expense_df), use_container_width=True)
    with col4:
        st.plotly_chart(plot_cash_flow_trend(monthly_df), use_container_width=True)

    st.plotly_chart(plot_quarterly_performance(quarterly_df), use_container_width=True)

elif page == "🤖 AI Financial Assistant":
    st.title("AI Financial Assistant (Powered by Groq)")
    st.write("Ask any question about your uploaded financial data. All answers are grounded strictly in verified Python calculations.")

    # Quick-click sample questions
    sample_qs = [
        "Which month had the highest profit and why?",
        "Which expense category has the highest spending?",
        "Are there any unusual spending patterns?",
        "Will my business face a cash shortage in the next 3 months?",
        "How can I reduce my operational expenses?",
    ]
    st.caption("Quick Questions:")
    q_cols = st.columns(len(sample_qs))
    selected_quick_q = None
    for idx, q_text in enumerate(sample_qs):
        if q_cols[idx].button(q_text, key=f"qbtn_{idx}", use_container_width=True):
            selected_quick_q = q_text

    # Display chat history
    for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("Ask a question about your revenue, expenses, profit, or cash flow...")
    final_question = selected_quick_q or user_input

    if final_question:
        st.session_state["chat_history"].append({"role": "user", "content": final_question})
        with st.chat_message("user"):
            st.markdown(final_question)

        with st.chat_message("assistant"):
            with st.spinner("Analysing your financial data..."):
                answer = answer_financial_question(final_question, st.session_state["ai_context"])
                st.markdown(answer)
        st.session_state["chat_history"].append({"role": "assistant", "content": answer})

elif page == "⚠️ Forecasting & Risk":
    st.title("ML Forecasting & Financial Risk Analysis")
    forecast_res = st.session_state["forecast_res"]
    anomalies_df = st.session_state["anomalies_df"]

    # Section 1: Cash Flow Forecasting
    st.subheader("1. 3-Month Cash Flow Forecast (Linear Regression)")
    if forecast_res["status"] == "success":
        if forecast_res["cash_shortage_alert"]:
            st.error(
                f"🚨 **Cash Shortage Alert:** Potential cash flow risk detected in: "
                f"{', '.join(forecast_res['cash_shortage_months'])}"
            )
        else:
            st.success("✅ **Healthy Cash Outlook:** No cash shortages predicted for the next 3 months.")

        st.plotly_chart(plot_forecast_chart(forecast_res["combined_df"]), use_container_width=True)

        m = forecast_res["metrics"]
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Revenue MAE", f"₹{m['revenue_mae']:,.0f}")
        mc2.metric("Revenue R²", m["revenue_r2"])
        mc3.metric("Expense MAE", f"₹{m['expense_mae']:,.0f}")
        mc4.metric("Expense R²", m["expense_r2"])

        st.dataframe(forecast_res["forecast_df"], use_container_width=True)
    else:
        st.warning(forecast_res["message"])

    st.divider()

    # Section 2: Anomaly Detection
    st.subheader("2. Unusual Spending & Anomaly Detection (Isolation Forest)")
    if not anomalies_df.empty:
        st.warning(st.session_state["anomaly_msg"])
        st.dataframe(anomalies_df, use_container_width=True)
    else:
        st.success(st.session_state["anomaly_msg"])

elif page == "📄 Financial Reports":
    st.title("Monthly & Quarterly Financial Reports")

    tab1, tab2, tab3 = st.tabs(["Monthly Report", "Quarterly Report", "AI Executive Summary & PDF"])

    with tab1:
        st.dataframe(st.session_state["monthly_df"], use_container_width=True)

    with tab2:
        st.dataframe(st.session_state["quarterly_df"], use_container_width=True)

    with tab3:
        if st.button("Generate AI Executive Summary", type="primary"):
            with st.spinner("Generating executive summary via Groq AI..."):
                st.session_state["ai_summary"] = generate_executive_summary(st.session_state["ai_context"])

        if st.session_state.get("ai_summary"):
            st.markdown(st.session_state["ai_summary"])
        else:
            st.info("Click the button above to generate an AI-powered executive summary and recommendations.")

        st.divider()
        st.subheader("Download Professional PDF Report")
        if st.button("Prepare PDF Report", use_container_width=False):
            with st.spinner("Building PDF report with ReportLab..."):
                pdf_bytes = generate_pdf_report(
                    business_name=st.session_state.get("business_name", "Business"),
                    clean_df=st.session_state["clean_df"],
                    kpis=st.session_state["kpis"],
                    monthly_df=st.session_state["monthly_df"],
                    expense_df=st.session_state["expense_df"],
                    anomalies_df=st.session_state["anomalies_df"],
                    forecast_res=st.session_state["forecast_res"],
                    ai_summary=st.session_state.get("ai_summary"),
                )
                st.session_state["pdf_bytes"] = pdf_bytes
                st.success("PDF Report is ready! Click the download button below.")

        if st.session_state.get("pdf_bytes"):
            st.download_button(
                label="⬇️ Download Financial Report (.pdf)",
                data=st.session_state["pdf_bytes"],
                file_name="FinSight_Financial_Report.pdf",
                mime="application/pdf",
                type="primary",
            )