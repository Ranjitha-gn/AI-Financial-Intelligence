import io
import os
from datetime import datetime
import pandas as pd

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.graphics.shapes import Drawing
from reportlab.graphics.charts.barcharts import VerticalBarChart


def _create_monthly_chart(monthly_df: pd.DataFrame) -> Drawing:
    """Creates a clean ReportLab vector bar chart of Monthly Revenue vs. Expenses."""
    drawing = Drawing(460, 170)
    chart = VerticalBarChart()
    chart.x = 50
    chart.y = 30
    chart.height = 120
    chart.width = 390

    # Show up to the most recent 6 months so labels stay readable
    recent = monthly_df.tail(6)
    rev_data = [float(v) for v in recent["Revenue"].tolist()]
    exp_data = [float(v) for v in recent["Expense"].tolist()]
    labels = recent["Month"].tolist()

    chart.data = [rev_data, exp_data]
    chart.categoryAxis.categoryNames = labels
    chart.categoryAxis.labels.fontSize = 8
    chart.valueAxis.labels.fontSize = 8
    chart.valueAxis.valueMin = 0

    chart.bars[0].fillColor = colors.HexColor("#10B981")  # Emerald Green (Revenue)
    chart.bars[1].fillColor = colors.HexColor("#EF4444")  # Coral Red (Expense)

    drawing.add(chart)
    return drawing


def _styled_table(data: list, col_widths=None) -> Table:
    """Helper to apply consistent SaaS header shading and gridlines to PDF tables."""
    table = Table(data, colWidths=col_widths, hAlign="LEFT")
    table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
            ("TOPPADDING", (0, 0), (-1, 0), 8),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ])
    )
    return table


def generate_pdf_report(
    business_name: str,
    clean_df: pd.DataFrame,
    kpis: dict,
    monthly_df: pd.DataFrame,
    expense_df: pd.DataFrame,
    anomalies_df: pd.DataFrame,
    forecast_res: dict,
    ai_summary: str = None,
    save_to_disk: bool = True,
) -> bytes:
    """
    Generates a professional A4 PDF financial report using ReportLab.
    Returns PDF bytes (ready for Streamlit download) and optionally saves to reports/.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=18,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontSize=10,
        textColor=colors.HexColor("#475569"),
        spaceAfter=14,
    )
    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=colors.HexColor("#1E293B"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "BodyTextCustom",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=14,
        textColor=colors.HexColor("#1E293B"),
    )

    story = []

    # 1. Header & Reporting Period
    biz_title = business_name.strip() if business_name and business_name.strip() else "Business Financial Report"
    min_date = clean_df["Transaction Date"].min().strftime("%d %b %Y") if not clean_df.empty else "N/A"
    max_date = clean_df["Transaction Date"].max().strftime("%d %b %Y") if not clean_df.empty else "N/A"
    generated_on = datetime.now().strftime("%d %b %Y, %I:%M %p")

    story.append(Paragraph(f"{biz_title} — Financial Intelligence Report", title_style))
    story.append(
        Paragraph(
            f"<b>Reporting Period:</b> {min_date} to {max_date} &nbsp;|&nbsp; <b>Generated On:</b> {generated_on}",
            subtitle_style,
        )
    )

    # 2. Core Financial Summary (Revenue, Expenses, Profit, Cash Flow)
    story.append(Paragraph("1. Executive Financial Summary", heading_style))
    gross_str = f"Rs. {kpis['gross_profit']:,.2f}" if kpis.get("gross_profit") is not None else "N/A"
    kpi_rows = [
        ["Financial Metric", "Verified Value"],
        ["Total Revenue (Cash Inflow)", f"Rs. {kpis['total_revenue']:,.2f}"],
        ["Total Expenses (Cash Outflow)", f"Rs. {kpis['total_expenses']:,.2f}"],
        ["Gross Profit", gross_str],
        ["Net Profit", f"Rs. {kpis['net_profit']:,.2f}"],
        ["Profit Margin", f"{kpis['profit_margin_pct']}%"],
        ["Net Cash Flow", f"Rs. {kpis['net_cash_flow']:,.2f}"],
        ["Opening Cash Balance", f"Rs. {kpis['opening_balance']:,.2f}"],
        ["Closing Cash Balance", f"Rs. {kpis['closing_balance']:,.2f}"],
    ]
    story.append(_styled_table(kpi_rows, col_widths=[240, 220]))
    story.append(Spacer(1, 10))

    # 3. Monthly Revenue vs Expense Chart
    if not monthly_df.empty:
        story.append(Paragraph("2. Recent Monthly Performance (Green: Revenue | Red: Expense)", heading_style))
        story.append(_create_monthly_chart(monthly_df))
        story.append(Spacer(1, 8))

    # 4. Top Expense Categories
    if not expense_df.empty:
        story.append(Paragraph("3. Expense Category Breakdown", heading_style))
        exp_rows = [["Category", "Total Expense (Rs.)", "Share (%)"]]
        for _, row in expense_df.head(7).iterrows():
            exp_rows.append([str(row["Category"]), f"Rs. {row['Total Expense']:,.2f}", f"{row['Share (%)']}%"])
        story.append(_styled_table(exp_rows, col_widths=[180, 160, 120]))
        story.append(Spacer(1, 10))

    # 5. Unusual Spending Observations (Anomalies)
    story.append(Paragraph("4. Unusual Spending Observations (ML Anomaly Detection)", heading_style))
    if not anomalies_df.empty:
        anom_rows = [["Txn ID", "Category", "Amount (Rs.)", "Observation"]]
        for _, row in anomalies_df.head(5).iterrows():
            reason_clean = str(row["Reason"]).replace("₹", "Rs. ")
            anom_rows.append([
                str(row["Transaction ID"]),
                str(row["Category"]),
                f"Rs. {row['Expense']:,.2f}",
                Paragraph(reason_clean, body_style),
            ])
        story.append(_styled_table(anom_rows, col_widths=[65, 95, 90, 210]))
    else:
        story.append(Paragraph("No unusual spending anomalies were detected during this period.", body_style))
    story.append(Spacer(1, 10))

    # 6. Financial Forecast (Predicted Values)
    story.append(Paragraph("5. 3-Month Cash Flow Forecast (ML Predicted)", heading_style))
    if forecast_res.get("status") == "success":
        f_rows = [["Month", "Pred. Revenue", "Pred. Expense", "Pred. Cash Flow", "Proj. Balance"]]
        for _, row in forecast_res["forecast_df"].iterrows():
            f_rows.append([
                str(row["Month"]),
                f"Rs. {row['Revenue']:,.0f}",
                f"Rs. {row['Expense']:,.0f}",
                f"Rs. {row['Net Cash Flow']:,.0f}",
                f"Rs. {row['Projected Cash Balance']:,.0f}",
            ])
        story.append(_styled_table(f_rows, col_widths=[75, 95, 95, 95, 100]))
        alert_text = (
            f"<b>Cash Shortage Alert:</b> Potential risk in {', '.join(forecast_res['cash_shortage_months'])}."
            if forecast_res["cash_shortage_alert"]
            else "<b>Cash Outlook:</b> No cash shortages predicted for the next 3 months."
        )
        story.append(Spacer(1, 5))
        story.append(Paragraph(alert_text, body_style))
    else:
        story.append(Paragraph(forecast_res.get("message", "Forecast unavailable."), body_style))
    story.append(Spacer(1, 10))

    # 7. AI-Generated Executive Summary & Recommendations
    story.append(Paragraph("6. AI-Generated Insights & Recommendations", heading_style))
    if ai_summary:
        # Clean markdown symbols and rupee signs for clean PDF rendering
        clean_summary = (
            ai_summary.replace("₹", "Rs. ")
            .replace("**", "")
            .replace("### ", "")
            .replace("## ", "")
            .replace("# ", "")
        )
        for line in clean_summary.splitlines():
            if line.strip():
                story.append(Paragraph(line.strip(), body_style))
                story.append(Spacer(1, 4))
    else:
        story.append(
            Paragraph(
                "Generate an AI Executive Summary in the dashboard before downloading to include AI recommendations here.",
                body_style,
            )
        )

    # Build PDF into memory buffer
    doc.build(story)
    pdf_bytes = buffer.getvalue()
    buffer.close()

    # Optionally save a copy inside reports/
    if save_to_disk:
        os.makedirs("reports", exist_ok=True)
        safe_name = "".join(c if c.isalnum() else "_" for c in biz_title)[:30]
        file_path = os.path.join("reports", f"{safe_name}_Financial_Report.pdf")
        with open(file_path, "wb") as f:
            f.write(pdf_bytes)

    return pdf_bytes