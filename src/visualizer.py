import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Consistent SaaS Financial Colour Palette
COLORS = {
    "revenue": "#10B981",      # Emerald Green
    "expense": "#EF4444",      # Coral Red
    "profit": "#6366F1",       # Indigo
    "cashflow": "#0EA5E9",     # Sky Blue
    "forecast": "#F59E0B",     # Amber
    "text": "#1E293B",         # Dark Slate
}


def _apply_clean_layout(fig, title: str, y_title: str = "Amount (₹)"):
    """Applies uniform SaaS typography, spacing, and hover styling to all charts."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=17, color=COLORS["text"])),
        xaxis_title="",
        yaxis_title=y_title,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=55, b=20),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor="#E2E8F0")
    return fig


def plot_monthly_revenue_vs_expense(monthly_df: pd.DataFrame):
    """Grouped bar chart comparing Monthly Revenue vs. Expenses."""
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=monthly_df["Month"],
        y=monthly_df["Revenue"],
        name="Revenue",
        marker_color=COLORS["revenue"],
    ))
    fig.add_trace(go.Bar(
        x=monthly_df["Month"],
        y=monthly_df["Expense"],
        name="Expense",
        marker_color=COLORS["expense"],
    ))
    fig.update_layout(barmode="group")
    return _apply_clean_layout(fig, "Monthly Revenue vs. Expenses")


def plot_profit_trend(monthly_df: pd.DataFrame):
    """Line + area chart showing Net Profit trend over time."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=monthly_df["Month"],
        y=monthly_df["Net Profit"],
        mode="lines+markers",
        name="Net Profit",
        line=dict(color=COLORS["profit"], width=3),
        fill="tozeroy",
        fillcolor="rgba(99, 102, 241, 0.12)",
    ))
    fig.add_hline(y=0, line_dash="dash", line_color="#94A3B8")
    return _apply_clean_layout(fig, "Monthly Net Profit Trend")


def plot_expense_breakdown(expense_df: pd.DataFrame):
    """Interactive Donut chart showing Expense Category share."""
    fig = px.pie(
        expense_df,
        names="Category",
        values="Total Expense",
        hole=0.48,
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    fig.update_layout(
        title=dict(text="Expense Category Breakdown", font=dict(size=17, color=COLORS["text"])),
        margin=dict(l=20, r=20, t=55, b=20),
        showlegend=True,
    )
    return fig


def plot_cash_flow_trend(monthly_df: pd.DataFrame):
    """Bar chart showing positive (green) and negative (red) monthly Net Cash Flow."""
    bar_colors = [
        COLORS["revenue"] if val >= 0 else COLORS["expense"]
        for val in monthly_df["Net Cash Flow"]
    ]
    fig = go.Figure(go.Bar(
        x=monthly_df["Month"],
        y=monthly_df["Net Cash Flow"],
        marker_color=bar_colors,
        name="Net Cash Flow",
    ))
    fig.add_hline(y=0, line_color="#64748B", line_width=1)
    return _apply_clean_layout(fig, "Monthly Net Cash Flow Trend")


def plot_quarterly_performance(quarterly_df: pd.DataFrame):
    """Grouped bar chart for Quarterly Revenue, Expenses, and Net Profit."""
    fig = go.Figure()
    fig.add_trace(go.Bar(x=quarterly_df["Quarter"], y=quarterly_df["Revenue"], name="Revenue", marker_color=COLORS["revenue"]))
    fig.add_trace(go.Bar(x=quarterly_df["Quarter"], y=quarterly_df["Expense"], name="Expense", marker_color=COLORS["expense"]))
    fig.add_trace(go.Bar(x=quarterly_df["Quarter"], y=quarterly_df["Net Profit"], name="Net Profit", marker_color=COLORS["profit"]))
    fig.update_layout(barmode="group")
    return _apply_clean_layout(fig, "Quarterly Financial Performance")


def plot_forecast_chart(combined_df: pd.DataFrame):
    """Line chart distinguishing Actual historical cash flow vs. ML-Predicted cash flow."""
    actual = combined_df[combined_df["Type"] == "Actual"]
    predicted = combined_df[combined_df["Type"] == "Predicted"]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=actual["Month"],
        y=actual["Net Cash Flow"],
        mode="lines+markers",
        name="Actual Cash Flow",
        line=dict(color=COLORS["cashflow"], width=3),
    ))

    # Connect the last actual point to the first predicted point smoothly
    if not actual.empty and not predicted.empty:
        bridge = pd.concat([actual.iloc[[-1]], predicted], ignore_index=True)
        fig.add_trace(go.Scatter(
            x=bridge["Month"],
            y=bridge["Net Cash Flow"],
            mode="lines+markers",
            name="Predicted Cash Flow (ML)",
            line=dict(color=COLORS["forecast"], width=3, dash="dash"),
        ))

    fig.add_hline(y=0, line_dash="dot", line_color="#EF4444")
    return _apply_clean_layout(fig, "Cash Flow Forecast: Actual vs. ML Predicted")