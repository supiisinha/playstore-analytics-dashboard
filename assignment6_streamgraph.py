
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Assignment 6 - Streamgraph", layout="wide")

st.title("Monthly & Cumulative Installs - Interactive Streamgraph")
st.caption(
    "Categories Starting with T, P, or B | "
    "Anomaly Detection (>25% Growth & Rolling Z-Score > 2)"
)

# Time restriction: 4 PM to 6 PM IST
now_ist = datetime.now(ZoneInfo("Asia/Kolkata"))

if not (16 <= now_ist.hour < 18):
    st.warning(
        "This visualization is available only between 4 PM and 6 PM IST."
    )
    st.stop()

# Load dataset
base = Path(__file__).resolve().parent
df = pd.read_csv(base / "data" / "googleplaystore.csv")

df.columns = df.columns.str.strip()


# Convert app size into MB
def size_to_mb(val):
    s = str(val).strip()

    if s.endswith("M"):
        return float(s[:-1])

    if s.endswith("k"):
        return float(s[:-1]) / 1024.0

    return None


# Data cleaning
df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")
df["Reviews"] = pd.to_numeric(df["Reviews"], errors="coerce")

df["Installs"] = (
    df["Installs"]
    .astype(str)
    .str.replace("+", "", regex=False)
    .str.replace(",", "", regex=False)
)

df["Installs"] = pd.to_numeric(df["Installs"], errors="coerce")

df["Size_MB"] = df["Size"].apply(size_to_mb)

df["Last_Updated_Dt"] = pd.to_datetime(
    df["Last Updated"], errors="coerce"
)


# Apply filters
df = df.dropna(
    subset=[
        "App",
        "Category",
        "Rating",
        "Reviews",
        "Installs",
        "Size_MB",
        "Last_Updated_Dt"
    ]
)

df = df[
    df["Category"].astype(str).str.upper().str.startswith(("T", "P", "B"))
    & (df["Rating"] >= 4.2)
    & (df["Reviews"] > 1000)
    & (df["Size_MB"] >= 20)
    & (df["Size_MB"] <= 80)
    & (df["Installs"] >= 10000)
    & (~df["App"].astype(str).str.contains(r"\d", regex=True))
].copy()

if df.empty:
    st.info("No apps match all filter criteria.")
    st.stop()


# Category translations
translations = {
    "TRAVEL_AND_LOCAL": "Voyages et infos locales",
    "PRODUCTIVITY": "Productividad",
    "PHOTOGRAPHY": "写真",
}

df["Category_Display"] = df["Category"].apply(
    lambda c: translations.get(
        c.upper(),
        c.replace("_", " ").title()
    )
)

df["Month"] = (
    df["Last_Updated_Dt"]
    .dt.to_period("M")
    .dt.to_timestamp()
)


# Create complete monthly timeline
all_months = pd.date_range(
    df["Month"].min(),
    df["Month"].max(),
    freq="MS"
)

cats = sorted(df["Category_Display"].unique().tolist())

grouped = (
    df.groupby(
        ["Category_Display", "Month"],
        as_index=False
    )["Installs"].sum()
)

full_idx = pd.MultiIndex.from_product(
    [cats, all_months],
    names=["Category_Display", "Month"]
)

timeline = (
    grouped.set_index(["Category_Display", "Month"])
    .reindex(full_idx, fill_value=0)
    .reset_index()
    .sort_values(["Category_Display", "Month"])
)


# Calculate cumulative installs and growth
timeline["Cumulative_Installs"] = (
    timeline.groupby("Category_Display")["Installs"].cumsum()
)

timeline["MoM_Growth"] = (
    timeline.groupby("Category_Display")["Installs"]
    .pct_change()
    .replace([np.inf, -np.inf], np.nan)
    * 100.0
)


# Calculate rolling Z-score
roll_mean = timeline.groupby("Category_Display")["Installs"].transform(
    lambda s: s.rolling(6, min_periods=2).mean()
)

roll_std = timeline.groupby("Category_Display")["Installs"].transform(
    lambda s: s.rolling(6, min_periods=2).std()
)

timeline["Rolling_Z"] = (
    (timeline["Installs"] - roll_mean)
    / roll_std.replace(0, np.nan)
)

timeline["Is_Anomaly"] = (
    (timeline["MoM_Growth"] > 25)
    & (timeline["Rolling_Z"] > 2)
)


# Select metric
metric_choice = st.radio(
    "Select Metric View",
    [
        "Monthly Installs",
        "Cumulative Installs",
        "Growth Percentage (%)"
    ],
    horizontal=True
)

y_col = {
    "Monthly Installs": "Installs",
    "Cumulative Installs": "Cumulative_Installs",
    "Growth Percentage (%)": "MoM_Growth"
}[metric_choice]


# Create interactive streamgraph
fig = go.Figure()

use_stack = metric_choice != "Growth Percentage (%)"

for cat in cats:

    sub = timeline[
        timeline["Category_Display"] == cat
    ]

    fig.add_trace(
        go.Scatter(
            x=sub["Month"],
            y=sub[y_col].fillna(0),
            name=cat,
            mode="lines",
            line=dict(shape="spline", width=1.5),
            stackgroup="one" if use_stack else None,
            hovertemplate=(
                f"<b>{cat}</b><br>"
                "%{x|%b %Y}<br>"
                f"{metric_choice}: %{{y:,.2f}}"
                "<extra></extra>"
            )
        )
    )


# Highlight anomalies
anomalies = timeline[timeline["Is_Anomaly"]]

if not anomalies.empty:

    fig.add_trace(
        go.Scatter(
            x=anomalies["Month"],
            y=anomalies[y_col].fillna(0),
            mode="markers+text",
            name="Anomalies (>25% & Z>2)",
            marker=dict(
                color="#FF1E56",
                size=11,
                symbol="star",
                line=dict(width=1.5, color="white")
            ),
            text=anomalies["Category_Display"],
            textposition="top center",
            hovertemplate=(
                "<b>ANOMALY: %{text}</b><br>"
                "%{x|%b %Y}<br>"
                "Growth: %{customdata[0]:.1f}%<br>"
                "Z-Score: %{customdata[1]:.2f}"
                "<extra></extra>"
            ),
            customdata=np.stack(
                [
                    anomalies["MoM_Growth"],
                    anomalies["Rolling_Z"]
                ],
                axis=-1
            )
        )
    )


# Chart layout
fig.update_layout(
    title=f"{metric_choice} Over Time (Streamgraph)",
    xaxis_title="Month",
    yaxis_title=metric_choice,
    hovermode="x unified",
    height=600
)

st.plotly_chart(fig, use_container_width=True)

st.caption(
    f"Detected anomalies (>25% MoM growth and "
    f"rolling Z-score > 2): {len(anomalies)}"
)
