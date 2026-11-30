
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Assignment 4 - Calendar Heatmap",
    layout="wide"
)

st.title("Monthly Installs - Interactive Calendar Heatmap")
st.caption(
    "Categories Starting with E, C, or B | "
    "3-Month Moving-Average Forecast"
)

# Time restriction: 6 PM to 9 PM IST
now_ist = datetime.now(ZoneInfo("Asia/Kolkata"))

if not (18 <= now_ist.hour < 21):
    st.warning(
        "This visualization is available only between 6 PM and 9 PM IST."
    )
    st.stop()

# Load both datasets
base = Path(__file__).resolve().parent

df = pd.read_csv(
    base / "data" / "googleplaystore.csv"
)

reviews_df = pd.read_csv(
    base / "data" / "googleplaystore_user_reviews.csv"
)

df.columns = df.columns.str.strip()
reviews_df.columns = reviews_df.columns.str.strip()


# Convert size into MB
def size_to_mb(val):
    s = str(val).strip()

    if s.endswith("M"):
        return float(s[:-1])

    if s.endswith("k"):
        return float(s[:-1]) / 1024.0

    return None


# Merge average sentiment subjectivity per app
reviews_df["Sentiment_Subjectivity"] = pd.to_numeric(
    reviews_df["Sentiment_Subjectivity"],
    errors="coerce"
)

subj_df = (
    reviews_df.dropna(
        subset=["App", "Sentiment_Subjectivity"]
    )
    .groupby("App", as_index=False)[
        "Sentiment_Subjectivity"
    ]
    .mean()
)


# Clean dataset
df["Rating"] = pd.to_numeric(
    df["Rating"], errors="coerce"
)

df["Reviews"] = pd.to_numeric(
    df["Reviews"], errors="coerce"
)

df["Installs"] = (
    df["Installs"]
    .astype(str)
    .str.replace("+", "", regex=False)
    .str.replace(",", "", regex=False)
)

df["Installs"] = pd.to_numeric(
    df["Installs"], errors="coerce"
)

df["Size_MB"] = df["Size"].apply(size_to_mb)

df["Last_Updated_Dt"] = pd.to_datetime(
    df["Last Updated"], errors="coerce"
)

df = df.merge(
    subj_df,
    on="App",
    how="inner"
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
        "Last_Updated_Dt",
        "Sentiment_Subjectivity"
    ]
)

df = df[
    df["Category"].astype(str)
    .str.upper().str.startswith(("E", "C", "B"))
    & (df["Rating"] >= 4.0)
    & (df["Installs"] > 10000)
    & (df["Reviews"] > 500)
    & (df["Size_MB"] >= 15)
    & (df["Size_MB"] <= 80)
    & (df["Sentiment_Subjectivity"] > 0.5)
    & (
        ~df["App"].astype(str)
        .str.upper().str.startswith(("X", "Y", "Z"))
    )
    & (
        ~df["App"].astype(str)
        .str.contains("s", case=False, na=False)
    )
].copy()


if df.empty:
    st.info("No apps match all filter criteria.")
    st.stop()


# Top 5 categories by total installs
top5_cats = (
    df.groupby("Category")["Installs"]
    .sum()
    .nlargest(5)
    .index.tolist()
)

df = df[
    df["Category"].isin(top5_cats)
].copy()


# Category translations
translations = {
    "BEAUTY": "सौंदर्य",
    "BUSINESS": "வணிகம்",
    "DATING": "Partnersuche",
}

cat_display_map = {
    c: translations.get(
        c.upper(),
        c.replace("_", " ").title()
    )
    for c in top5_cats
}

display_to_raw = {
    v: k for k, v in cat_display_map.items()
}


# Category selector
selected_display = st.selectbox(
    "Select Category",
    list(cat_display_map.values())
)

selected_cat = display_to_raw[selected_display]

cat_df = df[
    df["Category"] == selected_cat
].copy()

cat_df["Year"] = cat_df["Last_Updated_Dt"].dt.year
cat_df["Month"] = cat_df["Last_Updated_Dt"].dt.month


# Monthly aggregation
monthly = (
    cat_df.groupby(
        ["Year", "Month"],
        as_index=False
    )
    .agg(
        Installs=("Installs", "sum"),
        Reviews=("Reviews", "sum")
    )
    .sort_values(
        ["Year", "Month"]
    )
    .reset_index(drop=True)
)

monthly["Status"] = "Actual"


# Generate 3-month moving average forecast
last_year = int(monthly["Year"].iloc[-1])
last_month = int(monthly["Month"].iloc[-1])

inst_history = monthly["Installs"].tolist()

for step in range(1, 4):

    next_m = last_month + step

    next_y = last_year + (next_m - 1) // 12

    next_m = ((next_m - 1) % 12) + 1

    window = inst_history[-3:]

    forecast_val = sum(window) / len(window)

    inst_history.append(forecast_val)

    monthly = pd.concat(
        [
            monthly,
            pd.DataFrame(
                [
                    {
                        "Year": next_y,
                        "Month": next_m,
                        "Installs": forecast_val,
                        "Reviews": 0,
                        "Status": "Forecast"
                    }
                ]
            )
        ],
        ignore_index=True
    )


# Calculate growth and rolling average
monthly["MoM_Growth"] = (
    monthly["Installs"].pct_change() * 100.0
)

monthly["Rolling_Avg"] = (
    monthly["Installs"]
    .rolling(3, min_periods=1)
    .mean()
)


# Build Year x Month calendar grid
month_names = [
    "Jan", "Feb", "Mar", "Apr",
    "May", "Jun", "Jul", "Aug",
    "Sep", "Oct", "Nov", "Dec"
]

years = sorted(
    monthly["Year"].unique().tolist()
)

z_mat = np.full(
    (len(years), 12),
    np.nan
)

text_mat = [
    ["" for _ in range(12)]
    for _ in range(len(years))
]

custom_mat = [
    [
        ["N/A", "N/A", "N/A", "N/A", "No Data"]
        for _ in range(12)
    ]
    for _ in range(len(years))
]

year_idx = {
    y: i for i, y in enumerate(years)
}


for _, row in monthly.iterrows():

    yi = year_idx[int(row["Year"])]
    mi = int(row["Month"]) - 1

    inst = row["Installs"]
    growth = row["MoM_Growth"]
    r_avg = row["Rolling_Avg"]
    revs = row["Reviews"]
    status = row["Status"]

    z_mat[yi, mi] = inst

    tag = ""

    if status == "Forecast":
        tag = "[F] "

    if pd.notna(growth) and growth > 20:
        tag += "★ "

    text_mat[yi][mi] = (
        f"{tag}{inst/1e6:.2f}M"
        if inst >= 1e6
        else f"{tag}{inst:,.0f}"
    )

    g_str = (
        f"{growth:+.1f}%"
        if pd.notna(growth)
        else "N/A"
    )

    custom_mat[yi][mi] = [
        f"{inst:,.0f}",
        g_str,
        f"{r_avg:,.0f}",
        f"{revs:,.0f}",
        status
    ]


# Create interactive heatmap
fig = go.Figure(
    go.Heatmap(
        z=z_mat,
        x=month_names,
        y=[str(y) for y in years],
        text=text_mat,
        texttemplate="%{text}",
        customdata=custom_mat,
        colorscale="YlGnBu",

        colorbar=dict(
            title="Monthly Installs"
        ),

        hovertemplate=(
            "<b>%{y} %{x}</b><br>"
            "Installs: %{customdata[0]}<br>"
            "MoM Growth: %{customdata[1]}<br>"
            "3M Rolling Avg: %{customdata[2]}<br>"
            "Review Count: %{customdata[3]}<br>"
            "Status: %{customdata[4]}"
            "<extra></extra>"
        )
    )
)

fig.update_layout(
    title=(
        f"{selected_display} — "
        "Monthly Installs Calendar Heatmap"
    ),
    xaxis_title="Month",
    yaxis_title="Year",
    height=550
)

st.plotly_chart(
    fig,
    use_container_width=True
)

st.caption(
    "Legend: ★ = Month-over-Month growth > 20% | "
    "[F] = 3-Month Moving-Average Forecast"
)
