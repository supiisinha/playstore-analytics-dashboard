
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

st.set_page_config(
    page_title="Assignment 5 - Hexbin Density Chart",
    layout="wide"
)

st.title("App Size vs. Rating - Interactive Hexbin Density Chart")
st.caption(
    "Colour Intensity = Average Installs | "
    "IQR Outliers & Marginal Distributions"
)

# Time restriction: 5 PM to 7 PM IST
now_ist = datetime.now(ZoneInfo("Asia/Kolkata"))

if not (17 <= now_ist.hour < 19):
    st.warning(
        "This visualization is available only between 5 PM and 7 PM IST."
    )
    st.stop()


# Load datasets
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


# Merge average sentiment subjectivity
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

df = df.merge(
    subj_df,
    on="App",
    how="inner"
)


# Allowed categories
allowed_cats = {
    "GAME", "BEAUTY", "BUSINESS", "COMICS",
    "COMMUNICATION", "DATING", "ENTERTAINMENT",
    "SOCIAL", "EVENTS"
}


# Apply filters
df = df.dropna(
    subset=[
        "App",
        "Category",
        "Rating",
        "Reviews",
        "Installs",
        "Size_MB",
        "Sentiment_Subjectivity"
    ]
)

df["Cat_Upper"] = (
    df["Category"].astype(str).str.upper().str.strip()
)

df = df[
    df["Cat_Upper"].isin(allowed_cats)
    & (df["Rating"] > 3.5)
    & (df["Installs"] > 50000)
    & (df["Reviews"] > 500)
    & (df["Size_MB"] >= 10)
    & (df["Size_MB"] <= 100)
    & (df["Sentiment_Subjectivity"] > 0.5)
    & (
        ~df["App"].astype(str)
        .str.contains("s", case=False, na=False)
    )
].copy()


if df.empty:
    st.info("No apps match all filter criteria.")
    st.stop()


# Category translations
translations = {
    "BEAUTY": "सौंदर्य",
    "BUSINESS": "வணிகம்",
    "DATING": "Partnersuche",
}

df["Category_Display"] = df["Cat_Upper"].apply(
    lambda c: translations.get(
        c,
        c.replace("_", " ").title()
    )
)


# Category-level IQR outliers
outlier_mask = pd.Series(
    False,
    index=df.index
)

for cat, grp in df.groupby("Cat_Upper"):

    q1_r, q3_r = grp["Rating"].quantile(
        [0.25, 0.75]
    )

    iqr_r = q3_r - q1_r

    q1_s, q3_s = grp["Size_MB"].quantile(
        [0.25, 0.75]
    )

    iqr_s = q3_s - q1_s

    is_out = (
        (grp["Rating"] < q1_r - 1.5 * iqr_r)
        | (grp["Rating"] > q3_r + 1.5 * iqr_r)
        | (grp["Size_MB"] < q1_s - 1.5 * iqr_s)
        | (grp["Size_MB"] > q3_s + 1.5 * iqr_s)
    )

    outlier_mask.loc[grp.index] = is_out


outliers_df = df[outlier_mask].copy()

game_df = df[
    df["Cat_Upper"] == "GAME"
].copy()


# Compute hexagonal bins
n_xbins = 14
n_ybins = 12

x_min, x_max = 10.0, 100.0

y_min = max(
    3.5,
    df["Rating"].min() - 0.05
)

y_max = 5.05

dx = (x_max - x_min) / n_xbins
dy = (y_max - y_min) / n_ybins

df["bin_x"] = np.clip(
    ((df["Size_MB"] - x_min) / dx).astype(int),
    0,
    n_xbins - 1
)

df["bin_y"] = np.clip(
    ((df["Rating"] - y_min) / dy).astype(int),
    0,
    n_ybins - 1
)


hex_bins = (
    df.groupby(
        ["bin_x", "bin_y"],
        as_index=False
    )
    .agg(
        Avg_Installs=("Installs", "mean"),
        App_Count=("App", "count")
    )
)

hex_bins["cx"] = (
    x_min
    + (
        hex_bins["bin_x"]
        + 0.5
        + 0.25 * (hex_bins["bin_y"] % 2)
    ) * dx
)

hex_bins["cy"] = (
    y_min
    + (hex_bins["bin_y"] + 0.5) * dy
)


# Create subplots
fig = make_subplots(
    rows=2,
    cols=2,
    column_widths=[0.8, 0.2],
    row_heights=[0.2, 0.8],
    shared_xaxes=True,
    shared_yaxes=True,
    horizontal_spacing=0.03,
    vertical_spacing=0.03
)


# Hexbin density layer
fig.add_trace(
    go.Scatter(
        x=hex_bins["cx"],
        y=hex_bins["cy"],
        mode="markers",
        name="Hexbin Avg Installs",

        marker=dict(
            symbol="hexagon",
            size=24,
            color=hex_bins["Avg_Installs"],
            colorscale="Viridis",
            showscale=True,

            colorbar=dict(
                title="Avg Installs",
                x=1.02
            ),

            line=dict(
                width=1,
                color="white"
            )
        ),

        customdata=np.stack(
            [
                hex_bins["Avg_Installs"],
                hex_bins["App_Count"]
            ],
            axis=-1
        ),

        hovertemplate=(
            "Size Bin: %{x:.1f} MB<br>"
            "Rating Bin: %{y:.2f}<br>"
            "Avg Installs: %{customdata[0]:,.0f}<br>"
            "Apps in Bin: %{customdata[1]}<extra></extra>"
        )
    ),
    row=2,
    col=1
)


# Highlight Game apps in pink
if not game_df.empty:

    fig.add_trace(
        go.Scatter(
            x=game_df["Size_MB"],
            y=game_df["Rating"],
            mode="markers",
            name="Game Apps (Pink)",

            marker=dict(
                color="#FF69B4",
                size=9,
                line=dict(
                    width=1,
                    color="white"
                )
            ),

            text=game_df["App"],

            hovertemplate=(
                "<b>%{text}</b> (Game)<br>"
                "Size: %{x:.1f} MB<br>"
                "Rating: %{y:.2f}<extra></extra>"
            )
        ),
        row=2,
        col=1
    )


# Overlay IQR outliers
if not outliers_df.empty:

    fig.add_trace(
        go.Scatter(
            x=outliers_df["Size_MB"],
            y=outliers_df["Rating"],
            mode="markers+text",
            name="IQR Outliers",

            marker=dict(
                color="#FF4500",
                size=10,
                symbol="diamond"
            ),

            text=outliers_df["App"],
            textposition="top center",

            customdata=outliers_df["Category_Display"],

            hovertemplate=(
                "<b>%{text}</b> (Outlier - %{customdata})<br>"
                "Size: %{x:.1f} MB<br>"
                "Rating: %{y:.2f}<extra></extra>"
            )
        ),
        row=2,
        col=1
    )


# Marginal distributions
fig.add_trace(
    go.Histogram(
        x=df["Size_MB"],
        nbinsx=20,
        name="Size Dist",
        marker_color="#636EFA",
        showlegend=False
    ),
    row=1,
    col=1
)

fig.add_trace(
    go.Histogram(
        y=df["Rating"],
        nbinsy=15,
        name="Rating Dist",
        marker_color="#00CC96",
        showlegend=False
    ),
    row=2,
    col=2
)


# Update chart layout
fig.update_xaxes(
    title_text="App Size (MB)",
    row=2,
    col=1
)

fig.update_yaxes(
    title_text="Rating",
    row=2,
    col=1
)

fig.update_layout(
    height=700,
    margin=dict(
        t=40,
        l=20,
        r=20,
        b=20
    )
)


# Display chart
st.plotly_chart(
    fig,
    use_container_width=True
)

st.caption(
    f"Total qualifying apps: {len(df)} | "
    f"IQR Outliers detected: {len(outliers_df)} | "
    "Game apps highlighted in pink."
)
