
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Assignment 3 - Radar Chart",
    layout="wide"
)

st.title("Free vs. Paid Apps - Interactive Radar Chart")
st.caption(
    "Percentile-Normalized Comparison Across Top 5 Categories by Installs"
)

# Time restriction: 1 PM to 2 PM IST
now_ist = datetime.now(ZoneInfo("Asia/Kolkata"))

if not (13 <= now_ist.hour < 14):
    st.warning(
        "This visualization is available only between 1 PM and 2 PM IST."
    )
    st.stop()

# Load dataset
base = Path(__file__).resolve().parent
df = pd.read_csv(base /"googleplaystore.csv")
df.columns = df.columns.str.strip()


def size_to_mb(val):
    s = str(val).strip()

    if s.endswith("M"):
        return float(s[:-1])

    if s.endswith("k"):
        return float(s[:-1]) / 1024.0

    return None


def parse_android_ver(val):
    m = re.search(r"(\d+\.\d+|\d+)", str(val))
    return float(m.group(1)) if m else None


# Clean columns
df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")
df["Reviews"] = pd.to_numeric(df["Reviews"], errors="coerce")

df["Installs"] = (
    df["Installs"].astype(str)
    .str.replace("+", "", regex=False)
    .str.replace(",", "", regex=False)
)

df["Installs"] = pd.to_numeric(
    df["Installs"], errors="coerce"
)

df["Price"] = (
    df["Price"].astype(str)
    .str.replace("$", "", regex=False)
)

df["Price"] = pd.to_numeric(
    df["Price"], errors="coerce"
).fillna(0.0)

df["Size_MB"] = df["Size"].apply(size_to_mb)

df["Android_Num"] = df["Android Ver"].apply(
    parse_android_ver
)

df["Revenue"] = df.apply(
    lambda r: r["Installs"] * r["Price"]
    if str(r["Type"]).strip() == "Paid" else 0.0,
    axis=1
)


# Apply filters
df = df.dropna(
    subset=[
        "App", "Category", "Type", "Rating",
        "Reviews", "Installs", "Size_MB",
        "Android_Num", "Content Rating"
    ]
)

df = df[df["Type"].isin(["Free", "Paid"])].copy()

df = df[
    (df["Installs"] >= 10000)
    & (
        (df["Type"] == "Free")
        | (
            (df["Type"] == "Paid")
            & (df["Revenue"] > 10000)
        )
    )
    & (df["Android_Num"] > 4.0)
    & (df["Size_MB"] > 15)
    & (
        df["Content Rating"].astype(str).str.strip()
        == "Everyone"
    )
    & (df["App"].astype(str).str.len() <= 30)
].copy()


# Top 5 categories by installs
top5_cats = (
    df.groupby("Category")["Installs"]
    .sum()
    .nlargest(5)
    .index.tolist()
)

df = df[df["Category"].isin(top5_cats)].copy()


# Summarize Free and Paid apps
def summarize_group(sub):
    rows = []

    for t in ["Free", "Paid"]:
        g = sub[sub["Type"] == t]

        if g.empty:
            rows.append({
                "Type": t,
                "Average Installs": 0.0,
                "Weighted Rating": 0.0,
                "Total Reviews": 0.0,
                "Average Size": 0.0,
                "Revenue": 0.0,
                "Engagement Rate": 0.0,
            })

        else:
            tot_rev = g["Reviews"].sum()
            tot_inst = g["Installs"].sum()

            w_rating = (
                (g["Rating"] * g["Reviews"]).sum() / tot_rev
                if tot_rev > 0 else 0.0
            )

            eng_rate = (
                tot_rev / tot_inst * 100.0
                if tot_inst > 0 else 0.0
            )

            rows.append({
                "Type": t,
                "Average Installs": g["Installs"].mean(),
                "Weighted Rating": w_rating,
                "Total Reviews": tot_rev,
                "Average Size": g["Size_MB"].mean(),
                "Revenue": g["Revenue"].sum(),
                "Engagement Rate": eng_rate,
            })

    return pd.DataFrame(rows)


metrics = [
    "Average Installs",
    "Weighted Rating",
    "Total Reviews",
    "Average Size",
    "Revenue",
    "Engagement Rate",
]


# Build reference table
all_summaries = []

for cat in top5_cats:
    s = summarize_group(df[df["Category"] == cat])
    s["Scope"] = cat
    all_summaries.append(s)

overall_s = summarize_group(df)
overall_s["Scope"] = "Overall (Top 5)"
all_summaries.append(overall_s)

ref_df = pd.concat(
    all_summaries,
    ignore_index=True
)

# Percentile normalization
for m in metrics:
    ref_df[f"{m}_pct"] = (
        ref_df[m].rank(pct=True) * 100.0
    )


# Dropdown selector
options = ["Overall (Top 5)"] + top5_cats

selected = st.selectbox(
    "Select Scope",
    options
)

view_df = (
    ref_df[ref_df["Scope"] == selected]
    .set_index("Type")
)

pct_cols = [f"{m}_pct" for m in metrics]

free_score = view_df.loc["Free", pct_cols].mean()
paid_score = view_df.loc["Paid", pct_cols].mean()

winner = (
    "Free Apps"
    if free_score >= paid_score
    else "Paid Apps"
)


# Create interactive radar chart
fig = go.Figure()

for app_type, color in [
    ("Free", "#00CC96"),
    ("Paid", "#636EFA")
]:

    vals = view_df.loc[
        app_type, pct_cols
    ].tolist()

    raw_vals = view_df.loc[
        app_type, metrics
    ].tolist()

    fig.add_trace(
        go.Scatterpolar(
            r=vals + [vals[0]],
            theta=metrics + [metrics[0]],
            fill="toself",
            name=(
                f"{app_type} "
                f"(Score: {view_df.loc[app_type, pct_cols].mean():.1f})"
            ),
            line=dict(color=color),
            customdata=raw_vals + [raw_vals[0]],
            hovertemplate=(
                "%{theta}<br>"
                "Percentile: %{r:.1f}%<br>"
                "Raw Value: %{customdata:,.2f}"
                "<extra></extra>"
            ),
        )
    )


fig.update_layout(
    polar=dict(
        radialaxis=dict(
            visible=True,
            range=[0, 100]
        )
    ),

    title=(
        f"{selected} — Better Performing: {winner} "
        f"(Free: {free_score:.1f} vs Paid: {paid_score:.1f})"
    ),

    annotations=[
        dict(
            text=(
                f"<b>Better Performer: {winner}</b><br>"
                f"Free: {free_score:.1f} | Paid: {paid_score:.1f}"
            ),
            x=0.5,
            y=-0.12,
            xref="paper",
            yref="paper",
            showarrow=False,
            font=dict(size=13),
        )
    ],

    height=600,
)


# Display chart and data
st.plotly_chart(
    fig,
    use_container_width=True
)

st.dataframe(
    view_df[
        metrics + [
            "Average Installs_pct",
            "Weighted Rating_pct"
        ]
    ],
    use_container_width=True
)
   