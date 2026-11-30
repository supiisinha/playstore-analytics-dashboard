import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from scipy.cluster.hierarchy import linkage, leaves_list
from sklearn.preprocessing import StandardScaler
import re

st.set_page_config(
    page_title="Google Play Store Heatmap",
    layout="wide"
)

st.title("Google Play Store Category Performance")
st.write("Interactive Clustered Heatmap Dashboard")

# Check IST time
now = datetime.now(ZoneInfo("Asia/Kolkata"))

if not (15 <= now.hour < 17):
    st.warning("Dashboard is available only between 3 PM and 5 PM IST.")
    st.stop()

# Locate CSV file
base = Path(__file__).resolve().parent
file_path = base / "data" / "googleplaystore.csv"

# Read dataset
df = pd.read_csv(file_path)
df.columns = df.columns.str.strip()

# Convert size into MB
def size_mb(value):
    try:
        value = str(value).strip()
        number = float(re.search(r"[\d.]+", value).group())
        if "GB" in value.upper():
            return number * 1024
        if "KB" in value.upper():
            return number / 1024
        return number
    except:
        return np.nan

# Convert reviews and installs
def count_value(value):
    try:
        value = str(value).replace(",", "").replace("+", "").strip()
        multiplier = 1
        if value.upper().endswith("K"):
            multiplier = 1000
            value = value[:-1]
        elif value.upper().endswith("M"):
            multiplier = 1000000
            value = value[:-1]
        return float(value) * multiplier
    except:
        return np.nan

df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")
df["Size_MB"] = df["Size"].apply(size_mb)
df["Reviews_Num"] = df["Reviews"].apply(count_value)
df["Installs_Num"] = df["Installs"].apply(count_value)

df["Last Updated"] = pd.to_datetime(
    df["Last Updated"], errors="coerce"
)

# Filter apps
df = df[
    (df["Rating"] >= 4.0) &
    (df["Size_MB"] > 10) &
    (df["Installs_Num"] >= 10000) &
    (df["Reviews_Num"] > 1000) &
    (df["Last Updated"].dt.month == 1) &
    (~df["App"].astype(str).str.contains(r"\d", regex=True))
].copy()

if df.empty:
    st.error("No apps match all the given filters.")
    st.stop()

# Engagement rate
df["Engagement_Rate"] = (
    df["Reviews_Num"] / df["Installs_Num"]
) * 100

# Category performance
def weighted_rating(group):
    return np.average(
        group["Rating"],
        weights=group["Reviews_Num"]
    )

summary = df.groupby("Category").apply(
    lambda g: pd.Series({
        "Weighted_Rating": weighted_rating(g),
        "Total_Reviews": g["Reviews_Num"].sum(),
        "Total_Installs": g["Installs_Num"].sum(),
        "Average_Size": g["Size_MB"].mean(),
        "Engagement_Rate": (
            g["Reviews_Num"].sum() /
            g["Installs_Num"].sum()
        ) * 100,
        "Update_Frequency": len(g)
    }),
    include_groups=False
).reset_index()

metrics = [
    "Weighted_Rating",
    "Total_Reviews",
    "Total_Installs",
    "Average_Size",
    "Engagement_Rate",
    "Update_Frequency"
]

if len(summary) < 2:
    st.error("Not enough categories match the filters for clustering.")
    st.stop()

# Z-score normalization
scaler = StandardScaler()
normalized = pd.DataFrame(
    scaler.fit_transform(summary[metrics]),
    columns=metrics,
    index=summary.index
)

st.sidebar.header("Metric Weights")

weights = {}
for metric in metrics:
    weights[metric] = st.sidebar.slider(
        metric, 0.0, 3.0, 1.0, 0.1
    )

weight_total = sum(weights.values())

if weight_total == 0:
    st.error("Please select at least one positive weight.")
    st.stop()

# Composite score
summary["Composite_Score"] = sum(
    normalized[m] * weights[m] for m in metrics
) / weight_total

summary = summary.sort_values(
    "Composite_Score", ascending=False
).reset_index(drop=True)

# Top 10 categories
top10 = summary.head(10).copy()
top10_normalized = normalized.loc[top10.index]

# Reorder using hierarchical clustering
cluster_data = top10_normalized[metrics].values

clusters = linkage(
    cluster_data,
    method="ward"
)

order = leaves_list(clusters)

top10 = top10.iloc[order].reset_index(drop=True)
top10_normalized = top10_normalized.iloc[order].reset_index(drop=True)

# Top and bottom annotations
rank_map = {
    category: rank + 1
    for rank, category in enumerate(
        summary["Category"]
    )
}

labels = []
for category in top10["Category"]:
    rank = rank_map[category]
    if rank <= 3:
        labels.append(f"TOP {rank} - {category}")
    elif rank > len(summary) - 3:
        labels.append(f"BOTTOM {len(summary)-rank+1} - {category}")
    else:
        labels.append(category)

# Raw / normalized selector
display_mode = st.selectbox(
    "Choose Heatmap Values",
    ["Normalized Values", "Raw Values"]
)

if display_mode == "Normalized Values":
    plot_data = top10_normalized[metrics]
else:
    plot_data = top10[metrics]

# Display heatmap
fig = go.Figure(
    data=go.Heatmap(
        z=plot_data.values,
        x=metrics,
        y=labels,
        colorscale="YlGnBu",
        text=np.round(plot_data.values, 2),
        texttemplate="%{text}",
        hovertemplate=(
            "Category: %{y}<br>"
            "Metric: %{x}<br>"
            "Value: %{z:.2f}<extra></extra>"
        )
    )
)

fig.update_layout(
    title="Top 10 App Categories - Clustered Heatmap",
    height=650,
    xaxis_title="Performance Metrics",
    yaxis_title="App Categories"
)

st.plotly_chart(fig, use_container_width=True)

# Ranking table
st.subheader("Category Composite Ranking")

st.dataframe(
    summary[
        ["Category", "Composite_Score"]
    ].head(10),
    use_container_width=True
)

st.subheader("Highest Performing Categories")
st.dataframe(summary.head(3)[["Category", "Composite_Score"]])

st.subheader("Lowest Performing Categories")
st.dataframe(summary.tail(3)[["Category", "Composite_Score"]])

st.caption(
    "Update Frequency is measured as the count of qualifying "
    "January-updated apps per category, since historical update "
    "frequency is not available in the dataset."
)

st.success("Interactive Heatmap Generated Successfully!")