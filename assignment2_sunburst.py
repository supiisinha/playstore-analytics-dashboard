
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Assignment 2 - Sunburst Chart",
    layout="wide"
)

st.title("Google Play Store - Hierarchical Sunburst Chart")
st.caption("Country → Category → App Type → Rating Band")

# Show chart only between 6 PM and 8 PM IST
now_ist = datetime.now(ZoneInfo("Asia/Kolkata"))

if not (18 <= now_ist.hour < 20):
    st.warning(
        "This visualization is available only between 6 PM and 8 PM IST."
    )
    st.stop()

# Load dataset
base = Path(__file__).resolve().parent
file_path = base / "data" / "googleplaystore.csv"

df = pd.read_csv(file_path)
df.columns = df.columns.str.strip()


# Convert app size into MB
def size_to_mb(val):
    s = str(val).strip()

    if s.endswith("M"):
        return float(s[:-1])

    if s.endswith("k"):
        return float(s[:-1]) / 1024.0

    return None


# Clean numeric columns
df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")
df["Reviews"] = pd.to_numeric(df["Reviews"], errors="coerce")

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


# Apply filters
df = df.dropna(
    subset=[
        "App", "Category", "Type",
        "Rating", "Reviews", "Installs", "Size_MB"
    ]
)

df = df[
    (df["Rating"] >= 4.0)
    & (df["Rating"] <= 5.0)
    & (df["Installs"] > 10000)
    & (df["Reviews"] > 1000)
    & (df["Size_MB"] >= 15)
    & (df["Size_MB"] <= 80)
    & (~df["App"].astype(str).str.contains(r"\d", regex=True))
    & (
        ~df["Category"].astype(str)
        .str.upper()
        .str.startswith(("A", "C", "G", "S"))
    )
].copy()


# Select top 5 categories by installs
top5_cats = (
    df.groupby("Category")["Installs"]
    .sum()
    .nlargest(5)
    .index
)

df = df[df["Category"].isin(top5_cats)].copy()


# Translate categories
translations = {
    "BUSINESS": "வணிகம்",
    "TRAVEL_AND_LOCAL": "Voyages et infos locales",
    "PRODUCTIVITY": "Productividad",
}

df["Category_Display"] = df["Category"].apply(
    lambda c: translations.get(
        c.upper(),
        c.replace("_", " ").title()
    )
)


# Create rating bands
def get_band(r):
    if r < 4.2:
        return "4.0–4.2"
    elif r < 4.5:
        return "4.2–4.5"
    elif r < 4.7:
        return "4.5–4.7"
    return "4.7–5.0"


df["Rating_Band"] = df["Rating"].apply(get_band)

df["Country"] = "Global"
df["Weighted_Sum"] = df["Rating"] * df["Reviews"]


# Build hierarchical nodes
ids = []
labels = []
parents = []
values = []
colors = []
customdata = []
line_colors = []
line_widths = []


def add_node(
    node_id, label, parent_id,
    installs, reviews, w_sum, parent_installs
):
    w_rating = w_sum / reviews if reviews > 0 else 0

    pct = (
        installs / parent_installs * 100
        if parent_installs > 0 else 100.0
    )

    is_high = installs > 1_000_000

    display_label = f"★ {label}" if is_high else label

    ids.append(node_id)
    labels.append(display_label)
    parents.append(parent_id)
    values.append(installs)
    colors.append(w_rating)

    customdata.append([
        installs, w_rating, reviews, pct
    ])

    line_colors.append(
        "#FFD700" if is_high else "#FFFFFF"
    )

    line_widths.append(
        3 if is_high else 1
    )


# Level 1: Country
g_inst = df["Installs"].sum()
g_rev = df["Reviews"].sum()
g_wsum = df["Weighted_Sum"].sum()

add_node(
    "Global", "Global", "",
    g_inst, g_rev, g_wsum, g_inst
)


# Level 2: Category
for cat, grp_c in df.groupby("Category_Display"):

    c_inst = grp_c["Installs"].sum()
    c_rev = grp_c["Reviews"].sum()
    c_wsum = grp_c["Weighted_Sum"].sum()

    cat_id = f"Global|{cat}"

    add_node(
        cat_id, cat, "Global",
        c_inst, c_rev, c_wsum, g_inst
    )

    # Level 3: App Type
    for app_type, grp_t in grp_c.groupby("Type"):

        t_inst = grp_t["Installs"].sum()
        t_rev = grp_t["Reviews"].sum()
        t_wsum = grp_t["Weighted_Sum"].sum()

        type_id = f"{cat_id}|{app_type}"

        add_node(
            type_id, app_type, cat_id,
            t_inst, t_rev, t_wsum, c_inst
        )

        # Level 4: Rating Band
        for band, grp_b in grp_t.groupby("Rating_Band"):

            b_inst = grp_b["Installs"].sum()
            b_rev = grp_b["Reviews"].sum()
            b_wsum = grp_b["Weighted_Sum"].sum()

            band_id = f"{type_id}|{band}"

            add_node(
                band_id, band, type_id,
                b_inst, b_rev, b_wsum, t_inst
            )


# Create Sunburst Chart
fig = go.Figure(
    go.Sunburst(
        ids=ids,
        labels=labels,
        parents=parents,
        values=values,
        branchvalues="total",
        customdata=customdata,

        marker=dict(
            colors=colors,
            colorscale="Viridis",
            colorbar=dict(title="Weighted Rating"),

            line=dict(
                color=line_colors,
                width=line_widths
            )
        ),

        hovertemplate=(
            "<b>%{label}</b><br>"
            "Total Installs: %{customdata[0]:,.0f}<br>"
            "Weighted Rating: %{customdata[1]:.2f}<br>"
            "Review Count: %{customdata[2]:,.0f}<br>"
            "Parent Contribution: %{customdata[3]:.2f}%"
            "<extra></extra>"
        )
    )
)

fig.update_layout(
    height=700,
    margin=dict(t=30, l=10, r=10, b=10)
)

st.plotly_chart(
    fig,
    use_container_width=True
)

st.caption(
    "Note: ★ and gold borders highlight segments "
    "exceeding 1,000,000 installs. Country is set "
    "to Global as the dataset does not contain "
    "a Country column."
)
