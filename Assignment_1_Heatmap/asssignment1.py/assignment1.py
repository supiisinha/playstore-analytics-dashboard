
import pandas as pd

# Load dataset
df = pd.read_csv("data/googleplaystore.csv")

# Display all column names
print("\nDATASET COLUMNS:")
print(df.columns.tolist())

# Display first 5 records
print("\nFIRST 5 RECORDS:")
print(df.head())

# Check missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

# Dataset shape
print("\nDATASET SIZE:")
print(df.shape)

# Check data types
print("\nDATA TYPES:")
print(df.dtypes)

# Check all missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

# Check dataset information
print("\nDATASET INFORMATION:")
print(df.info())

# Check unique categories
print("\nAPP CATEGORIES:")
print(df["Category"].unique())

# Check last updated values
print("\nLAST UPDATED VALUES:")
print(df["Last Updated"].head(10))

# DATA CLEANING

# Create a copy of original dataset
df_clean = df.copy()

# Clean Reviews
df_clean["Reviews"] = pd.to_numeric(
    df_clean["Reviews"], errors="coerce"
)

# Clean Installs
df_clean["Installs"] = pd.to_numeric(
    df_clean["Installs"].astype(str)
    .str.replace(",", "", regex=False)
    .str.replace("+", "", regex=False),
    errors="coerce"
)

# Clean Price
df_clean["Price"] = pd.to_numeric(
    df_clean["Price"].astype(str)
    .str.replace("$", "", regex=False),
    errors="coerce"
)

# Clean Size and convert to MB
def convert_size(value):
    value = str(value).strip()

    try:
        if value.endswith("M"):
            return float(value[:-1])
        elif value.endswith("k"):
            return float(value[:-1]) / 1024
        else:
            return None
    except ValueError:
        return None

df_clean["Size_MB"] = df_clean["Size"].apply(convert_size)

# Convert Last Updated into date format
df_clean["Last Updated"] = pd.to_datetime(
    df_clean["Last Updated"],
    errors="coerce"
)

# Display cleaned data
print("\nCLEANED DATA:")
print(df_clean[["App", "Rating", "Reviews",
                "Installs", "Size_MB", "Price"]].head())

print("\nCLEANED DATA TYPES:")
print(df_clean.dtypes)

print("\nCLEANED DATA SHAPE:")
print(df_clean.shape)

# APPLY ASSIGNMENT 1 FILTERS

import re

# Remove app names containing numbers
df_clean = df_clean[
    ~df_clean["App"].str.contains(r"\d", na=False)
]

# Apply all required conditions
filtered_df = df_clean[
    (df_clean["Rating"] >= 4.0) &
    (df_clean["Size_MB"] > 10) &
    (df_clean["Installs"] >= 10000) &
    (df_clean["Reviews"] > 1000) &
    (df_clean["Last Updated"].dt.month == 1)
].copy()

# Display filtered results
print("\nFILTERED DATA:")
print(filtered_df.head(10))

print("\nTOTAL ELIGIBLE APPS:")
print(len(filtered_df))

print("\nELIGIBLE CATEGORIES:")
print(filtered_df["Category"].nunique())

print("\nCATEGORY COUNTS:")
print(filtered_df["Category"].value_counts())
print("TOTAL APPS:", len(filtered_df))
print(filtered_df["Category"].value_counts())

# ASSIGNMENT 1 - CATEGORY PERFORMANCE ANALYSIS

# Calculate category-wise metrics
category_data = filtered_df.groupby("Category").agg(
    Weighted_Rating=("Rating",
        lambda x: (
            x * filtered_df.loc[x.index, "Reviews"]
        ).sum() / filtered_df.loc[x.index, "Reviews"].sum()
    ),
    Total_Reviews=("Reviews", "sum"),
    Total_Installs=("Installs", "sum"),
    Average_Size=("Size_MB", "mean"),
    Engagement_Rate=("Reviews",
        lambda x: (
            x.sum() /
            filtered_df.loc[x.index, "Installs"].sum()
        ) * 100
    ),
    Update_Frequency=("Last Updated", "count")
).reset_index()

# Select top 10 categories by installs
top10 = category_data.nlargest(
    10, "Total_Installs"
).copy()

# Display category performance
print("\nTOP 10 CATEGORY PERFORMANCE:")
print(top10.to_string(index=False))

print("\nTOTAL CATEGORIES SELECTED:")
print(len(top10))


# Generate Heatmap
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(10, 6))

heatmap_data = top10.set_index("Category")[
    ["Weighted_Rating", "Average_Size", "Engagement_Rate"]
]

sns.heatmap(heatmap_data, annot=True, cmap="YlGnBu", fmt=".2f")

plt.title("Google Play Store Category Heatmap")
plt.tight_layout()
plt.savefig("category_heatmap.png")
plt.show()



