"""
CodeAlpha Task 2: Unemployment Analysis with Python

Place your CodeAlpha-provided CSV in this folder and update DATA_FILE.
This script supports common India unemployment datasets, including columns such as:
Date, Region, Estimated Unemployment Rate (%), Estimated Employed,
Estimated Labour Participation Rate (%).

If your CSV uses different headings, edit the column names in the CONFIG section.
Run: python task2_unemployment_analysis.py
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -------- CONFIG: edit these values to match your CSV --------
DATA_FILE = "unemployment.csv"
DATE_COL = "Date"
RATE_COL = "Estimated Unemployment Rate (%)"
REGION_COL = "Region"  # Optional; set to None if not present
# -------------------------------------------------------------

if not Path(DATA_FILE).exists():
    raise FileNotFoundError(
        f"Cannot find {DATA_FILE}. Put your internship CSV beside this script "
        "or change DATA_FILE to its path."
    )

df = pd.read_csv(DATA_FILE)
df.columns = df.columns.str.strip()

print("First five rows:\n", df.head())
print("\nColumns:", df.columns.tolist())
print("\nShape:", df.shape)
print("\nMissing values before cleaning:\n", df.isnull().sum())

# Convert the date and unemployment-rate columns
if DATE_COL not in df.columns or RATE_COL not in df.columns:
    raise ValueError(
        "Column names do not match the CONFIG section. "
        f"Available columns: {df.columns.tolist()}"
    )

df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce", dayfirst=True)
df[RATE_COL] = pd.to_numeric(df[RATE_COL], errors="coerce")
df = df.dropna(subset=[DATE_COL, RATE_COL]).copy()
df = df.drop_duplicates()
df = df.sort_values(DATE_COL)

print("\nRows after cleaning:", len(df))
print("\nUnemployment-rate summary:\n", df[RATE_COL].describe())

# Monthly average makes daily/weekly observations easier to interpret
df["Month"] = df[DATE_COL].dt.to_period("M").dt.to_timestamp()
monthly = df.groupby("Month", as_index=False)[RATE_COL].mean()

plt.figure(figsize=(12, 5))
sns.lineplot(data=monthly, x="Month", y=RATE_COL, marker="o")
plt.title("Unemployment rate over time (monthly average)")
plt.xlabel("Month")
plt.ylabel("Unemployment rate (%)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("unemployment_trend.png")
plt.show()

# Compare regions, if the dataset includes a region column
if REGION_COL and REGION_COL in df.columns:
    regional = df.groupby(REGION_COL)[RATE_COL].mean().sort_values(ascending=False)
    print("\nAverage unemployment rate by region:\n", regional)
    plt.figure(figsize=(12, 6))
    regional.plot(kind="bar")
    plt.title("Average unemployment rate by region")
    plt.ylabel("Average unemployment rate (%)")
    plt.xlabel("Region")
    plt.xticks(rotation=75)
    plt.tight_layout()
    plt.savefig("unemployment_by_region.png")
    plt.show()

# Descriptive comparison around the COVID-19 period.
# This is an exploratory comparison, not proof that COVID-19 alone caused changes.
pre_covid = df.loc[df[DATE_COL] < "2020-03-01", RATE_COL]
covid_period = df.loc[
    (df[DATE_COL] >= "2020-03-01") & (df[DATE_COL] <= "2021-12-31"),
    RATE_COL
]
after_period = df.loc[df[DATE_COL] > "2021-12-31", RATE_COL]

print("\nPeriod averages (descriptive):")
for label, values in [
    ("Before March 2020", pre_covid),
    ("March 2020 to December 2021", covid_period),
    ("After December 2021", after_period),
]:
    if not values.empty:
        print(f"{label}: {values.mean():.2f}%")

monthly.to_csv("monthly_unemployment_summary.csv", index=False)
print("\nSaved charts and monthly_unemployment_summary.csv")
