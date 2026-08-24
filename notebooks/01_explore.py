"""
Step 1: Data Exploration
-------------------------
Goal: understand the shape, balance, and quality of the dataset
before we do any preprocessing or modeling.
"""

import pandas as pd

# 1. Load the dataset
# ---------------------
# pandas reads the CSV into a DataFrame - think of it as a table/spreadsheet
# living in memory that we can slice, filter, and query.
df = pd.read_csv("../data/fake_reviews_dataset.csv")

print("=" * 60)
print("1. BASIC SHAPE")
print("=" * 60)
# .shape returns (num_rows, num_columns)
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print(f"Column names: {list(df.columns)}")

print()
print("=" * 60)
print("2. FIRST FEW ROWS")
print("=" * 60)
print(df.head())

print()
print("=" * 60)
print("3. MISSING VALUES")
print("=" * 60)
# .isnull() marks each cell True/False if it's missing, .sum() adds up per column
print(df.isnull().sum())

print()
print("=" * 60)
print("4. LABEL (TARGET) BALANCE")
print("=" * 60)
# .value_counts() counts how many times each unique value appears
# normalize=True gives percentages instead of raw counts
print(df["label"].value_counts())
print()
print(df["label"].value_counts(normalize=True) * 100)

print()
print("=" * 60)
print("5. RATING DISTRIBUTION")
print("=" * 60)
print(df["rating"].describe())
print()
print("Rating distribution by label:")
print(df.groupby("label")["rating"].describe())

print()
print("=" * 60)
print("6. CATEGORY DISTRIBUTION")
print("=" * 60)
print(f"Number of unique categories: {df['category'].nunique()}")
print(df["category"].value_counts())

print()
print("=" * 60)
print("7. REVIEW TEXT LENGTH (in words)")
print("=" * 60)
# .str.split() breaks each review into a list of words, .str.len() counts them
df["word_count"] = df["text_"].str.split().str.len()
print(df["word_count"].describe())
print()
print("Word count by label:")
print(df.groupby("label")["word_count"].describe())

print()
print("=" * 60)
print("8. DUPLICATE ROWS")
print("=" * 60)
print(f"Fully duplicated rows: {df.duplicated().sum()}")
print(f"Duplicate review texts: {df['text_'].duplicated().sum()}")

print()
print("=" * 60)
print("9. SAMPLE REVIEWS (one CG, one OR)")
print("=" * 60)
print("--- CG (fake) example ---")
print(df[df["label"] == "CG"]["text_"].iloc[0])
print()
print("--- OR (real) example ---")
print(df[df["label"] == "OR"]["text_"].iloc[0])
