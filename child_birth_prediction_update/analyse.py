import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
# Path to your dataset (update if necessary)
DATA_PATH = r"F:\FinalProject\child_birth_prediction_updatedataset\cbd.csv"

# Output directory for results
OUTPUT_DIR = r"F:\FinalProject\child_birth_prediction_update\analysis_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------------------------------------------------
# 1. Load the dataset
# ------------------------------------------------------------
print("Loading dataset...")
df = pd.read_csv(DATA_PATH, encoding='utf-8', low_memory=False)
print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns\n")

# ------------------------------------------------------------
# 2. Basic information
# ------------------------------------------------------------
print("Data types:")
print(df.dtypes.value_counts())

# Save basic info to a text file
with open(os.path.join(OUTPUT_DIR, "dataset_info.txt"), 'w', encoding='utf-8') as f:
    f.write("Dataset shape: {}\n\n".format(df.shape))
    f.write("Column names:\n")
    f.write(", ".join(df.columns.tolist()))
    f.write("\n\nData types:\n")
    f.write(df.dtypes.to_string())
    f.write("\n\nFirst 5 rows:\n")
    f.write(df.head().to_string())

# ------------------------------------------------------------
# 3. Missing values analysis
# ------------------------------------------------------------
missing = df.isnull().sum()
missing_pct = (missing / len(df)) * 100
missing_df = pd.DataFrame({'Missing Count': missing, 'Missing %': missing_pct})
missing_df = missing_df[missing_df['Missing Count'] > 0].sort_values('Missing Count', ascending=False)
print("Missing values summary:")
print(missing_df)

missing_df.to_csv(os.path.join(OUTPUT_DIR, "missing_values.csv"))

# ------------------------------------------------------------
# 4. Summary statistics for numeric columns
# ------------------------------------------------------------
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if numeric_cols:
    desc_num = df[numeric_cols].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    desc_num.to_csv(os.path.join(OUTPUT_DIR, "numeric_summary.csv"))
    print("\nNumeric summary saved.")

# ------------------------------------------------------------
# 5. Frequency tables for categorical columns
# ------------------------------------------------------------
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
# Also include columns that are likely categorical but stored as numbers
# For example, 'PREVIOUS CESAREAN', 'MISCARRIAGES' etc. might be numeric but categorical.
# We'll treat any column with few unique values as categorical.
for col in df.columns:
    if col not in numeric_cols and col not in categorical_cols:
        if df[col].nunique() < 20:  # arbitrary threshold
            categorical_cols.append(col)
categorical_cols = list(set(categorical_cols))

if categorical_cols:
    print("\nGenerating frequency tables for categorical columns...")
    freq_dict = {}
    for col in categorical_cols:
        freq = df[col].value_counts(dropna=False).reset_index()
        freq.columns = [col, 'Count']
        freq['Percentage'] = (freq['Count'] / len(df)) * 100
        freq_dict[col] = freq
        freq.to_csv(os.path.join(OUTPUT_DIR, f"freq_{col}.csv"), index=False)
    print("Frequency tables saved.")

# ------------------------------------------------------------
# 6. Visualizations
# ------------------------------------------------------------
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("Set2")

# 6.1 Distribution of numeric columns
if numeric_cols:
    n_cols = len(numeric_cols)
    fig, axes = plt.subplots(nrows=n_cols, ncols=2, figsize=(12, 4*n_cols))
    if n_cols == 1:
        axes = [axes]
    for i, col in enumerate(numeric_cols):
        # Histogram
        axes[i][0].hist(df[col].dropna(), bins=30, edgecolor='black', alpha=0.7)
        axes[i][0].set_title(f'Distribution of {col}')
        axes[i][0].set_xlabel(col)
        axes[i][0].set_ylabel('Frequency')
        # Boxplot
        sns.boxplot(y=df[col], ax=axes[i][1])
        axes[i][1].set_title(f'Boxplot of {col}')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "numeric_distributions.png"), dpi=150)
    plt.close()

# 6.2 Count plots for categorical columns (limit to top 10 categories)
for col in categorical_cols:
    plt.figure(figsize=(10, 6))
    top_counts = df[col].value_counts().nlargest(10)
    sns.barplot(x=top_counts.index.astype(str), y=top_counts.values)
    plt.title(f'Top 10 values in {col}')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"countplot_{col}.png"))
    plt.close()

# 6.3 Correlation heatmap for numeric columns (if >1)
if len(numeric_cols) > 1:
    corr = df[numeric_cols].corr()
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True, linewidths=0.5)
    plt.title("Correlation Matrix (Numeric Variables)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "correlation_heatmap.png"), dpi=150)
    plt.close()

# 6.4 Relationship between key variables (e.g., BMI vs. RISK_SCORE)
if 'BMI' in df.columns and 'RISK_SCORE' in df.columns:
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df, x='BMI', y='RISK_SCORE', alpha=0.5)
    plt.title('BMI vs Risk Score')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "bmi_vs_risk.png"), dpi=150)
    plt.close()

# 6.5 Boxplot of risk score by delivery pattern
if 'RISK_SCORE' in df.columns and 'DELIVERY_PATTERN' in df.columns:
    plt.figure(figsize=(8, 6))
    sns.boxplot(data=df, x='DELIVERY_PATTERN', y='RISK_SCORE')
    plt.title('Risk Score by Delivery Pattern')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "risk_by_delivery.png"), dpi=150)
    plt.close()

print("\nAll visualizations saved to:", OUTPUT_DIR)

# ------------------------------------------------------------
# 7. Generate a simple report
# ------------------------------------------------------------
with open(os.path.join(OUTPUT_DIR, "analysis_report.txt"), 'w', encoding='utf-8') as f:
    f.write("DATASET ANALYSIS REPORT\n")
    f.write("=" * 50 + "\n")
    f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Dataset path: {DATA_PATH}\n")
    f.write(f"Number of rows: {df.shape[0]}\n")
    f.write(f"Number of columns: {df.shape[1]}\n\n")

    f.write("COLUMN TYPES:\n")
    f.write(df.dtypes.to_string())
    f.write("\n\n")

    f.write("MISSING VALUES:\n")
    if missing_df.empty:
        f.write("No missing values.\n")
    else:
        f.write(missing_df.to_string())
    f.write("\n\n")

    f.write("NUMERIC SUMMARY (selected percentiles):\n")
    if numeric_cols:
        f.write(desc_num.to_string())
    else:
        f.write("No numeric columns.\n")
    f.write("\n\n")

    f.write("CATEGORICAL COLUMNS AND UNIQUE VALUE COUNTS:\n")
    for col in categorical_cols:
        f.write(f"{col}: {df[col].nunique()} unique values\n")
    f.write("\n")

    f.write("END OF REPORT\n")

print("Analysis report saved.")

print("\n✅ All tasks completed. Check the output folder for results.")