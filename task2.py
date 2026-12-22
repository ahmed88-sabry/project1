import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Read Dataset
train = pd.read_csv(r"D:\python\Project1\Project1\HR Analytics_ Job Change of Data Scientists Dataset\aug_train.csv")
test = pd.read_csv(r"D:\python\Project1\Project1\HR Analytics_ Job Change of Data Scientists Dataset\aug_test.csv")
print("Train Shape:", train.shape)
print("Test Shape:", test.shape)
print("\nMissing Values:\n", train.isnull().sum())
print("\nDuplicates:", train.duplicated().sum())
print("\nTarget Distribution:\n", train["target"].value_counts())
# Data Cleaning
def clean_data(df, is_train=True):
    df = df.drop_duplicates().copy()

    if "enrollee_id" in df.columns:
        df = df.drop_duplicates(subset="enrollee_id")

    if "city_development_index" in df.columns:
        df.loc[~df["city_development_index"].between(0, 1),
               "city_development_index"] = np.nan

    if "training_hours" in df.columns:
        df.loc[df["training_hours"] < 0, "training_hours"] = np.nan

    if is_train:
        df = df[df["target"].isin([0, 1])].copy()

    num_cols = df.select_dtypes(include="number").columns.drop(
        ["enrollee_id", "target"], errors="ignore"
    )
    cat_cols = df.select_dtypes(include="object").columns

    df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    df[cat_cols] = df[cat_cols].fillna("Unknown")

    return df

train = clean_data(train)
test = clean_data(test, False)
train.to_csv("cleaned_train.csv", index=False)
test.to_csv("cleaned_test.csv", index=False)
# Statistic Analysis
num_cols = train.select_dtypes(include="number").columns.drop(
    ["enrollee_id", "target"], errors="ignore"
)
stats = train[num_cols].agg(["mean", "median", "min", "max"]).T
stats["mode"] = train[num_cols].mode().iloc[0]
stats.to_csv("statistical_summary.csv")
outliers = []
for col in num_cols:
    q1, q3 = train[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    count = ((train[col] < low) | (train[col] > high)).sum()
    outliers.append([col, low, high, count])
pd.DataFrame(
    outliers,
    columns=["Column", "Lower", "Upper", "Outliers"]
).to_csv("outlier_summary.csv", index=False)
sns.set_theme(style="whitegrid")
# Target Distribution
target_counts = train["target"].value_counts().sort_index()
print("\nTarget 0:", target_counts.get(0, 0))
print("Target 1:", target_counts.get(1, 0))
print("\nTarget Percentage:\n", train["target"].value_counts(normalize=True) * 100)
# Target Bar
plt.figure()
target_counts.plot(kind="bar")
plt.title("Target Distribution")
plt.xlabel("Target")
plt.ylabel("Candidates")
plt.savefig("target_bar.png")
plt.show()
# Target Pie 
plt.figure()
target_counts.plot(kind="pie", autopct="%1.1f%%")
plt.title("Target Percentage")
plt.ylabel("")
plt.savefig("target_pie.png")
plt.show()
# Histograms and Box Plots
for col in num_cols:
    plt.figure()
    train[col].hist(bins=30)
    plt.title(f"Histogram of {col}")
    plt.savefig(f"hist_{col}.png")
    plt.show()
    plt.figure()
    sns.boxplot(x=train[col])
    plt.title(f"Box Plot of {col}")
    plt.savefig(f"box_{col}.png")
    plt.show()
# Categorical Bar Charts
cat_cols = train.select_dtypes(include="object").columns
for col in cat_cols:
    plt.figure(figsize=(8, 4))
    train[col].value_counts().head(10).plot(kind="bar")
    plt.title(f"{col} Distribution")
    plt.tight_layout()
    plt.savefig(f"bar_{col}.png")
    plt.show()
# Correlation Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(train[num_cols.tolist() + ["target"]].corr(),
            annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.show()
for col in num_cols:# Numerical
    plt.figure()
    sns.boxplot(data=train, x="target", y=col)
    plt.title(f"{col} vs Target")
    plt.savefig(f"relation_{col}.png")
    plt.show()
for col in cat_cols:# Categorical
    rates = train.groupby(col)["target"].mean().sort_values(ascending=False)
    print(f"\n{col} vs Target:\n", rates)
    rates.to_csv(f"target_relation_{col}.csv")
    plt.figure(figsize=(8, 4))
    rates.head(10).plot(kind="bar")
    plt.title(f"Target 1 Rate by {col}")
    plt.ylabel("Target 1 Rate")
    plt.tight_layout()
    plt.savefig(f"target_rate_{col}.png")
    plt.show()
# Findings 
findings = [
    f"Target 0: {(train['target'] == 0).sum()}",
    f"Target 1: {(train['target'] == 1).sum()}",
    f"Remaining missing values: {train.isnull().sum().sum()}",
    f"Remaining duplicates: {train.duplicated().sum()}",
    "Missing numerical values were filled using median.",
    "Missing categorical values were filled with Unknown.",
    "Outliers were detected using IQR and retained."
]
with open("key_findings.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(findings))
print("\nTask 2 Completed Successfully!")