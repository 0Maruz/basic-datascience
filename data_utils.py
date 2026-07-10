"""data_utils.py: Library for data loading, EDA, and train/test splitting."""
import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import config

def load_data(file_path: str) -> pd.DataFrame:
    """Loads data from a CSV file.

    Missing-value imputation is NOT done here: it lives inside the model
    pipeline (model_utils.build_preprocessor) so it is fit on the training
    split only, preventing test-set leakage.
    """
    print(f"📦 Loading dataset from: {file_path}")
    df = pd.read_csv(file_path)
    print(f"✅ Data loaded successfully. Shape: {df.shape}")
    return df

def perform_eda(df: pd.DataFrame):
    """Performs Exploratory Data Analysis (EDA) and saves insights."""
    print("📊 Executing Exploratory Data Analysis (EDA)...")

    # 1. Descriptive Statistics
    stats_path = os.path.join(config.OUTPUT_DIR, "descriptive_statistics.csv")
    df.describe().to_csv(stats_path)
    print(f"📄 Summary statistics exported to: {stats_path}")

    # 2. Correlation Matrix Heatmap
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.empty:
        print("⚠️ No numeric columns found — skipping correlation heatmap.")
        return

    plt.figure(figsize=(10, 8))
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
    plt.title('Feature Correlation Matrix', fontsize=14)
    plt.tight_layout()

    heatmap_path = os.path.join(config.OUTPUT_DIR, "correlation_matrix.png")
    plt.savefig(heatmap_path)
    plt.close()
    print(f"💾 Correlation matrix plot saved to: {heatmap_path}")

def split_features_target(df: pd.DataFrame, target_column: str, stratify: bool = False):
    """Splits dataset into X and y along with Train/Test split.

    Set stratify=True for classification so class proportions are preserved
    in both splits (protects minority classes from vanishing from the test set).
    """
    if target_column not in df.columns:
        raise KeyError(
            f"Target column '{target_column}' not found in the dataset. "
            f"Available columns: {list(df.columns)}. "
            "Pass the correct name via run_pipeline(target_column=...)."
        )
    X = df.drop(columns=[target_column])
    y = df[target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y if stratify else None,
    )
    return X_train, X_test, y_train, y_test
