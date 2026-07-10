"""main.py: Central orchestrator execution script (The Pipeline Entrypoint)."""
import pandas as pd
import numpy as np
import os
import config
import data_utils
import model_utils

def generate_synthetic_data(task_type='regression'):
    """Generates high-quality synthetic datasets if no real data is found."""
    file_path = os.path.join(config.DATA_DIR, f"synthetic_{task_type}_data.csv")
    if not os.path.exists(file_path):
        np.random.seed(config.RANDOM_STATE)
        n_samples = 200

        X1 = np.random.randn(n_samples)
        X2 = np.random.rand(n_samples) * 5
        X3 = np.random.randint(10, 100, n_samples)

        if task_type == 'regression':
            target = 3.5 * X1 + 2.0 * X2 + 0.1 * X3 + np.random.randn(n_samples)
        else:
            logit = 1.5 * X1 + 0.5 * X2 - 0.05 * X3
            prob = 1 / (1 + np.exp(-logit))
            target = (prob > 0.5).astype(int)

        df = pd.DataFrame({'feature_alpha': X1, 'feature_beta': X2, 'feature_gamma': X3, 'target': target})
        df.to_csv(file_path, index=False)
        print(f"✨ Synthetic dataset generated for [{task_type}] task at: {file_path}")
    return file_path

def run_pipeline(task_type='regression', custom_data_path=None, target_column='target'):
    if task_type not in model_utils.ESTIMATORS:
        raise ValueError(
            f"Unknown task_type '{task_type}'. Choose from: {sorted(model_utils.ESTIMATORS)}"
        )

    print(f"\n🚀 Initiating Data Science End-to-End Pipeline [{task_type.upper()} TASK]")
    print("=" * 70)

    config.ensure_dirs()

    # A user-supplied path must exist — a typo should fail loudly,
    # never silently train on synthetic data instead.
    if custom_data_path:
        if not os.path.exists(custom_data_path):
            raise FileNotFoundError(
                f"Custom dataset not found: '{custom_data_path}'. "
                "Check the path, or omit custom_data_path to use synthetic data."
            )
        data_path = custom_data_path
    else:
        data_path = generate_synthetic_data(task_type=task_type)

    # Execute Pipeline
    df = data_utils.load_data(data_path)
    data_utils.perform_eda(df)
    X_train, X_test, y_train, y_test = data_utils.split_features_target(
        df, target_column, stratify=(task_type == 'classification')
    )

    model = model_utils.train_model(X_train, y_train, task_type)
    if task_type == 'regression':
        model_utils.evaluate_regression(model, X_test, y_test)
    else:
        model_utils.evaluate_classification(model, X_test, y_test)
    model_utils.save_model(model, f"random_forest_{task_type}_v1")

    print("=" * 70)
    print(f"🎉 Pipeline execution for [{task_type}] task completed successfully!")

if __name__ == "__main__":
    # Standard fallback trigger
    run_pipeline(task_type='regression')
