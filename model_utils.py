"""model_utils.py: Library for training, evaluation, and model serialization."""
import os
import numpy as np
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, classification_report, confusion_matrix
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import joblib
import config

ESTIMATORS = {
    'regression': RandomForestRegressor,
    'classification': RandomForestClassifier,
}

def build_preprocessor() -> ColumnTransformer:
    """Builds the preprocessing stage: median imputation for numeric features,
    mode imputation + one-hot encoding for categorical features.

    Living inside the model pipeline means it is fit on the training split
    only (no test-set leakage) and is serialized together with the estimator,
    so the saved model can be applied directly to new raw data.
    """
    numeric = SimpleImputer(strategy='median')
    categorical = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False)),
    ])
    return ColumnTransformer([
        ('numeric', numeric, make_column_selector(dtype_include=np.number)),
        ('categorical', categorical, make_column_selector(dtype_exclude=np.number)),
    ])

def train_model(X_train, y_train, task_type: str) -> Pipeline:
    """Trains a preprocessing + Random Forest pipeline for the given task."""
    if task_type not in ESTIMATORS:
        raise ValueError(
            f"Unknown task_type '{task_type}'. Choose from: {sorted(ESTIMATORS)}"
        )
    print(f"🤖 Training Random Forest ({task_type})...")
    model = Pipeline([
        ('preprocessor', build_preprocessor()),
        ('estimator', ESTIMATORS[task_type](
            n_estimators=config.N_ESTIMATORS,
            max_depth=config.MAX_DEPTH,
            random_state=config.RANDOM_STATE,
        )),
    ])
    model.fit(X_train, y_train)
    print("🏆 Model trained successfully!")
    return model

def evaluate_regression(model, X_test, y_test):
    """Evaluates regression performance metrics (MAE, MSE, RMSE, R²)."""
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    print("\n🎯 --- Regression Evaluation Metrics ---")
    print(f"Mean Absolute Error (MAE)      : {mae:.4f}")
    print(f"Mean Squared Error (MSE)       : {mse:.4f}")
    print(f"Root Mean Squared Error (RMSE) : {rmse:.4f}")
    print(f"R-squared Score (R²)           : {r2:.4f}")

    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}

def evaluate_classification(model, X_test, y_test):
    """Evaluates classification performance metrics."""
    predictions = model.predict(X_test)
    acc = accuracy_score(y_test, predictions)

    print("\n🎯 --- Classification Evaluation Metrics ---")
    print(f"Accuracy Score: {acc:.4f}\n")
    print("Classification Report:")
    print(classification_report(y_test, predictions))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    return {"Accuracy": acc}

def save_model(model, filename: str):
    """Serializes and saves the trained pipeline (preprocessing + estimator)."""
    path = os.path.join(config.MODEL_DIR, f"{filename}.joblib")
    joblib.dump(model, path)
    print(f"💾 Model artifact saved securely at: {path}")
