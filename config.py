"""config.py: Global configuration settings for the Data Science project."""
import os

# Directory settings
DATA_DIR = "data"
MODEL_DIR = "models"
OUTPUT_DIR = "outputs"

# Machine Learning Hyperparameters & Settings
RANDOM_STATE = 42
TEST_SIZE = 0.25
N_ESTIMATORS = 200
MAX_DEPTH = 10

def ensure_dirs():
    """Creates the runtime directories (data/, models/, outputs/).

    Called explicitly by the pipeline entrypoint so that importing this
    module stays free of filesystem side effects.
    """
    for folder in (DATA_DIR, MODEL_DIR, OUTPUT_DIR):
        os.makedirs(folder, exist_ok=True)
