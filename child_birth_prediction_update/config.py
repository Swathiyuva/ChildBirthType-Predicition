# config.py
import os

# Base paths
BASE_DIR = r"F:\FinalProject\child_birth_prediction_update"
DATA_PATH = os.path.join(BASE_DIR, "dataset", "cbd.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)

# Model files
MODEL_FILE = os.path.join(MODEL_DIR, "birth_type_model.pkl")
LABEL_ENCODER_FILE = os.path.join(MODEL_DIR, "label_encoder.pkl")
FEATURE_INFO_FILE = os.path.join(MODEL_DIR, "feature_info.json")

# Training parameters
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_ESTIMATORS = 100
MAX_DEPTH = 20
MIN_SAMPLES_SPLIT = 5
MIN_SAMPLES_LEAF = 2

# Column names (if needed)
TARGET = "TYPE OF BIRTH"