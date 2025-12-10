# src/utils/config.py

# ======================
# DATA
# ======================
DATA_PATH = "src/data/leapgest_preproc.npz"
INPUT_SIZE = (64, 64)
NUM_CLASSES = 10

# ======================
# TRAINING
# ======================
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 0.001
VAL_SPLIT = 0.2

# ======================
# MODEL
# ======================
MODEL_NAME = "SimpleCNN"
MODEL_SAVE_PATH = "src/models/simple_cnn.pth"

# ======================
# MLFLOW
# ======================
MLFLOW_EXPERIMENT_NAME = "HandGestureRecognition"
MLFLOW_TRACKING_URI = "file:./mlruns"

# ======================
# API
# ======================
CONFIDENCE_THRESHOLD = 0.6
