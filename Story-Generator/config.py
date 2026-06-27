# ===========================
# Model Configuration
# ===========================

MODEL_NAME = "distilgpt2"

# ===========================
# Dataset
# ===========================

DATASET_PATH = "dataset/stories.csv"

# Use a subset for the first training run.
DATASET_SIZE = 100000

# ===========================
# Tokenization
# ===========================

MAX_LENGTH = 256

# ===========================
# Training
# ===========================

NUM_EPOCHS = 4

LEARNING_RATE = 5e-5

BATCH_SIZE = 4

WEIGHT_DECAY = 0.01

# ===========================
# Saving
# ===========================

OUTPUT_DIR = "outputs"

CHECKPOINT_DIR = "checkpoints"

MODEL_DIR = "model"

LOG_DIR = "logs"

# ===========================
# Generation
# ===========================

TEMPERATURE = 0.8

TOP_K = 50

TOP_P = 0.95

MAX_NEW_TOKENS = 200