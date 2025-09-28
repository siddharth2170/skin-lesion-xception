from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw" / "ham10000"
PROC_DIR = BASE_DIR / "data" / "processed"
OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR = BASE_DIR / "models"

IMAGES_DIR = RAW_DIR / "HAM10000_images"
METADATA_CSV = RAW_DIR / "HAM10000_metadata.csv"

# Preprocessing
IMG_SIZE = 128
RANDOM_STATE = 42
SPLIT_RATIOS = {"train": 0.81, "val": 0.09, "test": 0.10}

# Training
BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 1e-4
PATIENCE_EARLY_STOP = 10
PATIENCE_REDUCE_LR = 5
FACTOR_REDUCE_LR = 0.5

# Classes (HAM10000 labels)
CLASSES = ["nv", "mel", "bcc", "akiec", "bkl", "df", "vasc"]
