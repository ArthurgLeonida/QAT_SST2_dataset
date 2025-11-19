# Model and Tokenizer Settings
MODEL_NAME = "distilbert-base-uncased"
MAX_SEQUENCE_LENGTH = 128

# Data Paths
TOKENIZER_SAVE_PATH = "./distilbert_tokenizer_local"
TOKENIZED_DATASET_SAVE_PATH = "./SST2_tokenized_dataset"
FINE_TUNED_MODEL_SAVE_PATH = "./fine_tuned_baseline_model"
BASELINE_OUTPUT_DIR = "./results_baseline"
QUANTIZED_QAT_MODEL_SAVE_PATH = "./qat_finetuning_output/QAT_model"
ONNX_MODEL_SAVE_PATH = "./ONNX_model"

QUANTIZED_MODEL_SAVE_PATH = "./PTQ_model"
PRUNED_MODEL_SAVE_PATH = "./PTUP_model"

# Training Hyperparameters
NUM_TRAIN_EPOCHS = 8
PER_DEVICE_TRAIN_BATCH_SIZE = 16
PER_DEVICE_EVAL_BATCH_SIZE = 16
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
USE_FP16 = True # Set to True if your GPU supports it (my RTX 3050 does)

# Quantization Settings
NUM_QAT_EPOCHS = 3 # Fewer epochs for QAT fine-tuning
QAT_LEARNING_RATE = 5e-6  # Lower learning rate for QAT (typically 1/10 to 1/4 of baseline)

# Calibration settings for Static PTQ
NUM_CALIBRATION_SAMPLES = 100  # Number of samples to use for calibration

# Pruning Settings (for future implementation)
PRUNING_AMOUNT = 0.2 # Percentage of weights to prune (20%)

# Multiprocessing
NUM_PROCESSES_FOR_MAP = 6 # Number of processes for datasets.map() (adjust based on your CPU cores)

# Subset for quick testing (set to -1 or a very large number for full dataset)
SUBSET_SIZE = -1  # Use -1 for full dataset, or set a specific number for a subset

# Logging
LOG_LEVEL = "INFO"  # Options: DEBUG, INFO, WARNING, ERROR
