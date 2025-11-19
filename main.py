import multiprocessing
import torch
import logging
from src.data_preparation import load_and_preprocess_data, get_subsetted_datasets
from src.train_baseline import train_baseline_model
from src.train_qat import train_qat_pytorch, export_qat_to_onnx
from src.quantization import apply_dynamic_quantization, apply_static_quantization
from src.compare_models import ModelComparator
from config import (
    MODEL_NAME, MAX_SEQUENCE_LENGTH, TOKENIZER_SAVE_PATH,
    TOKENIZED_DATASET_SAVE_PATH, NUM_PROCESSES_FOR_MAP, SUBSET_SIZE,
    BASELINE_OUTPUT_DIR, PER_DEVICE_EVAL_BATCH_SIZE, PER_DEVICE_TRAIN_BATCH_SIZE,
    LEARNING_RATE, WEIGHT_DECAY, NUM_TRAIN_EPOCHS, FINE_TUNED_MODEL_SAVE_PATH,
    NUM_QAT_EPOCHS, QUANTIZED_QAT_MODEL_SAVE_PATH, ONNX_MODEL_SAVE_PATH
)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

if __name__ == '__main__':
    multiprocessing.set_start_method('spawn', force=True)

    # 1. Setup Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # 2. Data Preparation
    logger.info("Loading and preprocessing data...")
    sst2_ds, tokenized_ds, tokenizer = load_and_preprocess_data(
        model_name=MODEL_NAME,
        tokenizer_save_path=TOKENIZER_SAVE_PATH,
        tokenized_dataset_save_path=TOKENIZED_DATASET_SAVE_PATH,
        max_length=MAX_SEQUENCE_LENGTH,
        num_processes_for_map=NUM_PROCESSES_FOR_MAP
    )

    tok_train_ds, tok_val_ds = get_subsetted_datasets(
        tokenized_ds=tokenized_ds,
        train_subset_size=SUBSET_SIZE,
    )

    # 3. Train Baseline (FP32)
    logger.info("--- Step 1: Baseline Training ---")
    # Uncomment to retrain baseline
    # train_baseline_model(
    #     model_name=MODEL_NAME,
    #     output_dir=BASELINE_OUTPUT_DIR,
    #     num_train_epochs=NUM_TRAIN_EPOCHS,
    #     per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
    #     per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
    #     learning_rate=LEARNING_RATE,
    #     weight_decay=WEIGHT_DECAY,
    #     train_ds=tok_train_ds,
    #     eval_ds=tok_val_ds,
    #     save_path=FINE_TUNED_MODEL_SAVE_PATH,
    #     tokenizer=tokenizer
    # )

    # 4. Train QAT Model
    logger.info("--- Step 2: Quantization Aware Training (QAT) ---")
    # Uncomment to retrain QAT
    # train_qat_pytorch(
    #     baseline_model_path=FINE_TUNED_MODEL_SAVE_PATH,
    #     train_ds=tok_train_ds,
    #     eval_ds=tok_val_ds,
    #     tokenizer=tokenizer,
    #     save_path=QUANTIZED_QAT_MODEL_SAVE_PATH,
    #     num_epochs=NUM_QAT_EPOCHS
    # )
    
    # Export QAT to ONNX
    # export_qat_to_onnx(
    #     qat_model_path=QUANTIZED_QAT_MODEL_SAVE_PATH,
    #     tokenizer=tokenizer,
    #     onnx_output_path=ONNX_MODEL_SAVE_PATH
    # )

    # 5. Comprehensive Comparison
    logger.info("--- Step 3: Comparing All Models ---")
    comparator = ModelComparator(tokenizer=tokenizer, eval_dataset=tok_val_ds)

    # Add Baseline
    comparator.add_pytorch_model(FINE_TUNED_MODEL_SAVE_PATH, "Baseline (FP32)")

    # Add Dynamic PTQ (Created on the fly)
    from transformers import AutoModelForSequenceClassification
    baseline_model = AutoModelForSequenceClassification.from_pretrained(FINE_TUNED_MODEL_SAVE_PATH)
    dynamic_model = apply_dynamic_quantization(baseline_model)
    comparator.add_pytorch_model(dynamic_model, "Dynamic PTQ (INT8)")

    # Add QAT (if trained)
    import os
    if os.path.exists(QUANTIZED_QAT_MODEL_SAVE_PATH):
        comparator.add_pytorch_model(QUANTIZED_QAT_MODEL_SAVE_PATH, "QAT PyTorch (INT8)")
    
    if os.path.exists(ONNX_MODEL_SAVE_PATH):
        comparator.add_onnx_model(ONNX_MODEL_SAVE_PATH, "QAT ONNX (INT8)")

    # Generate Report
    results = comparator.compare()
    comparator.print_report()
    comparator.plot_results()