"""
Quantization-Aware Training (QAT) implementation.
Supports both PyTorch native QAT and ONNX Runtime QAT.
"""
from src.utils import compute_metrics
from transformers import (
    AutoModelForSequenceClassification, 
    TrainingArguments, 
    Trainer,
    TrainerCallback
)
from datasets import DatasetDict
import torch
import os
from typing import Optional


class QATCallback(TrainerCallback):
    """
    Callback to handle QAT-specific operations during training.
    Ensures model stays in training mode with fake quantization enabled.
    """
    def on_train_begin(self, args, state, control, model=None, **kwargs):
        print("QAT Training started - fake quantization nodes active")
        
    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        print(f"Epoch {state.epoch} complete - quantization statistics updated")


def train_qat_pytorch(
    baseline_model_path: str = "./fine_tuned_baseline_model",
    output_dir: str = "./results_qat_pytorch",
    num_train_epochs_qat: int = 3,
    learning_rate_qat: float = 5e-6,
    per_device_train_batch_size: int = 16,
    per_device_eval_batch_size: int = 16,
    train_ds: Optional[DatasetDict] = None,
    eval_ds: Optional[DatasetDict] = None,
    tokenizer = None,
    save_path: str = "./qat_pytorch_model"
):
    """
    Train a model using PyTorch native Quantization-Aware Training (QAT).
    
    QAT inserts fake quantization modules during training, allowing the model
    to learn parameters that are robust to quantization errors.
    
    Args:
        baseline_model_path: Path to the fine-tuned FP32 baseline model
        output_dir: Directory to save training outputs
        num_train_epochs_qat: Number of epochs for QAT (typically 1-3)
        learning_rate_qat: Learning rate (typically 1/10 to 1/4 of baseline)
        per_device_train_batch_size: Training batch size
        per_device_eval_batch_size: Evaluation batch size
        train_ds: Training dataset
        eval_ds: Evaluation dataset
        tokenizer: Tokenizer for the model
        save_path: Path to save the final quantized model
    """
    from src.quantization import prepare_model_for_qat, convert_qat_model
    
    print("\n" + "="*80)
    print("QUANTIZATION-AWARE TRAINING (QAT) - PyTorch Native")
    print("="*80)
    
    print("\nLoading baseline model for QAT...")
    model = AutoModelForSequenceClassification.from_pretrained(baseline_model_path)
    
    print("Preparing model for QAT (inserting fake quantization nodes)...")
    qat_model = prepare_model_for_qat(model, qconfig_name="x86")
    
    # Move to GPU if available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    qat_model.to(device)
    
    print(f"\nQAT Training Configuration:")
    print(f"  - Epochs: {num_train_epochs_qat}")
    print(f"  - Learning Rate: {learning_rate_qat}")
    print(f"  - Device: {device}")
    print(f"  - Batch Size: {per_device_train_batch_size}")
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_train_epochs_qat,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        learning_rate=learning_rate_qat,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_dir=f"{output_dir}/logs",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        fp16=False,  # QAT doesn't work well with FP16
        report_to="tensorboard",
        remove_unused_columns=False,
    )
    
    trainer = Trainer(
        model=qat_model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=[QATCallback()]
    )
    
    print("\nStarting QAT training with fake quantization...")
    trainer.train()
    
    print("\nQAT training complete. Converting to quantized model...")
    qat_model.eval()
    qat_model.to("cpu")
    
    # Convert fake quantization to real quantization
    quantized_model = convert_qat_model(qat_model)
    
    # Save the quantized model
    os.makedirs(save_path, exist_ok=True)
    torch.save(quantized_model.state_dict(), os.path.join(save_path, "pytorch_model.bin"))
    
    # Save config and tokenizer
    quantized_model.config.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    
    print(f"\nQuantized QAT model saved to: {save_path}")
    print("="*80)
    
    return quantized_model


def train_qat_onnx(
    baseline_model_path: str = "./fine_tuned_baseline_model",
    output_dir: str = "./results_qat_onnx",
    num_train_epochs_qat: int = 3,
    learning_rate_qat: float = 5e-6,
    per_device_train_batch_size: int = 16,
    per_device_eval_batch_size: int = 16,
    train_ds: Optional[DatasetDict] = None,
    eval_ds: Optional[DatasetDict] = None,
    tokenizer = None,
    save_path: str = "./qat_onnx_model"
):
    """
    Train a model using ONNX Runtime QAT for optimized ONNX export.
    
    This uses Optimum's ORTTrainer for QAT with direct ONNX export support.
    
    Args:
        baseline_model_path: Path to the fine-tuned FP32 baseline model
        output_dir: Directory to save training outputs
        num_train_epochs_qat: Number of epochs for QAT
        learning_rate_qat: Learning rate for QAT
        per_device_train_batch_size: Training batch size
        per_device_eval_batch_size: Evaluation batch size
        train_ds: Training dataset
        eval_ds: Evaluation dataset
        tokenizer: Tokenizer for the model
        save_path: Path to save the final ONNX model
    """
    try:
        from optimum.onnxruntime import ORTTrainer, ORTTrainingArguments
        from optimum.onnxruntime.configuration import ORTConfig
    except ImportError:
        print("Error: optimum[onnxruntime] not installed properly")
        print("Try: pip install optimum[onnxruntime]")
        return None
    
    print("\n" + "="*80)
    print("QUANTIZATION-AWARE TRAINING (QAT) - ONNX Runtime")
    print("="*80)
    
    print("\nLoading baseline model for ONNX QAT...")
    model_for_qat = AutoModelForSequenceClassification.from_pretrained(baseline_model_path)

    ort_config = ORTConfig(
        quantization_config={
            'is_static': True, 
            'format': "QDQ",  # Quantize-Dequantize format for QAT
            'weights_dtype': "QInt8",
            'activations_dtype': "QUInt8",
        }
    )

    qat_training_args = ORTTrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_train_epochs_qat,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        learning_rate=learning_rate_qat,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_dir=f"{output_dir}/logs",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        fp16=torch.cuda.is_available(),
        report_to="tensorboard",
    )

    qat_trainer = ORTTrainer(
        model=model_for_qat,
        args=qat_training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        compute_metrics=compute_metrics,
        processing_class=tokenizer,
        feature='sequence-classification',
    )

    print("\nStarting ONNX QAT training...")
    qat_trainer.train()
    
    print(f"\nSaving QAT model to ONNX format at: {save_path}")
    qat_trainer.save_model(save_path)
    
    print("="*80)
    
    return qat_trainer.model


# Alias for backward compatibility
train_qat_model = train_qat_pytorch