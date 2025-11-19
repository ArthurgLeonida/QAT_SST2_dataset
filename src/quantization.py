"""
Quantization utilities for PyTorch models.
Implements Dynamic PTQ, Static PTQ, and helpers for QAT.
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, DataCollatorWithPadding
from typing import Optional, Dict, Any
import copy
from tqdm.auto import tqdm


def apply_dynamic_quantization(
    model: nn.Module,
    dtype: torch.dtype = torch.qint8
) -> nn.Module:
    """
    Apply dynamic quantization to a PyTorch model.
    
    Dynamic quantization:
    - Quantizes weights to INT8 at model load time
    - Activations remain FP32 but are dynamically quantized during inference
    - Good for memory-bound models (like RNNs, LSTMs, Transformers)
    - No calibration needed
    
    Args:
        model: The model to quantize
        dtype: Target dtype for quantized weights (default: torch.qint8)
    
    Returns:
        Quantized model
    """
    model.to("cpu")
    model.eval()
    
    layers_to_quantize = {torch.nn.Linear}
    
    quantized_model = torch.quantization.quantize_dynamic(
        model=model,
        qconfig_spec=layers_to_quantize,
        dtype=dtype,
        inplace=False
    )
    
    return quantized_model


def apply_static_quantization(
    model: nn.Module,
    calibration_dataloader: DataLoader,
    device: str = "cpu",
    qconfig_name: str = "x86"
) -> nn.Module:
    """
    Apply static quantization to a PyTorch model with calibration.
    
    Static quantization:
    - Quantizes both weights and activations to INT8
    - Requires calibration with representative data
    - Better performance than dynamic quantization
    - Observes activation ranges during calibration
    
    Args:
        model: The model to quantize
        calibration_dataloader: DataLoader with calibration data
        device: Device for calibration ("cpu" or "cuda")
        qconfig_name: Quantization config ("x86" or "qnnpack" for mobile)
    
    Returns:
        Statically quantized model
    """
    model.to("cpu")  # Static quantization works on CPU
    model.eval()
    
    # Create a copy to avoid modifying the original
    model_to_quantize = copy.deepcopy(model)
    
    # Set quantization configuration
    if qconfig_name == "x86":
        qconfig = torch.quantization.get_default_qconfig('x86')
    elif qconfig_name == "qnnpack":
        qconfig = torch.quantization.get_default_qconfig('qnnpack')
    else:
        qconfig = torch.quantization.get_default_qconfig('x86')
    
    model_to_quantize.qconfig = qconfig
    
    # Fuse modules (if applicable) - for DistilBERT, limited fusion opportunities
    # torch.quantization.fuse_modules(model_to_quantize, [...], inplace=True)
    
    # Prepare model for static quantization (inserts observers)
    torch.quantization.prepare(model_to_quantize, inplace=True)
    
    # Calibration phase: run representative data through the model
    print("Calibrating model with representative data...")
    with torch.no_grad():
        for i, batch in enumerate(tqdm(calibration_dataloader, desc="Calibration")):
            try:
                input_ids = batch['input_ids']
                attention_mask = batch['attention_mask']
                
                # Forward pass to collect statistics
                _ = model_to_quantize(input_ids=input_ids, attention_mask=attention_mask)
            except Exception as e:
                print(f"Warning: Calibration batch {i} failed: {e}")
                continue
    
    # Convert to quantized model
    torch.quantization.convert(model_to_quantize, inplace=True)
    
    print("Static quantization complete!")
    return model_to_quantize


def prepare_model_for_qat(
    model: nn.Module,
    qconfig_name: str = "x86"
) -> nn.Module:
    """
    Prepare a model for Quantization-Aware Training (QAT).
    
    QAT:
    - Inserts fake quantization nodes during training
    - Model learns to compensate for quantization errors
    - Typically yields better accuracy than PTQ
    - Requires retraining
    
    Args:
        model: The model to prepare for QAT
        qconfig_name: Quantization config ("x86" or "qnnpack")
    
    Returns:
        Model prepared for QAT
    """
    model.train()
    
    # Set quantization configuration
    if qconfig_name == "x86":
        qconfig = torch.quantization.get_default_qat_qconfig('x86')
    elif qconfig_name == "qnnpack":
        qconfig = torch.quantization.get_default_qat_qconfig('qnnpack')
    else:
        qconfig = torch.quantization.get_default_qat_qconfig('x86')
    
    model.qconfig = qconfig
    
    # Exclude embeddings from quantization (common practice)
    if hasattr(model, 'distilbert'):
        if hasattr(model.distilbert, 'embeddings'):
            model.distilbert.embeddings.qconfig = None
    
    # Prepare for QAT (inserts fake quantization modules)
    torch.quantization.prepare_qat(model, inplace=True)
    
    print("Model prepared for QAT. Train normally, then call convert_qat_model().")
    return model


def convert_qat_model(model: nn.Module) -> nn.Module:
    """
    Convert a QAT-trained model to a fully quantized model.
    
    This should be called after training with fake quantization.
    
    Args:
        model: QAT-trained model
    
    Returns:
        Fully quantized model
    """
    model.eval()
    model.to("cpu")
    
    quantized_model = torch.quantization.convert(model, inplace=False)
    
    print("QAT model converted to quantized model!")
    return quantized_model


def get_model_size_mb(model: nn.Module, temp_path: str = "temp_model.pt") -> float:
    """
    Calculate the size of a PyTorch model in MB.
    
    Args:
        model: The model to measure
        temp_path: Temporary file path to save the model
    
    Returns:
        Model size in MB
    """
    import os
    
    torch.save(model.state_dict(), temp_path)
    size_mb = os.path.getsize(temp_path) / (1024 * 1024)
    os.remove(temp_path)
    
    return size_mb


def compare_quantization_methods(
    baseline_model_path: str,
    tokenizer,
    calibration_dataset,
    batch_size: int = 16
) -> Dict[str, Any]:
    """
    Compare different quantization methods on the same baseline model.
    
    Args:
        baseline_model_path: Path to the baseline FP32 model
        tokenizer: Tokenizer for data collation
        calibration_dataset: Dataset for static quantization calibration
        batch_size: Batch size for calibration
    
    Returns:
        Dictionary with model sizes for each method
    """
    results = {}
    
    # Load baseline model
    baseline_model = AutoModelForSequenceClassification.from_pretrained(baseline_model_path)
    baseline_size = get_model_size_mb(baseline_model, "temp_baseline.pt")
    results['baseline_fp32'] = baseline_size
    print(f"Baseline FP32 model size: {baseline_size:.2f} MB")
    
    # Dynamic quantization
    print("\nApplying dynamic quantization...")
    dynamic_model = apply_dynamic_quantization(copy.deepcopy(baseline_model))
    dynamic_size = get_model_size_mb(dynamic_model, "temp_dynamic.pt")
    results['dynamic_int8'] = dynamic_size
    print(f"Dynamic quantized model size: {dynamic_size:.2f} MB")
    print(f"Compression ratio: {baseline_size / dynamic_size:.2f}x")
    
    # Static quantization
    print("\nApplying static quantization...")
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    calibration_loader = DataLoader(
        calibration_dataset,
        batch_size=batch_size,
        collate_fn=data_collator,
        shuffle=True
    )
    
    static_model = apply_static_quantization(
        copy.deepcopy(baseline_model),
        calibration_loader
    )
    static_size = get_model_size_mb(static_model, "temp_static.pt")
    results['static_int8'] = static_size
    print(f"Static quantized model size: {static_size:.2f} MB")
    print(f"Compression ratio: {baseline_size / static_size:.2f}x")
    
    return results
