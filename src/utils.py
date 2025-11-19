"""
Utility functions for model training, evaluation, and tokenization.
"""
from transformers import AutoTokenizer, DistilBertTokenizer
import os
import numpy as np
import evaluate
import logging
from typing import Tuple, Optional
import torch


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def get_tokenizer(
    model_name: str = "distilbert-base-uncased", 
    save_path: Optional[str] = None
) -> DistilBertTokenizer:
    """
    Loads and returns a pre-trained tokenizer.
    If save_path is provided and the tokenizer files exist, it loads from there.
    Otherwise, it loads from the Hugging Face Hub.
    
    Args:
        model_name: Name of the model on Hugging Face Hub
        save_path: Optional local path to save/load tokenizer
        
    Returns:
        Loaded tokenizer
    """
    if save_path and os.path.isdir(save_path):
        logger.info(f"Loading tokenizer from local path: {save_path}")
        return DistilBertTokenizer.from_pretrained(save_path)
    else:
        logger.info(f"Loading tokenizer from Hugging Face Hub: {model_name}")
        tokenizer = DistilBertTokenizer.from_pretrained(model_name)
        if save_path:
            logger.info(f"Saving tokenizer to local path: {save_path}")
            os.makedirs(save_path, exist_ok=True)
            tokenizer.save_pretrained(save_path)
        return tokenizer


def compute_metrics(eval_pred: Tuple[np.ndarray, np.ndarray]) -> dict:
    """
    Computes accuracy for the evaluation predictions.
    
    This function is used as a callback during training/evaluation with
    Hugging Face Trainer. It receives model outputs and true labels,
    converts logits to predictions, and computes accuracy.
    
    Args:
        eval_pred: Tuple of (predictions, labels)
            - predictions: Model outputs (logits) with shape (batch_size, num_classes)
            - labels: True labels with shape (batch_size,)
    
    Returns:
        Dictionary containing accuracy score
        
    Example:
        >>> logits = np.array([[0.1, 0.9], [0.8, 0.2]])  # 2 samples, 2 classes
        >>> labels = np.array([1, 0])  # True labels
        >>> compute_metrics((logits, labels))
        {'accuracy': 1.0}
    """
    accuracy_metric = evaluate.load("accuracy")
    predictions, labels = eval_pred
    
    # Convert logits to predicted class indices
    # argmax finds the index of the highest value along axis 1
    predictions = np.argmax(predictions, axis=1)
    
    return accuracy_metric.compute(predictions=predictions, references=labels)


def print_model_summary(model: torch.nn.Module, model_name: str = "Model"):
    """
    Print a summary of the model architecture and parameter count.
    
    Args:
        model: PyTorch model
        model_name: Name to display in the summary
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    logger.info(f"\n{'='*60}")
    logger.info(f"{model_name} Summary")
    logger.info(f"{'='*60}")
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")
    logger.info(f"Non-trainable parameters: {total_params - trainable_params:,}")
    logger.info(f"{'='*60}\n")


def get_device() -> torch.device:
    """
    Get the best available device (CUDA > CPU).
    
    Returns:
        torch.device object
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        logger.info("CUDA not available. Using CPU.")
    
    return device