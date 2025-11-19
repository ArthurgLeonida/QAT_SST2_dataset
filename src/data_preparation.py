"""
Data preparation utilities for SST-2 sentiment analysis dataset.
Handles loading, tokenization, and subsetting of the dataset.
"""
from datasets import load_dataset, load_from_disk, DatasetDict, Dataset 
from transformers import AutoTokenizer
from src.utils import get_tokenizer
import os
from functools import partial
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


def load_and_preprocess_data(
    model_name: str, 
    max_length: int, 
    tokenizer_save_path: str, 
    tokenized_dataset_save_path: str, 
    num_processes_for_map: int
) -> Tuple[DatasetDict, DatasetDict, AutoTokenizer]:
    """
    Load and preprocess the SST-2 dataset for training or evaluation.
    
    This function:
    1. Loads the SST-2 dataset from the GLUE benchmark
    2. Loads or downloads the tokenizer
    3. Tokenizes the dataset (or loads pre-tokenized version if available)
    4. Caches tokenized data for faster subsequent loads
    
    Args:
        model_name: The name of the model to use for tokenization
        max_length: Maximum sequence length for tokenization
        tokenizer_save_path: Path to save/load tokenizer
        tokenized_dataset_save_path: Path to save/load tokenized dataset
        num_processes_for_map: Number of parallel processes for tokenization

    Returns:
        Tuple of (raw_dataset, tokenized_dataset, tokenizer)
    """

    def tokenize_function_for_map(examples, tokenizer_path, model_name, max_length):
        """
        Tokenization function for dataset.map() with multiprocessing support.
        Tokenizer must be loaded inside this function for num_proc > 1.
        """
        local_tokenizer = get_tokenizer(model_name=model_name, save_path=tokenizer_path)
        return local_tokenizer(
            examples['sentence'],
            truncation=True,
            padding='max_length',
            max_length=max_length
        )

    logger.info("Loading SST-2 dataset from GLUE benchmark...")
    sst2_dataset = load_dataset("glue", "sst2")
    logger.info(f"Dataset loaded: {len(sst2_dataset['train'])} train, "
                f"{len(sst2_dataset['validation'])} validation, "
                f"{len(sst2_dataset['test'])} test samples")
    
    # Load tokenizer
    parent_tokenizer = get_tokenizer(model_name=model_name, save_path=tokenizer_save_path)
    tokenized_dataset = None
    
    # Check if tokenized dataset already exists
    if os.path.isdir(tokenized_dataset_save_path):
        logger.info(f"Loading pre-tokenized dataset from: {tokenized_dataset_save_path}")
        try:
            tokenized_dataset = load_from_disk(tokenized_dataset_save_path)
            logger.info("Pre-tokenized dataset loaded successfully!")
        except Exception as e:
            logger.warning(f"Failed to load pre-tokenized dataset: {e}")
            logger.info("Will re-tokenize the dataset...")
            tokenized_dataset = None
    
    # Tokenize dataset if not loaded from cache
    if tokenized_dataset is None:
        logger.info("Starting tokenization (this may take a few minutes)...")
        logger.info(f"Using {num_processes_for_map} processes for parallel tokenization")
        
        tokenize_with_args = partial(
            tokenize_function_for_map,
            tokenizer_path=tokenizer_save_path,
            model_name=model_name,
            max_length=max_length
        )
        
        try:
            tokenized_dataset = sst2_dataset.map(
                tokenize_with_args,
                batched=True,
                num_proc=num_processes_for_map, 
                remove_columns=["sentence", "idx"],
                desc="Tokenizing dataset"
            )
            
            logger.info(f"Tokenization complete. Saving to {tokenized_dataset_save_path}")
            tokenized_dataset.save_to_disk(tokenized_dataset_save_path)
            logger.info("Tokenized dataset saved successfully!")
            
        except Exception as e:
            logger.error(f"Tokenization failed: {e}")
            raise
    
    # Log example
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug("Example from original train set:")
        logger.debug(sst2_dataset['train'][0])
        logger.debug("Example from tokenized train set:")
        logger.debug(tokenized_dataset['train'][0])
    
    return sst2_dataset, tokenized_dataset, parent_tokenizer
    
def get_subsetted_datasets(
    tokenized_ds: DatasetDict,
    train_subset_size: int,
    eval_subset_ratio: float = 0.1,
    seed: int = 42
) -> Tuple[Dataset, Dataset]:
    """
    Apply subsetting logic to the tokenized training/validation datasets for SST-2.
    
    Useful for quick experimentation or when computational resources are limited.
    
    Args:
        tokenized_ds: The full tokenized dataset (with "train" and "validation" splits)
        train_subset_size: Desired number of samples for training subset 
                          (use -1 or value >= dataset size for full dataset)
        eval_subset_ratio: Ratio of train_subset_size to use for evaluation subset
        seed: Random seed for reproducible subsetting

    Returns:
        Tuple of (train_dataset, eval_dataset)
    """
    train_dataset_for_trainer = tokenized_ds["train"]
    eval_dataset_for_trainer = tokenized_ds["validation"]

    if train_subset_size > 0 and train_subset_size < len(train_dataset_for_trainer):
        logger.info(f"\nUsing a SUBSET for training (Train size: {train_subset_size}).")
    else:
        logger.info("\nUsing FULL train dataset for training.")
        train_subset_size = len(train_dataset_for_trainer)

    # Calculate evaluation subset size
    eval_subset_size = int(train_subset_size * eval_subset_ratio)
    eval_subset_size = min(eval_subset_size, len(eval_dataset_for_trainer))

    # Ensure at least 1 evaluation sample
    if eval_subset_size == 0 and len(tokenized_ds["validation"]) > 0:
        eval_subset_size = 1
        logger.warning("Eval subset size calculated as 0, setting to minimum of 1")

    # Shuffle and select subsets
    train_dataset_for_trainer = train_dataset_for_trainer.shuffle(seed=seed).select(range(train_subset_size))
    eval_dataset_for_trainer = eval_dataset_for_trainer.shuffle(seed=seed).select(range(eval_subset_size))
    
    logger.info(f"Final dataset sizes: Train={len(train_dataset_for_trainer)}, "
                f"Eval={len(eval_dataset_for_trainer)}")
    
    return train_dataset_for_trainer, eval_dataset_for_trainer
    