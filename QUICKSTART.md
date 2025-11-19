# Quick Start Guide

This guide will help you get started with the improved QAT_ONNX project.

## Prerequisites

- Python 3.11.9
- CUDA-capable GPU (optional, but recommended)
- At least 8GB RAM
- ~5GB disk space for models and datasets

## Installation

1. **Clone and navigate to the project:**
   ```powershell
   cd e:\Documentos_HD\Estudo\ModelCompression\QAT_ONNX
   ```

2. **Activate your virtual environment:**
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```

3. **Install updated dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

## Project Structure

```
QAT_ONNX/
├── src/
│   ├── data_preparation.py      # Data loading and preprocessing
│   ├── train_baseline.py        # Baseline model training
│   ├── train_qat.py            # QAT training (improved)
│   ├── quantization.py         # 🆕 Quantization utilities (PTQ, QAT)
│   ├── compare_models.py       # 🆕 Model comparison framework
│   ├── evaluate_models.py      # Model evaluation
│   └── utils.py                # Utilities (improved)
├── config.py                    # Configuration (improved)
├── main.py                      # Main pipeline script
├── app.py                       # FastAPI inference server
├── quantization_comprehensive.ipynb  # 🆕 Educational notebook
├── IMPROVEMENTS.md              # 🆕 Detailed improvement docs
└── README.md                    # Updated project README
```

🆕 = New or significantly improved files

## Quick Experiments

### Option 1: Use the Comprehensive Notebook (Recommended for Learning)

The easiest way to understand and experiment with different quantization methods:

1. **Open Jupyter:**
   ```powershell
   jupyter notebook quantization_comprehensive.ipynb
   ```

2. **Run cells sequentially** to:
   - Load your fine-tuned model
   - Apply Dynamic Quantization (PTQ)
   - Apply Static Quantization (PTQ) with calibration
   - Export to ONNX
   - Compare all methods side-by-side

### Option 2: Run Individual Scripts

#### Step 1: Train Baseline Model (if not done)
```powershell
python -c "from src.train_baseline import train_baseline_model; from src.data_preparation import load_and_preprocess_data, get_subsetted_datasets; from config import *; sst2, tok_ds, tokenizer = load_and_preprocess_data(MODEL_NAME, MAX_SEQUENCE_LENGTH, TOKENIZER_SAVE_PATH, TOKENIZED_DATASET_SAVE_PATH, NUM_PROCESSES_FOR_MAP); train_ds, val_ds = get_subsetted_datasets(tok_ds, SUBSET_SIZE); train_baseline_model(MODEL_NAME, BASELINE_OUTPUT_DIR, NUM_TRAIN_EPOCHS, PER_DEVICE_TRAIN_BATCH_SIZE, PER_DEVICE_EVAL_BATCH_SIZE, LEARNING_RATE, WEIGHT_DECAY, train_ds, val_ds, FINE_TUNED_MODEL_SAVE_PATH, tokenizer)"
```

#### Step 2: Apply Quantization Methods

**Dynamic Quantization (Fastest to apply):**
```python
from transformers import AutoModelForSequenceClassification
from src.quantization import apply_dynamic_quantization
import torch

model = AutoModelForSequenceClassification.from_pretrained("./fine_tuned_baseline_model")
quantized = apply_dynamic_quantization(model)
torch.save(quantized.state_dict(), "./dynamic_quantized/pytorch_model.bin")
```

**Static Quantization (Better performance):**
```python
from src.quantization import apply_static_quantization
from torch.utils.data import DataLoader
from transformers import DataCollatorWithPadding
from src.data_preparation import load_and_preprocess_data

# Load data
_, tokenized_ds, tokenizer = load_and_preprocess_data(...)
calibration_ds = tokenized_ds["train"].select(range(100))

# Prepare calibration loader
collator = DataCollatorWithPadding(tokenizer=tokenizer)
calib_loader = DataLoader(calibration_ds, batch_size=16, collate_fn=collator)

# Apply static quantization
model = AutoModelForSequenceClassification.from_pretrained("./fine_tuned_baseline_model")
static_quantized = apply_static_quantization(model, calib_loader)
```

**Quantization-Aware Training (Best accuracy):**
```python
from src.train_qat import train_qat_pytorch

train_qat_pytorch(
    baseline_model_path="./fine_tuned_baseline_model",
    output_dir="./results_qat",
    num_train_epochs_qat=3,
    learning_rate_qat=5e-6,
    train_ds=train_dataset,
    eval_ds=val_dataset,
    tokenizer=tokenizer,
    save_path="./qat_model"
)
```

### Option 3: Compare All Models

```python
from src.compare_models import ModelComparator
from src.evaluate_models import evaluate_pytorch_model

# Create comparator
comparator = ModelComparator(output_dir="./comparison_results")

# Evaluate baseline
baseline_metrics, baseline_time, baseline_size = evaluate_pytorch_model(
    model_path="./fine_tuned_baseline_model",
    eval_dataset=eval_dataset,
    batch_size=16,
    tokenizer=tokenizer
)

comparator.add_result(
    model_name="Baseline FP32",
    accuracy=baseline_metrics['accuracy'],
    inference_time=baseline_time,
    model_size_mb=baseline_size,
    quantization_type="FP32"
)

# Add more models...
# comparator.add_result(...)

# Generate comparison
comparator.calculate_compression_ratio(baseline_size)
comparator.calculate_speedup(baseline_time)
comparator.print_summary_table()
comparator.plot_comparison()
comparator.generate_report()
```

## Understanding the Output

### Comparison Table
```
┌──────────────────┬──────────────┬──────────────┬─────────────┬─────────┬───────────┬─────────────┐
│ Model            │ Accuracy (%) │ Inf. Time    │ Speedup     │ Size    │ Compression │ Reduction   │
├──────────────────┼──────────────┼──────────────┼─────────────┼─────────┼─────────────┼─────────────┤
│ Baseline FP32    │ 92.43        │ 0.0234s      │ 1.00x       │ 267 MB  │ 1.00x       │ 0.0%        │
│ Dynamic INT8     │ 92.20        │ 0.0189s      │ 1.24x       │ 67 MB   │ 4.00x       │ 75.0%       │
│ Static INT8      │ 92.15        │ 0.0156s      │ 1.50x       │ 67 MB   │ 4.00x       │ 75.0%       │
│ QAT INT8         │ 92.38        │ 0.0158s      │ 1.48x       │ 67 MB   │ 4.00x       │ 75.0%       │
└──────────────────┴──────────────┴──────────────┴─────────────┴─────────┴─────────────┴─────────────┘
```

### What to Look For:

1. **Accuracy**: How much accuracy is lost? (< 1% is excellent)
2. **Speedup**: How much faster is inference? (1.5-2x is typical for INT8)
3. **Compression**: How much smaller is the model? (3-4x for INT8)
4. **Trade-offs**: Best balance of accuracy, speed, and size

## Common Use Cases

### 1. Quick Prototyping
**Goal:** Fast experimentation with minimal setup
```bash
# Use the notebook!
jupyter notebook quantization_comprehensive.ipynb
```

### 2. Production Deployment
**Goal:** Optimize model for inference
```python
# Apply static PTQ + ONNX export
from optimum.exporters.onnx import main_export
from optimum.onnxruntime.configuration import QuantizationConfig

config = QuantizationConfig(
    is_static=True,
    format="QDQ",
    weights_dtype="QInt8",
    activations_dtype="QUInt8"
)

main_export(
    model_name_or_path="./fine_tuned_baseline_model",
    output="./onnx_quantized",
    quantization_config=config
)
```

### 3. Maximum Accuracy
**Goal:** Quantize with minimal accuracy loss
```python
# Use QAT instead of PTQ
from src.train_qat import train_qat_pytorch

train_qat_pytorch(
    baseline_model_path="./fine_tuned_baseline_model",
    num_train_epochs_qat=3,
    learning_rate_qat=5e-6,
    # ... other params
)
```

### 4. Research & Comparison
**Goal:** Compare multiple approaches
```python
# Use ModelComparator to track all experiments
from src.compare_models import ModelComparator

comparator = ModelComparator()
# Add all your model variants
# Generate comprehensive report with plots
comparator.generate_report()
```

## Troubleshooting

### Issue: "CUDA out of memory"
**Solution:** Reduce batch size in `config.py`:
```python
PER_DEVICE_TRAIN_BATCH_SIZE = 8  # Instead of 16
PER_DEVICE_EVAL_BATCH_SIZE = 8
```

### Issue: "Tokenized dataset not found"
**Solution:** The first run will download and tokenize SST-2 dataset. This is normal and cached for future runs.

### Issue: Static quantization accuracy drop
**Solution:** Increase calibration samples:
```python
NUM_CALIBRATION_SAMPLES = 500  # Instead of 100
```

### Issue: Import errors after updates
**Solution:** Reinstall requirements:
```powershell
pip install --upgrade -r requirements.txt
```

## Next Steps

1. ✅ **Read `IMPROVEMENTS.md`** to understand all changes
2. ✅ **Run `quantization_comprehensive.ipynb`** for hands-on learning
3. ✅ **Experiment** with different quantization methods
4. ✅ **Compare** results using `ModelComparator`
5. ✅ **Deploy** your best model with ONNX Runtime

## Key Files to Review

| File | Purpose | When to Use |
|------|---------|-------------|
| `quantization_comprehensive.ipynb` | Learning & experimentation | First time, tutorials |
| `src/quantization.py` | Quantization functions | Custom scripts |
| `src/compare_models.py` | Model comparison | Evaluation, reporting |
| `config.py` | Hyperparameters | Configuration changes |
| `IMPROVEMENTS.md` | Detailed documentation | Understanding changes |

## Quick Reference: Quantization Methods

| Method | Code | Calibration? | Retraining? | Accuracy | Speed | Ease |
|--------|------|--------------|-------------|----------|-------|------|
| **Dynamic PTQ** | `apply_dynamic_quantization(model)` | ❌ | ❌ | Good | Medium | Easy |
| **Static PTQ** | `apply_static_quantization(model, calib_loader)` | ✅ | ❌ | Better | Fast | Medium |
| **QAT** | `train_qat_pytorch(...)` | ❌ | ✅ | Best | Fast | Hard |

## Getting Help

- **Errors?** Check the docstrings: `help(function_name)`
- **Concepts?** Read the notebook explanations
- **Comparisons?** Use `ModelComparator` with `generate_report()`
- **Examples?** All functions have usage examples in docstrings

---

**Ready to start quantizing? Open the notebook!** 🚀

```powershell
jupyter notebook quantization_comprehensive.ipynb
```
