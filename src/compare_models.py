"""
Comprehensive model comparison script.
Compares baseline, dynamic PTQ, static PTQ, and QAT models.
"""
import os
import json
from typing import Dict, List
import torch
from tabulate import tabulate
import matplotlib.pyplot as plt
import pandas as pd
from src.evaluate_models import evaluate_pytorch_model, evaluate_onnx_model
from src.quantization import compare_quantization_methods


class ModelComparator:
    """
    Compare multiple model variants (baseline, quantized, etc.) on key metrics.
    """
    
    def __init__(self, output_dir: str = "./comparison_results"):
        """
        Initialize the model comparator.
        
        Args:
            output_dir: Directory to save comparison results
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.results = []
        
    def add_result(
        self, 
        model_name: str,
        accuracy: float,
        inference_time: float,
        model_size_mb: float,
        quantization_type: str = "None",
        additional_info: Dict = None
    ):
        """
        Add a model evaluation result to the comparison.
        
        Args:
            model_name: Name/identifier for the model
            accuracy: Accuracy score (0-1)
            inference_time: Average inference time per batch (seconds)
            model_size_mb: Model size in MB
            quantization_type: Type of quantization applied
            additional_info: Dictionary with additional metrics
        """
        result = {
            'model_name': model_name,
            'accuracy': accuracy,
            'inference_time_sec': inference_time,
            'model_size_mb': model_size_mb,
            'quantization_type': quantization_type,
        }
        
        if additional_info:
            result.update(additional_info)
            
        self.results.append(result)
        
    def calculate_compression_ratio(self, baseline_size: float) -> List[Dict]:
        """
        Calculate compression ratios relative to baseline.
        
        Args:
            baseline_size: Size of baseline model in MB
            
        Returns:
            Updated results with compression ratios
        """
        for result in self.results:
            if result['model_size_mb'] > 0:
                result['compression_ratio'] = baseline_size / result['model_size_mb']
                result['size_reduction_percent'] = (
                    (baseline_size - result['model_size_mb']) / baseline_size * 100
                )
            else:
                result['compression_ratio'] = 1.0
                result['size_reduction_percent'] = 0.0
                
        return self.results
    
    def calculate_speedup(self, baseline_time: float) -> List[Dict]:
        """
        Calculate speedup ratios relative to baseline.
        
        Args:
            baseline_time: Inference time of baseline model in seconds
            
        Returns:
            Updated results with speedup ratios
        """
        for result in self.results:
            if result['inference_time_sec'] > 0:
                result['speedup'] = baseline_time / result['inference_time_sec']
                result['speedup_percent'] = (
                    (baseline_time - result['inference_time_sec']) / baseline_time * 100
                )
            else:
                result['speedup'] = 1.0
                result['speedup_percent'] = 0.0
                
        return self.results
    
    def print_summary_table(self):
        """
        Print a formatted comparison table.
        """
        if not self.results:
            print("No results to display!")
            return
            
        # Prepare data for tabulation
        headers = [
            "Model",
            "Quantization",
            "Accuracy (%)",
            "Inf. Time (s)",
            "Speedup",
            "Size (MB)",
            "Compression",
            "Size Reduction (%)"
        ]
        
        table_data = []
        for result in self.results:
            row = [
                result['model_name'],
                result['quantization_type'],
                f"{result['accuracy']*100:.2f}",
                f"{result['inference_time_sec']:.4f}",
                f"{result.get('speedup', 1.0):.2f}x",
                f"{result['model_size_mb']:.2f}",
                f"{result.get('compression_ratio', 1.0):.2f}x",
                f"{result.get('size_reduction_percent', 0.0):.1f}%"
            ]
            table_data.append(row)
            
        print("\n" + "="*120)
        print("MODEL COMPARISON SUMMARY")
        print("="*120)
        print(tabulate(table_data, headers=headers, tablefmt="grid"))
        print("="*120 + "\n")
        
    def save_results(self, filename: str = "comparison_results.json"):
        """
        Save comparison results to JSON file.
        
        Args:
            filename: Name of the output file
        """
        output_path = os.path.join(self.output_dir, filename)
        with open(output_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        print(f"Results saved to: {output_path}")
        
    def plot_comparison(self):
        """
        Create visualization plots comparing models.
        """
        if not self.results:
            print("No results to plot!")
            return
            
        df = pd.DataFrame(self.results)
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Model Comparison Analysis', fontsize=16, fontweight='bold')
        
        # Plot 1: Accuracy comparison
        ax1 = axes[0, 0]
        df.plot(x='model_name', y='accuracy', kind='bar', ax=ax1, color='skyblue', legend=False)
        ax1.set_title('Model Accuracy')
        ax1.set_ylabel('Accuracy')
        ax1.set_xlabel('')
        ax1.set_ylim([df['accuracy'].min() - 0.05, 1.0])
        ax1.tick_params(axis='x', rotation=45)
        
        # Plot 2: Inference time comparison
        ax2 = axes[0, 1]
        df.plot(x='model_name', y='inference_time_sec', kind='bar', ax=ax2, color='lightcoral', legend=False)
        ax2.set_title('Inference Time per Batch')
        ax2.set_ylabel('Time (seconds)')
        ax2.set_xlabel('')
        ax2.tick_params(axis='x', rotation=45)
        
        # Plot 3: Model size comparison
        ax3 = axes[1, 0]
        df.plot(x='model_name', y='model_size_mb', kind='bar', ax=ax3, color='lightgreen', legend=False)
        ax3.set_title('Model Size')
        ax3.set_ylabel('Size (MB)')
        ax3.set_xlabel('')
        ax3.tick_params(axis='x', rotation=45)
        
        # Plot 4: Speedup and compression
        ax4 = axes[1, 1]
        if 'speedup' in df.columns and 'compression_ratio' in df.columns:
            x = range(len(df))
            width = 0.35
            ax4.bar([i - width/2 for i in x], df['speedup'], width, label='Speedup', color='gold')
            ax4.bar([i + width/2 for i in x], df['compression_ratio'], width, label='Compression', color='orchid')
            ax4.set_title('Speedup and Compression Ratios')
            ax4.set_ylabel('Ratio (x)')
            ax4.set_xlabel('')
            ax4.set_xticks(x)
            ax4.set_xticklabels(df['model_name'], rotation=45)
            ax4.legend()
            ax4.axhline(y=1.0, color='r', linestyle='--', alpha=0.3)
        
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(self.output_dir, 'comparison_plot.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Comparison plot saved to: {plot_path}")
        plt.show()
        
    def generate_report(self):
        """
        Generate a comprehensive markdown report.
        """
        if not self.results:
            print("No results to report!")
            return
            
        report_path = os.path.join(self.output_dir, 'comparison_report.md')
        
        with open(report_path, 'w') as f:
            f.write("# Model Quantization Comparison Report\n\n")
            
            # Summary table
            f.write("## Summary Table\n\n")
            f.write("| Model | Quantization | Accuracy (%) | Inference Time (s) | Speedup | Size (MB) | Compression | Size Reduction (%) |\n")
            f.write("|-------|--------------|--------------|-------------------|---------|-----------|-------------|-------------------|\n")
            
            for result in self.results:
                f.write(f"| {result['model_name']} | {result['quantization_type']} | "
                       f"{result['accuracy']*100:.2f} | {result['inference_time_sec']:.4f} | "
                       f"{result.get('speedup', 1.0):.2f}x | {result['model_size_mb']:.2f} | "
                       f"{result.get('compression_ratio', 1.0):.2f}x | "
                       f"{result.get('size_reduction_percent', 0.0):.1f}% |\n")
            
            # Key findings
            f.write("\n## Key Findings\n\n")
            
            # Best accuracy
            best_acc = max(self.results, key=lambda x: x['accuracy'])
            f.write(f"- **Best Accuracy**: {best_acc['model_name']} ({best_acc['accuracy']*100:.2f}%)\n")
            
            # Fastest inference
            fastest = min(self.results, key=lambda x: x['inference_time_sec'])
            f.write(f"- **Fastest Inference**: {fastest['model_name']} ({fastest['inference_time_sec']:.4f}s)\n")
            
            # Smallest size
            smallest = min(self.results, key=lambda x: x['model_size_mb'])
            f.write(f"- **Smallest Size**: {smallest['model_name']} ({smallest['model_size_mb']:.2f} MB)\n")
            
            # Best trade-off (accuracy vs size)
            if len(self.results) > 1:
                f.write("\n## Recommendations\n\n")
                f.write("- For maximum accuracy: Use the baseline FP32 model\n")
                f.write("- For deployment on resource-constrained devices: Use quantized models\n")
                f.write("- For best accuracy-efficiency trade-off: Consider QAT or Static PTQ\n")
            
        print(f"Comparison report saved to: {report_path}")


def run_full_comparison(
    baseline_model_path: str,
    tokenizer,
    eval_dataset,
    batch_size: int = 16,
    output_dir: str = "./comparison_results"
):
    """
    Run a comprehensive comparison of all model variants.
    
    Args:
        baseline_model_path: Path to the baseline model
        tokenizer: Tokenizer for the model
        eval_dataset: Evaluation dataset
        batch_size: Batch size for evaluation
        output_dir: Directory to save results
    """
    comparator = ModelComparator(output_dir=output_dir)
    
    print("\n" + "="*80)
    print("COMPREHENSIVE MODEL COMPARISON")
    print("="*80)
    
    # Evaluate baseline
    print("\n1. Evaluating Baseline FP32 Model...")
    baseline_metrics, baseline_time, baseline_size = evaluate_pytorch_model(
        model_path=baseline_model_path,
        eval_dataset=eval_dataset,
        batch_size=batch_size,
        tokenizer=tokenizer
    )
    
    comparator.add_result(
        model_name="Baseline",
        accuracy=baseline_metrics['accuracy'],
        inference_time=baseline_time,
        model_size_mb=baseline_size,
        quantization_type="FP32"
    )
    
    # Calculate ratios
    comparator.calculate_compression_ratio(baseline_size)
    comparator.calculate_speedup(baseline_time)
    
    # Print results
    comparator.print_summary_table()
    
    # Save results
    comparator.save_results()
    
    # Generate visualizations
    try:
        comparator.plot_comparison()
    except Exception as e:
        print(f"Warning: Could not generate plots: {e}")
    
    # Generate report
    comparator.generate_report()
    
    return comparator
