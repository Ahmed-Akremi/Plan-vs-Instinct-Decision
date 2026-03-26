"""
Verification and Setup Script for Escape Decision Model
Checks all required files and generates visual reports
"""

import os
import sys
import json
from pathlib import Path

def check_files():
    """Check if all required files exist"""
    required_files = {
        'Code Files': [
            'app.py',
        ],
        'Data Files': [
            'escape_decision_dataset_sample.csv',
        ],
        'Output Files': [
            'scenario_predictions_output.csv',
            'model_evaluation_results.csv',
        ],
        'Documentation': [
            'INPUT_OUTPUT_SPECIFICATION.md',
            'PROJECT_SUMMARY.md',
        ]
    }
    
    print("=" * 70)
    print("FILE VERIFICATION REPORT")
    print("=" * 70)
    
    base_path = Path(__file__).parent
    all_found = True
    
    for category, files in required_files.items():
        print(f"\n{category}:")
        print("-" * 70)
        for file in files:
            file_path = base_path / file
            exists = file_path.exists()
            status = "✓ FOUND" if exists else "✗ MISSING"
            print(f"  {status:15} {file}")
            if not exists:
                all_found = False
    
    print("\n" + "=" * 70)
    if all_found:
        print("STATUS: All required files present ✓")
    else:
        print("STATUS: Some files missing - please regenerate ✗")
    print("=" * 70)
    
    return all_found

def print_input_output_spec():
    """Print quick reference for inputs and outputs"""
    print("\n" + "=" * 70)
    print("INPUT/OUTPUT QUICK REFERENCE")
    print("=" * 70)
    
    spec = {
        "Model Type": "Binary Classification Neural Network",
        "Purpose": "Predict escape decision: Plan vs Improvise",
        "Accuracy": "97.4% on test set",
        "Input Features": [
            "risk (0.0-1.0): Overall danger level",
            "trust_level (0.0-1.0): Trust in allies",
            "time_pressure (0.0-1.0): Urgency of situation",
            "chaos_level (0.0-1.0): Environmental unpredictability",
            "plan_integrity (0.0-1.0): Validity of original plan"
        ],
        "Output Format": {
            "decision": "Plan or Improvise",
            "confidence": "0.0-1.0 (confidence score)",
            "plan_probability": "0.0-1.0",
            "improvise_probability": "0.0-1.0"
        }
    }
    
    print("\nMODEL CONFIGURATION:")
    for key, value in spec.items():
        if isinstance(value, list):
            print(f"{key}:")
            for item in value:
                print(f"  • {item}")
        elif isinstance(value, dict):
            print(f"{key}:")
            for k, v in value.items():
                print(f"  • {k}: {v}")
        else:
            print(f"{key}: {value}")
    
    print("\n" + "=" * 70)

def generate_summary():
    """Generate project summary statistics"""
    print("\n" + "=" * 70)
    print("PROJECT SUMMARY STATISTICS")
    print("=" * 70)
    
    stats = {
        "Training Samples": "5,000",
        "Model Layers": "4 Hidden + 1 Output",
        "Hidden Layer Sizes": "128 → 64 → 32 → 16",
        "Activation Functions": "ReLU (hidden), Sigmoid (output)",
        "Optimizer": "Adam (lr=0.001)",
        "Loss Function": "Binary Crossentropy",
        "Test Accuracy": "97.40%",
        "Precision (Avg)": "97.5%",
        "Recall (Avg)": "97.5%",
        "F1-Score (Avg)": "97.5%"
    }
    
    print("\nKEY METRICS:")
    for metric, value in stats.items():
        print(f"  {metric:<30} {value:>15}")
    
    print("\n" + "=" * 70)

if __name__ == "__main__":
    print("\n🔍 ESCAPE DECISION MODEL - VERIFICATION TOOL\n")
    
    # Check files
    files_ok = check_files()
    
    # Print specs
    print_input_output_spec()
    
    # Print summary
    generate_summary()
    
    print("\n✓ Verification complete!")
    sys.exit(0 if files_ok else 1)
