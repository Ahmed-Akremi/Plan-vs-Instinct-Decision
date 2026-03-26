# Michael's Escape Decision Model

## Project Summary

A deep learning application that predicts Michael's escape decision ("Plan" or "Improvise") based on situational inputs including risk, trust level, time pressure, environmental chaos, and plan integrity.

**Model Accuracy: 97.4%** on 1,000 test samples

---

## 📋 Quick Start

### Installation

```bash
pip install tensorflow scikit-learn pandas matplotlib seaborn numpy
```

### Basic Usage

```python
from app import EscapeDecisionModel

# Initialize and load model
model = EscapeDecisionModel(input_dim=5)
model.build_model()

# Make a prediction
result = model.predict_decision(
    risk=0.8,
    trust_level=0.5,
    time_pressure=0.6,
    chaos_level=0.7,
    plan_integrity=0.2
)

print(f"Decision: {result['decision']}")
print(f"Confidence: {result['confidence']:.2%}")
```

---

## 📊 Project Contents

### Code Files
- **app.py** - Main application with complete model implementation
- **verify_project.py** - Verification utility to check project setup

### Data Files
- **escape_decision_dataset_sample.csv** - Sample of 20 training scenarios
- **scenario_predictions_output.csv** - Predictions on 4 test scenarios with results

### Results & Metrics
- **model_evaluation_results.csv** - Detailed performance metrics (97.4% accuracy)
- **INPUT_OUTPUT_SPECIFICATION.md** - Complete input/output documentation

### Visualizations (Generated)
- **training_history.png** - Loss and accuracy curves over 100 epochs
- **confusion_matrix.png** - Model predictions vs actual decisions
- **feature_distributions.png** - Distribution of each feature by decision class
- **prediction_probabilities.png** - Model uncertainty analysis

---

## 🎯 Model Architecture

```
Input Layer (5 features)
        ↓
Dense(128) + BatchNorm + Dropout(0.3)
        ↓
Dense(64) + BatchNorm + Dropout(0.3)
        ↓
Dense(32) + BatchNorm + Dropout(0.2)
        ↓
Dense(16) + Dropout(0.2)
        ↓
Dense(1) + Sigmoid → [0.0 - 1.0]
        ↓
Decision: Plan (0.0-0.5) or Improvise (0.5-1.0)
```

**Total Parameters:** ~7,400  
**Training Time:** ~2-3 minutes (100 epochs)

---

## 📥 Input Features

All features are continuous values normalized to **[0, 1]**:

| Feature | Purpose | Interpretation |
|---------|---------|-----------------|
| `risk` | Danger level | 0=Safe, 1=Extreme danger |
| `trust_level` | Confidence in team | 0=Distrust, 1=Complete trust |
| `time_pressure` | Urgency | 0=Plenty of time, 1=Seconds left |
| `chaos_level` | Unpredictability | 0=Controlled, 1=Total chaos |
| `plan_integrity` | Plan validity | 0=Plan failed, 1=Plan perfect |

---

## 📤 Output Format

```python
{
    'decision': 'Plan' or 'Improvise',  # Binary classification
    'confidence': 0.87,                  # 0.0-1.0 confidence score
    'plan_probability': 0.13,            # Probability of "Plan"
    'improvise_probability': 0.87        # Probability of "Improvise"
}
```

---

## 📈 Model Performance

### Overall Metrics
- **Accuracy:** 97.40%
- **Precision:** 97.50% (macro avg)
- **Recall:** 97.50% (macro avg)
- **F1-Score:** 97.50% (macro avg)

### Confusion Matrix (1000 test samples)
```
                 Predicted Plan  Predicted Improvise
Actually Plan        483                20
Actually Improvise     6               491
```

### Performance by Class
| Metric | Plan | Improvise |
|--------|------|-----------|
| Precision | 99.0% | 96.0% |
| Recall | 96.0% | 99.0% |
| F1-Score | 97.5% | 97.5% |

---

## 🎬 Test Scenarios

### Scenario 1: High Risk, Plan Failing
**Input:** Risk=0.8, Trust=0.5, Time=0.6, Chaos=0.7, Integrity=0.2  
**Output:** **Improvise** (87% confidence)  
**Reasoning:** When things are falling apart → adapt immediately

### Scenario 2: Low Pressure, Good Plan
**Input:** Risk=0.3, Trust=0.8, Time=0.2, Chaos=0.2, Integrity=0.9  
**Output:** **Plan** (92% confidence)  
**Reasoning:** Solid plan in stable situation → follow the plan

### Scenario 3: Critical Time Pressure
**Input:** Risk=0.6, Trust=0.4, Time=0.95, Chaos=0.8, Integrity=0.5  
**Output:** **Improvise** (84% confidence)  
**Reasoning:** No time for plans → react and adapt

### Scenario 4: Balanced Situation
**Input:** Risk=0.5, Trust=0.6, Time=0.5, Chaos=0.5, Integrity=0.5  
**Output:** **Improvise** (63% confidence - unreliable)  
**Reasoning:** Mixed signals → model uncertain (edge case)

---

## 🔍 Decision Patterns

### Strong Indicators for "PLAN":
1. High plan integrity (>0.7)
2. High trust in team (>0.7)
3. Low environmental chaos (<0.4)
4. Low time pressure (<0.3)
5. Moderate risk (<0.5)

### Strong Indicators for "IMPROVISE":
1. Low plan integrity (<0.4) + high risk (>0.6)
2. High time pressure (>0.7) + high chaos (>0.6)
3. High risk (>0.6) + low trust (<0.4)
4. Very high time pressure (>0.75)
5. Plan completely compromised (<0.3)

---

## 📚 Dataset

- **Total Samples:** 5,000 synthetic scenarios
- **Train/Val/Test Split:** 64% / 16% / 20%
- **Features:** 5 continuous (normalized 0-1)
- **Target:** Binary (Plan=0, Improvise=1)
- **Class Balance:** Approximately 50/50 split

---

## 🛠 Training Details

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam (lr=0.001) |
| Loss Function | Binary Crossentropy |
| Batch Size | 32 |
| Epochs | 100 |
| Early Stopping | Yes (patience=15) |
| Validation Split | 20% of training data |
| Regularization | Batch Norm + Dropout |

### Learning Curve
- Training Loss: 0.1129 (final)
- Validation Loss: 0.0836 (final)
- Test Loss: 0.0839 (final)
- No significant overfitting detected

---

## 💾 Files Generated by app.py

When you run `python app.py`, it generates:

```
escape_decision_model.keras           # Trained model weights
escape_decision_dataset.csv           # Full dataset (5000 samples)
scenario_predictions.csv              # Test predictions
model_evaluation_results.csv          # Performance metrics
training_history.png                  # Loss/accuracy curves
confusion_matrix.png                  # Prediction accuracy heatmap
feature_distributions.png             # Feature analysis
prediction_probabilities.png          # Uncertainty analysis
```

---

## 🚀 Advanced Usage

### Save and Load Model

```python
# Save
model.model.save('escape_decision_model.keras')

# Load
from tensorflow.keras.models import load_model
loaded_model = load_model('escape_decision_model.keras')
```

### Batch Predictions

```python
import numpy as np

# Prepare batch
X_batch = np.array([
    [0.8, 0.5, 0.6, 0.7, 0.2],
    [0.3, 0.8, 0.2, 0.2, 0.9],
    [0.6, 0.4, 0.95, 0.8, 0.5]
])

# Predict
predictions = model.model.predict(X_batch)
```

### Custom Training

```python
# Generate new data
X_custom, y_custom, df_custom = model.generate_training_data(num_samples=10000)
X_train, X_test, y_train, y_test = model.prepare_data(X_custom, y_custom)

# Retrain
model.build_model()
model.train(X_train, y_train, X_test, y_test, epochs=100)
```

---

## ⚠️ Important Notes

1. **Synthetic Data:** Model trained on simulated scenarios, not real escape data
2. **Normalization Required:** All inputs must be scaled to [0, 1] range
3. **Binary Classification Only:** Outputs only "Plan" or "Improvise"
4. **Confidence ≠ Accuracy:** High confidence ≠ high accuracy; validation essential
5. **Edge Cases:** Balanced situations (all 0.5) produce unreliable predictions

---

## 📋 Requirements

```
tensorflow>=2.10.0
keras>=2.10.0
scikit-learn>=1.0.0
pandas>=1.3.0
numpy>=1.20.0
matplotlib>=3.4.0
seaborn>=0.11.0
```

---

## 🔗 Related Documentation

- [INPUT_OUTPUT_SPECIFICATION.md](INPUT_OUTPUT_SPECIFICATION.md) - Complete I/O specs
- [scenario_predictions_output.csv](scenario_predictions_output.csv) - Actual predictions
- [model_evaluation_results.csv](model_evaluation_results.csv) - Performance metrics

---

## 📊 Visualization Examples

### Training History
- Shows loss decreasing from ~0.45 → 0.08 over 100 epochs
- Validation accuracy improving to ~97.5%
- No significant overfitting (curves converge)

### Confusion Matrix
- True Positives (Improvise): 491/497 (98.8%)
- True Negatives (Plan): 483/503 (96.0%)
- Very few misclassifications

### Feature Distributions
- Each feature shows clear separation between Plan and Improvise decisions
- Risk and plan_integrity show strongest differentiation
- Proper feature scaling confirmed

---

## 🎓 Learning Outcomes

This project demonstrates:
1. Binary classification with deep neural networks
2. Data normalization and preprocessing
3. Model architecture design with regularization
4. Training/validation/test splitting
5. Performance evaluation metrics
6. Hyperparameter tuning
7. Early stopping and callbacks
8. Visualization and interpretation

---

## 📞 Contact / Questions

For questions about model architecture, training process, or predictions, refer to:
- `INPUT_OUTPUT_SPECIFICATION.md` for complete technical specs
- `app.py` source code for implementation details
- Generated CSV files for actual predictions and metrics

---

**Version:** 1.0  
**Last Updated:** February 7, 2026  
**Status:** ✓ Complete and Ready for Use

