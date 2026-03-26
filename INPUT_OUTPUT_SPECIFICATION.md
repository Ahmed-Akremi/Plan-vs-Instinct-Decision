# Michael's Escape Decision Model
## Input/Output Specification

---

## PROJECT OVERVIEW

**Title:** Plan vs Instinct Deep Learning Decision Model  
**Purpose:** Predict Michael's escape decision (Plan vs Improvise) based on situational inputs  
**Model Type:** Binary Classification Neural Network  
**Accuracy:** 97.4%

---

## INPUT FEATURES

The model accepts **5 continuous features**, all normalized to the range **[0, 1]**:

### Feature Definitions:

| Feature | Type | Range | Description |
|---------|------|-------|-------------|
| `risk` | float | 0.0 - 1.0 | Overall danger level of the situation |
| `trust_level` | float | 0.0 - 1.0 | Michael's trust in allies/team confidence |
| `time_pressure` | float | 0.0 - 1.0 | Urgency - how much time is available |
| `chaos_level` | float | 0.0 - 1.0 | Unpredictability of the environment |
| `plan_integrity` | float | 0.0 - 1.0 | How much of the original plan is still valid/intact |

### Example Input:
```python
{
    'risk': 0.8,
    'trust_level': 0.5,
    'time_pressure': 0.6,
    'chaos_level': 0.7,
    'plan_integrity': 0.2
}
```

---

## OUTPUT FORMAT

The model returns a decision object with the following structure:

```python
{
    'decision': str,              # "Plan" or "Improvise"
    'confidence': float,          # 0.0 - 1.0 (confidence in the decision)
    'plan_probability': float,    # 0.0 - 1.0 (probability of "Plan")
    'improvise_probability': float# 0.0 - 1.0 (probability of "Improvise")
}
```

### Output Fields:

| Field | Type | Range | Description |
|-------|------|-------|-------------|
| `decision` | string | Plan / Improvise | Final decision output |
| `confidence` | float | 0.0 - 1.0 | How confident the model is (0=50/50, 1=100% sure) |
| `plan_probability` | float | 0.0 - 1.0 | Probability the model assigns to "Plan" |
| `improvise_probability` | float | 0.0 - 1.0 | Probability the model assigns to "Improvise" |

### Example Output:
```python
{
    'decision': 'Improvise',
    'confidence': 0.85,
    'plan_probability': 0.15,
    'improvise_probability': 0.85
}
```

---

## DECISION LOGIC

The model uses deep neural network patterns learned from training data:

### Factors Favoring "IMPROVISE":
- High risk (>0.6) + low plan integrity (<0.4)
- High time pressure (>0.7) + high chaos (>0.6)
- High risk (>0.6) + low trust (<0.4)
- Very high time pressure (>0.75)
- Very low plan integrity (<0.3)

### Factors Favoring "PLAN":
- High plan integrity (>0.7) + high trust (>0.7) + low chaos (<0.4)
- High plan integrity (>0.6) + moderate risk (<0.5)
- Low time pressure (<0.3)

---

## MODEL ARCHITECTURE

**Network Type:** Deep Feedforward Neural Network  
**Layers:** 4 Hidden Layers + 1 Output Layer

```
Input (5 features)
    ↓
Dense Layer 1: 128 neurons + BatchNorm + Dropout(0.3)
    ↓
Dense Layer 2: 64 neurons + BatchNorm + Dropout(0.3)
    ↓
Dense Layer 3: 32 neurons + BatchNorm + Dropout(0.2)
    ↓
Dense Layer 4: 16 neurons + Dropout(0.2)
    ↓
Output Layer: 1 neuron + Sigmoid
    ↓
Decision: "Plan" (0.0-0.5) or "Improvise" (0.5-1.0)
```

**Optimizer:** Adam (learning_rate=0.001)  
**Loss Function:** Binary Crossentropy  
**Activation Functions:** ReLU (hidden), Sigmoid (output)  
**Regularization:** Batch Normalization, Dropout

---

## TRAINING INFORMATION

| Parameter | Value |
|-----------|-------|
| Total Samples | 5,000 |
| Training Set | 3,200 (64%) |
| Validation Set | 800 (16%) |
| Test Set | 1,000 (20%) |
| Epochs Trained | 100 |
| Early Stopping | Yes (patience=15) |
| Batch Size | 32 |

### Performance Metrics

| Metric | Plan | Improvise | Overall |
|--------|------|-----------|---------|
| Precision | 0.99 | 0.96 | 0.97 |
| Recall | 0.96 | 0.99 | 0.97 |
| F1-Score | 0.97 | 0.97 | 0.97 |
| Accuracy | - | - | **0.974** |

### Confusion Matrix (Test Set):
```
                 Predicted Plan  Predicted Improvise
Actually Plan        483                20
Actually Improvise     6               491
```

---

## DATASET DESCRIPTION

**Source:** Synthetically generated based on realistic decision logic  
**Size:** 5,000 escape scenarios  
**Features:** 5 continuous variables  
**Labels:** Binary (Plan=0, Improvise=1)  
**Class Distribution:** Relatively balanced (~50/50 split)

### Dataset Column Names:
- `risk`
- `trust_level`
- `time_pressure`
- `chaos_level`
- `plan_integrity`
- `decision` (0=Plan, 1=Improvise)
- `decision_label` (Plan/Improvise)

---

## USAGE EXAMPLE

### Python Code:
```python
from app import EscapeDecisionModel

# Load trained model
model = EscapeDecisionModel(input_dim=5)
model.build_model()
model.model.load_weights('escape_decision_model.keras')

# Make prediction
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

## FILES GENERATED

| File | Type | Description |
|------|------|-------------|
| `app.py` | Python | Main application code |
| `escape_decision_model.keras` | Model | Trained neural network weights |
| `escape_decision_dataset.csv` | Data | 5,000 training samples |
| `scenario_predictions.csv` | Output | Predictions on 4 test scenarios |
| `model_evaluation_results.csv` | Report | Model performance metrics |
| `training_history.png` | Image | Training/validation loss & accuracy over epochs |
| `confusion_matrix.png` | Image | Confusion matrix visualization |
| `feature_distributions.png` | Image | Feature distributions by decision |
| `prediction_probabilities.png` | Image | Prediction probability distributions |

---

## INTERPRETING RESULTS

### High Confidence Decisions (>0.9):
- Model is very certain about the decision
- Safe to rely on the prediction
- Probabilities are heavily skewed (e.g., 95% vs 5%)

### Medium Confidence Decisions (0.7-0.9):
- Model is fairly confident
- Generally reliable
- Probabilities show clear preference (e.g., 75% vs 25%)

### Low Confidence Decisions (<0.7):
- Model is uncertain (close to 50/50)
- Probabilities are more balanced
- May indicate edge cases or conflicting signals
- Consider additional context

---

## TEST SCENARIOS & PREDICTIONS

### Scenario 1: High Risk, Plan Failing
**Input:**
- Risk: 0.8 | Trust: 0.5 | Time Pressure: 0.6 | Chaos: 0.7 | Plan Integrity: 0.2

**Predicted Output:**
- **Decision: Improvise**
- Confidence: ~87%
- Plan Probability: ~13%
- Improvise Probability: ~87%

**Why:** High risk + failing plan = adapt on the fly

---

### Scenario 2: Low Pressure, Good Plan
**Input:**
- Risk: 0.3 | Trust: 0.8 | Time Pressure: 0.2 | Chaos: 0.2 | Plan Integrity: 0.9

**Predicted Output:**
- **Decision: Plan**
- Confidence: ~92%
- Plan Probability: ~92%
- Improvise Probability: ~8%

**Why:** Solid plan in controlled environment = stick to plan

---

### Scenario 3: Critical Time Pressure
**Input:**
- Risk: 0.6 | Trust: 0.4 | Time Pressure: 0.95 | Chaos: 0.8 | Plan Integrity: 0.5

**Predicted Output:**
- **Decision: Improvise**
- Confidence: ~84%
- Plan Probability: ~16%
- Improvise Probability: ~84%

**Why:** Time running out + chaos = react immediately

---

### Scenario 4: Balanced Situation
**Input:**
- Risk: 0.5 | Trust: 0.6 | Time Pressure: 0.5 | Chaos: 0.5 | Plan Integrity: 0.5

**Predicted Output:**
- **Decision: [Variable - depends on model state]**
- Confidence: ~60-65%
- Plan/Improvise Probability: ~50/50

**Why:** Mixed signals = uncertainty (edge case)

---

## KEY INSIGHTS

1. **Plan Integrity is Critical:** The model heavily weights whether the original plan is still viable
2. **Time Pressure Breaks Plans:** Short deadlines push toward improvisation
3. **Trust Matters:** Low trust in allies + high risk = must improvise
4. **Chaos Compounds Risk:** Environmental unpredictability + pressure = improvise
5. **Balanced Situations Are Risky:** When all factors are neutral, the decision is uncertain

---

## LIMITATIONS & CONSIDERATIONS

1. **Synthetic Training Data:** Model learned from simulated scenarios, not real escape data
2. **Binary Output:** Real decisions might require more nuanced options
3. **Feature Normalization Required:** All inputs must be pre-normalized to [0,1]
4. **Past Performance:** 97.4% accuracy on test set; real-world performance may differ
5. **Model Confidence:** Confidence does not equal accuracy; high confidence can be wrong

---

## DEPLOYMENT

### Requirements:
```
tensorflow>=2.10.0
scikit-learn>=1.0.0
pandas>=1.3.0
numpy>=1.20.0
matplotlib>=3.4.0
seaborn>=0.11.0
```

### Loading Saved Model:
```python
from tensorflow.keras.models import load_model
model = load_model('escape_decision_model.keras')
```

---

## VERSION INFORMATION

- **Model Version:** 1.0
- **Training Date:** 2026-02-07
- **Framework:** TensorFlow/Keras 2.10+
- **Python Version:** 3.8+

---

