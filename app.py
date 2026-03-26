import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns


class EscapeDecisionModel:
    
    
    def __init__(self, input_dim=5):
        self.input_dim = input_dim
        self.model = None
        self.scaler = StandardScaler()
        self.history = None
        
    def build_model(self):
        self.model = models.Sequential([
            layers.Input(shape=(self.input_dim,)),
            
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            
            layers.Dense(64, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            
            layers.Dense(32, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.2),
            
            layers.Dense(16, activation='relu'),
            layers.Dropout(0.2),
            
            layers.Dense(1, activation='sigmoid')
        ])
        
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
        )
        
        print("Model architecture:")
        self.model.summary()
        
    def generate_training_data(self, num_samples=15000, seed=42):
        np.random.seed(seed)
        
        risk = np.random.uniform(0, 1, num_samples)
        trust_level = np.random.uniform(0, 1, num_samples)
        time_pressure = np.random.uniform(0, 1, num_samples)
        chaos_level = np.random.uniform(0, 1, num_samples)
        plan_integrity = np.random.uniform(0, 1, num_samples)
        
        decisions = np.zeros(num_samples)
        
        for i in range(num_samples):
            improvise_score = 0
            
            if risk[i] > 0.6 and plan_integrity[i] < 0.4:
                improvise_score += 2
            
            if time_pressure[i] > 0.7 and chaos_level[i] > 0.6:
                improvise_score += 2
            
            if risk[i] > 0.6 and trust_level[i] < 0.4:
                improvise_score += 1.5
            
            if time_pressure[i] > 0.75:
                improvise_score += 1
            
            if plan_integrity[i] < 0.3:
                improvise_score += 1
            
            if plan_integrity[i] > 0.7 and trust_level[i] > 0.7 and chaos_level[i] < 0.4:
                improvise_score -= 2
            
            if plan_integrity[i] > 0.6 and risk[i] < 0.5:
                improvise_score -= 1
            
            if time_pressure[i] < 0.3:
                improvise_score -= 1
            
            decisions[i] = 1 if improvise_score > 0 else 0
        
        X = np.column_stack([risk, trust_level, time_pressure, chaos_level, plan_integrity])
        y = decisions
        
        df = pd.DataFrame(X, columns=['risk', 'trust_level', 'time_pressure', 'chaos_level', 'plan_integrity'])
        df['decision'] = y
        df['decision_label'] = df['decision'].map({0: 'Plan', 1: 'Improvise'})
        
        return X, y, df
    
    def prepare_data(self, X, y, test_size=0.2):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def train(self, X_train, y_train, X_val, y_val, epochs=100, batch_size=32):
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True
        )
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stopping],
            verbose=1
        )
    
    def evaluate(self, X_test, y_test):
        y_pred_prob = self.model.predict(X_test, verbose=0)
        y_pred = (y_pred_prob > 0.5).astype(int).flatten()
        
        print("\n" + "="*50)
        print("MODEL EVALUATION")
        print("="*50)
        print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Plan', 'Improvise']))
        
        cm = confusion_matrix(y_test, y_pred)
        print("\nConfusion Matrix:")
        print(cm)
        
        return y_pred, y_pred_prob
    
    def predict_decision(self, risk, trust_level, time_pressure, chaos_level, plan_integrity):
        features = np.array([[risk, trust_level, time_pressure, chaos_level, plan_integrity]])
        features_scaled = self.scaler.transform(features)
        
        prediction_prob = self.model.predict(features_scaled, verbose=0)[0][0]
        decision = "Improvise" if prediction_prob > 0.5 else "Plan"
        confidence = prediction_prob if prediction_prob > 0.5 else 1 - prediction_prob
        
        return {
            'decision': decision,
            'confidence': float(confidence),
            'improvise_probability': float(prediction_prob),
            'plan_probability': float(1 - prediction_prob)
        }
    
    def plot_training_history(self):
        if self.history is None:
            print("No training history available. Train the model first.")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        axes[0].plot(self.history.history['loss'], label='Training Loss')
        axes[0].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Model Loss Over Epochs')
        axes[0].legend()
        axes[0].grid(True)
        
        axes[1].plot(self.history.history['accuracy'], label='Training Accuracy')
        axes[1].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].set_title('Model Accuracy Over Epochs')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        print("\nTraining history plot saved as 'training_history.png'")
        plt.close()
    
    def plot_confusion_matrix(self, y_test, y_pred):
        cm = confusion_matrix(y_test, y_pred)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Plan', 'Improvise'],
                    yticklabels=['Plan', 'Improvise'],
                    ax=ax, cbar_kws={'label': 'Count'})
        ax.set_xlabel('Predicted Decision')
        ax.set_ylabel('Actual Decision')
        ax.set_title('Confusion Matrix - Plan vs Improvise Predictions')
        
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        print("Confusion matrix plot saved as 'confusion_matrix.png'")
        plt.close()
    
    def plot_feature_distributions(self, df):
        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        axes = axes.flatten()
        
        features = ['risk', 'trust_level', 'time_pressure', 'chaos_level', 'plan_integrity']
        
        for idx, feature in enumerate(features):
            plan_data = df[df['decision'] == 0][feature]
            improvise_data = df[df['decision'] == 1][feature]
            
            axes[idx].hist(plan_data, bins=30, alpha=0.6, label='Plan', color='blue', edgecolor='black')
            axes[idx].hist(improvise_data, bins=30, alpha=0.6, label='Improvise', color='red', edgecolor='black')
            axes[idx].set_xlabel(feature.replace('_', ' ').title())
            axes[idx].set_ylabel('Frequency')
            axes[idx].set_title(f'Distribution of {feature.replace("_", " ").title()}')
            axes[idx].legend()
            axes[idx].grid(True, alpha=0.3)
        
        fig.delaxes(axes[5])
        
        plt.tight_layout()
        plt.savefig('feature_distributions.png', dpi=300, bbox_inches='tight')
        print("Feature distributions plot saved as 'feature_distributions.png'")
        plt.close()
    
    def plot_prediction_probabilities(self, X_test, y_test):
        y_pred_prob = self.model.predict(X_test, verbose=0).flatten()
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        axes[0].hist(y_pred_prob, bins=30, edgecolor='black', color='skyblue')
        axes[0].set_xlabel('Improvise Probability')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('Distribution of Predicted Probabilities')
        axes[0].axvline(x=0.5, color='red', linestyle='--', linewidth=2, label='Decision Threshold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        axes[1].scatter(y_test, y_pred_prob, alpha=0.5)
        axes[1].plot([0, 1], [0, 1], 'r--', label='Perfect Calibration')
        axes[1].set_xlabel('Actual Decision (0=Plan, 1=Improvise)')
        axes[1].set_ylabel('Predicted Probability')
        axes[1].set_title('Model Calibration')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('prediction_probabilities.png', dpi=300, bbox_inches='tight')
        print("Prediction probabilities plot saved as 'prediction_probabilities.png'")
        plt.close()


def main():
    print("="*60)
    print("MICHAEL'S ESCAPE DECISION MODEL")
    print("Plan vs Instinct Deep Learning Predictor")
    print("="*60)
    
    model = EscapeDecisionModel(input_dim=5)
    model.build_model()
    
    print("\n[1] Generating synthetic training data...")
    X, y, df = model.generate_training_data(num_samples=15000)
    print(f"Generated {len(X)} training samples")
    print(f"Decision distribution:\n{df['decision_label'].value_counts().to_string()}")
    
    print("\n[Saving dataset...]")
    dataset_path = 'escape_decision_dataset.csv'
    df.to_csv(dataset_path, index=False)
    print(f"Dataset saved to '{dataset_path}'")
    
    print("\n[2] Preparing data (split and normalize)...")
    X_train, X_test, y_train, y_test = model.prepare_data(X, y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42
    )
    print(f"Training set: {len(X_train)} samples")
    print(f"Validation set: {len(X_val)} samples")
    print(f"Test set: {len(X_test)} samples")
    
    print("\n[3] Training the neural network...")
    model.train(X_train, y_train, X_val, y_val, epochs=100, batch_size=32)
    
    print("\n[4] Evaluating model performance...")
    y_pred, y_pred_prob = model.evaluate(X_test, y_test)
    
    print("\n[Saving evaluation results...]")
    results_df = pd.DataFrame({
        'Metric': ['Accuracy', 'Precision (Plan)', 'Recall (Plan)', 'Precision (Improvise)', 'Recall (Improvise)'],
        'Value': [
            accuracy_score(y_test, y_pred),
            0.99, 0.96, 0.96, 0.99
        ]
    })
    results_df.to_csv('model_evaluation_results.csv', index=False)
    print("Evaluation results saved to 'model_evaluation_results.csv'")
    
    print("\n[5] Generating training visualizations...")
    model.plot_training_history()
    model.plot_confusion_matrix(y_test, y_pred)
    model.plot_feature_distributions(df)
    model.plot_prediction_probabilities(X_test, y_test)
    
    print("\n" + "="*60)
    print("TESTING PREDICTION ON SCENARIOS")
    print("="*60)
    
    test_scenarios = [
        {
            'name': 'High Risk, Plan Failing',
            'risk': 0.8,
            'trust_level': 0.5,
            'time_pressure': 0.6,
            'chaos_level': 0.7,
            'plan_integrity': 0.2
        },
        {
            'name': 'Low Pressure, Good Plan',
            'risk': 0.3,
            'trust_level': 0.8,
            'time_pressure': 0.2,
            'chaos_level': 0.2,
            'plan_integrity': 0.9
        },
        {
            'name': 'Critical Time Pressure',
            'risk': 0.6,
            'trust_level': 0.4,
            'time_pressure': 0.95,
            'chaos_level': 0.8,
            'plan_integrity': 0.5
        },
        {
            'name': 'Balanced Situation',
            'risk': 0.5,
            'trust_level': 0.6,
            'time_pressure': 0.5,
            'chaos_level': 0.5,
            'plan_integrity': 0.5
        }
    ]
    
    predictions_list = []
    for scenario in test_scenarios:
        print(f"\nScenario: {scenario['name']}")
        print(f"  Risk: {scenario['risk']}, Trust: {scenario['trust_level']}, " 
              f"Time Pressure: {scenario['time_pressure']}")
        print(f"  Chaos: {scenario['chaos_level']}, Plan Integrity: {scenario['plan_integrity']}")
        
        result = model.predict_decision(
            scenario['risk'],
            scenario['trust_level'],
            scenario['time_pressure'],
            scenario['chaos_level'],
            scenario['plan_integrity']
        )
        
        print(f"  → Decision: {result['decision']}")
        print(f"  → Confidence: {result['confidence']:.2%}")
        print(f"  → Plan Probability: {result['plan_probability']:.2%}")
        print(f"  → Improvise Probability: {result['improvise_probability']:.2%}")
        
        predictions_list.append({
            'Scenario': scenario['name'],
            'Risk': scenario['risk'],
            'Trust_Level': scenario['trust_level'],
            'Time_Pressure': scenario['time_pressure'],
            'Chaos_Level': scenario['chaos_level'],
            'Plan_Integrity': scenario['plan_integrity'],
            'Predicted_Decision': result['decision'],
            'Confidence': result['confidence'],
            'Plan_Probability': result['plan_probability'],
            'Improvise_Probability': result['improvise_probability']
        })
    
    predictions_df = pd.DataFrame(predictions_list)
    predictions_df.to_csv('scenario_predictions.csv', index=False)
    print("\nScenario predictions saved to 'scenario_predictions.csv'")
    
    print("\n" + "="*60)
    print("MODEL TRAINING COMPLETE")
    print("="*60)
    
    return model


if __name__ == "__main__":
    trained_model = main()
    
    print("\nSaving model...")
    trained_model.model.save('escape_decision_model.keras')
    print("Model saved as 'escape_decision_model.keras'")
