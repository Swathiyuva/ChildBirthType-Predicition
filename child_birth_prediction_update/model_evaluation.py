# model_evaluation.py
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report, 
                             confusion_matrix, roc_auc_score, roc_curve)
from sklearn.preprocessing import label_binarize
from config import MODEL_DIR, REPORTS_DIR, MODEL_FILE, LABEL_ENCODER_FILE, FEATURE_INFO_FILE
import json

def load_model_and_data():
    """Load model, encoder, feature info and test data."""
    model = joblib.load(MODEL_FILE)
    le = joblib.load(LABEL_ENCODER_FILE)
    with open(FEATURE_INFO_FILE, 'r') as f:
        feature_info = json.load(f)
    # For evaluation, you'd also load X_test, y_test from a saved file or recompute.
    # Here we assume you have saved them; if not, you can recompute from raw data.
    # We'll provide a placeholder; you can adjust.
    # For demonstration, we'll skip actual test data.
    return model, le, feature_info

def plot_confusion_matrix(y_true, y_pred, classes, save_path=None):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

def plot_feature_importance(model, feature_names, top_n=20, save_path=None):
    """Plot feature importance."""
    if hasattr(model.named_steps['classifier'], 'feature_importances_'):
        importances = model.named_steps['classifier'].feature_importances_
        # Get feature names after preprocessing
        # For a pipeline with column transformer, you need to extract feature names.
        # Simplified: use all feature names from feature_info.
        # (You may need to get actual transformed names)
        # We'll assume feature_names is list of original names.
        # For demonstration, we'll just show placeholder.
        print("Feature importance not fully implemented; use actual transformed names.")
    else:
        print("Model does not provide feature importances.")

def evaluate_model(model, X_test, y_test, le, output_dir=REPORTS_DIR):
    """Generate all evaluation metrics and plots."""
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)
    classes = le.classes_

    # Accuracy
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}")

    # Classification Report
    report = classification_report(y_test, y_pred, target_names=classes)
    print("\nClassification Report:\n", report)

    # Confusion Matrix
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plot_confusion_matrix(y_test, y_pred, classes, save_path=cm_path)

    # ROC AUC (one-vs-rest)
    y_test_bin = label_binarize(y_test, classes=np.unique(y_test))
    n_classes = len(classes)
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_pred_proba[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    # Plot ROC curves
    plt.figure(figsize=(10,8))
    for i in range(n_classes):
        plt.plot(fpr[i], tpr[i], label=f'{classes[i]} (AUC={roc_auc[i]:.2f})')
    plt.plot([0,1],[0,1],'k--')
    plt.xlim([0,1]); plt.ylim([0,1])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves (One-vs-Rest)')
    plt.legend()
    plt.savefig(os.path.join(output_dir, "roc_curves.png"), dpi=150, bbox_inches='tight')
    plt.show()

    # Save report to text file
    with open(os.path.join(output_dir, "evaluation_report.txt"), 'w') as f:
        f.write(f"Accuracy: {acc:.4f}\n\n")
        f.write(report)

    print(f"Evaluation complete. Results saved to {output_dir}")

if __name__ == "__main__":
    # This would require test data; for demonstration we just load model
    model, le, feature_info = load_model_and_data()
    # Then you'd need to load X_test, y_test; we skip for brevity.
    print("Run with actual test data.")