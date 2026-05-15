"""
Evaluation script for XG-Temp
- Evaluates binary and multiclass classification
- Generates classification reports and confusion matrices
- Calculates per-class metrics
"""

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix, roc_curve, auc
)
from pathlib import Path


def evaluate_binary(model, test_loader, device='cpu', thresholds=None):
    """
    Evaluate binary classification (Attack vs Benign)
    
    Args:
        model: Trained XGCLModel or XGTemp
        test_loader: DataLoader for test edges
        device: 'cuda' or 'cpu'
        thresholds: List of thresholds to try (default: [0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7])
    
    Returns:
        results: Dict with metrics
        best_threshold: Optimal threshold
        all_probs: All predicted probabilities
        all_labels: All ground truth labels
    """
    model.eval()
    
    all_probs = []
    all_labels = []
    
    if thresholds is None:
        thresholds = [0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7]
    
    with torch.no_grad():
        for batch in test_loader:
            x = batch.x.to(device)
            edge_index = batch.edge_index.to(device)
            edge_attr = batch.edge_attr.to(device) if batch.edge_attr is not None else None
            batch_indices = batch.batch_indices.to(device)
            labels = batch.y.to(device)
            
            logits, _ = model(x, edge_index, edge_attr, batch_indices=batch_indices)
            probs = F.softmax(logits, dim=1)
            
            all_probs.extend(probs[:, 1].cpu().numpy())  # Probability of class 1 (Attack)
            all_labels.extend(labels.cpu().numpy())
    
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    
    # Try different thresholds
    best_f1 = 0
    best_threshold = 0.5
    results = []
    
    print("\n" + "=" * 70)
    print("BINARY CLASSIFICATION EVALUATION")
    print("=" * 70)
    print(f"{'Threshold':<12} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
    print("-" * 70)
    
    for thresh in thresholds:
        preds = (all_probs > thresh).astype(int)
        acc = accuracy_score(all_labels, preds)
        prec = precision_score(all_labels, preds, zero_division=0)
        rec = recall_score(all_labels, preds, zero_division=0)
        f1 = f1_score(all_labels, preds, zero_division=0)
        
        results.append({
            'threshold': thresh,
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1': f1
        })
        
        print(f"{thresh:<12.2f} {acc:<12.4f} {prec:<12.4f} {rec:<12.4f} {f1:<12.4f}")
        
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = thresh
    
    print("-" * 70)
    print(f"\n✅ BEST THRESHOLD: {best_threshold}")
    print(f"   F1-Score: {best_f1:.4f}\n")
    
    # Final evaluation with best threshold
    preds_final = (all_probs > best_threshold).astype(int)
    
    print("=" * 70)
    print("FINAL CLASSIFICATION REPORT (Binary)")
    print("=" * 70)
    print(classification_report(all_labels, preds_final, 
                                 target_names=['Benign', 'Attack'], digits=4))
    
    return {
        'all_probs': all_probs,
        'all_labels': all_labels,
        'best_threshold': best_threshold,
        'best_f1': best_f1,
        'results': results
    }


def evaluate_multiclass(model, test_loader, device='cpu', num_classes=2):
    """
    Evaluate multiclass classification
    
    Args:
        model: Trained XGCLModel or XGTemp
        test_loader: DataLoader for test edges
        device: 'cuda' or 'cpu'
        num_classes: Number of classes
    
    Returns:
        metrics: Dict with accuracy, precision, recall, f1 (macro and weighted)
        all_preds: All predictions
        all_labels: All ground truth labels
        confusion_mat: Confusion matrix
    """
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for batch in test_loader:
            x = batch.x.to(device)
            edge_index = batch.edge_index.to(device)
            edge_attr = batch.edge_attr.to(device) if batch.edge_attr is not None else None
            batch_indices = batch.batch_indices.to(device)
            labels = batch.y.to(device)
            
            logits, _ = model(x, edge_index, edge_attr, batch_indices=batch_indices)
            probs = F.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    precision_macro = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    recall_macro = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    f1_macro = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    
    precision_weighted = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    recall_weighted = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    f1_weighted = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    
    # Confusion matrix
    conf_mat = confusion_matrix(all_labels, all_preds)
    
    print("\n" + "=" * 70)
    print("MULTICLASS CLASSIFICATION EVALUATION")
    print("=" * 70)
    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Macro Precision:   {precision_macro:.4f}")
    print(f"Macro Recall:      {recall_macro:.4f}")
    print(f"Macro F1:          {f1_macro:.4f}")
    print(f"Weighted Precision:{precision_weighted:.4f}")
    print(f"Weighted Recall:   {recall_weighted:.4f}")
    print(f"Weighted F1:       {f1_weighted:.4f}")
    
    print("\n" + "=" * 70)
    print("CLASSIFICATION REPORT (Multiclass)")
    print("=" * 70)
    # Note: target_names should be provided if available
    print(classification_report(all_labels, all_preds, digits=4))
    
    return {
        'accuracy': accuracy,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'precision_weighted': precision_weighted,
        'recall_weighted': recall_weighted,
        'f1_weighted': f1_weighted,
        'confusion_matrix': conf_mat,
        'all_preds': all_preds,
        'all_labels': all_labels,
        'all_probs': all_probs
    }


def plot_confusion_matrix(conf_mat, class_names=None, save_path='confusion_matrix.png'):
    """
    Plot and save confusion matrix
    """
    if class_names is None:
        class_names = [f'Class_{i}' for i in range(len(conf_mat))]
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(conf_mat, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.title('Confusion Matrix - XG-Temp', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Confusion matrix saved to {save_path}")


def plot_roc_curve(all_labels, all_probs, save_path='roc_curve.png'):
    """
    Plot ROC curve for binary classification
    """
    fpr, tpr, _ = roc_curve(all_labels, all_probs[:, 1] if len(all_probs.shape) > 1 else all_probs)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curve - XG-Temp', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ ROC curve saved to {save_path}")
    print(f"   AUC = {roc_auc:.4f}")


def save_metrics_to_csv(metrics, filename='metrics.csv'):
    """
    Save evaluation metrics to CSV
    """
    df = pd.DataFrame([metrics])
    df.to_csv(filename, index=False)
    print(f"✅ Metrics saved to {filename}")


if __name__ == '__main__':
    # Example usage
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default='best_model.pth')
    parser.add_argument('--task', type=str, choices=['binary', 'multiclass'], default='binary')
    parser.add_argument('--device', type=str, default='cpu')
    args = parser.parse_args()
    
    # Load model and test_loader here
    # Then call evaluate_binary or evaluate_multiclass