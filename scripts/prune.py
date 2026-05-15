"""
Graph Pruning script for XG-Temp
- Prune edges based on learned XAI masks
- Evaluate performance before and after pruning
- Analyze trade-offs at different thresholds
"""

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
from sklearn.metrics import accuracy_score, f1_score
from torch_geometric.data import Data
from pathlib import Path


def prune_graph_by_mask(model, data, threshold=0.3, device='cpu'):
    """
    Prune graph based on edge mask threshold
    
    Args:
        model: Trained XGCLModel with XAI module
        data: Original PyG Data object
        threshold: Mask threshold (edges with mask < threshold are removed)
        device: Device
    
    Returns:
        pruned_data: New Data object with pruned edges
        keep_ratio: Ratio of edges kept
    """
    model.eval()
    
    # Get edge mask from model
    edge_mask = model.xai.get_edge_mask().detach().cpu().numpy()
    
    # Apply pruning
    keep_indices = edge_mask > threshold
    pruned_edge_index = data.edge_index[:, keep_indices]
    pruned_edge_attr = data.edge_attr[keep_indices] if data.edge_attr is not None else None
    
    keep_ratio = pruned_edge_index.shape[1] / data.edge_index.shape[1]
    
    # Create pruned data object
    pruned_data = Data(
        x=data.x,
        edge_index=pruned_edge_index,
        edge_attr=pruned_edge_attr,
        y=data.y
    ).to(device)
    
    return pruned_data, keep_ratio, edge_mask


def evaluate_pruned_model(model, pruned_data, test_loader, device='cpu'):
    """
    Evaluate model on pruned graph
    
    Args:
        model: Trained model
        pruned_data: Pruned graph data
        test_loader: Test loader (should use pruned edge indices)
        device: Device
    
    Returns:
        metrics: Dict with accuracy, f1, etc.
    """
    model.eval()
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in test_loader:
            # Use pruned edge indices for this batch
            edge_idx = pruned_data.edge_index[:, batch.indices]
            edge_attr = pruned_data.edge_attr[batch.indices] if pruned_data.edge_attr is not None else None
            
            logits, _ = model(
                pruned_data.x.to(device),
                edge_idx.to(device),
                edge_attr.to(device) if edge_attr is not None else None,
                batch_indices=batch.indices.to(device)
            )
            
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch.y.cpu().numpy())
    
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='weighted' if len(np.unique(all_labels)) > 2 else 'binary')
    
    return {'accuracy': accuracy, 'f1': f1, 'predictions': all_preds, 'labels': all_labels}


def measure_inference_latency(model, data, num_runs=50, batch_size=None, device='cpu'):
    """
    Measure inference latency of model on given data
    
    Args:
        model: Trained model
        data: Graph data
        num_runs: Number of runs for averaging
        batch_size: Batch size (if None, use full graph)
        device: Device
    
    Returns:
        avg_latency: Average latency in milliseconds
        std_latency: Standard deviation
    """
    model.eval()
    
    latencies = []
    
    with torch.no_grad():
        for _ in range(num_runs):
            start_time = time.time()
            
            if batch_size is None:
                # Run on full graph
                logits, _ = model(data.x.to(device), data.edge_index.to(device),
                                 data.edge_attr.to(device) if data.edge_attr is not None else None,
                                 batch_indices=None)
            else:
                # Run in batches
                num_edges = data.edge_index.shape[1]
                for i in range(0, num_edges, batch_size):
                    end = min(i + batch_size, num_edges)
                    batch_indices = list(range(i, end))
                    batch_edge_index = data.edge_index[:, batch_indices]
                    batch_edge_attr = data.edge_attr[batch_indices] if data.edge_attr is not None else None
                    
                    logits, _ = model(data.x.to(device), batch_edge_index.to(device),
                                     batch_edge_attr.to(device) if batch_edge_attr is not None else None,
                                     batch_indices=torch.tensor(batch_indices, device=device))
            
            latencies.append((time.time() - start_time) * 1000)  # Convert to ms
    
    avg_latency = np.mean(latencies)
    std_latency = np.std(latencies)
    
    return avg_latency, std_latency


def measure_gpu_memory(model, data, device='cpu'):
    """
    Measure peak GPU memory usage
    """
    if device == 'cpu':
        print("⚠️ GPU memory measurement requires CUDA device")
        return 0
    
    torch.cuda.reset_peak_memory_stats()
    
    with torch.no_grad():
        logits, _ = model(data.x.to(device), data.edge_index.to(device),
                         data.edge_attr.to(device) if data.edge_attr is not None else None,
                         batch_indices=None)
    
    peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 3)  # Convert to GB
    return peak_memory


def analyze_pruning_tradeoff(model, data, test_loader, thresholds=[0.1, 0.2, 0.3, 0.4, 0.5], 
                             device='cpu', batch_size=2000):
    """
    Analyze trade-off between accuracy and efficiency at different thresholds
    
    Args:
        model: Trained model
        data: Original graph data
        test_loader: Test loader
        thresholds: List of pruning thresholds to evaluate
        device: Device
        batch_size: Batch size for latency measurement
    
    Returns:
        results_df: DataFrame with results for each threshold
    """
    results = []
    
    # Evaluate original full graph
    print("\n" + "=" * 70)
    print("PRUNING TRADE-OFF ANALYSIS")
    print("=" * 70)
    print(f"{'Threshold':<12} {'Edges Kept':<15} {'Latency (ms)':<15} {'Memory (GB)':<15} {'F1':<10}")
    print("-" * 70)
    
    # Full graph baseline
    full_latency, full_latency_std = measure_inference_latency(model, data, num_runs=30, 
                                                                 batch_size=batch_size, device=device)
    full_memory = measure_gpu_memory(model, data, device=device)
    
    print(f"{'Full':<12} {data.edge_index.shape[1]:<15} {full_latency:<15.2f} {full_memory:<15.2f} -")
    
    for threshold in thresholds:
        # Prune graph
        pruned_data, keep_ratio, edge_mask = prune_graph_by_mask(model, data, threshold, device)
        
        # Measure latency
        latency, latency_std = measure_inference_latency(model, pruned_data, num_runs=30,
                                                          batch_size=batch_size, device=device)
        
        # Measure memory
        memory = measure_gpu_memory(model, pruned_data, device=device)
        
        # Evaluate on test set
        # Note: Need to recreate test_loader with pruned edge indices
        metrics = evaluate_pruned_model(model, pruned_data, test_loader, device)
        
        results.append({
            'threshold': threshold,
            'edges_kept': pruned_data.edge_index.shape[1],
            'keep_ratio': keep_ratio,
            'reduction': (1 - keep_ratio) * 100,
            'latency_ms': latency,
            'latency_std': latency_std,
            'memory_gb': memory,
            'accuracy': metrics['accuracy'],
            'f1': metrics['f1']
        })
        
        print(f"{threshold:<12.2f} {pruned_data.edge_index.shape[1]:<15} {latency:<15.2f} {memory:<15.2f} {metrics['f1']:<10.4f}")
    
    print("-" * 70)
    
    results_df = pd.DataFrame(results)
    return results_df


def plot_pruning_analysis(results_df, save_dir='.'):
    """
    Plot pruning analysis results
    """
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 1. F1 vs Threshold
    ax = axes[0]
    ax.plot(results_df['threshold'], results_df['f1'] * 100, 'bo-', linewidth=2, markersize=8)
    ax.axhline(y=results_df[results_df['threshold'] == 0.3]['f1'].values[0] * 100 if 0.3 in results_df['threshold'].values else results_df['f1'].iloc[0] * 100,
               color='r', linestyle='--', alpha=0.7, label='θ=0.3')
    ax.set_xlabel('Threshold θ', fontsize=12)
    ax.set_ylabel('F1-Score (%)', fontsize=12)
    ax.set_title('(a) Accuracy vs. Threshold', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # 2. Latency vs Threshold
    ax = axes[1]
    ax.plot(results_df['threshold'], results_df['latency_ms'], 'ro-', linewidth=2, markersize=8)
    ax.axhline(y=results_df[results_df['threshold'] == 0.3]['latency_ms'].values[0] if 0.3 in results_df['threshold'].values else results_df['latency_ms'].iloc[0],
               color='b', linestyle='--', alpha=0.7, label='θ=0.3')
    ax.set_xlabel('Threshold θ', fontsize=12)
    ax.set_ylabel('Latency (ms/batch)', fontsize=12)
    ax.set_title('(b) Latency vs. Threshold', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # 3. Edge Reduction vs Threshold
    ax = axes[2]
    ax.plot(results_df['threshold'], results_df['reduction'], 'go-', linewidth=2, markersize=8)
    ax.axvline(x=0.3, color='r', linestyle='--', alpha=0.7, label='θ=0.3')
    ax.set_xlabel('Threshold θ', fontsize=12)
    ax.set_ylabel('Edge Reduction (%)', fontsize=12)
    ax.set_title('(c) Graph Size Reduction', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    plt.suptitle('Graph Pruning Trade-off Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/pruning_tradeoff.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Pruning analysis plots saved to {save_dir}/pruning_tradeoff.png")
    
    # Additional bar chart
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # F1-Score
    ax = axes[0, 0]
    bars = ax.bar(results_df['threshold'].astype(str), results_df['f1'] * 100, color='steelblue', edgecolor='black')
    ax.set_xlabel('Threshold θ')
    ax.set_ylabel('F1-Score (%)')
    ax.set_title('(a) F1-Score')
    for bar, f1 in zip(bars, results_df['f1'] * 100):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f'{f1:.2f}%', ha='center', va='bottom', fontsize=9)
    
    # Latency
    ax = axes[0, 1]
    bars = ax.bar(results_df['threshold'].astype(str), results_df['latency_ms'], color='coral', edgecolor='black')
    ax.set_xlabel('Threshold θ')
    ax.set_ylabel('Latency (ms/batch)')
    ax.set_title('(b) Inference Latency')
    for bar, lat in zip(bars, results_df['latency_ms']):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2, f'{lat:.1f}ms', ha='center', va='bottom', fontsize=9)
    
    # Edge Reduction
    ax = axes[1, 0]
    bars = ax.bar(results_df['threshold'].astype(str), results_df['reduction'], color='seagreen', edgecolor='black')
    ax.set_xlabel('Threshold θ')
    ax.set_ylabel('Edge Reduction (%)')
    ax.set_title('(c) Graph Size Reduction')
    for bar, red in zip(bars, results_df['reduction']):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f'{red:.1f}%', ha='center', va='bottom', fontsize=9)
    
    # Memory
    ax = axes[1, 1]
    bars = ax.bar(results_df['threshold'].astype(str), results_df['memory_gb'], color='mediumpurple', edgecolor='black')
    ax.set_xlabel('Threshold θ')
    ax.set_ylabel('GPU Memory (GB)')
    ax.set_title('(d) Peak GPU Memory')
    for bar, mem in zip(bars, results_df['memory_gb']):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, f'{mem:.1f}GB', ha='center', va='bottom', fontsize=9)
    
    plt.suptitle('Pruning Performance at Different Thresholds', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/pruning_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Pruning comparison chart saved to {save_dir}/pruning_comparison.png")


def plot_edge_mask_distribution(edge_mask, threshold=0.3, save_path='edge_mask_distribution.png'):
    """
    Plot distribution of edge mask values
    """
    plt.figure(figsize=(10, 5))
    plt.hist(edge_mask, bins=50, alpha=0.7, edgecolor='black', color='steelblue')
    plt.axvline(x=threshold, color='r', linestyle='--', linewidth=2, label=f'Threshold = {threshold}')
    plt.xlabel('Edge Mask Value', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Distribution of Learned Edge Mask Values', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Edge mask distribution saved to {save_path}")


def analyze_pruning_impact(model, data, test_loader, thresholds=None, device='cpu', save_dir='.'):
    """
    Comprehensive pruning analysis
    """
    if thresholds is None:
        thresholds = [0.1, 0.2, 0.3, 0.4, 0.5]
    
    # Get edge mask
    edge_mask = model.xai.get_edge_mask().detach().cpu().numpy()
    print(f"\n📊 Edge Mask Statistics:")
    print(f"   Min: {edge_mask.min():.4f}")
    print(f"   Max: {edge_mask.max():.4f}")
    print(f"   Mean: {edge_mask.mean():.4f}")
    print(f"   Std: {edge_mask.std():.4f}")
    
    # Plot edge mask distribution
    plot_edge_mask_distribution(edge_mask, threshold=0.3, save_path=f'{save_dir}/edge_mask_distribution.png')
    
    # Analyze trade-off
    results_df = analyze_pruning_tradeoff(model, data, test_loader, thresholds, device)
    
    # Save results
    results_df.to_csv(f'{save_dir}/pruning_results.csv', index=False)
    print(f"\n✅ Pruning results saved to {save_dir}/pruning_results.csv")
    
    # Plot analysis
    plot_pruning_analysis(results_df, save_dir)
    
    # Find best threshold (knee point)
    # Looking for maximum reduction with minimal F1 drop
    results_df['f1_drop'] = results_df['f1'].max() - results_df['f1']
    results_df['efficiency_gain'] = results_df['reduction'] / (results_df['f1_drop'] + 1e-6)
    best_idx = results_df['efficiency_gain'].idxmax()
    
    print(f"\n✅ Recommended threshold: {results_df.loc[best_idx, 'threshold']}")
    print(f"   Edge reduction: {results_df.loc[best_idx, 'reduction']:.1f}%")
    print(f"   Latency: {results_df.loc[best_idx, 'latency_ms']:.2f} ms")
    print(f"   F1 drop: {results_df.loc[best_idx, 'f1_drop']:.4f}")
    
    return results_df


if __name__ == '__main__':
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default='best_model.pth')
    parser.add_argument('--thresholds', type=float, nargs='+', default=[0.1, 0.2, 0.3, 0.4, 0.5])
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--save_dir', type=str, default='.')
    args = parser.parse_args()
    
    # Load model and data here
    # Then call analyze_pruning_impact(model, data, test_loader, args.thresholds, args.device, args.save_dir)