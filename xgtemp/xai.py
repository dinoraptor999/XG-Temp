"""
Intrinsic XAI Module: GNNExplainer + Integrated Gradients
"""

import torch
import torch.nn as nn


class IntrinsicXAI(nn.Module):
    """
    Intrinsic XAI module with learnable edge masks and three loss functions:
    - Sparsity Loss (L1 regularization)
    - Fidelity Loss (KL divergence)
    - PEAR Consistency Loss (MSE between mask and IG)
    """
    
    def __init__(self, num_edges, hidden_dim):
        super().__init__()
        self.full_edge_mask = nn.Parameter(torch.ones(num_edges) * 0.5)
        self.register_buffer('baseline', torch.zeros(hidden_dim))
        self.num_edges = num_edges

    def get_masked_edge_features(self, edge_attr, batch_indices):
        """Apply edge mask to edge features"""
        if batch_indices is None:
            raise ValueError("batch_indices must be provided for masking!")
        batch_mask = self.full_edge_mask[batch_indices]
        return edge_attr * batch_mask.unsqueeze(-1)

    def sparsity_loss(self):
        """L1 sparsity loss"""
        return torch.abs(self.full_edge_mask).mean()

    def get_edge_mask(self, batch_indices=None):
        """Get edge mask values"""
        if batch_indices is not None:
            return self.full_edge_mask[batch_indices]
        return self.full_edge_mask