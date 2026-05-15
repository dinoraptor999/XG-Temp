"""
XGCLModel and XGTemp classes
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, HeteroConv

from .xai import IntrinsicXAI
from .temporal import AdaptiveTemporalProcessor
from .llm import LightweightLLMExplainer


class XGCLModel(nn.Module):
    """
    XGCLModel: Base model with GATConv backbone and Intrinsic XAI
    """
    
    def __init__(self, node_dim, hidden_dim, num_classes, num_edges, dropout=0.2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.node_dim = node_dim

        # LayerNorm for stability
        self.norm1 = nn.LayerNorm(node_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        
        # GATConv layers (asymmetric heads: 8 -> 1)
        self.gat1 = GATConv(node_dim, hidden_dim, heads=8, concat=False, dropout=dropout)
        self.gat2 = GATConv(hidden_dim, hidden_dim, heads=1, concat=False, dropout=dropout)
        
        # Edge classifier
        self.edge_classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        
        # Intrinsic XAI module
        self.xai = IntrinsicXAI(num_edges, hidden_dim)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, edge_index, edge_attr=None, batch_indices=None, return_mask=False):
        # Normalize input
        x = self.norm1(x)
        
        # Apply edge masking during training
        if edge_attr is not None and self.training:
            if batch_indices is None:
                raise ValueError("batch_indices required when edge_attr provided in training mode!")
            edge_attr = self.xai.get_masked_edge_features(edge_attr, batch_indices)
            edge_attr = torch.clamp(edge_attr, min=-5, max=5)
        
        # GATConv layers
        h = F.elu(self.gat1(x, edge_index))
        h = self.norm2(h)
        h = self.dropout(h)
        h = F.elu(self.gat2(h, edge_index))
        h = self.norm2(h)
        
        # Edge classification
        src, dst = edge_index
        edge_emb = torch.cat([h[src], h[dst]], dim=1)
        logits = self.edge_classifier(edge_emb)
        logits = torch.clamp(logits, min=-10, max=10)
        
        if return_mask:
            mask = self.xai.get_edge_mask(batch_indices)
            return logits, mask
        return logits, h

    def compute_xai_loss(self, logits, edge_mask, edge_index, x, edge_attr, labels, batch_indices):
        """Compute sparsity and fidelity losses for XAI"""
        sp_loss = self.xai.sparsity_loss()
        
        k = max(1, int(0.1 * len(edge_mask)))
        _, top_indices = torch.topk(edge_mask, k)
        
        keep_local_mask = torch.ones(edge_mask.shape[0], dtype=torch.bool, device=edge_mask.device)
        keep_local_mask[top_indices] = False
        
        fid_loss = torch.tensor(0.0, device=edge_mask.device)
        
        if keep_local_mask.sum() > 1:
            keep_global_indices = batch_indices[keep_local_mask]
            edge_index_removed = edge_index[:, keep_local_mask]
            edge_attr_removed = edge_attr[keep_local_mask] if edge_attr is not None else None
            
            logits_removed, _ = self.forward(
                x, edge_index_removed, edge_attr_removed, 
                batch_indices=keep_global_indices
            )
            
            probs_removed = F.log_softmax(logits_removed + 1e-8, dim=-1)
            probs_orig = F.softmax(logits.detach()[keep_local_mask] + 1e-8, dim=-1)
            
            fid_loss = F.kl_div(probs_removed, probs_orig, reduction='batchmean')
            fid_loss = torch.clamp(fid_loss, max=10.0)
        
        return sp_loss, fid_loss


class XGTemp(XGCLModel):
    """
    XG-Temp: Extended XGCLModel with temporal processing and LLM reporting
    """
    
    def __init__(self, node_dim, hidden_dim, num_classes, num_edges, 
                 use_hetero=True, use_llm=True, dropout=0.2):
        super().__init__(node_dim, hidden_dim, num_classes, num_edges, dropout)
        
        self.use_hetero = use_hetero
        self.use_llm = use_llm
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        
        if use_hetero:
            self.hetero_proj = nn.Linear(hidden_dim, hidden_dim)
            self.hetero_conv = HeteroConv({
                ('host', 'communicates', 'host'): GATConv((-1, -1), hidden_dim, heads=4, concat=False),
                ('flow', 'connects', 'host'): GATConv((-1, -1), hidden_dim, heads=4, concat=False),
                ('host', 'rev_connects', 'flow'): GATConv((-1, -1), hidden_dim, heads=4, concat=False),
                ('packet', 'belongs_to', 'flow'): GATConv((-1, -1), hidden_dim, heads=4, concat=False),
            }, aggr='sum')
        
        # Temporal processor
        self.temporal = AdaptiveTemporalProcessor(hidden_dim, base_window=5, adaptive=True)
        
        # LLM explainer
        if use_llm:
            self.llm = LightweightLLMExplainer(use_local=False)
    
    def forward_hetero(self, hetero_data):
        """Forward pass through heterogeneous graph"""
        x_dict = hetero_data.x_dict
        edge_index_dict = hetero_data.edge_index_dict
        
        x_dict = self.hetero_conv(x_dict, edge_index_dict)
        
        for node_type in x_dict:
            x_dict[node_type] = F.elu(self.hetero_proj(x_dict[node_type]))
        
        return x_dict['flow']
    
    def forward(self, x=None, edge_index=None, edge_attr=None, batch_indices=None, 
                hetero_data=None, timestamps=None, return_mask=False):
        if hetero_data is not None and self.use_hetero:
            flow_emb = self.forward_hetero(hetero_data)
            if not hasattr(self, 'flow_classifier'):
                self.flow_classifier = nn.Linear(self.hidden_dim, self.num_classes).to(flow_emb.device)
            logits = self.flow_classifier(flow_emb)
            return logits, flow_emb
        else:
            return super().forward(x, edge_index, edge_attr, batch_indices, return_mask)
    
    def process_temporal(self, snapshot_list, alert_flags=None):
        """Process sequence of graph snapshots"""
        self.temporal.reset()
        for i, (snap_data, ts) in enumerate(snapshot_list):
            with torch.no_grad():
                if isinstance(snap_data, HeteroData):
                    emb, _ = self.forward(hetero_data=snap_data)
                    snap_emb = emb.mean(dim=0) if emb.dim() > 1 else emb
                else:
                    _, node_emb = super().forward(snap_data.x, snap_data.edge_index, 
                                                  snap_data.edge_attr, return_mask=False)
                    snap_emb = node_emb.mean(dim=0)
            
            alert_flag = alert_flags[i] if alert_flags and i < len(alert_flags) else False
            self.temporal.add_snapshot(snap_emb, alert_flag)
        
        return self.temporal.aggregate()
    
    def explain_with_llm(self, attack_type, confidence, important_nodes, 
                         important_edges, important_features):
        """Generate LLM explanation report"""
        if self.use_llm:
            return self.llm.generate_report(attack_type, confidence, important_nodes, 
                                            important_edges, important_features)
        return "LLM explanation disabled."