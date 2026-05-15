"""
Utility functions for graph construction and data processing
"""

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data


def build_graph(df, src_ip_col, dst_ip_col, feature_cols, label_col, node_type='ip'):
    """
    Build graph from DataFrame
    """
    if node_type == 'ip':
        all_ips = pd.concat([df[src_ip_col], df[dst_ip_col]]).unique()
        ip_to_idx = {ip: idx for idx, ip in enumerate(all_ips)}
        num_nodes = len(all_ips)
        
        # Node features
        node_features = []
        for ip in all_ips:
            mask = (df[src_ip_col] == ip) | (df[dst_ip_col] == ip)
            if mask.sum() > 0:
                feat = df.loc[mask, feature_cols].mean().values
            else:
                feat = np.zeros(len(feature_cols))
            node_features.append(feat)
        node_features = np.array(node_features).astype('float32')
        
        # Edge list
        edge_list = []
        edge_labels = []
        for idx, row in df.iterrows():
            src = row[src_ip_col]
            dst = row[dst_ip_col]
            if src in ip_to_idx and dst in ip_to_idx:
                edge_list.append([ip_to_idx[src], ip_to_idx[dst]])
                edge_labels.append(row[label_col])
        
        edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
        edge_labels = torch.tensor(edge_labels, dtype=torch.long)
        
        return Data(x=torch.tensor(node_features, dtype=torch.float),
                   edge_index=edge_index,
                   y=edge_labels)
    else:
        raise ValueError(f"Node type {node_type} not supported")


def train_test_split_edges(data, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, random_state=42):
    """
    Split edges into train/val/test sets
    """
    num_edges = data.edge_index.shape[1]
    edge_indices = np.arange(num_edges)
    labels = data.y.cpu().numpy()
    
    train_idx, temp_idx = train_test_split(
        edge_indices,
        test_size=(val_ratio + test_ratio),
        random_state=random_state,
        stratify=labels
    )
    
    val_size = int(len(temp_idx) * (val_ratio / (val_ratio + test_ratio)))
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=(len(temp_idx) - val_size),
        random_state=random_state,
        stratify=labels[temp_idx]
    )
    
    return train_idx, val_idx, test_idx