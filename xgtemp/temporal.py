"""
Adaptive Temporal Processing Module
"""

import torch
import torch.nn as nn


class AdaptiveTemporalProcessor(nn.Module):
    """
    Adaptive sliding window + Bidirectional GRU for temporal processing
    Window size adapts based on alert rate
    """
    
    def __init__(self, hidden_dim=128, base_window=5, adaptive=True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.base_window = base_window
        self.adaptive = adaptive
        self.buffer = []
        self.alert_history = []
        
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.out_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        
    def adaptive_window_size(self):
        """Adjust window size based on recent alert history"""
        if not self.adaptive:
            return self.base_window
        recent_alerts = self.alert_history[-10:] if len(self.alert_history) >= 10 else self.alert_history
        alert_rate = sum(recent_alerts) / max(1, len(recent_alerts))
        if alert_rate > 0.5:
            return max(1, self.base_window // 2)
        elif alert_rate < 0.1:
            return min(10, self.base_window * 2)
        return self.base_window
    
    def add_snapshot(self, snapshot_embedding, alert_flag=False):
        """Add snapshot embedding to buffer"""
        self.buffer.append(snapshot_embedding)
        self.alert_history.append(1 if alert_flag else 0)
        max_len = self.adaptive_window_size() * 2
        if len(self.buffer) > max_len:
            self.buffer = self.buffer[-max_len:]
            self.alert_history = self.alert_history[-max_len:]
    
    def aggregate(self, return_sequence=False):
        """Aggregate snapshots into single embedding using BiGRU"""
        if len(self.buffer) == 0:
            return None
        seq = torch.stack(self.buffer, dim=0)
        seq = seq.permute(1, 0, 2)
        out, _ = self.gru(seq)
        out = self.out_proj(out)
        if return_sequence:
            return out
        else:
            return out[:, -1, :]
    
    def reset(self):
        self.buffer = []
        self.alert_history = []