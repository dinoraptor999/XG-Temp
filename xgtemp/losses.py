"""
XU-Loss and DWB Loss implementations
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class XAIUncertaintyDynamicLoss(nn.Module):
    """
    XU-Loss: Explainable Uncertainty-aware Dynamic Loss
    Combines difficulty weighting, temporal scheduling, and XAI consistency
    """
    
    def __init__(self, num_classes, total_epochs, 
                 alpha_init=0.5, gamma_init=2.0,
                 lambda_unc=0.1, lambda_xai=0.05):
        super().__init__()
        self.num_classes = num_classes
        self.total_epochs = total_epochs
        self.current_epoch = 0
        
        self.alpha_init = alpha_init
        self.gamma_init = gamma_init
        self.lambda_unc = lambda_unc
        self.lambda_xai = lambda_xai
        
        self.register_buffer('running_difficulty', torch.ones(num_classes))
        self.register_buffer('running_xai_consistency', torch.tensor(1.0))
        
    def update_epoch(self, epoch):
        self.current_epoch = epoch
        
    def compute_difficulty(self, logits, labels):
        """Compute per-sample difficulty (0 = easy, 1 = hard)"""
        probs = F.softmax(logits, dim=1)
        confidence = probs[range(len(labels)), labels]
        difficulty = 1 - confidence
        return difficulty
    
    def compute_xai_consistency(self, edge_mask, explanations):
        """Compute consistency between edge mask and explainers"""
        if explanations is None or len(explanations) == 0:
            return torch.tensor(0.5, device=edge_mask.device)
        
        consistencies = []
        for name, exp in explanations.items():
            if exp is not None:
                sim = F.cosine_similarity(edge_mask, exp, dim=0)
                consistencies.append(sim)
        
        if len(consistencies) > 0:
            return torch.stack(consistencies).mean()
        return torch.tensor(0.5, device=edge_mask.device)
    
    def get_dynamic_alpha(self):
        """Alpha increases with epoch (0.5 -> 0.9)"""
        t = self.current_epoch / max(1, self.total_epochs)
        alpha = self.alpha_init + 0.4 * t
        return alpha
    
    def get_dynamic_gamma(self, difficulty):
        """Gamma adjusts based on difficulty and epoch (bell-shaped)"""
        t = self.current_epoch / max(1, self.total_epochs)
        gamma_base = 2.0 * (1 - abs(2*t - 1))
        gamma_base = max(0.5, gamma_base)
        gamma = gamma_base * (1 + difficulty)
        gamma = torch.clamp(gamma, 0.5, 5.0)
        return gamma
    
    def forward(self, logits, labels, edge_mask=None, explanations=None):
        # 1. Basic classification loss
        ce = F.cross_entropy(logits, labels, reduction='none')
        
        # 2. Difficulty-Aware
        difficulty = self.compute_difficulty(logits, labels)
        
        # 3. Temporal-Aware alpha
        alpha = self.get_dynamic_alpha()
        
        # 4. Difficulty-Aware gamma
        gamma = self.get_dynamic_gamma(difficulty)
        
        # 5. Dynamic focal loss
        pt = torch.exp(-ce)
        focal = alpha * (1 - pt) ** gamma * ce
        
        # 6. Uncertainty-Aware weighting
        probs = F.softmax(logits, dim=1)
        confidence = probs[range(len(labels)), labels]
        uncertainty = 1 - confidence
        weight_unc = 1 + self.lambda_unc * uncertainty
        
        # 7. XAI-Consistency weighting
        if edge_mask is not None and explanations is not None:
            xai_consistency = self.compute_xai_consistency(edge_mask, explanations)
            self.running_xai_consistency = 0.9 * self.running_xai_consistency + 0.1 * xai_consistency
            weight_xai = 1 + self.lambda_xai * (1 - xai_consistency)
        else:
            weight_xai = torch.tensor(1.0, device=logits.device)
        
        # 8. Total weight
        total_weight = weight_unc * weight_xai
        
        # 9. Final loss
        loss = (total_weight * focal).mean()
        
        # 10. Update running difficulty
        with torch.no_grad():
            for c in range(self.num_classes):
                mask = (labels == c)
                if mask.sum() > 0:
                    self.running_difficulty[c] = 0.9 * self.running_difficulty[c] + 0.1 * difficulty[mask].mean()
        
        return loss


class DWBLoss(nn.Module):
    """
    Dynamically Weighted Balanced Loss (from DiG-RSB)
    """
    
    def __init__(self, num_classes, gamma=2.0, beta=0.999, eps=1e-8):
        super().__init__()
        self.num_classes = num_classes
        self.gamma = gamma
        self.beta = beta
        self.eps = eps
        self.register_buffer('running_weights', torch.ones(num_classes))

    def update_running_weights(self, labels, losses_per_sample):
        with torch.no_grad():
            for c in range(self.num_classes):
                mask = (labels == c)
                if mask.sum() > 0:
                    avg_loss = losses_per_sample[mask].mean()
                    self.running_weights[c] = self.beta * self.running_weights[c] + (1 - self.beta) * avg_loss
            self.running_weights = self.running_weights / (self.running_weights.sum() + self.eps)

    def forward(self, logits, labels):
        ce = F.cross_entropy(logits, labels, reduction='none')
        pt = torch.exp(-ce)
        focal = (1 - pt) ** self.gamma * ce

        class_weight = self.running_weights[labels]
        loss = (class_weight * focal).mean()

        # Confidence calibration
        probs = F.softmax(logits, dim=1)
        correct_mask = (probs.argmax(dim=1) == labels)
        if correct_mask.any():
            conf = probs[correct_mask, labels[correct_mask]]
            cal_loss = -torch.log(conf + self.eps).mean()
            loss += 0.1 * cal_loss

        self.update_running_weights(labels, focal.detach())
        return loss