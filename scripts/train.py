"""
Main training script for XG-Temp
"""

import torch
import torch.nn as nn
from xgtemp import XGCLModel, XAIUncertaintyDynamicLoss


def train(model, train_loader, val_loader, num_epochs=50, lr=1e-5, device='cpu'):
    """
    Training loop for XG-Temp
    """
    model = model.to(device)
    
    # Separate mask parameters for higher learning rate
    mask_params = [model.xai.full_edge_mask]
    other_params = [p for p in model.parameters() if p is not model.xai.full_edge_mask]
    
    optimizer = torch.optim.Adam([
        {'params': other_params, 'lr': lr},
        {'params': mask_params, 'lr': lr * 100}
    ], weight_decay=1e-5)
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    criterion = XAIUncertaintyDynamicLoss(num_classes=model.edge_classifier[-1].out_features,
                                          total_epochs=num_epochs)
    
    best_val_loss = float('inf')
    patience_counter = 0
    patience = 7
    
    for epoch in range(num_epochs):
        criterion.update_epoch(epoch)
        model.train()
        total_loss = 0
        
        for batch in train_loader:
            optimizer.zero_grad()
            logits, _ = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch_indices)
            loss = criterion(logits, batch.y, batch.edge_mask, None)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
        
        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                logits, _ = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch_indices)
                loss = criterion(logits, batch.y, None, None)
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        scheduler.step(avg_val_loss)
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), 'best_model.pth')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
        
        print(f"Epoch {epoch+1}/{num_epochs}: Train Loss = {total_loss/len(train_loader):.4f}, Val Loss = {avg_val_loss:.4f}")
    
    return model


if __name__ == '__main__':
    # Parse arguments and run training
    pass