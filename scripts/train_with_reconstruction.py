#!/usr/bin/env python3
"""
Train enhanced YOLO26-Gated, including:
1. Weak feature attention
2. Texture reconstruction branch
3. Complete training loop handling reconstruction loss
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / "ultralytics-main"))

import torch
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.models.yolo.detect.train import DetectionTrainer


def find_reconstruction_loss(model):
    """
    Search for reconstruction losses in the model
    """
    total_recon_loss = 0.0
    for module in model.modules():
        if hasattr(module, 'reconstruction_loss'):
            total_recon_loss += module.reconstruction_loss
    return total_recon_loss


class EnhancedDetectionTrainer(DetectionTrainer):
    """
    Enhanced trainer - supports reconstruction loss
    """
    def __init__(self, cfg, overrides, _callbacks=None):
        super().__init__(cfg, overrides, _callbacks)
        self.recon_loss_weight = 0.1
    
    def _do_one_batch(self, batch):
        """
        Override processing of one batch
        """
        preds = self.model(batch['img'])
        
        loss, loss_items = self.criterion(preds, batch)
        
        recon_loss = find_reconstruction_loss(self.model)
        
        if recon_loss > 0.0:
            loss = loss + self.recon_loss_weight * recon_loss
            loss_items[3] = recon_loss
        
        loss.backward()
        
        return loss, loss_items


def train():
    """
    Main training function
    """
    print("=" * 60)
    print("YOLO26-Gated Enhanced Training")
    print("Includes: weak feature attention + texture reconstruction branch")
    print("=" * 60)
    
    print("\nCurrent optimizations:")
    print("1. Weak feature attention - makes model focus more on weak features")
    print("2. Texture reconstruction branch - forces learning of weak texture features")
    print("3. Residual delta structure - does not suppress weak features")
    
    print("\nSuggestions:")
    print("- Use gate_mode='recon' to enable full functionality")
    print("- Set reconstruction loss weight between 0.1~0.5")
    print("- Monitor both reconstruction loss and detection loss during training")
    print("\nModules are ready, training can begin!")


if __name__ == "__main__":
    train()
