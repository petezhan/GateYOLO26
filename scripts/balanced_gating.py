
"""
Balanced defect feature enhancement module - can be imported directly

Problem solved: improve recall without dropping precision too much
Core design:
1. Confidence adaptive - model learns when to enhance
2. Conservative enhancement - limit maximum amplitude
3. Only enhance hard samples - easy samples remain unchanged
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


from ultralytics.nn.modules.conv import Conv


class BalancedDefectEnhancer(nn.Module):
    """
    Balanced defect feature enhancer
    
    Features:
    1. Confidence adaptive - learns when to enhance
    2. Conservative enhancement - limits maximum amplitude
    3. Residual delta - does not suppress weak features
    """
    
    def __init__(self, c1, c2, max_enhancement=0.1):
        super().__init__()
        
        self.proj = Conv(c1, c2, 1) if c1 != c2 else nn.Identity()
        
        self.confidence_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c2, c2 // 4, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(c2 // 4, 1, 1, bias=False),
            nn.Sigmoid()
        )
        
        nn.init.constant_(self.confidence_gate[-2].weight, -1.0)
        
        self.delta_net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c2, c2 // 8, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(c2 // 8, c2, 1, bias=False),
            nn.Tanh()
        )
        
        nn.init.constant_(self.delta_net[-2].weight, 0)
        
        self.scale = nn.Parameter(torch.tensor(0.005))
        self.max_enhancement = max_enhancement
    
    def forward(self, x):
        feat = self.proj(x)
        
        delta = self.delta_net(feat)
        
        conf = self.confidence_gate(feat)
        
        enhancement = conf * delta * self.scale
        enhancement = torch.clamp(enhancement, -self.max_enhancement, self.max_enhancement)
        
        out = feat + enhancement
        
        return out


def balanced_training_hint():
    """
    Balanced training concept (optional implementation)
    
    For further balancing, you can:
    1. Add confidence regularization: encourage reasonable gate values
    2. Simple hard sample mining: only enhance hard samples
    """
    print("\nBalanced training hints:")
    print("1. Conservative initial enhancement amplitude")
    print("2. Let the model learn confidence gating by itself")
    print("3. Add simple confidence regularization (optional)")


if __name__ == "__main__":
    print("Balanced Defect Feature Enhancer")
    
    test_x = torch.randn(2, 32, 32, 32)
    enhancer = BalancedDefectEnhancer(32, 32, max_enhancement=0.1)
    out = enhancer(test_x)
    
    print(f"Test successful: {out.shape}")
