"""
Optimized gating mechanism - solve the problem of only improving precision

Main improvements:
1. Gating uses sigmoid multiplication instead of residual addition (feat * gate instead of feat + gate)
2. Add warmup strategy for gating attention
3. Improved gradient gating and texture gating implementations
4. Add SE-block style channel attention
5. Improved training stability
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules.conv import Conv


class OptimizedGradientGate(nn.Module):
    """Optimized gradient gate"""
    def __init__(self, c1, c2):
        super().__init__()
        self.c1 = c1
        self.c2 = c2
        
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        sobel_45 = torch.tensor([[-2, -1, 0], [-1, 0, 1], [0, 1, 2]], dtype=torch.float32)
        sobel_135 = torch.tensor([[0, -1, -2], [1, 0, -1], [2, 1, 0]], dtype=torch.float32)
        
        self.sobel_x = nn.Conv2d(c1, c1, 3, 1, 1, groups=c1, bias=False)
        self.sobel_y = nn.Conv2d(c1, c1, 3, 1, 1, groups=c1, bias=False)
        self.sobel_45 = nn.Conv2d(c1, c1, 3, 1, 1, groups=c1, bias=False)
        self.sobel_135 = nn.Conv2d(c1, c1, 3, 1, 1, groups=c1, bias=False)
        
        with torch.no_grad():
            self.sobel_x.weight.data.copy_(sobel_x.view(1, 1, 3, 3).repeat(c1, 1, 1, 1))
            self.sobel_y.weight.data.copy_(sobel_y.view(1, 1, 3, 3).repeat(c1, 1, 1, 1))
            self.sobel_45.weight.data.copy_(sobel_45.view(1, 1, 3, 3).repeat(c1, 1, 1, 1))
            self.sobel_135.weight.data.copy_(sobel_135.view(1, 1, 3, 3).repeat(c1, 1, 1, 1))
        
        for param in self.sobel_x.parameters():
            param.requires_grad = False
        for param in self.sobel_y.parameters():
            param.requires_grad = False
        for param in self.sobel_45.parameters():
            param.requires_grad = False
        for param in self.sobel_135.parameters():
            param.requires_grad = False
        
        self.gate_conv = nn.Sequential(
            Conv(c1 * 4, c2 // 2, 1),
            nn.Conv2d(c2 // 2, c2, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        gx = torch.abs(self.sobel_x(x))
        gy = torch.abs(self.sobel_y(x))
        g45 = torch.abs(self.sobel_45(x))
        g135 = torch.abs(self.sobel_135(x))
        
        grad_feat = torch.cat([gx, gy, g45, g135], dim=1)
        
        gate = self.gate_conv(grad_feat)
        return gate


class OptimizedTextureGate(nn.Module):
    """Optimized texture gate"""
    def __init__(self, c1, c2):
        super().__init__()
        self.c1 = c1
        self.c2 = c2
        
        self.unfold3 = nn.Unfold(kernel_size=3, padding=1)
        self.unfold5 = nn.Unfold(kernel_size=5, padding=2)
        self.unfold7 = nn.Unfold(kernel_size=7, padding=3)
        
        self.gate_conv = nn.Sequential(
            Conv(c1 * 3, c2 // 2, 1),
            nn.Conv2d(c2 // 2, c2, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        B, C, H, W = x.shape
        
        def calc_var(unfold, k):
            patches = unfold(x).view(B, C, k*k, H, W)
            mean_val = patches.mean(dim=2, keepdim=True)
            var_val = ((patches - mean_val) ** 2).mean(dim=2)
            return var_val
        
        var3 = calc_var(self.unfold3, 3)
        var5 = calc_var(self.unfold5, 5)
        var7 = calc_var(self.unfold7, 7)
        
        texture_feat = torch.cat([var3, var5, var7], dim=1)
        
        gate = self.gate_conv(texture_feat)
        return gate


class OptimizedMultiScaleGate(nn.Module):
    """Optimized multi-scale gate"""
    def __init__(self, c1, c2, scales=None):
        super().__init__()
        self.c1 = c1
        self.c2 = c2
        self.scales = scales or [3, 5, 7]
        
        self.branches = nn.ModuleList()
        self.norms = nn.ModuleList()
        
        for k in self.scales:
            branch = nn.Sequential(
                Conv(c1, c2 // len(self.scales), k, 1, k // 2),
                nn.Conv2d(c2 // len(self.scales), c2, 1)
            )
            self.branches.append(branch)
            self.norms.append(nn.BatchNorm2d(c2))
        
        self.scale_weights = nn.Parameter(torch.ones(len(self.scales)) * 0.1)
        
        self.output_conv = nn.Sequential(
            Conv(c2, c2, 3, 1, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        branch_outputs = []
        for branch, norm in zip(self.branches, self.norms):
            branch_out = branch(x)
            branch_out = norm(branch_out)
            branch_outputs.append(branch_out)
        
        weights = F.softmax(self.scale_weights, dim=0)
        fused = sum(w * bo for w, bo in zip(weights, branch_outputs))
        
        gate = self.output_conv(fused)
        return gate


class OptimizedSEBlock(nn.Module):
    """Optimized SE attention block"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        y = self.avg_pool(x)
        y = self.fc(y)
        return x * y


class OptimizedMultiScaleDefectGate(nn.Module):
    """Complete optimized gating mechanism"""
    def __init__(
        self,
        c1: int,
        c2: int,
        use_gradient: bool = True,
        use_texture: bool = True,
        use_multiscale: bool = True,
        scales: list = None,
        reduction: int = 16,
        use_se: bool = True,
    ):
        super().__init__()
        self.use_gradient = use_gradient
        self.use_texture = use_texture
        self.use_multiscale = use_multiscale
        self.scales = scales or [3, 5, 7]
        self.use_se = use_se
        
        self.gate_modules = nn.ModuleDict()
        
        if use_gradient:
            self.gate_modules['gradient'] = OptimizedGradientGate(c1, c2)
        if use_texture:
            self.gate_modules['texture'] = OptimizedTextureGate(c1, c2)
        if use_multiscale:
            self.gate_modules['multiscale'] = OptimizedMultiScaleGate(c1, c2, self.scales)
        
        self.gate_names = list(self.gate_modules.keys())
        if len(self.gate_names) > 0:
            init_value = 1.0 / len(self.gate_names)
            self.gate_fusion = nn.Parameter(torch.ones(len(self.gate_names)) * init_value)
        else:
            self.gate_fusion = None
        
        if use_se:
            self.se_block = OptimizedSEBlock(c2, reduction)
        
        self.register_buffer('gate_weight_history', torch.zeros(10, len(self.gate_names)) if self.gate_names else None)
        
        self.register_buffer('step_count', torch.tensor(0, dtype=torch.long))
    
    def forward(self, x):
        self.step_count += 1
        
        B, C, H, W = x.shape
        feat = x
        
        gate_outputs = []
        for name, gate in self.gate_modules.items():
            gate_out = gate(x)
            gate_outputs.append(gate_out)
        
        if len(gate_outputs) > 0 and self.gate_fusion is not None:
            warmup_steps = 1000
            if self.step_count < warmup_steps:
                alpha = float(self.step_count) / warmup_steps
                weights = F.softmax(self.gate_fusion, dim=0) * alpha + (torch.ones_like(self.gate_fusion) / len(self.gate_names)) * (1 - alpha)
            else:
                weights = F.softmax(self.gate_fusion, dim=0)
            
            if self.gate_weight_history is not None:
                with torch.no_grad():
                    self.gate_weight_history = torch.roll(self.gate_weight_history, -1, 0)
                    self.gate_weight_history[-1] = weights.cpu()
            
            combined_gate = sum(w * g for w, g in zip(weights, gate_outputs))
            
            feat = feat * (1 - 0.2 + 0.2 * combined_gate)
        
        if self.use_se and hasattr(self, 'se_block'):
            feat = self.se_block(feat)
        
        return feat
    
    def get_gate_contributions(self):
        """Get gate contribution weights (for visualization)"""
        if self.gate_fusion is None:
            return {}
        with torch.no_grad():
            weights = F.softmax(self.gate_fusion, dim=0)
            return {name: float(w) for name, w in zip(self.gate_names, weights)}


class OptimizedGatedC3k2(nn.Module):
    """Optimized GatedC3k2 module"""
    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
        use_gate: bool = True,
    ):
        super().__init__()
        from ultralytics.nn.modules.block import C3k2
        
        self.use_gate = use_gate
        
        self.c3k2 = C3k2(c1, c2, n, c3k, e, attn, g, shortcut)
        
        if use_gate:
            self.gate = OptimizedMultiScaleDefectGate(c2, c2)
    
    def forward(self, x):
        feat = self.c3k2(x)
        if self.use_gate:
            feat = self.gate(feat)
        return feat


def replace_gating_in_model(model):
    """Utility function: replace original gating with optimized gating in model"""
    for i, module in enumerate(model.model.model):
        if hasattr(module, 'gate'):
            if hasattr(module.gate, 'gates'):
                c_in, c_out = module.gate.c1, module.gate.c2
                module.gate = OptimizedMultiScaleDefectGate(c_in, c_out)
    return model


if __name__ == '__main__':
    print("Testing optimized gating...")
    
    test_x = torch.randn(2, 32, 64, 64)
    grad_gate = OptimizedGradientGate(32, 32)
    grad_out = grad_gate(test_x)
    print(f"Gradient gate test passed: {grad_out.shape}")
    
    ms_gate = OptimizedMultiScaleDefectGate(32, 32)
    ms_out = ms_gate(test_x)
    print(f"Multi-scale gate test passed: {ms_out.shape}")
    
    gate = OptimizedMultiScaleDefectGate(32, 32, use_gradient=True, use_texture=True, use_multiscale=True)
    out = gate(test_x)
    print(f"Complete gate test passed: {out.shape}")
    print(f"Gate contributions: {gate.get_gate_contributions()}")
    
    print("\nOptimized gating mechanism created!")
