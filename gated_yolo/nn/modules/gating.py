# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""
Defect Feature Enhancement Module - Redesigned from Gating Fundamentals

Core Improvements:
1. Not "suppressing weak features" (multiplicative gating problem)
2. But "enhancing defect features" (additive/offset approach)
3. Physical features as auxiliary information fused into main features
"""

import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

from .conv import Conv


class GradientGate(nn.Module):
    """
    Gradient Feature Extractor - Preserving Physical Interpretability

    Note: No longer outputs gating weights, but gradient features!
    """
    def __init__(self, c1: int, c2: int):
        super().__init__()
        self.c1 = c1
        self.c2 = c2

        # Sobel operators (fixed weights)
        self.sobel_x = nn.Conv2d(c1, c1, 3, 1, 1, groups=c1, bias=False)
        self.sobel_y = nn.Conv2d(c1, c1, 3, 1, 1, groups=c1, bias=False)

        # Initialize Sobel kernels
        sobel_kernel = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        self.sobel_x.weight.data.copy_(sobel_kernel.view(1, 1, 3, 3).repeat(c1, 1, 1, 1))
        self.sobel_y.weight.data.copy_(sobel_kernel.t().view(1, 1, 3, 3).repeat(c1, 1, 1, 1))

        # Freeze Sobel operators
        for param in self.sobel_x.parameters():
            param.requires_grad = False
        for param in self.sobel_y.parameters():
            param.requires_grad = False

        # Gradient feature fusion layer
        self.grad_fusion = Conv(c1 * 2, c2, 1)

    def forward(self, x):
        # Compute gradients
        grad_x = torch.abs(self.sobel_x(x))
        grad_y = torch.abs(self.sobel_y(x))

        # Concatenate gradient features
        grad_feat = torch.cat([grad_x, grad_y], dim=1)
        grad_feat = self.grad_fusion(grad_feat)

        return grad_feat


class WeakFeatureAttention(nn.Module):
    """
    Weak Feature Attention Module - Focus on Weak Features

    Idea: Assign higher weights to weak features based on absolute feature magnitude
    """
    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels

        # Learn a mapping from feature magnitude to weight
        self.attention_net = nn.Sequential(
            nn.Conv2d(1, channels // 4, 1),
            nn.ReLU(),
            nn.Conv2d(channels // 4, channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Compute absolute feature magnitude (representing strength)
        x_magnitude = torch.abs(x)

        # Global average pooling (mean magnitude per channel)
        channel_magnitude = x_magnitude.mean(dim=1, keepdim=True)

        # Learn attention weights: smaller magnitude -> larger weight
        reversed_magnitude = 1.0 / (channel_magnitude + 1e-6)
        normalized_reversed = reversed_magnitude / (reversed_magnitude.max() + 1e-6)

        # Learn attention
        attention = self.attention_net(normalized_reversed)

        # Apply attention to original features
        enhanced = x * (1.0 + attention)

        return enhanced


class TextureReconstructionBranch(nn.Module):
    """
    Texture Reconstruction Branch - Key Improvement!

    Idea: Force the model to learn weak texture features through reconstruction
    Structure: Input features -> Encoder -> Bottleneck -> Decoder -> Reconstructed texture
    """
    def __init__(self, c1: int, c2: int, bottleneck_ratio: int = 8):
        super().__init__()
        self.c1 = c1
        self.c2 = c2

        # Encoder - downsample to extract texture features
        self.encoder = nn.Sequential(
            Conv(c1, c1 // 2, 3, 2, 1),  # 1/2
            Conv(c1 // 2, c1 // bottleneck_ratio, 3, 2, 1),  # 1/4
        )

        # Bottleneck - learn key representation of texture
        self.bottleneck = nn.Sequential(
            Conv(c1 // bottleneck_ratio, c1 // bottleneck_ratio, 3, 1, 1),
            nn.ReLU(),
            Conv(c1 // bottleneck_ratio, c1 // bottleneck_ratio, 3, 1, 1),
        )

        # Decoder - upsample to reconstruct texture
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(c1 // bottleneck_ratio, c1 // 2, 2, 2),
            Conv(c1 // 2, c1 // 2, 3, 1, 1),
            nn.ConvTranspose2d(c1 // 2, c2, 2, 2),
            Conv(c2, c2, 3, 1, 1),
            nn.Sigmoid(),  # Normalize to [0,1]
        )

        # Texture feature projection layer (for fusion)
        self.texture_proj = Conv(c1, c2, 1)

    def forward(self, x):
        """
        Returns:
        1. Reconstructed texture (for supervised learning)
        2. Learned texture features (for fusion)
        """
        # Encode
        encoded = self.encoder(x)

        # Bottleneck
        bottleneck_feat = self.bottleneck(encoded)

        # Decode reconstruction
        reconstructed = self.decoder(bottleneck_feat)

        # Extract texture features for fusion
        texture_feat = self.texture_proj(x)

        return reconstructed, texture_feat


class TextureGate(nn.Module):
    """
    Texture Feature Extractor - Preserving Physical Interpretability

    Outputs texture features, not gating weights
    """
    def __init__(self, c1: int, c2: int):
        super().__init__()
        self.c1 = c1
        self.c2 = c2

        # Multi-scale texture analysis
        self.unfold3 = nn.Unfold(kernel_size=3, padding=1)
        self.unfold5 = nn.Unfold(kernel_size=5, padding=2)

        # Texture feature fusion
        self.texture_fusion = nn.Sequential(
            Conv(c1 * 2, c2 // 2, 1),
            Conv(c2 // 2, c2, 1)
        )

    def forward(self, x):
        B, C, H, W = x.shape

        # Compute multi-scale texture variance
        def get_texture(unfold, k):
            unfolded = unfold(x).view(B, C, k*k, H, W)
            mean_val = unfolded.mean(dim=2, keepdim=True)
            var_val = ((unfolded - mean_val) ** 2).mean(dim=2)
            return var_val

        texture3 = get_texture(self.unfold3, 3)
        texture5 = get_texture(self.unfold5, 5)

        # Concatenate texture features
        texture_feat = torch.cat([texture3, texture5], dim=1)
        texture_feat = self.texture_fusion(texture_feat)

        return texture_feat


class DefectFeatureEnhancer(nn.Module):
    """
    Optimized Defect Feature Enhancer

    Key Improvements:
    1. Weak Feature Attention Module
    2. Texture Reconstruction Branch (with reconstruction loss)
    3. Maintains residual incremental structure
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        use_gradient: bool = True,
        use_texture: bool = True,
        use_reconstruction: bool = True,
        use_weak_attention: bool = True,
        reduction: int = 16
    ):
        super().__init__()
        self.use_gradient = use_gradient
        self.use_texture = use_texture
        self.use_reconstruction = use_reconstruction
        self.use_weak_attention = use_weak_attention

        # Feature projection
        self.proj = Conv(c1, c2, 1) if c1 != c2 else nn.Identity()

        # Physical feature extractors
        self.grad_extractor = GradientGate(c1, c2) if use_gradient else None

        if use_texture:
            if use_reconstruction and hasattr(sys.modules[__name__], 'TextureReconstructionBranch'):
                # Use reconstruction branch
                self.texture_branch = TextureReconstructionBranch(c1, c2)
            else:
                # Use traditional texture gating
                self.texture_extractor = TextureGate(c1, c2)

        # Weak feature attention
        if use_weak_attention and hasattr(sys.modules[__name__], 'WeakFeatureAttention'):
            self.weak_attention = WeakFeatureAttention(c2)

        # Compute fusion dimension
        feat_dim = c2  # Base features
        if use_gradient:
            feat_dim += c2
        if use_texture:
            feat_dim += c2

        # Feature fusion and offset prediction network
        self.fusion_net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(feat_dim, c2 // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(c2 // reduction, c2, 1, bias=False),
            nn.Tanh()  # Tanh output range [-1, 1], suitable for offsets
        )

        # Learnable scaling factor (initially small - more conservative!)
        self.scale = nn.Parameter(torch.tensor(0.001))

        # Initialize weights to zero
        nn.init.constant_(self.fusion_net[-2].weight, 0)

        # Save reconstruction loss
        self.reconstruction_loss = 0.0

    def forward(self, x):
        feat = self.proj(x)

        # Collect physical features
        extra_feats = []

        if self.use_gradient:
            grad_feat = self.grad_extractor(x)
            extra_feats.append(grad_feat)

        if self.use_texture:
            if self.use_reconstruction and hasattr(self, 'texture_branch'):
                # Use reconstruction branch
                reconstructed, texture_feat = self.texture_branch(x)

                # Compute reconstruction loss
                if self.training:
                    target = F.normalize(x, dim=1)
                    recon_target = F.normalize(reconstructed, dim=1)
                    self.reconstruction_loss = F.mse_loss(recon_target, target)
                else:
                    self.reconstruction_loss = 0.0

                extra_feats.append(texture_feat)
            elif hasattr(self, 'texture_extractor'):
                # Traditional approach
                texture_feat = self.texture_extractor(x)
                extra_feats.append(texture_feat)

        # Fuse all features
        if len(extra_feats) > 0:
            fusion_input = torch.cat([feat] + extra_feats, dim=1)
        else:
            fusion_input = feat

        # Predict feature offset
        delta = self.fusion_net(fusion_input)

        # Apply weak feature attention (if enabled)
        if self.use_weak_attention and hasattr(self, 'weak_attention'):
            feat = self.weak_attention(feat)

        # Residual increment: original feature + enhancement offset
        out = feat + self.scale * delta

        return out


class MultiScaleDefectGate(nn.Module):
    """
    Compatibility wrapper - points to the new feature enhancer
    """
    def __init__(self, c1, c2, **kwargs):
        super().__init__()
        self.enhancer = DefectFeatureEnhancer(c1, c2, **kwargs)

    def forward(self, x):
        return self.enhancer(x)


class GatedC3k2(nn.Module):
    """
    C3k2 Module + Defect Feature Enhancer

    Key Improvements:
    1. No longer gating (multiplicative), but feature enhancement (additive)
    2. Physical features fused as auxiliary information into main features
    3. No suppression of weak features (no more x * gate)
    """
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
        gate_mode: str = "enhance"
    ):
        super().__init__()
        from .block import C3k2

        self.use_gate = use_gate
        self.gate_mode = gate_mode

        # Original C3k2 module
        self.c3k2 = C3k2(c1, c2, n, c3k, e, attn, g, shortcut)

        # Defect feature enhancer
        if use_gate:
            if gate_mode == "enhance":
                # Lightweight enhancement (weak feature attention only)
                self.enhancer = DefectFeatureEnhancer(c2, c2, use_gradient=False, use_texture=False)
            elif gate_mode == "full":
                # Full enhancement (gradient + texture)
                self.enhancer = DefectFeatureEnhancer(c2, c2, use_gradient=True, use_texture=True)
                # self.enhancer = DefectFeatureEnhancer(c2, c2, use_gradient=True, use_texture=False)
                # self.enhancer = DefectFeatureEnhancer(c2, c2, use_gradient=False, use_texture=True)
            elif gate_mode == "recon":
                # Reconstruction enhancement (gradient + texture reconstruction)
                self.enhancer = DefectFeatureEnhancer(
                    c2, c2,
                    use_gradient=True, use_texture=True,
                    use_reconstruction=True, use_weak_attention=True
                )
            else:
                raise ValueError(f"Unknown gate_mode: {gate_mode}")

    def forward(self, x):
        feat = self.c3k2(x)
        if self.use_gate and hasattr(self, 'enhancer'):
            feat = self.enhancer(feat)
        return feat
