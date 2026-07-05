
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""
缺陷特征增强模块 - 从门控本质重新设计

核心改进：
1. 不是"抑制弱特征"（乘法门控的问题）
2. 而是"增强缺陷特征"（加法/偏移方式）
3. 物理特征作为辅助信息，融合进主特征
"""

import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

from .conv import Conv


class GradientGate(nn.Module):
    """
    梯度特征提取器 - 保留物理可解释性
    
    注意：不再输出门控权重，而是输出梯度特征！
    """
    def __init__(self, c1: int, c2: int):
        super().__init__()
        self.c1 = c1
        self.c2 = c2
        
        # Sobel算子（固定权重）
        self.sobel_x = nn.Conv2d(c1, c1, 3, 1, 1, groups=c1, bias=False)
        self.sobel_y = nn.Conv2d(c1, c1, 3, 1, 1, groups=c1, bias=False)
        
        # 初始化Sobel核
        sobel_kernel = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        self.sobel_x.weight.data.copy_(sobel_kernel.view(1, 1, 3, 3).repeat(c1, 1, 1, 1))
        self.sobel_y.weight.data.copy_(sobel_kernel.t().view(1, 1, 3, 3).repeat(c1, 1, 1, 1))
        
        # 冻结Sobel算子
        for param in self.sobel_x.parameters():
            param.requires_grad = False
        for param in self.sobel_y.parameters():
            param.requires_grad = False
        
        # 梯度特征融合层
        self.grad_fusion = Conv(c1 * 2, c2, 1)
    
    def forward(self, x):
        # 计算梯度
        grad_x = torch.abs(self.sobel_x(x))
        grad_y = torch.abs(self.sobel_y(x))
        
        # 拼接梯度特征
        grad_feat = torch.cat([grad_x, grad_y], dim=1)
        grad_feat = self.grad_fusion(grad_feat)
        
        return grad_feat


class WeakFeatureAttention(nn.Module):
    """
    弱特征注意力模块 - 让模型更关注弱特征
    
    思想：根据特征的绝对值大小，给弱特征更多权重
    """
    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        
        # 学习一个从特征幅度到权重的映射
        self.attention_net = nn.Sequential(
            nn.Conv2d(1, channels // 4, 1),
            nn.ReLU(),
            nn.Conv2d(channels // 4, channels, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        # 计算特征的绝对值（代表强弱）
        x_magnitude = torch.abs(x)
        
        # 全局平均池化（每个通道的平均幅度）
        channel_magnitude = x_magnitude.mean(dim=1, keepdim=True)
        
        # 学习注意力权重：幅度越小 → 权重越大
        reversed_magnitude = 1.0 / (channel_magnitude + 1e-6)
        normalized_reversed = reversed_magnitude / (reversed_magnitude.max() + 1e-6)
        
        # 学习注意力
        attention = self.attention_net(normalized_reversed)
        
        # 应用注意力到原特征
        enhanced = x * (1.0 + attention)
        
        return enhanced


class TextureReconstructionBranch(nn.Module):
    """
    纹理重建分支 - 关键改进！
    
    思想：通过重建纹理，强制模型学习弱纹理特征
    结构：输入特征 → 编码器 → 瓶颈 → 解码器 → 重建纹理
    """
    def __init__(self, c1: int, c2: int, bottleneck_ratio: int = 8):
        super().__init__()
        self.c1 = c1
        self.c2 = c2
        
        # 编码器 - 下采样提取纹理特征
        self.encoder = nn.Sequential(
            Conv(c1, c1 // 2, 3, 2, 1),  # 1/2
            Conv(c1 // 2, c1 // bottleneck_ratio, 3, 2, 1),  # 1/4
        )
        
        # 瓶颈层 - 学习纹理的关键表示
        self.bottleneck = nn.Sequential(
            Conv(c1 // bottleneck_ratio, c1 // bottleneck_ratio, 3, 1, 1),
            nn.ReLU(),
            Conv(c1 // bottleneck_ratio, c1 // bottleneck_ratio, 3, 1, 1),
        )
        
        # 解码器 - 上采样重建纹理
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(c1 // bottleneck_ratio, c1 // 2, 2, 2),
            Conv(c1 // 2, c1 // 2, 3, 1, 1),
            nn.ConvTranspose2d(c1 // 2, c2, 2, 2),
            Conv(c2, c2, 3, 1, 1),
            nn.Sigmoid(),  # 归一化到[0,1]
        )
        
        # 纹理特征投影层（用于融合）
        self.texture_proj = Conv(c1, c2, 1)
    
    def forward(self, x):
        """
        返回：
        1. 重建的纹理（用于监督学习）
        2. 学习到的纹理特征（用于融合）
        """
        # 编码
        encoded = self.encoder(x)
        
        # 瓶颈
        bottleneck_feat = self.bottleneck(encoded)
        
        # 解码重建
        reconstructed = self.decoder(bottleneck_feat)
        
        # 提取纹理特征用于融合
        texture_feat = self.texture_proj(x)
        
        return reconstructed, texture_feat


class TextureGate(nn.Module):
    """
    纹理特征提取器 - 保留物理可解释性
    
    输出纹理特征，而不是门控权重
    """
    def __init__(self, c1: int, c2: int):
        super().__init__()
        self.c1 = c1
        self.c2 = c2
        
        # 多尺度纹理分析
        self.unfold3 = nn.Unfold(kernel_size=3, padding=1)
        self.unfold5 = nn.Unfold(kernel_size=5, padding=2)
        
        # 纹理特征融合
        self.texture_fusion = nn.Sequential(
            Conv(c1 * 2, c2 // 2, 1),
            Conv(c2 // 2, c2, 1)
        )
    
    def forward(self, x):
        B, C, H, W = x.shape
        
        # 计算多尺度纹理方差
        def get_texture(unfold, k):
            unfolded = unfold(x).view(B, C, k*k, H, W)
            mean_val = unfolded.mean(dim=2, keepdim=True)
            var_val = ((unfolded - mean_val) ** 2).mean(dim=2)
            return var_val
        
        texture3 = get_texture(self.unfold3, 3)
        texture5 = get_texture(self.unfold5, 5)
        
        # 拼接纹理特征
        texture_feat = torch.cat([texture3, texture5], dim=1)
        texture_feat = self.texture_fusion(texture_feat)
        
        return texture_feat


class DefectFeatureEnhancer(nn.Module):
    """
    优化版缺陷特征增强器
    
    关键改进：
    1. 弱特征注意力模块
    2. 纹理重建分支（带重建损失）
    3. 保持残差增量结构
    """
    
    def __init__(
        self,
        c1: int,
        c2: int,
        use_gradient: bool = True,
        use_texture: bool = True,
        use_reconstruction: bool = True,  # 新增：是否用纹理重建
        use_weak_attention: bool = True,  # 新增：是否用弱特征注意力
        reduction: int = 16
    ):
        super().__init__()
        self.use_gradient = use_gradient
        self.use_texture = use_texture
        self.use_reconstruction = use_reconstruction
        self.use_weak_attention = use_weak_attention
        
        # 特征投影
        self.proj = Conv(c1, c2, 1) if c1 != c2 else nn.Identity()
        
        # 物理特征提取器
        self.grad_extractor = GradientGate(c1, c2) if use_gradient else None
        
        if use_texture:
            if use_reconstruction and hasattr(sys.modules[__name__], 'TextureReconstructionBranch'):
                # 使用重建分支
                self.texture_branch = TextureReconstructionBranch(c1, c2)
            else:
                # 使用传统纹理门控
                self.texture_extractor = TextureGate(c1, c2)
        
        # 弱特征注意力
        if use_weak_attention and hasattr(sys.modules[__name__], 'WeakFeatureAttention'):
            self.weak_attention = WeakFeatureAttention(c2)
        
        # 计算融合维度
        feat_dim = c2  # 基础特征
        if use_gradient:
            feat_dim += c2
        if use_texture:
            feat_dim += c2
        
        # 特征融合与偏移预测网络
        self.fusion_net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(feat_dim, c2 // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(c2 // reduction, c2, 1, bias=False),
            nn.Tanh()  # Tanh输出范围 [-1, 1]，适合做偏移
        )
        
        # 可学习的缩放因子（初始很小 - 更保守！）
        self.scale = nn.Parameter(torch.tensor(0.001))
        
        # 初始化权重为0
        nn.init.constant_(self.fusion_net[-2].weight, 0)
        
        # 保存重建损失
        self.reconstruction_loss = 0.0
    
    def forward(self, x):
        feat = self.proj(x)
        
        # 收集物理特征
        extra_feats = []
        
        if self.use_gradient:
            grad_feat = self.grad_extractor(x)
            extra_feats.append(grad_feat)
        
        if self.use_texture:
            if self.use_reconstruction and hasattr(self, 'texture_branch'):
                # 使用重建分支
                reconstructed, texture_feat = self.texture_branch(x)
                
                # 计算重建损失
                if self.training:
                    target = F.normalize(x, dim=1)
                    recon_target = F.normalize(reconstructed, dim=1)
                    self.reconstruction_loss = F.mse_loss(recon_target, target)
                else:
                    self.reconstruction_loss = 0.0
                
                extra_feats.append(texture_feat)
            elif hasattr(self, 'texture_extractor'):
                # 传统方式
                texture_feat = self.texture_extractor(x)
                extra_feats.append(texture_feat)
        
        # 融合所有特征
        if len(extra_feats) > 0:
            fusion_input = torch.cat([feat] + extra_feats, dim=1)
        else:
            fusion_input = feat
        
        # 预测特征偏移量
        delta = self.fusion_net(fusion_input)
        
        # 应用弱特征注意力（如果启用）
        if self.use_weak_attention and hasattr(self, 'weak_attention'):
            feat = self.weak_attention(feat)
        
        # 残差增量：原始特征 + 增强偏移
        out = feat + self.scale * delta
        
        return out


class MultiScaleDefectGate(nn.Module):
    """
    兼容性保留 - 指向新的特征增强器
    """
    def __init__(self, c1, c2, **kwargs):
        super().__init__()
        self.enhancer = DefectFeatureEnhancer(c1, c2, **kwargs)
    
    def forward(self, x):
        return self.enhancer(x)


class GatedC3k2(nn.Module):
    """
    C3k2模块 + 缺陷特征增强器
    
    关键改进：
    1. 不再是门控（乘法），而是特征增强（加法）
    2. 物理特征作为辅助信息融合进主特征
    3. 不会抑制弱特征（不再有x * gate）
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
        gate_mode: str = "enhance"  # "none", "enhance", "full", "recon"
    ):
        super().__init__()
        from .block import C3k2
        
        self.use_gate = use_gate
        self.gate_mode = gate_mode
        
        # Original C3k2 module
        self.c3k2 = C3k2(c1, c2, n, c3k, e, attn, g, shortcut)
        
        # 缺陷特征增强器
        if use_gate:
            if gate_mode == "enhance":
                # 轻量增强（弱特征注意力）
                self.enhancer = DefectFeatureEnhancer(c2, c2, use_gradient=False, use_texture=False)
            elif gate_mode == "full":
                # 完整增强（梯度 + 纹理）
                self.enhancer = DefectFeatureEnhancer(c2, c2, use_gradient=True, use_texture=True)
                # self.enhancer = DefectFeatureEnhancer(c2, c2, use_gradient=True, use_texture=False)
                # self.enhancer = DefectFeatureEnhancer(c2, c2, use_gradient=False, use_texture=True)
            elif gate_mode == "recon":
                # 重建增强（梯度 + 纹理重建）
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
