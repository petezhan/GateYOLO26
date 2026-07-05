
"""
Test final optimized version: weak feature attention + texture reconstruction branch
"""
import sys
import torch
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "ultralytics-main"))

print("=" * 60)
print("Testing Final Optimized Version")
print("=" * 60)

from ultralytics.nn.modules.gating import (
    GradientGate,
    TextureReconstructionBranch,
    WeakFeatureAttention,
    DefectFeatureEnhancer,
    GatedC3k2
)

print("\n[1/5] Testing weak feature attention...")
test_x = torch.randn(2, 32, 32, 32)
weak_attn = WeakFeatureAttention(32)
enhanced = weak_attn(test_x)
print(f"Weak feature attention: {enhanced.shape}")

print("\n[2/5] Testing texture reconstruction branch...")
recon_branch = TextureReconstructionBranch(32, 32)
recon, texture_feat = recon_branch(test_x)
print(f"Reconstructed texture: {recon.shape}")
print(f"Texture feature: {texture_feat.shape}")

print("\n[3/5] Testing complete feature enhancer...")
enhancer = DefectFeatureEnhancer(
    32, 32,
    use_gradient=True,
    use_texture=True,
    use_reconstruction=True,
    use_weak_attention=True
)

out = enhancer(test_x)
change_ratio = torch.abs((out - test_x) / test_x).mean().item() * 100
print(f"Complete enhancer: {out.shape}")
print(f"Average feature change ratio: {change_ratio:.4f}%")
print(f"Scale factor: {enhancer.scale.item():.4f}")

print("\n[4/5] Testing GatedC3k2 (recon mode)...")
gated_c3k2 = GatedC3k2(32, 32, use_gate=True, gate_mode='recon')
out = gated_c3k2(test_x)
print(f"recon mode successful")

print("\n[5/5] Testing training mode...")
enhancer.train()
out = enhancer(test_x)
recon_loss = enhancer.reconstruction_loss
print(f"Training mode, reconstruction loss: {recon_loss:.6f}")

print("\n" + "=" * 60)
print("All optimization components passed!")
print("\nOptimization summary:")
print("1. Weak feature attention - makes model focus more on weak features")
print("2. Texture reconstruction branch - forces learning of weak texture features")
print("3. Residual delta - does not suppress any features")
print("4. Initial scale small - does not disturb main network early in training")
print("=" * 60)
