#!/usr/bin/env python3
"""
Test YOLO26-Gated gating modules
"""

import os
import sys
import torch
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "ultralytics-main"))

from ultralytics.nn.modules.gating import (
    GradientGate,
    TextureGate,
    MultiScaleDefectGate,
    GatedC3k2
)

def test_gradient_gate():
    """Test gradient gating module"""
    print("=" * 60)
    print("Testing GradientGate")
    print("=" * 60)
    
    c1, c2 = 256, 256
    gate = GradientGate(c1=c1, c2=c2)
    
    batch_size = 2
    h, w = 32, 32
    x = torch.randn(batch_size, c1, h, w)
    
    with torch.no_grad():
        gating_weights = gate(x)
    
    assert gating_weights.shape == (batch_size, c2, h, w), f"Output shape mismatch"
    
    print(f"Input shape: {x.shape}")
    print(f"Gate weight shape: {gating_weights.shape}")
    print(f"Gate weight range: [{gating_weights.min():.4f}, {gating_weights.max():.4f}]")
    print("Gradient gate test passed!")
    
    return gate, gating_weights

def test_texture_gate():
    """Test texture gating module"""
    print("\n" + "=" * 60)
    print("Testing TextureGate")
    print("=" * 60)
    
    c1, c2 = 256, 256
    gate = TextureGate(c1=c1, c2=c2)
    
    batch_size = 2
    h, w = 32, 32
    x = torch.randn(batch_size, c1, h, w)
    
    with torch.no_grad():
        gating_weights = gate(x)
    
    assert gating_weights.shape == (batch_size, c2, h, w), f"Output shape mismatch"
    
    print(f"Input shape: {x.shape}")
    print(f"Gate weight shape: {gating_weights.shape}")
    print(f"Gate weight range: [{gating_weights.min():.4f}, {gating_weights.max():.4f}]")
    print("Texture gate test passed!")
    
    return gate, gating_weights

def test_multiscale_gate():
    """Test multi-scale gating module"""
    print("\n" + "=" * 60)
    print("Testing MultiScaleDefectGate")
    print("=" * 60)
    
    c1, c2 = 256, 256
    gate = MultiScaleDefectGate(c1=c1, c2=c2)
    
    batch_size = 2
    h, w = 32, 32
    x = torch.randn(batch_size, c1, h, w)
    
    with torch.no_grad():
        output = gate(x)
    
    assert output.shape == x.shape, f"Output shape mismatch"
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Module parameters: {sum(p.numel() for p in gate.parameters()):,}")
    print("Multi-scale gate test passed!")
    
    return gate, output

def test_gated_c3k2():
    """Test gated C3k2 module"""
    print("\n" + "=" * 60)
    print("Testing GatedC3k2")
    print("=" * 60)
    
    c1, c2 = 256, 256
    n = 1
    e = 0.5
    module = GatedC3k2(c1=c1, c2=c2, n=n, e=e)
    
    batch_size = 2
    h, w = 32, 32
    x = torch.randn(batch_size, c1, h, w)
    
    with torch.no_grad():
        output = module(x)
    
    expected_shape = (batch_size, c2, h, w)
    assert output.shape == expected_shape, f"Output shape mismatch"
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Module parameters: {sum(p.numel() for p in module.parameters()):,}")
    print("Gated C3k2 test passed!")
    
    return module, output

def check_model_configs():
    """Check model config files"""
    print("\n" + "=" * 60)
    print("Checking Model Config Files")
    print("=" * 60)
    
    config_dir = Path("ultralytics/cfg/models/26/")
    config_files = []
    
    if config_dir.exists():
        config_files = list(config_dir.glob("*.yaml"))
        print(f"Config directory: {config_dir}")
        print(f"Found {len(config_files)} config files:")
        
        for f in config_files:
            print(f"  - {f.name}")
    else:
        print(f"Config directory does not exist: {config_dir}")
    
    return config_files

def main():
    """Main test function"""
    print("=" * 60)
    print("YOLO26-Gated Gating Module Test")
    print("=" * 60)
    
    print(f"\nPyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
    
    all_passed = True
    
    try:
        test_gradient_gate()
    except Exception as e:
        print(f"Gradient gate test failed: {e}")
        import traceback
        traceback.print_exc()
        all_passed = False
    
    try:
        test_texture_gate()
    except Exception as e:
        print(f"Texture gate test failed: {e}")
        import traceback
        traceback.print_exc()
        all_passed = False
    
    try:
        test_multiscale_gate()
    except Exception as e:
        print(f"Multi-scale gate test failed: {e}")
        import traceback
        traceback.print_exc()
        all_passed = False
    
    try:
        test_gated_c3k2()
    except Exception as e:
        print(f"Gated C3k2 test failed: {e}")
        import traceback
        traceback.print_exc()
        all_passed = False
    
    try:
        check_model_configs()
    except Exception as e:
        print(f"Config file check failed: {e}")
        all_passed = False
    
    print("\n" + "=" * 60)
    if all_passed:
        print("All tests passed!")
    else:
        print("Some tests failed, please check error messages")
    print("=" * 60)
    
    print("\nUsage instructions:")
    print("1. Ensure model config file is created")
    print("2. Run python dataset_preparation.py to generate test data")
    print("3. Run python simple_train.py --train to start training")

if __name__ == "__main__":
    main()
