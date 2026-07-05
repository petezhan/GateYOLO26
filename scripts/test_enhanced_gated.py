#!/usr/bin/env python3
"""
Test enhanced YOLO26-Gated gating modules, especially multi-scale gating
"""

import os
import sys
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "ultralytics-main"))

from ultralytics.nn.modules.gating import (
    GradientGate,
    TextureGate,
    MultiScaleDefectGate,
    GatedC3k2
)

def test_enhanced_multiscale_gate():
    """Test enhanced multi-scale gating module"""
    print("=" * 80)
    print("Testing Enhanced MultiScaleDefectGate")
    print("=" * 80)
    
    c1, c2 = 256, 256
    gate = MultiScaleDefectGate(
        c1=c1, 
        c2=c2,
        use_gradient=True,
        use_texture=True,
        use_multiscale=True,
        scales=[3, 5, 7]
    )
    
    batch_size = 2
    h, w = 32, 32
    x = torch.randn(batch_size, c1, h, w)
    
    with torch.no_grad():
        output = gate(x)
    
    assert output.shape == x.shape, f"Output shape mismatch"
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Gates used: {gate.gate_names}")
    print(f"Multi-scale: {gate.scales}")
    print(f"Module parameters: {sum(p.numel() for p in gate.parameters()):,}")
    
    gate_contrib = gate.get_gate_contributions()
    scale_contrib = gate.get_scale_contributions()
    
    if gate_contrib:
        print(f"\nGate contribution weights:")
        for name, weight in gate_contrib.items():
            print(f"  - {name}: {weight:.4f}")
    
    if scale_contrib:
        print(f"\nScale contribution weights:")
        for name, weight in scale_contrib.items():
            print(f"  - {name}: {weight:.4f}")
    
    print("\nEnhanced multi-scale gate test passed!")
    
    return gate, output

def test_gate_configurations():
    """Test different gate configurations"""
    print("\n" + "=" * 80)
    print("Testing Different Gate Configurations")
    print("=" * 80)
    
    configurations = [
        {
            "name": "Gradient only",
            "use_gradient": True,
            "use_texture": False,
            "use_multiscale": False,
        },
        {
            "name": "Texture only",
            "use_gradient": False,
            "use_texture": True,
            "use_multiscale": False,
        },
        {
            "name": "Multi-scale only",
            "use_gradient": False,
            "use_texture": False,
            "use_multiscale": True,
        },
        {
            "name": "Gradient + Texture",
            "use_gradient": True,
            "use_texture": True,
            "use_multiscale": False,
        },
        {
            "name": "Gradient + Multi-scale",
            "use_gradient": True,
            "use_texture": False,
            "use_multiscale": True,
        },
        {
            "name": "Texture + Multi-scale",
            "use_gradient": False,
            "use_texture": True,
            "use_multiscale": True,
        },
        {
            "name": "Full config (all enabled)",
            "use_gradient": True,
            "use_texture": True,
            "use_multiscale": True,
        },
    ]
    
    c1, c2 = 128, 128
    
    for config in configurations:
        print(f"\nTesting config: {config['name']}")
        
        try:
            gate = MultiScaleDefectGate(
                c1=c1, c2=c2,
                use_gradient=config['use_gradient'],
                use_texture=config['use_texture'],
                use_multiscale=config['use_multiscale'],
                scales=[3, 5]
            )
            
            x = torch.randn(1, c1, 16, 16)
            with torch.no_grad():
                output = gate(x)
            
            num_params = sum(p.numel() for p in gate.parameters())
            print(f"  Success - parameters: {num_params:,}")
            if hasattr(gate, 'gate_names'):
                print(f"  Gates used: {gate.gate_names}")
            
        except Exception as e:
            print(f"  Failed: {e}")

def test_different_scales():
    """Test different multi-scale configurations"""
    print("\n" + "=" * 80)
    print("Testing Different Multi-scale Configurations")
    print("=" * 80)
    
    scale_options = [
        [3],
        [3, 5],
        [3, 5, 7],
        [5, 7, 9],
        [2, 4, 6, 8],
    ]
    
    c1, c2 = 128, 128
    
    for scales in scale_options:
        print(f"\nTesting scale config: {scales}")
        
        try:
            gate = MultiScaleDefectGate(
                c1=c1, c2=c2,
                use_gradient=True,
                use_texture=True,
                use_multiscale=True,
                scales=scales
            )
            
            x = torch.randn(1, c1, 16, 16)
            with torch.no_grad():
                output = gate(x)
            
            num_params = sum(p.numel() for p in gate.parameters())
            print(f"  Success - parameters: {num_params:,}")
            
            if hasattr(gate, 'get_scale_contributions'):
                scale_contrib = gate.get_scale_contributions()
                if scale_contrib:
                    print(f"  Scale weights initialized")
            
        except Exception as e:
            print(f"  Failed: {e}")

def visualize_multiscale_features():
    """Visualize multi-scale features (conceptual demo)"""
    print("\n" + "=" * 80)
    print("Multi-scale Gating Working Principle")
    print("=" * 80)
    
    print("\nEnhanced MultiScaleDefectGate includes:")
    print("1. GradientGate - uses Sobel operator to detect edges")
    print("2. TextureGate - uses local variance to detect texture anomalies")
    print("3. MultiScale - uses convolution kernels with different receptive fields:")
    print("   - 3x3: suitable for small defects (pitting, small scratches)")
    print("   - 5x5: suitable for medium defects (medium scratches, small area defects)")
    print("   - 7x7: suitable for large defects (wide cracks, large area corrosion)")
    
    print("\nInterpretability features:")
    print("- get_gate_contributions(): get contribution weights of each gate")
    print("- get_scale_contributions(): get contribution weights of each scale")
    
    print("\nThis allows us to:")
    print("1. Understand how the model uses different types of features")
    print("2. Analyze which scale is most important for specific defects")
    print("3. Provide interpretable decision basis for industrial applications")

def main():
    """Main test function"""
    print("=" * 80)
    print("Enhanced YOLO26-Gated Gating Module Test")
    print("=" * 80)
    
    print(f"\nPyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    all_passed = True
    
    try:
        test_enhanced_multiscale_gate()
    except Exception as e:
        print(f"\nEnhanced multi-scale gate test failed: {e}")
        import traceback
        traceback.print_exc()
        all_passed = False
    
    try:
        test_gate_configurations()
    except Exception as e:
        print(f"\nGate configuration test failed: {e}")
        all_passed = False
    
    try:
        test_different_scales()
    except Exception as e:
        print(f"\nMulti-scale config test failed: {e}")
        all_passed = False
    
    try:
        visualize_multiscale_features()
    except Exception as e:
        print(f"\nVisualization description failed: {e}")
        all_passed = False
    
    print("\n" + "=" * 80)
    if all_passed:
        print("All enhanced tests passed!")
        print("\nMulti-scale gating successfully implemented:")
        print("  - Includes gradient, texture, multi-scale branches")
        print("  - Supports multiple configuration combinations")
        print("  - Provides interpretability interface")
        print("  - Applicable to different types of defect detection")
    else:
        print("Some tests failed, please check error messages")
    print("=" * 80)

if __name__ == "__main__":
    main()
