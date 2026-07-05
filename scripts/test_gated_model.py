
"""
Test script for YOLO26-Gated model.
This script verifies that the gated model can be loaded and forward pass works.
"""

import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

print("=" * 60)
print("Testing YOLO26-Gated Model")
print("=" * 60)

print("\n[1/5] Testing module imports...")
try:
    from ultralytics.nn.modules import (
        GradientGate,
        TextureGate,
        MultiScaleDefectGate,
        GatedC3k2,
    )
    print("  All gating modules imported successfully!")
except Exception as e:
    print(f"  Failed to import gating modules: {e}")
    sys.exit(1)

print("\n[2/5] Testing individual gating modules...")
try:
    B, C, H, W = 1, 64, 64, 64
    x = torch.randn(B, C, H, W)
    
    grad_gate = GradientGate(C, C)
    out_grad = grad_gate(x)
    print(f"  GradientGate works, output shape: {out_grad.shape}")
    
    texture_gate = TextureGate(C, C)
    out_texture = texture_gate(x)
    print(f"  TextureGate works, output shape: {out_texture.shape}")
    
    ms_gate = MultiScaleDefectGate(C, C)
    out_ms = ms_gate(x)
    print(f"  MultiScaleDefectGate works, output shape: {out_ms.shape}")
    
    gated_c3k2 = GatedC3k2(C, C * 2, n=1)
    out_gated = gated_c3k2(x)
    print(f"  GatedC3k2 works, output shape: {out_gated.shape}")
    
except Exception as e:
    print(f"  Gating modules test failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n[3/5] Testing Ultralytics YOLO import...")
try:
    from ultralytics import YOLO
    from ultralytics.nn.tasks import parse_model, yaml_model_load
    print("  Ultralytics YOLO imported successfully!")
except Exception as e:
    print(f"  Failed to import Ultralytics: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n[4/5] Testing YOLO26-Gated config parsing...")
try:
    config_path = Path("ultralytics/cfg/models/26/yolo26-gated.yaml")
    if not config_path.exists():
        print(f"  Config file not found: {config_path}")
        sys.exit(1)
    
    cfg = yaml_model_load(str(config_path))
    print(f"  Config loaded successfully, nc={cfg['nc']}")
    
    model, save_list = parse_model(cfg, ch=3, verbose=False)
    print(f"  Model parsed successfully! Number of layers: {len(model)}")
    print(f"  Save list: {save_list}")
    
except Exception as e:
    print(f"  Config parsing failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n[5/5] Testing YOLO model creation...")
try:
    model = YOLO("ultralytics/cfg/models/26/yolo26-gated.yaml")
    print("  YOLO model created successfully!")
    
    dummy_input = torch.randn(1, 3, 640, 640)
    model.model.eval()
    with torch.no_grad():
        output = model.model(dummy_input)
    print(f"  Forward pass successful!")
    
except Exception as e:
    print(f"  Model creation failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 60)
print("All tests passed! YOLO26-Gated is ready to use.")
print("=" * 60)
print("\nNext steps:")
print("1. Prepare your dataset (refer to YOLO26_GATED_README.md)")
print("2. Train the model: yolo detect train model=yolo26-gated.yaml data=your_data.yaml")
print("3. Validate the model: yolo detect val model=path/to/weights.pt")
