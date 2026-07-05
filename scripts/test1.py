"""
Quick test of current gating modules
"""
import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "ultralytics-main"))

print("=" * 60)
print("Quick Test of Gating Modules")
print("=" * 60)

print("\n[1/5] Import check...")
try:
    from ultralytics.nn.modules.gating import (
        GatedC3k2,
        MultiScaleDefectGate,
        SimpleDefectGate
    )
    print("Import successful")
except Exception as e:
    print(f"Import failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n[2/5] Testing simple gate...")
try:
    test_x = torch.randn(2, 32, 32, 32)
    simple_gate = SimpleDefectGate(32, 32)
    out = simple_gate(test_x)
    
    change_ratio = torch.abs((out - test_x) / test_x).mean().item() * 100
    print(f"Simple gate test passed: {out.shape}")
    print(f"   Average change ratio: {change_ratio:.2f}% (should be small)")
except Exception as e:
    print(f"Simple gate test failed: {e}")

print("\n[3/5] Testing multi-scale gate (default config)...")
try:
    test_x = torch.randn(2, 32, 32, 32)
    gate = MultiScaleDefectGate(32, 32)
    out = gate(test_x)
    
    change_ratio = torch.abs((out - test_x) / test_x).mean().item() * 100
    print(f"Multi-scale gate test passed: {out.shape}")
    print(f"   Average change ratio: {change_ratio:.2f}% (should be small)")
except Exception as e:
    print(f"Multi-scale gate test failed: {e}")

print("\n[4/5] Testing GatedC3k2 (default config)...")
try:
    test_x = torch.randn(2, 32, 32, 32)
    gated_c3k2 = GatedC3k2(32, 32, use_gate=True)
    out = gated_c3k2(test_x)
    
    change_ratio = torch.abs((out - test_x) / test_x).mean().item() * 100
    print(f"GatedC3k2 test passed: {out.shape}")
    print(f"   Average change ratio: {change_ratio:.2f}% (should be small)")
except Exception as e:
    print(f"GatedC3k2 test failed: {e}")
    import traceback
    traceback.print_exc()

print("\n[5/5] Testing different gate modes...")
for mode in ["simple", "gradient", "full"]:
    try:
        gated_c3k2 = GatedC3k2(32, 32, use_gate=True, gate_mode=mode)
        out = gated_c3k2(test_x)
        print(f"Mode {mode} test passed")
    except Exception as e:
        print(f"Mode {mode} test failed: {e}")

print("\n" + "=" * 60)
print("All tests complete!")
print("\nCurrent config summary:")
print("- Default uses simple gate")
print("- Physical gates are off by default")
print("- Gate range: 0.9~1.1 (conservative)")
print("- Goal: first verify it's not worse than baseline")
print("=" * 60)
