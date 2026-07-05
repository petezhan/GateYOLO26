# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""
Model task parser with GatedC3k2 integration support.

This file contains the minimal changes needed to integrate GatedC3k2
into the Ultralytics YOLO model parser. Integrate these changes into
ultralytics/nn/tasks.py to enable GatedC3k2 support.
"""

# ──────────────────────────────────────────────
# 1. Add to imports in tasks.py:
# ──────────────────────────────────────────────
#
# from ultralytics.nn.modules import (
#     GatedC3k2,
#     ...
# )

# ──────────────────────────────────────────────
# 2. Add GatedC3k2 to base_modules frozenset:
# ──────────────────────────────────────────────
#
# base_modules = frozenset({
#     GatedC3k2,
#     Classify, Conv, ConvTranspose, GhostConv,
#     Bottleneck, GhostBottleneck, SPP, SPPF,
#     C2fPSA, C2PSA, DWConv, Focus, BottleneckCSP,
#     C1, C2, C2f, C3k2, RepNCSPELAN4, ELAN1,
#     ADown, AConv, SPPELAN, C2fAttn, C3, C3TR,
#     C3Ghost, torch.nn.ConvTranspose2d,
#     DWConvTranspose2d, C3x, RepC3, PSA, SCDown,
#     C2fCIB, A2C2f,
# })

# ──────────────────────────────────────────────
# 3. Add GatedC3k2 to repeat_modules frozenset:
# ──────────────────────────────────────────────
#
# repeat_modules = frozenset({
#     GatedC3k2,
#     BottleneckCSP, C1, C2, C2f, C3k2, C2fAttn,
#     C3, C3TR, C3Ghost, C3x, RepC3, C2fPSA,
#     C2fCIB, C2PSA, A2C2f,
# })

# ──────────────────────────────────────────────
# 4. Add GatedC3k2 parsing logic in the model
#    parsing loop (alongside C3k2):
# ──────────────────────────────────────────────
#
#     if m is C3k2 or m is GatedC3k2:  # for M/L/X sizes
#         legacy = False
#         if scale in "mlx":
#             args[3] = True
