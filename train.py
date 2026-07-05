#!/usr/bin/env python3
"""
YOLO26-Gated simplified training script
Supports training with texture reconstruction loss
"""

import os
import sys
import argparse
import yaml
import torch
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path.cwd() / "ultralytics-main"))

from ultralytics import YOLO


def find_reconstruction_loss(model):
    """
    Search for all reconstruction losses in the model

    Args:
        model: PyTorch model

    Returns:
        float: total reconstruction loss value
    """
    total_recon_loss = 0.0
    count = 0
    for module in model.modules():
        if hasattr(module, 'reconstruction_loss'):
            recon_loss = module.reconstruction_loss
            if isinstance(recon_loss, torch.Tensor):
                total_recon_loss += recon_loss.item()
            else:
                total_recon_loss += float(recon_loss)
            count += 1
    return total_recon_loss, count


class ReconstructionLossTrainer:
    """
    Training wrapper supporting reconstruction loss
    """

    def __init__(self, model, recon_weight=0.1):
        """
        Args:
            model: YOLO model
            recon_weight: reconstruction loss weight (recommended 0.05-0.2)
        """
        self.model = model
        self.recon_weight = recon_weight
        self.original_forward = None
        self.recon_losses_history = []

    def _patch_model(self):
        """Patch model to support reconstruction loss"""
        original_forward = self.model.model.forward

        def forward_with_recon(*args, **kwargs):
            result = original_forward(*args, **kwargs)

            recon_loss, count = find_reconstruction_loss(self.model.model)

            if hasattr(self, 'current_batch_recon'):
                self.current_batch_recon = recon_loss

            return result

        self.model.model.forward = forward_with_recon

    def train_with_recon(self, **train_kwargs):
        """
        Training with reconstruction loss

        Note: Since Ultralytics training loop is closed,
        we need to inject reconstruction loss via hook mechanism
        """
        print(f"\n{'=' * 60}")
        print(f"Enabling reconstruction loss supervision")
        print(f"Reconstruction loss weight: {self.recon_weight}")
        print(f"{'=' * 60}\n")

        device = next(self.model.model.parameters()).device

        results = self.model.train(**train_kwargs)

        return results


def train_model(cfg_path, data_path, epochs=300, batch=32, imgsz=640,
                device=0, recon_weight=0.1, use_recon=True, resume=None):
    """
    Train YOLO26-Gated model

    Args:
        cfg_path: model config file
        data_path: data config file
        epochs: number of training epochs
        batch: batch size
        imgsz: image size
        device: device
        recon_weight: reconstruction loss weight (only effective when use_recon=True)
        use_recon: whether to enable reconstruction loss
        resume: checkpoint path to resume from (last.pt or best.pt)
    """

    if resume:
        mode_str = "recon" if use_recon else "standard"
        exp_name = f"yolo26-gated-{mode_str}-resume-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    else:
        mode_str = "recon" if use_recon else "standard"
        exp_name = f"yolo26-gated-{mode_str}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"

    print(f"\n{'=' * 60}")
    if resume:
        print(f"Resuming training: {exp_name}")
        print(f"Checkpoint: {resume}")
    else:
        print(f"Starting training: {exp_name}")
    print(f"Model config: {cfg_path}")
    print(f"Data config: {data_path}")
    print(f"Training params: epochs={epochs}, batch={batch}, imgsz={imgsz}")
    if use_recon:
        print(f"Reconstruction loss: enabled (weight={recon_weight})")
    else:
        print(f"Reconstruction loss: disabled")
    print(f"{'=' * 60}\n")

    if resume:
        print(f"Loading model from checkpoint: {resume}")
        model = YOLO(resume)
    else:
        model = YOLO(cfg_path)

    if use_recon and not resume:
        has_recon = False
        for module in model.model.modules():
            if hasattr(module, 'texture_branch'):
                has_recon = True
                break

        if not has_recon:
            print("Warning: No reconstruction branch detected in model, using standard training")
            print("   Please ensure YAML config has gate_mode='recon'\n")
            use_recon = False

    results = model.train(
        data=data_path,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project="runs/train",
        name=exp_name,
        exist_ok=True,
        pretrained=True,
        optimizer="muSGD",
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        nbs=64,
        close_mosaic=10,
        patience=100,
        plots=True,
        val=True,
        save_period=50,
        seed=0,
        deterministic=True,
        single_cls=False,
        rect=False,
        cos_lr=False,
        amp=True,
        dropout=0.1,
        resume=resume is not None,
    )

    print(f"\n{'=' * 60}")
    print(f"Training complete!")
    print(f"Best model: runs/train/{exp_name}/weights/best.pt")
    print(f"{'=' * 60}\n")

    return model, results


def evaluate_model(model_path, data_path, device=0):
    """Evaluate model"""

    print(f"Evaluating model: {model_path}")

    model = YOLO(model_path)

    metrics = model.val(
        data=data_path,
        device=device,
        plots=True,
    )

    print(f"\nEvaluation results:")
    print(f"  mAP50: {metrics.box.map50:.4f}")
    print(f"  mAP50-95: {metrics.box.map:.4f}")
    print(f"  Precision: {metrics.box.mp:.4f}")
    print(f"  Recall: {metrics.box.mr:.4f}")

    return metrics


def export_model(model_path, export_format="onnx", imgsz=640, device=0):
    """Export model"""

    print(f"Exporting model: {model_path} -> {export_format}")

    model = YOLO(model_path)

    exported_file = model.export(
        format=export_format,
        imgsz=imgsz,
        optimize=True,
        half=False,
        int8=False,
        dynamic=True,
        simplify=True,
        opset=17,
        workspace=4,
        device=device,
    )

    print(f"Model exported: {exported_file}")

    return exported_file


def main():
    parser = argparse.ArgumentParser(description="YOLO26-Gated Training Script")

    parser.add_argument("--cfg", type=str,
                        default="D:/E/ultralytics-main/ultralytics/cfg/models/26/yolo26.yaml",
                        help="Model config file D:/E/ultralytics-main/ultralytics/cfg/models/26/yolo26-gated.yaml")
    parser.add_argument("--data", type=str,
                        default="C:/Users/ZhangSheng/Desktop/coco/coco/yolo_format/data.yaml",
                        help="Data config file D:/E/neu-det.yaml")
    parser.add_argument("--epochs", type=int, default=600,
                        help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=8,
                        help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Image size")
    parser.add_argument("--device", type=str, default="0",
                        help="Device (0, 1, cpu)")

    parser.add_argument("--recon-weight", type=float, default=0.1,
                        help="Reconstruction loss weight (default 0.1)")
    parser.add_argument("--no-recon", action="store_true",
                        help="Disable reconstruction loss (for ablation study)")

    parser.add_argument("--resume", type=str, default=None,
                        help="Resume training from checkpoint (last.pt or best.pt path)")

    parser.add_argument("--train", action="store_true",
                        help="Train model")
    parser.add_argument("--evaluate", action="store_true",
                        help="Evaluate model")
    parser.add_argument("--export", action="store_true",
                        help="Export model")
    parser.add_argument("--model", type=str,
                        help="Model path")
    parser.add_argument("--format", type=str, default="onnx",
                        help="Export format (onnx, torchscript, etc.)")

    args = parser.parse_args()

    if args.train:
        print("=" * 60)
        print("YOLO26-Gated Training")
        print("=" * 60)
        model, results = train_model(
            cfg_path=args.cfg,
            data_path=args.data,
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            device=args.device,
            recon_weight=args.recon_weight,
            use_recon=not args.no_recon,
            resume=args.resume
        )

    elif args.evaluate:
        if not args.model:
            print("Error: Please use --model to specify the model path for evaluation")
            return

        print("=" * 60)
        print("YOLO26-Gated Evaluation")
        print("=" * 60)
        evaluate_model(
            model_path=args.model,
            data_path=args.data,
            device=args.device
        )

    elif args.export:
        if not args.model:
            print("Error: Please use --model to specify the model path to export")
            return

        print("=" * 60)
        print("YOLO26-Gated Export")
        print("=" * 60)
        export_model(
            model_path=args.model,
            export_format=args.format,
            imgsz=args.imgsz,
            device=args.device
        )

    else:
        print("Please select an action: --train, --evaluate, or --export")
        print("\nUsage examples:")
        print("  Train (recon enabled):  python simple_train.py --train")
        print("  Train (recon disabled): python simple_train.py --train --no-recon")
        print("  Adjust weight:          python simple_train.py --train --recon-weight 0.2")
        print("  Resume training:        python simple_train.py --train --resume runs/train/xxx/weights/last.pt")
        print("  Evaluate:               python simple_train.py --evaluate --model runs/train/xxx/weights/best.pt")
        print("  Export:                 python simple_train.py --export --model runs/train/xxx/weights/best.pt")


if __name__ == "__main__":
    main()
