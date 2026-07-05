#!/usr/bin/env python3
"""
YOLO26-Gated model training script
Supports complete training pipeline and experiment validation
"""

import os
import sys
import argparse
import yaml
import torch
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from datetime import datetime

sys.path.insert(0, str(Path.cwd() / "ultralytics-main"))

from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.utils import LOGGER, colorstr, emojis

class YOLO26GatedTrainer:
    """YOLO26-Gated model trainer"""
    
    def __init__(self, cfg_path: str, data_path: str, project_dir: str = "runs/train"):
        """
        Initialize trainer
        
        Args:
            cfg_path: model config file path
            data_path: data config file path
            project_dir: project save directory
        """
        self.cfg_path = cfg_path
        self.data_path = data_path
        self.project_dir = Path(project_dir)
        
        self.exp_name = f"yolo26-gated-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        self.exp_dir = self.project_dir / self.exp_name
        self.exp_dir.mkdir(parents=True, exist_ok=True)
        
        self.save_config()
        
        self.args = {
            "model": cfg_path,
            "data": data_path,
            "epochs": 300,
            "imgsz": 640,
            "batch": 32,
            "workers": 8,
            "device": 0 if torch.cuda.is_available() else "cpu",
            "project": str(self.project_dir),
            "name": self.exp_name,
            "exist_ok": True,
            "pretrained": True,
            "optimizer": "SGD",
            "lr0": 0.01,
            "lrf": 0.01,
            "momentum": 0.937,
            "weight_decay": 0.0005,
            "warmup_epochs": 3.0,
            "warmup_momentum": 0.8,
            "warmup_bias_lr": 0.1,
            "box": 7.5,
            "cls": 0.5,
            "dfl": 1.5,
            "pose": 12.0,
            "kobj": 1.0,
            "label_smoothing": 0.0,
            "nbs": 64,
            "overlap_mask": True,
            "mask_ratio": 4,
            "dropout": 0.0,
            "val": True,
            "save_period": 50,
            "save_json": False,
            "save_hybrid": False,
            "conf": 0.001,
            "iou": 0.7,
            "max_det": 300,
            "half": False,
            "dnn": False,
            "plots": True,
            "source": None,
            "show": False,
            "save_txt": False,
            "save_conf": False,
            "save_crop": False,
            "show_labels": True,
            "show_conf": True,
            "vid_stride": 1,
            "line_width": 3,
            "visualize": False,
            "augment": False,
            "agnostic_nms": False,
            "retina_masks": False,
            "classes": None,
            "boxes": True,
            "format": "torchscript",
            "keras": False,
            "optimize": False,
            "int8": False,
            "dynamic": False,
            "simplify": False,
            "opset": None,
            "workspace": 4,
            "nms": False,
            "lr_scheduler": "cosine",
            "close_mosaic": 10,
            "resume": False,
            "amp": True,
            "fraction": 1.0,
            "profile": False,
            "freeze": None,
            "multi_scale": False,
            "single_cls": False,
            "rect": False,
            "cos_lr": False,
            "image_weights": False,
            "noautoanchor": False,
            "evolve": None,
            "evolve_population": None,
            "resume_evolve": None,
            "bucket": "",
            "cache": False,
            "image_weights": False,
            "device": None,
            "urllib": False,
            "verbose": False,
            "seed": 0,
            "deterministic": True,
            "save_dir": str(self.exp_dir),
        }
        
        print(f"{colorstr('green')}YOLO26-Gated trainer initialized{colorstr('reset')}")
        print(f"Experiment directory: {self.exp_dir}")
        print(f"Device: {self.args['device']}")
    
    def save_config(self):
        """Save experiment config"""
        config = {
            "cfg_path": self.cfg_path,
            "data_path": self.data_path,
            "exp_dir": str(self.exp_dir),
            "created_at": datetime.now().isoformat()
        }
        
        config_path = self.exp_dir / "config.yaml"
        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
    
    def train(self):
        """Train model"""
        print(f"{colorstr('green')}Starting training YOLO26-Gated model{colorstr('reset')}")
        
        try:
            model = YOLO(self.cfg_path)
            
            results = model.train(**self.args)
            
            self.save_training_results(results)
            
            return model, results
            
        except Exception as e:
            print(f"{colorstr('red')}Training failed: {e}{colorstr('reset')}")
            raise
    
    def save_training_results(self, results):
        """Save training results"""
        results_path = self.exp_dir / "results.yaml"
        
        results_dict = {
            "metrics": {
                "box_loss": results.box_loss if hasattr(results, 'box_loss') else None,
                "cls_loss": results.cls_loss if hasattr(results, 'cls_loss') else None,
                "dfl_loss": results.dfl_loss if hasattr(results, 'dfl_loss') else None,
                "precision": results.metrics.precision if hasattr(results, 'metrics') else None,
                "recall": results.metrics.recall if hasattr(results, 'metrics') else None,
                "mAP50": results.metrics.mAP50 if hasattr(results, 'metrics') else None,
                "mAP50_95": results.metrics.mAP50_95 if hasattr(results, 'metrics') else None,
            },
            "best_model_path": str(self.exp_dir / "weights/best.pt"),
            "last_model_path": str(self.exp_dir / "weights/last.pt"),
            "training_time": results.training_time if hasattr(results, 'training_time') else None,
            "epochs_trained": results.epochs if hasattr(results, 'epochs') else None,
        }
        
        with open(results_path, 'w') as f:
            yaml.dump(results_dict, f, default_flow_style=False)
        
        print(f"{colorstr('green')}Training results saved: {results_path}{colorstr('reset')}")
    
    def evaluate(self, model_path: str = None):
        """Evaluate model"""
        print(f"{colorstr('green')}Starting model evaluation{colorstr('reset')}")
        
        if model_path is None:
            model_path = self.exp_dir / "weights/best.pt"
        
        if not Path(model_path).exists():
            print(f"{colorstr('red')}Model file not found: {model_path}{colorstr('reset')}")
            return None
        
        model = YOLO(model_path)
        
        metrics = model.val(
            data=self.data_path,
            batch=self.args["batch"],
            imgsz=self.args["imgsz"],
            conf=self.args["conf"],
            iou=self.args["iou"],
            device=self.args["device"],
            plots=True,
            save_dir=str(self.exp_dir / "eval"),
        )
        
        eval_results = {
            "precision": metrics.box.p,
            "recall": metrics.box.r,
            "mAP50": metrics.box.map50,
            "mAP50_95": metrics.box.map,
            "f1_score": 2 * (metrics.box.p * metrics.box.r) / (metrics.box.p + metrics.box.r + 1e-16)
        }
        
        eval_path = self.exp_dir / "evaluation.yaml"
        with open(eval_path, 'w') as f:
            yaml.dump(eval_results, f, default_flow_style=False)
        
        print(f"{colorstr('green')}Evaluation results:")
        print(f"  Precision: {eval_results['precision']:.4f}")
        print(f"  Recall: {eval_results['recall']:.4f}")
        print(f"  mAP50: {eval_results['mAP50']:.4f}")
        print(f"  mAP50-95: {eval_results['mAP50_95']:.4f}")
        print(f"  F1 score: {eval_results['f1_score']:.4f}")
        print(f"Evaluation results saved: {eval_path}{colorstr('reset')}")
        
        return eval_results
    
    def export_model(self, model_path: str = None, format: str = "onnx"):
        """Export model"""
        print(f"{colorstr('green')}Exporting model to {format} format{colorstr('reset')}")
        
        if model_path is None:
            model_path = self.exp_dir / "weights/best.pt"
        
        if not Path(model_path).exists():
            print(f"{colorstr('red')}Model file not found: {model_path}{colorstr('reset')}")
            return None
        
        model = YOLO(model_path)
        
        export_dir = self.exp_dir / "export"
        export_dir.mkdir(exist_ok=True)
        
        export_path = model.export(
            format=format,
            imgsz=self.args["imgsz"],
            optimize=True,
            half=False,
            int8=False,
            dynamic=True,
            simplify=True,
            opset=17,
            workspace=4,
            nms=True,
        )
        
        exported_file = Path(export_path)
        if exported_file.exists():
            new_path = export_dir / exported_file.name
            exported_file.rename(new_path)
            export_path = str(new_path)
        
        print(f"{colorstr('green')}Model exported: {export_path}{colorstr('reset')}")
        return export_path
    
    def create_training_report(self):
        """Create training report"""
        print(f"{colorstr('green')}Creating training report{colorstr('reset')}")
        
        report_path = self.exp_dir / "training_report.md"
        
        report_content = f"""# YOLO26-Gated Training Report

## Experiment Info
- **Experiment name**: {self.exp_name}
- **Created at**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- **Model config**: {self.cfg_path}
- **Data config**: {self.data_path}
- **Experiment dir**: {self.exp_dir}

## Training Parameters
- **Epochs**: {self.args['epochs']}
- **Batch size**: {self.args['batch']}
- **Image size**: {self.args['imgsz']}
- **Learning rate**: {self.args['lr0']}
- **Optimizer**: {self.args['optimizer']}
- **Device**: {self.args['device']}

## Model Files
- **Best model**: `{self.exp_dir}/weights/best.pt`
- **Last model**: `{self.exp_dir}/weights/last.pt`
- **Training log**: `{self.exp_dir}/results.csv`
- **Loss curves**: `{self.exp_dir}/results.png`

## Usage
1. Load best model for inference:
```python
from ultralytics import YOLO
model = YOLO('{self.exp_dir}/weights/best.pt')
results = model.predict('path/to/image.jpg')
```

2. Evaluate model performance:
```bash
python train_yolo26_gated.py --evaluate --model {self.exp_dir}/weights/best.pt
```

3. Export model to ONNX format:
```bash
python train_yolo26_gated.py --export --model {self.exp_dir}/weights/best.pt --format onnx
```

## Metrics
Please check `{self.exp_dir}/evaluation.yaml` for detailed evaluation results after training.

## Notes
- Ensure all dependencies are installed: `pip install -r requirements.txt`
- Training requires sufficient VRAM, RTX 4090 or higher recommended
- Data augmentation is applied automatically during training
- Checkpoints are saved during training, training can be resumed at any time
"""
        
        with open(report_path, 'w') as f:
            f.write(report_content)
        
        print(f"{colorstr('green')}Training report saved: {report_path}{colorstr('reset')}")

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="YOLO26-Gated model training script")
    
    parser.add_argument("--cfg", type=str, default="ultralytics/cfg/models/26/yolo26-gated.yaml",
                       help="Model config file path")
    parser.add_argument("--data", type=str, default="D:/E/neu-det.yaml",
                       help="Data config file path")
    parser.add_argument("--epochs", type=int, default=300,
                       help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=4,
                       help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640,
                       help="Image size")
    parser.add_argument("--device", type=str, default="0",
                       help="Training device (0, 1, cpu)")
    parser.add_argument("--project", type=str, default="runs/train",
                       help="Project save directory")
    
    parser.add_argument("--train", action="store_true",
                       help="Train model")
    parser.add_argument("--evaluate", action="store_true",
                       help="Evaluate model")
    parser.add_argument("--export", action="store_true",
                       help="Export model")
    parser.add_argument("--model", type=str,
                       help="Model path to evaluate or export")
    parser.add_argument("--format", type=str, default="onnx",
                       choices=["onnx", "torchscript", "tflite", "coreml"],
                       help="Export format")
    
    parser.add_argument("--create-dataset", action="store_true",
                       help="Create synthetic dataset")
    parser.add_argument("--dataset-size", type=int, default=1000,
                       help="Dataset size")
    
    return parser.parse_args()

def main():
    """Main function"""
    args = parse_args()
    
    if args.create_dataset:
        print("Creating synthetic dataset...")
        from dataset_preparation import MetalSurfaceDatasetPreparer
        preparer = MetalSurfaceDatasetPreparer("data/metal_defects")
        preparer.generate_dataset(num_samples=args.dataset_size)
    
    if args.train:
        trainer = YOLO26GatedTrainer(
            cfg_path=args.cfg,
            data_path=args.data,
            project_dir=args.project
        )
        
        trainer.args["epochs"] = args.epochs
        trainer.args["batch"] = args.batch
        trainer.args["imgsz"] = args.imgsz
        trainer.args["device"] = args.device
        
        model, results = trainer.train()
        
        trainer.evaluate()
        
        trainer.create_training_report()
        
        print(f"{colorstr('green')}Training complete!{colorstr('reset')}")
    
    elif args.evaluate:
        if not args.model:
            print(f"{colorstr('red')}Please provide a model path to evaluate (--model){colorstr('reset')}")
            return
        
        trainer = YOLO26GatedTrainer(
            cfg_path=args.cfg,
            data_path=args.data,
            project_dir=args.project
        )
        
        trainer.evaluate(args.model)
    
    elif args.export:
        if not args.model:
            print(f"{colorstr('red')}Please provide a model path to export (--model){colorstr('reset')}")
            return
        
        trainer = YOLO26GatedTrainer(
            cfg_path=args.cfg,
            data_path=args.data,
            project_dir=args.project
        )
        
        trainer.export_model(args.model, args.format)

if __name__ == "__main__":
    main()
