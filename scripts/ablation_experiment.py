"""
Ablation experiment validation script

This script validates the performance contribution of each gating module in the YOLO26-Gated model.
Includes complete experiment pipeline: data preparation, model training, evaluation, and result analysis.
"""

import os
import sys
import yaml
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Any

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

try:
    from ultralytics import YOLO
    from ultralytics.utils import LOGGER, colorstr
except ImportError as e:
    print(f"Failed to import Ultralytics: {e}")
    print("Please ensure ultralytics is installed: pip install ultralytics")
    sys.exit(1)


class AblationExperiment:
    """Ablation experiment manager"""
    
    def __init__(self, 
                 data_config: str,
                 output_dir: str = "ablation_results",
                 device: str = "cuda:0",
                 seed: int = 42):
        """
        Initialize ablation experiment
        
        Args:
            data_config: dataset config file path
            output_dir: output directory
            device: training device
            seed: random seed
        """
        self.data_config = data_config
        self.output_dir = Path(output_dir)
        self.device = device
        self.seed = seed
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.experiments = {
            "baseline": {
                "name": "YOLO26 Baseline",
                "config": "ultralytics/cfg/models/26/yolo26.yaml",
                "description": "Original YOLO26 model"
            },
            "gradient_only": {
                "name": "YOLO26 + GradientGate",
                "config": "ultralytics/cfg/models/26/yolo26-gated-gradient.yaml",
                "description": "Gradient gate only"
            },
            "texture_only": {
                "name": "YOLO26 + TextureGate",
                "config": "ultralytics/cfg/models/26/yolo26-gated-texture.yaml",
                "description": "Texture gate only"
            },
            "multiscale_only": {
                "name": "YOLO26 + MultiScaleGate",
                "config": None,
                "description": "Multi-scale gate only"
            },
            "full_gated": {
                "name": "YOLO26-Gated (Full)",
                "config": "ultralytics/cfg/models/26/yolo26-gated.yaml",
                "description": "Full gated model"
            }
        }
        
        self._set_seed()
        
        self.results = {}
        
        print(f"Ablation experiment initialized")
        print(f"Output directory: {self.output_dir}")
        print(f"Device: {self.device}")
        print(f"Number of experiments: {len(self.experiments)}")
    
    def _set_seed(self):
        """Set random seed"""
        import random
        import torch
        
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.seed)
            torch.cuda.manual_seed_all(self.seed)
        
        print(f"Random seed set to: {self.seed}")
    
    def create_multiscale_config(self):
        """Create config file with multi-scale gate only"""
        config_path = self.output_dir / "yolo26-gated-multiscale.yaml"
        
        base_config = {
            "nc": 5,
            "scales": {
                "n": {"depth_multiple": 0.33, "width_multiple": 0.25},
                "s": {"depth_multiple": 0.33, "width_multiple": 0.50},
                "m": {"depth_multiple": 0.67, "width_multiple": 0.75},
                "l": {"depth_multiple": 1.00, "width_multiple": 1.00},
                "x": {"depth_multiple": 1.00, "width_multiple": 1.25}
            },
            "backbone": [
                [-1, 1, "Conv", [64, 3, 2]],
                [-1, 1, "Conv", [128, 3, 2]],
                [-1, 3, "C3k2", [128]],
                [-1, 1, "Conv", [256, 3, 2]],
                [-1, 6, "C3k2", [256]],
                [-1, 1, "Conv", [512, 3, 2]],
                [-1, 9, "C3k2", [512]],
                [-1, 1, "Conv", [1024, 3, 2]],
                [-1, 3, "C3k2", [1024]],
                [-1, 1, "SPPF", [1024, 5]],
            ],
            "head": [
                [-1, 1, "nn.Upsample", [None, 2, "nearest"]],
                [[-1, 6], 1, "Concat", [1]],
                [-1, 3, "C3k2", [512, False]],
                [-1, 1, "nn.Upsample", [None, 2, "nearest"]],
                [[-1, 4], 1, "Concat", [1]],
                [-1, 3, "C3k2", [256, False]],
                [-1, 1, "Conv", [256, 3, 2]],
                [[-1, 12], 1, "Concat", [1]],
                [-1, 3, "C3k2", [512, False]],
                [-1, 1, "Conv", [512, 3, 2]],
                [[-1, 9], 1, "Concat", [1]],
                [-1, 3, "C3k2", [1024, False]],
                [[15, 18, 21], 1, "Detect", ["nc"]],
            ]
        }
        
        for idx in [5, 9, 15, 18, 21]:
            if idx < len(base_config["backbone"]):
                base_config["backbone"][idx] = [-1, base_config["backbone"][idx][1], "GatedC3k2", 
                                              [base_config["backbone"][idx][3][0], True, False, True]]
            else:
                head_idx = idx - len(base_config["backbone"])
                if head_idx < len(base_config["head"]):
                    base_config["head"][head_idx] = [-1, base_config["head"][head_idx][1], "GatedC3k2",
                                                   [base_config["head"][head_idx][3][0], True, False, True]]
        
        with open(config_path, 'w') as f:
            yaml.dump(base_config, f, default_flow_style=False)
        
        self.experiments["multiscale_only"]["config"] = str(config_path)
        print(f"Multi-scale gate config created: {config_path}")
        return config_path
    
    def train_model(self, 
                   experiment_name: str,
                   model_config: str,
                   epochs: int = 100,
                   imgsz: int = 640,
                   batch: int = 16,
                   patience: int = 50) -> Dict[str, Any]:
        """
        Train a single model
        
        Args:
            experiment_name: experiment name
            model_config: model config file path
            epochs: number of training epochs
            imgsz: input image size
            batch: batch size
            patience: early stopping patience
            
        Returns:
            training result dictionary
        """
        print(f"\n{'='*60}")
        print(f"Starting training: {experiment_name}")
        print(f"Config file: {model_config}")
        print(f"{'='*60}")
        
        exp_dir = self.output_dir / experiment_name
        exp_dir.mkdir(exist_ok=True)
        
        try:
            model = YOLO(model_config)
            
            train_args = {
                "data": self.data_config,
                "epochs": epochs,
                "imgsz": imgsz,
                "batch": batch,
                "patience": patience,
                "device": self.device,
                "workers": 8,
                "project": str(exp_dir),
                "name": "train",
                "exist_ok": True,
                "verbose": False,
                "seed": self.seed,
                "optimizer": "AdamW",
                "lr0": 0.001,
                "cos_lr": True,
                "amp": True,
                "save": True,
                "save_period": 10,
                "plots": True,
                "box": 7.5,
                "cls": 0.5,
                "dfl": 1.5,
            }
            
            results = model.train(**train_args)
            
            best_model_path = exp_dir / "train/weights/best.pt"
            
            val_results = model.val(
                data=self.data_config,
                imgsz=imgsz,
                batch=batch * 2,
                device=self.device,
                plots=True,
                save_json=True
            )
            
            result_dict = {
                "experiment_name": experiment_name,
                "model_config": model_config,
                "best_model": str(best_model_path),
                "metrics": {
                    "mAP50": float(val_results.box.map50),
                    "mAP50_95": float(val_results.box.map),
                    "precision": float(val_results.box.p[0]),
                    "recall": float(val_results.box.r[0]),
                    "f1_score": float(val_results.box.f1[0]),
                },
                "speed": {
                    "preprocess_time": float(val_results.speed["preprocess"]),
                    "inference_time": float(val_results.speed["inference"]),
                    "postprocess_time": float(val_results.speed["postprocess"]),
                },
                "training_time": results.train_time if hasattr(results, 'train_time') else None,
                "output_dir": str(exp_dir),
                "timestamp": datetime.now().isoformat()
            }
            
            print(f"\nTraining complete: {experiment_name}")
            print(f"mAP@0.5: {result_dict['metrics']['mAP50']:.3f}")
            print(f"mAP@0.5:0.95: {result_dict['metrics']['mAP50_95']:.3f}")
            
            return result_dict
            
        except Exception as e:
            print(f"Training failed {experiment_name}: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def run_all_experiments(self, 
                           epochs: int = 100,
                           imgsz: int = 640,
                           batch: int = 16) -> Dict[str, Dict]:
        """
        Run all ablation experiments
        
        Args:
            epochs: number of training epochs
            imgsz: input image size
            batch: batch size
            
        Returns:
            all experiment results dictionary
        """
        print(f"\n{'='*60}")
        print(f"Starting ablation experiments")
        print(f"Total experiments: {len(self.experiments)}")
        print(f"Training epochs: {epochs}")
        print(f"Image size: {imgsz}")
        print(f"Batch size: {batch}")
        print(f"{'='*60}")
        
        self.create_multiscale_config()
        
        for exp_key, exp_info in self.experiments.items():
            if exp_info["config"] is None:
                print(f"Skipping {exp_key}: config file missing")
                continue
            
            result = self.train_model(
                experiment_name=exp_info["name"],
                model_config=exp_info["config"],
                epochs=epochs,
                imgsz=imgsz,
                batch=batch
            )
            
            if result is not None:
                self.results[exp_key] = result
                self.save_results()
        
        print(f"\n{'='*60}")
        print(f"All experiments complete")
        print(f"Successful experiments: {len(self.results)}")
        print(f"{'='*60}")
        
        return self.results
    
    def save_results(self, filename: str = "ablation_results.json"):
        """Save experiment results"""
        import json
        
        results_file = self.output_dir / filename
        
        serializable_results = {}
        for key, value in self.results.items():
            serializable_results[key] = value
        
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(serializable_results, f, indent=2, ensure_ascii=False)
        
        print(f"Experiment results saved: {results_file}")
    
    def analyze_results(self):
        """Analyze experiment results and generate report"""
        if not self.results:
            print("No experiment results to analyze")
            return
        
        print(f"\n{'='*60}")
        print(f"Experiment Results Analysis")
        print(f"{'='*60}")
        
        analysis = {
            "baseline": {},
            "improvements": {},
            "summary": {}
        }
        
        baseline_result = self.results.get("baseline")
        if not baseline_result:
            print("Baseline experiment results not found")
            return
        
        baseline_map50 = baseline_result["metrics"]["mAP50"]
        baseline_map5095 = baseline_result["metrics"]["mAP50_95"]
        
        print(f"\nBaseline model (YOLO26):")
        print(f"  mAP@0.5: {baseline_map50:.3f}")
        print(f"  mAP@0.5:0.95: {baseline_map5095:.3f}")
        
        print(f"\nPerformance improvement per module:")
        for exp_key, result in self.results.items():
            if exp_key == "baseline":
                continue
            
            exp_name = self.experiments[exp_key]["name"]
            map50 = result["metrics"]["mAP50"]
            map5095 = result["metrics"]["mAP50_95"]
            
            improvement_50 = map50 - baseline_map50
            improvement_5095 = map5095 - baseline_map5095
            
            analysis["improvements"][exp_key] = {
                "name": exp_name,
                "mAP50": map50,
                "mAP50_95": map5095,
                "improvement_50": improvement_50,
                "improvement_5095": improvement_5095,
                "relative_improvement_50": improvement_50 / baseline_map50 * 100
            }
            
            print(f"\n  {exp_name}:")
            print(f"    mAP@0.5: {map50:.3f} (+{improvement_50:.3f}, +{improvement_50/baseline_map50*100:.1f}%)")
            print(f"    mAP@0.5:0.95: {map5095:.3f} (+{improvement_5095:.3f})")
        
        full_gated = self.results.get("full_gated")
        if full_gated:
            final_improvement_50 = full_gated["metrics"]["mAP50"] - baseline_map50
            final_improvement_5095 = full_gated["metrics"]["mAP50_95"] - baseline_map5095
            
            analysis["summary"] = {
                "baseline_mAP50": baseline_map50,
                "final_mAP50": full_gated["metrics"]["mAP50"],
                "total_improvement_50": final_improvement_50,
                "total_improvement_5095": final_improvement_5095,
                "relative_improvement": final_improvement_50 / baseline_map50 * 100
            }
            
            print(f"\n{'='*60}")
            print(f"Summary Report")
            print(f"{'='*60}")
            print(f"Baseline mAP@0.5: {baseline_map50:.3f}")
            print(f"Final mAP@0.5: {full_gated['metrics']['mAP50']:.3f}")
            print(f"Total improvement: +{final_improvement_50:.3f} (+{final_improvement_50/baseline_map50*100:.1f}%)")
            print(f"{'='*60}")
        
        analysis_file = self.output_dir / "analysis_report.json"
        with open(analysis_file, 'w', encoding='utf-8') as f:
            json.dump(analysis, f, indent=2, ensure_ascii=False)
        
        print(f"\nAnalysis report saved: {analysis_file}")


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="YOLO26-Gated ablation experiment")
    parser.add_argument("--data", type=str, required=True,
                       help="Dataset config file path")
    parser.add_argument("--output", type=str, default="ablation_results",
                       help="Output directory (default: ablation_results)")
    parser.add_argument("--device", type=str, default="cuda:0",
                       help="Training device (default: cuda:0)")
    parser.add_argument("--epochs", type=int, default=100,
                       help="Training epochs (default: 100)")
    parser.add_argument("--imgsz", type=int, default=640,
                       help="Input image size (default: 640)")
    parser.add_argument("--batch", type=int, default=16,
                       help="Batch size (default: 16)")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed (default: 42)")
    parser.add_argument("--analyze-only", action="store_true",
                       help="Only analyze existing results without retraining")
    
    args = parser.parse_args()
    
    if not Path(args.data).exists():
        print(f"Error: Data config file not found: {args.data}")
        sys.exit(1)
    
    experiment = AblationExperiment(
        data_config=args.data,
        output_dir=args.output,
        device=args.device,
        seed=args.seed
    )
    
    if args.analyze_only:
        results_file = Path(args.output) / "ablation_results.json"
        if not results_file.exists():
            print(f"Error: Results file not found: {results_file}")
            sys.exit(1)
        
        import json
        with open(results_file, 'r', encoding='utf-8') as f:
            experiment.results = json.load(f)
        
        experiment.analyze_results()
    else:
        results = experiment.run_all_experiments(
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch
        )
        
        experiment.analyze_results()
        
        generate_visualization_report(experiment)


def generate_visualization_report(experiment):
    """Generate visualization report"""
    try:
        import matplotlib.pyplot as plt
        import numpy as np
        
        results = experiment.results
        if not results:
            print("No result data to generate visualization report")
            return
        
        vis_dir = experiment.output_dir / "visualizations"
        vis_dir.mkdir(exist_ok=True)
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        model_names = []
        map50_values = []
        map5095_values = []
        
        for exp_key, result in results.items():
            exp_name = experiment.experiments[exp_key]["name"]
            model_names.append(exp_name)
            map50_values.append(result["metrics"]["mAP50"])
            map5095_values.append(result["metrics"]["mAP50_95"])
        
        x = np.arange(len(model_names))
        width = 0.35
        
        ax1.bar(x - width/2, map50_values, width, label='mAP@0.5', color='skyblue')
        ax1.bar(x + width/2, map5095_values, width, label='mAP@0.5:0.95', color='lightcoral')
        
        ax1.set_xlabel('Model Configuration')
        ax1.set_ylabel('mAP (%)')
        ax1.set_title('Performance Comparison of Different Configurations')
        ax1.set_xticks(x)
        ax1.set_xticklabels(model_names, rotation=45, ha='right')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        baseline_map50 = results.get("baseline", {}).get("metrics", {}).get("mAP50", 0)
        if baseline_map50 > 0:
            improvements = []
            for exp_key, result in results.items():
                if exp_key == "baseline":
                    continue
                improvement = (result["metrics"]["mAP50"] - baseline_map50) / baseline_map50 * 100
                improvements.append(improvement)
            
            exp_names = [experiment.experiments[exp_key]["name"] for exp_key in results.keys() if exp_key != "baseline"]
            
            ax2.bar(exp_names, improvements, color=['lightgreen', 'lightblue', 'orange', 'violet'])
            ax2.set_xlabel('Model Configuration')
            ax2.set_ylabel('Improvement over Baseline (%)')
            ax2.set_title('Relative Improvement of Each Gating Module')
            ax2.set_xticklabels(exp_names, rotation=45, ha='right')
            ax2.grid(True, alpha=0.3)
            
            for i, v in enumerate(improvements):
                ax2.text(i, v + 0.5, f'+{v:.1f}%', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(vis_dir / "performance_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Visualization report generated: {vis_dir}")
        
    except ImportError as e:
        print(f"Failed to generate visualization report (missing dependency): {e}")
    except Exception as e:
        print(f"Failed to generate visualization report: {e}")


if __name__ == "__main__":
    main()
