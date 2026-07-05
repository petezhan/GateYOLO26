#!/usr/bin/env python3
"""
YOLO26-Gated model deployment test script
"""

import os
import sys
import time
import json
import cv2
import numpy as np
import torch
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path.cwd() / "ultralytics-main"))

from ultralytics import YOLO
from ultralytics.utils.plotting import Annotator, colors

class IndustrialDefectDetector:
    """Industrial defect detector"""
    
    def __init__(self, model_path: str, device: str = "cuda:0"):
        self.model_path = model_path
        self.device = device
        
        print(f"Loading model: {model_path}")
        self.model = YOLO(model_path)
        
        self.class_names = [
            "point_defect",
            "linear_defect",
            "area_defect",
            "texture_anomaly"
        ]
        
        self.conf_threshold = 0.25
        self.iou_threshold = 0.7
        self.max_detections = 100
        
        print(f"Detector initialized, device: {device}")
    
    def detect_image(self, image_path: str):
        """Detect a single image"""
        start_time = time.time()
        
        image = cv2.imread(image_path)
        if image is None:
            print(f"Failed to read image: {image_path}")
            return None
        
        results = self.model.predict(
            source=image,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            max_det=self.max_detections,
            device=self.device,
            verbose=False
        )
        
        detections = []
        result_image = image.copy()
        
        if results[0].boxes is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            confidences = results[0].boxes.conf.cpu().numpy()
            class_ids = results[0].boxes.cls.cpu().numpy().astype(int)
            
            annotator = Annotator(result_image, line_width=2)
            
            for box, conf, cls_id in zip(boxes, confidences, class_ids):
                x1, y1, x2, y2 = box.astype(int)
                
                class_name = self.class_names[cls_id]
                label = f"{class_name} {conf:.2f}"
                
                color = colors(cls_id, True)
                annotator.box_label([x1, y1, x2, y2], label, color=color)
                
                detection = {
                    "class_id": int(cls_id),
                    "class_name": class_name,
                    "confidence": float(conf),
                    "bbox": [int(x1), int(y1), int(x2), int(y2)]
                }
                detections.append(detection)
        
        processing_time = time.time() - start_time
        fps = 1.0 / processing_time if processing_time > 0 else 0
        
        output_dir = Path("results/detections")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        output_path = output_dir / f"detect_{Path(image_path).stem}.jpg"
        cv2.imwrite(str(output_path), result_image)
        
        result = {
            "image_path": image_path,
            "detections": detections,
            "processing_time": processing_time,
            "fps": fps,
            "timestamp": datetime.now().isoformat()
        }
        
        json_path = output_dir / f"detect_{Path(image_path).stem}.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        
        print(f"Detection results:")
        print(f"  Processing time: {processing_time:.3f}s")
        print(f"  FPS: {fps:.1f}")
        print(f"  Number of defects detected: {len(detections)}")
        print(f"  Results saved: {output_path}")
        
        return result
    
    def performance_test(self, iterations: int = 100):
        """Performance test"""
        print("Starting performance test...")
        
        test_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        
        print("Warming up model...")
        for _ in range(10):
            _ = self.model.predict(
                source=test_image,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                device=self.device,
                verbose=False
            )
        
        processing_times = []
        
        for i in range(iterations):
            start_time = time.time()
            
            _ = self.model.predict(
                source=test_image,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                device=self.device,
                verbose=False
            )
            
            processing_time = time.time() - start_time
            processing_times.append(processing_time)
            
            if (i + 1) % 10 == 0:
                avg_time = np.mean(processing_times[-10:])
                fps = 1.0 / avg_time
                print(f"Iteration {i+1}/{iterations}, average processing time: {avg_time:.4f}s, FPS: {fps:.1f}")
        
        avg_time = np.mean(processing_times)
        min_time = np.min(processing_times)
        max_time = np.max(processing_times)
        std_time = np.std(processing_times)
        fps = 1.0 / avg_time
        
        performance_stats = {
            "iterations": iterations,
            "avg_processing_time": float(avg_time),
            "min_processing_time": float(min_time),
            "max_processing_time": float(max_time),
            "std_processing_time": float(std_time),
            "fps": float(fps),
            "timestamp": datetime.now().isoformat()
        }
        
        stats_path = Path("results") / "performance_stats.json"
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(stats_path, 'w', encoding='utf-8') as f:
            json.dump(performance_stats, f, ensure_ascii=False, indent=2)
        
        print("\nPerformance test complete!")
        print(f"  Average processing time: {avg_time:.4f}s")
        print(f"  Minimum processing time: {min_time:.4f}s")
        print(f"  Maximum processing time: {max_time:.4f}s")
        print(f"  Standard deviation: {std_time:.4f}s")
        print(f"  FPS: {fps:.1f}")
        print(f"  Results saved: {stats_path}")
        
        return performance_stats

def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="YOLO26-Gated deployment test")
    parser.add_argument("--model", type=str, required=True, help="Model path")
    parser.add_argument("--image", type=str, help="Test image path")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device (cuda:0, cpu)")
    parser.add_argument("--performance", action="store_true", help="Run performance test")
    parser.add_argument("--iterations", type=int, default=100, help="Performance test iterations")
    
    args = parser.parse_args()
    
    detector = IndustrialDefectDetector(args.model, args.device)
    
    if args.image:
        print(f"Detecting image: {args.image}")
        result = detector.detect_image(args.image)
    
    if args.performance:
        print(f"Running performance test, iterations: {args.iterations}")
        stats = detector.performance_test(args.iterations)
    
    print("\nDeployment test complete!")

if __name__ == "__main__":
    main()
