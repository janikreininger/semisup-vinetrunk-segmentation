import os
import cv2
import numpy as np
import torch
from pathlib import Path

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

from ultralytics import YOLO

class BoundingBox:
    def __init__(self) -> None:
        self.xmin = None
        self.xmax = None
        self.ymin = None
        self.ymax = None     
        self.Class = None
        self.probability = None
class TorchDetector:
    """YOLOv11n Detector for Vine Trunk Detection"""

    def __init__(self, weights_path='models/yolov11n_best.pt', conf_thres=0.5, iou_thres=0.45, device='cuda:0'):
        """
        Initializes the YOLOv11n detector.
        
        Args:
            weights_path: Path to trained YOLOv11n weights
            conf_thres: Confidence threshold for detections
            iou_thres: IOU threshold for Non-Maximum Suppression
            device: Device for inference ('cuda:0', 'cuda:1', 'cpu')
        """
        print("Initializing YOLOv11n Detector...")

        # Load weights parameter
        self.weights_path = weights_path

        # Raise error if it cannot find the model
        if not os.path.isfile(self.weights_path):
            raise FileNotFoundError(f"YOLOv11n model weights not found: {self.weights_path}")

        # Load YOLOv11n model
        self.model = YOLO(self.weights_path)
        
        # Parameters
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.device = device
        
        # Set device
        if 'cuda' in device and not torch.cuda.is_available():
            print("⚠️  CUDA not available, using CPU")
            self.device = 'cpu'
        
        print(f"✓ YOLOv11n model loaded from: {self.weights_path}")
        print(f"✓ Device: {self.device}")
        print(f"✓ Confidence Threshold: {self.conf_thres}")
        print(f"✓ IOU Threshold: {self.iou_thres}")


    def detect(self, img):
        """
        Performs Vine Trunk Detection on an image.
        
        Args:
            img: Input image (BGR or RGB format, numpy array)
            
        Returns:
            List of BoundingBox objects with detections
        """
        # YOLOv11 Inference
        results = self.model.predict(
            img,
            conf=self.conf_thres,
            iou=self.iou_thres,
            device=self.device,
            verbose=False
        )
        
        # Parse Results
        bboxes = []
        
        if len(results) > 0:
            result = results[0]  # First (and only) image
            
            # Extract boxes
            boxes = result.boxes
            
            for box in boxes:
                bbox = BoundingBox()
                
                # Coordinates (xyxy format)
                coords = box.xyxy[0].cpu().numpy()
                bbox.xmin = int(coords[0])
                bbox.ymin = int(coords[1])
                bbox.xmax = int(coords[2])
                bbox.ymax = int(coords[3])
                
                # Confidence and Class
                bbox.probability = float(box.conf[0].cpu().numpy())
                bbox.Class = int(box.cls[0].cpu().numpy())
                
                bboxes.append(bbox)
        
        return bboxes


    def visualize(self, img, bboxes, color=(0, 255, 0), thickness=2):
        """
        Visualizes bounding boxes on an image.
        
        Args:
            img: Input image
            bboxes: List of BoundingBox objects
            color: Bounding box color (BGR)
            thickness: Line thickness
            
        Returns:
            Image with drawn bounding boxes
        """
        img_vis = img.copy()
        
        for bbox in bboxes:
            # Draw rectangle
            cv2.rectangle(
                img_vis,
                (bbox.xmin, bbox.ymin),
                (bbox.xmax, bbox.ymax),
                color,
                thickness
            )
            
            # Label
            label = f"Trunk {bbox.probability:.2f}"
            cv2.putText(
                img_vis,
                label,
                (bbox.xmin, bbox.ymin - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                thickness
            )
        
        return img_vis