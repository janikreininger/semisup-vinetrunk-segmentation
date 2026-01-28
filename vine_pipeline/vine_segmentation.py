from tqdm import tqdm
import torch
import cv2
import numpy as np
import os

import segmentation_models_pytorch as smp
from yolo_detector import TorchDetector
from ultralytics import YOLO


class VineSegmentation:

    def __init__(self, 
                 yolo_weights='models/yolov11n_best.pt',
                 segmentation_weights='models/segformer_mit_b0.pth',
                 encoder='mit_b0',
                 device='cuda',
                 resize_factor=1,
                 model_type='segformer',
                 detection_only=False,
                 lane_detection=False) -> None:
        """
        Initializes the Vine Segmentation Pipeline.
        
        Args:
            yolo_weights: Path to YOLOv11n weights
            segmentation_weights: Path to segmentation model weights
            encoder: Encoder architecture (mit_b0 for SegFormer)
            device: Device for inference
            resize_factor: Factor for image downscaling (optional)
            model_type: Model architecture ('segformer')
            detection_only: If True, only show bounding boxes without segmentation
            lane_detection: Enable lane/row detection for robot navigation
        """
        print("=" * 60)
        print("Initializing Vine Trunk Segmentation Pipeline")
        print("=" * 60)
        
        # Store detection_only flag
        self.detection_only = detection_only
        
        # Configuration
        ENCODER = encoder
        ENCODER_WEIGHTS = 'imagenet'
        CLASSES = ['trunk']
        ACTIVATION = None  # None for BCEWithLogitsLoss (as in training)
        self.model_type = model_type.lower()
        
        # Device Setup
        self.DEVICE = device if torch.cuda.is_available() else 'cpu'
        if device == 'cuda' and not torch.cuda.is_available():
            print("⚠️  CUDA not available, using CPU")
        
        if detection_only:
            print(f"\n[1/3] Skipping segmentation model (detection-only mode)...")
            self.model = None
            self.preprocessing_fn = None
        else:
            print(f"\n[1/3] Loading segmentation model...")
        
            # Create SegFormer model
            print(f"      Architecture: SegFormer")
            print(f"      Encoder: {ENCODER}")
            self.model = smp.Segformer(
                encoder_name=ENCODER,
                encoder_weights=ENCODER_WEIGHTS,
                classes=len(CLASSES),
                activation=ACTIVATION,
            )
            
            # Load weights if available
            if os.path.exists(segmentation_weights):
                try:
                    # Try loading complete model first
                    checkpoint = torch.load(segmentation_weights, map_location=self.DEVICE)
                    
                    # Check if it's a State Dict or complete model
                    if isinstance(checkpoint, dict):
                        # State Dict - Load weights only
                        self.model.load_state_dict(checkpoint)
                        print(f"      ✓ Weights (State Dict) loaded: {segmentation_weights}")
                    else:
                        # Complete model
                        self.model = checkpoint
                        print(f"      ✓ Complete model loaded: {segmentation_weights}")
                except Exception as e:
                    print(f"      ⚠️  Error loading weights: {e}")
                    print(f"      ℹ️  Using untrained model")
            else:
                print(f"      ⚠️  Weights not found: {segmentation_weights}")
                print(f"      ℹ️  Creating new SegFormer model (untrained)")
            
            self.model = self.model.to(self.DEVICE)
            self.model.eval()
            
            # Preprocessing function
            self.preprocessing_fn = smp.encoders.get_preprocessing_fn(ENCODER, ENCODER_WEIGHTS)
        
        print(f"\n[2/3] Initializing YOLOv11n Trunk Detector...")
        # Initialize Trunk Detector
        self.detector = TorchDetector(
            weights_path=yolo_weights, 
            device=self.DEVICE,
            conf_thres=0.4,
            iou_thres=0.45
        )
        
        # Initialize Lane Detector if enabled
        self.lane_detection = lane_detection
        if self.lane_detection:
            print(f"\n[2.5/3] Initializing YOLO Lane Detector...")
            lane_weights = 'models/yolov11n_lane_best.pt'
            if os.path.exists(lane_weights):
                self.lane_detector = YOLO(lane_weights)
                print(f"      ✓ Lane detector loaded: {lane_weights}")
            else:
                print(f"      ❌ Lane weights not found: {lane_weights}")
                print(f"      ⚠️  Lane detection will be disabled")
                self.lane_detection = False
        else:
            self.lane_detector = None
        
        # Other parameters
        self.resize_factor = resize_factor
        
        print(f"\n[3/3] Pipeline ready!")
        print(f"      Lane Detection: {'Enabled' if self.lane_detection else 'Disabled'}")
        print(f"      Mode: {'Detection Only' if self.detection_only else 'Detection + Segmentation'}")
        print(f"      Device: {self.DEVICE}")
        print(f"      Resize Factor: {self.resize_factor}")
        print("=" * 60)

    def to_tensor(self, x, **kwargs):
        return x.transpose(2, 0, 1).astype('float32')

    def detect(self, frame):
        """
        Detect and segment vine trunks in a frame.
        
        Args:
            frame: Input frame (BGR format)
        
        Returns:
            Segmented frame (RGB format) or frame with bounding boxes only
        """
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (frame.shape[1]//self.resize_factor, frame.shape[0]//self.resize_factor)).astype('uint8')

        # Detect bounding boxes
        bboxes = self.detector.detect(frame)
        
        # Detection-only mode: just draw bounding boxes
        if self.detection_only:
            result = frame.copy()
            # Create overlay for transparent boxes
            overlay = result.copy()
            for bbox in bboxes:
                # Draw filled rectangle on overlay
                cv2.rectangle(overlay, 
                            (bbox.xmin, bbox.ymin), 
                            (bbox.xmax, bbox.ymax), 
                            (80, 80, 80), -1)  # Dark gray filled box
            # Blend overlay with original (30% opacity)
            result = cv2.addWeighted(overlay, 0.3, result, 0.7, 0)
            
            # Apply lane detection if enabled
            if self.lane_detection:
                result = self.detect_lane(result, bboxes)
            
            return result
        
        # Full pipeline mode: continue with segmentation
        max_padding = self._calculate_max_padding(frame, bboxes)
        
        # Add padding if needed
        if max_padding > 0:
            frame_padded = cv2.copyMakeBorder(
                frame, 
                max_padding, max_padding, max_padding, max_padding,
                cv2.BORDER_REFLECT_101  # Mirror padding for natural extension
            )
            padding_offset = max_padding
        else:
            frame_padded = frame
            padding_offset = 0

        crops, crop_datas = self.get_crops(frame_padded, padding_offset)
        if len(crops) == 0:
            # No crops but still apply lane detection if enabled
            if self.lane_detection:
                return self.detect_lane(frame, bboxes)
            return frame
        
        masks = self.get_masks(crops, crop_datas)
        result = self.merge_segmentations(frame, masks, crop_datas, padding_offset, bboxes)
        
        # Apply lane detection if enabled (after segmentation visualization)
        if self.lane_detection:
            result = self.detect_lane(result, bboxes)
        
        return result

    def _calculate_max_padding(self, frame, bboxes):
        """Calculate maximum padding needed to accommodate all crops."""
        max_padding = 0
        
        for bbox in bboxes:
            pxcenter = (bbox.xmin + bbox.xmax)//2
            pycenter = (bbox.ymin + bbox.ymax)//2
            pwidth = bbox.xmax - bbox.xmin
            pheight = bbox.ymax - bbox.ymin
            
            # Make square
            if pwidth > pheight:
                pheight = pwidth
            elif pheight > pwidth:
                pwidth = pheight
            
            # Calculate how much padding is needed for this bbox
            needed_top = max(0, -(pycenter - pheight//2))
            needed_bottom = max(0, (pycenter + pheight//2) - frame.shape[0])
            needed_left = max(0, -(pxcenter - pwidth//2))
            needed_right = max(0, (pxcenter + pwidth//2) - frame.shape[1])
            
            max_padding = max(max_padding, needed_top, needed_bottom, needed_left, needed_right)
        
        return max_padding

    def get_crops(self, frame, padding_offset=0):

        crops = []
        crop_datas = []

        # Get bounding boxes
        bboxes = self.detector.detect(frame)
        # Get crops of original frame from bounding boxes
        for bbox in bboxes:
            # Adjust bbox coordinates for padding
            pxcenter = (bbox.xmin + bbox.xmax)//2
            pycenter = (bbox.ymin + bbox.ymax)//2
            pwidth = bbox.xmax - bbox.xmin
            pheight = bbox.ymax - bbox.ymin

            # Store original bbox (without padding adjustment)
            orig_bbox = type('obj', (object,), {
                'xmin': bbox.xmin - padding_offset,
                'xmax': bbox.xmax - padding_offset,
                'ymin': bbox.ymin - padding_offset,
                'ymax': bbox.ymax - padding_offset
            })()
            
            orig_data = {'width':pwidth, 'height':pheight, 'bbox':orig_bbox}

            if pwidth > pheight:
                pheight = pwidth
            elif pheight > pwidth:
                pwidth = pheight

            # With padding, crops should always fit
            # But keep check as safety measure
            if pycenter - pheight//2 < 0 or pycenter + pheight//2 > frame.shape[0] or \
                pxcenter - pwidth//2 < 0  or pxcenter + pwidth//2 > frame.shape[1]:
                continue

            crop = frame[
                            pycenter - pheight//2 : pycenter + pheight//2,
                            pxcenter - pwidth//2  : pxcenter + pwidth//2 
                        ]
            
            square_shape = crop.shape[:2]
            orig_data['square'] = square_shape
            crop_datas.append(orig_data)

            # Resize to model input and format
            crop = cv2.resize(crop, (128,128))
            x_tensor = self.preprocessing_fn(crop)
            x_tensor = self.to_tensor(x_tensor)
            crops.append(x_tensor)

        crops = np.array(crops)
        return crops, crop_datas

    def get_masks(self, crops, crop_datas):
        x_tensor = torch.from_numpy(crops).to(self.DEVICE)
        with torch.no_grad():
            pr_masks = self.model.predict(x_tensor)
        pr_masks = pr_masks.squeeze().cpu().numpy()
        # Apply sigmoid and threshold at 0.5 for binary masks
        pr_masks = (torch.sigmoid(torch.from_numpy(pr_masks)).numpy() > 0.5).astype(np.uint8)

        masks = []
        num_masks = pr_masks.shape[0] if len(pr_masks.shape) > 2 else 1
        for i in range(num_masks):
            tmp = cv2.resize(pr_masks[i], crop_datas[i]['square'])

            halfpoint = crop_datas[i]['square'][0]//2
            tmp = tmp[
                halfpoint - crop_datas[i]['height']//2 : halfpoint + crop_datas[i]['height']//2,
                halfpoint - crop_datas[i]['width'] //2 : halfpoint + crop_datas[i]['width'] //2,
            ]
            masks.append(tmp)

        return masks

    def merge_segmentations(self, frame, masks, crop_datas, padding_offset=0, bboxes=None):
        """
        Merge segmentation masks onto frame with transparent bounding boxes and white masks.
        
        Args:
            frame: Original frame
            masks: Segmentation masks
            crop_datas: Crop metadata
            padding_offset: Padding offset
            bboxes: Bounding boxes to draw (optional)
        
        Returns:
            Frame with visualizations
        """
        result = frame.copy()
        
        # First draw transparent gray bounding boxes if provided
        if bboxes is not None:
            overlay = result.copy()
            for bbox in bboxes:
                cv2.rectangle(overlay,
                            (bbox.xmin, bbox.ymin),
                            (bbox.xmax, bbox.ymax),
                            (80, 80, 80), -1)  # Dark gray filled box
            # Blend with 30% opacity
            result = cv2.addWeighted(overlay, 0.3, result, 0.7, 0)
        
        # Then draw white transparent segmentation masks
        for i, m in enumerate(masks):
            # Apply morphological operations to clean up mask
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)  # Remove small noise
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)  # Fill small holes
            
            # Filter by minimum area
            min_contour_area = 150
            tmp = cv2.resize(m, (crop_datas[i]['width'], crop_datas[i]['height']))
            tmp = (tmp * 255).astype('uint8')
            contours, _ = cv2.findContours(tmp, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            contours = [cnt for cnt in contours if cv2.contourArea(cnt) > min_contour_area]
            
            if len(contours) == 0:
                continue
            
            # Create white mask for this segmentation
            mask_overlay = np.zeros((crop_datas[i]['height'], crop_datas[i]['width'], 3), dtype=np.uint8)
            cv2.drawContours(mask_overlay, contours, -1, (255, 255, 255), -1)  # White filled mask
            
            # Get crop region
            crop = result[
                crop_datas[i]['bbox'].ymin : crop_datas[i]['bbox'].ymax,
                crop_datas[i]['bbox'].xmin : crop_datas[i]['bbox'].xmax
            ]
            
            # Skip if crop is empty or invalid
            if crop.size == 0 or crop.shape[0] == 0 or crop.shape[1] == 0:
                continue
            
            # Ensure mask_overlay matches crop dimensions exactly
            if mask_overlay.shape[:2] != crop.shape[:2]:
                if crop.shape[0] > 0 and crop.shape[1] > 0:
                    mask_overlay = cv2.resize(mask_overlay, (crop.shape[1], crop.shape[0]))
                else:
                    continue
            
            # Blend mask with crop (40% opacity for masks)
            crop_with_mask = cv2.addWeighted(crop, 0.6, mask_overlay, 0.4, 0)
            
            # Put back into result
            result[
                crop_datas[i]['bbox'].ymin : crop_datas[i]['bbox'].ymax,
                crop_datas[i]['bbox'].xmin : crop_datas[i]['bbox'].xmax
            ] = crop_with_mask
        
        return result
    
    def detect_lane(self, frame, bboxes):
        """
        Detect vineyard lane using YOLO segmentation model.
        """
        if not self.lane_detection or self.lane_detector is None:
            return frame
        
        result = frame.copy()
        
        try:
            # Run YOLO lane detection
            lane_results = self.lane_detector.predict(
                source=frame,
                conf=0.25,
                iou=0.45,
                verbose=False,
                device=self.DEVICE
            )
            
            # Extract lane mask
            if len(lane_results) > 0 and lane_results[0].masks is not None:
                masks = lane_results[0].masks.data.cpu().numpy()
                
                if len(masks) > 0:
                    # Use first (best confidence) mask
                    lane_mask = masks[0]
                    
                    # Resize mask to frame size
                    lane_mask_resized = cv2.resize(lane_mask, (frame.shape[1], frame.shape[0]))
                    lane_mask_binary = (lane_mask_resized > 0.5).astype(np.uint8)
                    
                    # Create colored overlay (semi-transparent green)
                    overlay = result.copy()
                    overlay[lane_mask_binary == 1] = [0, 255, 0]  # Green for lane
                    
                    # Blend with original (15% opacity for subtle effect)
                    result = cv2.addWeighted(result, 0.85, overlay, 0.15, 0)
                    
                    # Draw lane boundaries
                    contours, _ = cv2.findContours(lane_mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if len(contours) > 0:
                        # Draw largest contour (main lane)
                        largest_contour = max(contours, key=cv2.contourArea)
                        cv2.drawContours(result, [largest_contour], -1, (0, 255, 0), 3)
                    
                    # Calculate and draw centerline
                    result = self._draw_lane_centerline(result, lane_mask_binary)
                
        except Exception as e:
            print(f"Lane detection error: {e}")
        
        return result
    
    def _draw_lane_centerline(self, frame, lane_mask):
        """
        Calculate and draw centerline through lane mask.
        """
        height, width = lane_mask.shape
        
        # Calculate centerline by finding center X for each Y row
        centerline_points = []
        
        for y in range(0, height, 20):  # Sample every 20 pixels
            row = lane_mask[y, :]
            lane_pixels = np.where(row > 0)[0]
            
            if len(lane_pixels) > 0:
                center_x = int(np.mean(lane_pixels))
                centerline_points.append((center_x, y))
        
        # Draw centerline
        if len(centerline_points) >= 2:
            for i in range(len(centerline_points) - 1):
                cv2.line(frame, centerline_points[i], centerline_points[i+1], (255, 255, 0), 5)
            
            # Draw arrow at bottom pointing forward
            if len(centerline_points) >= 4:
                bottom_point = centerline_points[-1]
                direction_point = centerline_points[-4]
                cv2.arrowedLine(frame, bottom_point, direction_point, (0, 255, 0), 8, tipLength=0.3)
        
        return frame
    
    def _draw_lane_confidence(self, frame, confidence):
        """
        Draw confidence indicator for lane detection.
        """
        conf_text = f"Lane: {confidence:.2f}"
        
        if confidence > 0.7:
            color = (0, 255, 0)
        elif confidence > 0.4:
            color = (0, 255, 255)
        else:
            color = (0, 165, 255)
        
        cv2.rectangle(frame, (10, 10), (300, 70), (0, 0, 0), -1)
        cv2.putText(frame, conf_text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
    
    def _draw_lane_status(self, frame, message, color):
        """
        Draw status message when lane detection fails.
        """
        cv2.rectangle(frame, (10, 10), (500, 70), (0, 0, 0), -1)
        cv2.putText(frame, message, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)