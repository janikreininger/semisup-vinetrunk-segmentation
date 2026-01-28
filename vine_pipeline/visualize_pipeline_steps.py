"""
Pipeline Visualization - Save each step of the vine trunk segmentation pipeline

This script processes images and saves each intermediate step for visualization:
1. Original image with bounding boxes
2. Individual crops (128x128)
3. Individual segmentation masks (128x128)
4. Original with bounding boxes + segmentations
5. Final image with lane detection

Usage:
    python visualize_pipeline_steps.py --input_dir dataset/images --output_dir dataset/pipeline_steps
"""

import os
import cv2
import argparse
import numpy as np
import torch
from pathlib import Path
import segmentation_models_pytorch as smp
from yolo_detector import TorchDetector
from ultralytics import YOLO


class PipelineVisualizer:
    """Visualize and save each step of the vine trunk segmentation pipeline"""
    
    def __init__(self,
                 yolo_weights='models/yolov11n_best.pt',
                 segmentation_weights='models/segformer_mit_b0.pth',
                 encoder='mit_b0',
                 device='cuda',
                 model_type='segformer',
                 lane_weights='models/yolov11n_lane_best.pt'):
        """
        Initialize pipeline components.
        
        Args:
            yolo_weights: Path to YOLOv11n trunk detector weights
            segmentation_weights: Path to segmentation model weights
            encoder: Encoder architecture
            device: Device for inference
            model_type: Model architecture ('segformer')
            lane_weights: Path to lane detection weights
        """
        print("=" * 60)
        print("Initializing Pipeline Visualizer")
        print("=" * 60)
        
        self.DEVICE = device if torch.cuda.is_available() else 'cpu'
        if device == 'cuda' and not torch.cuda.is_available():
            print("⚠️  CUDA not available, using CPU")
        
        # Load trunk detector
        print(f"\n[1/3] Loading Trunk Detector...")
        self.detector = TorchDetector(
            weights_path=yolo_weights,
            device=self.DEVICE,
            conf_thres=0.4,
            iou_thres=0.45
        )
        
        # Load segmentation model
        print(f"\n[2/3] Loading Segmentation Model...")
        ENCODER = encoder
        ENCODER_WEIGHTS = 'imagenet'
        CLASSES = ['trunk']
        ACTIVATION = None
        self.model_type = model_type.lower()
        
        print(f"      Architecture: SegFormer")
        print(f"      Encoder: {ENCODER}")
        self.model = smp.Segformer(
            encoder_name=ENCODER,
            encoder_weights=ENCODER_WEIGHTS,
            classes=len(CLASSES),
            activation=ACTIVATION,
        )
        
        # Load weights
        if os.path.exists(segmentation_weights):
            checkpoint = torch.load(segmentation_weights, map_location=self.DEVICE)
            if isinstance(checkpoint, dict):
                self.model.load_state_dict(checkpoint)
            else:
                self.model = checkpoint
            print(f"      ✓ Weights loaded: {segmentation_weights}")
        
        self.model = self.model.to(self.DEVICE)
        self.model.eval()
        self.preprocessing_fn = smp.encoders.get_preprocessing_fn(ENCODER, ENCODER_WEIGHTS)
        
        # Load lane detector
        print(f"\n[3/3] Loading Lane Detector...")
        if os.path.exists(lane_weights):
            self.lane_detector = YOLO(lane_weights)
            print(f"      ✓ Lane detector loaded: {lane_weights}")
        else:
            print(f"      ⚠️  Lane weights not found: {lane_weights}")
            self.lane_detector = None
        
        print(f"\n✓ Pipeline Visualizer ready!")
        print("=" * 60)
    
    def to_tensor(self, x, **kwargs):
        """Convert image to tensor format"""
        return x.transpose(2, 0, 1).astype('float32')
    
    def process_image_steps(self, image_path, output_dir):
        """
        Process single image and save each pipeline step.
        
        Args:
            image_path: Path to input image
            output_dir: Directory to save pipeline steps
        """
        # Create output directories
        image_name = Path(image_path).stem
        image_output_dir = os.path.join(output_dir, image_name)
        
        dirs = {
            'bboxes': os.path.join(image_output_dir, '1_bboxes'),
            'crops': os.path.join(image_output_dir, '2_crops'),
            'masks': os.path.join(image_output_dir, '3_masks'),
            'segmented': os.path.join(image_output_dir, '4_segmented'),
            'lane': os.path.join(image_output_dir, '5_lane')
        }
        
        for dir_path in dirs.values():
            os.makedirs(dir_path, exist_ok=True)
        
        # Load image
        frame_bgr = cv2.imread(str(image_path))
        if frame_bgr is None:
            print(f"⚠️  Could not load image: {image_path}")
            return False
        
        frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        
        print(f"\nProcessing: {image_name}")
        
        # STEP 1: Detect and draw bounding boxes
        print("  [1/5] Detecting bounding boxes...")
        bboxes = self.detector.detect(frame)
        
        step1_image = frame.copy()
        for bbox in bboxes:
            cv2.rectangle(step1_image, 
                        (bbox.xmin, bbox.ymin), 
                        (bbox.xmax, bbox.ymax), 
                        (255, 0, 0), 10)  # Red border, 10px thickness
        
        # Save step 1
        step1_path = os.path.join(dirs['bboxes'], f"{image_name}_bboxes.jpg")
        cv2.imwrite(step1_path, cv2.cvtColor(step1_image, cv2.COLOR_RGB2BGR))
        print(f"      ✓ Saved: {step1_path}")
        
        # STEP 2: Extract and save crops
        print("  [2/5] Extracting crops...")
        max_padding = self._calculate_max_padding(frame, bboxes)
        
        if max_padding > 0:
            frame_padded = cv2.copyMakeBorder(
                frame, 
                max_padding, max_padding, max_padding, max_padding,
                cv2.BORDER_REFLECT_101
            )
            padding_offset = max_padding
        else:
            frame_padded = frame
            padding_offset = 0
        
        crops_128 = []
        crop_datas = []
        crop_idx = 0
        
        for bbox in bboxes:
            pxcenter = (bbox.xmin + bbox.xmax)//2 + padding_offset
            pycenter = (bbox.ymin + bbox.ymax)//2 + padding_offset
            pwidth = bbox.xmax - bbox.xmin
            pheight = bbox.ymax - bbox.ymin
            
            orig_bbox = type('obj', (object,), {
                'xmin': bbox.xmin,
                'xmax': bbox.xmax,
                'ymin': bbox.ymin,
                'ymax': bbox.ymax
            })()
            
            orig_data = {'width': pwidth, 'height': pheight, 'bbox': orig_bbox}
            
            # Make square
            if pwidth > pheight:
                pheight = pwidth
            elif pheight > pwidth:
                pwidth = pheight
            
            # Check bounds
            if (pycenter - pheight//2 < 0 or pycenter + pheight//2 > frame_padded.shape[0] or
                pxcenter - pwidth//2 < 0 or pxcenter + pwidth//2 > frame_padded.shape[1]):
                continue
            
            # Extract crop
            crop = frame_padded[
                pycenter - pheight//2 : pycenter + pheight//2,
                pxcenter - pwidth//2  : pxcenter + pwidth//2
            ]
            
            square_shape = crop.shape[:2]
            orig_data['square'] = square_shape
            crop_datas.append(orig_data)
            
            # Resize to 128x128
            crop_128 = cv2.resize(crop, (128, 128))
            
            # Save crop
            crop_path = os.path.join(dirs['crops'], f"{image_name}_crop_{crop_idx:02d}.jpg")
            cv2.imwrite(crop_path, cv2.cvtColor(crop_128, cv2.COLOR_RGB2BGR))
            crop_idx += 1
            
            # Prepare for segmentation
            x_tensor = self.preprocessing_fn(crop_128)
            x_tensor = self.to_tensor(x_tensor)
            crops_128.append(x_tensor)
        
        print(f"      ✓ Saved {crop_idx} crops to {dirs['crops']}")
        
        if len(crops_128) == 0:
            print("      ⚠️  No valid crops found, skipping segmentation steps")
            return True
        
        # STEP 3: Generate and save segmentation masks
        print("  [3/5] Generating segmentation masks...")
        crops_array = np.array(crops_128)
        x_tensor = torch.from_numpy(crops_array).to(self.DEVICE)
        
        with torch.no_grad():
            pr_masks = self.model.predict(x_tensor)
        
        pr_masks = pr_masks.squeeze().cpu().numpy()
        pr_masks = (torch.sigmoid(torch.from_numpy(pr_masks)).numpy() > 0.5).astype(np.uint8)
        
        masks = []
        num_masks = pr_masks.shape[0] if len(pr_masks.shape) > 2 else 1
        
        for i in range(num_masks):
            # Save 128x128 mask
            mask_128 = (pr_masks[i] * 255).astype(np.uint8)
            mask_path = os.path.join(dirs['masks'], f"{image_name}_mask_{i:02d}.jpg")
            cv2.imwrite(mask_path, mask_128)
            
            # Resize to original crop size
            mask_resized = cv2.resize(pr_masks[i], crop_datas[i]['square'])
            
            halfpoint = crop_datas[i]['square'][0]//2
            mask_cropped = mask_resized[
                halfpoint - crop_datas[i]['height']//2 : halfpoint + crop_datas[i]['height']//2,
                halfpoint - crop_datas[i]['width']//2  : halfpoint + crop_datas[i]['width']//2,
            ]
            masks.append(mask_cropped)
        
        print(f"      ✓ Saved {num_masks} masks to {dirs['masks']}")
        
        # STEP 4: Merge segmentations onto original image
        print("  [4/5] Merging segmentations...")
        step4_image = frame.copy()
        
        # Draw bounding boxes
        overlay = step4_image.copy()
        for bbox in bboxes:
            cv2.rectangle(overlay,
                        (bbox.xmin, bbox.ymin),
                        (bbox.xmax, bbox.ymax),
                        (80, 80, 80), -1)
        step4_image = cv2.addWeighted(overlay, 0.3, step4_image, 0.7, 0)
        
        # Draw segmentation masks
        for i, m in enumerate(masks):
            # Clean up mask
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
            
            # Filter by area
            min_contour_area = 150
            tmp = cv2.resize(m, (crop_datas[i]['width'], crop_datas[i]['height']))
            tmp = (tmp * 255).astype('uint8')
            contours, _ = cv2.findContours(tmp, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            contours = [cnt for cnt in contours if cv2.contourArea(cnt) > min_contour_area]
            
            if len(contours) == 0:
                continue
            
            # Create white mask overlay
            mask_overlay = np.zeros((crop_datas[i]['height'], crop_datas[i]['width'], 3), dtype=np.uint8)
            cv2.drawContours(mask_overlay, contours, -1, (255, 255, 255), -1)
            
            # Get crop region
            crop = step4_image[
                crop_datas[i]['bbox'].ymin : crop_datas[i]['bbox'].ymax,
                crop_datas[i]['bbox'].xmin : crop_datas[i]['bbox'].xmax
            ]
            
            if crop.size == 0:
                continue
            
            # Ensure dimensions match
            if mask_overlay.shape[:2] != crop.shape[:2]:
                if crop.shape[0] > 0 and crop.shape[1] > 0:
                    mask_overlay = cv2.resize(mask_overlay, (crop.shape[1], crop.shape[0]))
                else:
                    continue
            
            # Blend mask
            crop_with_mask = cv2.addWeighted(crop, 0.6, mask_overlay, 0.4, 0)
            
            # Put back
            step4_image[
                crop_datas[i]['bbox'].ymin : crop_datas[i]['bbox'].ymax,
                crop_datas[i]['bbox'].xmin : crop_datas[i]['bbox'].xmax
            ] = crop_with_mask
        
        # Save step 4
        step4_path = os.path.join(dirs['segmented'], f"{image_name}_segmented.jpg")
        cv2.imwrite(step4_path, cv2.cvtColor(step4_image, cv2.COLOR_RGB2BGR))
        print(f"      ✓ Saved: {step4_path}")
        
        # STEP 5: Apply lane detection
        print("  [5/5] Applying lane detection...")
        step5_image = step4_image.copy()
        
        if self.lane_detector is not None:
            try:
                lane_results = self.lane_detector.predict(
                    source=step5_image,
                    conf=0.25,
                    iou=0.45,
                    verbose=False,
                    device=self.DEVICE
                )
                
                if len(lane_results) > 0 and lane_results[0].masks is not None:
                    masks_lane = lane_results[0].masks.data.cpu().numpy()
                    
                    if len(masks_lane) > 0:
                        lane_mask = masks_lane[0]
                        lane_mask_resized = cv2.resize(lane_mask, (step5_image.shape[1], step5_image.shape[0]))
                        lane_mask_binary = (lane_mask_resized > 0.5).astype(np.uint8)
                        
                        # Green overlay
                        overlay = step5_image.copy()
                        overlay[lane_mask_binary == 1] = [0, 255, 0]
                        step5_image = cv2.addWeighted(step5_image, 0.85, overlay, 0.15, 0)
                        
                        # Draw boundaries
                        contours, _ = cv2.findContours(lane_mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        if len(contours) > 0:
                            largest_contour = max(contours, key=cv2.contourArea)
                            cv2.drawContours(step5_image, [largest_contour], -1, (0, 255, 0), 3)
                        
                        # Draw centerline
                        step5_image = self._draw_lane_centerline(step5_image, lane_mask_binary)
            
            except Exception as e:
                print(f"      ⚠️  Lane detection error: {e}")
        
        # Save step 5
        step5_path = os.path.join(dirs['lane'], f"{image_name}_with_lane.jpg")
        cv2.imwrite(step5_path, cv2.cvtColor(step5_image, cv2.COLOR_RGB2BGR))
        print(f"      ✓ Saved: {step5_path}")
        
        print(f"✓ Completed: {image_name}\n")
        return True
    
    def _calculate_max_padding(self, frame, bboxes):
        """Calculate maximum padding needed"""
        max_padding = 0
        
        for bbox in bboxes:
            pxcenter = (bbox.xmin + bbox.xmax)//2
            pycenter = (bbox.ymin + bbox.ymax)//2
            pwidth = bbox.xmax - bbox.xmin
            pheight = bbox.ymax - bbox.ymin
            
            if pwidth > pheight:
                pheight = pwidth
            elif pheight > pwidth:
                pwidth = pheight
            
            needed_top = max(0, -(pycenter - pheight//2))
            needed_bottom = max(0, (pycenter + pheight//2) - frame.shape[0])
            needed_left = max(0, -(pxcenter - pwidth//2))
            needed_right = max(0, (pxcenter + pwidth//2) - frame.shape[1])
            
            max_padding = max(max_padding, needed_top, needed_bottom, needed_left, needed_right)
        
        return max_padding
    
    def _draw_lane_centerline(self, frame, lane_mask):
        """Draw centerline through lane mask"""
        height, width = lane_mask.shape
        centerline_points = []
        
        for y in range(0, height, 20):
            row = lane_mask[y, :]
            lane_pixels = np.where(row > 0)[0]
            
            if len(lane_pixels) > 0:
                center_x = int(np.mean(lane_pixels))
                centerline_points.append((center_x, y))
        
        if len(centerline_points) >= 2:
            for i in range(len(centerline_points) - 1):
                cv2.line(frame, centerline_points[i], centerline_points[i+1], (255, 255, 0), 5)
            
            if len(centerline_points) >= 4:
                bottom_point = centerline_points[-1]
                direction_point = centerline_points[-4]
                cv2.arrowedLine(frame, bottom_point, direction_point, (0, 255, 0), 8, tipLength=0.3)
        
        return frame


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description='Visualize vine trunk segmentation pipeline steps'
    )
    
    parser.add_argument(
        '--input_dir',
        type=str,
        required=True,
        help='Directory with input images'
    )
    
    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help='Directory to save pipeline step visualizations'
    )
    
    parser.add_argument(
        '--yolo_weights',
        type=str,
        default='models/yolov11n_best.pt',
        help='Path to YOLOv11n trunk detector weights'
    )
    
    parser.add_argument(
        '--seg_weights',
        type=str,
        default='models/segformer_mit_b0.pth',
        help='Path to segmentation model weights'
    )
    
    parser.add_argument(
        '--encoder',
        type=str,
        default='mit_b0',
        help='Encoder architecture'
    )
    
    parser.add_argument(
        '--model_type',
        type=str,
        default='segformer',
        choices=['segformer'],
        help='Segmentation model type'
    )
    
    parser.add_argument(
        '--lane_weights',
        type=str,
        default='models/yolov11n_lane_best.pt',
        help='Path to lane detection weights'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        help='Device for inference'
    )
    
    args = parser.parse_args()
    
    # Find images
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
    image_files = set()
    for ext in image_extensions:
        image_files.update(Path(args.input_dir).glob(f"*{ext}"))
        image_files.update(Path(args.input_dir).glob(f"*{ext.upper()}"))
    
    image_files = sorted(list(image_files))
    
    if len(image_files) == 0:
        print(f"⚠️  No images found in: {args.input_dir}")
        return
    
    print(f"\n{'='*60}")
    print(f"Pipeline Step Visualization")
    print(f"{'='*60}")
    print(f"Input Directory: {args.input_dir}")
    print(f"Output Directory: {args.output_dir}")
    print(f"Number of Images: {len(image_files)}")
    print(f"{'='*60}\n")
    
    # Initialize visualizer
    visualizer = PipelineVisualizer(
        yolo_weights=args.yolo_weights,
        segmentation_weights=args.seg_weights,
        encoder=args.encoder,
        device=args.device,
        model_type=args.model_type,
        lane_weights=args.lane_weights
    )
    
    # Process images
    print(f"\n{'='*60}")
    print("Processing images...")
    print(f"{'='*60}\n")
    
    successful = 0
    failed = 0
    
    for image_path in image_files:
        success = visualizer.process_image_steps(image_path, args.output_dir)
        if success:
            successful += 1
        else:
            failed += 1
    
    # Summary
    print(f"\n{'='*60}")
    print("Processing completed!")
    print(f"{'='*60}")
    print(f"✓ Successful: {successful}/{len(image_files)}")
    if failed > 0:
        print(f"❌ Failed: {failed}/{len(image_files)}")
    print(f"Results saved in: {args.output_dir}")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
