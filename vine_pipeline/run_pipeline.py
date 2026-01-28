"""
Batch Processing - Batch processing of images and videos for Vine Trunk Segmentation

This script processes a folder of images or videos and runs the complete pipeline
process (Detection + Segmentation) for each file.

Usage:
    Images: python batch_process.py --input_dir /path/to/images --output_dir /path/to/output
    Videos: python batch_process.py --input_dir /path/to/videos --output_dir /path/to/output --mode video
"""

import os
import cv2
import argparse
from pathlib import Path
from tqdm import tqdm
import numpy as np

from vine_segmentation import VineSegmentation


def process_single_image(vineseg, image_path, output_dir, save_visualization=True, save_masks=False):
    """
    Processes a single image.
    
    Args:
        vineseg: VineSegmentation instance
        image_path: Path to input image
        output_dir: Output directory
        save_visualization: Save visualization with contours
        save_masks: Save binary masks
        
    Returns:
        True if successful, False on error
    """
    try:
        # Load image
        frame = cv2.imread(str(image_path))
        
        if frame is None:
            print(f"⚠️  Could not load image: {image_path}")
            return False
        
        # Run segmentation
        seg_frame = vineseg.detect(frame)
        
        # Create output path
        image_name = Path(image_path).stem
        
        if save_visualization:
            # Save visualized result
            output_path = os.path.join(output_dir, f"{image_name}_segmented.jpg")
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            # detect() returns RGB, convert back to BGR for saving
            seg_frame_bgr = cv2.cvtColor(seg_frame, cv2.COLOR_RGB2BGR)
            cv2.imwrite(output_path, seg_frame_bgr)
        
        return True
        
    except Exception as e:
        print(f"❌ Error processing {image_path}: {e}")
        return False


def process_image_directory(input_dir, output_dir, 
                           yolo_weights='models/yolov11n_best.pt',
                           seg_weights='models/segformer_mit_b0.pth',
                           encoder='mit_b0',
                           device='cuda',
                           resize_factor=1,
                           model_type='segformer',
                           detection_only=False,
                           lane_detection=False):
    """
    Processes all images in a directory.
    
    Args:
        input_dir: Input directory with images
        output_dir: Output directory for results
        yolo_weights: Path to YOLOv11n weights
        seg_weights: Path to segmentation model weights
        encoder: Encoder architecture
        device: Device for inference
        resize_factor: Resize factor
        model_type: Model architecture ('segformer')
        detection_only: If True, only show bounding boxes without segmentation
        lane_detection: Enable lane/row detection for robot navigation
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Supported image formats
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
    
    # Find all images (using set to avoid duplicates on case-insensitive filesystems)
    image_files = set()
    for ext in image_extensions:
        image_files.update(Path(input_dir).glob(f"*{ext}"))
        image_files.update(Path(input_dir).glob(f"*{ext.upper()}"))
    
    image_files = sorted(list(image_files))  # Convert to sorted list
    
    if len(image_files) == 0:
        print(f"⚠️  No images found in: {input_dir}")
        return
    
    print(f"\n{'='*60}")
    print(f"Starting Batch Processing")
    print(f"{'='*60}")
    print(f"Input Directory: {input_dir}")
    print(f"Output Directory: {output_dir}")
    print(f"Number of Images: {len(image_files)}")
    print(f"{'='*60}\n")
    
    # Initialize pipeline
    print("Initializing Vine Segmentation Pipeline...\n")
    vineseg = VineSegmentation(
        yolo_weights=yolo_weights,
        segmentation_weights=seg_weights,
        encoder=encoder,
        device=device,
        resize_factor=resize_factor,
        model_type=model_type,
        detection_only=detection_only,
        lane_detection=lane_detection
    )
    
    print(f"\n{'='*60}")
    print("Starting image processing...")
    print(f"{'='*60}\n")
    
    # Process all images
    successful = 0
    failed = 0
    
    for image_path in tqdm(image_files, desc="Processing Images"):
        success = process_single_image(vineseg, image_path, output_dir)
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
    print(f"Results saved in: {output_dir}")
    print(f"{'='*60}\n")


def process_single_video(vineseg, video_path, output_dir, resize_factor=1, output_scale=1.0):
    """
    Processes a single video file.
    
    Args:
        vineseg: VineSegmentation instance
        video_path: Path to input video
        output_dir: Output directory
        resize_factor: Resize factor for processing (internal)
        output_scale: Scale factor for output video (0.5 = half resolution)
        
    Returns:
        True if successful, False on error
    """
    try:
        # Open video
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            print(f"⚠️  Could not open video: {video_path}")
            return False
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        # Fallback if FPS cannot be detected
        if fps == 0 or fps is None:
            print(f"⚠️  Warning: Could not detect FPS, using default 30 FPS")
            fps = 30.0
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Apply output scaling if needed
        output_width = int(width * output_scale)
        output_height = int(height * output_scale)
        
        # Ensure even dimensions (required by some codecs)
        output_width = output_width if output_width % 2 == 0 else output_width - 1
        output_height = output_height if output_height % 2 == 0 else output_height - 1
        
        # Create output path
        video_name = Path(video_path).stem
        output_path = os.path.join(output_dir, f"{video_name}_segmented.mp4")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Initialize video writer with H.264 codec for better compatibility
        # Try different codecs in order of preference
        codecs = [
            ('mp4v', 'MPEG-4'),  # Most compatible, avoids OpenH264 library issues
            ('avc1', 'H.264'),   # Better quality if available
        ]
        
        out = None
        for fourcc_str, codec_name in codecs:
            fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
            out = cv2.VideoWriter(output_path, fourcc, fps, (output_width, output_height))
            if out.isOpened():
                break
            out.release()
        
        if not out or not out.isOpened():
            print(f"⚠️  Could not create output video: {output_path}")
            cap.release()
            return False
        
        # Process frames with progress bar
        frame_count = 0
        pbar = tqdm(total=total_frames, desc=f"Processing {video_name}", leave=False)
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                break
            
            # Run segmentation
            seg_frame = vineseg.detect(frame)
            
            # Convert RGB back to BGR for video writer
            seg_frame_bgr = cv2.cvtColor(seg_frame, cv2.COLOR_RGB2BGR)
            
            # Resize output if needed
            if output_scale != 1.0:
                seg_frame_bgr = cv2.resize(seg_frame_bgr, (output_width, output_height), 
                                          interpolation=cv2.INTER_LINEAR)
            
            # Write frame
            out.write(seg_frame_bgr)
            
            frame_count += 1
            pbar.update(1)
        
        pbar.close()
        
        # Release resources
        cap.release()
        out.release()
        
        return True
        
    except Exception as e:
        print(f"❌ Error processing {video_path}: {e}")
        return False


def process_video_directory(input_dir, output_dir,
                           yolo_weights='models/yolov11n_best.pt',
                           seg_weights='models/segformer_mit_b0.pth',
                           encoder='mit_b0',
                           device='cuda',
                           resize_factor=1,
                           model_type='segformer',
                           output_scale=1.0,
                           detection_only=False,
                           lane_detection=False):
    """
    Processes all videos in a directory.
    
    Args:
        input_dir: Input directory with videos
        output_dir: Output directory for results
        yolo_weights: Path to YOLOv11n weights
        seg_weights: Path to segmentation model weights
        encoder: Encoder architecture
        device: Device for inference
        resize_factor: Resize factor
        model_type: Model architecture ('segformer')
        output_scale: Scale factor for output videos (0.5 = 1080p from 4K)
        detection_only: If True, only show bounding boxes without segmentation
        lane_detection: Enable lane/row detection for robot navigation
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Supported video formats
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv']
    
    # Find all videos
    video_files = set()
    for ext in video_extensions:
        video_files.update(Path(input_dir).glob(f"*{ext}"))
        video_files.update(Path(input_dir).glob(f"*{ext.upper()}"))
    
    video_files = sorted(list(video_files))
    
    if len(video_files) == 0:
        print(f"⚠️  No videos found in: {input_dir}")
        return
    
    print(f"\n{'='*60}")
    print(f"Starting Video Batch Processing")
    print(f"{'='*60}")
    print(f"Input Directory: {input_dir}")
    print(f"Output Directory: {output_dir}")
    print(f"Number of Videos: {len(video_files)}")
    print(f"{'='*60}\n")
    
    # Initialize pipeline
    print("Initializing Vine Segmentation Pipeline...\n")
    vineseg = VineSegmentation(
        yolo_weights=yolo_weights,
        segmentation_weights=seg_weights,
        encoder=encoder,
        device=device,
        resize_factor=resize_factor,
        model_type=model_type,
        detection_only=detection_only,
        lane_detection=lane_detection
    )
    
    print(f"\n{'='*60}")
    print("Starting video processing...")
    print(f"{'='*60}\n")
    
    # Process all videos
    successful = 0
    failed = 0
    
    for video_path in video_files:
        print(f"\nProcessing: {video_path.name}")
        success = process_single_video(vineseg, video_path, output_dir, resize_factor, output_scale)
        if success:
            successful += 1
            print(f"✓ Completed: {video_path.name}")
        else:
            failed += 1
            print(f"❌ Failed: {video_path.name}")
    
    # Summary
    print(f"\n{'='*60}")
    print("Video Processing completed!")
    print(f"{'='*60}")
    print(f"✓ Successful: {successful}/{len(video_files)}")
    if failed > 0:
        print(f"❌ Failed: {failed}/{len(video_files)}")
    print(f"Results saved in: {output_dir}")
    print(f"{'='*60}\n")


def main():
    """Main function with argument parsing."""
    parser = argparse.ArgumentParser(
        description='Batch processing of images and videos for Vine Trunk Segmentation'
    )
    
    parser.add_argument(
        '--input_dir',
        type=str,
        required=True,
        help='Directory with input images or videos'
    )
    
    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help='Directory for output results'
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        default='image',
        choices=['image', 'video'],
        help='Processing mode: image or video (default: image)'
    )
    
    parser.add_argument(
        '--yolo_weights',
        type=str,
        default='models/yolov11n_best.pt',
        help='Path to YOLOv11n weights (default: models/yolov11n_best.pt)'
    )
    
    parser.add_argument(
        '--seg_weights',
        type=str,
        default='models/segformer_mit_b0.pth',
        help='Path to segmentation model weights (default: models/segformer_mit_b0.pth)'
    )
    
    parser.add_argument(
        '--encoder',
        type=str,
        default=None,
        help='Encoder architecture (auto-detected from seg_weights if not specified)'
    )
    
    parser.add_argument(
        '--model_type',
        type=str,
        default=None,
        choices=['segformer', None],
        help='Segmentation model type (auto-detected from seg_weights if not specified)'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        help='Device for inference (default: cuda)'
    )
    
    parser.add_argument(
        '--resize_factor',
        type=int,
        default=1,
        help='Resize factor for images (default: 1, no downscaling)'
    )
    
    parser.add_argument(
        '--output_scale',
        type=float,
        default=1.0,
        help='Output video scale factor (default: 1.0, recommended: 0.5 for 4K->1080p)'
    )
    
    parser.add_argument(
        '--detection_only',
        action='store_true',
        help='Only show bounding boxes without segmentation (for debugging detection quality)'
    )
    parser.add_argument(
        '--lane_detection',
        action='store_true',
        help='Enable lane/row detection for robot navigation'
    )
    
    
    args = parser.parse_args()
    
    # Debug output
    if args.detection_only:
        print("🔍 Detection-Only Mode: ENABLED")
    
    # Auto-detect model_type and encoder from seg_weights filename
    seg_weights_lower = args.seg_weights.lower()
    
    if args.model_type is None:
        if 'segformer' in seg_weights_lower:
            args.model_type = 'segformer'
            print(f"Auto-detected model type: SegFormer")
        else:
            args.model_type = 'segformer'  # Default
            print(f"Using default model type: SegFormer")
    
    if args.encoder is None:
        if 'mit_b0' in seg_weights_lower or 'mitb0' in seg_weights_lower:
            args.encoder = 'mit_b0'
        else:
            # Default to mit_b0 for SegFormer
            args.encoder = 'mit_b0'
        print(f"Auto-detected encoder: {args.encoder}")
    
    # Process based on mode
    if args.mode == 'image':
        process_image_directory(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            yolo_weights=args.yolo_weights,
            seg_weights=args.seg_weights,
            encoder=args.encoder,
            device=args.device,
            resize_factor=args.resize_factor,
            model_type=args.model_type,
            detection_only=args.detection_only,
            lane_detection=args.lane_detection
        )
    elif args.mode == 'video':
        process_video_directory(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            yolo_weights=args.yolo_weights,
            seg_weights=args.seg_weights,
            encoder=args.encoder,
            device=args.device,
            resize_factor=args.resize_factor,
            model_type=args.model_type,
            output_scale=args.output_scale,
            detection_only=args.detection_only,
            lane_detection=args.lane_detection
        )


if __name__ == '__main__':
    main()
