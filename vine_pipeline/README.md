# 🍇 Vine Trunk Segmentation Pipeline

Pipeline for detection and segmentation of vine trunks using **YOLOv11n** (Detection) + **SegFormer** (Segmentation).

---

## 📋 Script Overview

### Main Scripts

| Script | Function |
|--------|----------|
| **`run_pipeline.py`** | **Batch processing** of images and videos. Main entry point for the pipeline. |
| **`vine_segmentation.py`** | **Core pipeline class** with complete logic for detection + segmentation. |
| **`visualize_pipeline_steps.py`** | **Debug tool**: Saves each pipeline step separately (BBoxes, Crops, Masks, etc.). |
| **`yolo_detector.py`** | **YOLOv11n Detector class** for vine trunk detection. |

---

## 🎯 Pipeline Workflow

1. **Load** - Read image/video
2. **Detection** - YOLOv11n detects vine trunks → Bounding Boxes
3. **Cropping** - Crop and scale to 128×128
4. **Segmentation** - SegFormer creates binary masks
5. **Back-projection** - Project masks back to original image
6. **Visualization** - Draw contours and save

---

## 🛠️ Installation

```powershell
# Virtual Environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# Dependencies
pip install -r requirements.txt
```

---

## 🔑 Model Weights

**Place all files in the models/ folder:**
```
vine_pipeline/
├── models/
│   ├── yolov11n_best.pt           # YOLOv11n weights (Trunk Detection)
│   ├── segformer_mit_b0.pth       # SegFormer weights (Segmentation)
│   └── yolov11n_lane_best.pt      # YOLOv11n weights (Lane/Row Detection - Optional)
├── yolo_detector.py
└── vine_segmentation.py
```

---

## 🚀 Quick Start

### **1. Process Images**
```powershell
python run_pipeline.py --input_dir dataset/images --output_dir dataset/results
```

### **2. Process Videos**
```powershell
python run_pipeline.py --input_dir dataset/videos --output_dir dataset/results --mode video
```
Supported formats: `.mp4`, `.avi`, `.mov`, `.mkv`, `.flv`, `.wmv`

### **3. Visualize Pipeline Steps (Debug)**
```powershell
python visualize_pipeline_steps.py --input_dir dataset/images --output_dir dataset/pipeline_steps
```
Creates folders for each step: `1_bboxes`, `2_crops`, `3_masks`, `4_segmented`, `5_lane`

---

## ⚙️ Advanced Options

### **With Custom Model Weights:**
```powershell
python run_pipeline.py `
    --input_dir dataset/videos `
    --output_dir results `
    --mode video `
    --yolo_weights models/yolov11n_best.pt `
    --seg_weights models/segformer_mit_b0.pth `
    --device cuda `
    --resize_factor 2
```

### **Available Parameters:**
| Parameter | Description | Default |
|-----------|-------------|---------|
| `--mode` | `image` or `video` | `image` |
| `--yolo_weights` | Path to YOLOv11n weights | `models/yolov11n_best.pt` |
| `--seg_weights` | Path to segmentation weights | `models/segformer_mit_b0.pth` |
| `--encoder` | Encoder architecture | `mit_b0` |
| `--device` | `cuda` or `cpu` | `cuda` |
| `--resize_factor` | Image/video downscaling | `1` |
| `--lane_detection` | Enable lane/row detection | `False` |

---

## 🛣️ Lane/Row Detection (Optional)

The pipeline includes an optional lane detection feature for robot navigation using a separate YOLOv11n model.

### **Enable Lane Detection:**
```powershell
python run_pipeline.py `
    --input_dir dataset/images `
    --output_dir dataset/results `
    --lane_detection
```

**What it does:**
- Detects vine rows/lanes using `yolov11n_lane_best.pt`
- Calculates center line for robot navigation
- Overlays lane visualization on output images/videos
- Useful for autonomous vineyard navigation

---

## 🔑 Model Weights

**Required files in the models/ folder:**
```
vine_pipeline/
├── models/
│   ├── yolov11n_best.pt           # YOLOv11n weights (Trunk Detection)
│   ├── segformer_mit_b0.pth       # SegFormer weights (Segmentation)
│   └── yolov11n_lane_best.pt      # YOLOv11n weights (Lane/Row Detection - Optional)
```

---

## 🛣️ Lane/Row Detection (Optional)

The pipeline includes an optional lane detection feature for robot navigation using a separate YOLOv11n model.

### **Enable Lane Detection:**
```powershell
python run_pipeline.py `
    --input_dir dataset/images `
    --output_dir dataset/results `
    --lane_detection
```

**What it does:**
- Detects vine rows/lanes using `yolov11n_lane_best.pt`
- Calculates center line for robot navigation
- Overlays lane visualization on output images/videos
- Useful for autonomous vineyard navigation

---

## ⚙️ Adjust Detection Parameters

In [vine_segmentation.py](vine_segmentation.py) or [yolo_detector.py](yolo_detector.py):
```python
self.detector = TorchDetector(
    weights_path=yolo_weights,
    conf_thres=0.5,   # Lower = more detections
    iou_thres=0.45    # NMS threshold
)
```

---

## 📊 Pipeline Details

### **Image Processing:**
```
Image (HxWx3)
  ↓
YOLOv11n → [BBox₁, BBox₂, ...]
  ↓
Cropping → [128×128, 128×128, ...]
  ↓
SegFormer → [Mask₁, Mask₂, ...]
  ↓
Back-projection → Final Image (HxWx3)
```

### **Video Processing:**
- **Format:** MP4 (mp4v codec)
- **FPS:** Same as input video
- **Resolution:** Same as input video
- **Filename:** `{original_name}_segmented.mp4`

---
