# Semi-Supervised Vine Trunk Segmentation

This repository contains the complete implementation of a semi-supervised learning approach for vine trunk segmentation in vineyard images, developed as part of a bachelor thesis project.

## Project Overview

The project combines object detection (YOLO) with semantic segmentation models (CNN and Transformer-based architectures) using semi-supervised learning techniques to achieve robust vinetrunk detection with limited labeled data.

This work is based on the methodology presented in:

**Slaviček, P.; Hrabar, I.; Kovačić, Z.** *Generating a Dataset for Semantic Segmentation of Vine Trunks in Vineyards Using Semi-Supervised Learning and Object Detection.* Robotics 2024, 13(2), 20. https://doi.org/10.3390/robotics13020020

## Repository Structure

### 📁 `datasets/`

Structure for all datasets used and generated throughout the project. Due to high storage requirements, datasets are not included in this repository as they exceed GitHub size limitations.

## 📦 Datasets and Model Weights

All datasets, model weights, and example videos are provided via **Zenodo** (excluded from GitHub due to file size):

**🔗 Download Link:** [https://doi.org/10.5281/zenodo.18504428](https://doi.org/10.5281/zenodo.18504428)

### After Download:
1. Download the Zenodo archive
2. Extract the contents
3. Place the files in the corresponding folders:
   - Model weights → `vine_pipeline/models/`, `segmentation_models/SegmentationModels/checkpoints/`, etc.
   - Datasets → `datasets/`
   - Example videos → `vine_pipeline/dataset/videos/`

### 📁 `yolo_detection/`

YOLOv11-based object detection for vine trunk localization in vineyard images.

### 📁 `segmentation_models/`

Training and evaluation of various segmentation models (CNN and Transformer-based architectures) for vine trunk segmentation.

### 📁 `SSL_ELN/`

Semi-supervised learning using the SSL-ELN framework for pseudo-label generation and training with limited labeled data.

### 📁 `vine_pipeline/`

End-to-end inference pipeline for automated vine trunk analysis in new vineyard images and videos.
