# YOLO Detection

This folder contains notebooks and resources for training and deploying a YOLOv11 object detection model to identify vine trunks in vineyard images.

## Contents

### Notebooks

- **`train_yolo11_model.ipynb`**: Trains a YOLOv11 nano model on the combined vinetrunk dataset for 100 epochs with optimized hyperparameters.

- **`train_yolo11_lane_detection.ipynb`**: Trains a YOLOv11 nano segmentation model for lane detection in vineyard rows. Includes data preparation, training with augmentation settings, and model evaluation.

- **`generate_trunk_crops.ipynb`**: Uses the trained YOLO model to detect vine trunks and extract 128x128 square crops for downstream segmentation tasks.

- **`validate_yolo11_performance.ipynb`**: Validates the trained model on unseen vineyard images and visualizes detection results.

### Directories

- **`models/`**: Structure for saved model weights and checkpoints from trained YOLOv11 models. Models are not included in this repository as they exceed GitHub size limitations.
