# Segmentation Models

This folder contains the implementation and evaluation of various deep learning segmentation models for vinetrunk detection, comparing traditional CNNs with modern Transformer-based architectures.

## Contents

### Notebooks

- **`train_segmentation_models.ipynb`**: Trains multiple CNN-based segmentation models (DeepLabV3+, PSPNet, Linknet, U-Net++, PAN, MANet) with various encoder backbones (EfficientNet-B0, MobileNet-V2) on the vinetrunk dataset.

- **`train_transformer_models.ipynb`**: Trains modern architectures including SegFormer (Transformer-based) and MobileOne with optimized hyperparameters for vinetrunk segmentation.

- **`evaluate_performance.ipynb`**: Evaluates trained CNN models on validation data, computing IoU scores and generating performance metrics.

- **`evaluate_transformer_performance.ipynb`**: Evaluates Transformer-based models and compares their performance against traditional CNN architectures.

### Directories

- **`SegmentationModels/`**: Structure for checkpoints, training logs, performance metrics, and visualizations for traditional CNN-based segmentation models (DeepLabV3+, PSPNet, Linknet, U-Net++, PAN, MANet) with EfficientNet-B0 and MobileNet-V2 backbones. Checkpoints are not included in this repository as they exceed GitHub size limitations.

- **`SegmentationModels_NewArchitectures/`**: Structure for checkpoints, logs, and results for modern architectures (SegFormer, MobileOne) trained on the vinetrunk dataset. Checkpoints are not included in this repository as they exceed GitHub size limitations.
