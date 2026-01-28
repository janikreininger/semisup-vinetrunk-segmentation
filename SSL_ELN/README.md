# SSL-ELN (Semi-Supervised Learning with Enforced Label Network)

This folder contains the implementation of SSL-ELN for semi-supervised vinetrunk segmentation, adapted from the original paper.

## Contents

### Main Files

- **`train_ssl_eln.ipynb`**: Trains the SSL-ELN model on labeled and unlabeled vinetrunk data using ResNet backbones (50/101) with configurable hyperparameters.

- **`generate_pseudo_labels.py`**: Generates pseudo-labels from the trained model for unlabeled images and organizes them into train/validation splits.

- **`exploratory_data_analysis.ipynb`**: Analyzes the vinetrunk dataset, visualizes class distributions, and explores data characteristics.

### Directories

- **`SSL_ELN/`**: Contains the slightly modified source code from the original SSL-ELN paper, including model architectures, dataset loaders, and training utilities.

- **`checkpoints/`**: Structure for saved model weights and checkpoints from training runs. Checkpoints are not included in this repository as they exceed GitHub size limitations (e.g., `res50_best.pth`, `res101_best.pth`).

- **`evaluation/`**: Contains evaluation scripts and results:
  - `evaluate_model.py`: Computes quantitative metrics (mIoU, Precision, Recall, F1-Score) on the validation set.
  - `visualize_predictions.py`: Generates 4-panel visualizations (original, prediction, confidence, overlay) for qualitative inspection.
  - Subdirectories store evaluation metrics, predictions, and visualization images.
