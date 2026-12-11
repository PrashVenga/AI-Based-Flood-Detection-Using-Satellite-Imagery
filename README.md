
# AI-Based Flood Detection Using Satellite Imagery

## Project Overview

This final-year engineering project investigates the use of deep-learning
semantic segmentation techniques for detecting and visualising water areas
from Sentinel-1 satellite imagery during flood events.

The project compares three established segmentation architectures:

- Fully Convolutional Network (FCN)
- U-Net
- DeepLabV3

The selected model will be integrated into a proof-of-concept
decision-support prototype.

## Dataset

The project uses the hand-labelled subset of the Sen1Floods11 dataset,
with Sentinel-1 VV and VH polarisation channels.

Official dataset:
https://github.com/cloudtostreet/Sen1Floods11

The dataset is not included in this repository due to its size.

## Repository Structure

| Script | Purpose |
|---|---|
| dataset_explorer.py | Initial SEN12FLOOD dataset exploration |
| sen1floods11_validator.py | Sen1Floods11 dataset validation |
| visualize.py | Satellite imagery and mask visualisation |
| preprocessing.py | Data preprocessing and PyTorch DataLoaders |
| train.py | FCN-ResNet50 segmentation model training |
| train_unet.py | U-Net segmentation model training |
| train_deeplabv3.py | DeepLabV3 segmentation model training |
| evaluate.py | Independent test-set model evaluation |

## Development Environment

- Python
- Visual Studio Code
- PyTorch
- Google Colab
- GitHub

## Project Progress

- [x] Dataset exploration and validation
- [x] Data preprocessing
- [x] System design
- [x] Google Colab GPU configuration
- [x] FCN-ResNet50 implementation and training
- [x] U-Net implementation and training
- [x] DeepLabV3 implementation and training
- [x] Independent test-set evaluation
- [x] Comparative model analysis
- [x] Qualitative segmentation analysis
- [x] Model selection for prototype integration
- [ ] Decision-support prototype development
- [ ] System testing
- [ ] Final documentation and submission

## Model Training Results

All three segmentation architectures were trained for
10 epochs using an NVIDIA Tesla T4 GPU in Google Colab.

The best checkpoint for each architecture was selected
based on the highest validation Dice score.

| Metric | FCN-ResNet50 | U-Net | DeepLabV3 |
|---|---:|---:|---:|
| Selected Epoch | 8/10 | 9/10 | 10/10 |
| Training Loss | 0.1091 | 0.1407 | 0.0985 |
| Validation Loss | 0.1531 | 0.1415 | 0.1728 |
| Water IoU | 59.10% | **60.88%** | 55.08% |
| Dice Score | 74.29% | **75.69%** | 71.03% |
| Precision | 71.01% | **82.40%** | 68.18% |
| Recall | **77.89%** | 69.98% | 74.14% |

U-Net achieved the highest validation Dice score,
Water IoU and precision, while FCN achieved the
highest recall among the selected checkpoints.

## FCN-ResNet50 Training Results

### Training and Validation Loss

![FCN Loss Curve](outputs/training/fcn/fcn_loss_curve.png)

### Validation Performance

![FCN Validation Metrics](outputs/training/fcn/fcn_validation_metrics.png)

## U-Net Training Results

### Training and Validation Loss

![U-Net Loss Curve](outputs/training/unet/unet_loss_curve.png)

### Validation Performance

![U-Net Validation Metrics](outputs/training/unet/unet_validation_metrics.png)

## DeepLabV3 Training Results

### Training and Validation Loss

![DeepLabV3 Loss Curve](outputs/training/deeplabv3/deeplabv3_loss_curve.png)

### Validation Performance

![DeepLabV3 Validation Metrics](outputs/training/deeplabv3/deeplabv3_validation_metrics.png)

## Independent Test-Set Evaluation

All three models were evaluated using 90 samples from
the official Sen1Floods11 test subset.

The saved model checkpoints were evaluated using a CPU
environment in Google Colab without retraining.

Invalid pixels labelled as -1 were excluded from evaluation.

| Metric | FCN-ResNet50 | U-Net | DeepLabV3 |
|---|---:|---:|---:|
| Test Loss | 0.1738 | **0.1604** | 0.1726 |
| Water IoU | **64.15%** | 63.67% | 60.00% |
| Dice Score | **78.16%** | 77.80% | 75.00% |
| Precision | 78.19% | **84.24%** | 77.28% |
| Recall | **78.14%** | 72.28% | 72.85% |
| Pixel Accuracy | 94.54% | **94.84%** | 93.93% |

### Comparative Segmentation Performance

![Model Performance Comparison](outputs/evaluation/model_performance_comparison.png)

### Confusion Matrix Comparison

![Model Confusion Matrices](outputs/evaluation/model_confusion_matrices.png)

### Qualitative Segmentation Analysis

Three test samples with different levels of ground-truth
water coverage were selected for visual comparison.

![Qualitative Segmentation Comparison](outputs/evaluation/qualitative_comparison.png)

The selected examples suggest that all three models
are more effective at identifying larger, continuous
water bodies than smaller, fragmented water regions.

## Final Model Selection

**Selected Architecture: U-Net (ResNet50)**

**Selected Checkpoint: Epoch 9**

U-Net was selected for prototype integration based on:

- Highest validation Dice score: 75.69%
- Highest test precision: 84.24%
- Comparable test Dice performance to FCN

FCN achieved a test Dice score only 0.36 percentage points
higher than U-Net and demonstrated better recall.

U-Net was retained based on validation Dice as the
primary model selection criterion.

This selection does not establish U-Net as universally
superior to the other architectures.

## Experimental Files

### Training

- [FCN Training Script](scripts/train.py)
- [U-Net Training Script](scripts/train_unet.py)
- [DeepLabV3 Training Script](scripts/train_deeplabv3.py)
- [FCN Training History](outputs/training/fcn/fcn_training_history.csv)
- [U-Net Training History](outputs/training/unet/unet_training_history.csv)
- [DeepLabV3 Training History](outputs/training/deeplabv3/deeplabv3_training_history.csv)
- [Google Colab Training Notebook](notebooks/FYP_Model_Training.ipynb)

### Evaluation

- [Model Evaluation Script](scripts/evaluate.py)
- [Google Colab Evaluation Notebook](notebooks/FYP_Model_Evaluation.ipynb)
- [Test-Set Evaluation Results](outputs/evaluation/model_comparison.csv)
- [Training Normalisation Statistics](outputs/preprocessing/normalisation_stats.json)

## Model Checkpoints

Trained model checkpoints are stored separately due to
their file size.

The selected U-Net checkpoint will be used during
prototype development.

The original training normalisation statistics are
retained to ensure consistent preprocessing during inference.

## Limitations

- Each architecture was trained for a fixed budget of 10 epochs.
- Extensive hyperparameter optimisation was not conducted.
- Smaller and fragmented water regions may remain undetected.
- Predictions may include permanent water bodies rather than
  exclusively newly flooded areas.

## Disclaimer

This system is an academic proof-of-concept prototype intended to
support the interpretation of satellite-derived water predictions.

It is not an operational emergency-management system.