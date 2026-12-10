
# AI-Based Flood Detection Using Satellite Imagery

## Project Overview

This final-year engineering project investigates the use of deep-learning
semantic segmentation techniques for detecting and visualising water areas
from Sentinel-1 satellite imagery during flood events.

The project aims to compare three established segmentation architectures:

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
| evaluate.py | Model performance evaluation |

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
- [ ] Independent test-set evaluation
- [ ] Comparative model analysis
- [ ] Decision-support prototype development
- [ ] System testing
- [ ] Final documentation and submission

## Preliminary Model Results

All three segmentation architectures were trained for
10 epochs using an NVIDIA Tesla T4 GPU in Google Colab.

The best checkpoint for each architecture was selected
based on the highest validation Dice score.

| Metric | FCN-ResNet50 | U-Net | DeepLabV3 |
|---|---:|---:|---:|
| Selected Epoch | 8/10 | 9/10 | 10/10 |
| Training Loss | 0.1091 | 0.1407 | 0.0985 |
| Validation Loss | 0.1531 | 0.1415 | 0.1728 |
| Water IoU | 59.10% | 60.88% | 55.08% |
| Dice Score | 74.29% | 75.69% | 71.03% |
| Precision | 71.01% | 82.40% | 68.18% |
| Recall | 77.89% | 69.98% | 74.14% |

U-Net achieved the highest validation Dice score,
Water IoU and precision, while FCN achieved the
highest recall among the selected checkpoints.

DeepLabV3 achieved its best validation Dice score
at the final epoch.

These results represent validation performance only.
Independent test-set evaluation will be conducted
before selecting the final model for the prototype.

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

## Experimental Files

- [FCN Training Script](scripts/train.py)
- [U-Net Training Script](scripts/train_unet.py)
- [DeepLabV3 Training Script](scripts/train_deeplabv3.py)
- [FCN Training History](outputs/training/fcn/fcn_training_history.csv)
- [U-Net Training History](outputs/training/unet/unet_training_history.csv)
- [DeepLabV3 Training History](outputs/training/deeplabv3/deeplabv3_training_history.csv)
- [Google Colab Notebook](notebooks/FYP_Model_Training.ipynb)

Trained model checkpoints are stored separately due to
their file size.


## Disclaimer

This system is an academic proof-of-concept prototype intended to
support the interpretation of satellite-derived water predictions.
It is not an operational emergency-management system.
