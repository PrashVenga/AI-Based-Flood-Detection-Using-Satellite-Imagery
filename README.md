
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
| --- | --- |
| dataset_explorer.py | Initial SEN12FLOOD dataset exploration |
| sen1floods11_validator.py | Sen1Floods11 dataset validation |
| visualize.py | Satellite imagery and mask visualisation |
| preprocessing.py | Data preprocessing and PyTorch DataLoaders |
| train.py | Segmentation model training |
| evaluate.py | Model performance evaluation |

## Development Environment

- Python
- Visual Studio Code
- PyTorch
- Google Colab
- GitHub

## Project Status


## Project Progress

- [x] Dataset exploration and validation
- [x] Data preprocessing
- [x] System design
- [x] Google Colab GPU configuration
- [x] FCN-ResNet50 implementation and training
- [ ] U-Net implementation and training
- [ ] DeepLabV3 implementation and training
- [ ] Final model evaluation and comparison
- [ ] Decision-support prototype development

## Preliminary Model Results

The FCN-ResNet50 baseline was trained for 10 epochs using
an NVIDIA Tesla T4 GPU in Google Colab.

The best checkpoint was selected at epoch 8 based on
the highest validation Dice score.

| Metric | FCN-ResNet50 |
|---|---:|
| Selected Epoch | 8/10 |
| Training Loss | 0.1091 |
| Validation Loss | 0.1531 |
| Water IoU | 59.10% |
| Dice Score | 74.29% |
| Precision | 71.01% |
| Recall | 77.89% |

These results represent validation performance.
Final test-set evaluation will be conducted separately.

### Training and Validation Loss

![FCN Loss Curve](outputs/training/fcn/fcn_loss_curve.png)

### Validation Performance

![FCN Validation Metrics](outputs/training/fcn/fcn_validation_metrics.png)

### Experimental Files

- [Training History](outputs/training/fcn/fcn_training_history.csv)
- [Google Colab Notebook](notebooks/FYP_Model_Training.ipynb)

Trained model checkpoints are stored separately due to
their file size.


## Disclaimer

This system is an academic proof-of-concept prototype intended to
support the interpretation of satellite-derived water predictions.
It is not an operational emergency-management system.
