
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

The project is currently under development.

## Disclaimer

This system is an academic proof-of-concept prototype intended to
support the interpretation of satellite-derived water predictions.
It is not an operational emergency-management system.
