
# AI-Based Flood Detection Using Satellite Imagery

## Project Overview

This final-year engineering project investigates the use of deep-learning
semantic segmentation techniques for detecting and visualising water areas
from Sentinel-1 satellite imagery during flood events.

The project compares three established segmentation architectures:

- Fully Convolutional Network (FCN)
- U-Net
- DeepLabV3

The selected U-Net model has been integrated into FloodScope AI,
a functional proof-of-concept decision-support prototype for
satellite-based water segmentation and visualisation.

## Dataset

The project uses the hand-labelled subset of the Sen1Floods11 dataset,
with Sentinel-1 VV and VH polarisation channels.

The dataset was obtained through Kaggle and was originally
developed by Bonafilia et al. (2020).

Official dataset repository:
https://github.com/cloudtostreet/Sen1Floods11

The complete dataset is not included in this repository due to its size.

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
| inference.py | Trained U-Net integration and inference pipeline |
| prototype_visualisation.py | Water mask and overlay generation |
| test_export.py | GeoTIFF export verification |
| app.py | FloodScope AI Streamlit application |
| config.toml | Application theme and server configuration |
| generate_test_inputs.py | Generation of invalid inputs for system testing |
| test_performance.py | CPU performance and prediction consistency testing |
| plot_performance.py | System performance comparison visualisation |

## Development Environment

- Python
- Visual Studio Code
- PyTorch
- Google Colab
- GitHub
- Streamlit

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
- [x] Local model integration
- [x] Satellite imagery inference pipeline
- [x] Decision-support prototype development
- [x] Segmentation visualisation
- [x] GeoTIFF export functionality
- [x] Functional testing
- [x] Input validation and error-handling testing
- [x] System performance testing
- [x] Prediction consistency testing
- [x] System reset and recovery testing
- [x] Evaluation against project requirements
- [x] Critical evaluation and reflection
- [x] User guide documentation
- [x] Consolidated system testing documentation
- [x] Repository and artefact access documentation
- [ ] Final submission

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

## FloodScope AI — Decision-Support Prototype

FloodScope AI is a locally hosted Streamlit application
that integrates the trained U-Net segmentation model
with an interactive satellite imagery analysis interface.

### Prototype Features

- Sentinel-1 GeoTIFF image upload
- Input dimension and channel validation
- Training-based image normalisation
- CPU-based U-Net inference
- Predicted water coverage calculation
- Pixel-level segmentation visualisation
- Satellite imagery and prediction overlay
- Georeferenced GeoTIFF mask export

### Application Interface

#### Initial Interface

![FloodScope AI Home](outputs/prototype/screenshots/floodscope_home.png)

#### Analysis Dashboard

![FloodScope AI Dashboard](outputs/prototype/screenshots/floodscope_dashboard.png)

#### GeoTIFF Export

![FloodScope AI Export](outputs/prototype/screenshots/floodscope_export.png)

### Prototype Demonstration Results

The Paraguay_1029191 Sentinel-1 sample was processed
through the developed interface.

| Parameter | Result |
|---|---:|
| Input dimensions | 512 x 512 |
| Input channels | 2 (VV and VH) |
| Valid input pixels | 262,144 |
| Predicted water pixels | 52,628 |
| Predicted non-water pixels | 209,516 |
| Predicted water coverage | 20.08% |
| Model inference time | 0.533 seconds |
| Processing device | CPU |

The prediction results were consistent with the
previous script-based inference test.

Inference time represents an individual execution
and may vary depending on hardware and system load.

### Segmentation Visualisation

![Prototype Segmentation Results](outputs/prototype/prototype_segmentation.png)

### Local Development Environment

| Component | Verified Version |
|---|---|
| Python | 3.13.5 |
| PyTorch | 2.15.0+cpu |
| Torchvision | 0.29.2+cpu |
| Rasterio | 1.5.0 |
| Segmentation Models PyTorch | 0.6.0 |
| Streamlit | 1.68.0 |

### Recommended Download — Complete Prototype

For easier installation, download the complete prototype package
from the supporting artefacts folder:

https://drive.google.com/drive/folders/1WAUA3Hq58Bzdyww-4aqJ7-DHHPB7BLs2

Download FloodScope_AI_Complete_Prototype.zip and extract it.

The package includes the source code, trained U-Net checkpoint,
normalisation statistics and demonstration satellite images
in their required directory locations.

Install the required dependencies:

    python -m pip install -r requirements.txt

Launch the application:

    python -m streamlit run app.py

No manual checkpoint placement or additional model training
is required.

### Running FloodScope AI Locally

1. Clone or download this repository.

2. Open the repository folder in Visual Studio Code.

3. Install the required Python dependencies:

```bash
python -m pip install -r requirements.txt
```

4. Download the trained U-Net checkpoint and demonstration
   satellite images from the supporting artefacts folder:

   https://drive.google.com/drive/folders/1WAUA3Hq58Bzdyww-4aqJ7-DHHPB7BLs2

   Place the demonstration images in the local sample_images directory.

5. Place the checkpoint in:

```text
checkpoints/unet_best.pth
```

6. Ensure the original training normalisation statistics
   are available at:

```text
outputs/preprocessing/normalisation_stats.json
```

7. Launch the application:

```bash
python -m streamlit run app.py
```

8. Open the application in a web browser:

```text
http://localhost:8501
```

9. Upload a supported Sentinel-1 GeoTIFF image and
   select Run Analysis.

### Supported Input

- GeoTIFF format
- 512 x 512 pixels
- Two polarisation channels: VV followed by VH
- Preprocessed Sentinel-1 imagery in decibels
- Valid coordinate reference system
- Maximum upload size: 20 MB

Input imagery must be consistent with the
Sen1Floods11 training data.

### Segmentation Output Format

| Pixel Value | Classification |
|---:|---|
| 0 | Predicted non-water |
| 1 | Predicted water |
| 255 | Invalid input / NoData |

The exported GeoTIFF retains the source coordinate
reference system, spatial transformation and pixel
dimensions.

## System Testing and Validation

FloodScope AI was evaluated through 18 system test cases
covering functionality, integration, input validation,
error handling, reliability and processing performance.

### Overall Testing Results

| Indicator | Result |
|---|---:|
| Total test cases | 18 |
| Passed test cases | 17 |
| Performance measurement completed | 1 |
| Failed test cases | 0 |
| Invalid input rejection | 6/6 |
| Repeated prediction consistency | 15/15 |
| System reset functionality | PASS |
| Recovery after invalid input | PASS |

Performance testing was recorded as complete rather than
pass because no numerical processing-time threshold was
established before testing.

### Functional Testing

Three Sentinel-1 samples with different water distributions
were processed through the application.

| Parameter | USA | India | Paraguay |
|---|---:|---:|---:|
| Valid input pixels | 262,144 | 262,144 | 262,144 |
| Predicted water pixels | 1,852 | 1,480 | 52,628 |
| Predicted water coverage | 0.71% | 0.56% | 20.08% |
| Model inference time | 1.694 s | 0.694 s | 0.811 s |
| Functional status | PASS | PASS | PASS |

### Input Validation and Error Handling

| Test ID | Test condition | Outcome |
|---|---|---|
| T09 | Unsupported file format | PASS |
| T10 | Incorrect image dimensions | PASS |
| T11 | Incorrect band count | PASS |
| T12 | Invalid GeoTIFF content | PASS |
| T16 | Missing coordinate reference system | PASS |
| T17 | No valid input pixels | PASS |

All six invalid inputs were rejected without displaying
segmentation results.

The invalid GeoTIFF test identified an opportunity to
simplify technical error messages for non-technical users.

### CPU Performance Testing

Performance testing consisted of five measured executions
per sample, following an initial warm-up execution.

| Metric | USA | India | Paraguay |
|---|---:|---:|---:|
| Mean inference time | 0.467 s | 0.416 s | 0.434 s |
| Minimum inference time | 0.431 s | 0.404 s | 0.409 s |
| Maximum inference time | 0.515 s | 0.434 s | 0.478 s |
| Standard deviation | 0.034 s | 0.011 s | 0.029 s |
| Mean pipeline time | 0.505 s | 0.451 s | 0.473 s |
| Prediction consistency | PASS | PASS | PASS |

Overall mean inference time: approximately 0.439 seconds.

Overall mean processing pipeline time: approximately
0.476 seconds.

All 15 repeated predictions were identical to their
corresponding reference masks.

![System Performance Comparison](outputs/testing/system_performance_comparison.png)

The recorded pipeline times include image processing,
model inference, visualisation preparation and GeoTIFF
generation. Initial model loading, browser rendering
and file transfer are excluded.

### System Reset and Recovery

T15 verified that removing an uploaded image clears
the previous analysis results and restores the initial
application interface.

T18 verified that the application can resume normal
operation after rejecting an invalid input.

The recovered Paraguay analysis reproduced the expected
52,628 predicted water pixels and 20.08% water coverage.

### Evaluation Against Requirements

The prototype was evaluated against eight functional
requirements and five non-functional requirements.

The core processing, segmentation and visualisation
functions were implemented successfully.

However, flood-specific identification requirements
were considered partially satisfied because the model
cannot independently distinguish newly flooded areas
from permanent water bodies.

Usability was assessed through developer testing and
interface inspection rather than independent end-user
evaluation.

### Testing Evidence

- [Consolidated System Test Results](outputs/testing/system_test_results.csv)
- [Individual Performance Test Runs](outputs/testing/performance_test_runs.csv)
- [Performance Test Summary](outputs/testing/performance_test_summary.csv)
- [System Testing Screenshots](outputs/testing/screenshots/)
- [Invalid Input Generation Script](scripts/generate_test_inputs.py)
- [Performance Testing Script](scripts/test_performance.py)
- [Performance Visualisation Script](scripts/plot_performance.py)

### Reproducing System Tests

Place the three supported Sentinel-1 demonstration images
in the local sample_images directory:

- USA_1049586_S1Hand.tif
- India_952728_S1Hand.tif
- Paraguay_1029191_S1Hand.tif

Ensure the trained U-Net checkpoint and normalisation
statistics are available before running the tests.

Generate invalid test inputs:

```bash
python scripts/generate_test_inputs.py
```

Execute repeated performance and consistency testing:

```bash
python scripts/test_performance.py
```

Generate the performance comparison graph:

```bash
python scripts/plot_performance.py
```

Testing results demonstrate functional reliability
within the controlled experimental conditions.
They do not establish suitability for operational
emergency response.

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


## Supporting Artefacts and Model Checkpoint

The trained U-Net ResNet50 checkpoint from epoch 9 and
three demonstration Sentinel-1 images are distributed
separately through Google Drive.

### Download

https://drive.google.com/drive/folders/1WAUA3Hq58Bzdyww-4aqJ7-DHHPB7BLs2

### Required File Locations

| File | Local Directory |
|---|---|
| unet_best.pth | checkpoints/ |
| USA_1049586_S1Hand.tif | sample_images/ |
| India_952728_S1Hand.tif | sample_images/ |
| Paraguay_1029191_S1Hand.tif | sample_images/ |

The original training normalisation statistics are included
in the repository at:

outputs/preprocessing/normalisation_stats.json

No additional model training is required to operate
FloodScope AI.

### Repository Access

This repository is publicly accessible. Users can retrieve
the project source code and experimental records without
requiring authorised access.

## Limitations

- Each architecture was trained for a fixed budget of 10 epochs.
- Extensive hyperparameter optimisation was not conducted.
- Smaller and fragmented water regions may remain undetected.
- Predictions may include permanent water bodies rather than
  exclusively newly flooded areas.
- The prototype supports individual 512 x 512 Sentinel-1 images.
- Polarisation order and radiometric calibration cannot be
  automatically verified.
- Processing performance may vary depending on local hardware.
- System testing was limited to three supported satellite images
  and six controlled invalid input conditions.
- Independent end-user usability testing was not conducted.
- Some error messages require further simplification.
- Spatial reference validation could be performed before inference
  to avoid unnecessary processing.
- Performance measurements exclude model initialisation,
  browser rendering and file transfer.

## Disclaimer

This system is an academic proof-of-concept prototype intended to
support the interpretation of satellite-derived water predictions.

It is not an operational emergency-management system.