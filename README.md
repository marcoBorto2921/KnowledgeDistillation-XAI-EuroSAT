# Teacher-Student Knowledge Distillation on EuroSAT

![Python](https://img.shields.io/badge/python-3.11-blue)
![PyTorch](https://img.shields.io/badge/pytorch-2.1-red)
![Computer Vision](https://img.shields.io/badge/area-computer--vision-blue)
![Deep Learning](https://img.shields.io/badge/type-deep--learning-orange)
![License](https://img.shields.io/badge/license-MIT-green)
![GPU](https://img.shields.io/badge/GPU-supported-brightgreen)


## Description
This project implements a teacher neural network from which knowledge is distilled into multiple student models. The goal is to create student models that are as small as possible while maintaining the best possible performance. The project uses the EuroSAT dataset from PyTorch ([link](https://pytorch.org/vision/main/generated/torchvision.datasets.EuroSAT.html)).

Different types of student models are trained, distilling knowledge either from the last layer or intermediate layers. Performance differences between student models are analyzed in terms of size, speed, and accuracy. Explainable AI (XAI) techniques, such as GradCAM, are applied to both teacher and student models to verify that the models have learned the correct features.

## Requirements

The project requires Python 3.11 (or higher) and the following libraries:

- torch
- torchvision
- torchmetrics
- numpy
- matplotlib
- seaborn
- opencv-python (optional, only if using OpenCV)
- omegaconf (if used in your code)

You can install all dependencies using:

```bash
pip install -r requirements.txt
```

## Dataset
The project uses the **EuroSAT** dataset, which contains **27,000 labeled satellite images** divided into 10 classes. Images are 64x64 RGB and cover land use and land cover classification.

To download and load the dataset in PyTorch:

```python
from torchvision.datasets import EuroSAT
from torchvision.transforms import ToTensor

dataset = EuroSAT(root='./data', transform=ToTensor(), download=True)
```

## Models

### Teacher Model
**`Teacher_efficientnet_b4`**  
- Based on **EfficientNet-B4 pre-trained on ImageNet**.  
- The final fully-connected layer is modified to classify the **10 EuroSAT classes**.  
- Serves as the teacher model for knowledge distillation into student models.

### Student Models
- **`SimpleNet`**  
  - Simple network with 2 convolutional layers + fully-connected layer.  
  - Designed to be small and fast.

- **`StudentResNet1`**  
  - Includes **Residual Block** and convolutional blocks.  
  - Uses Global Average Pooling to reduce spatial dimensions before the fully-connected layer.

- **`StudentResNet2`**  
  - Deeper residual network with multiple residual blocks.  
  - Adaptive pooling and fully-connected layers at the end.

- **`StudentNetSeparable`**  
  - Uses **separable convolutions (depthwise + pointwise)** to reduce parameters.  
  - Adaptive pooling to fixed 4x4 output and two fully-connected layers.

- **`StudentNetDepthwiseSkip`**  
  - Depthwise separable convolutions + **skip connection**.  
  - Adaptive pooling and dropout for regularization.  
  - Optimized for lightweight yet effective models.

- **`StudentNetLight`**  
  - Very lightweight network with two convolutional layers + fully-connected layers.  
  - Includes dropout for regularization.  
  - Suitable for low-resource scenarios.
