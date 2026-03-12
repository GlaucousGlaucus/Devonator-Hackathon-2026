# Desert Semantic Segmentation

This project implements a **semantic segmentation pipeline** using PyTorch to classify desert terrain images into multiple land-cover categories. The system trains a **DeepLabV3+ neural network** to perform pixel-level classification of images.

Semantic segmentation assigns a **class label to every pixel in an image**, allowing the model to distinguish different types of terrain or objects within the scene.

---

# Installation and Setup

## 1. Clone the Repository

Clone the project repository from GitHub.

```bash
git clone https://github.com/GlaucousGlaucus/Devonator-Hackathon-2026.git
cd Devonator-Hackathon-2026
```

---

# Environment Setup

The project can be run using either **Python virtual environments** or **Anaconda environments**.

Minimum recommended system requirements:

- 8 GB RAM (16 GB recommended)
- 20 GB free disk space
- Python 3.11
- CUDA-compatible GPU recommended for training

---

# Option 1 — Using Python Virtual Environment

Create and activate a Python virtual environment.

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

Install the required dependencies.

```bash
pip install -r requirements.txt
```

---

# Option 2 — Using Anaconda / Miniconda

If you prefer using Conda environments, follow these steps.

Create a new environment:

```bash
conda create -n desert_segmentation python=3.10
```

Activate the environment:

```bash
conda activate desert_segmentation
```

Install project dependencies:

```bash
pip install -r requirements.txt
```

---

# Running the Project

After the environment is configured, the project can be executed using the training and testing scripts.

## Train the Model

```bash
python train.py
```

This script will:

- Load the dataset
- Train the DeepLabV3+ segmentation model
- Evaluate validation performance
- Save the best model checkpoint

The trained model will be stored in:

```
model_weights/
```

---

## Test the Model

```bash
python test.py
```

This script will:

- Load the trained model checkpoint
- Run inference on validation images
- Compute IoU metrics
- Save predicted segmentation outputs

Prediction results are saved in:

```
results/
```

---

# Expected Outputs

After running the pipeline, the following outputs will be generated:

| Output | Description |
|------|------|
| model_weights/best_model.pth | Saved model checkpoint |
| results/ | Predicted segmentation images |
| Validation logs | IoU and training metrics |

---

# Dataset Classes

| ID | Class |
|----|------|
| 100 | Trees |
| 200 | Lush Bushes |
| 300 | Dry Grass |
| 500 | Dry Bushes |
| 550 | Ground Clutter |
| 600 | Flowers |
| 700 | Logs |
| 800 | Rocks |
| 7100 | Landscape |
| 10000 | Sky |

These labels are internally remapped to **0-based indices** before training so they are compatible with PyTorch segmentation loss functions.

# Project Overview

The project includes:

- Dataset loading and preprocessing
- Mask class remapping
- Model training using DeepLabV3+
- Validation using Intersection over Union (IoU)
- Model checkpoint saving
- Evaluation on validation data
- Generation of segmentation predictions

The implementation uses **PyTorch**, **OpenCV**, and **Segmentation Models PyTorch**.

---

# Project Structure

```

project_root/
│
├── dataset/
│   ├── train_images/
│   ├── train_masks/
│   ├── val_images/
│   └── val_masks/
│
├── model_weights/
│
├── results/
│
├── train.py
├── test.py
├── config.yaml
├── README.md
└── .gitignore

```

---

# Dataset

The dataset consists of:

- **RGB images** representing desert scenes
- **Segmentation masks** where each pixel corresponds to a terrain class

Each mask contains class identifiers that are mapped to safe index values before training.

This remapping ensures compatibility with PyTorch loss functions that expect **class indices starting from zero**.

---

# Model Architecture

The model used in this project is **DeepLabV3+**.

DeepLabV3+ is a convolutional neural network architecture designed specifically for semantic segmentation. It combines:

- **Encoder–decoder structure** for spatial reconstruction
- **Atrous (dilated) convolutions** for multi-scale context
- **Atrous Spatial Pyramid Pooling (ASPP)** for capturing features at different receptive fields

The encoder used in this implementation is **ResNet-34 pretrained on ImageNet**, which helps improve feature extraction during training.

---

# Training Pipeline

The training script performs the following steps:

1. Load the dataset
2. Apply padding so images match the network stride
3. Convert images and masks to PyTorch tensors
4. Split the dataset into training and validation subsets
5. Train the model using gradient-based optimization
6. Evaluate model performance using IoU
7. Save the best performing model checkpoint

The training loop uses **mixed precision training** to improve performance and reduce GPU memory usage.

---

# Loss Function

A **combined loss function** is used to improve segmentation quality.

The loss includes:

### Cross Entropy Loss

Measures classification accuracy for each pixel.

### Dice Loss

Measures overlap between predicted segmentation and ground truth masks.

The final loss is a weighted combination of the two, improving both classification accuracy and region overlap.

---

# Optimization

The model is trained using:

**AdamW optimizer**

AdamW improves stability during training by decoupling weight decay from gradient updates.

The learning rate is controlled using the **OneCycle learning rate scheduler**, which gradually increases and then decreases the learning rate during training.

---

# Evaluation

Model performance is evaluated using **Intersection over Union (IoU)**.

IoU measures the overlap between predicted segmentation and the ground truth mask.

The IoU metric is widely used in semantic segmentation tasks because it directly measures the accuracy of predicted regions.

---

# Testing

The testing script performs the following operations:

1. Load the trained model checkpoint
2. Load the validation dataset
3. Run inference on validation images
4. Compute per-class IoU values
5. Generate segmentation predictions for inspection

Predicted masks are saved as images for visualization.

---

# Technologies Used

- **Python**
- **PyTorch**
- **Segmentation Models PyTorch**
- **OpenCV**
- **NumPy**
- **TorchMetrics**

These libraries provide the tools required for deep learning model training, image processing, and evaluation.
