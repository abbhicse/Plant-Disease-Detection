# Plant Disease Detection from Leaf Images

A deep learning-powered web application that detects plant diseases from leaf images using multiple computer vision models. This tool helps farmers, researchers, and agronomists to identify potential diseases early using AI.

---

## Objective

To build a web-based solution capable of classifying plant leaf diseases from images using deep learning models such as **CNN**, **ConvNeXtV2**, and **ResNet18**, deployed through a **Streamlit** interface.

---

## Features

* Upload leaf images and detect plant diseases instantly.
* Multiple models to choose from:

  * Custom CNN (PyTorch)
  * ConvNeXtV2 (PyTorch)
* Supports structured dataset with 38 plant disease classes.
* Saves training loss plots and classification reports.
* Resume training from latest checkpoint support.
* Evaluates models using precision, recall, and F1-score.

---

## Dataset Overview

* Source: [Kaggle - New Plant Diseases Dataset](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset)
* 38 classes including healthy and diseased leaves:

  * Apple, Grape, Tomato, Corn, Pepper, etc.
* Organized into:

  * `train/` and `valid/`: folders per class, multiple images per class
  * `test/`: images for evaluation without labels

Example class names:

```text
Tomato___Late_blight
Corn_(maize)___Common_rust_
Grape___Esca_(Black_Measles)
...
```

---

## Models Used

### 1. Custom CNN (PyTorch)

* 4 Convolutional blocks + BatchNorm + MaxPool
* Adaptive Average Pooling + Fully connected classifier
* Dropout for regularization
* Trained from scratch
* Early stopping & checkpointing
* Final model: `plant_disease_cnn.pth`
* Checkpoints: `models/checkpoints/cnn/epoch_23.pth`

### 2. ConvNeXtV2 (via `timm`)

* Transfer learning on Pretrained ConvNeXt Tiny model
* Data augmentation with ColorJitter, normalization
* Mixed precision training (`torch.cuda.amp`)
* Final model: `plant_disease_convnext.pth`
* Checkpoints: `models/checkpoints/convnext/epoch_30.pt`

---

## Results & Evaluation

* All models evaluated on validation data
* Metrics: Accuracy, Precision, Recall, F1-score
* Stored in `models/results/`

Loss curves:

* `loss_plot.png` — CNN
* `convnext_loss.png` — ConvNeXt

Reports:

* `classification_report.txt`
* `classification_report_convnext.txt`

---

## Installation

Clone the repo:

```bash
git clone https://github.com/yourusername/plant-disease-detection.git
cd plant-disease-detection
```

### Conda (Recommended)

```bash
conda env create -f environment.yml
conda activate plant-disease
```

### or via pip

```bash
pip install -r requirements.txt
```

---

## Requirements

```md
streamlit
torch
torchvision
tensorflow
timm
numpy
Pillow
scikit-learn
matplotlib
```

---

## Training Scripts

You can train or resume training for each model:

```bash
# Train CNN
python model_cnn.py

# Train ConvNeXt
python model_convnext.py

# Optional: ResNet18 (benchmark)
python model_resnet.py
```

* Final weights saved in `models/`
* Checkpoints saved in `models/checkpoints/`
* Classification report & loss plots in `models/results/`

---

## Web App Usage

Run the Streamlit app locally:

```bash
streamlit run app.py
```

### 🖼 Features

* Upload `.jpg`, `.jpeg`, or `.png` leaf images
* Select model:

  * Custom CNN (Keras)
  * ConvNeXtV2 (PyTorch)
* Get real-time prediction
* View uploaded image preview

---

## Utility Scripts

### `clean.py`

Strips whitespaces from file/folder names in dataset.

```bash
python clean.py
```

---
