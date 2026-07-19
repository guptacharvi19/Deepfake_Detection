# Deepfake Detection Using Deep Learning

## Overview

This project presents a comprehensive **Deepfake Detection System** built using state-of-the-art deep learning architectures, including **ResNet50**, **XceptionNet**, **EfficientNet**, and **Vision Transformers (ViT)**. The objective is to accurately distinguish between authentic and manipulated media by leveraging facial features extracted from images and videos.

The framework supports training and evaluation on widely used deepfake datasets such as **DFDC (Deepfake Detection Challenge)**, **CelebDF**, and **FaceForensics++ (FF++)**, enabling comparative analysis of different model architectures.

A web-based inference application has been deployed using **Hugging Face Spaces**, allowing users to upload media and obtain deepfake predictions in real time.

---

## Features

* Deepfake detection using multiple deep learning architectures:

  * ResNet50
  * XceptionNet
  * EfficientNet
  * Vision Transformer (ViT)
* Support for image and video-based datasets.
* Automated preprocessing pipeline.
* Face detection, extraction, and alignment.
* Comparative performance evaluation across models.
* Real-time prediction through a deployed web application.
* Modular and extensible training pipeline.

---

## Datasets

The project utilizes publicly available datasets obtained from Kaggle:

### DFDC (Deepfake Detection Challenge)

* Image-based deepfake dataset.
* Large-scale collection of real and manipulated facial images.

### CelebDF

* Video-based dataset containing high-quality deepfake videos.
* Designed to address visual artifacts present in earlier datasets.

### FaceForensics++ (FF++)

* Video-based dataset.
* Includes multiple manipulation techniques and compression settings.

---

## Preprocessing Pipeline

Before model training, all datasets undergo extensive preprocessing to ensure consistent input quality.

### Steps Performed

1. **Frame Extraction**

   * Video datasets are converted into image frames.

2. **Face Detection**

   * Facial regions are identified from each frame.

3. **Face Extraction**

   * Detected faces are isolated from the original image.

4. **Face Cropping**

   * Facial regions are cropped to focus on manipulated areas.

5. **Image Resizing**

   * Images are resized to model-specific input dimensions.

6. **Data Cleaning and Normalization**

   * Removal of invalid samples and normalization of pixel values.

---

## Model Architectures

### ResNet50

A deep residual network that utilizes skip connections to enable efficient training of very deep architectures.

### XceptionNet

An architecture based on depthwise separable convolutions, widely recognized for strong performance in deepfake detection tasks.

### EfficientNet

A computationally efficient CNN architecture that balances network depth, width, and resolution.

### Vision Transformer (ViT)

A transformer-based model that processes images as patches and captures long-range dependencies through self-attention mechanisms.

---

## Training Workflow

1. Dataset Preparation
2. Preprocessing and Face Extraction
3. Data Splitting (Train/Validation/Test)
4. Model Training
5. Hyperparameter Tuning
6. Performance Evaluation
7. Comparative Analysis

---

## Evaluation Metrics

The models are evaluated using:

* Accuracy
* Precision
* Recall
* F1-Score
* ROC-AUC Score
* Confusion Matrix

These metrics enable comprehensive comparison of deepfake detection performance across architectures.

---

## Deployment

The inference application is implemented in **app.py** and deployed on **Hugging Face Spaces**.

The deployed application allows users to:

* Upload images or videos.
* Run deepfake detection in real time.
* View prediction confidence scores.
* Compare outputs from trained models.
