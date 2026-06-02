# Digit Classifier

A Python-based handwritten digit classifier that uses a Convolutional Neural Network (CNN) trained on the MNIST dataset to recognize digits 0–9.

This project allows users to train a CNN model on 60,000 handwritten digit images, evaluate its accuracy, and run predictions on individual test images.

## Overview

The Digit Classifier is designed to demonstrate how convolutional neural networks can learn to recognize patterns in image data. By training on the MNIST dataset, the model learns to identify handwritten digits with ~98.5% accuracy.

The goal of this project was to apply deep learning, computer vision, and software development skills to build and test an image classification model from scratch.

## Features

- Loads and preprocesses the MNIST dataset automatically
- Builds a CNN with convolutional, pooling, dropout, and fully connected layers
- Trains the model over 10 epochs with live loss and accuracy feedback
- Saves trained model weights for reuse without retraining
- Predicts on individual test images and displays results visually
- Includes a full unit and component test suite

## Tech Stack

- Python
- PyTorch
- Torchvision
- Matplotlib
- Pytest

## How It Works

1. The MNIST dataset is downloaded and loaded into train/test DataLoaders.
2. A CNN is built with two convolutional layers and two fully connected layers.
3. The model is trained using cross-entropy loss and the Adam optimizer.
4. Accuracy and loss are evaluated on the test set after each epoch.
5. Trained weights are saved to a `.pth` file for later use.
6. Predictions can be run on any test image without retraining.

## Model Architecture

| Layer | Details |
|-------|---------|
| Conv1 | 1 → 10 channels, kernel 5x5 |
| Conv2 | 10 → 20 channels, kernel 5x5 |
| Dropout | Reduces overfitting |
| FC1 | 320 → 50 neurons |
| FC2 | 50 → 10 neurons (one per digit) |

## Results

| Epoch | Accuracy |
|-------|----------|
| 10 | ~98.5% |

## What I Learned

Through this project, I strengthened my understanding of:

- Convolutional neural network architecture
- Image classification with PyTorch
- Dropout and overfitting prevention
- Model saving and loading
- Unit and component testing for ML models
- Structuring and documenting a technical project

## Future Improvements

- Build an interactive UI to draw and classify digits in real time
- Experiment with deeper architectures (ResNet, VGG)
- Add support for custom image uploads
- Visualize learned filters and feature maps

## Running the Project

**1. Clone the repository**
```bash
git clone https://github.com/Promit-Saha123/Digit-Classifier.git
cd Digit-Classifier
```

**2. Create and activate a virtual environment**
```bash
python -m venv .venv
```
Windows:
```bash
.venv\Scripts\activate
```
macOS/Linux:
```bash
source .venv/bin/activate
```

**3. Install dependencies**
```bash
pip install torch torchvision matplotlib pytest
```

**4. Train the model**
```bash
python digit_classifier.py
```

**5. Run a prediction**
```bash
python predict.py
```

**6. Run tests**
```bash
python -m pytest tests/ -v
```
