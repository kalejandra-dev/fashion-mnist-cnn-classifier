# Fashion-MNIST Classification with Deep Learning 👚 

This project implements and compares different deep learning architectures to classify clothing items from the Fashion-MNIST dataset.  
Two neural network approaches were evaluated: a Multilayer Perceptron (MLP) and a Convolutional Neural Network (CNN).

---

## Problem ‼️

Fashion-MNIST is a dataset of 28x28 grayscale images representing 10 categories of clothing items.  
The goal is to build a model capable of correctly classifying each image into its corresponding category.

This is a **multi-class image classification problem**.

---

## Dataset 📊

- 70,000 grayscale images (28x28 pixels)
- 10 clothing categories
- 60,000 training images
- 10,000 test images

Dataset source: Zalando Research (Fashion-MNIST)

---

## Models Implemented 📋

### Multilayer Perceptron (MLP)

Architecture:
- Flatten layer
- Dense (128 units, ReLU activation)
- Output layer (10 units, Softmax)

This model serves as a baseline for comparison.

Test Accuracy: ~88%

---

### Convolutional Neural Network (CNN)

Architecture:
- Conv2D + ReLU
- MaxPooling
- Conv2D + ReLU
- MaxPooling
- Flatten
- Dense
- Output layer (Softmax)

The CNN model captures spatial features more effectively than the MLP.

Test Accuracy: ~90–91%

---

## Model Comparison 📈 

The CNN outperformed the MLP in terms of generalization and test accuracy, demonstrating the effectiveness of convolutional layers for image-based tasks.

---

## API Integration

The trained model was saved and integrated into a simple REST API to allow external prediction requests.

This demonstrates how a trained deep learning model can be deployed into a production-like environment.

---

## Technologies Used 🛠 

- Python
- TensorFlow / Keras
- NumPy
- Matplotlib
- Flask (for API integration)

---

## Project Structure 📂 


fashion-mnist-cnn-classifier/

│
├── app/ # REST API for model inference

├── test_api/ # API testing scripts

├── fashion-mnist-cnn-classifier.ipynb

├── requirements.txt

└── README.md

## Possible Improvements 🆙

- Add data augmentation
- Implement early stopping
- Hyperparameter tuning
- Deploy the API to a cloud service

