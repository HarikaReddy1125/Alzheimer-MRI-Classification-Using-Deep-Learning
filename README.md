# Alzheimer MRI Classification Using Deep Learning

## Project Overview

This project focuses on the classification of brain MRI images into three categories using Deep Learning and the ResNet18 Convolutional Neural Network (CNN) architecture.

The application provides a web interface where users can upload a brain MRI image and receive a predicted classification with its confidence score.

## Classification Categories

The model classifies MRI images into three categories:

- **Alzheimers** – Alzheimer's disease category.
- **MCI** – Mild Cognitive Impairment.
- **Normal** – Normal brain MRI category.

## Features

- Brain MRI image upload.
- Automated MRI image classification.
- ResNet18 deep learning model.
- Three-class prediction system.
- Prediction confidence score.
- Flask-based web application.
- Model training and evaluation visualizations.

## Technologies Used

- Python
- PyTorch
- Torchvision
- ResNet18
- Flask
- NumPy
- Matplotlib
- Scikit-learn
- Pillow
- HTML, CSS and JavaScript

## Project Structure

```text
Alzheimer_Project/
│
├── app.py
├── train_resnet18.py
├── alzheimer_resnet18_final.pth
├── requirements.txt
├── resnet18_accuracy.png
├── resnet18_loss.png
├── resnet18_confusion_matrix.png
│
├── static/
│   ├── css/
│   ├── images/
│   ├── js/
│   └── script.js
│
├── templates/
│   └── index.html
│
├── dataset/                 # Not included in GitHub
├── dataset_preprocessed/    # Not included in GitHub
├── uploads/                 # Not included in GitHub
└── venv/                    # Not included in GitHub
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
```

### 2. Navigate to the project folder

```bash
cd YOUR-REPOSITORY
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

Windows:

```powershell
venv\Scripts\activate
```

### 5. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Run the application

```bash
python app.py
```

Open the local address displayed in the terminal in your web browser.

## Model Architecture

The project uses ResNet18, a convolutional neural network architecture, for brain MRI image classification.

- Input image size: 224 × 224 pixels.
- Number of output classes: 3.
- Prediction probabilities: Calculated using Softmax.
- Final prediction: Class with the highest probability.

## Model Results

The repository includes the following training and evaluation visualizations:

- ResNet18 Accuracy Graph
- ResNet18 Loss Graph
- ResNet18 Confusion Matrix

## Dataset

The MRI datasets used for training and testing are stored locally and are excluded from this public repository.

## Disclaimer

This project is developed for educational and academic purposes only. It is not intended to replace professional medical advice, diagnosis, or treatment. Predictions should not be used as the sole basis for medical decisions.

## Author

Developed as an academic Deep Learning project.
