# Handwritten Character Recognition (MNIST Digits)

**CodeAlpha Machine Learning Internship — Task 3**

A Convolutional Neural Network (CNN) that classifies handwritten digits 0–9 using MNIST. The Streamlit app accepts an image upload and displays the predicted digit and class probabilities.

> This implementation recognizes digits, not the full alphabet. CodeAlpha lists MNIST for digits and EMNIST for broader character recognition.

## Overview
- Dataset: MNIST (60,000 training images; 10,000 test images)
- Input: 28×28 grayscale images
- Classes: digits 0–9
- Model: CNN built with TensorFlow/Keras
- Evaluation: test accuracy, classification report, confusion matrix
- Interface: Streamlit

MNIST is downloaded automatically by Keras the first time training runs.

## Screenshots

### Streamlit App Interface
![Streamlit App Interface](screenshots/screenshot_1.png)

### Model Evaluation & Confusion Matrix
![Model Evaluation](screenshots/screenshot_2.png)

## Folder structure
```text
CodeAlpha_HandwrittenCharacterRecognition/
├── app.py
├── model.py
├── train.py
├── requirements.txt
├── README.md
├── .gitignore
├── screenshots/
├── tests/test_model.py
└── artifacts/  # generated after training
```

## Requirements
Python 3.10 or 3.11 recommended, pip, and internet access for package and dataset downloads. TensorFlow support depends on OS and Python version; use a TensorFlow-supported Python version if installation fails.

## Setup — Windows PowerShell
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
If PowerShell blocks activation, use Command Prompt:
```bat
.venv\Scripts\activate.bat
```

## Train
```bash
python train.py
```
The script loads MNIST, scales pixel values to 0–1, trains a CNN for five epochs, evaluates it on the held-out test set, and saves:
- `artifacts/mnist_cnn.keras`
- `artifacts/metrics.json`
- `artifacts/confusion_matrix.npy`

The first run downloads the dataset and may take several minutes. CPU training is supported.

## Run the app
```bash
streamlit run app.py
```
Open the local URL printed by Streamlit (usually http://localhost:8501). Upload a clear image containing one handwritten digit. Use a high-contrast image and avoid multiple characters or decorative backgrounds.

## Run tests
```bash
python -m pytest -v
```
Tests check preprocessing dimensions and range, blank-image handling, CNN output shape, probability normalization, and prediction output structure. They do not measure trained-model accuracy.

## CNN architecture
1. Input: 28×28×1
2. Conv2D: 32 filters + ReLU
3. MaxPooling2D
4. Conv2D: 64 filters + ReLU
5. MaxPooling2D
6. Flatten
7. Dropout
8. Dense: 128 + ReLU
9. Dropout
10. Dense: 10 + softmax

## Suggested resume entry
**Handwritten Digit Recognition using CNN | Python, TensorFlow, Keras, Streamlit**
- Developed a CNN to classify handwritten digits (0–9) using the MNIST dataset.
- Implemented image normalization and preprocessing for 28×28 grayscale inputs.
- Evaluated the model on a held-out test set using accuracy, classification metrics, and a confusion matrix.
- Built a Streamlit interface for image upload and digit prediction.

Add the actual test accuracy printed by your own training run. Do not claim a score before evaluating your model.

## GitHub upload
Create `CodeAlpha_HandwrittenCharacterRecognition`, then run:
```bash
git init
git add .
git commit -m "Add handwritten digit recognition CNN project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/CodeAlpha_HandwrittenCharacterRecognition.git
git push -u origin main
```
Replace `YOUR_USERNAME` with your GitHub username.

## Limitations and future work
This version recognizes digits only. MNIST is standardized, so real photos and unusual handwriting may be misclassified. Future improvements include EMNIST for letters, data augmentation, a drawing canvas, and training visualizations. Prediction confidence is not a guarantee of correctness.
