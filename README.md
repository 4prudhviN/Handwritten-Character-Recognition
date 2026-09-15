# Handwritten Character Recognition — MNIST CNN

A 2D Convolutional Neural Network built with TensorFlow/Keras to classify handwritten digits from the MNIST dataset. Trained and evaluated entirely on the local raw IDX binary dataset files.

---

## Demo

https://github.com/4prudhviN/Handwritten-Character-Recognition/raw/main/demo.mp4

> Click the link above to download/view the screen recording, or watch it directly on GitHub by opening `demo.mp4` in the repository.

---

## Results

| Epoch | Train Accuracy | Val Accuracy | Val Loss |
|-------|---------------|-------------|----------|
| 1     | 91.82%        | 98.00%      | 0.0620   |
| 2     | 97.14%        | 98.80%      | 0.0373   |
| 3     | 97.80%        | 98.73%      | 0.0386   |
| 4     | 98.24%        | 99.10%      | 0.0259   |
| 5     | 98.44%        | **99.09%**  | 0.0281   |

### Classification Report (10,000 test samples)

```
              precision    recall  f1-score   support
           0       0.99      1.00      0.99       980
           1       1.00      1.00      1.00      1135
           2       0.98      1.00      0.99      1032
           3       1.00      0.99      0.99      1010
           4       0.99      1.00      0.99       982
           5       0.99      0.99      0.99       892
           6       1.00      0.99      0.99       958
           7       0.99      0.98      0.98      1028
           8       0.99      0.99      0.99       974
           9       0.99      0.99      0.99      1009
    accuracy                           0.99     10000
   macro avg       0.99      0.99      0.99     10000
weighted avg       0.99      0.99      0.99     10000
```

**Final Test Accuracy: 99%**

---

## Model Architecture

```
Input (28×28×1)
    │
    ├── Conv2D(32, 3×3, relu)       → (26, 26, 32)
    ├── MaxPooling2D(2×2)           → (13, 13, 32)
    │
    ├── Conv2D(64, 3×3, relu)       → (11, 11, 64)
    ├── MaxPooling2D(2×2)           → (5, 5, 64)
    ├── Dropout(0.25)
    │
    ├── Flatten                     → (1600,)
    ├── Dense(128, relu)
    ├── Dropout(0.5)
    └── Dense(10, softmax)          → class probabilities
```

**Total parameters:** 225,034

---

## Dataset

Raw MNIST IDX binary files loaded directly from the local `dataset/` folder:

| File | Description |
|------|-------------|
| `train-images.idx3-ubyte` | 60,000 training images |
| `train-labels.idx1-ubyte` | 60,000 training labels |
| `t10k-images.idx3-ubyte`  | 10,000 test images    |
| `t10k-labels.idx1-ubyte`  | 10,000 test labels    |

---

## Project Structure

```
Task-3/
├── dataset/
│   ├── train-images.idx3-ubyte
│   ├── train-labels.idx1-ubyte
│   ├── t10k-images.idx3-ubyte
│   └── t10k-labels.idx1-ubyte
├── mnist_cnn.py
├── demo.mp4
└── README.md
```

---

## Setup & Run

### Requirements
- Python 3.11
- TensorFlow 2.x
- scikit-learn
- numpy

### Install dependencies
```bash
pip install tensorflow scikit-learn numpy
```

### Run
```bash
python mnist_cnn.py
```

---

## How It Works

1. **Load** — Reads raw IDX3/IDX1 binary files using a custom parser (no internet required).
2. **Preprocess** — Reshapes images to `(28, 28, 1)`, normalizes pixels to `[0, 1]`, one-hot encodes labels.
3. **Train** — Adam optimizer, categorical cross-entropy loss, 5 epochs, batch size 64.
4. **Evaluate** — Prints per-class precision, recall, and F1-score on the 10k test set.
