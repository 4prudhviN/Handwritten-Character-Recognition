import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import classification_report
import struct
import os

# ── 1. Load MNIST IDX files from local dataset folder ──────────────────────────

def load_idx_images(filepath):
    """Read IDX3 (image) binary file and return numpy array of shape (N, 28, 28)."""
    with open(filepath, 'rb') as f:
        magic, num, rows, cols = struct.unpack('>IIII', f.read(16))
        assert magic == 2051, f"Invalid magic number {magic} in {filepath}"
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(num, rows, cols)

def load_idx_labels(filepath):
    """Read IDX1 (label) binary file and return numpy array of shape (N,)."""
    with open(filepath, 'rb') as f:
        magic, num = struct.unpack('>II', f.read(8))
        assert magic == 2049, f"Invalid magic number {magic} in {filepath}"
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data

DATASET_DIR = os.path.join(os.path.dirname(__file__), 'dataset')

X_train = load_idx_images(os.path.join(DATASET_DIR, 'train-images.idx3-ubyte'))
y_train = load_idx_labels(os.path.join(DATASET_DIR, 'train-labels.idx1-ubyte'))
X_test  = load_idx_images(os.path.join(DATASET_DIR, 't10k-images.idx3-ubyte'))
y_test  = load_idx_labels(os.path.join(DATASET_DIR, 't10k-labels.idx1-ubyte'))

print(f"Train samples : {X_train.shape[0]}")
print(f"Test  samples : {X_test.shape[0]}")

# ── 2. Preprocess & Normalize ──────────────────────────────────────────────────

X_train = X_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
X_test  = X_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0

# One-hot encode labels
y_train_cat = to_categorical(y_train, 10)
y_test_cat  = to_categorical(y_test, 10)

# ── 3. Build 2D CNN Architecture ───────────────────────────────────────────────

model = Sequential([
    Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(28, 28, 1)),
    MaxPooling2D(pool_size=(2, 2)),

    Conv2D(64, kernel_size=(3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.25),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(10, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# ── 4. Train Model ─────────────────────────────────────────────────────────────

model.fit(
    X_train, y_train_cat,
    epochs=5,
    batch_size=64,
    validation_data=(X_test, y_test_cat)
)

# ── 5. Evaluate ────────────────────────────────────────────────────────────────

y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)

print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred, target_names=[str(i) for i in range(10)]))
