"""CNN and preprocessing helpers for MNIST handwritten digit recognition."""
import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf
from tensorflow.keras import layers

def build_model():
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(2),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(2),
        layers.Flatten(),
        layers.Dropout(0.25),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.25),
        layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

def preprocess_image(image: Image.Image) -> np.ndarray:
    image = ImageOps.grayscale(image)
    arr = np.asarray(image, dtype=np.uint8)
    if float(arr.mean()) > 127:
        arr = 255 - arr
    mask = arr > 30
    if not mask.any():
        raise ValueError("The uploaded image appears blank. Please upload a clear digit.")
    ys, xs = np.where(mask)
    cropped = Image.fromarray(arr[ys.min():ys.max()+1, xs.min():xs.max()+1])
    cropped.thumbnail((20, 20), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(cropped, ((28-cropped.width)//2, (28-cropped.height)//2))
    return (np.asarray(canvas, dtype=np.float32) / 255.0).reshape(1, 28, 28, 1)

def predict_digit(model, image: Image.Image) -> dict:
    probabilities = model.predict(preprocess_image(image), verbose=0)[0]
    digit = int(np.argmax(probabilities))
    return {"digit": digit, "confidence": float(probabilities[digit]),
            "probabilities": probabilities.astype(float).tolist()}
