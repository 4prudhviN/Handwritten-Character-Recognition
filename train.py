"""Train and evaluate a CNN on MNIST; save model and metrics under artifacts/."""
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from model import build_model

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts"

def main():
    OUT.mkdir(exist_ok=True)
    tf.keras.utils.set_random_seed(42)
    print("Loading MNIST (first run downloads the dataset)...")
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train.astype("float32")[..., None] / 255.0
    x_test = x_test.astype("float32")[..., None] / 255.0
    model = build_model()
    model.summary()
    model.fit(x_train, y_train, epochs=5, batch_size=128, validation_split=0.1)
    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    probs = model.predict(x_test, batch_size=256, verbose=0)
    preds = np.argmax(probs, axis=1)
    model.save(OUT / "mnist_cnn.keras")
    np.save(OUT / "confusion_matrix.npy", confusion_matrix(y_test, preds))
    metrics = {"test_loss": float(loss), "test_accuracy": float(accuracy),
               "epochs": 5, "batch_size": 128,
               "classification_report": classification_report(y_test, preds, output_dict=True)}
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Test accuracy: {accuracy:.4f}")
    print("Saved model and evaluation files in artifacts/")

if __name__ == "__main__":
    main()
