import numpy as np
import pytest
from PIL import Image, ImageDraw
from model import build_model, preprocess_image, predict_digit

def sample_image():
    image = Image.new("RGB", (100, 100), "white")
    ImageDraw.Draw(image).line((50, 15, 50, 85), fill="black", width=12)
    return image

def test_preprocessing_shape_and_range():
    x = preprocess_image(sample_image())
    assert x.shape == (1, 28, 28, 1)
    assert x.dtype == np.float32
    assert 0 <= x.min() <= x.max() <= 1

def test_blank_image_raises_error():
    with pytest.raises(ValueError, match="blank"):
        preprocess_image(Image.new("RGB", (80, 80), "white"))

def test_cnn_output_shape_and_probability_sum():
    model = build_model()
    output = model.predict(preprocess_image(sample_image()), verbose=0)
    assert output.shape == (1, 10)
    assert np.isclose(output.sum(), 1.0, atol=1e-5)

def test_prediction_result_structure():
    result = predict_digit(build_model(), sample_image())
    assert 0 <= result["digit"] <= 9
    assert 0 <= result["confidence"] <= 1
    assert len(result["probabilities"]) == 10
