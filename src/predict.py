import numpy as np
from tensorflow.keras.models import load_model
import os

model_path = os.path.join(os.path.dirname(__file__), "..", "models", "digit_model.h5")
model = load_model(model_path)

def predict_digit(img):
    img = img.reshape(1, 28, 28, 1)
    img = img / 255.0
    prediction = model.predict(img)
    return np.argmax(prediction)