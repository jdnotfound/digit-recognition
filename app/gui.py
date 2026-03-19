import tkinter as tk
from PIL import Image, ImageDraw
import numpy as np
import sys, os

# Add src path
sys.path.append(os.path.abspath("../src"))

from predict import model

# Canvas size
width = 200
height = 200

# Create app
root = tk.Tk()
root.title("Digit Recognizer")

canvas = tk.Canvas(root, width=width, height=height, bg='white')
canvas.pack()

# PIL image for drawing
image = Image.new("L", (width, height), 'white')
draw = ImageDraw.Draw(image)

# Draw function
def paint(event):
    x1, y1 = (event.x - 8), (event.y - 8)
    x2, y2 = (event.x + 8), (event.y + 8)
    canvas.create_oval(x1, y1, x2, y2, fill='black')
    draw.ellipse([x1, y1, x2, y2], fill='black')

canvas.bind("<B1-Motion>", paint)

# 🔥 PREDICTION FUNCTION (FIXED)
def predict():
    # Resize to 28x28
    img_resized = image.resize((28, 28))

    # Convert to numpy
    img_array = np.array(img_resized)

    # 🔥 Invert colors (IMPORTANT)
    img_array = 255 - img_array

    # Normalize
    img_array = img_array / 255.0

    # 🔥 Center the digit (improves accuracy)
    from scipy.ndimage import center_of_mass, shift

    cy, cx = center_of_mass(img_array)
    rows, cols = img_array.shape

    if not np.isnan(cx) and not np.isnan(cy):
        shiftx = int(np.round(cols/2 - cx))
        shifty = int(np.round(rows/2 - cy))
        img_array = shift(img_array, [shifty, shiftx])

    # Reshape for model
    img_array = img_array.reshape(1, 28, 28, 1)

    # Predict
    result = model.predict(img_array)
    digit = np.argmax(result)

    label.config(text=f"Prediction: {digit}")

# Clear canvas
def clear():
    canvas.delete("all")
    draw.rectangle([0, 0, width, height], fill='white')
    label.config(text="Draw a digit")

# Buttons
btn_predict = tk.Button(root, text="Predict", command=predict)
btn_predict.pack()

btn_clear = tk.Button(root, text="Clear", command=clear)
btn_clear.pack()

# Label
label = tk.Label(root, text="Draw a digit", font=("Arial", 18))
label.pack()

# Run app
root.mainloop()