import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from streamlit_drawable_canvas import st_canvas

# Load model
model = load_model("mnist_mlp.h5")

st.title("🧠 MNIST Handwritten Digit Classifier")
st.write("Draw a digit (0–9) below:")

# Create canvas
canvas_result = st_canvas(
    fill_color="black",
    stroke_width=15,
    stroke_color="white",
    background_color="black",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="canvas",
)

if st.button("Predict"):
    if canvas_result.image_data is not None:
        img = canvas_result.image_data

        # Convert RGBA to grayscale
        img = cv2.cvtColor(img.astype('uint8'), cv2.COLOR_RGBA2GRAY)

        # Resize to 28x28
        img = cv2.resize(img, (28, 28))

        # Normalize
        img = img / 255.0
        img = img.reshape(1,784)

        prediction = model.predict(img)
        predicted_class = np.argmax(prediction)

        st.success(f"Predicted Digit: {predicted_class}")
        st.write(f"Confidence: {np.max(prediction)*100:.2f}%")