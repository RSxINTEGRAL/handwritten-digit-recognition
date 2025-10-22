import streamlit as st
import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf
import cv2

# Load model
model = tf.keras.models.load_model("model.h5")

st.title("🖊️ Handwritten Digit Recognition (MNIST)")
st.write("Draw or upload a digit image (0–9) to classify.")

# File uploader
uploaded_file = st.file_uploader("Upload a digit image", type=["png", "jpg", "jpeg"])

# Optional: Draw directly in Streamlit
canvas_mode = st.checkbox("Use drawing canvas instead?")
if canvas_mode:
    from streamlit_drawable_canvas import st_canvas
    st.write("Draw a digit below 👇")
    canvas = st_canvas(
        fill_color="#000000",
        stroke_width=15,
        stroke_color="#FFFFFF",
        background_color="#000000",
        width=200,
        height=200,
        drawing_mode="freedraw",
        key="canvas",
    )

    if canvas.image_data is not None:
        # Convert canvas (RGBA) → grayscale image
        img = cv2.cvtColor(canvas.image_data.astype("uint8"), cv2.COLOR_RGBA2GRAY)
        # Save as an image in memory
        im_pil = Image.fromarray(img)
        uploaded_file = im_pil

# Function for preprocessing
def preprocess_image(img):
    if not isinstance(img, Image.Image):
        img = Image.open(img).convert("L")
    else:
        img = img.convert("L")

    # Invert colors (if background white)
    img = ImageOps.invert(img)

    # Resize to 28x28
    img = img.resize((28, 28))

    # Convert to numpy
    img_array = np.array(img)

    # Normalize
    img_array = img_array / 255.0

    # Optional: Threshold to remove noise
    img_array = (img_array > 0.2).astype(float)

    # Reshape to match model input (1,28,28,1)
    img_array = img_array.reshape(1, 28, 28, 1)
    return img_array

# When file uploaded or drawn
if uploaded_file is not None:
    if isinstance(uploaded_file, Image.Image):
        img = uploaded_file
    else:
        img = Image.open(uploaded_file)

    st.image(img, caption="Input Image", width=150)
    st.write("Processing...")

    input_data = preprocess_image(img)
    prediction = model.predict(input_data)
    digit = np.argmax(prediction)

    st.success(f"✅ Predicted Digit: **{digit}**")
