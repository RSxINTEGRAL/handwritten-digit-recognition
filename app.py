# import streamlit as st
# import numpy as np
# from PIL import Image, ImageOps
# import tensorflow as tf
# import cv2

# # Load model
# model = tf.keras.models.load_model("model.h5")

# st.title("🖊️ Handwritten Digit Recognition (MNIST)")
# st.write("Draw or upload a digit image (0–9) to classify.")

# # File uploader
# uploaded_file = st.file_uploader("Upload a digit image", type=["png", "jpg", "jpeg"])

# # Optional: Draw directly in Streamlit
# canvas_mode = st.checkbox("Use drawing canvas instead?")
# if canvas_mode:
#     from streamlit_drawable_canvas import st_canvas
#     st.write("Draw a digit below 👇")
#     canvas = st_canvas(
#         fill_color="#000000",
#         stroke_width=15,
#         stroke_color="#FFFFFF",
#         background_color="#000000",
#         width=200,
#         height=200,
#         drawing_mode="freedraw",
#         key="canvas",
#     )

#     if canvas.image_data is not None:
#         # Convert canvas (RGBA) → grayscale image
#         img = cv2.cvtColor(canvas.image_data.astype("uint8"), cv2.COLOR_RGBA2GRAY)
#         # Save as an image in memory
#         im_pil = Image.fromarray(img)
#         uploaded_file = im_pil

# # Function for preprocessing
# def preprocess_image(img):
#     if not isinstance(img, Image.Image):
#         img = Image.open(img).convert("L")
#     else:
#         img = img.convert("L")

#     # Invert colors (if background white)
#     img = ImageOps.invert(img)

#     # Resize to 28x28
#     img = img.resize((28, 28))

#     # Convert to numpy
#     img_array = np.array(img)

#     # Normalize
#     img_array = img_array / 255.0

#     # Optional: Threshold to remove noise
#     img_array = (img_array > 0.2).astype(float)

#     # Reshape to match model input (1,28,28,1)
#     img_array = img_array.reshape(1, 28, 28, 1)
#     return img_array

# # When file uploaded or drawn
# if uploaded_file is not None:
#     if isinstance(uploaded_file, Image.Image):
#         img = uploaded_file
#     else:
#         img = Image.open(uploaded_file)

#     st.image(img, caption="Input Image", width=150)
#     st.write("Processing...")

#     input_data = preprocess_image(img)
#     prediction = model.predict(input_data)
#     digit = np.argmax(prediction)

#     st.success(f"✅ Predicted Digit: **{digit}**")



import streamlit as st
import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf
import cv2
# Import drawable canvas if it's installed
try:
    from streamlit_drawable_canvas import st_canvas
except ImportError:
    st.error("Please install streamlit-drawable-canvas to use the drawing feature: pip install streamlit-drawable-canvas")
    st_canvas = None

# Load model - consider adding error handling
try:
    model = tf.keras.models.load_model("mnist_cnn.h5")
except (IOError, ImportError):
    st.error("Error: Could not load 'model.h5'. Make sure the model file is in the same directory.")
    model = None

st.title("🖊️ Handwritten Digit Recognition (MNIST)")
st.write("Draw or upload a digit image (0–9) to classify.")

# File uploader
uploaded_file = st.file_uploader("Upload a digit image", type=["png", "jpg", "jpeg"])

# Optional: Draw directly in Streamlit
canvas_mode = False
if st_canvas:
    canvas_mode = st.checkbox("Use drawing canvas instead?")

if canvas_mode:
    st.write("Draw a digit below 👇 (White on Black)")
    # We increase the stroke width to make it more like the MNIST data
    canvas = st_canvas(
        fill_color="#000000",  # Black background
        stroke_width=20, # Increased stroke width
        stroke_color="#FFFFFF",  # White stroke
        background_color="#000000",
        width=200,
        height=200,
        drawing_mode="freedraw",
        key="canvas",
    )

    if canvas.image_data is not None:
        # Convert canvas (RGBA) → grayscale image
        # The canvas gives a 4-channel image (RGBA)
        img = cv2.cvtColor(canvas.image_data.astype("uint8"), cv2.COLOR_RGBA2GRAY)
        # Save as an image in memory (PIL format)
        im_pil = Image.fromarray(img)
        uploaded_file = im_pil # Treat the drawn image as an uploaded file

# Function for preprocessing
def preprocess_image(img):
    # Ensure img is a PIL Image object
    if not isinstance(img, Image.Image):
        img = Image.open(img)

    # Convert to grayscale ("L" mode)
    img = img.convert("L")

    # --- THE FIX ---
    # Your model was trained on WHITE-on-BLACK images (per your `2.png` upload).
    # Our canvas is ALSO white-on-black.
    # Therefore, we must REMOVE the inversion line.
    # img = ImageOps.invert(img) # <- THIS WAS THE BUG.
    # --- END OF FIX ---

    # --- PREPROCESSING LOGIC (KEEP THIS) ---
    # The model expects a 28x28 image with the digit
    # centered. We need to find the digit, crop it,
    # resize it, and paste it onto a 28x28 canvas.

    # 1. Convert PIL image to numpy array
    img_array = np.array(img)
    
    # 2. Find bounding box of the digit
    # Find all non-zero pixels
    coords = cv2.findNonZero(img_array)
    if coords is None:
        # Image is blank, return a blank 28x28 image
        return np.zeros((1, 28, 28, 1))

    # Get bounding box
    x, y, w, h = cv2.boundingRect(coords)
    
    # 3. Crop the digit
    digit_crop = img_array[y:y+h, x:x+w]

    # 4. Create a new 28x28 canvas (all black)
    # We use np.zeros for a black background, which matches your training data
    canvas_28 = np.zeros((28, 28), dtype=np.uint8)

    # 5. Resize the cropped digit to fit inside a 20x20
    # box (to add padding, just like MNIST)
    
    # Find the largest dimension
    max_dim = max(w, h)
    
    # Add some padding to avoid "touching" the edge
    scale = 20.0 / max_dim 
    new_w = int(w * scale)
    new_h = int(h * scale)

    # Ensure new dimensions are at least 1
    if new_w == 0: new_w = 1
    if new_h == 0: new_h = 1
    
    # Resize with anti-aliasing
    digit_resized = cv2.resize(digit_crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # 6. Calculate paste position to center the digit
    paste_x = (28 - new_w) // 2
    paste_y = (28 - new_h) // 2

    # 7. Paste the resized digit onto the 28x28 canvas
    canvas_28[paste_y:paste_y+new_h, paste_x:paste_x+new_w] = digit_resized

    # --- END OF NEW LOGIC ---

    # 8. Normalize the new 28x28 image
    final_img_array = canvas_28 / 255.0

    # 9. Reshape to match model input (1, 28, 28, 1)
    # Your model summary confirms the input shape will be processed from this.
    final_img_array = final_img_array.reshape(1, 28, 28, 1)
    return final_img_array

# When file uploaded or drawn, and model is loaded
if uploaded_file is not None and model is not None:
    if isinstance(uploaded_file, Image.Image):
        img = uploaded_file
    else:
        # Re-open the uploaded file object to be safe
        img = Image.open(uploaded_file)

    st.image(img, caption="Input Image", width=150)
    
    with st.spinner("Processing..."):
        input_data = preprocess_image(img)
        
        # Make prediction
        prediction = model.predict(input_data)
        digit = np.argmax(prediction)
        confidence = np.max(prediction) * 100

        st.success(f"✅ Predicted Digit: **{digit}**")
        st.write(f"Confidence: {confidence:.2f}%")
        
        # Optional: Show prediction probabilities
        st.write("Prediction Probabilities:")
        st.bar_chart(prediction.reshape(-1))

elif uploaded_file is not None and model is None:
    st.warning("Cannot predict: Model is not loaded.")

