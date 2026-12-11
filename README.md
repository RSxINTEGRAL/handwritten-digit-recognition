# 🖊️ Handwritten Digit Recognition

A Python-based Handwritten Digit Recognition application built using **TensorFlow, OpenCV, and Streamlit**. The application uses a trained CNN model to recognize handwritten digits (0–9) from uploaded images or user drawings.

## 🚀 Features

- **Image Upload:** Upload handwritten digit images in PNG, JPG, or JPEG format.
- **Drawing Canvas:** Draw digits directly in the application.
- **Image Preprocessing:** Convert images to grayscale, crop the digit, resize to 28×28 pixels, and normalize pixel values.
- **Digit Prediction:** Predict handwritten digits using a trained CNN model.
- **Confidence Score:** Display the model's prediction confidence.
- **Prediction Visualization:** View prediction probabilities for all ten digits.

## 🛠️ Tech Stack

- Python
- TensorFlow / Keras
- Streamlit
- OpenCV
- NumPy
- Pillow
- Streamlit Drawable Canvas

## 📂 Project Structure

```text
Handwritten-Digit-Recognition/
│
├── app.py                 # Main Streamlit application
├── mnist_cnn.h5           # Trained CNN model
├── requirements.txt       # Project dependencies
└── README.md              # Project documentation
```

## ⚙️ Installation & Setup

**1. Clone the repository**

```bash
git clone https://github.com/your-username/Handwritten-Digit-Recognition.git
```

**2. Navigate to the project directory**

```bash
cd Handwritten-Digit-Recognition
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the application**

```bash
streamlit run app.py
```

The application will open in your default web browser.

## 📦 Dependencies

If you don't have a `requirements.txt` file, create one with:

```text
streamlit
numpy
pillow
tensorflow
opencv-python
streamlit-drawable-canvas
```

## 🧠 Model Information

The application uses a pre-trained Convolutional Neural Network (CNN) model trained on handwritten digit data.

- **Dataset:** MNIST
- **Input Shape:** 28 × 28 × 1
- **Output Classes:** 10 (digits 0–9)
- **Model Format:** Keras H5 (`mnist_cnn.h5`)

## 🖥️ How to Use

1. Launch the application.
2. Upload an image containing a handwritten digit or select the drawing canvas.
3. Draw a digit (0–9) using the canvas.
4. The application preprocesses the input image.
5. View the predicted digit, confidence score, and prediction probabilities.

## 📌 Future Improvements

- Improve prediction accuracy for real-world handwritten images.
- Support multiple digit recognition.
- Add model performance evaluation and visualization.
- Deploy the application online.

## 👨‍💻 Author

RSxINTEGRAL

---

⭐ If you find this project useful, consider giving the repository a star!
