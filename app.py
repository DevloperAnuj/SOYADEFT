import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

# --- Configuration ---
IMG_HEIGHT = 128
IMG_WIDTH = 128
# The class names must be in the same sorted order as they were during training.
CLASS_NAMES = ['01_intact', '02_cercospora', '03_greenish', '04_mechanical', '05_bug', '06_dirty', '07_humidity']

# --- Model Loading ---
# Use st.cache_resource to load the model only once, which makes the app faster.
@st.cache_resource
def load_keras_model():
    model_path = 'soybean_defect_model.keras'
    if not os.path.exists(model_path):
        st.error(f"Model file not found at '{model_path}'. Please make sure it's in the same directory as the app.")
        return None
    try:
        model = tf.keras.models.load_model(model_path)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

model = load_keras_model()

# --- Web App UI ---
st.set_page_config(page_title="Soybean Defect Detection", layout="centered")
st.title("Soybean Defect Detection")
st.write("Upload an image of a soybean, and the model will predict its condition.")

uploaded_file = st.file_uploader("Choose an image...", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    # Display the uploaded image
    st.image(uploaded_file, caption='Uploaded Image.', width="stretch")
    
    if model is not None:
        # Preprocess the image for the model
        try:
            image = Image.open(uploaded_file).convert('RGB')
            image = image.resize((IMG_WIDTH, IMG_HEIGHT))
            img_array = np.array(image)
            img_array = tf.expand_dims(img_array, 0) # Create a batch

            # --- Make Prediction ---
            with st.spinner('Model is predicting...'):
                predictions = model.predict(img_array)
                score = tf.nn.softmax(predictions[0])

            # --- Display Result ---
            predicted_class = CLASS_NAMES[np.argmax(score)]
            confidence = 100 * np.max(score)
            
            st.write("### Prediction:")
            st.success(f"The model predicts the class is: **{predicted_class}**")
            st.info(f"Confidence: **{confidence:.2f}%**")

        except Exception as e:
            st.error(f"An error occurred while processing the image: {e}")

elif model is None:
    st.warning("Model could not be loaded. Please check the file path and integrity.")
