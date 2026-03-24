import tensorflow as tf
import numpy as np
import argparse
import pathlib
import os

# --- Configuration ---
IMG_HEIGHT = 128
IMG_WIDTH = 128
# The class names must be in the same sorted order as they were during training.
CLASS_NAMES = ['01_intact', '02_cercospora', '03_greenish', '04_mechanical', '05_bug', '06_dirty', '07_humidity']

# --- Argument Parser ---
# This allows us to pass the image path as an argument from the command line
parser = argparse.ArgumentParser(description='Predict the defect type of a soybean image.')
parser.add_argument('--image', type=str, required=True, help='Path to the image file.')
args = parser.parse_args()

# --- Load the Model ---
model_path = 'soybean_defect_model.keras'
print(f"Loading model from: {model_path}")

if not os.path.exists(model_path):
    print(f"Error: Model file not found at '{model_path}'")
    print("Please ensure the model file is in the same directory as this script.")
    exit()

# The 'custom_objects' are not strictly necessary here if the model is simple,
# but it's good practice if you have custom layers or functions.
model = tf.keras.models.load_model(model_path)


# --- Load and Preprocess the Image ---
image_path = args.image
print(f"Loading and preprocessing image: {image_path}")

if not os.path.exists(image_path):
    print(f"Error: Image file not found at '{image_path}'")
    exit()

try:
    # Load the image file using Keras utility for consistency
    img = tf.keras.utils.load_img(
        image_path, target_size=(IMG_HEIGHT, IMG_WIDTH)
    )
    # Convert the image to a NumPy array
    img_array = tf.keras.utils.img_to_array(img)
    # Create a batch by adding an extra dimension
    img_array = tf.expand_dims(img_array, 0) # Create a batch of 1

except Exception as e:
    print(f"Error processing image: {e}")
    exit()


# --- Make Prediction ---
# The model's first layer is a Rescaling layer, so we feed it the raw pixel values (0-255)
predictions = model.predict(img_array)
score = tf.nn.softmax(predictions[0])

# --- Display Result ---
predicted_class = CLASS_NAMES[np.argmax(score)]
confidence = 100 * np.max(score)

print(f"\n--- Prediction Result ---")
print(f"The model predicts that this soybean is: '{predicted_class}'")
print(f"Confidence: {confidence:.2f}%")
