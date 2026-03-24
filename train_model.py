import tensorflow as tf
import numpy as np
import os
import pathlib
import matplotlib.pyplot as plt

# --- Configuration ---
IMG_HEIGHT = 160 # MobileNetV2 prefers 160x160 or 224x224
IMG_WIDTH = 160
BATCH_SIZE = 32
EPOCHS = 50
VAL_SPLIT = 0.2 
TEST_SPLIT = 0.1 

# --- Data Loading ---
# Use relative path for better portability
data_dir = pathlib.Path('.')

# List all image paths and their labels
all_image_paths = [str(p) for p in data_dir.glob('Fold*/*/*.png')]
# The label is the name of the parent directory (e.g., '01_intact')
all_image_labels = [pathlib.Path(p).parent.name for p in all_image_paths]

# Get the class names and sort them to ensure consistent ordering
class_names = sorted(list(set(all_image_labels)))
num_classes = len(class_names)
print(f"Found {num_classes} classes: {class_names}")
print(f"Found {len(all_image_paths)} images in total.")

# Create a mapping from class name to integer index
label_to_index = dict((name, index) for index, name in enumerate(class_names))
all_image_labels_as_int = [label_to_index[label] for label in all_image_labels]

# --- Create TensorFlow Dataset ---
path_ds = tf.data.Dataset.from_tensor_slices(all_image_paths)
label_ds = tf.data.Dataset.from_tensor_slices(tf.cast(all_image_labels_as_int, tf.int64))
image_label_ds = tf.data.Dataset.zip((path_ds, label_ds))

# Shuffle the dataset well before splitting
dataset_size = len(all_image_paths)
image_label_ds = image_label_ds.shuffle(buffer_size=dataset_size, reshuffle_each_iteration=False)

# --- Preprocessing Function ---
def load_and_preprocess_image(path, label):
    image = tf.io.read_file(path)
    image = tf.image.decode_png(image, channels=3)
    image = tf.image.resize(image, [IMG_HEIGHT, IMG_WIDTH])
    # MobileNetV2 expects pixels in [-1, 1] - we'll handle this in the model's preprocessing layer
    return image, label

# Map the preprocessing function to the dataset
image_label_ds = image_label_ds.map(load_and_preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)

# --- Splitting the Dataset ---
test_size = int(dataset_size * TEST_SPLIT)
train_val_size = dataset_size - test_size

test_ds = image_label_ds.take(test_size)
train_val_ds = image_label_ds.skip(test_size)

val_size = int(train_val_size * VAL_SPLIT)
train_size = train_val_size - val_size

val_ds = train_val_ds.take(val_size)
train_ds = train_val_ds.skip(val_size)

print(f"Training samples: {train_size}, Validation samples: {val_size}, Testing samples: {test_size}")

# --- Configure for Performance ---
AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.cache().shuffle(buffer_size=1000).batch(BATCH_SIZE).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().batch(BATCH_SIZE).prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.cache().batch(BATCH_SIZE).prefetch(buffer_size=AUTOTUNE)

# --- Data Augmentation ---
data_augmentation = tf.keras.Sequential([
  tf.keras.layers.RandomFlip('horizontal_and_vertical'),
  tf.keras.layers.RandomRotation(0.2),
  tf.keras.layers.RandomZoom(0.1),
])

# --- Model Building (Transfer Learning) ---
base_model = tf.keras.applications.MobileNetV2(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
                                               include_top=False,
                                               weights='imagenet')
base_model.trainable = False # Start with frozen base model

model = tf.keras.Sequential([
  tf.keras.layers.InputLayer(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
  data_augmentation,
  tf.keras.layers.Lambda(tf.keras.applications.mobilenet_v2.preprocess_input),
  base_model,
  tf.keras.layers.GlobalAveragePooling2D(),
  tf.keras.layers.Dropout(0.2),
  tf.keras.layers.Dense(num_classes, activation='softmax')
])

# --- Compile the Model ---
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
              loss=tf.keras.losses.SparseCategoricalCrossentropy(),
              metrics=['accuracy'])

model.summary()

# --- Callbacks ---
callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=0.00001),
    tf.keras.callbacks.ModelCheckpoint('best_soybean_model.keras', monitor='val_accuracy', save_best_only=True)
]

# --- Train the Model (Phase 1: Frozen Base) ---
print("\n--- Phase 1: Training with frozen base model ---")
history = model.fit(
  train_ds,
  validation_data=val_ds,
  epochs=20,
  callbacks=callbacks
)

# --- Phase 2: Fine-tuning (Optional but recommended for better accuracy) ---
print("\n--- Phase 2: Fine-tuning the base model ---")
base_model.trainable = True
# Fine-tune from this layer onwards
fine_tune_at = 100
for layer in base_model.layers[:fine_tune_at]:
  layer.trainable = False

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001), # Lower learning rate for fine-tuning
              loss=tf.keras.losses.SparseCategoricalCrossentropy(),
              metrics=['accuracy'])

history_fine = model.fit(
  train_ds,
  validation_data=val_ds,
  epochs=EPOCHS,
  initial_epoch=history.epoch[-1],
  callbacks=callbacks
)

print("--- Model Training Finished ---\n")

# --- Evaluate the Model ---
print("--- Evaluating Model on Test Data ---")
loss, accuracy = model.evaluate(test_ds)
print(f'Test Accuracy: {accuracy:.4f}')
print(f'Test Loss: {loss:.4f}')

# --- Save the Final Model ---
model.save('soybean_defect_model.keras')
print("\n--- Model saved to soybean_defect_model.keras ---")

# --- Plotting Training Results ---
def plot_history(history, history_fine=None):
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']

    if history_fine:
        acc += history_fine.history['accuracy']
        val_acc += history_fine.history['val_accuracy']
        loss += history_fine.history['loss']
        val_loss += history_fine.history['val_loss']

    epochs_range = range(len(acc))

    plt.figure(figsize=(12, 8))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.legend(loc='lower right')
    plt.title('Training and Validation Accuracy')

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.legend(loc='upper right')
    plt.title('Training and Validation Loss')
    plt.savefig('training_history.png')
    print("--- Training history plot saved as training_history.png ---")
    plt.show()

plot_history(history, history_fine)
