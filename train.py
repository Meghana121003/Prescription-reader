import os
from model import build_model
from preprocessing import load_data
import matplotlib.pyplot as plt
import keras.callbacks

# Paths
DATASET_PATH = "dataset"
MODEL_SAVE_PATH = "models/medicine_model.h5"  # ✅ renamed

# Create folders if they don't exist
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# Load dataset
train_data, val_data = load_data(DATASET_PATH)

# ✅ Print class mapping (VERY USEFUL)
print("Class Indices:", train_data.class_indices)

# Build CNN model
model = build_model()

# Save best model
checkpoint = keras.callbacks.ModelCheckpoint(
    MODEL_SAVE_PATH,
    monitor='val_accuracy',
    save_best_only=True,
    mode='max',
    verbose=1
)

# Stop training if validation stops improving
early_stop = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True,
    verbose=1
)

# Train model
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=40,
    callbacks=[checkpoint, early_stop]
)

# Plot Accuracy
plt.figure()
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title("Model Accuracy")
plt.ylabel("Accuracy")
plt.xlabel("Epoch")
plt.legend(['Train', 'Validation'])
plt.savefig("outputs/accuracy_plot.png")
plt.show()

# Plot Loss
plt.figure()
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title("Model Loss")
plt.ylabel("Loss")
plt.xlabel("Epoch")
plt.legend(['Train', 'Validation'])
plt.savefig("outputs/loss_plot.png")
plt.show()