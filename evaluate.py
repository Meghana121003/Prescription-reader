import numpy as np
from keras.models import load_model
from keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

MODEL_PATH = "models/medicine_model.h5"
TEST_PATH = "dataset/test"

# Load model
model = load_model(MODEL_PATH)

# Class names (IMPORTANT)
class_names = [
    'paracetamol','ibuprofen','aspirin','cetirizine',
    'amoxicillin','azithromycin','metformin','omeprazole',
    'dolo','crocin'
]

# Data generator
test_datagen = ImageDataGenerator(rescale=1./255)

test_data = test_datagen.flow_from_directory(
    TEST_PATH,
    target_size=(128,128),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)

# Evaluate model
loss, accuracy = model.evaluate(test_data)
print("Test Accuracy:", accuracy * 100)

# Predictions
predictions = model.predict(test_data)
y_pred = np.argmax(predictions, axis=1)

print("\nClassification Report:")
print(classification_report(test_data.classes, y_pred, target_names=class_names))

print("\nConfusion Matrix:")
print(confusion_matrix(test_data.classes, y_pred))