import numpy as np
import cv2

try:
    from keras.models import load_model
except ImportError as e:
    raise ImportError("keras is required to load the model") from e

MODEL_PATH = "models/medicine_model.h5"

# Load model
model = load_model(MODEL_PATH)

# ✅ Updated class names (10 medicines)
class_names = [
    'paracetamol','ibuprofen','aspirin','cetirizine',
    'amoxicillin','azithromycin','metformin','omeprazole',
    'dolo','crocin'
]

def predict_image(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)

    # Safety check
    if img is None:
        print("Error: Image not found or cannot be read")
        return None, None, None

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (128,128))
    img = img / 255.0
    img = np.reshape(img, (1,128,128,3))

    prediction = model.predict(img, verbose=0)[0]
    
    # Get top 3 predictions
    top_indices = np.argsort(prediction)[-3:][::-1]
    top_predictions = [
        (class_names[i], round(float(prediction[i] * 100), 2)) for i in top_indices
    ]
    
    class_index = top_indices[0]
    confidence = top_predictions[0][1]

    print("Detected Medicine:", class_names[class_index])
    print("Confidence:", confidence, "%")
    print("Top 3 Predictions:", top_predictions)

    return class_names[class_index], confidence, top_predictions


# Example usage
if __name__ == "__main__":
    result = predict_image("sample.jpg")
    if result[0]:
        print(f"\nResult: {result}")