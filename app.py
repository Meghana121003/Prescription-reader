import os
import re
import json
import numpy as np
import cv2
import pyttsx3
from flask import Flask, render_template, request, redirect, url_for, session
from werkzeug.utils import secure_filename

# Initialize Flask App
app = Flask(__name__)
app.secret_key = os.urandom(24)

# User storage file
USERS_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "users.json")

# Load trained model
MODEL_PATH = os.path.join("models", "medicine_model.h5")
model = None
load_model = None

try:
    from keras.models import load_model
except ImportError:
    try:
        import tensorflow as tf
        load_model = tf.keras.models.load_model
    except ImportError:
        load_model = None


def _strip_quantization_config(layer_cls):
    def wrapper(*args, **kwargs):
        kwargs.pop("quantization_config", None)
        return layer_cls(*args, **kwargs)
    return wrapper


def _load_model_with_fallback(path):
    global model
    try:
        model = load_model(path)
        return
    except Exception as e:
        print(f"Error loading model: {e}")

    # Fallback for old/new TF compatibility when quantization_config is present in config.
    try:
        import tensorflow as tf
        model = load_model(
            path,
            compile=False,
            custom_objects={
                "Dense": _strip_quantization_config(tf.keras.layers.Dense),
                "Conv2D": _strip_quantization_config(tf.keras.layers.Conv2D),
                "DepthwiseConv2D": _strip_quantization_config(tf.keras.layers.DepthwiseConv2D),
                "SeparableConv2D": _strip_quantization_config(tf.keras.layers.SeparableConv2D),
            },
        )
        print("Loaded model with quantization_config fallback.")
    except Exception as e2:
        print(f"Fallback load failed: {e2}")
        model = None


if load_model is not None:
    _load_model_with_fallback(MODEL_PATH)
else:
    print("Failed to import load_model from keras or tensorflow.keras")
    model = None

# Class names (must match dataset)
class_names = [
    'paracetamol', 'ibuprofen', 'aspirin', 'cetirizine',
    'amoxicillin', 'azithromycin', 'metformin', 'omeprazole',
    'dolo', 'crocin'
]

# Initialize voice engine
engine = pyttsx3.init()


def speak(text):
    try:
        engine.say(text)
        engine.runAndWait()
    except Exception:
        pass  # prevent crash if voice fails


def get_initials(email):
    username = email.split("@", 1)[0]
    parts = re.split(r"[._\- ]+", username)
    initials = "".join([part[0].upper() for part in parts if part])[:2]
    if len(initials) == 0:
        return "US"
    if len(initials) == 1:
        return initials + "U"
    return initials


def load_users():
    if os.path.exists(USERS_DB_PATH):
        try:
            with open(USERS_DB_PATH, "r", encoding="utf-8") as f:
                users = json.load(f)
                return {k.strip().lower(): v for k, v in users.items()}
        except Exception:
            return {}
    return {}


def save_users(users):
    normalized = {k.strip().lower(): v for k, v in users.items()}
    with open(USERS_DB_PATH, "w", encoding="utf-8") as f:
        json.dump(normalized, f, indent=2)

# Upload folder
UPLOAD_FOLDER = os.path.join("static", "uploads")
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Prediction function

def predict_image(image_path):
    if model is None:
        print("predict_image: no model loaded")
        return None, None, None
    
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)

    if img is None:
        print(f"predict_image: failed to read image at {image_path}")
        return None, None, None

    # Convert BGR to RGB, then resize and normalize
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (128, 128))
    img = img / 255.0
    img = np.reshape(img, (1, 128, 128, 3))

    # Predict
    prediction = model.predict(img, verbose=0)[0]
    top_indices = np.argsort(prediction)[-3:][::-1]
    top_predictions = [
        (class_names[i], round(float(prediction[i] * 100), 2)) for i in top_indices
    ]

    return top_predictions[0][0], top_predictions[0][1], top_predictions

# Login route

@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    users = load_users()

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "").strip()

        if not email or not password:
            error = "Enter both email and password to continue."
        elif email not in users:
            error = "Email not registered. Please signup first."
        elif users[email] != password:
            error = "Incorrect password."
        else:
            session["user_email"] = email
            return redirect(url_for("index"))

    if "user_email" in session and request.method == "GET":
        return redirect(url_for("index"))

    return render_template("login.html", error=error)


@app.route("/signup", methods=["GET", "POST"])
def signup():
    error = None
    users = load_users()

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "").strip()
        confirm_password = request.form.get("confirm_password", "").strip()

        if not email or not password or not confirm_password:
            error = "Please fill in all fields."
        elif password != confirm_password:
            error = "Passwords do not match."
        elif len(password) < 6:
            error = "Password must be at least 6 characters."
        elif email in users:
            error = "Email already registered. Please login."
        else:
            users[email] = password
            save_users(users)
            session["user_email"] = email
            return redirect(url_for("index"))

    if "user_email" in session and request.method == "GET":
        return redirect(url_for("index"))

    return render_template("signup.html", error=error)


@app.route("/logout")
def logout():
    session.pop("user_email", None)
    return redirect(url_for("login"))


# Home route

@app.route("/", methods=["GET", "POST"])
def index():
    if "user_email" not in session:
        return redirect(url_for("login"))

    prediction = None
    confidence = None
    image_filename = None
    speech_text = None
    top_predictions = None
    error = None
    user_email = session.get("user_email", "")
    user_initials = get_initials(user_email)

    if request.method == "POST":
        if "image" not in request.files:
            error = "No image file selected."
        else:
            file = request.files["image"]

            if file.filename == "" or not file:
                error = "No image selected."
            else:
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)

                try:
                    file.save(filepath)
                    prediction, confidence, top_predictions = predict_image(filepath)
                    
                    if prediction is None:
                        error = "Could not analyze image. Try another medicine photo."
                    else:
                        image_filename = filename
                        speech_text = f"The medicine is {prediction}"
                        speak(speech_text)
                except Exception as e:
                    error = f"Error processing image: {str(e)}"

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        image_filename=image_filename,
        speech_text=speech_text,
        top_predictions=top_predictions,
        user_initials=user_initials,
        error=error
    )


# Run the app
if __name__ == "__main__":
    app.run(debug=True)
