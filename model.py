from keras.applications import MobileNetV2
from keras.models import Sequential
import keras.layers

def build_model():

    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(128,128,3)
    )

    # Freeze pretrained layers
    for layer in base_model.layers:
        layer.trainable = False

    model = Sequential()

    model.add(base_model)
    model.add(keras.layers.GlobalAveragePooling2D())

    model.add(keras.layers.Dense(128, activation='relu'))
    model.add(keras.layers.Dropout(0.5))

    # ✅ Changed to 10 classes
    model.add(keras.layers.Dense(10, activation='softmax'))

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model