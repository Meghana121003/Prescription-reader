try:
    import tensorflow as tf
    ImageDataGenerator = tf.keras.preprocessing.image.ImageDataGenerator
except (ImportError, ModuleNotFoundError, AttributeError):
    from keras.preprocessing.image import ImageDataGenerator

import os

def load_data(dataset_path):

    # ✅ Fixed class names (must match everywhere)
    class_names = [
        'paracetamol','ibuprofen','aspirin','cetirizine',
        'amoxicillin','azithromycin','metformin','omeprazole',
        'dolo','crocin'
    ]

    # Data augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=25,
        zoom_range=0.2,
        shear_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    # Only rescaling for validation
    val_datagen = ImageDataGenerator(rescale=1./255)

    # Training data
    train_data = train_datagen.flow_from_directory(
        os.path.join(dataset_path, "train"),
        target_size=(128, 128),
        batch_size=8,
        class_mode='categorical',
        classes=class_names  # ✅ FIXED ORDER
    )

    # Validation data
    val_data = val_datagen.flow_from_directory(
        os.path.join(dataset_path, "val"),
        target_size=(128, 128),
        batch_size=8,
        class_mode='categorical',
        classes=class_names  # ✅ FIXED ORDER
    )

    return train_data, val_data