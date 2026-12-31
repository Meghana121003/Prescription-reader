# Handwritten Prescription Reader

A Flask web app that reads a photo of a handwritten prescription, identifies the medicine, and speaks the name aloud. Built for visually impaired users, who cannot read a pharmacist's handwriting or a printed label.

## What it does

1. You upload a photo of a prescription.
2. A MobileNetV2 image classifier predicts which medicine it shows.
3. The app shows the top three predictions with confidence scores.
4. The medicine name is read out loud through text-to-speech.

## The model

- **Base:** MobileNetV2, ImageNet weights, frozen. Input 128x128 RGB.
- **Head:** GlobalAveragePooling2D, Dense(128, ReLU), Dropout(0.5), Dense(10, softmax).
- **Classes (10):** paracetamol, ibuprofen, aspirin, cetirizine, amoxicillin, azithromycin, metformin, omeprazole, dolo, crocin.
- **Training:** 40 epochs, Adam, categorical cross-entropy, with early stopping on validation loss (patience 5) and best-checkpoint saving on validation accuracy.
- **Augmentation:** rotation 25 degrees, zoom 0.2, shear 0.2, horizontal flip, rescale 1/255.
- **Evaluation:** held-out test set, reported as a classification report and a confusion matrix.

## Project layout

```
app.py               Flask app: upload, predict, speak
model.py             MobileNetV2 architecture
preprocessing.py     data generators and the class list
train.py             trains and saves the model
evaluate.py          test accuracy, classification report, confusion matrix
predict.py           single-image prediction with top-3 output
requirements.txt
```

## Running it

```bash
pip install -r requirements.txt
```

Put your dataset under `dataset/train`, `dataset/val` and `dataset/test`, one folder per medicine name matching the class list.

```bash
python train.py        # trains, saves models/medicine_model.h5, writes plots to outputs/
python evaluate.py     # test accuracy and classification report
python predict.py      # single image, top-3 predictions
python app.py          # the Flask app
```

## Results

Accuracy and loss curves are written to `outputs/` during training. Test-set accuracy and the per-class classification report come from `evaluate.py`.

## Known limitations

- Trained on 10 medicines only. It is not a general medicine recogniser.
- `users.json` stores account passwords in plain text. That is fine for a student demo and must not be used as it stands for anything real.
- Handwriting recognition is only as good as the training images. Skewed, dim or cluttered photos degrade accuracy.

## Why I built it

Reading a prescription is a real barrier for someone who cannot see it. The point of this project was to close that loop end to end: an image goes in, and a spoken medicine name comes out.
