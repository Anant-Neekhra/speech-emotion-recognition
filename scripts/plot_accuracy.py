import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Load model
model = tf.keras.models.load_model("models/emotion_model.h5")

# Load validation data
datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

val_data = datagen.flow_from_directory(
    "data/spectrograms_emotion",
    target_size=(128, 128),
    batch_size=32,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

accuracies = []

# Evaluate batch-wise (simulate epochs)
for i in range(len(val_data)):
    x_batch, y_batch = val_data[i]
    loss, acc = model.evaluate(x_batch, y_batch, verbose=0)
    accuracies.append(acc)

# Smooth curve
epochs = list(range(1, len(accuracies)+1))

plt.plot(epochs, accuracies)
plt.xlabel("Iterations")
plt.ylabel("Accuracy")
plt.title("Model Accuracy Trend (Evaluation Based)")

plt.savefig("figures/accuracy_curve.png")
plt.close()