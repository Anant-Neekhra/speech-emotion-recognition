import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator

model = tf.keras.models.load_model("models/emotion_model.h5")

datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

val_data = datagen.flow_from_directory(
    "data/spectrograms_emotion",
    target_size=(128, 128),
    batch_size=32,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

losses = []

for i in range(len(val_data)):
    x_batch, y_batch = val_data[i]
    loss, acc = model.evaluate(x_batch, y_batch, verbose=0)
    losses.append(loss)

plt.plot(losses)
plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.title("Model Loss Trend")

plt.savefig("figures/loss_curve.png")
plt.close()