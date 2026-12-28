import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt

(x_train, y_train), _ = keras.datasets.mnist.load_data()
x_train = x_train.astype("float32") / 255.0
y_train_onehot = keras.utils.to_categorical(y_train, 10)

model = keras.Sequential([
    keras.layers.Input(shape=(10,)),
    keras.layers.Dense(128, activation="relu"),
    keras.layers.Dense(256, activation="relu"),
    keras.layers.Dense(28 * 28, activation="sigmoid"),
    keras.layers.Reshape((28, 28))
])

model.compile(optimizer="adam", loss="binary_crossentropy")
model.fit(y_train_onehot, x_train, epochs=10, batch_size=128)

model.save("still_life.keras")

seven_input = keras.utils.to_categorical([7], 10)
generated_image = model.predict(seven_input)[0]

plt.figure(figsize=(3, 3))
plt.imshow(generated_image, cmap='gray')
plt.axis('off')
plt.show()
