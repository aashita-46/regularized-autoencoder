import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.datasets import mnist
import numpy as np
import matplotlib.pyplot as plt

# 1. Load Dataset
(x_train, _), (x_test, _) = mnist.load_data()

# Normalize
x_train = x_train.astype("float32") / 255.
x_test = x_test.astype("float32") / 255.

# Flatten images (28x28 → 784)
x_train = x_train.reshape((len(x_train), 784))
x_test = x_test.reshape((len(x_test), 784))

# 2. Parameters
input_dim = 784
encoding_dim = 64

# 3. Build Encoder
input_layer = layers.Input(shape=(input_dim,))

encoder = layers.Dense(256, activation="relu",
                       kernel_regularizer=regularizers.l2(0.001))(input_layer)
encoder = layers.Dropout(0.3)(encoder)

encoder = layers.Dense(128, activation="relu",
                       kernel_regularizer=regularizers.l2(0.001))(encoder)
encoder = layers.Dropout(0.3)(encoder)

latent = layers.Dense(encoding_dim, activation="relu")(encoder)

# 4. Build Decoder
decoder = layers.Dense(128, activation="relu")(latent)
decoder = layers.Dense(256, activation="relu")(decoder)
output_layer = layers.Dense(input_dim, activation="sigmoid")(decoder)

# 5. Create Model
autoencoder = models.Model(inputs=input_layer, outputs=output_layer)

# 6. Compile Model
autoencoder.compile(optimizer="adam", loss="binary_crossentropy")

# 7. Train Model
history = autoencoder.fit(
    x_train, x_train,
    epochs=20,
    batch_size=256,
    shuffle=True,
    validation_data=(x_test, x_test)
)

# 8. Reconstruct Images
decoded_imgs = autoencoder.predict(x_test)

# 9. Plot Training & Validation Loss
plt.figure()
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Loss vs Epochs')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.savefig("outputs/loss_plot.png")
plt.show()

# 10. Visualize Original vs Reconstructed Images
n = 10
plt.figure(figsize=(20, 4))

for i in range(n):
    # Original Image
    ax = plt.subplot(2, n, i + 1)
    plt.imshow(x_test[i].reshape(28, 28))
    plt.title("Original")
    plt.axis("off")

    # Reconstructed Image
    ax = plt.subplot(2, n, i + 1 + n)
    plt.imshow(decoded_imgs[i].reshape(28, 28))
    plt.title("Reconstructed")
    plt.axis("off")

plt.show()
plt.savefig("outputs/reconstruction.png")
plt.show()


# 11. Save Model
autoencoder.save("regularized_deep_autoencoder.h5")

print("Training complete and model saved!")
