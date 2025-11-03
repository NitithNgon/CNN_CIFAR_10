import matplotlib.pyplot as plt
import numpy as np
from tensorflow import keras
from keras import layers, datasets


# Load CIFAR-10 data
class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']
class_num = len(class_names)
(x_train, y_train), (x_test, y_test) = datasets.cifar10.load_data()

# Normalize image pixels to 0–1 range
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Construct CNN model
model = keras.Sequential([
    layers.Conv2D(32, (3, 3), padding='same', activation='relu', input_shape=(32, 32, 3)),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.3),
    layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.3),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(64, activation='relu'),
    layers.Dense(class_num, activation='softmax') # one-hot vectors
])
model.summary()
model.compile(optimizer='SGD',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
history = model.fit(x_train, y_train,
                    batch_size=32,
                    epochs=100,
                    validation_data=(x_test, y_test))


plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='train acc')
plt.plot(history.history['val_accuracy'], label='val acc')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='train loss')
plt.plot(history.history['val_loss'], label='val loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.show()


predictions = model.predict(x_test)

num_show = 10
plt.figure(figsize=(15,3))
for i in range(num_show):
    plt.subplot(2,5,i+1)
    plt.imshow(x_test[i])
    pred_class = np.argmax(predictions[i])
    true_class = int(y_test[i])
    plt.title(f"True: {class_names[true_class]}\nPred: {class_names[pred_class]}")
    plt.axis('off')
plt.tight_layout()
plt.show()
