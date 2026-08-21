import os

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 

import json
import numpy as np
import tensorflow as tf
from tensorflow import keras # type: ignore

script_dir = os.path.dirname(os.path.abspath(__file__))
train_file = os.path.join(script_dir, "mnist_handwritten_train.json")
test_file = os.path.join(script_dir, "mnist_handwritten_test.json")

# Chargement des données
print("Chargement des fichiers JSON...")
with open(train_file, 'r') as f:
    train_data = json.load(f)
    
with open(test_file, 'r') as f:
    test_data = json.load(f)

X_train = [d["image"] for d in train_data]
y_train = [d["label"] for d in train_data]

X_test = [d["image"] for d in test_data]
y_test = [d["label"] for d in test_data]

X_train = np.array(X_train)
y_train = np.array(y_train)
X_test = np.array(X_test)
y_test = np.array(y_test)

# Normalisation des pixels (0-255 -> 0-1)
X_train = X_train / 255.0
X_test = X_test / 255.0

# Construction du Perceptron Multicouche (MLP)

model = keras.Sequential([
    keras.layers.Input(shape=(784,)),
    keras.layers.Dense(256, activation="relu"),
    keras.layers.Dense(10, activation="softmax")
])

# Compilation du modèle

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Entraînement
print("\n--- Début de l'entraînement ---")
model.fit(X_train, y_train, epochs=5, batch_size=32)

# Évaluation sur le jeu de test
print("\n--- Évaluation ---")
loss, accuracy = model.evaluate(X_test, y_test)
print(f"\nPrécision sur le jeu de test : {accuracy * 100:.2f} %")