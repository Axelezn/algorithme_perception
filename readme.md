# Projet : Reconnaissance de Chiffres Manuscrits (MNIST)

Ce projet implémente un Perceptron Multicouche (MLP) destiné à classifier des images de chiffres manuscrits (de 0 à 9) issues du jeu de données MNIST[cite: 1]. Initialement pensé pour une approche mathématique "neurone par neurone"[cite: 1], le code a été optimisé avec TensorFlow pour un entraînement rapide et performant.

## Architecture du Modèle

Le réseau de neurones est construit avec Keras et respecte l'architecture suivante :
* **Couche d'entrée :** 784 neurones, correspondant à chaque pixel des images aplaties de 28x28 pixels[cite: 1].
* **Couche cachée :** 128 neurones utilisant la fonction d'activation ReLU pour détecter les motifs complexes[cite: 1].
* **Couche de sortie :** 10 neurones (un par chiffre possible)[cite: 1] avec une fonction d'activation Softmax.

## Prérequis et Données

Assurez-vous d'avoir installé Python ainsi que les bibliothèques requises :
`pip install tensorflow numpy`

Les données doivent se trouver dans le même dossier que le script Python :
* `mnist_handwritten_train.json` (60 000 images d'entraînement)[cite: 1]
* `mnist_handwritten_test.json` (10 000 images de test)[cite: 1]

## Utilisation et Résultats

Pour lancer l'entraînement, exécutez le script depuis votre terminal (remplacez `perceptron_mnist.py` par le nom exact de votre fichier) :
`python perceptron_mnist.py`

Le programme se charge de normaliser les valeurs des pixels (comprises entre 0 et 255 transformées en valeurs entre 0 et 1) pour faciliter l'apprentissage[cite: 1]. Le modèle s'entraîne ensuite sur 5 époques, avec un affichage condensé de la progression. À l'issue de l'entraînement, le modèle évalue ses performances sur les images de test et atteint généralement une précision supérieure à 97%.