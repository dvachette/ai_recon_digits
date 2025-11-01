import numpy as np
from scipy.io import loadmat
from functions import recenter_image
from math import ceil
import matplotlib.pyplot as plt
import random
import os

def load_dataset():

    mat = loadmat("dataset/emnist-digits.mat")

    # Extraction du dataset
    data = mat["dataset"]

    # Contenu (selon la version du fichier)
    test_images = data["test"][0,0]["images"][0,0]
    test_labels = data["test"][0,0]["labels"][0,0].flatten()


    # Conversion en float et redimensionnement
    test_images = test_images.astype(np.uint8).reshape((-1, 28, 28))

    test_images = np.transpose(test_images, (0, 2, 1))  # rotation

    # Dictionnaire : clé = chiffre, valeur = tableau des images correspondantes
    digits = {i: test_images[test_labels == i] for i in np.unique(test_labels)}
    return digits

def load_matrix(digit, activation:int|None=None):
    if not os.path.exists(f"out/{activation}/digit_{digit}_mean.npy"):
        raise FileNotFoundError(f"Matrice de moyenne pour le chiffre {digit} avec activation {activation} non trouvée.")
    if not os.path.exists(f"out/{activation}/digit_{digit}_var.npy"):
        raise FileNotFoundError(f"Matrice de variance pour le chiffre {digit} avec activation {activation} non trouvée.")
    mean = np.load(f"out/{activation}/digit_{digit}_mean.npy")
    var = np.load(f"out/{activation}/digit_{digit}_var.npy")
    return mean, var

def compute_distance_matrix(matrix1, matrix2):
    return np.linalg.norm(matrix1 - matrix2)

def compute_weighted_distance(matrix_mean, matrix_var, sample_image, eps=1e-6):
    diff2 = (matrix_mean - sample_image) ** 2
    return np.sqrt(np.sum(diff2 / (matrix_var + eps)))


def predict_digit(sample_image, matrixes, activation:int|None = None, display=False):
    recentered_img = recenter_image(sample_image)
    if activation is not None:
        normalized_img = (recentered_img > activation).astype(np.float64) # Binarisation
    else:
        normalized_img = recentered_img / 255.0  # Normalisation
    distances = {d: compute_weighted_distance(matrixes[d][0], matrixes[d][1], normalized_img) for d in range(10)}
    if display:
        for d in distances:
            print(f"{d}: {'|'*ceil(1000/distances[d])}")
    predicted_digit = min(distances, key=distances.get)
    return predicted_digit


def evaluate_precision(activation:int|None=None):
    # Exemple d'utilisation
    dataset = load_dataset()
    matrixes = [load_matrix(d, activation=activation) for d in range(10)]
    correct = 0
    total = 0
    for digit in range(10):
        digit_images = dataset[digit]
        for img in digit_images:
            predicted = predict_digit(img, matrixes, activation=activation)
            if predicted == digit:
                correct += 1
            total += 1
    

    return correct / total


def predict_random_image():
    dataset = load_dataset()
    matrixes = [load_matrix(d) for d in range(10)]
    digit = random.randint(0, 9)
    image = random.randint(0, int(len(dataset)/10))
    predicted = predict_digit(dataset[digit][image], matrixes, display=True)
    plt.imshow(dataset[digit][image], cmap='gray')
    plt.title(f'Chiffre réel : {digit}, Prédit : {predicted}')
    plt.show()
if __name__ == "__main__":
    predict_random_image()