import numpy as np
from scipy.io import loadmat
from functions import recenter_image
def load_dataset():

    mat = loadmat("dataset/emnist-digits.mat")

    # Extraction du dataset
    data = mat["dataset"]

    # Contenu (selon la version du fichier)
    train_images = data["train"][0,0]["images"][0,0]
    train_labels = data["train"][0,0]["labels"][0,0].flatten()


    # Conversion en float et redimensionnement
    train_images = train_images.astype(np.uint8).reshape((-1, 28, 28))

    train_images = np.transpose(train_images, (0, 2, 1))  # rotation

    # Dictionnaire : clé = chiffre, valeur = tableau des images correspondantes
    digits = {i: train_images[train_labels == i] for i in np.unique(train_labels)}

    return digits

def create_matrix(dataset, targeted_digit, activation:int|None=None, num_samples=100):
    # Sélection des images du chiffre ciblé
    digit_images = dataset[targeted_digit][:num_samples]

    # Nombre d'images et dimensions
    num_images, height, width = digit_images.shape

    # Initialisation de la matrice
    matrix_mean = np.zeros((height, width), dtype=np.float64)

    for img in digit_images:
        recentered_img = recenter_image(img) # Recentrage
        if activation is not None:
            normalized_img = (recentered_img > activation).astype(np.float64) # Binarisation
        else:
            normalized_img = recentered_img / 255.0  # Normalisation


        matrix_mean += normalized_img.astype(np.float64)

    matrix_mean /= num_images  # Moyenne

    matrix_var = np.zeros((height, width), dtype=np.float64)
    for img in digit_images:
        recentered_img = recenter_image(img)
        normalized_img = recentered_img / 255.0
        if activation is not None:
            normalized_img = (recentered_img > activation).astype(np.float64) # Binarisation
        else:
            normalized_img = recentered_img / 255.0  # Normalisation
        matrix_var += (normalized_img - matrix_mean) ** 2

    matrix_var /= num_images # Variance

    np.save(f"out/{activation}/digit_{targeted_digit}_mean.npy", matrix_mean)
    np.save(f"out/{activation}/digit_{targeted_digit}_var.npy", matrix_var)

def create_weighted_data(samples:int=100,activation:int|None=None):
    # Nettoyage des anciens fichiers
    import time
    import os
    start = time.time()
    if not os.path.exists(f'out/{activation}/'):
        os.makedirs(f'out/{activation}/')
    for i in range(10):
        if os.path.exists(f'out/{activation}/digit_{i}_mean.npy'):
            os.remove(f'out/{activation}/digit_{i}_mean.npy')
        if os.path.exists(f'out/{activation}/digit_{i}_var.npy'):
            os.remove(f'out/{activation}/digit_{i}_var.npy')
    end = time.time()
    # print(f"Temps de nettoyage : {end - start:.2f} secondes")


    # Chargement du dataset
    start = time.time()
    dataset = load_dataset()
    end = time.time()
    # print(f"Temps de chargement du dataset : {end - start:.2f} secondes")
    # for digit in range(10):
    #     print(f"Chiffre {digit} : {len(dataset[digit])} images")


    # Création des matrices pour chaque chiffre
    import threading
    threads = []
    start = time.time()
    for digit in range(10):
        thread = threading.Thread(target=create_matrix, args=(dataset, digit, activation, samples))
        threads.append(thread)
        thread.start()

    for thread in threads:
        thread.join()
    end = time.time()
    # print(f"Temps de calcul : {end - start:.2f} secondes")
    # print("Matrices créées et sauvegardées dans le dossier 'out/'.")

if __name__ == "__main__":
    create_weighted_data(samples=100, activation=None)