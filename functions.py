import numpy as np
from scipy.ndimage import center_of_mass, shift

def recenter_image(img):
    """
    Recentre une image 2D autour de son centre de masse.
    img : numpy.ndarray (28x28)
    Retourne une image recentrée (même taille)
    """
    cy, cx = center_of_mass(img)               # centre de masse du chiffre
    h, w = img.shape
    shift_y, shift_x = (h/2 - cy, w/2 - cx)    # vecteur de translation
    return shift(img, shift=(shift_y, shift_x), mode='constant', cval=0)

