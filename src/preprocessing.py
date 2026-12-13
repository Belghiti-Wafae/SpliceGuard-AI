
import cv2
import numpy as np
import random

IMG_SIZE = 256

IMAGENET_MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

IMAGENET_STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)


def read_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(f"Image introuvable : {path}")

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def read_mask(path):
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if mask is None:
        raise ValueError(f"Masque introuvable : {path}")

    return mask


def preprocess_pair(image_path, mask_path=None, augment=False):

    image = read_rgb(image_path)

    if mask_path is not None:
        mask = read_mask(mask_path)
    else:
        mask = np.zeros(image.shape[:2], dtype=np.uint8)

    image = cv2.resize(
        image, (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_LINEAR
    )

    mask = cv2.resize(
        mask, (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_NEAREST
    )

    # Augmentations synchronisées
    if augment:
        if random.random() < 0.5:
            image = np.fliplr(image).copy()
            mask = np.fliplr(mask).copy()

        if random.random() < 0.5:
            image = np.flipud(image).copy()
            mask = np.flipud(mask).copy()

    image = image.astype(np.float32) / 255.0
    image = (image - IMAGENET_MEAN) / IMAGENET_STD

    image = np.transpose(image, (2, 0, 1)).copy()

    mask = (mask > 0).astype(np.float32)
    mask = np.expand_dims(mask, axis=0)

    return image, mask
