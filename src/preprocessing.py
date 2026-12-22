"""Lecture / alignement / prétraitement image-masque.

UNE SEULE implémentation, utilisée par tous les notebooks, le dataset et l'application.
(Avant : trois versions différentes dans src/, notebook 02 et notebook 04.)

Points de robustesse ajoutés :
- lecture sans rotation EXIF (cv2 applique l'orientation EXIF par défaut, pas les masques) ;
- vérification explicite de l'alignement image/masque (ok / resize / transposed / incompatible) ;
- plus aucun masque « silencieusement vide » : un masque illisible lève une erreur ;
- chemins relatifs au projet (portables d'une machine à l'autre).
"""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np

from src.utils import PROJECT_ROOT

IMG_SIZE = 256
IMAGE_INTERPOLATION = cv2.INTER_LINEAR
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Tolérance sur le rapport largeur/hauteur pour accepter un redimensionnement du masque
ASPECT_TOL = 0.03
_IMREAD_COLOR = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
_IMREAD_GRAY = cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION


# --------------------------------------------------------------------------- chemins
def is_missing(value) -> bool:
    """True pour None, NaN, '', 'nan', 'none' (valeurs qu'un CSV peut donner pour « pas de masque »)."""
    if value is None:
        return True
    try:
        if value != value:  # NaN
            return True
    except Exception:
        pass
    return str(value).strip().lower() in ("", "nan", "none")


def resolve_path(path, root: Path = PROJECT_ROOT) -> Path:
    """Chemin relatif au projet -> absolu. Tolère d'anciens CSV à chemins absolus d'une autre machine."""
    p = Path(str(path))
    if p.is_absolute():
        if p.exists():
            return p
        parts = p.parts[:-1]
        if "data" in parts:  # ré-ancrer sur le dossier data/ du projet courant
            k = len(parts) - 1 - parts[::-1].index("data")
            return root / Path(*p.parts[k:])
        return p
    return root / p


# --------------------------------------------------------------------------- lecture
def _check_file(p: Path, kind: str):
    if not p.exists():
        raise FileNotFoundError(f"{kind} introuvable : {p}")
    if p.stat().st_size == 0:
        raise ValueError(f"{kind} vide (0 octet) : {p}")


def read_rgb(path) -> np.ndarray:
    p = resolve_path(path)
    _check_file(p, "Image")
    image = cv2.imread(str(p), _IMREAD_COLOR)
    if image is not None:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    try:  # repli PIL : certains fichiers refusés par OpenCV sont lisibles par PIL
        with Image.open(p) as im:
            return np.asarray(im.convert("RGB")).copy()
    except Exception as e:
        raise ValueError(f"Image illisible (OpenCV et PIL) : {p} ({e})")


def read_mask(path) -> np.ndarray:
    p = resolve_path(path)
    _check_file(p, "Masque")
    mask = cv2.imread(str(p), _IMREAD_GRAY)
    if mask is not None:
        return mask
    try:
        with Image.open(p) as im:
            return np.asarray(im.convert("L")).copy()
    except Exception as e:
        raise ValueError(f"Masque illisible (OpenCV et PIL) : {p} ({e})")

def mask_alignment_status(image_hw, mask_hw) -> str:
    """'ok' | 'resize' (même forme à quelques pixels près) | 'transposed' | 'incompatible'."""
    h, w = image_hw
    mh, mw = mask_hw
    if (h, w) == (mh, mw):
        return "ok"
    if h != w and (mh, mw) == (w, h):
        return "transposed"
    if abs((mw / mh) / (w / h) - 1.0) <= ASPECT_TOL:
        return "resize"
    return "incompatible"


def align_mask(mask: np.ndarray, h: int, w: int) -> np.ndarray:
    status = mask_alignment_status((h, w), mask.shape[:2])
    if status == "ok":
        return mask
    if status == "resize":
        return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    raise ValueError(f"Masque non alignable avec l'image ({status}) : image={(h, w)} masque={mask.shape[:2]}")


def load_pair(image_path, mask_path=None):
    """Image RGB uint8 + masque binaire {0,1} uint8 à la résolution ORIGINALE de l'image."""
    image = read_rgb(image_path)
    h, w = image.shape[:2]
    if is_missing(mask_path):
        return image, np.zeros((h, w), np.uint8)
    mask = align_mask(read_mask(mask_path), h, w)
    return image, (mask > 127).astype(np.uint8)


# --------------------------------------------------------------------------- tenseurs
def normalize_chw(image_rgb_uint8: np.ndarray) -> np.ndarray:
    x = image_rgb_uint8.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(np.transpose(x, (2, 0, 1)), dtype=np.float32)


def rgb_to_array(rgb: np.ndarray) -> np.ndarray:
    """Prétraitement d'INFÉRENCE (app, robustesse) : strictement identique à l'entraînement."""
    resized = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=IMAGE_INTERPOLATION)
    return normalize_chw(resized)


def denormalize(chw: np.ndarray) -> np.ndarray:
    arr = np.transpose(chw, (1, 2, 0)) * IMAGENET_STD + IMAGENET_MEAN
    return np.clip(arr, 0, 1)


def preprocess_pair(image_path, mask_path=None, augment: bool = False):
    """-> image (3,S,S) float32 normalisée ; masque (1,S,S) float32 dans {0,1}."""
    image, mask = load_pair(image_path, mask_path)
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE), interpolation=IMAGE_INTERPOLATION)
    mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)

    if augment:  # transformations géométriques identiques sur image et masque
        if random.random() < 0.5:
            image, mask = np.fliplr(image), np.fliplr(mask)
        if random.random() < 0.5:
            image, mask = np.flipud(image), np.flipud(mask)
        k = random.randint(0, 3)
        image, mask = np.rot90(image, k), np.rot90(mask, k)

    image = normalize_chw(np.ascontiguousarray(image))
    mask = np.ascontiguousarray(mask > 0, dtype=np.float32)[None]
    return image, mask
