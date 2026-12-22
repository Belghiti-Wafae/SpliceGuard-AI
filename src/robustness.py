"""Dégradations appliquées à l'image ORIGINALE (avant tout redimensionnement du modèle)."""
import cv2
import numpy as np


def corrupt_rgb(rgb: np.ndarray, mode: str, value: float, seed: int = 42) -> np.ndarray:
    arr = rgb.copy()
    if mode == "none":
        return arr
    if mode == "jpeg":
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, int(value)])
        return cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if mode == "noise":
        rng = np.random.default_rng(seed)
        return np.clip(arr.astype(np.float32) + rng.normal(0, value, arr.shape), 0, 255).astype(np.uint8)
    if mode == "blur":
        return cv2.GaussianBlur(arr, (0, 0), float(value))
    if mode == "brightness":
        return np.clip(arr.astype(np.float32) * float(value), 0, 255).astype(np.uint8)
    if mode == "resize":  # réduction puis retour à la taille d'origine (perte de haute fréquence)
        h, w = arr.shape[:2]
        small = cv2.resize(arr, (max(8, int(w * value)), max(8, int(h * value))), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    raise ValueError(f"Dégradation inconnue : {mode}")


DEFAULT_CONDITIONS = [("none", 0), ("jpeg", 95), ("jpeg", 70), ("jpeg", 50), ("noise", 5), ("noise", 15),
                      ("blur", 1.0), ("blur", 2.0), ("resize", 0.75), ("resize", 0.5),
                      ("brightness", 0.8), ("brightness", 1.2)]
