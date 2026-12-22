"""Baseline ELA (Error Level Analysis) + statistiques -> classifieur classique.

Calculée à la résolution NATIVE (pas de redimensionnement : il détruirait la trace de compression)."""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
from PIL import Image, ImageChops

from src.preprocessing import resolve_path


def ela_pil(img: Image.Image, quality: int = 90, scale: float = 15.0) -> np.ndarray:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    diff = ImageChops.difference(img, Image.open(buf).convert("RGB"))
    return np.clip(np.asarray(diff, dtype=np.float32) * scale, 0, 255)


def ela_array(path, quality: int = 90, scale: float = 15.0) -> np.ndarray:
    return ela_pil(Image.open(resolve_path(path)).convert("RGB"), quality, scale)


def _stats(c: np.ndarray, grid: int = 4) -> dict:
    h, w = c.shape
    hist = np.histogram(c, bins=32, range=(0, 255))[0] / c.size + 1e-9
    bh, bw = h // grid, w // grid
    blocks = [c[i * bh:(i + 1) * bh, j * bw:(j + 1) * bw] for i in range(grid) for j in range(grid)]
    bm, bs = np.array([b.mean() for b in blocks]), np.array([b.std() for b in blocks])
    p50, p90, p99 = np.percentile(c, [50, 90, 99])
    return {"mean": c.mean(), "std": c.std(), "p50": p50, "p90": p90, "p99": p99,
            "entropy": float(-(hist * np.log(hist)).sum()),
            "block_mean_std": bm.std(), "block_mean_range": bm.max() - bm.min(),
            "block_std_std": bs.std(), "block_std_max": bs.max()}


def ela_features(path) -> dict:
    """Statistiques globales + INHOMOGÉNÉITÉ par blocs (signature du splicing).
    Volontairement sans la taille de l'image (corrélée à la classe dans CASIA : biais)."""
    gray = ela_array(path).mean(axis=2)
    return {f"ela_{k}": float(v) for k, v in _stats(gray).items()}


def build_feature_table(df: pd.DataFrame, progress=lambda x: x) -> pd.DataFrame:
    return pd.DataFrame([ela_features(p) for p in progress(df.image.tolist())], index=df.index)
