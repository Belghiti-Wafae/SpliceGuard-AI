"""Métriques de classification et de LOCALISATION.

Correction principale : l'ancien notebook 05 donnait 1.0 à toute image authentique dont le masque
prédit était vide, puis moyennait sur TOUTES les images. Résultat : IoU = Dice = précision = rappel
= 748/1064 = 0.703 (= la part d'authentiques), alors que l'IoU sur les falsifiées était 0.
Ici la localisation est évaluée UNIQUEMENT sur les images falsifiées (seules à avoir un masque réel).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, matthews_corrcoef,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)


# --------------------------------------------------------------------------- classification
def best_threshold(y, p) -> float:
    """Seuil maximisant le F1 -- à calculer sur la VALIDATION, jamais sur le test."""
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr * rc / (pr + rc + 1e-12)
    return float(th[int(np.argmax(f1[:-1]))])


def classification_metrics(y, p, thr: float = 0.5) -> dict:
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    yh = (p >= thr).astype(int)
    out = dict(threshold=thr, accuracy=accuracy_score(y, yh),
               precision=precision_score(y, yh, zero_division=0),
               recall=recall_score(y, yh, zero_division=0),
               f1=f1_score(y, yh, zero_division=0))
    if len(np.unique(y)) == 2:
        out.update(roc_auc=roc_auc_score(y, p), average_precision=average_precision_score(y, p))
    return out


# --------------------------------------------------------------------------- localisation
def seg_scores(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-7):
    """IoU, Dice, précision, rappel pixel d'UNE image falsifiée (gt non vide)."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, ~gt).sum()
    fn = np.logical_and(~pred, gt).sum()
    return (tp / (tp + fp + fn + eps), 2 * tp / (2 * tp + fp + fn + eps),
            tp / (tp + fp + eps), tp / (tp + fn + eps))


def localization_report(seg_prob, gt, labels, thr: float = 0.5, max_pixels: int = 2_000_000, seed: int = 0):
    """Métriques de localisation sur les falsifiées uniquement. -> (df par image, résumé)."""
    seg_prob, gt, labels = np.asarray(seg_prob), np.asarray(gt), np.asarray(labels)
    idx = np.where((labels == 1) & (gt.reshape(len(gt), -1).max(1) > 0))[0]
    rows = []
    for i in idx:
        iou, dice, prec, rec = seg_scores(seg_prob[i] >= thr, gt[i])
        rows.append(dict(sample=int(i), IoU=iou, Dice=dice, Pixel_Precision=prec, Pixel_Recall=rec,
                         pred_nonempty=bool((seg_prob[i] >= thr).any()),
                         gt_ratio=float((gt[i] > 0).mean()), pred_ratio=float((seg_prob[i] >= thr).mean())))
    per_image = pd.DataFrame(rows)
    summary = {"n_forged": int(len(idx)), "threshold": thr}
    if len(per_image):
        summary.update({f"mean_{c}": float(per_image[c].mean()) for c in
                        ("IoU", "Dice", "Pixel_Precision", "Pixel_Recall")})
        summary.update({"median_IoU": float(per_image.IoU.median()),
                        "median_Dice": float(per_image.Dice.median()),
                        "frac_pred_nonempty": float(per_image.pred_nonempty.mean())})
        rng = np.random.default_rng(seed)
        p = seg_prob[idx].astype(np.float32).ravel()
        g = (gt[idx] > 0).ravel()
        if len(p) > max_pixels:
            s = rng.choice(len(p), max_pixels, replace=False)
            p, g = p[s], g[s]
        if g.any() and (~g).any():
            summary["pixel_auc"] = float(roc_auc_score(g, p))
            summary["pixel_mcc"] = float(matthews_corrcoef(g, p >= thr))
    return per_image, summary


def sweep_seg_threshold(seg_prob, gt, labels, thresholds=None):
    """Dice moyen (falsifiées) en fonction du seuil -> (seuil optimal, tableau). À faire sur la validation."""
    thresholds = np.linspace(0.05, 0.95, 19) if thresholds is None else thresholds
    rows = []
    for t in thresholds:
        _, s = localization_report(seg_prob, gt, labels, thr=float(t), max_pixels=1)
        rows.append({"threshold": float(t), "mean_Dice": s.get("mean_Dice", 0.0), "mean_IoU": s.get("mean_IoU", 0.0)})
    table = pd.DataFrame(rows)
    return float(table.loc[table.mean_Dice.idxmax(), "threshold"]), table


def mask_health_report(seg_prob, gt, labels, thr: float = 0.5) -> dict:
    """Diagnostic rapide : la tête de segmentation a-t-elle appris quelque chose ?
    Un effondrement (masque toujours vide) se voit ici immédiatement."""
    seg_prob, gt, labels = np.asarray(seg_prob), np.asarray(gt), np.asarray(labels)
    flat = seg_prob.reshape(len(seg_prob), -1)
    pred_nonempty = (flat >= thr).any(1)
    gt_nonempty = gt.reshape(len(gt), -1).max(1) > 0
    rep = {
        "n_forged": int((labels == 1).sum()),
        "forged_with_nonempty_gt": int(((labels == 1) & gt_nonempty).sum()),
        "authentic_with_nonempty_gt": int(((labels == 0) & gt_nonempty).sum()),
        "frac_forged_pred_nonempty": float(pred_nonempty[labels == 1].mean()) if (labels == 1).any() else np.nan,
        "frac_authentic_pred_nonempty": float(pred_nonempty[labels == 0].mean()) if (labels == 0).any() else np.nan,
        "mean_max_prob_forged": float(flat[labels == 1].max(1).mean()) if (labels == 1).any() else np.nan,
        "mean_max_prob_authentic": float(flat[labels == 0].max(1).mean()) if (labels == 0).any() else np.nan,
    }
    warnings = []
    if rep["forged_with_nonempty_gt"] < rep["n_forged"]:
        warnings.append("Des images falsifiées ont un masque RÉEL vide : problème de lecture/alignement des masques.")
    if rep["authentic_with_nonempty_gt"] > 0:
        warnings.append("Des images authentiques ont un masque réel non vide : labels incohérents.")
    if rep["frac_forged_pred_nonempty"] < 0.05:
        warnings.append("Le masque prédit est (quasi) toujours vide : la tête de segmentation s'est effondrée "
                        "(ré-entraîner avec src/losses.py, ou essayer un seuil plus bas).")
    rep["warnings"] = warnings
    return rep


def image_score_from_mask(seg_prob, top_frac: float = 0.01):
    """Score image = moyenne des top-k% pixels de la carte (alternative à la tête de classification)."""
    flat = np.asarray(seg_prob, dtype=np.float32).reshape(len(seg_prob), -1)
    k = max(1, int(top_frac * flat.shape[1]))
    return np.sort(flat, axis=1)[:, -k:].mean(1)
