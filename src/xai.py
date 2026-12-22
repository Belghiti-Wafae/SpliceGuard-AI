"""Grad-CAM sur la tête de classification + métriques de fidélité à la vérité terrain."""
import numpy as np
import torch
import torch.nn as nn
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


class ClassificationWrapper(nn.Module):
    """Expose un logit à 2 classes [authentique, splicing] à partir du logit unique."""

    def __init__(self, detector):
        super().__init__()
        self.detector = detector

    def forward(self, x):
        cls_logits, _ = self.detector(x)
        return torch.cat([-cls_logits, cls_logits], dim=1)


def compute_cam(model, x: torch.Tensor, target_class: int = 1) -> np.ndarray:
    """x : (B,3,H,W) sur le même device que model. Cible = classe « splicing » par défaut
    (l'ancien notebook 06 laissait targets=None : il expliquait la classe prédite, donc
    « authentique » pour une image jugée authentique)."""
    wrapped = ClassificationWrapper(model).eval()
    with GradCAM(model=wrapped, target_layers=[model.features[8]]) as cam:
        return cam(input_tensor=x, targets=[ClassifierOutputTarget(target_class)] * x.shape[0])


def cam_vs_mask(cam: np.ndarray, gt: np.ndarray, thr: float = 0.5, border: int = 16) -> dict:
    """IoU(cam seuillée, masque), pointing game, et activation sur les bords (indice de raccourci)."""
    gt = gt.astype(bool)
    hot = cam >= thr
    iou = float((hot & gt).sum() / max((hot | gt).sum(), 1)) if gt.any() else float("nan")
    pointing = float(gt[np.unravel_index(cam.argmax(), cam.shape)]) if gt.any() else float("nan")
    edge = np.zeros_like(cam, dtype=bool)
    edge[:border], edge[-border:], edge[:, :border], edge[:, -border:] = True, True, True, True
    return {"iou": iou, "pointing": pointing,
            "border_ratio": float(cam[edge].mean() / (cam.mean() + 1e-8))}
