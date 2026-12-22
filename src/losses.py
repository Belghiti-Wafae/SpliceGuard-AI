"""Perte multi-tâches.

Pourquoi l'ancienne perte pouvait faire s'effondrer la segmentation (masque toujours vide) :
- le Dice était moyenné sur TOUTES les images ; ~70 % des masques sont vides (authentiques) et pour
  un masque vide le Dice vaut (eps)/(somme des probas + eps) : la perte récompense « tout à 0 » ;
- la BCE pixel était dominée par les pixels de fond (~90 %+) sans pondération.
Ici : Dice uniquement sur les images falsifiées, BCE pixel pondérée (pos_weight), poids réduit
pour les authentiques (elles apprennent « pas de fausse alarme » sans écraser le signal rare).
"""
import torch
import torch.nn.functional as F


def dice_loss_forged(seg_logits, masks, eps: float = 1.0):
    has = masks.flatten(1).sum(1) > 0
    if not has.any():
        return seg_logits.sum() * 0.0
    p, t = torch.sigmoid(seg_logits[has]), masks[has]
    dims = (1, 2, 3)
    inter = (p * t).sum(dims)
    return (1 - (2 * inter + eps) / (p.sum(dims) + t.sum(dims) + eps)).mean()


def multitask_loss(cls_logits, seg_logits, labels, masks, cls_pos_weight=None,
                   authentic_seg_weight: float = 0.2, pixel_pos_weight: float = 3.0,
                   seg_weight: float = 1.0):
    lc = F.binary_cross_entropy_with_logits(cls_logits.squeeze(1), labels, pos_weight=cls_pos_weight)
    has = (masks.flatten(1).sum(1) > 0).float()
    w = has + (1.0 - has) * authentic_seg_weight
    pw = seg_logits.new_tensor(pixel_pos_weight)
    bce_pix = F.binary_cross_entropy_with_logits(seg_logits, masks, pos_weight=pw,
                                                 reduction="none").mean((1, 2, 3))
    l_bce = (w * bce_pix).sum() / w.sum().clamp_min(1e-6)
    ls = l_bce + dice_loss_forged(seg_logits, masks)
    return lc + seg_weight * ls, lc.detach(), ls.detach()
