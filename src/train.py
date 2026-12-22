"""Entraînement reprenable : checkpoint complet à chaque époque + historique RÉEL sur disque.

L'ancien notebook 04 avait 6 époques d'historique codées en dur, relançait l'entraînement à
l'époque 7 SANS recharger les poids (la perte remontait de 1.37 à 1.65) et remettait
best_val_loss à +inf, écrasant le meilleur modèle. Ici tout est restauré à la reprise.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from src.losses import multitask_loss


def _dice_forged_batch(seg_logits, masks, thr=0.5, eps=1e-7):
    has = masks.flatten(1).sum(1) > 0
    if not has.any():
        return []
    pred = (torch.sigmoid(seg_logits[has]) >= thr).float()
    t = masks[has]
    inter = (pred * t).sum((1, 2, 3))
    return (2 * inter / (pred.sum((1, 2, 3)) + t.sum((1, 2, 3)) + eps)).cpu().tolist()


def run_epoch(model, loader, device, optimizer=None, cls_pos_weight=None):
    train = optimizer is not None
    model.train(train)
    losses, y_all, p_all, dices, pred_nonempty = [], [], [], [], []
    with torch.set_grad_enabled(train):
        for x, m, y in loader:
            x, m, y = x.to(device), m.to(device), y.to(device)
            cls, seg = model(x)
            loss, _, _ = multitask_loss(cls, seg, y, m, cls_pos_weight=cls_pos_weight)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            losses.append(loss.item())
            if not train:
                y_all += y.cpu().tolist()
                p_all += torch.sigmoid(cls).squeeze(1).cpu().tolist()
                dices += _dice_forged_batch(seg, m)
                pred_nonempty += ((torch.sigmoid(seg) >= 0.5).flatten(1).any(1)).cpu().tolist()
    out = {"loss": float(np.mean(losses))}
    if not train:
        out["auc"] = float(roc_auc_score(y_all, p_all)) if len(set(y_all)) > 1 else float("nan")
        out["dice_forged"] = float(np.mean(dices)) if dices else 0.0
        out["frac_pred_nonempty"] = float(np.mean(pred_nonempty))
    return out


def fit(model, train_loader, val_loader, device, ckpt_dir, epochs=20, lr=1e-4, weight_decay=1e-4,
        patience=6, resume=True, cls_pos_weight=None, history_csv=None):
    """Sélection du meilleur modèle sur  score = AUC(classif) + Dice(localisation, falsifiées)."""
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last, best = ckpt_dir / "last.pth", ckpt_dir / "best_model.pth"
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    if cls_pos_weight is not None:
        cls_pos_weight = torch.as_tensor([cls_pos_weight], dtype=torch.float32, device=device)

    history, best_score, bad = [], -float("inf"), 0
    if resume and last.exists():
        ck = torch.load(last, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        history, best_score, bad = ck["history"], ck["best_score"], ck["bad"]
        print(f"Reprise après l'époque {len(history)} (meilleur score {best_score:.4f})")

    for epoch in range(len(history), epochs):
        t0 = time.time()
        tr = run_epoch(model, train_loader, device, opt, cls_pos_weight)
        va = run_epoch(model, val_loader, device, None, cls_pos_weight)
        score = (0.0 if np.isnan(va["auc"]) else va["auc"]) + va["dice_forged"]
        sched.step(score)
        history.append({"epoch": epoch + 1, "train_loss": tr["loss"], "val_loss": va["loss"],
                        "val_auc": va["auc"], "val_dice_forged": va["dice_forged"],
                        "val_frac_pred_nonempty": va["frac_pred_nonempty"], "score": score,
                        "lr": opt.param_groups[0]["lr"], "seconds": time.time() - t0})
        h = history[-1]
        print(f"Epoch {h['epoch']:02d} | train {h['train_loss']:.3f} | val {h['val_loss']:.3f} | "
              f"AUC {h['val_auc']:.3f} | Dice(forged) {h['val_dice_forged']:.3f} | "
              f"masque non vide {h['val_frac_pred_nonempty']:.2f}")
        if score > best_score:
            best_score, bad = score, 0
            torch.save(model.state_dict(), best)
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "history": history, "best_score": best_score, "bad": bad}, last)
        if history_csv is not None:
            pd.DataFrame(history).to_csv(history_csv, index=False)
        if bad >= patience:
            print("Early stopping.")
            break
    model.load_state_dict(torch.load(best, map_location=device))
    return pd.DataFrame(history)
