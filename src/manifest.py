"""Construction du manifeste CASIA v2 (splicing), appariement des masques, split sans fuite.

Convention de nommage CASIA v2 :  Tp_<D|S>_<outils>_<...>_<fond>_<source>_<n°>.<ext>
  D = Different : la région collée vient d'une AUTRE image      -> SPLICING
  S = Same      : la région est copiée dans la MÊME image       -> COPY-MOVE
(L'ancienne version du projet prenait Tp_S comme « splicing » : c'était du copy-move.)
"""
from __future__ import annotations

import difflib
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from src.preprocessing import IMG_SIZE, is_missing, mask_alignment_status, preprocess_pair
from src.utils import PROJECT_ROOT

IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")
MASK_EXT = (".png", ".bmp", ".tif", ".tiff", ".jpg")
KIND_PREFIXES = {"splicing": ("Tp_D_",), "copy-move": ("Tp_S_",), "all": ("Tp_D_", "Tp_S_")}


# --------------------------------------------------------------------------- noms
def list_files(folder, exts) -> list[Path]:
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in exts)


def parse_tp_name(stem: str) -> dict:
    parts = stem.split("_")
    info = {"manip": None, "bg_id": None, "donor_id": None, "serial": parts[-1]}
    if len(parts) >= 8 and parts[0] == "Tp":
        info.update(manip=parts[1], bg_id=parts[5].lower(), donor_id=parts[6].lower())
    return info


def au_group(stem: str) -> str:
    parts = stem.split("_")  # Au_ani_00001 -> ani00001 (même identifiant que le fond des Tp_*)
    return (parts[1] + parts[2]).lower() if len(parts) >= 3 else stem.lower()


def _rel(p: Path, root: Path) -> str:
    try:
        return p.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(p)


# --------------------------------------------------------------------------- masques
def mask_stem(p: Path) -> str:
    s = p.stem
    return s[:-3] if s.lower().endswith("_gt") else s


def match_masks(images: list[Path], masks: list[Path], cutoff: float = 0.85) -> dict:
    """image -> (masque, mode). Modes : exact, case, fuzzy(ratio).
    Le matching approché rattrape les fautes de frappe connues dans les noms de masques CASIA
    (ex. cha0003 / cha00003) : il exige le même numéro de série final et une similarité >= cutoff.
    """
    by_exact = {mask_stem(m): m for m in masks}
    by_lower = {k.lower(): m for k, m in by_exact.items()}
    matches, used = {}, set()
    for img in images:
        if img.stem in by_exact:
            matches[img] = (by_exact[img.stem], "exact")
        elif img.stem.lower() in by_lower:
            matches[img] = (by_lower[img.stem.lower()], "case")
        else:
            continue
        used.add(matches[img][0])

    by_serial = defaultdict(list)
    for m in masks:
        if m not in used:
            by_serial[mask_stem(m).split("_")[-1]].append(m)
    cands = []
    for img in images:
        if img in matches:
            continue
        for m in by_serial.get(img.stem.split("_")[-1], []):
            r = difflib.SequenceMatcher(None, img.stem.lower(), mask_stem(m).lower()).ratio()
            if r >= cutoff:
                cands.append((r, img, m))
    for r, img, m in sorted(cands, key=lambda t: -t[0]):
        if img not in matches and m not in used:
            matches[img] = (m, f"fuzzy({r:.2f})")
            used.add(m)
    return matches


# --------------------------------------------------------------------------- manifeste
def build_manifest(data_dir, kind: str = "splicing", authentic_ratio: float | None = 2.0,
                   seed: int = 42, fuzzy_cutoff: float = 0.85):
    """Retourne (df, excluded, report).

    df       : une ligne par image retenue (authentique ou falsifiée avec masque ALIGNÉ et non vide).
    excluded : images écartées + raison (rien n'est jeté silencieusement).
    report   : statistiques de contrôle (nommage S/D, modes d'appariement, alignement).
    authentic_ratio : nb max d'authentiques = ratio x nb de falsifiées (None = tout garder). Les
               originaux des images falsifiées (même groupe) sont gardés en priorité (négatifs difficiles).
    """
    data_dir = Path(data_dir)
    root = data_dir.parent
    au = list_files(data_dir / "images", IMG_EXT)
    tp_all = list_files(data_dir / "Tp", IMG_EXT)
    masks = list_files(data_dir / "masks", MASK_EXT)

    # preuve du sens de S / D : proportion d'images dont fond == source
    ev = pd.DataFrame([{"manip": parse_tp_name(p.stem)["manip"],
                        "same_ids": parse_tp_name(p.stem)["bg_id"] == parse_tp_name(p.stem)["donor_id"]}
                       for p in tp_all])
    naming_evidence = (ev.groupby("manip").same_ids.agg(n="size", frac_bg_equals_source="mean")
                       if len(ev) else pd.DataFrame())

    tp = [p for p in tp_all if p.name.startswith(KIND_PREFIXES[kind])]
    matches = match_masks(tp, masks, fuzzy_cutoff)

    rows, excluded = [], []
    for img in tp:
        info = parse_tp_name(img.stem)
        if img not in matches:
            excluded.append({"image": _rel(img, root), "reason": "no_mask"})
            continue
        mpath, how = matches[img]
        try:
            iw, ih = Image.open(img).size  # taille brute (aucune rotation EXIF)
            mm = cv2.imread(str(mpath), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
        except Exception:
            mm = None
        if mm is None:
            excluded.append({"image": _rel(img, root), "reason": "unreadable"})
            continue
        status = mask_alignment_status((ih, iw), mm.shape)
        if status in ("transposed", "incompatible"):
            excluded.append({"image": _rel(img, root), "reason": f"mask_{status}",
                             "image_hw": (ih, iw), "mask_hw": mm.shape})
            continue
        ratio = float((mm > 127).mean())
        if ratio == 0.0:
            excluded.append({"image": _rel(img, root), "reason": "empty_mask"})
            continue
        rows.append(dict(image=_rel(img, root), mask=_rel(mpath, root), label=1,
                         kind="splicing" if info["manip"] == "D" else "copy-move",
                         group=info["bg_id"] or img.stem.lower(), ext=img.suffix.lower(),
                         height=ih, width=iw, mask_ratio=ratio, mask_match=how, align=status))

    forged_groups = {r["group"] for r in rows}
    au_rows = []
    for p in au:
        try:
            w, h = Image.open(p).size
        except Exception:
            excluded.append({"image": _rel(p, root), "reason": "unreadable"})
            continue
        au_rows.append(dict(image=_rel(p, root), mask=None, label=0, kind="authentic",
                            group=au_group(p.stem), ext=p.suffix.lower(), height=h, width=w,
                            mask_ratio=0.0, mask_match=None, align=None))
    if authentic_ratio is not None and rows:
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(au_rows))
        order = sorted(order, key=lambda i: au_rows[i]["group"] not in forged_groups)  # tri stable
        keep = int(authentic_ratio * len(rows))
        for i in order[keep:]:
            excluded.append({"image": au_rows[i]["image"], "reason": "authentic_subsampling"})
        au_rows = [au_rows[i] for i in sorted(order[:keep])]

    df = pd.DataFrame(au_rows + rows).reset_index(drop=True)
    excluded = pd.DataFrame(excluded)
    report = {
        "kind": kind,
        "n_tp_candidates": len(tp),
        "naming_evidence": naming_evidence,
        "mask_match_modes": pd.Series([m[1].split("(")[0] for m in matches.values()]).value_counts().to_dict(),
        "align_status": df.loc[df.label == 1, "align"].value_counts().to_dict() if len(df) else {},
        "excluded_by_reason": excluded.reason.value_counts().to_dict() if len(excluded) else {},
        "label_counts": df.label.value_counts().to_dict() if len(df) else {},
    }
    return df, excluded, report


# --------------------------------------------------------------------------- split
def split_manifest(df: pd.DataFrame, seed: int = 42, n_outer: int = 7, n_inner: int = 6):
    """~71 / 14 / 14 %, stratifié sur le label ET groupé par image source (aucune fuite)."""
    from sklearn.model_selection import StratifiedGroupKFold
    df = df.reset_index(drop=True)
    tv_idx, te_idx = next(StratifiedGroupKFold(n_outer, shuffle=True, random_state=seed)
                          .split(df, df.label, df.group))
    trainval, test = df.iloc[tv_idx].reset_index(drop=True), df.iloc[te_idx].reset_index(drop=True)
    tr_idx, va_idx = next(StratifiedGroupKFold(n_inner, shuffle=True, random_state=seed)
                          .split(trainval, trainval.label, trainval.group))
    train, val = trainval.iloc[tr_idx].reset_index(drop=True), trainval.iloc[va_idx].reset_index(drop=True)
    assert_no_leak(train, val, test)
    return train, val, test


def assert_no_leak(*parts: pd.DataFrame):
    sets = [set(p.group) for p in parts]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            inter = sets[i] & sets[j]
            assert not inter, f"Fuite de groupes entre partitions {i} et {j} : {sorted(inter)[:5]}"
    for p in parts:
        assert p.label.nunique() == 2, "Une partition ne contient qu'une seule classe"


def check_masks(df: pd.DataFrame, raise_on_error: bool = True) -> pd.DataFrame:
    """Vérifie, À LA RÉSOLUTION DU MODÈLE, que chaque image falsifiée a un masque non vide
    et que chaque authentique n'en a pas. Retourne le tableau des pixels de masque par image."""
    rows = []
    for r in df.itertuples():
        _, m = preprocess_pair(r.image, None if is_missing(r.mask) else r.mask)
        rows.append({"image": r.image, "label": r.label, "mask_pixels": int(m.sum()),
                     "mask_ratio_model": float(m.mean())})
    out = pd.DataFrame(rows)
    bad = out[((out.label == 1) & (out.mask_pixels == 0)) | ((out.label == 0) & (out.mask_pixels > 0))]
    if len(bad) and raise_on_error:
        raise AssertionError(f"{len(bad)} masques incohérents avec leur label, ex. : {bad.image.head(5).tolist()}")
    return out
