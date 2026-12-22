"""Tests sans torch : manifeste, masques, split, métriques. Lancer : python -m pytest tests -q"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.manifest import build_manifest, check_masks, match_masks, split_manifest, assert_no_leak
from src.metrics import (best_threshold, localization_report, mask_health_report, seg_scores,
                         sweep_seg_threshold)
from src.preprocessing import align_mask, is_missing, mask_alignment_status, preprocess_pair, resolve_path


def _img(path, h, w, seed=0):
    rng = np.random.default_rng(seed)
    cv2.imwrite(str(path), rng.integers(0, 255, (h, w, 3), dtype=np.uint8))


def _mask(path, h, w):
    m = np.zeros((h, w), np.uint8)
    m[h // 4: h // 2, w // 4: w // 2] = 255
    cv2.imwrite(str(path), m)


@pytest.fixture()
def fake_casia(tmp_path):
    d = tmp_path / "proj" / "data"
    for sub in ("images", "Tp", "masks"):
        (d / sub).mkdir(parents=True)
    # authentiques (certains partagent l'identifiant des fonds falsifiés)
    for i in range(1, 13):
        _img(d / "images" / f"Au_ani_{i:05d}.jpg", 256, 384, i)
    # splicing OK
    _img(d / "Tp" / "Tp_D_CND_M_N_ani00001_sec00002_00100.tif", 256, 384)
    _mask(d / "masks" / "Tp_D_CND_M_N_ani00001_sec00002_00100_gt.png", 256, 384)
    # splicing, masque avec faute de frappe dans le nom (sec0002 au lieu de sec00002)
    _img(d / "Tp" / "Tp_D_CND_M_N_ani00002_sec00003_00101.tif", 256, 384)
    _mask(d / "masks" / "Tp_D_CND_M_N_ani00002_sec0003_00101_gt.png", 256, 384)
    # splicing, masque à une autre échelle mais même aspect (600x450 vs 800x600)
    _img(d / "Tp" / "Tp_D_CNN_M_B_ani00003_nat00001_00102.jpg", 450, 600)
    _mask(d / "masks" / "Tp_D_CNN_M_B_ani00003_nat00001_00102_gt.png", 600, 800)
    # splicing, masque TRANSPOSÉ (384x256 vs image 256x384) -> exclu
    _img(d / "Tp" / "Tp_D_CNN_M_B_ani00004_nat00002_00103.tif", 256, 384)
    _mask(d / "masks" / "Tp_D_CNN_M_B_ani00004_nat00002_00103_gt.png", 384, 256)
    # splicing sans masque -> exclu
    _img(d / "Tp" / "Tp_D_CNN_M_B_ani00005_nat00003_00104.tif", 256, 384)
    # splicing, masque vide -> exclu
    _img(d / "Tp" / "Tp_D_CNN_M_B_ani00006_nat00004_00105.tif", 256, 384)
    cv2.imwrite(str(d / "masks" / "Tp_D_CNN_M_B_ani00006_nat00004_00105_gt.png"), np.zeros((256, 384), np.uint8))
    # copy-move (Tp_S) : NE DOIT PAS être pris pour du splicing
    _img(d / "Tp" / "Tp_S_NNN_S_B_ani00007_ani00007_00106.tif", 256, 384)
    _mask(d / "masks" / "Tp_S_NNN_S_B_ani00007_ani00007_00106_gt.png", 256, 384)
    (d / "Tp" / "Thumbs.db").write_text("x")
    return d


def test_splicing_is_Tp_D_not_Tp_S(fake_casia):
    df, excl, rep = build_manifest(fake_casia, kind="splicing", authentic_ratio=None)
    forged = df[df.label == 1]
    assert set(forged.kind) == {"splicing"}
    assert not forged.image.str.contains("Tp_S_").any()
    ev = rep["naming_evidence"]
    assert ev.loc["S", "frac_bg_equals_source"] == 1.0 and ev.loc["D", "frac_bg_equals_source"] == 0.0


def test_mask_matching_alignment_and_exclusions(fake_casia):
    df, excl, rep = build_manifest(fake_casia, kind="splicing", authentic_ratio=None)
    forged = df[df.label == 1].set_index(df[df.label == 1].image.str.split("/").str[-1])
    assert len(forged) == 3                                    # OK + typo + rescale
    assert forged.loc["Tp_D_CND_M_N_ani00002_sec00003_00101.tif", "mask_match"].startswith("fuzzy")
    assert forged.loc["Tp_D_CNN_M_B_ani00003_nat00001_00102.jpg", "align"] == "resize"
    reasons = dict(zip(excl.image.str.split("/").str[-1], excl.reason))
    assert reasons["Tp_D_CNN_M_B_ani00004_nat00002_00103.tif"] == "mask_transposed"
    assert reasons["Tp_D_CNN_M_B_ani00005_nat00003_00104.tif"] == "no_mask"
    assert reasons["Tp_D_CNN_M_B_ani00006_nat00004_00105.tif"] == "empty_mask"


def test_masks_survive_preprocessing(fake_casia):
    df, _, _ = build_manifest(fake_casia, kind="splicing", authentic_ratio=None)
    df["image"] = df.image.map(lambda p: str(fake_casia.parent / p))
    df["mask"] = df["mask"].map(lambda p: None if is_missing(p) else str(fake_casia.parent / p))
    rep = check_masks(df)                                       # ne lève pas
    assert (rep[rep.label == 1].mask_pixels > 0).all() and (rep[rep.label == 0].mask_pixels == 0).all()
    img, m = preprocess_pair(df[df.label == 1].image.iloc[0], df[df.label == 1]["mask"].iloc[0], augment=True)
    assert img.shape == (3, 256, 256) and m.shape == (1, 256, 256) and set(np.unique(m)) <= {0.0, 1.0}


def test_authentic_subsampling_prefers_originals(fake_casia):
    df, excl, _ = build_manifest(fake_casia, kind="splicing", authentic_ratio=2.0)
    n_forged = int((df.label == 1).sum())
    assert (df.label == 0).sum() == 2 * n_forged
    kept = set(df[df.label == 0].group)
    assert {"ani00001", "ani00002", "ani00003"} <= kept         # originaux des falsifiées gardés


def test_split_has_no_group_leak(fake_casia):
    rows = []
    for g in range(60):
        rows.append(dict(image=f"a{g}", mask=None, label=0, group=f"g{g}"))
        if g % 3 == 0:
            rows.append(dict(image=f"t{g}", mask="m", label=1, group=f"g{g}"))
    tr, va, te = split_manifest(pd.DataFrame(rows), seed=1)
    assert_no_leak(tr, va, te)
    assert len(tr) + len(va) + len(te) == len(rows)


def test_alignment_rules():
    assert mask_alignment_status((256, 384), (256, 384)) == "ok"
    assert mask_alignment_status((256, 384), (384, 256)) == "transposed"
    assert mask_alignment_status((647, 416), (636, 416)) == "resize"
    assert mask_alignment_status((600, 600), (475, 600)) == "incompatible"
    with pytest.raises(ValueError):
        align_mask(np.zeros((384, 256), np.uint8), 256, 384)
    assert is_missing(float("nan")) and is_missing(None) and is_missing("nan") and not is_missing("x.png")


def test_old_absolute_paths_are_rerooted(tmp_path):
    p = resolve_path("/Users/someone/else/proj/data/Tp/x.tif", root=tmp_path)
    assert p == tmp_path / "data" / "Tp" / "x.tif"


def test_old_metric_bug_is_gone():
    """Reproduit le cas du notebook 05 : masques prédits tous vides."""
    n_au, n_fo = 748, 316
    labels = np.r_[np.zeros(n_au), np.ones(n_fo)].astype(int)
    gt = np.zeros((len(labels), 16, 16), np.uint8)
    gt[n_au:, 4:8, 4:8] = 1
    pred = np.zeros((len(labels), 16, 16), np.float32)           # tête de segmentation effondrée
    per_img, summ = localization_report(pred, gt, labels)
    assert summ["n_forged"] == n_fo and summ["mean_IoU"] == 0.0  # plus de 0.703 trompeur
    health = mask_health_report(pred, gt, labels)
    assert any("effondrée" in w for w in health["warnings"])
    good = gt.astype(np.float32) * 0.9
    _, s2 = localization_report(good, gt, labels)
    assert s2["mean_IoU"] > 0.99 and s2["pixel_auc"] > 0.99
    thr, table = sweep_seg_threshold(good, gt, labels)
    assert 0.05 <= thr <= 0.9
    iou, dice, p, r = seg_scores(good[n_au] >= .5, gt[n_au])
    assert iou > .99


def test_best_threshold_and_ela_features(fake_casia):
    y = np.array([0, 0, 0, 1, 1, 1]); p = np.array([.1, .2, .4, .35, .8, .9])
    assert 0.3 <= best_threshold(y, p) <= 0.4
    from src.ela import ela_features
    f = ela_features(fake_casia / "images" / "Au_ani_00001.jpg")
    assert "ela_block_mean_std" in f and np.isfinite(list(f.values())).all()
