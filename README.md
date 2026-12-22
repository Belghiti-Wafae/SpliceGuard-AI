# SpliceGuard-AI — détection et localisation de splicing (CASIA v2)

Détecteur multi-tâches (EfficientNet-B0 + décodeur U-Net) : **classification** authentique / splicing
et **localisation** de la région insérée, avec baseline ELA, analyse d'erreurs, XAI et robustesse.

## Données attendues
```text
data/
  images/   # authentiques  Au_*.jpg
  Tp/       # falsifiées    Tp_*.tif / Tp_*.jpg
  masks/    # masques       *_gt.png
```
Les notebooks ne déplacent ni ne renomment les données.

## Ordre d'exécution
1. `01_dataset_exploration.ipynb` — manifeste, appariement des masques, contrôles (écrit `results/dataset_manifest.csv`)
2. `02_preprocessing_and_split.ipynb` — split groupé sans fuite
3. `03_ela_baseline.ipynb` — ELA (visuel) + baseline quantitative ELA → Random Forest
4. `04_train_multitask_model.ipynb` — test de sur-apprentissage puis entraînement reprenable
5. `05_evaluation_and_error_analysis.ipynb` — métriques, **santé des masques**, seuils sur la validation, FN/FP
6. `06_xai_gradcam.ipynb` — Grad-CAM (classe splicing), IoU, pointing game, sanity check
7. `07_robustness_experiments.ipynb` — JPEG, bruit, flou, redimensionnement, luminosité (TPR **et** FPR)

Tests (sans GPU, sans données réelles) : `python -m pytest tests -q`

## Convention CASIA v2 (important)
`Tp_<D|S>_...` : **D = Different → splicing**, **S = Same → copy-move**. Ce projet entraîne sur `Tp_D_*`.
Le notebook 01 le vérifie sur vos données (part des images dont l'id du fond == l'id de la source collée : ≈ 0 pour D, ≈ 1 pour S).
`build_manifest(kind="copy-move")` permet de tester la généralisation vers l'autre type de falsification.

## Structure du code
| Module | Rôle |
|---|---|
| `src/preprocessing.py` | lecture (sans rotation EXIF), alignement image/masque, prétraitement unique |
| `src/manifest.py` | manifeste, appariement des masques (exact / casse / approché), exclusions tracées, split groupé |
| `src/dataset.py` | `CASIASplicingDataset` (validation image ↔ masque) |
| `src/losses.py`, `src/train.py` | perte multi-tâches anti-effondrement, entraînement reprenable |
| `src/metrics.py` | classification + localisation (falsifiées uniquement) + diagnostic des masques |
| `src/ela.py`, `src/robustness.py`, `src/xai.py`, `src/inference.py` | baseline ELA, dégradations, Grad-CAM, inférence |

## Limites connues
- Redimensionnement 256×256 de toute l'image : il atténue les traces de compression/bruit sur lesquelles reposent ELA et les analyses bas niveau. Une variante par patchs sans redimensionnement serait plus fidèle à ces traces.
- Biais de format dans CASIA (authentiques `.jpg`, falsifiées en grande partie `.tif`) : à contrôler avec un test inter-datasets (DEFACTO, Columbia).
- Le split groupé s'appuie sur l'identifiant du fond ; il n'exclut pas toute source commune (image « donneuse » partagée).
- Prototype de recherche/enseignement, pas un outil de certification médico-légale.
