# Image Splicing Detection — CASIA

## Structure attendue des données
Placez le dossier `data/` à la racine du projet :

```text
data/
  images/   # images authentiques Au_*
  Tp/       # images manipulées Tp_*
  masks/    # masques *_gt.png
```

Les notebooks ne déplacent ni ne renomment les données.

## Ordre d'exécution
1. `01_dataset_exploration.ipynb`
2. `02_preprocessing_and_split.ipynb`
3. `03_ela_baseline.ipynb`
4. `04_train_multitask_model.ipynb`
5. `05_evaluation_and_error_analysis.ipynb`
6. `06_xai_gradcam.ipynb`
7. `07_robustness_experiments.ipynb`

## Important
- Le notebook sélectionne les fichiers `Tp_S_*` comme candidats splicing et écarte `Tp_D_*`. Vérifier cette convention avec la documentation de la copie CASIA utilisée.
- Les images falsifiées sans masque correspondant sont exclues de l'entraînement de segmentation.
- Vérifier les masques visuellement et vérifier l'alignement image/masque.
- La séparation groupée par identifiants extraits des noms limite certaines fuites, mais ne garantit pas l'absence de toute source commune entre partitions.
- Commencer avec peu d'images et batch size 2 ou 4 sur une machine à mémoire limitée.
- Le modèle est un prototype de recherche/enseignement, pas un outil de certification médico-légale.
