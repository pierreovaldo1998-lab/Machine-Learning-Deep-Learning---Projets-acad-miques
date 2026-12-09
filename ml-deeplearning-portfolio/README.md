# Machine Learning & Deep Learning — Projets académiques

Travaux réalisés à la Faculté des Sciences de l'Université d'État d'Haïti (FDS/UEH), dans le cadre du programme FRST. Ils couvrent l'apprentissage supervisé et non supervisé (scikit-learn) et la classification d'images par réseaux de neurones convolutifs (TensorFlow/Keras).

**Auteur :** Ovaldo PIERRE

## Contenu du dépôt

| Dossier | Fichier | Description |
|---|---|---|
| `notebooks/` | `01_Machine_Learning.ipynb` | EDA, prétraitement, classification, régression, clustering |
| `notebooks/` | `02_Deep_Learning_CNN_CIFAR10.ipynb` | CNN from scratch, transfer learning (VGG16), matrice de confusion, Grad-CAM |
| `reports/` | `Rapport_Machine_Learning.docx` | Rapport d'analyse des 4 exercices ML |
| `reports/` | `Rapport_Deep_Learning_CIFAR10.docx` | Rapport d'analyse du projet Deep Learning |

---

## Projet 1 — Machine Learning

### Exercice 1 — Exploration et prétraitement (Heart Disease, UCI id 45)

- 303 patients, 14 attributs ; cible `num` (présence de maladie coronarienne, 0 à 4).
- Valeurs manquantes : 6 valeurs (1,92 %) dans `ca` et `thal`, imputées par le mode du plus proche voisin (distance euclidienne sur les variables continues, après filtrage sur l'égalité des variables catégorielles).
- Valeurs aberrantes (IQR) : conservation des valeurs cliniquement plausibles (`trestbps`, `chol`), suppression des valeurs incohérentes (1 en `thalach`, 5 en `oldpeak`).
- Variables les plus corrélées à la cible : `ca` (0,525), `thal` (0,505), `oldpeak` (0,492).
- Encodage (OneHotEncoder, LabelEncoder), standardisation, séparation 80/20 stratifiée.

### Exercice 2 — Classification supervisée (Pima Indians Diabetes, Kaggle)

768 patients, 8 variables médicales, classes déséquilibrées (65,1 % / 34,9 %). Performances sur le jeu de test :

| Modèle | Accuracy | Précision | Rappel | F1 | AUC |
|---|---|---|---|---|---|
| Régression logistique | 0,714 | 0,609 | 0,519 | 0,560 | 0,823 |
| K-NN (k=5) | 0,701 | 0,583 | 0,519 | 0,549 | 0,740 |
| SVM (noyau RBF) | 0,753 | 0,660 | 0,611 | 0,635 | 0,792 |
| Random Forest (100 arbres) | 0,760 | 0,681 | 0,593 | 0,634 | 0,815 |

- Optimisation du Random Forest par GridSearchCV : `max_depth=10`, `min_samples_split=2`, `n_estimators=100`.
- Validation croisée 5-fold : accuracy moyenne de 0,777 (écart-type 0,039).
- Matrice de confusion du modèle optimisé : 33 vrais positifs, 21 faux négatifs, 85 vrais négatifs, 17 faux positifs (rappel de 33/54 ≈ 0,61).

### Exercice 3 — Régression (California Housing)

20 640 blocs de recensement, 8 variables ; cible : valeur médiane des maisons.

| Modèle | MAE | RMSE | R² |
|---|---|---|---|
| Régression linéaire | 0,5332 | 0,7456 | 0,5758 |
| Ridge (α=1) | 0,5332 | 0,7456 | 0,5758 |
| Lasso (α=0,1) | 0,6222 | 0,8244 | 0,4814 |
| Gradient Boosting | 0,3717 | 0,5422 | 0,7756 |

Le revenu médian (`MedInc`) domine : coefficient Lasso de 0,711 et 60,4 % de l'importance dans le Gradient Boosting. Le modèle sous-estime les valeurs cibles élevées (environ 5), peu représentées.

### Exercice 4 — Clustering (Mall Customers, Kaggle)

200 clients ; variables retenues : revenu annuel et score de dépense, standardisées. Choix de k=5 par méthode du coude et score de silhouette.

| Méthode | Silhouette | Calinski-Harabasz | Davies-Bouldin |
|---|---|---|---|
| K-Means (k=5) | 0,5547 | 248,65 | 0,5722 |
| DBSCAN (eps=0,38, min_samples=6) | 0,4221 | 78,92 | 1,4194 |
| GMM (5 composantes) | 0,5537 | 244,94 | 0,5760 |

K-Means et GMM obtiennent des résultats quasi identiques, DBSCAN est nettement en retrait et classe 23 points comme bruit. Projections PCA et t-SNE pour la visualisation.

---

## Projet 2 — Deep Learning : classification d'images CIFAR-10

60 000 images couleur 32×32 en 10 classes (50 000 en entraînement, 10 000 en test).

- **Modèle 1 :** CNN construit from scratch (3 blocs Conv2D + BatchNorm + MaxPool, Dropout, Dense 256).
- **Modèle 2 :** transfer learning avec VGG16 pré-entraîné sur ImageNet, base gelée, images redimensionnées à 48×48.
- Protocole commun : Adam, batch de 64, 50 époques maximum, EarlyStopping (patience 5), ReduceLROnPlateau.

| Modèle | Accuracy | Précision (macro) | Rappel (macro) | F1 (macro) |
|---|---|---|---|---|
| CNN from scratch | 0,7835 | 0,7828 | 0,7835 | 0,7828 |
| VGG16 (transfer learning) | 0,6359 | 0,6371 | 0,6359 | 0,6357 |

- Le CNN from scratch est le plus performant et le plus rapide à entraîner (environ 8 s par époque contre 115 s pour VGG16).
- Surapprentissage observé : précision d'entraînement supérieure à 0,87, précision de validation autour de 0,79.
- Confusions principales du CNN : chien → chat (16,9 %), chat → chien (14,6 %), camion → automobile (7,6 %).
- Interprétabilité : cartes d'activation des premières couches et Grad-CAM.
- Fondements mathématiques : convolution 2D, partage de paramètres, transfer learning.

---

## Limites et pistes d'amélioration

- **Pima :** le rappel reste modeste (21 faux négatifs sur 54 diabétiques). La recherche d'hyperparamètres a été optimisée sur l'accuracy alors que le rappel est la métrique prioritaire. Pistes : `scoring="recall"` ou F-bêta, ajustement du seuil de décision, rééquilibrage des classes.
- **CNN :** surapprentissage persistant. Pistes : augmentation de données, régularisation plus forte.
- **VGG16 :** base entièrement gelée. Pistes : fine-tuning des dernières couches, images de plus grande taille.
- Travaux à vocation pédagogique : pas de déploiement ni de pipeline de production.

## Reproduire les analyses

```bash
git clone https://github.com/<VOTRE-NOM-UTILISATEUR>/ml-deeplearning-portfolio.git
cd ml-deeplearning-portfolio
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/
```

Les jeux de données sont téléchargés automatiquement au lancement des notebooks (UCI, Kaggle via `kagglehub`, scikit-learn, Keras). Un compte Kaggle peut être requis pour les deux jeux de données Kaggle.
