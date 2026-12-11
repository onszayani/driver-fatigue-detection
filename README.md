# Détection de la fatigue du conducteur

Projet de Vision par ordinateur avancée · 3ᵉ année cycle ingénieur génie logiciel  · 2026–2027

Le système lit une vidéo du visage d'un conducteur, décide à chaque image si les yeux sont **ouverts** ou **fermés**, puis déclenche une **alerte de fatigue** si la fermeture dure trop longtemps. Un clignement normal (0,1 à 0,4 s) ne déclenche rien ; une fermeture d'au moins 1 s déclenche l'alerte.

## Sommaire

1. [Principe](#principe)
2. [Résultats](#résultats)
3. [Dataset et découpage](#dataset-et-découpage)
4. [Installation](#installation)
5. [Utilisation](#utilisation)
6. [Structure du dépôt](#structure-du-dépôt)
7. [Limites](#limites)
8. [Références et licences](#références-et-licences)
9. [Auteurs](#auteurs)

## Principe

```
Vidéo → image par image → MediaPipe (yeux) → recadrage → MobileNetV2 → P(ouvert)
      → règle sur la durée (≥ 1 s) et PERCLOS (≥ 25 %) → ALERTE FATIGUE
```

1. **Détection des yeux** : MediaPipe FaceLandmarker repère 6 points autour de chaque œil. On recadre un carré centré sur chaque œil, de côté 1,8 fois la taille de l'œil. L'image est convertie de BGR (OpenCV) vers RGB (MediaPipe) avant la détection.
2. **Prétraitement** : niveaux de gris dupliqués sur 3 canaux, redimensionnement en 96×96, normalisation avec la moyenne et l'écart-type d'ImageNet. Tenseur d'entrée : `[B, 3, 96, 96]`. Le niveau de gris réduit l'écart entre l'infrarouge du dataset et la webcam en couleurs.
3. **Classification** : MobileNetV2 pré-entraîné sur ImageNet. Son extracteur produit 1280 caractéristiques, suivies de `Dropout(0,3)` puis `Linear(1280 → 1)`. La sortie est un logit, transformé en probabilité **P(ouvert)** par une sigmoïde. Pour une image, on fait la moyenne des deux yeux.
4. **Règle de fatigue** (notre ajout principal) :
   - un œil est « fermé » si P(ouvert) ≤ 0,7 ;
   - alerte si la fermeture dure sans interruption au moins 1,0 s ;
   - **PERCLOS** : part des images « fermé » sur une fenêtre glissante de 10 s ; alerte si ≥ 25 %. Il n'est calculé que lorsque la fenêtre est pleine.

### Entraînement

| Élément | Valeur |
|---|---|
| Phase 1 | Nouvelle couche seule, lr = 1e-3, 3 époques (environ 89 %) |
| Phase 2 | Fine-tuning de tout le réseau, lr = 1e-4 (99,41 % en validation, époque 2) |
| Perte | `BCEWithLogitsLoss` |
| Optimiseur | Adam, lots de 64, graine 42 |
| Arrêt anticipé | Patience 2, le meilleur modèle est sauvegardé |
| Augmentation | Rotation ±10°, luminosité, contraste, flou léger (entraînement seulement) |

## Résultats

### Test sur 6 personnes jamais vues

| | Seuil 0,5 | Seuil 0,7 |
|---|---|---|
| Accuracy | 98,00 % | 98,29 % |
| Rappel « fermé » | 96,49 % | 97,74 % |
| Yeux fermés non détectés | 220 | 142 |
| Accuracy moyenne par personne | 95,61 % | 96,75 % |

AUC (seuil 0,5) : 0,998. Le seuil 0,7 a été choisi sur la **validation**, pas sur le test : un œil fermé non détecté est l'erreur dangereuse. En contrepartie, les fausses alertes passent de 27 à 69 yeux ouverts pris pour fermés.

Une personne (s0012) représente 71 % du test : le chiffre global reflète surtout elle, d'où la moyenne par personne. Avec 6 personnes, les chiffres sont indicatifs.

### Webcam (une seule personne)

| Condition | Résultat |
|---|---|
| Jour | Environ 96 % par image, lunettes comprises (95,7 % et 96,7 %) |
| Nuit avec lunettes | 78,6 % (reflets) |
| 10 clignements (≤ 0,33 s) | 0 alerte |
| 7 fermetures prolongées (1,33 à 2,73 s) | 7 alertes |
| Vidéo « regard vers le bas » | 0 alerte |

## Dataset et découpage

**MRL Eye** : 84 898 images d'yeux (infrarouge), 37 personnes, 41 946 fermés et 42 952 ouverts, dont 24 001 avec lunettes (28 %).

- Lien de téléchargement : [URL]
- Licence : [à vérifier sur la page du dataset]

Le découpage est fait **par personne**, pas au hasard, pour éviter la fuite de données (le modèle reconnaîtrait la personne au lieu de l'état de l'œil).

| Groupe | Personnes | Images |
|---|---|---|
| Entraînement | 25 | 59 109 (70 %) |
| Validation | 6 | 13 462 (16 %) |
| Test | 6 | 12 327 (15 %) |

Le découpage retenu (graine 926) parmi 5000 tirages est celui dont les proportions d'images, d'yeux fermés et de lunettes sont les plus proches entre groupes.

## Installation

Prérequis : Python [version], [GPU facultatif].

```bash
git clone [URL du dépôt]
cd [nom-du-dépôt]
git checkout [commit]
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

Versions utilisées (à compléter dans `requirements.txt`) :

## Utilisation

Les noms de fichiers ci-dessous sont à adapter à votre dépôt.

```bash
# Entraînement (notebook ou script)
python [train.py]

# Évaluation sur le jeu de test
python [evaluate.py] --weights [chemin/vers/meilleur_modele.pt]

# Démo Gradio : on dépose une vidéo, on récupère la vidéo annotée
python [app.py]
```

La démo renvoie :
- la vidéo annotée (rectangles verts ou rouges sur les yeux, durée de fermeture en cours, PERCLOS, bandeau « ALERTE FATIGUE ») ;
- un résumé ;
- la courbe de P(ouvert) dans le temps.

Chaque vidéo annotée est copiée dans `demo_secours/`.

## Structure du dépôt

À adapter à votre arborescence réelle.

```
.
├── [notebooks/]            entraînement et évaluation
├── [src/]                  détection des yeux, modèle, règle de fatigue
├── [app.py]                interface Gradio
├── requirements.txt
└── README.md
```

## Limites

- Un seul testeur en webcam, et la fatigue est **simulée** : pas de vrais conducteurs somnolents.
- Les seuils (0,7 ; 1,0 s ; 25 %) sont réglés sur nos vidéos : ce sont des paramètres choisis, non validés de façon indépendante.
- Les durées de fermeture mesurées dépassent un peu les durées voulues, car les mi-clos de fermeture et d'ouverture comptent.
- Le PERCLOS est une version simple (basée sur la classification du modèle, fenêtre de 10 s). La littérature le définit autrement et souvent sur une fenêtre plus longue : à vérifier avant toute comparaison.
- Échecs connus : obscurité quasi totale (il faut une caméra infrarouge, comme dans MRL) et reflets de lunettes.
- Comparaison avec une méthode géométrique (EAR) non réalisée : perspective.

## Références et licences

- Dataset MRL Eye : https://www.kaggle.com/datasets/imadeddinedjerarda/mrl-eye-dataset
- Sandler et al., *MobileNetV2: Inverted Residuals and Linear Bottlenecks*, CVPR 2018.
- Documentation MediaPipe FaceLandmarker :[ [lien]](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker)
- Licence du code : [MIT / autre]

## Auteurs

- Ons Zayani
