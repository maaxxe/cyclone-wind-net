# Cyclone Wind Net — documentation technique

## 1. Objectif

Cyclone Wind Net étudie la prédiction de la vitesse du vent d’un cyclone tropical à partir d’images satellite du dataset NASA Tropical Storm Competition. La tâche est une régression : la sortie est une valeur continue en nœuds.

Huit modèles sont disponibles dans le CLI :

1. un petit CNN entraîné depuis zéro, comme baseline;
2. deux CNN maison plus profonds entraînés depuis zéro, l’un séquentiel et l’autre résiduel;
3. ResNet-50, EfficientNet-B0 et DenseNet121 préentraînés sur ImageNet;
4. ConvNeXt-Tiny préentraîné sur ImageNet;
5. un CNN + GRU temporel, qui exploite quatre images successives d’une même tempête.

Le modèle apprend une relation statistique entre l’apparence des images et les labels. Ses sorties sont expérimentales et ne remplacent pas une mesure météorologique officielle.

## 2. Vue d’ensemble du pipeline

```mermaid
flowchart TD
    A[Sources NASA train et test annotées] --> B[Notebook : exploration et contrôles]
    A --> C[split.py : index image, tempête, temps et vent]
    C --> D[GroupShuffleSplit par storm_id]
    D --> E[splits/train.csv]
    D --> F[splits/val.csv]
    D --> G[splits/test.csv]
    E --> H[data.py : Dataset et prétraitement]
    F --> H
    H --> I{Modèle choisi}
    I --> J[CNN baseline]
    I --> K[CNN custom deep]
    I --> S[CNN custom residual]
    I --> L[Backbones ImageNet : ResNet50, EfficientNetB0, DenseNet121, ConvNeXtTiny]
    I --> R[CNN + GRU temporel]
    J --> M[train.py : MSE + AdamW]
    K --> M
    S --> M
    L --> M
    R --> M
    M --> N[best.pt sélectionné sur RMSE validation]
    M --> O[last.pt pour reprise]
    N --> P[evaluate.py sur test]
    P --> Q[MAE, RMSE et erreurs exportées]
```

## 3. Données et découpage

### 3.1 Une observation

Les dossiers source contiennent `image.jpg` et `features.json`; les dossiers labels correspondants contiennent `labels.json`. L’index exploite :

| Colonne | Contenu |
| --- | --- |
| `image` | Chemin de l’image satellite. |
| `storm_id` | Identifiant utilisé pour isoler les tempêtes entre splits. |
| `relative_time` | Temps relatif de l’observation, en secondes dans les métadonnées utilisées. |
| `wind_speed` | Vitesse cible, en nœuds. |

Le script `src/cyclone/split.py` lit les sources train et test annotées, vérifie la présence de l’image et des JSON, puis écrit les trois CSV. Le dataset contient 114 634 images et 638 tempêtes réparties comme suit :

| Split | Images | Tempêtes |
| --- | ---: | ---: |
| Train | 79 397 | 446 |
| Validation | 16 748 | 96 |
| Test | 18 489 | 96 |

Le découpage est effectué en deux appels à `GroupShuffleSplit`: 30 % des tempêtes sont mises de côté, puis partagées à parts égales en validation et test. Les proportions d’images ne sont pas exactement 70/15/15, car la taille des tempêtes varie.

```mermaid
flowchart LR
    A[Index complet : 638 tempêtes] --> B[GroupShuffleSplit]
    B --> C[Train : 446 tempêtes]
    B --> D[Reste : 192 tempêtes]
    D --> E[GroupShuffleSplit 50/50]
    E --> F[Validation : 96 tempêtes]
    E --> G[Test : 96 tempêtes]
```

Le groupement empêche des images d’une tempête de se retrouver dans train et dans validation ou test. Les CSV des expériences doivent rester identiques pour comparer les modèles.

### 3.2 Exploration

`notebooks/01_exploration.ipynb` charge les CSV, vérifie les chemins, les valeurs manquantes, les distributions de vent, les tempêtes et les images. Il sert à explorer; les traitements réutilisables restent dans `src/cyclone/`.

## 4. Prétraitement et datasets

`src/cyclone/data.py` définit deux datasets PyTorch :

- `CycloneDataset` retourne une image et le label `wind_speed`;
- `CycloneSequenceDataset` retourne une fenêtre d’images, les écarts de temps et le label de la dernière image.

Les images sont redimensionnées en 224 × 224. Pour le CNN baseline, elles sont converties en niveaux de gris et normalisées sur un canal. ConvNeXt-Tiny reçoit trois copies du canal gris et la normalisation ImageNet attendue par ses poids préentraînés. Les augmentations spatiales aléatoires (rotation et translation légères) sont appliquées aux images du train image par image; le Dataset temporel conserve un prétraitement déterministe afin de ne pas transformer chaque frame indépendamment.

```mermaid
flowchart TD
    A[image.jpg] --> B[Conversion grayscale]
    B --> C[Resize 224 × 224]
    C --> D{Architecture}
    D -->|CNN baseline ou custom deep| E[1 canal, normalisation 0.5]
    D -->|ConvNeXt, ResNet, EfficientNet, DenseNet| F[3 canaux répétés, normalisation ImageNet]
    D -->|CNN + GRU| G[Empilement T × 1 × 224 × 224]
    E --> H[Batch PyTorch]
    F --> H
    G --> H
```

## 5. Modèles

### 5.1 CNN baseline

Le CNN de `architectures/baseline.py` est entraîné depuis zéro. Il contient quatre blocs convolutionnels avec normalisation, GELU et sous-échantillonnage, puis un pooling global et une petite tête de régression. Il traite une image en niveaux de gris et fournit une référence simple.

### 5.2 ConvNeXt-Tiny

Le backbone `timm.create_model("convnext_tiny", pretrained=True, num_classes=1, in_chans=3)` réutilise des poids ImageNet et remplace la tête de classification par une seule sortie de régression. Le run actuel emploie la précision mixte CUDA et un taux d’apprentissage de 0,0001.

### 5.3 CNN custom deep

Le CNN custom deep est défini dans `architectures/custom_deep.py` et entraîné sans poids préentraînés. Ses cinq blocs convolutionnels ont respectivement 32, 64, 128, 256 et 512 canaux. Les quatre premiers blocs appliquent un max-pooling; le dernier est suivi d’un pooling global, d’un dropout et d’une sortie linéaire scalaire.

```mermaid
flowchart LR
    A[Grayscale 224 × 224] --> B[Conv 32 + pool]
    B --> C[Conv 64 + pool]
    C --> D[Conv 128 + pool]
    D --> E[Conv 256 + pool]
    E --> F[Conv 512]
    F --> G[Global average pool]
    G --> H[Dropout + Linear]
    H --> I[Vitesse prédite]
```

Il est conçu pour tester si une architecture adaptée au projet et entraînée depuis zéro peut approcher les backbones ImageNet.

### 5.4 CNN custom residual

Le CNN maison résiduel est défini dans `architectures/custom_residual.py`. Il est initialisé aléatoirement et entraîné sans poids ImageNet. Son chemin principal contient 17 convolutions : une convolution d’entrée 5×5, puis quatre étages de deux blocs résiduels à deux convolutions 3×3 chacun. Les étages utilisent respectivement 64, 128, 256 et 384 canaux; la première convolution de chaque étage réduit la résolution. Chaque premier bloc de l’étage projette aussi le raccourci par une convolution 1×1 pour faire correspondre taille et canaux. Le second bloc conserve une connexion identité. Après les étages : pooling global, dropout 0,4 et sortie linéaire scalaire.

Comparaison de structure avec les deux autres CNN maison :

| Modèle | Chemin convolutionnel | Réduction spatiale | Tête de régression |
| --- | --- | --- | --- |
| Baseline | 4 convolutions 3×3 : 32 → 64 → 128 → 192 canaux | Max-pooling après les trois premières | Pooling global, dropout 0,25, linéaire |
| Custom Deep | 5 convolutions 3×3 : 32 → 64 → 128 → 256 → 512 canaux | Max-pooling après les quatre premières | Pooling global, dropout 0,35, linéaire |
| Custom Residual | 17 convolutions sur le chemin principal; 4 projections 1×1 sur les raccourcis | Conv d’entrée stride 2, max-pooling, puis un stride 2 par étage | Pooling global, dropout 0,4, linéaire |

```mermaid
flowchart LR
    A[Image grise 224 × 224] --> B[Conv 5×5, s2, 32]
    B --> C[MaxPool, s2]
    C --> D[Étage résiduel 1 : 2 blocs, 64]
    D --> E[Étage résiduel 2 : 2 blocs, 128]
    E --> F[Étage résiduel 3 : 2 blocs, 256]
    F --> G[Étage résiduel 4 : 2 blocs, 384]
    G --> H[Pooling global]
    H --> I[Dropout 0,4 + linéaire]
    I --> J[Vitesse prédite]
```

Il est donc plus profond que `custom_deep` (17 convolutions principales contre 5), et ajoute des raccourcis résiduels pour faciliter la propagation du signal dans les blocs.

### 5.5 ResNet-50

ResNet-50 est ajouté comme comparaison avec une architecture résiduelle établie. Le code utilise `timm.create_model("resnet50", pretrained=True, num_classes=1, in_chans=3)`. Comme ConvNeXt-Tiny, il reçoit trois copies du canal gris et la normalisation ImageNet. Le batch et le taux d’apprentissage par défaut sont respectivement 8 et 0,0001.

ResNet-50 est disponible dans le CLI, mais n’a pas encore été entraîné; aucune métrique ne doit lui être attribuée avant le run. Les poids préentraînés et les transformations associées sont également décrits dans la [documentation TorchVision](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet50.html).

### 5.6 EfficientNet-B0

EfficientNet-B0 est un backbone ImageNet léger fondé sur la mise à l’échelle composée et des blocs MBConv avec squeeze-and-excitation. Le point d’entrée `timm.create_model("efficientnet_b0", pretrained=True, num_classes=1, in_chans=3)` adapte le classifieur à la régression. L’architecture et l’API de fine-tuning sont décrites dans la [documentation timm EfficientNet](https://huggingface.co/docs/timm/models/efficientnet).

### 5.7 DenseNet121

DenseNet121 réutilise les caractéristiques en reliant chaque couche aux couches précédentes dans ses dense blocks. Il est chargé par `timm.create_model("densenet121", pretrained=True, num_classes=1, in_chans=3)`. Cette connectivité est différente des connexions résiduelles de ResNet et des blocs ConvNeXt; voir la [documentation timm DenseNet](https://huggingface.co/docs/timm/main/models/densenet).

### 5.8 ConvNeXt-Tiny

ConvNeXt-Tiny est également chargé avec `timm.create_model("convnext_tiny", pretrained=True, num_classes=1, in_chans=3)`. Il reste le meilleur modèle mesuré jusqu’ici. Sa sortie comporte une valeur, la vitesse estimée.

### 5.9 CNN + GRU temporel

Le modèle temporel est défini dans `architectures/temporal.py`. Il encode chaque frame avec un CNN, concatène l’embedding image et un scalaire de temps, puis passe les frames ordonnées au GRU. Il prédit le vent de la dernière frame de la fenêtre.

Pour une fenêtre de quatre observations `t0, t1, t2, t3`, les écarts temporels sont calculés depuis `relative_time`, convertis en heures et transformés avec `log1p`. Les observations ne sont ni interpolées ni supposées espacées régulièrement. Les fenêtres sont construites séparément depuis chaque CSV et ne croisent donc jamais les splits.

```mermaid
flowchart LR
    A[Frame t0] --> E0[CNN encodeur]
    B[Frame t1] --> E1[CNN encodeur]
    C[Frame t2] --> E2[CNN encodeur]
    D[Frame t3] --> E3[CNN encodeur]
    E0 --> G[GRU avec deltas temporels]
    E1 --> G
    E2 --> G
    E3 --> G
    T[log1p des écarts en heures] --> G
    G --> R[Vitesse prédite à t3]
```

Les fenêtres sont glissantes et se chevauchent. Avec une longueur de quatre, les trois premières images de chaque tempête ne forment pas encore de fenêtre complète; les nombres de séquences sont donc un peu inférieurs aux nombres d’images.

## 6. Entraînement et checkpoints

`src/cyclone/train.py` choisit le dataset et le modèle, crée les DataLoaders, entraîne avec MSE et AdamW, et calcule les métriques par époque. La RMSE de validation sélectionne le checkpoint.

| Artefact | Rôle |
| --- | --- |
| `best.pt` | Poids de l’époque ayant la plus basse RMSE validation. |
| `last.pt` | État après la dernière époque terminée, incluant l’optimiseur et les états aléatoires pour reprendre. |
| `history.csv` | Loss, MAE et RMSE train/validation par époque. |

La précision mixte est activée automatiquement sur CUDA. Pour reprendre, garder le même dossier et les mêmes options; `--epochs` est le total visé. Exemple pour poursuivre le run temporel de 10 à 20 époques :

```bash
python -m cyclone.train --model temporal --sequence-length 4 --epochs 20 --batch-size 8 --device cuda --num-workers 4 --output-dir runs/temporal --resume
```

## 7. Évaluation et métriques

`src/cyclone/evaluate.py` reconstruit l’architecture à partir du checkpoint, applique le prétraitement correspondant, calcule les prédictions et rapporte :

- **MAE** : erreur absolue moyenne, en nœuds;
- **RMSE** : racine de l’erreur quadratique moyenne, en nœuds, davantage influencée par les grandes erreurs.

Le fichier `R²` n’est pas calculé par l’évaluateur actuel. L’option `--predictions-csv` ajoute `prediction` et `absolute_error` aux lignes évaluées.

Les métriques test des modèles actuels sont dans `resultats.md`. L’analyse des prédictions par intensité montre une tendance générale à surestimer les vents faibles et à sous-estimer les vents forts; l’ampleur de ces biais varie selon le modèle.

## 8. Résultats obtenus

Les temps sont estimés à partir des durées train et validation imprimées par époque, arrondies au dixième de minute; ils excluent le démarrage et le téléchargement initial des poids.

| Modèle | Configuration mesurée | Meilleure époque val. | Temps approx. | MAE val. | RMSE val. | MAE test | RMSE test |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN baseline | 10 époques, batch 16 | 10 | 16 min | 8,539 | 11,612 | 9,366 | 12,564 |
| CNN Custom Deep | 10 époques, batch 16 | 10 | 18 min | 7,628 | 10,280 | 8,092 | 10,771 |
| ResNet-50 préentraîné | 10 époques, batch 8 | 9 | 70 min | 6,912 | 9,234 | 7,303 | 9,722 |
| EfficientNet-B0 préentraîné | 10 époques, batch 8 | 7 | 41 min | 6,598 | 8,911 | 7,372 | 10,026 |
| DenseNet121 préentraîné | 10 époques, batch 8 | 10 | 68 min | 6,664 | 9,009 | 7,156 | 9,690 |
| ConvNeXt-Tiny préentraîné | 10 époques, batch 8 | 7 | 77 min | 7,059 | 9,491 | 7,558 | 10,271 |
| CNN + GRU, 4 frames, 20 époques | batch 8 | 18 | env. 124 min | 8,080 | 10,967 | 8,434 | 11,293 |

Les métriques MAE/RMSE sont en nœuds. DenseNet121 a la meilleure RMSE test des modèles image mesurés (9,690), légèrement devant ResNet-50 (9,722). Le CNN custom residual est disponible, mais n’a pas encore été entraîné.

## 9. Prochain essai maison

Le prochain essai compare le CNN custom residual, entraîné depuis zéro, aux modèles déjà mesurés. Lancer dans un dossier distinct :

```bash
python -m cyclone.train --model custom_residual --epochs 10 --batch-size 8 --device cuda --num-workers 4 --output-dir runs/overnight/custom_residual
```

Conserver les mêmes CSV, résolution et sélection par RMSE validation, puis consigner MAE/RMSE et durée. Comparer d’abord la validation à DenseNet121 (RMSE 9,009); évaluer ensuite le checkpoint retenu sur le test.

## 10. Organisation du dépôt

```text
cyclone-wind-net/
├── data/raw/                 # données NASA locales, ignorées par Git
├── splits/                   # CSV train, validation, test
├── notebooks/                # exploration
├── src/cyclone/
│   ├── config.py             # racine et chemins
│   ├── split.py              # indexation et split groupé
│   ├── data.py               # datasets et prétraitement
│   ├── models.py             # fabrique des modèles
│   ├── architectures/
│   │   ├── baseline.py       # CNN baseline maison
│   │   ├── custom_deep.py    # CNN profond maison
│   │   ├── custom_residual.py # CNN maison résiduel
│   │   └── temporal.py       # CNN + GRU temporel maison
│   ├── train.py              # entraînement et checkpoints
│   └── evaluate.py           # métriques et export prédictions
└── runs/                     # checkpoints et historiques, ignorés par Git
```

## 11. Suite proposée

1. Entraîner le CNN custom residual depuis zéro et comparer sa validation aux autres CNN.
2. Évaluer son meilleur checkpoint sur test et ajouter ses métriques au tableau.
3. Après les comparaisons, étudier une inférence réutilisable sur une image seule et, séparément, sur une séquence temporelle.
