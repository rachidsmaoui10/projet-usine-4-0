# Projet Usine 4.0 — CY Tech

Application au deep learning, ING3 option IA, décembre 2026  
Étudiant : **Rachid SMAOUI** (projet réalisé individuellement ; situation expliquée séparément à l’enseignant).

Le projet traite deux besoins industriels : la détection et la localisation des défauts de tôles (NEU-DET), y compris lorsqu'une classe est rare, et la détection d'anomalies de fonctionnement de pompes (SKAB). Le rapport est dans [projet/rapport.pdf](projet/rapport.pdf).

## 1. Installation

Prérequis : Git, [uv](https://docs.astral.sh/uv/), accès Internet pour le premier téléchargement des dépendances/données, et accès au dépôt privé. Depuis un dossier vide :

```bash
git clone --branch submission/final https://github.com/rachidsmaoui10/projet-usine-4-0.git
cd projet-usine-4-0
uv sync
```

Le projet conserve l’environnement du cours (`pyproject.toml`, `uv.lock`, `outils/`). Les commandes passent par `uv run` ; pas d'activation manuelle d'un environnement. Les calculs ont été exécutés sur CPU ; aucun GPU CUDA n'est nécessaire.

## 2. Données et sauvegardes

1. Télécharger le jeu [NEU-DET](https://www.kaggle.com/datasets/zy12345/neudet) sur Kaggle (1 800 images JPG et 1 800 annotations XML). Extraire le dataset dans `donnees/NEU/`, conformément à la section Données du [dépôt du cours](https://github.com/FranklinB13/applications-modeles-ia-td). Préserver les noms des images et annotations et leurs répertoires. La commande de préparation utilise `tp.voc_vers_yolo` et le découpage officiel `tp.decoupage_neu()`.
2. SKAB est téléchargé/chargé automatiquement par `tp.charger_skab()` au premier lancement. Ne pas mélanger les enregistrements.
3. Dans les [Releases du dépôt](https://github.com/rachidsmaoui10/projet-usine-4-0/releases/tag/rendu-usine4), télécharger l'asset **usine4-modeles.zip** et extraire son contenu directement dans `projet/modeles/` (sans dossier intermédiaire supplémentaire). Cela fournit les poids et seuils déjà figés, sans les versionner dans Git. Si le dossier `projet/modeles/` contient déjà les neuf fichiers requis (par exemple dans l’archive de vérification), il n’est pas nécessaire de télécharger ou d’extraire de nouveau les poids.

Fichiers attendus :

```text
projet/modeles/
├── classique_complet.joblib
├── classique_rare.joblib
├── yolo_complet.pt
├── yolo_rare.pt
├── yolo_rare_equilibre.pt
├── yolo_rare_augmente.pt
├── inspection_seuils_yolo.json
├── skab_classiques.joblib
├── skab_ae.pt
└── skab_lstm.pt          # facultatif : étude complémentaire, validation seule
```

Sous PowerShell, après avoir téléchargé l'archive dans le dossier courant :

```powershell
Expand-Archive -Path .\usine4-modeles.zip -DestinationPath .\projet\modeles -Force
```

Sous Linux/macOS, avec `unzip` :

```bash
mkdir -p projet/modeles
unzip usine4-modeles.zip -d projet/modeles
```

L'asset **resultats_usine4.zip** présente les CSV et illustrations des exécutions du 20 décembre 2026. Conformément au sujet, les sauvegardes de modèles, données générées, caches et sorties ne font pas partie des fichiers versionnés ; les archives de vérification peuvent les contenir. Ne charger les fichiers de modèles que depuis ce dépôt de confiance.

## 3. Reproduction des résultats

Depuis la racine du dépôt, après avoir suivi les étapes précédentes :

```bash
uv run python -m projet.main
```

La commande prépare ou vérifie les découpages, charge les sauvegardes et reproduit les évaluations de test de toutes les variantes. Elle ne réentraîne aucun modèle et ne choisit aucun seuil sur le test. Un message explicite indique si des poids sont manquants.

**Dernière durée mesurée : 1,64 min (98,4 s)** ; précédente relance : 1,73 min (103,8 s) sur Intel Core i5-1335U, 15,6 Go de RAM, Windows, CPU uniquement, Python 3.13, PyTorch CPU et Ultralytics 8.4.175. Mesure après installation, téléchargement des données et préparation initiale, avec les poids présents. Le premier lancement sur un clone propre peut prendre un peu plus de temps pour convertir/copier les images et télécharger SKAB. Le temps sur une machine de l’école n'a pas été mesuré.

### Refaire les entraînements si nécessaire (long)

```bash
uv run python -m projet.main --train
```

Cette option reconstruit les jeux, réentraîne les quatre YOLO, les références classiques et SKAB, et sélectionne les seuils sur validation uniquement. Les entraînements CPU prennent plusieurs dizaines de minutes (non inclus dans les 1,73 min ci-dessus). Pour des résultats identiques, utiliser les sauvegardes fournies. Après avoir figé les modèles, la commande sans option permet de reproduire le test. Ne pas modifier les réglages à partir des résultats de test.

Autres commandes :

```bash
uv run python -m projet.main --prepare
uv run python -m projet.analyser_erreurs
```

La première vérifie/prépare les données ; la seconde produit des illustrations d'erreurs **sur validation**, avec le modèle augmenté et le seuil déjà figé. Elle ne réutilise pas le test.

### Études complémentaires sur validation (facultatives)

Les résultats principaux de test sont ceux des modèles gelés avant leur évaluation. Les deux études ci-dessous ont été menées séparément sur la validation, sans réutiliser le test ni remplacer les poids de la comparaison principale.

```bash
uv run python -m projet.maintenance_lstm
uv run python -m projet.etude_epochs --epochs 25
uv run python -m projet.etude_epochs --epochs 50
```

Le LSTM est un autoencodeur récurrent à 16 ou 32 unités cachées : mêmes fenêtres, protocoles A/B/AB, coût et seuils candidats que l'autoencodeur CNN. Les six entraînements ont duré 26,60 s. Les deux commandes YOLO sont longues (21,39 et 41,25 min mesurées) : elles ne sont pas nécessaires pour reproduire le test principal. Profils YOLO : graine 0, résolution 256, batch 8, arrêt anticipé avec patience 6 ou 8, respectivement. Chaque entraînement part des poids génériques. La meilleure époque est observée sur la validation, non sur le test. Le modèle à 50 époques n'est pas le modèle utilisé pour les résultats de test ci-dessous.

## 4. Organisation et protocole

| Fichier | Rôle |
|---|---|
| `projet/main.py` | Entrée unique : préparation, contrôle des jeux et enchaînement |
| `projet/inspection.py` | Référence HOG/SVM, prédictions YOLO, appariements IoU, métriques, seuils et coût |
| `projet/entrainer_comparaison.py` | Entraînement YOLO complet, rare et répété |
| `projet/preparer_augmentation.py` | Transformations ciblées et quatrième entraînement YOLO |
| `projet/maintenance.py` | SKAB, ACP, Isolation Forest, autoencodeur, scores, seuils et évaluation |
| `projet/maintenance_lstm.py` | Étude supplémentaire LSTM sur validation uniquement |
| `projet/etude_epochs.py` | Étude sûre et indépendante des budgets 25/50 pour YOLO rare augmenté |
| `projet/analyser_erreurs.py` | Illustrations et erreurs par image de validation |
| `projet/preparer_rare.py`, `projet/preparer_rare_equilibre.py`, `projet/entrainer_neu.py` | Scripts intermédiaires de mise au point (la commande principale suffit) |
| `projet/rapport.pdf` | Rapport et recommandations |

**NEU-DET :** même découpage officiel pour toutes les méthodes : 1 080/120/600 images. La classe scratches est réduite de 180 à 15 originaux exclusivement au train (graine 0, 915 images restantes). Répétition et augmentation ciblée utilisent 75 copies ou variantes supplémentaires (990 images au train). Les 120 images de validation et 600 de test restent identiques. Les quatre YOLO sont entraînés à partir des mêmes poids génériques YOLOv8n, en 12 époques à 256 pixels, batch 8, CPU. Le coût métier vaut `10 * FN + FP` ; seuils 0,75 pour les références classiques et 0,10 pour les YOLO. La référence SVM compare quatre combinaisons (C et percentile) ; pour chacune, 23 seuils de score sont évalués sur la validation. Cette recherche locale reste limitée. Un appariement exige une classe correcte et IoU >= 0,50. La métrique mAP est calculée avec interpolation à 101 niveaux de rappel.

**SKAB :** séparation par enregistrement : 8 expériences fournissent des préfixes normaux d’apprentissage, 9 servent à la validation, 17 au test. Normalisation ajustée sur le train ; fenêtres de 32 mesures, pas de 4. Trois protocoles de données normales comparés, ACP, Isolation Forest et autoencodeur convolutionnel temporel. Coût = `100 * événements manqués + 5 * (épisodes de fausse alerte + points normaux alertés * 4 / 32)`. Modèles et seuils sélectionnés par ce coût sur la validation. Le protocole AB combiné est retenu pour les trois familles. Un délai est mesuré depuis le début de l'anomalie annotée vers la première alerte dans cet intervalle ; ce n'est pas un temps d'avance sur une panne.

## 5. Résultats de test

| Inspection | mAP50 | mAP50-95 | Précision | Rappel | FN | FP | Coût |
|---|---:|---:|---:|---:|---:|---:|---:|
| Classique complet | 5,13 % | 1,71 % | 20,57 % | 7,51 % | 1330 | 417 | 13717 |
| Classique rare | 4,92 % | 1,68 % | 13,40 % | 7,51 % | 1330 | 698 | 13998 |
| YOLO complet | 67,85 % | 36,96 % | 41,16 % | 77,68 % | 321 | 1597 | 4807 |
| YOLO rare | 52,97 % | 28,50 % | 34,65 % | 67,18 % | 472 | 1822 | 6542 |
| YOLO rare répété | 62,42 % | 32,78 % | 42,76 % | 70,45 % | 425 | 1356 | 5606 |
| YOLO rare augmenté | 66,95 % | 35,52 % | 43,05 % | 77,12 % | 329 | 1467 | 4757 |

Avec 188 rayures annotées au test, le YOLO rare détecte 34 objets (AP50 11,2 %) ; après augmentation, 167 objets (AP50 76,2 %). Le coût global baisse de 27,3 % par rapport au rare. L'augmentation a été retenue sur le coût en validation avant le test.

| Maintenance | Détectés /17 | Manqués | Fausses alertes | Délai moyen (s) | Coût |
|---|---:|---:|---:|---:|---:|
| ACP 95 % | 11 | 6 | 46 | 107,55 | 928,75 |
| Isolation Forest | 10 | 7 | 116 | 34,1 | 1393,75 |
| Autoencodeur | 16 | 1 | 97 | 74,25 | 811,88 |

L'ACP minimise le coût sur validation (296,875 unités) et reste la référence sélectionnée avant test ; le meilleur coût de l'autoencodeur sur test est une observation, pas une nouvelle sélection. Les deux besoins nécessitent une validation industrielle supplémentaire.

### Résultats complémentaires (validation uniquement)

| Budget YOLO rare augmenté | Max. mAP50 | Max. mAP50-95 | Époque du max. mAP50-95 | Durée |
|---|---:|---:|---:|---:|
| 12 | 66,71 % | 37,38 % | 12 | 18,02 min |
| 25 | 69,72 % | 39,02 % | 24 | 21,39 min |
| 50 | 70,41 % | 40,45 % | 49 | 41,25 min |

Les taux d'apprentissage diffèrent selon le budget. La progression ralentit vers les dernières époques, sans signe net de surapprentissage durable. L'optimum global n'est pas démontré. Les modèles initiaux à 12 époques restent figés pour garantir la cohérence de l'évaluation finale.

| SKAB (9 expériences de validation) | F1 points | AP points | Manqués | Fausses alertes | Délai (s) | Coût |
|---|---:|---:|---:|---:|---:|---:|
| ACP 95 % | 0,487846 | 0,598114 | 2 | 14 | 85,000 | 296,875 |
| LSTM h16 | 0,483346 | 0,622069 | 2 | 23 | 67,000 | 390,000 |
| CNN AE | 0,507123 | 0,670730 | 1 | 39 | 64,875 | 413,125 |
| Isolation Forest | 0,138833 | 0,447611 | 4 | 41 | 112,400 | 646,250 |

Le LSTM réduit le coût du CNN de 5,6 %, mais manque un événement supplémentaire. L'ACP conserve le coût minimal sur validation ; aucune nouvelle sélection sur test n'a été effectuée. L'étude LSTM ne constitue pas un test de prédiction avant l'apparition de l'anomalie.

### Complément de convergence (validation seule, après comparaison principale)

Trois entraînements YOLO supplémentaires ont été exécutés en parallèle sur CPU avec un budget maximal de 50 époques, patience 8, 3 threads, graine 0, résolution 256, batch 8 et les mêmes réglages que l'étude du modèle augmenté. Seuls les cycles dont la validation est terminée sont comptés. Les poids de test du rendu principal n'ont pas changé.

| Variante | Époques évaluées | Meilleure époque mAP50-95 | Max. mAP50-95 (validation) |
|---|---:|---:|---:|
| Complet | 23 | 17 | 38,645 % |
| Rare | 24 | 24 | 31,475 % |
| Rare répété | 24 | 24 | 36,482 % |
| Rare augmenté | 50 | 49 | 40,449 % |

Commande reproductible (exemple complet, adapter jeu et nom pour les deux autres) :

```powershell
uv run python -c "import torch; from pathlib import Path; from outils import tp_utils as tp; torch.set_num_threads(3); torch.set_num_interop_threads(1); tp.charger_yolo('yolov8n.pt').train(data=str(tp.DONNEES/'NEU_YOLO_projet'/'config.yaml'), epochs=50, patience=8, imgsz=256, batch=8, device='cpu', workers=0, seed=0, deterministic=True, warmup_epochs=1, close_mosaic=3, plots=True, project=str(Path('projet/sorties/etude_50_comparaison').resolve()), name='complet_50')"
```

Pour rare : jeu `NEU_YOLO_rare`, nom `rare_50`. Pour répété : jeu `NEU_YOLO_rare_equilibre`, nom `rare_equilibre_50`. Les historiques valides s'arrêtent aux époques indiquées dans le tableau ; les exécutions ont été interrompues. Budget et taux d'apprentissage diffèrent du paramétrage initial à 12 époques.

L'étude complémentaire SKAB a évalué les 50 checkpoints du CNN et du LSTM h=16 sur la même validation (protocole AB).

| Modèle | Coût à 12 | Coût à 25 | Coût à 50 | Meilleure époque | Coût minimal |
|---|---:|---:|---:|---:|---:|
| CNN | 413,125 | 388,125 | 477,500 | 15 | 328,750 |
| LSTM | 390,000 | 374,375 | 426,250 | 16 | 338,125 |

```bash
uv run python -m projet.etude_maintenance_50
uv run python -m projet.etude_maintenance_toutes_epoques
```

La référence ACP conserve le coût minimal sur validation (296,875). Les meilleurs checkpoints sont observés sur un seul jeu de validation, pas des optima universels. Les nouvelles études n'ont pas été évaluées sur le test. Le pipeline principal reproduit toujours la campagne de test initiale en 1,64 minute mesurée. Les CSV des études complémentaires sont dans l'asset `etudes_complementaires.zip` de la Release `rendu-usine4`. Ces entraînements facultatifs ne sont pas nécessaires à la relance.

### Sorties générées

- `projet/sorties/inspection/test_resume.csv` : résultats globaux.
- `projet/sorties/inspection/test_classes.csv` : résultats par classe.
- `projet/sorties/skab/test_resume.csv` : résultats globaux.
- `projet/sorties/skab/test_experiences.csv` : résultats par expérience, délais, alarmes et événements manqués.
- `projet/sorties/skab/etude_lstm/` : résultats de validation LSTM et comparaison des quatre familles.
- `courbes_entrainement/` dans l'archive de résultats : historiques YOLO à 12, 25 et 50 époques.
- Les CSV `validation_*.csv` sont produits par les options de formation/validation et inclus dans l'archive de résultats. L'analyse qualitative sur validation se trouve sous `projet/sorties/inspection/analyse_validation/`.

## 6. Usage des outils d'IA

Usage de l’IA : j’ai réalisé les expérimentations sur mon ordinateur et obtenu les résultats chiffrés par exécution du pipeline. L’IA m’a servi d’assistant pour le développement et le débogage du code, l’analyse des résultats et la rédaction des documents.
