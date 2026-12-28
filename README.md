# Analyse de sentiment IMDB : SimpleRNN, LSTM et BiLSTM

## 1. Présentation

Projet de **NLP et Deep Learning** qui classe des critiques de films en anglais en deux catégories : **positive** ou **negative**.

Trois réseaux récurrents sont étudiés :
- SimpleRNN ;
- LSTM ;
- BiLSTM (LSTM bidirectionnel).

Une baseline **TF-IDF + régression logistique** sert de référence classique. Une application Streamlit permet ensuite de tester les modèles entraînés sur de nouvelles critiques.

**Dataset :** *IMDB Dataset of 50K Movie Reviews*, avec les colonnes `review` et `sentiment`. Le CSV n'est pas inclus dans le dépôt.

## 2. Structure réelle du dépôt

```text
.
├── README.md
├── requirements.txt
├── pytest.ini
├── train.py                         # point d'entrée de l'entraînement
├── src/
│   ├── config.py                    # chemins et hyperparamètres
│   ├── data.py                      # nettoyage, split et vectorisation
│   ├── models.py                    # SimpleRNN, LSTM et BiLSTM
│   ├── train.py                     # pipeline d'entraînement
│   ├── evaluate.py                  # métriques et graphiques
│   └── predict.py                   # chargement et prédiction
├── tests/
│   └── test_pipeline.py
├── sentiment_analysis_lstm_project/
│   ├── app.py                       # application Streamlit
│   └── artifacts/
│       ├── simple_rnn.keras
│       ├── lstm.keras
│       ├── bilstm.keras
│       ├── results.json
│       └── graphiques d'évaluation
└── data/
    └── IMDB Dataset.csv             # à ajouter localement
```

Les dossiers `data/` et les données CSV sont volontairement exclus de Git pour éviter de versionner un fichier volumineux.

## 3. Installation

Python **3.10 à 3.12** est recommandé.

Créer et activer l'environnement virtuel depuis la racine du dépôt :

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

Installer les dépendances :

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Télécharger le fichier *IMDB Dataset.csv* depuis la source du dataset (Kaggle : [IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)), puis le placer dans :

```text
data/IMDB Dataset.csv
```

## 4. Exécution

Toutes les commandes suivantes doivent être lancées depuis la **racine du dépôt**.

### Entraîner les modèles

Entraîner les modèles définis par défaut (SimpleRNN et BiLSTM) :

```bash
python train.py
```

Entraîner les trois architectures :

```bash
python train.py --models simple_rnn lstm bilstm
```

Lancer un essai rapide sur un sous-échantillon :

```bash
python train.py --sample 2000 --epochs 1
```

Les résultats et modèles sont enregistrés dans `sentiment_analysis_lstm_project/artifacts/`.

### Lancer l'application

```bash
streamlit run sentiment_analysis_lstm_project/app.py
```

L'application utilise les modèles déjà enregistrés dans `sentiment_analysis_lstm_project/artifacts/`. Il n'est donc pas nécessaire de réentraîner les modèles pour tester une critique, à condition que les fichiers `.keras` soient présents.

### Lancer les tests

```bash
python -m pytest
```

Les tests utilisent un petit jeu de données synthétique ; ils ne nécessitent pas le CSV IMDB complet.

## 5. Méthodologie

1. **Nettoyage :** suppression des balises HTML, des lignes sans texte/étiquette, des doublons et des critiques identiques associées à des sentiments contradictoires.
2. **Découpage :** séparation stratifiée train / validation / test (70 % / 15 % / 15 %), avec la graine 42.
3. **Vectorisation :** couche `TextVectorization` limitée à 10 000 termes et 250 tokens par critique. Le vocabulaire est appris sur le train uniquement.
4. **Embedding :** couche `Embedding(mask_zero=True)` afin que le padding ne soit pas interprété comme du contenu.
5. **Réseaux :** `Embedding → couche récurrente → Dropout → Dense → Dropout → Sigmoid`. La couche récurrente varie selon le modèle. Le BiLSTM concatène les sorties avant et arrière : sa représentation de sortie est donc plus large que celle du SimpleRNN et du LSTM.
6. **Optimisation :** Adam, clipping des gradients (`clipnorm=1.0`) et arrêt anticipé sur l'AUC de validation (`val_auc`, à maximiser), avec restauration des meilleurs poids.
7. **Évaluation :** Accuracy, Precision, Recall, F1-score, ROC AUC et matrice de confusion. Les courbes suivent Accuracy, ROC AUC et Loss pour train et validation.
8. **Export :** chaque modèle est sauvegardé avec son vectoriseur dans un fichier `.keras`, puis rechargé pour vérifier la cohérence des prédictions.

## 6. Résultats enregistrés

Les résultats ci-dessous proviennent du fichier `sentiment_analysis_lstm_project/artifacts/results.json` enregistré dans le dépôt avant la dernière correction du critère d'arrêt anticipé. Ils constituent un point de référence historique ; il faut relancer l'entraînement pour mesurer l'effet du nouveau suivi `val_auc`. Le jeu de test de cette exécution contient **7 437 critiques**.

| Modèle | Accuracy | Precision | Recall | F1-score | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Baseline TF-IDF + LogReg | **0,8971** | 0,8864 | 0,9118 | **0,8990** | **0,9639** |
| SimpleRNN | 0,8548 | 0,8464 | 0,8682 | 0,8571 | 0,9255 |
| LSTM | 0,8510 | 0,7997 | 0,9381 | 0,8634 | 0,9384 |
| BiLSTM | 0,8649 | 0,8214 | 0,9338 | 0,8740 | 0,9473 |

### Interprétation

- Parmi les réseaux récurrents, le **BiLSTM** obtient les meilleurs Accuracy, F1-score et ROC AUC sur cette exécution.
- La baseline TF-IDF + régression logistique obtient de meilleurs résultats que les trois réseaux récurrents.
- Le LSTM et le BiLSTM ont un Recall élevé, mais une Precision plus faible : ils prédisent relativement souvent la classe positive.
- Les résultats historiques sont issus d'une seule graine (42). Ils ne suffisent pas à établir une supériorité générale des modèles ; plusieurs exécutions seraient nécessaires pour mesurer leur variabilité.

## 7. Limites et améliorations possibles

- Les modèles sont entraînés sur des critiques en anglais ; ils ne sont pas adaptés aux textes français ou arabes.
- Le sarcasme, les négations complexes et les critiques très courtes peuvent entraîner des erreurs.
- Le seuil de décision est fixé à 0,5 ; une étude sur la validation pourrait aider à choisir un seuil adapté à l'objectif.
- Les performances des réseaux récurrents peuvent être étudiées avec plusieurs graines, une recherche d'hyperparamètres et des embeddings pré-entraînés.
- La baseline TF-IDF doit rester un point de comparaison : un modèle Deep Learning plus complexe n'est pas automatiquement meilleur.

**Projet académique et pédagogique.** Les prédictions sont des estimations automatiques, pas une analyse parfaite de l'opinion d'un spectateur.
