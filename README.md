# Analyse de sentiment IMDB : SimpleRNN, LSTM et BiLSTM

## 1. Présentation
Classification de critiques de films en anglais (**positive** / **negative**) avec trois réseaux récurrents, comparés à une baseline TF-IDF + régression logistique. Une application Streamlit permet de tester les modèles.

Dataset : *IMDB Dataset of 50K Movie Reviews* (CSV, colonnes `review` et `sentiment`).

## 2. Structure
```text
sentiment_analysis_lstm_project/
├── train.py              # point d'entrée de l'entraînement
├── app.py                # application Streamlit
├── requirements.txt
├── pytest.ini
├── data/                 # y placer "IMDB Dataset.csv"
├── src/
│   ├── config.py         # chemins et hyperparamètres
│   ├── data.py           # chargement, nettoyage, découpage, vectorisation
│   ├── models.py         # SimpleRNN, LSTM, BiLSTM
│   ├── evaluate.py       # métriques et graphiques
│   ├── predict.py        # chargement des modèles et prédiction
│   └── train.py          # pipeline complet
├── tests/test_pipeline.py
└── artifacts/            # créé par l'entraînement
    ├── simple_rnn.keras, lstm.keras, bilstm.keras
    ├── results.json, model_comparison.png
    └── <modèle>_training.png, <modèle>_confusion_matrix.png
```

## 3. Installation
Python 3.10 à 3.12 recommandé.
```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```
Placer `IMDB Dataset.csv` dans `data/`.

## 4. Utilisation
```bash
python train.py                                    # SimpleRNN + BiLSTM
python train.py --models simple_rnn lstm bilstm    # les trois modèles
python train.py --sample 2000 --epochs 1           # test rapide
streamlit run app.py                               # application
python -m pytest                                   # tests
```

## 5. Méthodologie
1. Nettoyage : suppression des balises HTML, des doublons (422 sur 50 000) et des critiques à étiquettes contradictoires.
2. Découpage stratifié 70 / 15 / 15 (train / validation / test), graine 42.
3. Vectorisation `TextVectorization` (10 000 mots, 250 tokens), **vocabulaire appris sur le train uniquement**.
4. `Embedding(mask_zero=True)` : le padding est ignoré par la couche récurrente. Sans cela, un SimpleRNN lit des dizaines de zéros avant de prédire.
5. Les trois modèles partagent la même architecture, seule la couche récurrente change : `Embedding(64) → RNN(64) → Dropout → Dense(32) → Dropout → Dense(1)`.
6. Adam (clipnorm 1.0), arrêt anticipé sur `val_loss` (patience 2), meilleur modèle restauré.
7. Export de bout en bout (texte brut → probabilité) avec contrôle automatique que le modèle rechargé reproduit les prédictions.

## 5 bis. Résultats mesurés
Jeu de test : 7 437 critiques jamais vues. Mesures obtenues avec Python 3.12, TensorFlow 2.22, Keras 3.16, CPU, une seule graine. Elles peuvent varier selon votre environnement ; vos propres valeurs sont écrites dans `artifacts/results.json`.

| Modèle | Accuracy | Precision | Recall | F1 | AUC | Epoch retenue |
|---|---|---|---|---|---|---|
| Baseline TF-IDF + LogReg | 0,897 | 0,886 | 0,912 | 0,899 | 0,964 | - |
| SimpleRNN | 0,855 | 0,846 | 0,868 | 0,857 | 0,926 | 3 |
| LSTM | 0,851 | 0,800 | 0,938 | 0,863 | 0,938 | 1 |
| BiLSTM | 0,865 | 0,821 | 0,934 | 0,874 | 0,947 | 1 |

Lecture prudente (bootstrap apparié, 2 000 rééchantillonnages) :
- Le BiLSTM est significativement meilleur que le SimpleRNN (accuracy +1,0 pt, IC95 % [+0,3 ; +1,8]) et que le LSTM.
- LSTM contre SimpleRNN : écart d'accuracy non significatif ; l'AUC du LSTM est significativement supérieur.
- Les RNN restent sous la baseline TF-IDF.
- Le LSTM et le BiLSTM sont biaisés vers la classe positive (recall > precision) : l'arrêt sur `val_loss` restaure l'epoch 1.
- Ablation : sans masquage, le SimpleRNN tombe à 50,1 % d'accuracy (AUC 0,507, hasard). Le BiLSTM sans masquage a obtenu 87,3 % (AUC 0,938) : pour lui, l'intérêt du masquage n'est pas démontré (une seule exécution).

## 6. Pistes d'amélioration
- Arrêt anticipé sur `val_accuracy` ou `val_auc` pour corriger le biais des LSTM.
- Plusieurs graines pour estimer la variabilité.
- Embeddings pré-entraînés, séquences plus longues.

## 7. Limites
Modèles entraînés sur des critiques de films en anglais ; sarcasme, négations complexes et avis très courts sont mal gérés. Projet pédagogique, pas un système de décision validé.
