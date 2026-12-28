"""Application Streamlit : analyse de sentiment de critiques de films (EN)."""
import os
import sys
from pathlib import Path

# Ajouter la racine du dépôt au chemin Python pour retrouver le package src.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import json

import pandas as pd
import streamlit as st

from src import config
from src.data import clean_text
from src.predict import available_models, count_words, label_from_proba, load_model, predict_proba

st.set_page_config(page_title="Sentiment Analysis", page_icon="💬", layout="centered")


@st.cache_resource(show_spinner="Chargement du modèle...")
def get_model(name):
    """Charge un modèle exporté (le vocabulaire est inclus dans le fichier)."""
    return load_model(name)


@st.cache_data
def get_results():
    path = config.ARTIFACTS_DIR / "results.json"
    if not path.is_file():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def results_table(results):
    rows = {"Baseline TF-IDF + LogReg": results.get("baseline_tfidf_logreg")}
    for name, metrics in results.get("models", {}).items():
        rows[config.MODEL_LABELS.get(name, name)] = metrics
    columns = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
               "f1_score": "F1-score", "roc_auc": "ROC AUC"}
    table = {label: {columns[k]: m[k] for k in columns} for label, m in rows.items() if m}
    return pd.DataFrame(table).T.round(4)


st.title("💬 Analyse de sentiment")
st.write(
    "Classez une critique de film en **positive** ou **négative** avec un réseau "
    "récurrent (SimpleRNN, LSTM ou BiLSTM) entraîné sur le dataset IMDB."
)

models = available_models()
if not models:
    st.error(
        "Aucun modèle trouvé. Vérifiez que les fichiers .keras sont présents dans "
        "`sentiment_analysis_lstm_project/artifacts/`."
    )
    st.stop()

default_index = models.index(config.DEFAULT_APP_MODEL) if config.DEFAULT_APP_MODEL in models else 0
model_name = st.selectbox("Modèle", models, index=default_index, format_func=config.MODEL_LABELS.get)

review = st.text_area(
    "Écrivez un avis en anglais :",
    placeholder="Example: This movie was wonderful. The story was engaging...",
    height=160,
)

if st.button("Analyser l'avis", type="primary"):
    n_words = count_words(review)
    if n_words == 0:
        st.warning("Veuillez saisir un avis en anglais (au moins un mot) avant de lancer l'analyse.")
    else:
        probability = float(predict_proba(get_model(model_name), review)[0])
        if label_from_proba(probability) == "positive":
            st.success("Sentiment détecté : POSITIVE 😊")
        else:
            st.error("Sentiment détecté : NEGATIVE 😞")

        st.metric("Probabilité du sentiment positif", f"{probability * 100:.2f}%")
        st.progress(min(max(probability, 0.0), 1.0))

        if n_words < 5:
            st.info("Avis très court : la prédiction est peu fiable.")
        token_count = len(clean_text(review).split())
        if token_count > config.MAX_LEN:
            st.info(
                f"Votre avis contient environ {token_count} tokens séparés par des espaces. "
                f"Le modèle en conserve au maximum {config.MAX_LEN} ; la fin peut être ignorée."
            )

results = get_results()
if results:
    with st.expander("Performances des modèles sur le jeu de test"):
        st.dataframe(results_table(results))
        st.caption(
            f"Dataset : {results['dataset']} - {results['split']['test']} critiques de test, "
            "jamais vues pendant l'entraînement."
        )

st.caption(
    "Projet pédagogique de NLP et Deep Learning. Les modèles ont été entraînés sur des "
    "critiques de films en anglais ; ils comprennent mal le sarcasme et les avis très courts."
)
