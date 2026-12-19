"""Chargement des modèles exportés et prédiction sur du texte brut."""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import re
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from src import config
from src.data import clean_text
from src.models import MODEL_BUILDERS  # noqa: F401  (enregistre le filtre d'avertissement)

_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def count_words(text) -> int:
    """Nombre de mots alphabétiques d'un texte (après nettoyage HTML)."""
    return len(_WORD.findall(clean_text(text)))


def available_models(artifacts_dir=config.ARTIFACTS_DIR):
    """Noms des modèles dont le fichier .keras existe dans le dossier artifacts."""
    artifacts_dir = Path(artifacts_dir)
    return [name for name in config.MODEL_LABELS if (artifacts_dir / f"{name}.keras").is_file()]


def load_model(name, artifacts_dir=config.ARTIFACTS_DIR):
    path = Path(artifacts_dir) / f"{name}.keras"
    if not path.is_file():
        raise FileNotFoundError(f"Modèle introuvable : {path}. Lancez d'abord l'entraînement.")
    # compile=False : l'optimiseur est inutile pour la seule inférence.
    return keras.models.load_model(path, compile=False)


def predict_proba(model, texts):
    """Probabilité de sentiment positif pour un texte ou une liste de textes."""
    if isinstance(texts, str):
        texts = [texts]
    cleaned = [clean_text(t) for t in texts]
    return np.asarray(model.predict(tf.constant(cleaned), verbose=0)).ravel()


def label_from_proba(probability, threshold=config.THRESHOLD):
    return "positive" if probability >= threshold else "negative"
