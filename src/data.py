"""Chargement, nettoyage, découpage et vectorisation des critiques IMDB."""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import re
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

from src import config

REQUIRED_COLUMNS = {"review", "sentiment"}
_HTML_TAG = re.compile(r"<[^>]+>")
_SPACES = re.compile(r"\s+")


def clean_text(text) -> str:
    """Supprime les balises HTML (ex. <br />) et normalise les espaces.

    La mise en minuscules et la suppression de la ponctuation sont faites
    ensuite par la couche TextVectorization. Cette fonction est partagée par
    l'entraînement et l'application afin d'éviter tout décalage.
    """
    text = _HTML_TAG.sub(" ", str(text))
    return _SPACES.sub(" ", text).strip()


def load_dataset(path=config.DATA_PATH):
    """Charge le CSV IMDB, le valide et le nettoie.

    Retourne (DataFrame avec colonnes review/sentiment/label, dict de statistiques).
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset introuvable : {path}\n"
            "Placez le fichier 'IMDB Dataset.csv' (IMDB Dataset of 50K Movie "
            "Reviews) dans le dossier data/."
        )

    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes dans le CSV : {sorted(missing)}")

    raw_rows = len(df)
    df = df.dropna(subset=list(REQUIRED_COLUMNS)).copy()
    df["sentiment"] = df["sentiment"].astype(str).str.strip().str.lower()

    unknown = set(df["sentiment"].unique()) - set(config.LABEL_TO_ID)
    if unknown:
        raise ValueError(f"Étiquettes inattendues : {sorted(unknown)}")

    df["review"] = df["review"].map(clean_text)
    df = df[df["review"].str.len() > 0]

    # Les critiques identiques sont dédupliquées pour éviter qu'une même
    # critique se retrouve à la fois en entraînement et en test (fuite de
    # données). Celles qui portent des étiquettes contradictoires sont écartées.
    conflicting = df.groupby("review")["sentiment"].transform("nunique") > 1
    df = df[~conflicting]
    before_dedup = len(df)
    df = df.drop_duplicates(subset="review").reset_index(drop=True)

    df["label"] = df["sentiment"].map(config.LABEL_TO_ID).astype("int32")

    stats = {
        "raw_rows": int(raw_rows),
        "duplicates_removed": int(before_dedup - len(df)),
        "conflicting_removed": int(conflicting.sum()),
        "final_rows": int(len(df)),
        "class_counts": {k: int((df["sentiment"] == k).sum()) for k in config.LABEL_TO_ID},
    }
    return df, stats


def split_dataset(df, seed=config.SEED):
    """Découpe stratifiée en train / validation / test (70 / 15 / 15 par défaut)."""
    train_val, test = train_test_split(
        df, test_size=config.TEST_SIZE, stratify=df["label"], random_state=seed
    )
    val_relative = config.VAL_SIZE / (1.0 - config.TEST_SIZE)
    train, val = train_test_split(
        train_val, test_size=val_relative, stratify=train_val["label"], random_state=seed
    )
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def build_vectorizer(train_texts):
    """Crée et adapte la couche TextVectorization sur le jeu d'entraînement SEUL.

    Adapter le vocabulaire sur validation/test constituerait une fuite de données.
    Sortie : entiers, padding (0) à droite, troncature de la fin, 1 = mot inconnu.
    """
    vectorizer = keras.layers.TextVectorization(
        max_tokens=config.VOCAB_SIZE,
        standardize="lower_and_strip_punctuation",
        split="whitespace",
        output_mode="int",
        output_sequence_length=config.MAX_LEN,
        name="text_vectorization",
    )
    dataset = tf.data.Dataset.from_tensor_slices(list(train_texts)).batch(1024)
    vectorizer.adapt(dataset)
    return vectorizer


def vectorize(vectorizer, texts, batch_size=2048):
    """Transforme une liste de textes en matrice d'entiers (n, MAX_LEN)."""
    texts = list(texts)
    chunks = []
    for start in range(0, len(texts), batch_size):
        batch = vectorizer(tf.constant(texts[start:start + batch_size]))
        chunks.append(np.asarray(batch, dtype=np.int32))
    if not chunks:
        return np.empty((0, config.MAX_LEN), dtype=np.int32)
    return np.concatenate(chunks, axis=0)
