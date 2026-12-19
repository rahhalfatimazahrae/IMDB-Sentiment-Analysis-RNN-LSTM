"""Tests du pipeline : données, vectorisation, modèles, export et prédiction.

Aucun test ne dépend du vrai dataset : un petit CSV synthétique est généré.
"""
import json
import random

import keras
import numpy as np
import pandas as pd
import pytest
import tensorflow as tf

from src import config
from src.data import build_vectorizer, clean_text, load_dataset, split_dataset, vectorize
from src.evaluate import compute_metrics
from src.models import MODEL_BUILDERS, build_inference_model
from src.predict import available_models, count_words, label_from_proba, load_model, predict_proba
from src.train import main as train_main

POSITIVE = ["great", "wonderful", "brilliant", "loved", "excellent", "superb", "moving", "fantastic"]
NEGATIVE = ["awful", "terrible", "boring", "hated", "dreadful", "worst", "dull", "bad"]


def make_dataframe(n=120, seed=0):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        positive = i % 2 == 0
        words = [rng.choice(POSITIVE if positive else NEGATIVE) for _ in range(12)]
        text = " ".join(words) + f" unique{i}<br /><br />The end."
        rows.append((text, "positive" if positive else "negative"))
    rows += [rows[0], rows[1]]                                   # doublons exacts
    rows += [("Same text two labels", "positive"), ("Same text two labels", "negative")]
    return pd.DataFrame(rows, columns=["review", "sentiment"])


@pytest.fixture(scope="module")
def csv_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "imdb.csv"
    make_dataframe().to_csv(path, index=False)
    return path


@pytest.fixture(scope="module")
def dataset(csv_path):
    return load_dataset(csv_path)


# ---------------------------------------------------------------- données
def test_clean_text_removes_html_and_normalizes_spaces():
    assert clean_text("Great<br /><br />movie!  \n Really.") == "Great movie! Really."


def test_load_dataset_cleans_and_deduplicates(dataset):
    df, stats = dataset
    assert len(df) == 120                      # 120 uniques, doublons et conflits écartés
    assert stats["raw_rows"] == 124
    assert stats["conflicting_removed"] == 2
    assert stats["duplicates_removed"] == 2
    assert not df["review"].str.contains("<").any()
    assert not df["review"].duplicated().any()
    assert set(df["label"].unique()) == {0, 1}
    assert stats["class_counts"] == {"negative": 60, "positive": 60}


def test_load_dataset_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="IMDB Dataset.csv"):
        load_dataset(tmp_path / "absent.csv")

    bad_columns = tmp_path / "bad_columns.csv"
    pd.DataFrame({"text": ["a"], "label": ["positive"]}).to_csv(bad_columns, index=False)
    with pytest.raises(ValueError, match="Colonnes manquantes"):
        load_dataset(bad_columns)

    bad_label = tmp_path / "bad_label.csv"
    pd.DataFrame({"review": ["a"], "sentiment": ["neutral"]}).to_csv(bad_label, index=False)
    with pytest.raises(ValueError, match="Étiquettes inattendues"):
        load_dataset(bad_label)


def test_split_is_disjoint_stratified_and_deterministic(dataset):
    df, _ = dataset
    train, val, test = split_dataset(df)
    assert len(train) + len(val) + len(test) == len(df)
    assert not (set(train["review"]) & set(val["review"]))
    assert not (set(train["review"]) & set(test["review"]))
    assert not (set(val["review"]) & set(test["review"]))
    for part in (train, val, test):
        assert abs(part["label"].mean() - 0.5) < 0.1
    train2, _, test2 = split_dataset(df)
    assert train["review"].tolist() == train2["review"].tolist()
    assert test["review"].tolist() == test2["review"].tolist()


# ---------------------------------------------------------- vectorisation
def test_vectorizer_shape_padding_truncation_and_unknown():
    vectorizer = build_vectorizer(["good movie good", "bad movie bad", "good film"])
    out = vectorize(vectorizer, ["good movie", "good " * (config.MAX_LEN + 50), "zzzunknown"])
    assert out.shape == (3, config.MAX_LEN)
    assert out.dtype == np.int32
    assert out[0, 0] != 0 and out[0, 1] != 0 and not out[0, 2:].any()   # padding à droite
    assert (out[1] != 0).all()                                          # tronqué à MAX_LEN
    assert out[2, 0] == 1 and not out[2, 1:].any()                      # 1 = mot inconnu


def test_vectorizer_vocabulary_comes_from_training_data_only():
    vectorizer = build_vectorizer(["good movie", "bad movie"])
    vocabulary = vectorizer.get_vocabulary()
    assert "good" in vocabulary
    assert "held" not in vocabulary          # mot présent uniquement hors entraînement
    assert vectorize(vectorizer, ["held"])[0, 0] == 1


def test_vectorize_empty_input():
    vectorizer = build_vectorizer(["good movie"])
    assert vectorize(vectorizer, []).shape == (0, config.MAX_LEN)


# ---------------------------------------------------------------- modèles
@pytest.fixture(scope="module")
def sample_batch():
    vectorizer = build_vectorizer(["great wonderful movie", "awful boring movie"])
    texts = ["great movie", "awful boring movie today", "wonderful"]
    return vectorizer, texts, vectorize(vectorizer, texts)


@pytest.mark.parametrize("name", sorted(MODEL_BUILDERS))
def test_model_output_is_a_probability(name, sample_batch):
    _, _, x = sample_batch
    out = MODEL_BUILDERS[name]().predict(x, verbose=0)
    assert out.shape == (3, 1)
    assert np.isfinite(out).all() and ((out >= 0) & (out <= 1)).all()


@pytest.mark.parametrize("name", sorted(MODEL_BUILDERS))
def test_padding_does_not_influence_predictions(name, sample_batch):
    """Régression : sans mask_zero, le padding polluait la sortie du RNN."""
    _, _, x = sample_batch
    model = MODEL_BUILDERS[name]()
    before = model.predict(x, verbose=0)
    embedding = model.layers[0]
    weights = embedding.get_weights()[0]
    weights[0] = np.random.default_rng(0).normal(size=weights.shape[1]) * 5.0  # vecteur du padding
    embedding.set_weights([weights])
    after = model.predict(x, verbose=0)
    np.testing.assert_allclose(before, after, atol=1e-6)


def test_all_models_share_head_and_differ_only_by_recurrent_layer():
    heads = {name: [type(layer).__name__ for layer in builder().layers[1:]]
             for name, builder in MODEL_BUILDERS.items()}
    assert heads["simple_rnn"][1:] == heads["lstm"][1:] == heads["bilstm"][1:]
    assert heads["simple_rnn"][0] == "SimpleRNN"
    assert heads["lstm"][0] == "LSTM"
    assert heads["bilstm"][0] == "Bidirectional"


# --------------------------------------------------- export et prédiction
def test_inference_model_roundtrip_matches_core_model(tmp_path, sample_batch):
    vectorizer, texts, x = sample_batch
    core = MODEL_BUILDERS["bilstm"]()
    expected = core.predict(x, verbose=0).ravel()
    path = tmp_path / "bilstm.keras"
    build_inference_model(vectorizer, core).save(path)
    reloaded = keras.models.load_model(path, compile=False)
    got = reloaded.predict(tf.constant(texts), verbose=0).ravel()
    np.testing.assert_allclose(expected, got, atol=1e-5)


def test_predict_proba_handles_html_strings_and_degenerate_input(tmp_path, sample_batch):
    vectorizer, _, _ = sample_batch
    path = tmp_path / "simple_rnn.keras"
    build_inference_model(vectorizer, MODEL_BUILDERS["simple_rnn"]()).save(path)
    model = load_model("simple_rnn", tmp_path)
    assert available_models(tmp_path) == ["simple_rnn"]

    plain = predict_proba(model, "great movie")
    html = predict_proba(model, "great<br /><br />movie")
    np.testing.assert_allclose(plain, html, atol=1e-6)

    many = predict_proba(model, ["great movie", "awful", "wonderful film"])
    assert many.shape == (3,)

    degenerate = predict_proba(model, ["!!! 123", ""])      # séquences entièrement masquées
    assert np.isfinite(degenerate).all()


def test_load_model_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Lancez d'abord"):
        load_model("bilstm", tmp_path)


def test_helpers():
    assert count_words("Great<br />movie, isn't it?") == 4
    assert count_words("123 !!!") == 0
    assert label_from_proba(0.5) == "positive"
    assert label_from_proba(0.4999) == "negative"


# --------------------------------------------------------------- métriques
def test_compute_metrics_known_values():
    y = [0, 0, 1, 1]
    perfect = compute_metrics(y, [0.1, 0.2, 0.8, 0.9])
    assert perfect["accuracy"] == perfect["f1_score"] == perfect["roc_auc"] == 1.0
    assert perfect["confusion_matrix"] == [[2, 0], [0, 2]]

    all_positive = compute_metrics(y, [0.9, 0.9, 0.9, 0.9])
    assert all_positive["accuracy"] == 0.5
    assert all_positive["recall"] == 1.0 and all_positive["precision"] == 0.5
    assert all_positive["confusion_matrix"] == [[0, 2], [0, 2]]


# ------------------------------------------------- pipeline complet (bout en bout)
def test_training_pipeline_end_to_end(csv_path, tmp_path):
    out = tmp_path / "artifacts"
    results = train_main(["--data", str(csv_path), "--models", "simple_rnn", "--epochs", "1",
                          "--output-dir", str(out)])
    assert (out / "simple_rnn.keras").is_file()
    for filename in ("results.json", "model_comparison.png",
                     "simple_rnn_training.png", "simple_rnn_confusion_matrix.png"):
        assert (out / filename).is_file()

    saved = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert saved["split"]["train"] + saved["split"]["validation"] + saved["split"]["test"] == 120
    metrics = saved["models"]["simple_rnn"]
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["epochs_run"] == 1
    assert results["baseline_tfidf_logreg"]["accuracy"] > 0.9    # données synthétiques triviales
