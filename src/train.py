"""Entraînement, évaluation et export des modèles SimpleRNN / LSTM / BiLSTM.

Usage (depuis la racine du projet) :
    python train.py
    python train.py --models simple_rnn lstm bilstm
    python train.py --sample 2000 --epochs 1
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import argparse
import json
import platform
import time
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import sklearn
import tensorflow as tf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

from src import config
from src.data import build_vectorizer, load_dataset, split_dataset, vectorize
from src.evaluate import compute_metrics, plot_comparison, plot_confusion_matrix, plot_training_curves
from src.models import MODEL_BUILDERS, build_inference_model


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=list(config.DEFAULT_MODELS),
                        choices=sorted(MODEL_BUILDERS), help="Modèles à entraîner.")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS, help="Nombre maximal d'epochs.")
    parser.add_argument("--sample", type=int, default=None,
                        help="Sous-échantillon équilibré de N critiques (tests rapides).")
    parser.add_argument("--data", type=Path, default=config.DATA_PATH, help="Chemin du CSV IMDB.")
    parser.add_argument("--output-dir", type=Path, default=config.ARTIFACTS_DIR, help="Dossier de sortie.")
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("--epochs doit être supérieur ou égal à 1.")
    if args.sample is not None and args.sample < 4:
        parser.error("--sample doit être supérieur ou égal à 4.")
    return args


def balanced_sample(df, sample_size, seed=config.SEED):
    """Tire exactement N lignes, réparties au mieux entre les deux classes."""
    if sample_size < 2:
        raise ValueError("La taille de l'échantillon doit être au moins égale à 2.")
    counts = {0: sample_size // 2, 1: sample_size - sample_size // 2}
    available = df["label"].value_counts()
    if any(int(available.get(label, 0)) < count for label, count in counts.items()):
        raise ValueError(
            f"Impossible de créer un échantillon équilibré de {sample_size} lignes : "
            "une classe ne contient pas assez d'exemples."
        )
    parts = [
        df.loc[df["label"] == label].sample(n=count, random_state=seed)
        for label, count in counts.items()
    ]
    return (
        pd.concat(parts)
        .sample(frac=1, random_state=seed)
        .reset_index(drop=True)
    )


def run_baseline(train_df, test_df):
    """Baseline TF-IDF + régression logistique, ajustée sur train uniquement."""
    tfidf = TfidfVectorizer(
        max_features=config.VOCAB_SIZE,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )
    x_train = tfidf.fit_transform(train_df["review"])
    clf = LogisticRegression(max_iter=1000, random_state=config.SEED)
    clf.fit(x_train, train_df["label"])
    probabilities = clf.predict_proba(tfidf.transform(test_df["review"]))[:, 1]
    return compute_metrics(test_df["label"], probabilities)


def train_one(name, data, vectorizer, output_dir, epochs):
    label = config.MODEL_LABELS[name]
    print(f"\n{'=' * 60}\nEntraînement : {label}\n{'=' * 60}")
    keras.utils.set_random_seed(config.SEED)
    model = MODEL_BUILDERS[name]()
    model.summary()

    # L'AUC de validation est moins dépendante du seuil 0,5 que l'accuracy.
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_auc",
        mode="max",
        patience=config.PATIENCE,
        restore_best_weights=True,
    )
    start = time.time()
    fit = model.fit(
        data["x_train"], data["y_train"],
        validation_data=(data["x_val"], data["y_val"]),
        epochs=epochs,
        batch_size=config.BATCH_SIZE,
        callbacks=[early_stop],
        verbose=2,
    )
    seconds = time.time() - start
    history = {k: [float(v) for v in vals] for k, vals in fit.history.items()}

    probabilities = np.asarray(
        model.predict(data["x_test"], batch_size=512, verbose=0)
    ).ravel()
    metrics = compute_metrics(data["y_test"], probabilities)
    predictions = (probabilities >= config.THRESHOLD).astype(int)
    print(f"\nMétriques de test - {label}")
    print(classification_report(
        data["y_test"], predictions,
        target_names=["Negative", "Positive"],
        zero_division=0,
    ))

    best_epoch = int(np.argmax(history["val_auc"])) + 1
    metrics.update({
        "epochs_run": len(history["loss"]),
        "best_epoch": best_epoch,
        "early_stopping_monitor": "val_auc",
        "train_seconds": round(seconds, 1),
        "parameters": int(model.count_params()),
        "train_accuracy_best_epoch": history["accuracy"][best_epoch - 1],
        "val_accuracy_best_epoch": history["val_accuracy"][best_epoch - 1],
        "train_auc_best_epoch": history["auc"][best_epoch - 1],
        "val_auc_best_epoch": history["val_auc"][best_epoch - 1],
        "history": history,
    })

    # Le vectoriseur est embarqué : texte brut -> probabilité.
    inference = build_inference_model(vectorizer, model)
    path = output_dir / f"{name}.keras"
    inference.save(path)

    # Vérification après rechargement du modèle exporté.
    reloaded = keras.models.load_model(path, compile=False)
    check_texts = data["texts_test"][:64]
    expected = np.asarray(model.predict(data["x_test"][:64], verbose=0)).ravel()
    got = np.asarray(reloaded.predict(tf.constant(check_texts), verbose=0)).ravel()
    max_diff = float(np.max(np.abs(expected - got))) if len(expected) else 0.0
    if not np.allclose(expected, got, atol=1e-4):
        raise RuntimeError(f"Le modèle exporté {name} ne reproduit pas les prédictions du modèle entraîné.")
    print(f"Export vérifié : {path.name} (écart max {max_diff:.2e})")

    plot_training_curves(history, label, output_dir / f"{name}_training.png")
    plot_confusion_matrix(metrics["confusion_matrix"], label, output_dir / f"{name}_confusion_matrix.png")
    return metrics


def main(argv=None):
    args = parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    keras.utils.set_random_seed(config.SEED)

    print("Chargement du dataset...")
    df, stats = load_dataset(args.data)
    print(
        f"{stats['raw_rows']} lignes -> {stats['final_rows']} après nettoyage "
        f"({stats['duplicates_removed']} doublons écartés, "
        f"{stats['conflicting_removed']} lignes conflictuelles écartées)."
    )
    if args.sample is not None:
        df = balanced_sample(df, args.sample)
        print(f"Sous-échantillon équilibré : {len(df)} critiques.")

    train_df, val_df, test_df = split_dataset(df)
    print(f"Train: {len(train_df)} | Validation: {len(val_df)} | Test: {len(test_df)}")

    vectorizer = build_vectorizer(train_df["review"])
    data = {
        "x_train": vectorize(vectorizer, train_df["review"]),
        "y_train": train_df["label"].to_numpy(),
        "x_val": vectorize(vectorizer, val_df["review"]),
        "y_val": val_df["label"].to_numpy(),
        "x_test": vectorize(vectorizer, test_df["review"]),
        "y_test": test_df["label"].to_numpy(),
        "texts_test": test_df["review"].tolist(),
    }

    print("\nBaseline TF-IDF + régression logistique...")
    baseline = run_baseline(train_df, test_df)
    print(f"Baseline - accuracy: {baseline['accuracy']:.4f}, F1: {baseline['f1_score']:.4f}")

    models_results = {
        name: train_one(name, data, vectorizer, output_dir, args.epochs)
        for name in args.models
    }
    results = {
        "dataset": "IMDB Dataset of 50K Movie Reviews",
        "dataset_stats": stats,
        "split": {"train": len(train_df), "validation": len(val_df), "test": len(test_df)},
        "config": {
            "vocab_size": config.VOCAB_SIZE,
            "max_len": config.MAX_LEN,
            "embedding_dim": config.EMBEDDING_DIM,
            "rnn_units": config.RNN_UNITS,
            "batch_size": config.BATCH_SIZE,
            "max_epochs": args.epochs,
            "seed": config.SEED,
            "sample": args.sample,
            "threshold": config.THRESHOLD,
            "early_stopping_monitor": "val_auc",
        },
        "environment": {
            "python": platform.python_version(),
            "tensorflow": tf.__version__,
            "keras": keras.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "baseline_tfidf_logreg": baseline,
        "models": models_results,
    }
    with open(output_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    comparison = {"Baseline TF-IDF": baseline}
    comparison.update({config.MODEL_LABELS[n]: m for n, m in models_results.items()})
    plot_comparison(comparison, output_dir / "model_comparison.png")

    print("\n" + "=" * 60 + "\nRésumé (jeu de test)\n" + "=" * 60)
    print(f"{'Modèle':<18}{'Acc':>8}{'Prec':>8}{'Rec':>8}{'F1':>8}{'AUC':>8}")
    for name, metrics in comparison.items():
        print(
            f"{name:<18}{metrics['accuracy']:>8.4f}{metrics['precision']:>8.4f}"
            f"{metrics['recall']:>8.4f}{metrics['f1_score']:>8.4f}{metrics['roc_auc']:>8.4f}"
        )
    print(f"\nRésultats et modèles enregistrés dans : {output_dir}/")
    return results


if __name__ == "__main__":
    main()
