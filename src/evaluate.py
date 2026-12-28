"""Métriques et graphiques d'évaluation."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src import config

METRIC_NAMES = ("accuracy", "precision", "recall", "f1_score", "roc_auc")


def compute_metrics(y_true, probabilities, threshold=config.THRESHOLD):
    """Calcule les métriques de classification à partir des probabilités."""
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities).ravel()
    if y_true.ndim != 1 or probabilities.ndim != 1 or len(y_true) != len(probabilities):
        raise ValueError("y_true et probabilities doivent être des vecteurs de même longueur.")
    if len(y_true) == 0:
        raise ValueError("Impossible de calculer les métriques sur un jeu vide.")
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Les probabilités doivent être finies et comprises entre 0 et 1.")
    predictions = (probabilities >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "confusion_matrix": confusion_matrix(y_true, predictions, labels=[0, 1]).tolist(),
    }


def plot_training_curves(history, title, path):
    """Trace accuracy, AUC et loss sur train et validation."""
    panels = [
        ("accuracy", "Accuracy"),
        ("auc", "ROC AUC"),
        ("loss", "Loss"),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(15, 4))
    epochs = np.arange(1, len(history["loss"]) + 1)
    for ax, (key, label) in zip(axes, panels):
        if key not in history or f"val_{key}" not in history:
            continue
        ax.plot(epochs, history[key], marker="o", label="Train")
        ax.plot(epochs, history[f"val_{key}"], marker="o", label="Validation")
        ax.set_title(f"{title} - {label}")
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm, title, path):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(
        confusion_matrix=np.asarray(cm), display_labels=["Negative", "Positive"]
    ).plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title(f"{title} - Confusion Matrix (test)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_comparison(metrics_by_model, path):
    """Diagramme en barres groupées : une série par modèle."""
    names = list(metrics_by_model)
    x = np.arange(len(METRIC_NAMES))
    width = 0.8 / max(len(names), 1)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, name in enumerate(names):
        values = [metrics_by_model[name][metric] for metric in METRIC_NAMES]
        bars = ax.bar(x + i * width, values, width, label=name)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.004,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax.set_xticks(x + width * (len(names) - 1) / 2)
    ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1-score", "ROC AUC"])
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Comparaison des modèles sur le jeu de test")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=max(1, len(names)), frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
