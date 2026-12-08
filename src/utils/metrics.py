"""Classification metrics, plots and the majority-class baseline.

All functions take plain NumPy/Pandas inputs and do not import TensorFlow, so
they can be reused in unit tests and evaluation scripts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from config import config


def compute_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    labels: Sequence[int] = range(config.NUM_CLASSES),
    label_names: Sequence[str] = config.LABEL_ORDER,
) -> Dict[str, object]:
    """Return accuracy, macro-F1, per-class precision/recall and confusion matrix."""

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(labels),
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(labels))
    per_class = {
        label_names[i]: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i in range(len(label_names))
    }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=list(labels), average="weighted", zero_division=0)
        ),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "support": int(len(y_true)),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=list(labels),
            target_names=list(label_names),
            zero_division=0,
            digits=4,
        ),
    }


def top_k_accuracy(y_true: np.ndarray, scores: np.ndarray, k: int = 3) -> float:
    """Fraction of samples whose true label is within the top-k scores."""

    y_true = np.asarray(y_true)
    top_k = np.argsort(scores, axis=1)[:, -k:]
    hits = [y_true[i] in top_k[i] for i in range(len(y_true))]
    return float(np.mean(hits)) if hits else 0.0


def majority_class_baseline(train_labels: Sequence[int]) -> int:
    """Return the most frequent training label index."""

    values, counts = np.unique(np.asarray(train_labels), return_counts=True)
    if len(values) == 0:
        raise ValueError("Cannot compute a baseline from an empty training set")
    return int(values[int(np.argmax(counts))])


def evaluate_baseline(
    y_true_train: Sequence[int], y_true_eval: Sequence[int]
) -> Dict[str, object]:
    """Evaluate a majority-class predictor on an evaluation partition."""

    majority = majority_class_baseline(y_true_train)
    predictions = [majority] * len(y_true_eval)
    metrics = compute_metrics(y_true_eval, predictions)
    metrics["majority_class_index"] = majority
    metrics["majority_class"] = config.LABEL_ORDER[majority]
    return metrics


def save_json(payload: Dict[str, object], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        handle.write("\n")


def plot_confusion_matrix(
    cm: Sequence[Sequence[int]],
    path: Path,
    title: str = "Confusion matrix",
    labels: Sequence[str] = config.LABEL_ORDER,
) -> Optional[Path]:
    """Save a labelled confusion-matrix heat-map. Requires matplotlib."""

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:  # pragma: no cover - plotting is optional
        return None

    matrix = np.asarray(cm)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=True,
        xticklabels=list(labels),
        yticklabels=list(labels),
        ax=ax,
    )
    ax.set_xlabel("Predicted category")
    ax.set_ylabel("True category")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_training_history(history_csv: Path, plots_dir: Path) -> List[Path]:
    """Create accuracy/loss/F1 curves from a Keras CSV history log."""

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover
        return []

    history_csv = Path(history_csv)
    if not history_csv.exists():
        return []
    frame = pd.read_csv(history_csv)
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    metric_pairs = [
        ("accuracy", "val_accuracy", "Accuracy", "accuracy_curve.png"),
        ("loss", "val_loss", "Loss", "loss_curve.png"),
        ("macro_f1", "val_macro_f1", "Macro-F1", "macro_f1_curve.png"),
    ]
    for train_key, val_key, label, filename in metric_pairs:
        if train_key not in frame or val_key not in frame:
            continue
        fig, ax = plt.subplots(figsize=(7.0, 4.4))
        ax.plot(frame["epoch"], frame[train_key], marker="o", label=f"Training {label.lower()}")
        ax.plot(frame["epoch"], frame[val_key], marker="s", label=f"Validation {label.lower()}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.set_title(f"Training vs validation {label.lower()}")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        target = plots_dir / filename
        fig.savefig(target, dpi=160)
        plt.close(fig)
        written.append(target)
    return written
