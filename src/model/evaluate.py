"""Evaluation: majority baseline, MobileNetV2 metrics, uncertainty threshold.

Important discipline
--------------------
* τ is selected on **validation only**.
* The test partition is evaluated once after the model is frozen.  A marker
  file records that evaluation; re-running requires ``--force`` and is
  labelled as a re-run in the report.
* No plot or metric is ever fabricated: if the model or data is missing the
  script fails with an actionable message.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from config import config
from src.data.preprocessing import build_dataset
from src.data.splitting import load_manifest
from src.model.uncertainty import (
    save_threshold,
    select_threshold,
    validation_uncertainty_summary,
)
from src.utils.logging_config import get_logger
from src.utils.metrics import (
    compute_metrics,
    evaluate_baseline,
    plot_confusion_matrix,
    plot_training_history,
    save_json,
    top_k_accuracy,
)

LOGGER = get_logger("dermacheck.evaluate")

TEST_MARKER = config.RESULTS_DIR / "test_evaluation_record.json"


def _attach_paths(frame: pd.DataFrame) -> pd.DataFrame:
    work = frame.copy()
    work["image_path"] = [
        str(config.IMAGES_DIR / f"{image_id}.jpg") for image_id in work["image_id"]
    ]
    missing = int((~work["image_path"].map(lambda p: Path(p).is_file())).sum())
    if missing:
        raise FileNotFoundError(
            f"{missing} image files referenced by the manifest are missing. "
            "Download and extract HAM10000 first."
        )
    return work


def _load_frozen_model(model_path: Path):
    from tensorflow.keras.models import load_model

    from src.model.keras_metrics import MacroF1

    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}. Train it first with "
            "`python scripts/train_model.py`."
        )
    return load_model(
        str(model_path), compile=False, custom_objects={"MacroF1": MacroF1}
    )


def _predict(model, frame: pd.DataFrame, batch_size: int) -> np.ndarray:
    dataset = build_dataset(frame, training=False, batch_size=batch_size)
    probabilities = model.predict(dataset, verbose=2)
    if len(probabilities) != len(frame):
        raise RuntimeError("Prediction count does not match the partition size")
    return np.asarray(probabilities, dtype=float)


def _per_class_frame(metrics: Dict[str, object]) -> pd.DataFrame:
    rows = []
    for label, values in metrics["per_class"].items():  # type: ignore[union-attr]
        rows.append({"label": label, **values})
    return pd.DataFrame(rows)


def _history_gap(history_files: Sequence[str]) -> Optional[Dict[str, float]]:
    frames = []
    for path in history_files:
        path_obj = Path(path)
        if path_obj.exists():
            frames.append(pd.read_csv(path_obj))
    if not frames:
        return None
    frame = pd.concat(frames, ignore_index=True)
    gap: Dict[str, float] = {}
    if "accuracy" in frame and "val_accuracy" in frame:
        gap["final_train_accuracy"] = float(frame["accuracy"].iloc[-1])
        gap["final_val_accuracy"] = float(frame["val_accuracy"].iloc[-1])
        gap["accuracy_gap"] = gap["final_train_accuracy"] - gap["final_val_accuracy"]
    if "loss" in frame and "val_loss" in frame:
        gap["final_train_loss"] = float(frame["loss"].iloc[-1])
        gap["final_val_loss"] = float(frame["val_loss"].iloc[-1])
        gap["loss_gap"] = gap["final_val_loss"] - gap["final_train_loss"]
    if "macro_f1" in frame and "val_macro_f1" in frame:
        gap["final_train_macro_f1"] = float(frame["macro_f1"].iloc[-1])
        gap["final_val_macro_f1"] = float(frame["val_macro_f1"].iloc[-1])
    return gap or None


def evaluate(
    model_path: Path = config.DEFAULT_MODEL_PATH,
    manifest_path: Path = config.SPLIT_MANIFEST_PATH,
    *,
    partitions: Sequence[str] = ("val",),
    batch_size: int = config.TRAIN_CONFIG.batch_size,
    final_test: bool = False,
    force_test_rerun: bool = False,
    tag: str = "",
    smoke_test: bool = False,
) -> Dict[str, object]:
    """Evaluate the frozen model on the requested partitions."""

    if "test" in partitions:
        if not final_test:
            raise SystemExit(
                "The test partition can only be evaluated once the model is "
                "frozen. Re-run with --final to record the single final test "
                "evaluation."
            )
        if TEST_MARKER.exists() and not force_test_rerun:
            raise SystemExit(
                "A final test evaluation is already recorded in "
                f"{TEST_MARKER}. Do not tune on the test set. Use --force only "
                "if the previous run was technically invalid, and record why."
            )

    frame = _attach_paths(load_manifest(manifest_path))
    model = _load_frozen_model(model_path)
    val_frame = frame.loc[frame["split"] == "val"].reset_index(drop=True)
    train_labels = frame.loc[frame["split"] == "train", "label_index"].tolist()
    if not train_labels:
        raise ValueError("Training partition is empty")

    predictions: Dict[str, np.ndarray] = {}
    for partition in partitions:
        subset = frame.loc[frame["split"] == partition].reset_index(drop=True)
        if subset.empty:
            raise ValueError(f"Partition '{partition}' is empty")
        LOGGER.info("Predicting %d %s images", len(subset), partition)
        predictions[partition] = _predict(model, subset, batch_size)

    # --- threshold selection uses validation only -------------------------
    val_probabilities = predictions.get("val")
    if val_probabilities is None:
        val_probabilities = _predict(model, val_frame, batch_size)
        predictions["val"] = val_probabilities
    val_true = val_frame["label_index"].to_numpy()
    val_top = val_probabilities.max(axis=1)
    val_correct = val_probabilities.argmax(axis=1) == val_true
    threshold = select_threshold(val_top, val_correct)
    if not smoke_test:
        save_threshold(threshold)

    results: Dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "smoke_test": bool(smoke_test),
        "model_path": str(model_path),
        "manifest": str(manifest_path),
        "threshold": threshold,
        "partitions": {},
        "label_order": list(config.LABEL_ORDER),
    }
    if smoke_test:
        results["warning"] = (
            "Smoke-test evaluation: not a valid model-performance claim."
        )

    for partition, probabilities in predictions.items():
        subset = frame.loc[frame["split"] == partition].reset_index(drop=True)
        y_true = subset["label_index"].to_numpy()
        y_pred = probabilities.argmax(axis=1)
        metrics = compute_metrics(y_true, y_pred)
        metrics["top3_accuracy"] = top_k_accuracy(y_true, probabilities, k=3)
        metrics["uncertainty"] = validation_uncertainty_summary(
            probabilities, y_true, float(threshold["tau"])
        )
        metrics["mean_top_score"] = float(probabilities.max(axis=1).mean())
        metrics["baseline"] = evaluate_baseline(train_labels, y_true)
        results["partitions"][partition] = metrics  # type: ignore[index]

        suffix = f"_{tag}" if tag else ""
        plot_confusion_matrix(
            metrics["confusion_matrix"],
            config.PLOTS_DIR / f"confusion_matrix_{partition}{suffix}.png",
            title=f"DermaCheck AI — {partition} partition",
        )
        _per_class_frame(metrics).to_csv(
            config.RESULTS_DIR / f"per_class_{partition}{suffix}.csv", index=False
        )
        (config.RESULTS_DIR / f"classification_report_{partition}{suffix}.txt").write_text(
            str(metrics["classification_report"]), encoding="utf-8"
        )

        # Error analysis: identifiers and scores only, no image copies.
        errors = subset.loc[y_pred != y_true].copy()
        errors["predicted_label"] = [config.LABEL_ORDER[i] for i in y_pred[y_pred != y_true]]
        errors["true_label"] = errors["label"]
        errors["model_score"] = probabilities.max(axis=1)[y_pred != y_true]
        errors["tau"] = float(threshold["tau"])
        errors["uncertain"] = errors["model_score"] < float(threshold["tau"])
        columns = [
            "image_id",
            "lesion_id",
            "true_label",
            "predicted_label",
            "model_score",
            "tau",
            "uncertain",
        ]
        errors[columns].sort_values("model_score").to_csv(
            config.RESULTS_DIR / f"errors_{partition}{suffix}.csv", index=False
        )
        metrics["error_analysis"] = {
            "n_errors": int(len(errors)),
            "error_file": f"errors_{partition}{suffix}.csv" if len(errors) else None,
            "n_errors_below_tau": int(errors["uncertain"].sum()) if len(errors) else 0,
        }

    # Overfitting analysis uses training history when available.
    history_files: List[str] = []
    config_path = (
        config.RESULTS_DIR / "smoke_test_config.json"
        if smoke_test
        else config.MODEL_CONFIG_PATH
    )
    if config_path.exists():
        try:
            run_record = json.loads(config_path.read_text(encoding="utf-8"))
            history_files = list(run_record.get("history_files", []))
        except json.JSONDecodeError:
            pass
    results["training_history_gap"] = _history_gap(history_files)
    for path in history_files:
        plot_training_history(Path(path), config.PLOTS_DIR)

    # Baseline vs model comparison table.
    comparison = []
    for partition, metrics in results["partitions"].items():  # type: ignore[union-attr]
        comparison.append(
            {
                "partition": partition,
                "baseline_accuracy": metrics["baseline"]["accuracy"],
                "baseline_macro_f1": metrics["baseline"]["macro_f1"],
                "model_accuracy": metrics["accuracy"],
                "model_macro_f1": metrics["macro_f1"],
                "model_mel_recall": metrics["per_class"]["MEL"]["recall"],
                "macro_f1_improvement": metrics["macro_f1"]
                - metrics["baseline"]["macro_f1"],
            }
        )
    results["baseline_vs_model"] = comparison
    comparison_frame = pd.DataFrame(comparison)

    suffix = f"_{tag}" if tag else ""
    save_json(results, config.RESULTS_DIR / f"evaluation{suffix}.json")
    comparison_frame.to_csv(
        config.RESULTS_DIR / f"baseline_vs_model{suffix}.csv", index=False
    )

    if "test" in partitions:
        marker = {
            "evaluated_at_utc": results["generated_at_utc"],
            "model_path": str(model_path),
            "manifest": str(manifest_path),
            "tau": threshold["tau"],
            "force_rerun": bool(force_test_rerun),
            "test_macro_f1": results["partitions"]["test"]["macro_f1"],  # type: ignore[index]
            "test_mel_recall": results["partitions"]["test"]["per_class"]["MEL"]["recall"],  # type: ignore[index]
        }
        save_json(marker, TEST_MARKER)
        LOGGER.warning(
            "Recorded the final test evaluation. The test set must not be used "
            "for further tuning."
        )

    return results


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate DermaCheck AI")
    parser.add_argument("--model", type=Path, default=config.DEFAULT_MODEL_PATH)
    parser.add_argument("--manifest", type=Path, default=config.SPLIT_MANIFEST_PATH)
    parser.add_argument(
        "--partitions",
        default="val",
        help="Comma-separated partitions, e.g. val or val,test",
    )
    parser.add_argument("--batch-size", type=int, default=config.TRAIN_CONFIG.batch_size)
    parser.add_argument(
        "--final",
        action="store_true",
        help="Required to evaluate the held-out test partition (single run).",
    )
    parser.add_argument("--force", action="store_true", help="Allow a documented test re-run")
    parser.add_argument("--tag", default="", help="Suffix for output files")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Label outputs as smoke-test artefacts (no final claims).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    partitions = [part.strip() for part in args.partitions.split(",") if part.strip()]

    results = evaluate(
        model_path=args.model,
        manifest_path=args.manifest,
        partitions=partitions,
        batch_size=args.batch_size,
        final_test=args.final,
        force_test_rerun=args.force,
        tag=args.tag,
        smoke_test=args.smoke_test,
    )
    summary = {
        "threshold": results["threshold"],
        "partitions": {
            name: {
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "mel_recall": metrics["per_class"]["MEL"]["recall"],
                "baseline_macro_f1": metrics["baseline"]["macro_f1"],
            }
            for name, metrics in results["partitions"].items()  # type: ignore[union-attr]
        },
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
