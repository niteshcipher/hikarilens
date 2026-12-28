"""Model evaluation metrics, confusion matrix, and training/comparison plots."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: list[str],
) -> dict:
    """Compute comprehensive multiclass classification metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = np.argmax(y_prob, axis=1)

    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    try:
        auc_ovr = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro", labels=labels))
    except Exception:
        auc_ovr = None

    try:
        probs_norm = np.clip(y_prob, 1e-7, 1.0)
        probs_norm = probs_norm / np.sum(probs_norm, axis=1, keepdims=True)
        ll = float(log_loss(y_true, probs_norm, labels=labels))
    except Exception:
        ll = None

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "precision_weighted": round(float(precision_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "recall_weighted": round(float(recall_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "roc_auc_ovr_macro": round(auc_ovr, 4) if auc_ovr is not None else None,
        "log_loss": round(ll, 4) if ll is not None else None,
        "support": int(len(y_true)),
        "class_names": class_names,
        "per_class": {
            name: {
                "precision": round(float(report_dict[name]["precision"]), 4),
                "recall": round(float(report_dict[name]["recall"]), 4),
                "f1": round(float(report_dict[name]["f1-score"]), 4),
                "support": int(report_dict[name]["support"]),
            }
            for name in class_names
        },
        "confusion_matrix": cm.tolist(),
    }


def save_confusion_matrix_plot(
    cm: np.ndarray | list[list[int]],
    class_names: list[str],
    output_path: Path,
    title: str = "Confusion Matrix (Counts & Row %)",
) -> Path:
    cm = np.asarray(cm, dtype=float)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    cm_norm = cm / row_sums

    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    fig.patch.set_facecolor("#0d1226")
    ax.set_facecolor("#0d1226")

    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="#c7d6ff")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#c7d6ff")

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=25, ha="right", color="#e6ecff", fontsize=10)
    ax.set_yticklabels(class_names, color="#e6ecff", fontsize=10)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            count = int(cm[i, j])
            pct = cm_norm[i, j] * 100.0
            color = "#f5f8ff" if cm_norm[i, j] > 0.52 else "#0d1a36"
            ax.text(j, i, f"{count}\n({pct:.1f}%)", ha="center", va="center", color=color, fontsize=10, fontweight="bold")

    ax.set_ylabel("True label", color="#e6ecff", fontsize=11)
    ax.set_xlabel("Predicted label", color="#e6ecff", fontsize=11)
    ax.set_title(title, color="#5ce1ff", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path


def save_training_history_plot(history_dict: dict[str, list[float]], output_path: Path, title: str = "Training Curves") -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    fig.patch.set_facecolor("#0d1226")
    for ax in (ax1, ax2):
        ax.set_facecolor("#121933")
        ax.tick_params(colors="#c7d6ff")
        for spine in ax.spines.values():
            spine.set_color("#2e3c6b")
        ax.grid(True, linestyle="--", alpha=0.25, color="#8fa8ff")

    epochs = list(range(1, len(history_dict.get("accuracy", [])) + 1))
    ax1.plot(epochs, history_dict.get("accuracy", []), label="Train Acc", color="#00e1ff", linewidth=2)
    if "val_accuracy" in history_dict:
        ax1.plot(epochs, history_dict["val_accuracy"], label="Val Acc", color="#ffbe0b", linewidth=2)
    ax1.set_title("Accuracy", color="#5ce1ff", fontweight="bold")
    ax1.set_xlabel("Epoch", color="#c7d6ff")
    ax1.legend(facecolor="#0d1226", edgecolor="#2e3c6b", labelcolor="#e6ecff")

    ax2.plot(epochs, history_dict.get("loss", []), label="Train Loss", color="#00e1ff", linewidth=2)
    if "val_loss" in history_dict:
        ax2.plot(epochs, history_dict["val_loss"], label="Val Loss", color="#ff5c8a", linewidth=2)
    ax2.set_title("Loss", color="#5ce1ff", fontweight="bold")
    ax2.set_xlabel("Epoch", color="#c7d6ff")
    ax2.legend(facecolor="#0d1226", edgecolor="#2e3c6b", labelcolor="#e6ecff")

    fig.suptitle(title, color="#e6ecff", fontsize=13, fontweight="bold")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path


def save_architecture_comparison_plot(results: list[dict], output_path: Path) -> Path:
    names = [r["architecture"] for r in results]
    acc = [r["test_metrics"]["accuracy"] for r in results]
    f1 = [r["test_metrics"]["f1_macro"] for r in results]
    prec = [r["test_metrics"]["precision_macro"] for r in results]
    rec = [r["test_metrics"]["recall_macro"] for r in results]

    x = np.arange(len(names))
    w = 0.2
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    fig.patch.set_facecolor("#0d1226")
    ax.set_facecolor("#121933")

    bars = [
        ax.bar(x - 1.5 * w, acc, w, label="Accuracy", color="#00e1ff"),
        ax.bar(x - 0.5 * w, prec, w, label="Precision (macro)", color="#5b8cff"),
        ax.bar(x + 0.5 * w, rec, w, label="Recall (macro)", color="#7ef29a"),
        ax.bar(x + 1.5 * w, f1, w, label="F1 (macro)", color="#ffbe0b"),
    ]
    for group in bars:
        for bar in group:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", color="#e6ecff", fontsize=8)

    ax.set_ylim(0, 1.08)
    ax.set_xticks(x)
    ax.set_xticklabels(names, color="#e6ecff", fontsize=11)
    ax.tick_params(axis="y", colors="#c7d6ff")
    ax.set_ylabel("Score", color="#c7d6ff")
    ax.set_title("Architecture Comparison (Held-Out Test Set)", color="#5ce1ff", fontsize=13, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.25, color="#8fa8ff")
    ax.legend(facecolor="#0d1226", edgecolor="#2e3c6b", labelcolor="#e6ecff", ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.24))
    for spine in ax.spines.values():
        spine.set_color("#2e3c6b")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path


def save_tuning_plot(trials: list[dict], output_path: Path) -> Path:
    labels = [f"{t['optimizer']}\nlr={t['learning_rate']:.0e}\nbs={t['batch_size']}" for t in trials]
    val_f1 = [t["val_f1_macro"] for t in trials]
    val_acc = [t["val_accuracy"] for t in trials]

    x = np.arange(len(trials))
    fig, ax = plt.subplots(figsize=(max(9.0, len(trials) * 1.1), 5.0))
    fig.patch.set_facecolor("#0d1226")
    ax.set_facecolor("#121933")

    ax.bar(x - 0.18, val_acc, 0.36, label="Val Accuracy", color="#00e1ff")
    b2 = ax.bar(x + 0.18, val_f1, 0.36, label="Val Macro F1", color="#ffbe0b")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", color="#ffdf7a", fontsize=8)

    ax.set_ylim(0, 1.08)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, color="#e6ecff", fontsize=8.5)
    ax.tick_params(axis="y", colors="#c7d6ff")
    ax.set_ylabel("Score", color="#c7d6ff")
    ax.set_title("Hyperparameter Tuning Results", color="#5ce1ff", fontsize=13, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.25, color="#8fa8ff")
    ax.legend(facecolor="#0d1226", edgecolor="#2e3c6b", labelcolor="#e6ecff")
    for spine in ax.spines.values():
        spine.set_color("#2e3c6b")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path


def save_json(data: dict | list, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return path
