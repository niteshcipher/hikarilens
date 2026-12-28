"""End-to-end training, architecture comparison, hyperparameter tuning,
evaluation, Grad-CAM gallery generation, and model versioning pipeline.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.config import CLASSES, IMG_SIZE, REPORTS_DIR, SEED, SPLITS_FILE
from src.evaluation import (
    evaluate_predictions,
    save_architecture_comparison_plot,
    save_confusion_matrix_plot,
    save_json,
    save_training_history_plot,
    save_tuning_plot,
)
from src.gradcam import compute_gradcam_heatmap, overlay_gradcam
from src.models import build_model, build_optimizer
from src.preprocessing import build_tf_dataset, prepare_image_for_model
from src.registry import next_version_name, register_model_version


def set_seeds(seed: int = SEED) -> None:
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def get_true_labels(df: pd.DataFrame, split: str) -> np.ndarray:
    return df[df["split"] == split]["label_idx"].astype(int).to_numpy()


def extract_backbone_features(
    architecture: str,
    splits_df: pd.DataFrame,
    split: str,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute frozen backbone GAP embeddings once for rapid hyperparameter search."""
    input_shape = (*IMG_SIZE, 3)
    inputs = tf.keras.layers.Input(shape=input_shape)
    if architecture == "mobilenetv2":
        x = tf.keras.layers.Rescaling(scale=1.0 / 127.5, offset=-1.0)(inputs)
        backbone = tf.keras.applications.MobileNetV2(weights="imagenet", include_top=False, input_shape=input_shape)
    elif architecture == "efficientnetb0":
        x = inputs
        backbone = tf.keras.applications.EfficientNetB0(weights="imagenet", include_top=False, input_shape=input_shape)
    else:
        raise ValueError(f"Feature extraction only supports pretrained backbones, got {architecture}")

    backbone.trainable = False
    feats = tf.keras.layers.GlobalAveragePooling2D()(backbone(x, training=False))
    extractor = tf.keras.Model(inputs=inputs, outputs=feats)

    ds = build_tf_dataset(splits_df, split, batch_size=batch_size, img_size=IMG_SIZE, augment=False, shuffle=False)
    emb_list = []
    lbl_list = []
    for batch_x, batch_y in ds:
        emb_list.append(extractor(batch_x, training=False).numpy())
        lbl_list.append(np.argmax(batch_y.numpy(), axis=1))
    embeddings = np.concatenate(emb_list, axis=0)
    labels = np.concatenate(lbl_list, axis=0).astype(int)
    return embeddings.astype(np.float32), labels


def compare_architectures(splits_df: pd.DataFrame) -> tuple[list[dict], str]:
    print("\n" + "=" * 70)
    print("STAGE 1: Comparing Architectures (MobileNetV2 vs EfficientNetB0 vs Custom CNN)")
    print("=" * 70)

    train_ds = build_tf_dataset(splits_df, "train", batch_size=32, img_size=IMG_SIZE, augment=True)
    val_ds = build_tf_dataset(splits_df, "val", batch_size=32, img_size=IMG_SIZE, augment=False)
    test_ds = build_tf_dataset(splits_df, "test", batch_size=32, img_size=IMG_SIZE, augment=False)
    y_val = get_true_labels(splits_df, "val")
    y_test = get_true_labels(splits_df, "test")

    configs = [
        {"architecture": "mobilenetv2", "epochs": 6, "lr": 1e-3, "optimizer": "adam"},
        {"architecture": "efficientnetb0", "epochs": 6, "lr": 1e-3, "optimizer": "adam"},
        {"architecture": "custom_cnn", "epochs": 12, "lr": 1e-3, "optimizer": "adam"},
    ]

    results = []
    for cfg in configs:
        arch = cfg["architecture"]
        print(f"\n--- Training {arch} (epochs={cfg['epochs']}, lr={cfg['lr']}, opt={cfg['optimizer']}) ---")
        set_seeds()
        t0 = time.perf_counter()
        model, _ = build_model(arch, input_shape=(*IMG_SIZE, 3), num_classes=len(CLASSES))
        model.compile(
            optimizer=build_optimizer(cfg["optimizer"], cfg["lr"]),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        cb = [
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        ]
        hist = model.fit(train_ds, validation_data=val_ds, epochs=cfg["epochs"], callbacks=cb, verbose=2)
        elapsed = time.perf_counter() - t0

        val_probs = model.predict(val_ds, verbose=0)
        test_probs = model.predict(test_ds, verbose=0)
        val_metrics = evaluate_predictions(y_val, val_probs, CLASSES)
        test_metrics = evaluate_predictions(y_test, test_probs, CLASSES)

        params_total = int(model.count_params())
        print(
            f"  [{arch}] val_acc={val_metrics['accuracy']:.4f} val_f1={val_metrics['f1_macro']:.4f} "
            f"| test_acc={test_metrics['accuracy']:.4f} test_f1={test_metrics['f1_macro']:.4f} "
            f"| params={params_total:,} | time={elapsed:.1f}s"
        )
        results.append({
            "architecture": arch,
            "epochs_run": len(hist.history.get("loss", [])),
            "params_total": params_total,
            "train_seconds": round(elapsed, 2),
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
        })
        tf.keras.backend.clear_session()

    # Select winner strictly by validation macro F1
    results_sorted = sorted(results, key=lambda r: (r["val_metrics"]["f1_macro"], r["val_metrics"]["accuracy"]), reverse=True)
    winner = results_sorted[0]["architecture"]
    print(f"\n>>> Best architecture on validation set: {winner} (val_f1={results_sorted[0]['val_metrics']['f1_macro']:.4f})")

    save_json(results, REPORTS_DIR / "architecture_comparison.json")
    pd.DataFrame([
        {
            "architecture": r["architecture"],
            "params_total": r["params_total"],
            "epochs_run": r["epochs_run"],
            "train_seconds": r["train_seconds"],
            "val_accuracy": r["val_metrics"]["accuracy"],
            "val_f1_macro": r["val_metrics"]["f1_macro"],
            "test_accuracy": r["test_metrics"]["accuracy"],
            "test_precision_macro": r["test_metrics"]["precision_macro"],
            "test_recall_macro": r["test_metrics"]["recall_macro"],
            "test_f1_macro": r["test_metrics"]["f1_macro"],
            "test_roc_auc": r["test_metrics"]["roc_auc_ovr_macro"],
        }
        for r in results
    ]).to_csv(REPORTS_DIR / "architecture_comparison.csv", index=False)
    save_architecture_comparison_plot(results, REPORTS_DIR / "architecture_comparison.png")
    return results, winner


def tune_hyperparameters(winner_arch: str, splits_df: pd.DataFrame) -> tuple[list[dict], dict]:
    print("\n" + "=" * 70)
    print(f"STAGE 2: Hyperparameter Tuning on {winner_arch}")
    print("=" * 70)

    learning_rates = [1e-3, 3e-4, 1e-4]
    batch_sizes = [16, 32, 64]
    optimizers = ["adam", "adamw", "rmsprop"]

    trials = []
    if winner_arch in ("mobilenetv2", "efficientnetb0"):
        print("Extracting frozen backbone embeddings once for fast, controlled 27-trial grid search...")
        X_train, y_train = extract_backbone_features(winner_arch, splits_df, "train")
        X_val, y_val = extract_backbone_features(winner_arch, splits_df, "val")
        y_train_cat = tf.keras.utils.to_categorical(y_train, num_classes=len(CLASSES))
        y_val_cat = tf.keras.utils.to_categorical(y_val, num_classes=len(CLASSES))
        feat_dim = X_train.shape[1]

        for opt in optimizers:
            for lr in learning_rates:
                for bs in batch_sizes:
                    set_seeds()
                    t0 = time.perf_counter()
                    head = tf.keras.Sequential([
                        tf.keras.layers.Input(shape=(feat_dim,)),
                        tf.keras.layers.BatchNormalization(),
                        tf.keras.layers.Dropout(0.3),
                        tf.keras.layers.Dense(128, activation="relu"),
                        tf.keras.layers.Dropout(0.15),
                        tf.keras.layers.Dense(len(CLASSES), activation="softmax"),
                    ])
                    head.compile(
                        optimizer=build_optimizer(opt, lr),
                        loss="categorical_crossentropy",
                        metrics=["accuracy"],
                    )
                    cb = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)]
                    hist = head.fit(
                        X_train, y_train_cat,
                        validation_data=(X_val, y_val_cat),
                        batch_size=bs,
                        epochs=18,
                        callbacks=cb,
                        verbose=0,
                    )
                    val_probs = head.predict(X_val, verbose=0)
                    metrics = evaluate_predictions(y_val, val_probs, CLASSES)
                    elapsed = time.perf_counter() - t0
                    trial = {
                        "architecture": winner_arch,
                        "optimizer": opt,
                        "learning_rate": lr,
                        "batch_size": bs,
                        "epochs_run": len(hist.history.get("loss", [])),
                        "val_accuracy": metrics["accuracy"],
                        "val_precision_macro": metrics["precision_macro"],
                        "val_recall_macro": metrics["recall_macro"],
                        "val_f1_macro": metrics["f1_macro"],
                        "val_log_loss": metrics["log_loss"],
                        "seconds": round(elapsed, 2),
                    }
                    trials.append(trial)
                    print(
                        f"  opt={opt:7s} lr={lr:.0e} bs={bs:2d} -> "
                        f"val_acc={trial['val_accuracy']:.4f} val_f1={trial['val_f1_macro']:.4f} ({elapsed:.1f}s)"
                    )
                    tf.keras.backend.clear_session()
    else:
        # Fallback image-level search for custom_cnn
        subset_grid = [
            ("adam", 1e-3, 32),
            ("adam", 3e-4, 32),
            ("adamw", 1e-3, 32),
            ("adamw", 3e-4, 64),
            ("rmsprop", 1e-3, 32),
            ("adam", 1e-3, 16),
        ]
        y_val = get_true_labels(splits_df, "val")
        for opt, lr, bs in subset_grid:
            set_seeds()
            train_ds = build_tf_dataset(splits_df, "train", batch_size=bs, img_size=IMG_SIZE, augment=True)
            val_ds = build_tf_dataset(splits_df, "val", batch_size=bs, img_size=IMG_SIZE, augment=False)
            model, _ = build_model(winner_arch, input_shape=(*IMG_SIZE, 3), num_classes=len(CLASSES))
            model.compile(optimizer=build_optimizer(opt, lr), loss="categorical_crossentropy", metrics=["accuracy"])
            cb = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)]
            hist = model.fit(train_ds, validation_data=val_ds, epochs=10, callbacks=cb, verbose=0)
            val_probs = model.predict(val_ds, verbose=0)
            metrics = evaluate_predictions(y_val, val_probs, CLASSES)
            trials.append({
                "architecture": winner_arch,
                "optimizer": opt,
                "learning_rate": lr,
                "batch_size": bs,
                "epochs_run": len(hist.history.get("loss", [])),
                "val_accuracy": metrics["accuracy"],
                "val_precision_macro": metrics["precision_macro"],
                "val_recall_macro": metrics["recall_macro"],
                "val_f1_macro": metrics["f1_macro"],
                "val_log_loss": metrics["log_loss"],
            })
            tf.keras.backend.clear_session()

    trials_sorted = sorted(trials, key=lambda t: (t["val_f1_macro"], t["val_accuracy"], -(t["val_log_loss"] or 99)), reverse=True)
    best = trials_sorted[0]
    print(
        f"\n>>> Best hyperparameters: opt={best['optimizer']} lr={best['learning_rate']} "
        f"bs={best['batch_size']} (val_f1={best['val_f1_macro']:.4f}, val_acc={best['val_accuracy']:.4f})"
    )

    save_json(trials_sorted, REPORTS_DIR / "hyperparameter_tuning.json")
    pd.DataFrame(trials_sorted).to_csv(REPORTS_DIR / "hyperparameter_tuning.csv", index=False)
    save_tuning_plot(trials_sorted[:10], REPORTS_DIR / "hyperparameter_tuning.png")
    return trials_sorted, best


def save_gradcam_gallery(model: tf.keras.Model, splits_df: pd.DataFrame, output_path: Path) -> None:
    """Save a 4x2 visual gallery: original + Grad-CAM overlay for 1 test image per class."""
    test_df = splits_df[splits_df["split"] == "test"]
    fig, axes = plt.subplots(len(CLASSES), 2, figsize=(8.2, 3.2 * len(CLASSES)))
    fig.patch.set_facecolor("#0d1226")

    for row_idx, cls in enumerate(CLASSES):
        sample_row = test_df[test_df["class_name"] == cls].iloc[0]
        with Image.open(sample_row["filepath"]) as im:
            rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
        batch = prepare_image_for_model(rgb, IMG_SIZE)
        hm, pred_idx, probs = compute_gradcam_heatmap(model, batch)
        overlay = overlay_gradcam(rgb, hm, alpha=0.42)
        pred_cls = CLASSES[pred_idx]
        conf = float(probs[pred_idx]) * 100.0

        ax_orig = axes[row_idx, 0]
        ax_cam = axes[row_idx, 1]
        ax_orig.imshow(rgb)
        ax_orig.set_title(f"True: {cls}", color="#e6ecff", fontsize=10, fontweight="bold")
        ax_cam.imshow(overlay)
        ok_color = "#7ef29a" if pred_cls == cls else "#ff5c8a"
        ax_cam.set_title(f"Grad-CAM | Pred: {pred_cls} ({conf:.1f}%)", color=ok_color, fontsize=10, fontweight="bold")
        ax_orig.axis("off")
        ax_cam.axis("off")

    fig.suptitle("Grad-CAM Explanations on Held-Out Test Images", color="#5ce1ff", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)


def train_final_model(winner_arch: str, best_hp: dict, splits_df: pd.DataFrame) -> None:
    print("\n" + "=" * 70)
    print(f"STAGE 3: Final Two-Stage Training ({winner_arch}) + Evaluation + Versioning")
    print("=" * 70)

    bs = int(best_hp["batch_size"])
    lr = float(best_hp["learning_rate"])
    opt_name = str(best_hp["optimizer"])

    set_seeds()
    train_ds = build_tf_dataset(splits_df, "train", batch_size=bs, img_size=IMG_SIZE, augment=True)
    val_ds = build_tf_dataset(splits_df, "val", batch_size=bs, img_size=IMG_SIZE, augment=False)
    test_ds = build_tf_dataset(splits_df, "test", batch_size=bs, img_size=IMG_SIZE, augment=False)
    y_test = get_true_labels(splits_df, "test")

    model, backbone = build_model(winner_arch, input_shape=(*IMG_SIZE, 3), num_classes=len(CLASSES), dropout_rate=0.35)
    model.compile(
        optimizer=build_optimizer(opt_name, lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    print(f"\nPhase 1 (frozen backbone / full network): opt={opt_name}, lr={lr}, batch_size={bs}")
    cb1 = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
    ]
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=12, callbacks=cb1, verbose=2)

    combined_hist = {k: list(v) for k, v in h1.history.items()}

    fine_tune_lr = None
    fine_tune_epochs_run = 0
    if backbone is not None:
        # Unfreeze top 30% of backbone layers, keeping BatchNorm layers frozen
        backbone.trainable = True
        unfreeze_from = int(len(backbone.layers) * 0.70)
        for layer in backbone.layers[:unfreeze_from]:
            layer.trainable = False
        for layer in backbone.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False

        fine_tune_lr = min(lr * 0.05, 5e-5)
        print(f"\nPhase 2 (fine-tuning top 30% of {winner_arch}): lr={fine_tune_lr:.2e}")
        model.compile(
            optimizer=build_optimizer(opt_name, fine_tune_lr),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        cb2 = [
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7),
        ]
        h2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=len(combined_hist["loss"]) + 8,
            initial_epoch=len(combined_hist["loss"]),
            callbacks=cb2,
            verbose=2,
        )
        fine_tune_epochs_run = len(h2.history.get("loss", []))
        for k, v in h2.history.items():
            combined_hist.setdefault(k, []).extend(v)

    # Evaluate on held-out test set
    test_probs = model.predict(test_ds, verbose=0)
    test_metrics = evaluate_predictions(y_test, test_probs, CLASSES)
    print("\n=== FINAL HELD-OUT TEST METRICS ===")
    print(json.dumps({
        k: test_metrics[k]
        for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted", "roc_auc_ovr_macro", "log_loss", "support")
    }, indent=2))
    print("\nPer-class metrics:")
    for cls, vals in test_metrics["per_class"].items():
        print(f"  {cls:14s}: P={vals['precision']:.4f} R={vals['recall']:.4f} F1={vals['f1']:.4f} (n={vals['support']})")

    # Save artifacts
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cm_path = save_confusion_matrix_plot(
        test_metrics["confusion_matrix"],
        CLASSES,
        REPORTS_DIR / "confusion_matrix.png",
        title=f"Confusion Matrix — {winner_arch} (Test n={test_metrics['support']})",
    )
    hist_path = save_training_history_plot(
        combined_hist,
        REPORTS_DIR / "training_history.png",
        title=f"{winner_arch} Training History (Two-Stage)",
    )
    save_json(test_metrics, REPORTS_DIR / "final_metrics.json")
    save_json(combined_hist, REPORTS_DIR / "training_history.json")

    gradcam_path = REPORTS_DIR / "gradcam_samples.png"
    print("\nGenerating Grad-CAM visual gallery...")
    save_gradcam_gallery(model, splits_df, gradcam_path)

    # Save & register versioned model
    temp_model_path = REPORTS_DIR / "_final_model.keras"
    model.save(temp_model_path)

    version = next_version_name()
    label_map = {name: idx for idx, name in enumerate(CLASSES)}
    hp_record = {
        "optimizer": opt_name,
        "learning_rate": lr,
        "fine_tune_learning_rate": fine_tune_lr,
        "batch_size": bs,
        "phase1_epochs": len(h1.history.get("loss", [])),
        "phase2_fine_tune_epochs": fine_tune_epochs_run,
        "img_size": list(IMG_SIZE),
    }
    meta = register_model_version(
        version=version,
        model_path=temp_model_path,
        label_map=label_map,
        architecture=winner_arch,
        hyperparameters=hp_record,
        metrics=test_metrics,
        img_size=IMG_SIZE,
        extra_artifacts={
            "confusion_matrix": cm_path,
            "training_history": hist_path,
            "gradcam_samples": gradcam_path,
        },
        activate=True,
    )
    temp_model_path.unlink(missing_ok=True)
    print(f"\n>>> Registered active production model: {version} ({meta['architecture']}) in models/{version}/")


def main() -> None:
    if not SPLITS_FILE.exists():
        raise SystemExit(f"Splits file missing: {SPLITS_FILE}. Run scripts/clean_dataset.py first.")
    splits_df = pd.read_csv(SPLITS_FILE)
    print(f"Loaded {len(splits_df)} images from {SPLITS_FILE}")
    print("Split counts:", splits_df["split"].value_counts().to_dict())

    _, winner_arch = compare_architectures(splits_df)
    _, best_hp = tune_hyperparameters(winner_arch, splits_df)
    train_final_model(winner_arch, best_hp, splits_df)
    print("\nPipeline complete!")


if __name__ == "__main__":
    main()
