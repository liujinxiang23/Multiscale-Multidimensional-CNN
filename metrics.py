"""GPU/seed setup, classification metrics computation, and standardized result persistence."""

import json
import os
import random
from typing import Any, Dict

from exp_core import ensure_conda_dll_path

ensure_conda_dll_path()

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix


def configure_gpu_memory_growth():
    # type: () -> None
    """Enable GPU memory growth matching the original TensorFlow configuration."""
    gpus = tf.config.experimental.list_physical_devices("GPU")
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print("GPU memory growth enabled for {} device(s).".format(len(gpus)))
        except RuntimeError as exc:
            print("GPU config warning (must be set before GPU initialization): {}".format(exc))
    else:
        print("No GPU detected; running on CPU.")


def set_global_seed(seed):
    # type: (int) -> None
    """Fix Python, NumPy, and TensorFlow random seeds."""
    seed_int = int(seed)
    random.seed(seed_int)
    np.random.seed(seed_int)
    tf.random.set_seed(seed_int)


def compute_metrics(y_true, y_pred, num_classes):
    # type: (np.ndarray, np.ndarray, int) -> Dict[str, Any]
    """Compute OA, AA, Kappa (all in 0-100%), and per-class accuracies."""
    y_t = np.asarray(y_true, dtype=np.int64).ravel()
    y_p = np.asarray(y_pred, dtype=np.int64).ravel()
    if y_t.shape != y_p.shape:
        raise ValueError("Shape mismatch: y_true={} vs y_pred={}".format(y_t.shape, y_p.shape))

    oa = float(accuracy_score(y_t, y_p) * 100.0)
    labels_list = list(range(int(num_classes)))
    conf = confusion_matrix(y_t, y_p, labels=labels_list)
    row_sums = conf.sum(axis=1)
    per_class_acc = [
        float(conf[i, i] / float(row_sums[i]) * 100.0) if row_sums[i] > 0 else 0.0
        for i in range(int(num_classes))
    ]
    aa = float(np.mean(per_class_acc))
    kappa = float(cohen_kappa_score(y_t, y_p) * 100.0)

    return {
        "oa": oa,
        "aa": aa,
        "kappa": kappa,
        "per_class_acc": per_class_acc,
    }


def save_run_outputs(out_dir, y_true, y_pred, test_coords, metrics_dict):
    # type: (str, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]) -> None
    """Persist predictions, test coordinates, and metrics JSON into out_dir."""
    os.makedirs(out_dir, exist_ok=True)

    y_t = np.asarray(y_true, dtype=np.int64).ravel()
    y_p = np.asarray(y_pred, dtype=np.int64).ravel()
    coords = np.asarray(test_coords, dtype=np.int64)

    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("test_coords must have shape (N, 2), got {}".format(coords.shape))
    if not (len(y_t) == len(y_p) == len(coords)):
        raise ValueError(
            "Length mismatch: len(y_true)={}, len(y_pred)={}, len(test_coords)={}".format(
                len(y_t), len(y_p), len(coords)
            )
        )

    np.save(os.path.join(out_dir, "y_true.npy"), y_t)
    np.save(os.path.join(out_dir, "y_pred.npy"), y_p)
    np.save(os.path.join(out_dir, "test_coords.npy"), coords)

    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_dict, f, indent=2, ensure_ascii=False)
