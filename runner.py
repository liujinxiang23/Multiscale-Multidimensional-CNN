"""Unified CLI runner for hyperspectral classification protocols and models."""

import argparse
import gc
import json
import os
import time
from typing import Any, Dict, List, Optional

from exp_core import ensure_conda_dll_path

ensure_conda_dll_path()

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.utils import to_categorical

from exp_core.data_utils import (
    DATASET_INFO,
    PatchSequence,
    VALID_PROTOCOLS,
    extract_patches_by_coords,
    fit_transform_pca,
    get_num_classes,
    loadData,
    load_or_create_splits,
    pad_cube,
    save_pca_params,
    verify_no_leakage,
)
from exp_core.metrics import (
    compute_metrics,
    configure_gpu_memory_growth,
    save_run_outputs,
    set_global_seed,
)
from exp_core.models import MODEL_REGISTRY, build_adam_optimizer, create_model


def build_arg_parser():
    # type: () -> argparse.ArgumentParser
    parser = argparse.ArgumentParser(
        description="Run hyperspectral classification experiment with leakage-free protocols."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=sorted(list(DATASET_INFO.keys())),
        help="Dataset code (PU, SA, WH2, WH, IP).",
    )
    parser.add_argument(
        "--protocol",
        type=str,
        default="strict_disjoint_trainpca",
        choices=list(VALID_PROTOCOLS),
        help="Splitting and PCA protocol.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="MMcn",
        choices=list(MODEL_REGISTRY.keys()),
        help="Model architecture name from MODEL_REGISTRY.",
    )
    parser.add_argument("--spc", type=int, default=5, help="Training samples per class.")
    parser.add_argument(
        "--pca_dim",
        type=int,
        default=None,
        help="Number of PCA components (defaults to 30 for IP, 15 otherwise).",
    )
    parser.add_argument("--window_size", type=int, default=25, help="Spatial patch size.")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[2024],
        help="Random seed(s) to execute.",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs.")
    parser.add_argument("--batch_size", type=int, default=256, help="Training batch size.")
    parser.add_argument("--pred_batch_size", type=int, default=512, help="Inference batch size.")
    parser.add_argument("--lr", type=float, default=0.001, help="Initial Adam learning rate.")
    parser.add_argument("--decay", type=float, default=1e-6, help="Adam learning rate decay.")
    parser.add_argument("--data_dir", type=str, default=None, help="Optional path to data directory.")
    parser.add_argument("--splits_dir", type=str, default="splits", help="Directory for persisted splits.")
    parser.add_argument("--results_dir", type=str, default="results", help="Directory for experiment outputs.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run even if metrics.json already exists in target output directory.",
    )
    parser.add_argument(
        "--no-save-weights",
        action="store_true",
        help="Do not retain best_weights.h5 after evaluation.",
    )
    parser.add_argument(
        "--use_3d_ms",
        action="store_true",
        help="Override MMcn to enable multi-scale 3D branch.",
    )
    parser.add_argument(
        "--no_2d_ms",
        action="store_true",
        help="Override MMcn to disable multi-scale 2D branch.",
    )
    parser.add_argument(
        "--no_1d_ms",
        action="store_true",
        help="Override MMcn to disable multi-scale 1D branch.",
    )
    return parser


def run_single_seed(
    X_raw,
    labels,
    dataset,
    protocol,
    model_name,
    spc,
    pca_dim,
    window_size,
    seed,
    epochs=100,
    batch_size=256,
    pred_batch_size=512,
    lr=0.001,
    decay=1e-6,
    splits_dir="splits",
    results_dir="results",
    overwrite=False,
    save_weights=True,
    use_3d_ms=None,
    use_2d_ms=None,
    use_1d_ms=None,
):
    # type: (np.ndarray, np.ndarray, str, str, str, int, int, int, int, int, int, int, float, float, str, str, bool, bool, Optional[bool], Optional[bool], Optional[bool]) -> Dict[str, Any]
    """Execute one seed for a (dataset, protocol, model, spc, pca_dim) configuration."""
    out_dir = os.path.join(
        results_dir,
        protocol,
        "{}_spc{}_pca{}".format(dataset, spc, pca_dim),
        model_name,
        "seed_{}".format(seed),
    )
    metrics_path = os.path.join(out_dir, "metrics.json")

    if (not overwrite) and os.path.isfile(metrics_path):
        print("[Resume] Found existing metrics at {}, skipping (use --overwrite to re-run).".format(metrics_path))
        with open(metrics_path, "r", encoding="utf-8") as f:
            return json.load(f)

    print("\n" + "=" * 70)
    print(
        "Running: dataset={} protocol={} model={} spc={} pca_dim={} window_size={} seed={}".format(
            dataset, protocol, model_name, spc, pca_dim, window_size, seed
        )
    )
    print("=" * 70)

    num_classes = get_num_classes(labels)

    # 1. Load or create coordinate splits
    train_coords, test_coords, split_meta, split_dir = load_or_create_splits(
        dataset=dataset,
        labels=labels,
        protocol=protocol,
        spc=spc,
        window_size=window_size,
        seed=seed,
        splits_root=splits_dir,
        overwrite=False,
    )

    # 2. Protocol-compliant PCA + strict leakage verification
    X_pca, pca, pca_fit_coords, pca_info = fit_transform_pca(
        X_raw=X_raw,
        train_coords=train_coords,
        test_coords=test_coords,
        window_size=window_size,
        n_components=pca_dim,
        protocol=protocol,
        seed=seed,
    )

    if protocol == "strict_disjoint_trainpca":
        assert pca_fit_coords is not None and len(pca_fit_coords) > 0, (
            "pca_fit_coords must be populated under strict_disjoint_trainpca."
        )

    os.makedirs(out_dir, exist_ok=True)
    pca_meta = {
        "dataset": dataset,
        "protocol": protocol,
        "spc": int(spc),
        "window_size": int(window_size),
        "seed": int(seed),
        "pca_fit_source": pca_info["pca_fit_source"],
        "n_pca_fit_samples": int(pca_info["n_pca_fit_samples"]),
    }
    save_pca_params(os.path.join(out_dir, "pca_params.npz"), pca, extra_meta=pca_meta)
    save_pca_params(
        os.path.join(split_dir, "pca_params_d{}.npz".format(pca_dim)),
        pca,
        extra_meta=pca_meta,
    )

    # 3. Pad PCA cube in float32 (no full-image 4D patch allocation)
    X_padded = pad_cube(X_pca, window_size)
    del X_pca

    y_train = labels[train_coords[:, 0], train_coords[:, 1]].astype(np.int64) - 1
    y_test = labels[test_coords[:, 0], test_coords[:, 1]].astype(np.int64) - 1
    y_train_cat = to_categorical(y_train, num_classes=num_classes)

    # 4. Build and compile model
    tf.keras.backend.clear_session()
    set_global_seed(seed)

    model = create_model(
        model_name=model_name,
        S=window_size,
        L=pca_dim,
        output_units=num_classes,
        use_3d_ms=use_3d_ms,
        use_2d_ms=use_2d_ms,
        use_1d_ms=use_1d_ms,
    )
    adam = build_adam_optimizer(learning_rate=lr, decay=decay)
    model.compile(loss="categorical_crossentropy", optimizer=adam, metrics=["accuracy"])

    ckpt_filename = "best_weights.h5" if save_weights else "_tmp_best_weights.h5"
    ckpt_path = os.path.join(out_dir, ckpt_filename)
    checkpoint = ModelCheckpoint(
        filepath=ckpt_path,
        monitor="accuracy",
        verbose=0,
        save_best_only=True,
        save_weights_only=True,
        mode="max",
    )

    # 5. Train
    t_train_start = time.time()
    if len(train_coords) <= 10000:
        X_train = extract_patches_by_coords(
            X_padded, train_coords, window_size, add_channel_dim=True
        )
        model.fit(
            x=X_train,
            y=y_train_cat,
            batch_size=batch_size,
            epochs=epochs,
            callbacks=[checkpoint],
            verbose=0,
        )
        del X_train
    else:
        train_seq = PatchSequence(
            X_padded=X_padded,
            coords=train_coords,
            window_size=window_size,
            labels_cat=y_train_cat,
            batch_size=batch_size,
            shuffle=True,
            seed=seed,
            add_channel_dim=True,
        )
        model.fit(
            x=train_seq,
            epochs=epochs,
            callbacks=[checkpoint],
            verbose=0,
        )
        del train_seq
    train_time_s = float(time.time() - t_train_start)

    if os.path.isfile(ckpt_path):
        model.load_weights(ckpt_path)

    # 6. Memory-safe batched inference preserving exact test_coords order
    test_seq = PatchSequence(
        X_padded=X_padded,
        coords=test_coords,
        window_size=window_size,
        labels_cat=None,
        batch_size=pred_batch_size,
        shuffle=False,
        add_channel_dim=True,
    )
    t_test_start = time.time()
    Y_pred = model.predict(test_seq, verbose=0)
    test_time_s = float(time.time() - t_test_start)

    y_pred = np.argmax(Y_pred, axis=1).astype(np.int64)
    metrics = compute_metrics(y_true=y_test, y_pred=y_pred, num_classes=num_classes)

    metrics_payload = {
        "dataset": dataset,
        "model": model_name,
        "protocol": protocol,
        "spc": int(spc),
        "pca_dim": int(pca_dim),
        "patch_size": int(window_size),
        "seed": int(seed),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "n_train": int(len(train_coords)),
        "n_test": int(len(test_coords)),
        "oa": metrics["oa"],
        "aa": metrics["aa"],
        "kappa": metrics["kappa"],
        "per_class_acc": metrics["per_class_acc"],
        "train_time_s": train_time_s,
        "test_time_s": test_time_s,
        "per_class_train": split_meta["per_class_train"],
        "per_class_test": split_meta["per_class_test"],
        "pca_fit_source": pca_info["pca_fit_source"],
        "n_pca_fit_samples": int(pca_info["n_pca_fit_samples"]),
        "weights_saved": bool(save_weights),
    }

    save_run_outputs(
        out_dir=out_dir,
        y_true=y_test,
        y_pred=y_pred,
        test_coords=test_coords,
        metrics_dict=metrics_payload,
    )

    if (not save_weights) and os.path.isfile(ckpt_path):
        os.remove(ckpt_path)

    print(
        "[Result seed={}] OA={:.2f}%  AA={:.2f}%  Kappa={:.2f}%  "
        "train_time={:.2f}s  test_time={:.2f}s  -> {}".format(
            seed,
            metrics_payload["oa"],
            metrics_payload["aa"],
            metrics_payload["kappa"],
            train_time_s,
            test_time_s,
            out_dir,
        )
    )

    # Explicit cleanup
    del model, X_padded, test_seq, Y_pred, y_pred, y_train, y_test, y_train_cat
    tf.keras.backend.clear_session()
    gc.collect()

    return metrics_payload


def main(argv=None):
    # type: (Optional[List[str]]) -> None
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    configure_gpu_memory_growth()

    pca_dim = args.pca_dim
    if pca_dim is None:
        pca_dim = 30 if args.dataset == "IP" else 15

    use_3d_ms = True if args.use_3d_ms else None
    use_2d_ms = False if args.no_2d_ms else None
    use_1d_ms = False if args.no_1d_ms else None

    print("Loading dataset '{}' ...".format(args.dataset))
    X_raw, labels = loadData(args.dataset, data_dir=args.data_dir)
    print("Dataset loaded: X_raw={}, labels={}, classes={}".format(
        X_raw.shape, labels.shape, get_num_classes(labels)
    ))

    all_metrics = []
    for seed in args.seeds:
        res = run_single_seed(
            X_raw=X_raw,
            labels=labels,
            dataset=args.dataset,
            protocol=args.protocol,
            model_name=args.model,
            spc=args.spc,
            pca_dim=pca_dim,
            window_size=args.window_size,
            seed=seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
            pred_batch_size=args.pred_batch_size,
            lr=args.lr,
            decay=args.decay,
            splits_dir=args.splits_dir,
            results_dir=args.results_dir,
            overwrite=args.overwrite,
            save_weights=(not args.no_save_weights),
            use_3d_ms=use_3d_ms,
            use_2d_ms=use_2d_ms,
            use_1d_ms=use_1d_ms,
        )
        all_metrics.append(res)

    if len(all_metrics) > 1:
        oas = np.array([m["oa"] for m in all_metrics], dtype=np.float64)
        aas = np.array([m["aa"] for m in all_metrics], dtype=np.float64)
        kappas = np.array([m["kappa"] for m in all_metrics], dtype=np.float64)
        print("\n" + "=" * 70)
        print(
            "SUMMARY ({} seeds): OA={:.2f}±{:.2f}%  AA={:.2f}±{:.2f}%  Kappa={:.2f}±{:.2f}%".format(
                len(all_metrics),
                oas.mean(),
                oas.std(ddof=1),
                aas.mean(),
                aas.std(ddof=1),
                kappas.mean(),
                kappas.std(ddof=1),
            )
        )


if __name__ == "__main__":
    main()
