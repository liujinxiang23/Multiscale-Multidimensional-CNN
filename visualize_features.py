"""Intermediate feature visualization (t-SNE & multi-scale response heatmaps) for IEEE Access."""

import argparse
import gc
import json
import os
from typing import Any, Dict, List, Optional, Tuple

from exp_core import ensure_conda_dll_path

ensure_conda_dll_path()

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from tensorflow.keras.models import Model

from exp_core.data_utils import (
    DATASET_INFO,
    PatchSequence,
    VALID_PROTOCOLS,
    apply_saved_pca,
    extract_patches_by_coords,
    get_num_classes,
    loadData,
    pad_cube,
)
from exp_core.metrics import configure_gpu_memory_growth
from exp_core.models import create_model


CLASS_NAMES = {
    "PU": [
        "Asphalt",
        "Meadows",
        "Gravel",
        "Trees",
        "Metal sheets",
        "Bare soil",
        "Bitumen",
        "Bricks",
        "Shadows",
    ],
    "SA": [
        "Brocoli_green_weeds_1",
        "Brocoli_green_weeds_2",
        "Fallow",
        "Fallow_rough_plow",
        "Fallow_smooth",
        "Stubble",
        "Celery",
        "Grapes_untrained",
        "Soil_vinyard_develop",
        "Corn_senesced_green_weeds",
        "Lettuce_romaine_4wk",
        "Lettuce_romaine_5wk",
        "Lettuce_romaine_6wk",
        "Lettuce_romaine_7wk",
        "Vinyard_untrained",
        "Vinyard_vertical_trellis",
    ],
    "WH2": [
        "Strawberry",
        "Cowpea",
        "Soybean",
        "Sorghum",
        "Water spinach",
        "Watermelon",
        "Greens",
        "Trees",
        "Grass",
        "Red roof",
        "Gray roof",
        "Plastic",
        "Bare soil",
        "Road",
        "Bright object",
        "Water",
    ],
    "WH": [
        "Corn",
        "Cotton",
        "Sesame",
        "Broad-leaf soybean",
        "Narrow-leaf soybean",
        "Rice",
        "Water",
        "Roads and houses",
        "Mixed weed",
    ],
    "IP": [
        "Alfalfa",
        "Corn-notill",
        "Corn-mintill",
        "Corn",
        "Grass-pasture",
        "Grass-trees",
        "Grass-pasture-mowed",
        "Hay-windrowed",
        "Oats",
        "Soybean-notill",
        "Soybean-mintill",
        "Soybean-clean",
        "Wheat",
        "Woods",
        "Buildings-Grass-Trees-Drives",
        "Stone-Steel-Towers",
    ],
}


def _configure_ieee_style():
    # type: () -> None
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial"],
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 6.5,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _get_class_label(dataset, class_idx):
    # type: (str, int) -> str
    names = CLASS_NAMES.get(dataset)
    if names and 0 <= class_idx < len(names):
        return "C{}: {}".format(class_idx + 1, names[class_idx])
    return "Class {}".format(class_idx + 1)


def _get_discrete_colors(num_classes):
    # type: (int) -> List[Any]
    if num_classes <= 10:
        cmap = plt.get_cmap("tab10")
        return [cmap(i) for i in range(num_classes)]
    cmap = plt.get_cmap("tab20")
    return [cmap(i % 20) for i in range(num_classes)]


def _resolve_model_dir(results_dir, protocol, dataset, spc, pca_dim, model_name, seed):
    # type: (str, str, str, int, int, str, int) -> str
    return os.path.join(
        results_dir,
        protocol,
        "{}_spc{}_pca{}".format(dataset, spc, pca_dim),
        model_name,
        "seed_{}".format(seed),
    )


def _find_penultimate_layer(model):
    # type: (Model) -> tf.keras.layers.Layer
    for layer in model.layers:
        if layer.name == "fc_128":
            return layer
    dense_128 = [
        layer
        for layer in model.layers
        if isinstance(layer, tf.keras.layers.Dense) and int(getattr(layer, "units", -1)) == 128
    ]
    if dense_128:
        return dense_128[-1]
    raise ValueError("Could not locate Dense(128) penultimate layer in model.")


def _find_multiscale_layers(model):
    # type: (Model) -> Tuple[tf.keras.layers.Layer, tf.keras.layers.Layer, tf.keras.layers.Layer, tf.keras.layers.Layer]
    by_name = {layer.name: layer for layer in model.layers}
    required = ("conv2d_3x3_pool", "conv2d_5x5", "conv2d_ms_fused", "conv1d_ms_fused")
    if all(name in by_name for name in required):
        return tuple(by_name[name] for name in required)  # type: ignore

    # Positional fallback for models built without semantic layer names
    max2d = [l for l in model.layers if isinstance(l, tf.keras.layers.MaxPool2D)]
    conv2d = [l for l in model.layers if isinstance(l, tf.keras.layers.Conv2D)]
    adds = [l for l in model.layers if isinstance(l, tf.keras.layers.Add)]
    if len(max2d) >= 1 and len(conv2d) >= 2 and len(adds) >= 2:
        return (max2d[0], conv2d[1], adds[0], adds[1])

    raise ValueError("Could not locate MMcn multi-scale 2D/1D branches in model.")


def extract_penultimate_features(
    model_name,
    weights_path,
    X_padded,
    coords,
    window_size,
    pca_dim,
    num_classes,
    batch_size=512,
):
    # type: (str, str, np.ndarray, np.ndarray, int, int, int, int) -> np.ndarray
    tf.keras.backend.clear_session()
    model = create_model(model_name, S=window_size, L=pca_dim, output_units=num_classes)
    model.load_weights(weights_path)
    pen_layer = _find_penultimate_layer(model)
    feat_model = Model(inputs=model.input, outputs=pen_layer.output)

    seq = PatchSequence(
        X_padded=X_padded,
        coords=coords,
        window_size=window_size,
        labels_cat=None,
        batch_size=batch_size,
        shuffle=False,
        add_channel_dim=True,
    )
    feats = feat_model.predict(seq, verbose=0)
    del feat_model, model, seq
    tf.keras.backend.clear_session()
    gc.collect()
    return np.asarray(feats, dtype=np.float32)


def _subsample_stratified(test_coords, y_true, num_classes, max_per_class, seed):
    # type: (np.ndarray, np.ndarray, int, int, int) -> Tuple[np.ndarray, np.ndarray]
    rng = np.random.RandomState(seed)
    chosen = []
    for c in range(num_classes):
        idx_c = np.where(y_true == c)[0]
        if len(idx_c) == 0:
            continue
        if len(idx_c) > max_per_class:
            idx_c = rng.choice(idx_c, size=max_per_class, replace=False)
        chosen.append(np.sort(idx_c))
    all_idx = np.concatenate(chosen)
    return test_coords[all_idx], y_true[all_idx]


def plot_tsne_comparison(
    feature_panels,
    y_sub,
    dataset,
    protocol,
    spc,
    seed,
    out_dir,
):
    # type: (List[Tuple[str, np.ndarray]], np.ndarray, str, str, int, int, str) -> Tuple[str, str]
    _configure_ieee_style()
    num_panels = len(feature_panels)
    num_classes = int(y_sub.max()) + 1
    colors = _get_discrete_colors(num_classes)

    fig_w = 7.16 if num_panels > 1 else 4.2
    fig_h = 3.25
    fig, axes = plt.subplots(1, num_panels, figsize=(fig_w, fig_h), squeeze=False)

    perplexity = min(30.0, max(5.0, float(len(y_sub)) / 10.0))
    for ax_idx, (title_name, feats) in enumerate(feature_panels):
        ax = axes[0, ax_idx]
        tsne = TSNE(
            n_components=2,
            perplexity=perplexity,
            init="pca",
            learning_rate=200.0,
            random_state=seed,
        )
        emb = tsne.fit_transform(feats)
        sil = float(silhouette_score(feats, y_sub)) if len(np.unique(y_sub)) > 1 else 0.0

        for c in range(num_classes):
            mask = y_sub == c
            if not np.any(mask):
                continue
            ax.scatter(
                emb[mask, 0],
                emb[mask, 1],
                s=8,
                color=colors[c],
                alpha=0.78,
                edgecolors="none",
                label=_get_class_label(dataset, c),
            )
        ax.set_title("{} (Silhouette = {:.3f})".format(title_name, sil), pad=6)
        ax.set_xlabel("t-SNE Dim 1")
        if ax_idx == 0:
            ax.set_ylabel("t-SNE Dim 2")
        ax.grid(True, linestyle="--", linewidth=0.35, alpha=0.45)

    handles, labels_leg = axes[0, 0].get_legend_handles_labels()
    ncol = min(5, max(3, int(np.ceil(len(labels_leg) / 2.0))))
    fig.legend(
        handles,
        labels_leg,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=ncol,
        frameon=True,
        markerscale=1.6,
        handletextpad=0.3,
        columnspacing=0.8,
    )
    bottom_margin = 0.22 if len(labels_leg) <= 10 else 0.28
    fig.subplots_adjust(left=0.07, right=0.98, top=0.89, bottom=bottom_margin, wspace=0.20)

    os.makedirs(out_dir, exist_ok=True)
    stem = "tsne_{}_{}_spc{}_seed{}".format(dataset, protocol, spc, seed)
    png_path = os.path.join(out_dir, stem + ".png")
    pdf_path = os.path.join(out_dir, stem + ".pdf")
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    return png_path, pdf_path


def _choose_representative_samples(
    test_coords,
    y_true,
    y_pred,
    metrics,
    num_classes,
    sample_classes=None,
):
    # type: (np.ndarray, np.ndarray, Optional[np.ndarray], Optional[Dict[str, Any]], int, Optional[List[int]]) -> List[Tuple[int, np.ndarray]]
    if sample_classes:
        chosen_classes = [int(c) - 1 for c in sample_classes if 1 <= int(c) <= num_classes][:3]
    elif metrics and "per_class_acc" in metrics:
        accs = np.asarray(metrics["per_class_acc"], dtype=np.float64)
        ranked = np.argsort(-accs).tolist()
        chosen_classes = []
        for c in ranked:
            if np.any(y_true == c):
                chosen_classes.append(int(c))
            if len(chosen_classes) == 3:
                break
    else:
        avail = [c for c in range(num_classes) if np.any(y_true == c)]
        step = max(1, len(avail) // 3)
        chosen_classes = avail[::step][:3]

    samples = []
    for c in chosen_classes:
        if y_pred is not None:
            correct_idx = np.where((y_true == c) & (y_pred == c))[0]
        else:
            correct_idx = np.array([], dtype=np.int64)
        pool = correct_idx if len(correct_idx) > 0 else np.where(y_true == c)[0]
        if len(pool) > 0:
            pick = int(pool[len(pool) // 2])
            samples.append((c, test_coords[pick]))
    return samples


def _norm_01(arr):
    # type: (np.ndarray) -> np.ndarray
    mn = float(np.min(arr))
    mx = float(np.max(arr))
    if mx - mn < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - mn) / (mx - mn)).astype(np.float32)


def plot_multiscale_heatmaps(
    target_model,
    weights_path,
    X_padded,
    test_coords,
    y_true,
    y_pred,
    metrics,
    dataset,
    protocol,
    spc,
    pca_dim,
    window_size,
    num_classes,
    seed,
    out_dir,
    sample_classes=None,
):
    # type: (str, str, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[Dict[str, Any]], str, str, int, int, int, int, int, str, Optional[List[int]]) -> Tuple[str, str]
    _configure_ieee_style()
    samples = _choose_representative_samples(
        test_coords=test_coords,
        y_true=y_true,
        y_pred=y_pred,
        metrics=metrics,
        num_classes=num_classes,
        sample_classes=sample_classes,
    )
    if not samples:
        raise ValueError("No valid test samples found for multi-scale heatmap visualization.")

    coords_sel = np.vstack([coord for _, coord in samples]).astype(np.int64)
    patches = extract_patches_by_coords(X_padded, coords_sel, window_size, add_channel_dim=True)

    tf.keras.backend.clear_session()
    model = create_model(target_model, S=window_size, L=pca_dim, output_units=num_classes)
    model.load_weights(weights_path)
    l_2d3, l_2d5, l_2dfused, l_1dfused = _find_multiscale_layers(model)
    probe_model = Model(
        inputs=model.input,
        outputs=[l_2d3.output, l_2d5.output, l_2dfused.output, l_1dfused.output],
    )
    act_2d3, act_2d5, act_2dfused, act_1dfused = probe_model.predict(patches, verbose=0)
    del probe_model, model
    tf.keras.backend.clear_session()
    gc.collect()

    n_rows = len(samples)
    fig, axes = plt.subplots(n_rows, 5, figsize=(7.16, 1.55 * n_rows + 0.75), squeeze=False)
    col_titles = [
        "Input Patch\n(PC1-PC3)",
        "2D 3x3 Branch\n(Detail)",
        "2D 5x5 Branch\n(Context)",
        "2D Multi-Scale\nFused",
        "1D Multi-Scale\nFused",
    ]

    for row_idx, (cls_idx, coord) in enumerate(samples):
        # Col 0: false color PC1-PC3
        rgb = np.stack(
            [
                _norm_01(patches[row_idx, :, :, 0, 0]),
                _norm_01(patches[row_idx, :, :, 1, 0]),
                _norm_01(patches[row_idx, :, :, 2, 0]),
            ],
            axis=-1,
        )
        axes[row_idx, 0].imshow(rgb)
        axes[row_idx, 0].set_ylabel(
            "{}\n({}, {})".format(_get_class_label(dataset, cls_idx), int(coord[0]), int(coord[1])),
            fontsize=7.5,
        )

        # Cols 1-3: mean activation across channels
        m_3 = _norm_01(np.mean(act_2d3[row_idx], axis=-1))
        m_5 = _norm_01(np.mean(act_2d5[row_idx], axis=-1))
        m_f = _norm_01(np.mean(act_2dfused[row_idx], axis=-1))
        for col_idx, fmap in enumerate((m_3, m_5, m_f), start=1):
            axes[row_idx, col_idx].imshow(fmap, cmap="inferno", vmin=0.0, vmax=1.0)

        # Col 4: 1D fused response map (steps x channels)
        m_1d = _norm_01(act_1dfused[row_idx].T)
        axes[row_idx, 4].imshow(m_1d, cmap="viridis", aspect="auto", vmin=0.0, vmax=1.0)

        for col_idx in range(5):
            ax = axes[row_idx, col_idx]
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], pad=5)

    fig.subplots_adjust(left=0.11, right=0.98, top=0.86, bottom=0.04, wspace=0.14, hspace=0.14)
    os.makedirs(out_dir, exist_ok=True)
    stem = "multiscale_heatmaps_{}_{}_spc{}_seed{}".format(dataset, protocol, spc, seed)
    png_path = os.path.join(out_dir, stem + ".png")
    pdf_path = os.path.join(out_dir, stem + ".pdf")
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    return png_path, pdf_path


def build_arg_parser():
    # type: () -> argparse.ArgumentParser
    parser = argparse.ArgumentParser(description="Visualize t-SNE and multi-scale branch activations.")
    parser.add_argument("--dataset", type=str, default="PU", choices=sorted(list(DATASET_INFO.keys())))
    parser.add_argument("--protocol", type=str, default="strict_disjoint_trainpca", choices=list(VALID_PROTOCOLS))
    parser.add_argument("--spc", type=int, default=5)
    parser.add_argument("--pca_dim", type=int, default=None)
    parser.add_argument("--window_size", type=int, default=25)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--splits_dir", type=str, default="splits")
    parser.add_argument("--out_dir", type=str, default=os.path.join("results", "figures"))
    parser.add_argument("--baseline_model", type=str, default="321D_CNN")
    parser.add_argument("--target_model", type=str, default="MMcn")
    parser.add_argument("--max_tsne_per_class", type=int, default=200)
    parser.add_argument("--sample_classes", type=int, nargs="*", default=None)
    return parser


def main(argv=None):
    # type: (Optional[List[str]]) -> None
    args = build_arg_parser().parse_args(argv)
    configure_gpu_memory_growth()

    pca_dim = args.pca_dim if args.pca_dim is not None else (30 if args.dataset == "IP" else 15)
    target_dir = _resolve_model_dir(
        args.results_dir, args.protocol, args.dataset, args.spc, pca_dim, args.target_model, args.seed
    )
    target_weights = os.path.join(target_dir, "best_weights.h5")
    if not os.path.isfile(target_weights):
        raise FileNotFoundError("Target model weights not found: {}".format(target_weights))

    X_raw, labels = loadData(args.dataset, data_dir=args.data_dir)
    num_classes = get_num_classes(labels)

    pca_npz = os.path.join(target_dir, "pca_params.npz")
    if not os.path.isfile(pca_npz):
        pca_npz = os.path.join(
            args.splits_dir,
            args.protocol,
            "{}_spc{}".format(args.dataset, args.spc),
            "seed_{}".format(args.seed),
            "pca_params_d{}.npz".format(pca_dim),
        )
    if not os.path.isfile(pca_npz):
        raise FileNotFoundError("Saved pca_params.npz not found at {}.".format(pca_npz))

    X_pca = apply_saved_pca(X_raw, pca_npz)
    X_padded = pad_cube(X_pca, args.window_size)
    del X_pca, X_raw

    test_coords_path = os.path.join(target_dir, "test_coords.npy")
    if not os.path.isfile(test_coords_path):
        test_coords_path = os.path.join(
            args.splits_dir,
            args.protocol,
            "{}_spc{}".format(args.dataset, args.spc),
            "seed_{}".format(args.seed),
            "test_coords.npy",
        )
    test_coords = np.load(test_coords_path).astype(np.int64)
    y_true = labels[test_coords[:, 0], test_coords[:, 1]].astype(np.int64) - 1

    y_pred_path = os.path.join(target_dir, "y_pred.npy")
    y_pred = np.load(y_pred_path).astype(np.int64) if os.path.isfile(y_pred_path) else None

    metrics_path = os.path.join(target_dir, "metrics.json")
    metrics = None
    if os.path.isfile(metrics_path):
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)

    # 1. t-SNE comparison
    coords_sub, y_sub = _subsample_stratified(
        test_coords=test_coords,
        y_true=y_true,
        num_classes=num_classes,
        max_per_class=args.max_tsne_per_class,
        seed=args.seed,
    )

    feature_panels = []
    base_dir = _resolve_model_dir(
        args.results_dir, args.protocol, args.dataset, args.spc, pca_dim, args.baseline_model, args.seed
    )
    base_weights = os.path.join(base_dir, "best_weights.h5")
    if os.path.isfile(base_weights):
        base_feats = extract_penultimate_features(
            model_name=args.baseline_model,
            weights_path=base_weights,
            X_padded=X_padded,
            coords=coords_sub,
            window_size=args.window_size,
            pca_dim=pca_dim,
            num_classes=num_classes,
        )
        feature_panels.append((args.baseline_model, base_feats))
    else:
        print(
            "[Visualize] Warning: baseline weights not found at {}; rendering single-panel {} t-SNE.".format(
                base_weights, args.target_model
            )
        )

    target_feats = extract_penultimate_features(
        model_name=args.target_model,
        weights_path=target_weights,
        X_padded=X_padded,
        coords=coords_sub,
        window_size=args.window_size,
        pca_dim=pca_dim,
        num_classes=num_classes,
    )
    feature_panels.append((args.target_model, target_feats))

    tsne_png, tsne_pdf = plot_tsne_comparison(
        feature_panels=feature_panels,
        y_sub=y_sub,
        dataset=args.dataset,
        protocol=args.protocol,
        spc=args.spc,
        seed=args.seed,
        out_dir=args.out_dir,
    )
    print("[Visualize] Saved t-SNE figure: {}, {}".format(tsne_png, tsne_pdf))

    # 2. Multi-scale response heatmaps (MMcn)
    hm_png, hm_pdf = plot_multiscale_heatmaps(
        target_model=args.target_model,
        weights_path=target_weights,
        X_padded=X_padded,
        test_coords=test_coords,
        y_true=y_true,
        y_pred=y_pred,
        metrics=metrics,
        dataset=args.dataset,
        protocol=args.protocol,
        spc=args.spc,
        pca_dim=pca_dim,
        window_size=args.window_size,
        num_classes=num_classes,
        seed=args.seed,
        out_dir=args.out_dir,
        sample_classes=args.sample_classes,
    )
    print("[Visualize] Saved multi-scale heatmap figure: {}, {}".format(hm_png, hm_pdf))


if __name__ == "__main__":
    main()
