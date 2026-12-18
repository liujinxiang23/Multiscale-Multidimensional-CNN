"""Data loading, leakage-free splitting, PCA fitting, and memory-safe patch slicing."""

import json
import os
from typing import Any, Dict, List, Optional, Tuple

from exp_core import ensure_conda_dll_path

ensure_conda_dll_path()

import numpy as np
import scipy.io as sio
from scipy.ndimage import maximum_filter1d
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import Sequence


DATASET_INFO = {
    "IP": (
        "Indian_pines_corrected.mat",
        "indian_pines_corrected",
        "Indian_pines_gt.mat",
        "indian_pines_gt",
    ),
    "SA": (
        "Salinas_corrected.mat",
        "salinas_corrected",
        "Salinas_gt.mat",
        "salinas_gt",
    ),
    "PU": (
        "PaviaU.mat",
        "paviaU",
        "PaviaU_gt.mat",
        "paviaU_gt",
    ),
    "WH": (
        "WHU_Hi_LongKou.mat",
        "WHU_Hi_LongKou",
        "WHU_Hi_LongKou_gt.mat",
        "WHU_Hi_LongKou_gt",
    ),
    "WH2": (
        "WHU_Hi_HanChuan.mat",
        "WHU_Hi_HanChuan",
        "WHU_Hi_HanChuan_gt.mat",
        "WHU_Hi_HanChuan_gt",
    ),
}

VALID_PROTOCOLS = (
    "random_balanced",
    "random_proportional",
    "strict_disjoint_trainpca",
)


def _resolve_data_dir(data_dir=None):
    # type: (Optional[str]) -> str
    if data_dir is not None:
        if not os.path.isdir(data_dir):
            raise FileNotFoundError("Specified data_dir does not exist: {}".format(data_dir))
        return data_dir

    candidate_module = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data"))
    if os.path.isdir(candidate_module):
        return candidate_module

    candidate_cwd = os.path.abspath(os.path.join(os.getcwd(), "..", "data"))
    if os.path.isdir(candidate_cwd):
        return candidate_cwd

    raise FileNotFoundError(
        "Could not locate data directory. Checked '{}' and '{}'.".format(
            candidate_module, candidate_cwd
        )
    )


def loadData(name, data_dir=None):
    # type: (str, Optional[str]) -> Tuple[np.ndarray, np.ndarray]
    """Load hyperspectral cube and ground-truth label map matching original dataset keys."""
    if name not in DATASET_INFO:
        raise ValueError(
            "Unknown dataset '{}'. Supported datasets: {}".format(name, list(DATASET_INFO.keys()))
        )

    resolved_dir = _resolve_data_dir(data_dir)
    data_file, data_key, gt_file, gt_key = DATASET_INFO[name]
    data_path = os.path.join(resolved_dir, data_file)
    gt_path = os.path.join(resolved_dir, gt_file)

    if not os.path.isfile(data_path):
        raise FileNotFoundError("Dataset file not found: {}".format(data_path))
    if not os.path.isfile(gt_path):
        raise FileNotFoundError("Ground-truth file not found: {}".format(gt_path))

    data = sio.loadmat(data_path)[data_key]
    labels = sio.loadmat(gt_path)[gt_key]
    return data, labels


def get_num_classes(labels):
    # type: (np.ndarray) -> int
    """Return number of foreground classes (labels > 0)."""
    return int(np.unique(labels[labels > 0]).size)


def compute_patch_coverage_mask(coords, image_shape, window_size):
    # type: (np.ndarray, Tuple[int, int], int) -> np.ndarray
    """Return boolean (H, W) mask of pixels covered by window_size x window_size patches."""
    if window_size <= 0 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer, got {}".format(window_size))

    h, w = int(image_shape[0]), int(image_shape[1])
    mask = np.zeros((h, w), dtype=np.uint8)
    coords_arr = np.asarray(coords, dtype=np.int64)
    if coords_arr.size == 0:
        return mask.astype(bool)

    if coords_arr.ndim != 2 or coords_arr.shape[1] != 2:
        raise ValueError("coords must have shape (N, 2), got {}".format(coords_arr.shape))

    rs = coords_arr[:, 0]
    cs = coords_arr[:, 1]
    if np.any(rs < 0) or np.any(rs >= h) or np.any(cs < 0) or np.any(cs >= w):
        raise ValueError("coords contain out-of-bounds indices for image_shape={}".format(image_shape))

    mask[rs, cs] = 1
    if window_size > 1:
        mask = maximum_filter1d(mask, size=window_size, axis=0, mode="constant", cval=0)
        mask = maximum_filter1d(mask, size=window_size, axis=1, mode="constant", cval=0)
    return mask > 0


def _build_per_class_counts(labels, train_coords, test_coords):
    # type: (np.ndarray, np.ndarray, np.ndarray) -> Tuple[Dict[str, int], Dict[str, int]]
    classes = sorted(int(c) for c in np.unique(labels[labels > 0]))
    tr_labels = labels[train_coords[:, 0], train_coords[:, 1]] if len(train_coords) > 0 else np.array([], dtype=np.int64)
    te_labels = labels[test_coords[:, 0], test_coords[:, 1]] if len(test_coords) > 0 else np.array([], dtype=np.int64)

    per_class_train = {}
    per_class_test = {}
    for c in classes:
        per_class_train[str(c)] = int(np.count_nonzero(tr_labels == c))
        per_class_test[str(c)] = int(np.count_nonzero(te_labels == c))
    return per_class_train, per_class_test


def _select_compact_cluster(coords_c, anchor, spc, rng):
    # type: (np.ndarray, np.ndarray, int, np.random.RandomState) -> np.ndarray
    """Select spc pixels from coords_c tightly clustered around anchor."""
    diffs = np.abs(coords_c - anchor[None, :])
    cheb = diffs.max(axis=1).astype(np.float64)
    l2 = np.sqrt((diffs.astype(np.float64) ** 2).sum(axis=1))
    scores = cheb + 1e-4 * l2
    k_pool = min(len(coords_c), max(spc, min(2 * spc + 4, 25)))
    nearest_idx = np.argpartition(scores, k_pool - 1)[:k_pool]
    nearest_idx = nearest_idx[np.argsort(scores[nearest_idx])]

    if k_pool == spc:
        chosen_idx = nearest_idx
    else:
        # Keep the anchor (closest point) and sample remaining spc - 1 from the compact pool.
        anchor_local = nearest_idx[0:1]
        rest_pool = nearest_idx[1:]
        picked_rest = rng.choice(rest_pool, size=spc - 1, replace=False)
        chosen_idx = np.concatenate([anchor_local, picked_rest])
    return coords_c[chosen_idx]


def _mark_exclusion_zone(excluded, coords, window_size):
    # type: (np.ndarray, np.ndarray, int) -> None
    h, w = excluded.shape
    buf = window_size - 1
    for rt, ct in coords:
        r0 = max(0, int(rt) - buf)
        r1 = min(h, int(rt) + buf + 1)
        c0 = max(0, int(ct) - buf)
        c1 = min(w, int(ct) + buf + 1)
        excluded[r0:r1, c0:c1] = True


def _make_strict_disjoint_split(labels, spc, window_size, seed):
    # type: (np.ndarray, int, int, int) -> Tuple[np.ndarray, np.ndarray]
    h, w = labels.shape
    classes = sorted(int(c) for c in np.unique(labels[labels > 0]))

    coords_by_class = {}
    class_order_keys = []
    for c in classes:
        cc = np.argwhere(labels == c).astype(np.int64)
        if len(cc) <= spc:
            raise ValueError(
                "Class {} has only {} labeled pixels, cannot sample spc={} with test pixels left.".format(
                    c, len(cc), spc
                )
            )
        r_span = int(cc[:, 0].max() - cc[:, 0].min())
        c_span = int(cc[:, 1].max() - cc[:, 1].min())
        max_span = max(r_span, c_span)
        if max_span < window_size:
            raise ValueError(
                "Strict disjoint split with window_size={} is mathematically infeasible: "
                "class {} has spatial span ({}x{}), max span={} < window_size={}.".format(
                    window_size, c, r_span + 1, c_span + 1, max_span, window_size
                )
            )
        coords_by_class[c] = cc
        class_order_keys.append((max_span, len(cc), c))

    # Place smaller / narrower classes first so wide classes do not starve them.
    class_order_keys.sort()
    ordered_classes = [item[2] for item in class_order_keys]

    buf = window_size - 1
    max_attempts = 10
    last_error = "unknown failure"

    for attempt in range(max_attempts):
        rng = np.random.RandomState(seed + 10007 * attempt)
        # Build evaluation subsample for fast cost scoring.
        eval_coords = {}
        for c in classes:
            cc = coords_by_class[c]
            if len(cc) <= 2000:
                eval_coords[c] = cc
            else:
                idx = rng.choice(len(cc), size=2000, replace=False)
                eval_coords[c] = cc[idx]

        excluded = np.zeros((h, w), dtype=bool)
        train_by_class = {}
        attempt_failed = False

        for c in ordered_classes:
            cc = coords_by_class[c]
            # Construct diverse candidate anchors: spatial extremes + random points.
            extreme_indices = [
                int(np.argmin(cc[:, 0])),
                int(np.argmax(cc[:, 0])),
                int(np.argmin(cc[:, 1])),
                int(np.argmax(cc[:, 1])),
                int(np.argmin(cc[:, 0] + cc[:, 1])),
                int(np.argmax(cc[:, 0] + cc[:, 1])),
                int(np.argmin(cc[:, 0] - cc[:, 1])),
                int(np.argmax(cc[:, 0] - cc[:, 1])),
            ]
            n_rand = min(len(cc), 56)
            rand_indices = rng.choice(len(cc), size=n_rand, replace=False).tolist()
            anchor_indices = list(dict.fromkeys(extreme_indices + rand_indices))

            # Precompute current already-excluded fractions on eval_coords for all classes.
            base_excl_masks = {}
            for k in classes:
                ek = eval_coords[k]
                base_excl_masks[k] = excluded[ek[:, 0], ek[:, 1]]

            candidates = []
            for a_idx in anchor_indices:
                anchor = cc[a_idx]
                cluster = _select_compact_cluster(cc, anchor, spc, rng)
                # Ensure cluster itself doesn't cover all of its own class or other classes.
                new_loss_sum = 0.0
                max_total_frac = 0.0
                min_rem_frac = 1.0
                zero_rem = False

                for k in classes:
                    ek = eval_coords[k]
                    # Check distance <= buf to any pixel in cluster.
                    # cluster shape: (spc, 2), ek shape: (M, 2)
                    cheb_dist = np.max(np.abs(ek[:, None, :] - cluster[None, :, :]), axis=2)
                    newly_hit = np.any(cheb_dist <= buf, axis=1)
                    total_hit = base_excl_masks[k] | newly_hit
                    n_total_eval = float(len(ek))
                    new_frac = float(np.count_nonzero(newly_hit & (~base_excl_masks[k]))) / n_total_eval
                    total_frac = float(np.count_nonzero(total_hit)) / n_total_eval
                    rem_count = int(len(ek) - np.count_nonzero(total_hit))
                    rem_frac = 1.0 - total_frac

                    if rem_count < 1:
                        zero_rem = True
                        break

                    new_loss_sum += new_frac
                    if total_frac > max_total_frac:
                        max_total_frac = total_frac
                    if rem_frac < min_rem_frac:
                        min_rem_frac = rem_frac

                if zero_rem:
                    continue

                cost = new_loss_sum + 2.0 * max_total_frac
                candidates.append((min_rem_frac, cost, cluster))

            if not candidates:
                attempt_failed = True
                last_error = "No valid anchor left >= 1 remaining eval pixel for class {} (attempt {}).".format(
                    c, attempt
                )
                break

            # Progressive feasibility thresholds for remaining test fraction.
            valid = [item for item in candidates if item[0] >= 0.20]
            if not valid:
                valid = [item for item in candidates if item[0] >= 0.10]
            if not valid:
                valid = [item for item in candidates if item[0] >= 0.02]
            if not valid:
                valid = candidates

            valid.sort(key=lambda x: x[1])
            top_k = max(1, min(len(valid), max(6, int(0.30 * len(valid)))))
            chosen_idx = int(rng.randint(0, top_k))
            chosen_cluster = valid[chosen_idx][2]

            train_by_class[c] = chosen_cluster
            _mark_exclusion_zone(excluded, chosen_cluster, window_size)

        if attempt_failed:
            continue

        train_coords = np.vstack([train_by_class[c] for c in classes]).astype(np.int64)
        test_mask = (labels > 0) & (~excluded)
        test_coords = np.argwhere(test_mask).astype(np.int64)

        # Final exact check over ALL ground-truth pixels (not just eval subsample).
        per_tr, per_te = _build_per_class_counts(labels, train_coords, test_coords)
        empty_classes = [k for k, v in per_te.items() if v <= 0]
        if empty_classes:
            last_error = "Exact check found 0 test pixels for classes {} (attempt {}).".format(
                empty_classes, attempt
            )
            continue

        return train_coords, test_coords

    raise RuntimeError(
        "Failed to construct strict_disjoint_trainpca split after {} attempts: {}".format(
            max_attempts, last_error
        )
    )


def make_splits(labels, protocol, spc, window_size, seed):
    # type: (np.ndarray, str, int, int, int) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]
    """Generate train/test coordinate splits under the specified sampling protocol."""
    if protocol not in VALID_PROTOCOLS:
        raise ValueError(
            "Invalid protocol '{}'. Must be one of {}.".format(protocol, VALID_PROTOCOLS)
        )
    if window_size <= 0 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer, got {}".format(window_size))
    if spc <= 0:
        raise ValueError("spc must be positive, got {}".format(spc))

    classes = sorted(int(c) for c in np.unique(labels[labels > 0]))
    if not classes:
        raise ValueError("No labeled pixels (labels > 0) found.")

    if protocol == "random_balanced":
        rng = np.random.RandomState(seed)
        train_parts = []
        test_parts = []
        for c in classes:
            cc = np.argwhere(labels == c).astype(np.int64)
            if len(cc) <= spc:
                raise ValueError(
                    "Class {} has {} pixels, cannot sample spc={} with test pixels left.".format(
                        c, len(cc), spc
                    )
                )
            perm = rng.permutation(len(cc))
            train_parts.append(cc[perm[:spc]])
            test_parts.append(cc[perm[spc:]])
        train_coords = np.vstack(train_parts).astype(np.int64)
        test_coords = np.vstack(test_parts).astype(np.int64)

    elif protocol == "random_proportional":
        all_coords = np.argwhere(labels > 0).astype(np.int64)
        all_y = labels[all_coords[:, 0], all_coords[:, 1]].astype(np.int64)
        total_train = int(spc * len(classes))
        train_coords, test_coords = train_test_split(
            all_coords,
            train_size=total_train,
            random_state=seed,
            stratify=all_y,
        )
        train_coords = train_coords.astype(np.int64)
        test_coords = test_coords.astype(np.int64)

    else:
        train_coords, test_coords = _make_strict_disjoint_split(
            labels=labels, spc=spc, window_size=window_size, seed=seed
        )

    per_class_train, per_class_test = _build_per_class_counts(labels, train_coords, test_coords)
    meta = {
        "protocol": protocol,
        "spc": int(spc),
        "window_size": int(window_size),
        "seed": int(seed),
        "num_classes": int(len(classes)),
        "n_train": int(len(train_coords)),
        "n_test": int(len(test_coords)),
        "per_class_train": per_class_train,
        "per_class_test": per_class_test,
    }
    return train_coords, test_coords, meta


def print_split_summary(dataset, meta):
    # type: (str, Dict[str, Any]) -> None
    print(
        "[Split Summary] dataset={} protocol={} spc={} window_size={} seed={} "
        "n_train={} n_test={}".format(
            dataset,
            meta["protocol"],
            meta["spc"],
            meta["window_size"],
            meta["seed"],
            meta["n_train"],
            meta["n_test"],
        )
    )
    per_tr = meta["per_class_train"]
    per_te = meta["per_class_test"]
    rows = []
    for k in sorted(per_tr.keys(), key=lambda x: int(x)):
        rows.append("c{}: {}/{}".format(k, per_tr[k], per_te[k]))
    print("  Per-class (train/test): " + ", ".join(rows))


def load_or_create_splits(
    dataset,
    labels,
    protocol,
    spc,
    window_size,
    seed,
    splits_root="splits",
    overwrite=False,
):
    # type: (str, np.ndarray, str, int, int, int, str, bool) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any], str]
    """Load persisted coordinate splits or create and save them under splits/."""
    split_dir = os.path.join(splits_root, protocol, "{}_spc{}".format(dataset, spc), "seed_{}".format(seed))
    tr_path = os.path.join(split_dir, "train_coords.npy")
    te_path = os.path.join(split_dir, "test_coords.npy")
    meta_path = os.path.join(split_dir, "split_meta.json")

    if (not overwrite) and os.path.isfile(tr_path) and os.path.isfile(te_path) and os.path.isfile(meta_path):
        train_coords = np.load(tr_path).astype(np.int64)
        test_coords = np.load(te_path).astype(np.int64)
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if int(meta.get("window_size", -1)) == int(window_size):
            print("[Splits] Loaded cached splits from {}".format(split_dir))
            print_split_summary(dataset, meta)
            return train_coords, test_coords, meta, split_dir

    train_coords, test_coords, meta = make_splits(
        labels=labels,
        protocol=protocol,
        spc=spc,
        window_size=window_size,
        seed=seed,
    )
    os.makedirs(split_dir, exist_ok=True)
    np.save(tr_path, train_coords)
    np.save(te_path, test_coords)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("[Splits] Saved new splits to {}".format(split_dir))
    print_split_summary(dataset, meta)
    return train_coords, test_coords, meta, split_dir


def verify_no_leakage(train_coords, test_coords, pca_fit_coords, image_shape, window_size):
    # type: (np.ndarray, np.ndarray, np.ndarray, Tuple[int, int], int) -> None
    """Assert zero spatial overlap between train/PCA pixels and all test patch pixels."""
    train_patch_mask = compute_patch_coverage_mask(train_coords, image_shape, window_size)
    test_patch_mask = compute_patch_coverage_mask(test_coords, image_shape, window_size)

    tr_te_overlap = int(np.count_nonzero(train_patch_mask & test_patch_mask))
    assert tr_te_overlap == 0, (
        "LEAKAGE DETECTED: train_patch_coverage ∩ test_patch_coverage has {} overlapping pixels!".format(
            tr_te_overlap
        )
    )

    h, w = int(image_shape[0]), int(image_shape[1])
    pca_arr = np.asarray(pca_fit_coords, dtype=np.int64)
    if pca_arr.ndim != 2 or pca_arr.shape[1] != 2 or len(pca_arr) == 0:
        raise AssertionError("pca_fit_coords must be a non-empty (N, 2) array.")

    pca_fit_mask = np.zeros((h, w), dtype=bool)
    pca_fit_mask[pca_arr[:, 0], pca_arr[:, 1]] = True
    pca_te_overlap = int(np.count_nonzero(pca_fit_mask & test_patch_mask))
    assert pca_te_overlap == 0, (
        "LEAKAGE DETECTED: pca_fit_coords ∩ test_patch_coverage has {} overlapping pixels!".format(
            pca_te_overlap
        )
    )

    print(
        "[verify_no_leakage] PASSED: train_patch ∩ test_patch = 0, pca_fit ∩ test_patch = 0 "
        "(train_patch_px={}, test_patch_px={}, pca_fit_px={})".format(
            int(np.count_nonzero(train_patch_mask)),
            int(np.count_nonzero(test_patch_mask)),
            int(np.count_nonzero(pca_fit_mask)),
        )
    )


def _transform_cube_chunked(X_raw, pca, row_chunk_size=256):
    # type: (np.ndarray, PCA, int) -> np.ndarray
    h, w, b = X_raw.shape
    n_comp = int(pca.n_components_)
    X_pca = np.empty((h, w, n_comp), dtype=np.float32)
    for r0 in range(0, h, row_chunk_size):
        r1 = min(h, r0 + row_chunk_size)
        block = X_raw[r0:r1, :, :].reshape(-1, b)
        transformed = pca.transform(block).astype(np.float32, copy=False)
        X_pca[r0:r1, :, :] = transformed.reshape(r1 - r0, w, n_comp)
    return X_pca


def fit_transform_pca(
    X_raw,
    train_coords,
    test_coords,
    window_size,
    n_components,
    protocol,
    seed=2024,
    pca_fit_mode="train_patches",
):
    # type: (np.ndarray, np.ndarray, np.ndarray, int, int, str, int, str) -> Tuple[np.ndarray, PCA, Optional[np.ndarray], Dict[str, Any]]
    """Fit whitened PCA according to protocol and transform the HSI cube into float32."""
    if protocol not in VALID_PROTOCOLS:
        raise ValueError("Invalid protocol '{}'.".format(protocol))

    h, w, b = X_raw.shape
    pca = PCA(n_components=int(n_components), whiten=True, random_state=int(seed))

    if protocol in ("random_balanced", "random_proportional"):
        pca.fit(X_raw.reshape(-1, b))
        X_pca = _transform_cube_chunked(X_raw, pca)
        pca_info = {
            "pca_fit_source": "full_image",
            "n_pca_fit_samples": int(h * w),
        }
        return X_pca, pca, None, pca_info

    # strict_disjoint_trainpca: use all disjoint training-region pixels (zero overlap with test patches)
    # so whitened PCA covariance estimation is numerically stable even for small spc (e.g. spc=5).
    train_patch_mask = compute_patch_coverage_mask(train_coords, (h, w), window_size)
    test_patch_mask = compute_patch_coverage_mask(test_coords, (h, w), window_size)
    min_stable_samples = max(int(n_components) + 1, 2 * int(n_components))

    if pca_fit_mode == "train_patches":
        safe_mask = train_patch_mask & (~test_patch_mask)
        if int(np.count_nonzero(safe_mask)) >= min_stable_samples:
            pca_fit_coords = np.argwhere(safe_mask).astype(np.int64)
            fit_source = "disjoint_train_patches"
        else:
            fallback_mask = ~test_patch_mask
            pca_fit_coords = np.argwhere(fallback_mask).astype(np.int64)
            fit_source = "disjoint_non_test_region"
            print(
                "[PCA] Train patch coverage ({}) < min_stable_samples ({}); "
                "falling back to {} non-test pixels.".format(
                    int(np.count_nonzero(safe_mask)), min_stable_samples, len(pca_fit_coords)
                )
            )
    elif pca_fit_mode == "non_test":
        pca_fit_coords = np.argwhere(~test_patch_mask).astype(np.int64)
        fit_source = "disjoint_non_test_region"
    elif pca_fit_mode == "train_coords":
        pca_fit_coords = np.asarray(train_coords, dtype=np.int64)
        fit_source = "train_coords_only"
    else:
        raise ValueError(
            "Invalid pca_fit_mode '{}'. Expected 'train_patches', 'non_test', or 'train_coords'.".format(
                pca_fit_mode
            )
        )

    if len(pca_fit_coords) < n_components:
        raise ValueError(
            "Insufficient disjoint training pixels ({}) to fit PCA with n_components={}.".format(
                len(pca_fit_coords), n_components
            )
        )

    print(
        "[PCA] protocol={} mode={} source={} n_fit_samples={}".format(
            protocol, pca_fit_mode, fit_source, len(pca_fit_coords)
        )
    )
    verify_no_leakage(train_coords, test_coords, pca_fit_coords, (h, w), window_size)

    X_fit = X_raw[pca_fit_coords[:, 0], pca_fit_coords[:, 1]]
    pca.fit(X_fit)
    X_pca = _transform_cube_chunked(X_raw, pca)
    pca_info = {
        "pca_fit_source": fit_source,
        "n_pca_fit_samples": int(len(pca_fit_coords)),
    }
    return X_pca, pca, pca_fit_coords, pca_info


def save_pca_params(filepath, pca, extra_meta=None):
    # type: (str, PCA, Optional[Dict[str, Any]]) -> None
    """Persist fitted PCA parameters for reproducible downstream evaluation."""
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    payload = {
        "mean_": np.asarray(pca.mean_, dtype=np.float64),
        "components_": np.asarray(pca.components_, dtype=np.float64),
        "explained_variance_": np.asarray(pca.explained_variance_, dtype=np.float64),
        "explained_variance_ratio_": np.asarray(pca.explained_variance_ratio_, dtype=np.float64),
        "whiten": np.array(bool(pca.whiten)),
        "n_components": np.array(int(pca.n_components_)),
    }
    if extra_meta:
        for k, v in extra_meta.items():
            payload["meta_{}".format(k)] = np.array(v)
    np.savez(filepath, **payload)


def apply_saved_pca(X_raw, npz_path, row_chunk_size=256):
    # type: (np.ndarray, str, int) -> np.ndarray
    """Transform raw HSI cube using saved pca_params.npz (exact match to sklearn whitened PCA)."""
    params = np.load(npz_path, allow_pickle=False)
    mean_ = params["mean_"]
    components_ = params["components_"]
    explained_variance_ = params["explained_variance_"]
    whiten = bool(params["whiten"])
    n_comp = int(params["n_components"])

    h, w, b = X_raw.shape
    X_pca = np.empty((h, w, n_comp), dtype=np.float32)
    scale = np.sqrt(explained_variance_) if whiten else None

    for r0 in range(0, h, row_chunk_size):
        r1 = min(h, r0 + row_chunk_size)
        block = X_raw[r0:r1, :, :].reshape(-1, b).astype(np.float64, copy=False)
        centered = block - mean_
        proj = np.dot(centered, components_.T)
        if scale is not None:
            proj = proj / scale
        X_pca[r0:r1, :, :] = proj.astype(np.float32, copy=False).reshape(r1 - r0, w, n_comp)
    return X_pca


def pad_cube(X_pca, window_size):
    # type: (np.ndarray, int) -> np.ndarray
    """Zero-pad (H, W, D) cube symmetrically by margin=(window_size-1)//2 in float32."""
    if window_size <= 0 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer, got {}".format(window_size))
    margin = (window_size - 1) // 2
    h, w, d = X_pca.shape
    padded = np.zeros((h + 2 * margin, w + 2 * margin, d), dtype=np.float32)
    padded[margin : margin + h, margin : margin + w, :] = X_pca.astype(np.float32, copy=False)
    return padded


def extract_patches_by_coords(X_padded, coords, window_size, add_channel_dim=True):
    # type: (np.ndarray, np.ndarray, int, bool) -> np.ndarray
    """Slice patches on demand for a batch of (row, col) centers without allocating full-image patches."""
    coords_arr = np.asarray(coords, dtype=np.int64)
    n = len(coords_arr)
    d = X_padded.shape[2]
    patches = np.empty((n, window_size, window_size, d), dtype=np.float32)
    for i in range(n):
        r = int(coords_arr[i, 0])
        c = int(coords_arr[i, 1])
        patches[i] = X_padded[r : r + window_size, c : c + window_size, :]
    if add_channel_dim:
        patches = patches[..., np.newaxis]
    return patches


class PatchSequence(Sequence):
    """Memory-safe Keras Sequence slicing patches on the fly by coordinates."""

    def __init__(
        self,
        X_padded,
        coords,
        window_size,
        labels_cat=None,
        batch_size=256,
        shuffle=False,
        seed=None,
        add_channel_dim=True,
    ):
        # type: (np.ndarray, np.ndarray, int, Optional[np.ndarray], int, bool, Optional[int], bool) -> None
        self.X_padded = X_padded
        self.coords = np.asarray(coords, dtype=np.int64)
        self.window_size = int(window_size)
        self.labels_cat = labels_cat
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.add_channel_dim = bool(add_channel_dim)
        self.rng = np.random.RandomState(seed) if seed is not None else np.random.RandomState(0)
        self.indices = np.arange(len(self.coords), dtype=np.int64)
        if self.shuffle:
            self.rng.shuffle(self.indices)

    def __len__(self):
        # type: () -> int
        return int(np.ceil(len(self.coords) / float(self.batch_size)))

    def __getitem__(self, idx):
        # type: (int) -> Any
        start = idx * self.batch_size
        end = min((idx + 1) * self.batch_size, len(self.coords))
        batch_idx = self.indices[start:end]
        X_batch = extract_patches_by_coords(
            self.X_padded,
            self.coords[batch_idx],
            self.window_size,
            add_channel_dim=self.add_channel_dim,
        )
        if self.labels_cat is not None:
            return X_batch, self.labels_cat[batch_idx]
        return X_batch

    def on_epoch_end(self):
        # type: () -> None
        if self.shuffle:
            self.rng.shuffle(self.indices)
