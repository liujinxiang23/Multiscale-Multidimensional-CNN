"""Model architectures, ablation variants, and optimizer helpers."""

from typing import Callable, Dict, Optional

from exp_core import ensure_conda_dll_path

ensure_conda_dll_path()

import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.layers import (
    Conv1D,
    Conv2D,
    Conv3D,
    Dense,
    Dropout,
    Flatten,
    Input,
    MaxPool1D,
    MaxPool2D,
    MaxPool3D,
    Reshape,
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

from exp_core.baselines_sota import build_spectralformer, build_ssftt


def _validate_dims(S, L, min_L, min_S, model_name):
    # type: (int, int, int, int, str) -> None
    if int(L) < int(min_L):
        raise ValueError(
            "{} requires spectral/PCA dimension L >= {} for valid 3D convolutions, but got L={}.".format(
                model_name, min_L, L
            )
        )
    if int(S) < int(min_S):
        raise ValueError(
            "{} requires spatial patch size S >= {} for valid 3D/2D/1D convolutions, but got S={}.".format(
                model_name, min_S, S
            )
        )


def build_model(
    S,
    L,
    output_units,
    use_3d_ms=False,
    use_2d_ms=True,
    use_1d_ms=True,
):
    # type: (int, int, int, bool, bool, bool) -> Model
    """Build MMcn (3D-2D-1D multi-scale CNN) with structural ablation switches."""
    min_s = 5
    min_s += 4 if use_2d_ms else 2
    min_s += 4 if use_1d_ms else 2
    _validate_dims(S=S, L=L, min_L=11, min_S=min_s, model_name="MMcn")

    input_layer = Input((S, S, L, 1))

    # 3D stage
    conv_layer1 = Conv3D(filters=8, kernel_size=(3, 3, 7), activation="relu")(input_layer)
    if use_3d_ms:
        # Parallel spectral-spatial multi-scale 3D branches aligned along (H, W, D)
        b1 = Conv3D(filters=16, kernel_size=(3, 3, 3), activation="relu")(conv_layer1)
        b1 = MaxPool3D(pool_size=(1, 1, 3), strides=(1, 1, 1), padding="valid")(b1)
        b2 = Conv3D(filters=16, kernel_size=(3, 3, 5), activation="relu")(conv_layer1)
        conv_layer2 = layers.add([b1, b2])
    else:
        conv_layer2 = Conv3D(filters=16, kernel_size=(3, 3, 5), activation="relu")(conv_layer1)

    conv3d_shape = conv_layer2.shape
    conv_layer3 = Reshape(
        (int(conv3d_shape[1]), int(conv3d_shape[2]), int(conv3d_shape[3]) * int(conv3d_shape[4]))
    )(conv_layer2)

    # 2D stage
    conv_layer4 = Conv2D(
        filters=32, kernel_size=(3, 3), activation="relu", name="conv2d_3x3"
    )(conv_layer3)
    if use_2d_ms:
        conv_layer42 = MaxPool2D(
            pool_size=(3, 3), strides=(1, 1), padding="valid", name="conv2d_3x3_pool"
        )(conv_layer4)
        conv_layer4_2 = Conv2D(
            filters=32, kernel_size=(5, 5), activation="relu", name="conv2d_5x5"
        )(conv_layer3)
        conv_layer4 = layers.add([conv_layer42, conv_layer4_2], name="conv2d_ms_fused")

    conv2d_shape = conv_layer4.shape
    conv_layer5 = Reshape(
        (int(conv2d_shape[1]), int(conv2d_shape[2]) * int(conv2d_shape[3]))
    )(conv_layer4)

    # 1D stage
    conv_layer6 = Conv1D(
        filters=64, kernel_size=3, activation="relu", name="conv1d_3"
    )(conv_layer5)
    if use_1d_ms:
        conv_layer62 = MaxPool1D(
            pool_size=3, strides=1, padding="valid", name="conv1d_3_pool"
        )(conv_layer6)
        conv_layer6_2 = Conv1D(
            filters=64, kernel_size=5, activation="relu", name="conv1d_5"
        )(conv_layer5)
        conv_layer6 = layers.add([conv_layer62, conv_layer6_2], name="conv1d_ms_fused")

    flatten_layer = Flatten()(conv_layer6)
    dense_layer1 = Dense(units=256, activation="relu", name="fc_256")(flatten_layer)
    dense_layer1 = Dropout(0.4)(dense_layer1)
    dense_layer2 = Dense(units=128, activation="relu", name="fc_128")(dense_layer1)
    dense_layer2 = Dropout(0.4)(dense_layer2)
    output_layer = Dense(units=output_units, activation="softmax", name="fc_out")(dense_layer2)

    model = Model(inputs=input_layer, outputs=output_layer)
    return model


build_mmcn = build_model


def build_321d_cnn(S, L, output_units):
    # type: (int, int, int) -> Model
    """Serial 3D-2D-1D CNN without multi-scale branches."""
    return build_model(
        S=S,
        L=L,
        output_units=output_units,
        use_3d_ms=False,
        use_2d_ms=False,
        use_1d_ms=False,
    )


def build_32d_cnn(S, L, output_units):
    # type: (int, int, int) -> Model
    """Controlled-ablation 3D-2D CNN (2x Conv3D + Conv2D(32, 3x3), no 1D stage)."""
    _validate_dims(S=S, L=L, min_L=11, min_S=7, model_name="32D_CNN")

    input_layer = Input((S, S, L, 1))
    conv_layer1 = Conv3D(filters=8, kernel_size=(3, 3, 7), activation="relu")(input_layer)
    conv_layer2 = Conv3D(filters=16, kernel_size=(3, 3, 5), activation="relu")(conv_layer1)

    conv3d_shape = conv_layer2.shape
    conv_layer3 = Reshape(
        (int(conv3d_shape[1]), int(conv3d_shape[2]), int(conv3d_shape[3]) * int(conv3d_shape[4]))
    )(conv_layer2)
    conv_layer4 = Conv2D(filters=32, kernel_size=(3, 3), activation="relu")(conv_layer3)

    flatten_layer = Flatten()(conv_layer4)
    dense_layer1 = Dense(units=256, activation="relu")(flatten_layer)
    dense_layer1 = Dropout(0.4)(dense_layer1)
    dense_layer2 = Dense(units=128, activation="relu")(dense_layer1)
    dense_layer2 = Dropout(0.4)(dense_layer2)
    output_layer = Dense(units=output_units, activation="softmax")(dense_layer2)

    return Model(inputs=input_layer, outputs=output_layer)


def build_32d_cnn_hybridsn(S, L, output_units):
    # type: (int, int, int) -> Model
    """Historical HybridSN-style 3D-2D CNN (3x Conv3D + Conv2D(64, 3x3))."""
    _validate_dims(S=S, L=L, min_L=13, min_S=9, model_name="32D_CNN_HybridSN")

    input_layer = Input((S, S, L, 1))
    conv_layer1 = Conv3D(filters=8, kernel_size=(3, 3, 7), activation="relu")(input_layer)
    conv_layer2 = Conv3D(filters=16, kernel_size=(3, 3, 5), activation="relu")(conv_layer1)
    conv_layer3 = Conv3D(filters=32, kernel_size=(3, 3, 3), activation="relu")(conv_layer2)

    conv3d_shape = conv_layer3.shape
    conv_reshape = Reshape(
        (int(conv3d_shape[1]), int(conv3d_shape[2]), int(conv3d_shape[3]) * int(conv3d_shape[4]))
    )(conv_layer3)
    conv_layer4 = Conv2D(filters=64, kernel_size=(3, 3), activation="relu")(conv_reshape)

    flatten_layer = Flatten()(conv_layer4)
    dense_layer1 = Dense(units=256, activation="relu")(flatten_layer)
    dense_layer1 = Dropout(0.4)(dense_layer1)
    dense_layer2 = Dense(units=128, activation="relu")(dense_layer1)
    dense_layer2 = Dropout(0.4)(dense_layer2)
    output_layer = Dense(units=output_units, activation="softmax")(dense_layer2)

    return Model(inputs=input_layer, outputs=output_layer)


MODEL_REGISTRY = {
    "MMcn": lambda S, L, C: build_model(S, L, C, use_3d_ms=False, use_2d_ms=True, use_1d_ms=True),
    "MMcn_3D_MS": lambda S, L, C: build_model(S, L, C, use_3d_ms=True, use_2d_ms=True, use_1d_ms=True),
    "MMcn_no_2D_MS": lambda S, L, C: build_model(S, L, C, use_3d_ms=False, use_2d_ms=False, use_1d_ms=True),
    "MMcn_no_1D_MS": lambda S, L, C: build_model(S, L, C, use_3d_ms=False, use_2d_ms=True, use_1d_ms=False),
    "321D_CNN": build_321d_cnn,
    "32D_CNN": build_32d_cnn,
    "32D_CNN_HybridSN": build_32d_cnn_hybridsn,
    "SpectralFormer": build_spectralformer,
    "SSFTT": build_ssftt,
}  # type: Dict[str, Callable[[int, int, int], Model]]


def create_model(
    model_name,
    S,
    L,
    output_units,
    use_3d_ms=None,
    use_2d_ms=None,
    use_1d_ms=None,
):
    # type: (str, int, int, int, Optional[bool], Optional[bool], Optional[bool]) -> Model
    """Instantiate a registered model by name with optional MS overrides for MMcn."""
    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            "Unknown model '{}'. Registered models: {}".format(
                model_name, list(MODEL_REGISTRY.keys())
            )
        )
    if (use_3d_ms is not None or use_2d_ms is not None or use_1d_ms is not None) and model_name == "MMcn":
        return build_model(
            S=S,
            L=L,
            output_units=output_units,
            use_3d_ms=False if use_3d_ms is None else bool(use_3d_ms),
            use_2d_ms=True if use_2d_ms is None else bool(use_2d_ms),
            use_1d_ms=True if use_1d_ms is None else bool(use_1d_ms),
        )
    return MODEL_REGISTRY[model_name](S, L, output_units)


def build_adam_optimizer(learning_rate=0.001, decay=1e-6):
    # type: (float, float) -> tf.keras.optimizers.Optimizer
    """Create Adam(lr, decay) compatible across TF 2.5 and newer TF 2.x versions."""
    try:
        return Adam(learning_rate=learning_rate, decay=decay)
    except (TypeError, ValueError) as exc:
        legacy_adam = getattr(getattr(tf.keras.optimizers, "legacy", None), "Adam", None)
        if legacy_adam is not None:
            print(
                "[Optimizer] Adam(..., decay=...) unsupported in TF {}; using legacy.Adam ({})".format(
                    tf.__version__, exc
                )
            )
            return legacy_adam(learning_rate=learning_rate, decay=decay)
        print(
            "[Optimizer] Adam(..., decay=...) unsupported in TF {}; using InverseTimeDecay ({})".format(
                tf.__version__, exc
            )
        )
        schedule = tf.keras.optimizers.schedules.InverseTimeDecay(
            initial_learning_rate=learning_rate,
            decay_steps=1,
            decay_rate=decay,
        )
        return Adam(learning_rate=schedule)
