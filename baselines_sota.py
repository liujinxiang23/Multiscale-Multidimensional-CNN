"""Native TensorFlow/Keras implementations of SOTA Transformer baselines (SpectralFormer, SSFTT)."""

from typing import Any, Dict

from exp_core import ensure_conda_dll_path

ensure_conda_dll_path()

import tensorflow as tf
from tensorflow.keras.layers import (
    Activation,
    Add,
    AveragePooling2D,
    BatchNormalization,
    Conv1D,
    Conv2D,
    Conv3D,
    Dense,
    Dropout,
    Input,
    Layer,
    LayerNormalization,
    MultiHeadAttention,
    Permute,
    Reshape,
)
from tensorflow.keras.models import Model


class ClassToken(Layer):
    """Prepend a learnable [CLS] token to a sequence of shape (B, N, D)."""

    def build(self, input_shape):
        # type: (Any) -> None
        dim = int(input_shape[-1])
        self.cls_token = self.add_weight(
            name="cls_token",
            shape=(1, 1, dim),
            initializer="zeros",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        # type: (tf.Tensor) -> tf.Tensor
        batch_size = tf.shape(inputs)[0]
        cls_broadcast = tf.tile(self.cls_token, [batch_size, 1, 1])
        return tf.concat([cls_broadcast, inputs], axis=1)


class ExtractClassToken(Layer):
    """Slice out the leading [CLS] token (B, D) from (B, N+1, D)."""

    def call(self, inputs):
        # type: (tf.Tensor) -> tf.Tensor
        return inputs[:, 0, :]


class PositionalEmbedding(Layer):
    """Learnable 1D positional embedding added to sequence (B, N, D)."""

    def build(self, input_shape):
        # type: (Any) -> None
        seq_len = int(input_shape[1])
        dim = int(input_shape[2])
        self.pos_embed = self.add_weight(
            name="pos_embed",
            shape=(1, seq_len, dim),
            initializer=tf.keras.initializers.TruncatedNormal(stddev=0.02),
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        # type: (tf.Tensor) -> tf.Tensor
        return inputs + self.pos_embed


class CrossLayerAdaptiveFusion(Layer):
    """Cross-Layer Adaptive Fusion (CAF) from Hong et al. (IEEE TGRS 2022)."""

    def build(self, input_shape):
        # type: (Any) -> None
        self.fusion_weights = self.add_weight(
            name="caf_weights",
            shape=(2,),
            initializer=tf.keras.initializers.Constant([0.9, 0.1]),
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        # type: (Any) -> tf.Tensor
        x_curr, x_skip = inputs
        return self.fusion_weights[0] * x_curr + self.fusion_weights[1] * x_skip


class GaussianFeatureTokenizer(Layer):
    """Semantic feature tokenizer from SSFTT (Sun et al., IEEE TGRS 2022)."""

    def __init__(self, num_tokens=4, embed_dim=64, **kwargs):
        # type: (int, int, **Any) -> None
        super().__init__(**kwargs)
        self.num_tokens = int(num_tokens)
        self.embed_dim = int(embed_dim)

    def build(self, input_shape):
        # type: (Any) -> None
        in_dim = int(input_shape[-1])
        self.W_A = self.add_weight(
            name="W_A",
            shape=(in_dim, self.num_tokens),
            initializer="glorot_uniform",
            trainable=True,
        )
        self.W_V = self.add_weight(
            name="W_V",
            shape=(in_dim, self.embed_dim),
            initializer="glorot_uniform",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        # type: (tf.Tensor) -> tf.Tensor
        # inputs: (B, N_sp, C)
        attn_logits = tf.matmul(inputs, self.W_A)  # (B, N_sp, L_tok)
        attn_weights = tf.nn.softmax(tf.transpose(attn_logits, perm=[0, 2, 1]), axis=-1)  # (B, L_tok, N_sp)
        values = tf.matmul(inputs, self.W_V)  # (B, N_sp, D)
        return tf.matmul(attn_weights, values)  # (B, L_tok, D)

    def get_config(self):
        # type: () -> Dict[str, Any]
        config = super().get_config()
        config.update({"num_tokens": self.num_tokens, "embed_dim": self.embed_dim})
        return config


def _transformer_encoder_block(
    x,
    embed_dim,
    num_heads,
    mlp_dim,
    dropout_rate,
    block_idx,
):
    # type: (tf.Tensor, int, int, int, float, int) -> tf.Tensor
    key_dim = max(1, embed_dim // num_heads)

    x_norm1 = LayerNormalization(epsilon=1e-6, name="enc{}_ln1".format(block_idx))(x)
    attn_out = MultiHeadAttention(
        num_heads=num_heads,
        key_dim=key_dim,
        dropout=dropout_rate,
        name="enc{}_mha".format(block_idx),
    )(x_norm1, x_norm1)
    attn_out = Dropout(dropout_rate, name="enc{}_drop1".format(block_idx))(attn_out)
    x = Add(name="enc{}_add1".format(block_idx))([x, attn_out])

    x_norm2 = LayerNormalization(epsilon=1e-6, name="enc{}_ln2".format(block_idx))(x)
    mlp = Dense(mlp_dim, activation=tf.nn.gelu, name="enc{}_mlp1".format(block_idx))(x_norm2)
    mlp = Dropout(dropout_rate, name="enc{}_drop2".format(block_idx))(mlp)
    mlp = Dense(embed_dim, name="enc{}_mlp2".format(block_idx))(mlp)
    mlp = Dropout(dropout_rate, name="enc{}_drop3".format(block_idx))(mlp)
    return Add(name="enc{}_add2".format(block_idx))([x, mlp])


def build_spectralformer(
    S,
    L,
    output_units,
    band_group=3,
    embed_dim=64,
    depth=5,
    num_heads=4,
    mlp_dim=64,
    dropout_rate=0.1,
):
    # type: (int, int, int, int, int, int, int, int, float) -> Model
    """SpectralFormer (Hong et al., IEEE TGRS 2022) with GSE + Transformer + CAF."""
    if int(L) < 3:
        raise ValueError("SpectralFormer requires L >= 3, got L={}.".format(L))
    if int(S) < 1:
        raise ValueError("SpectralFormer requires S >= 1, got S={}.".format(S))

    input_layer = Input((S, S, L, 1))
    x = Reshape((S, S, L))(input_layer)

    # Pool large patches (e.g. 25x25 -> 5x5) to retain full-patch context with compact token dimension
    if S >= 10:
        stride = S // 5
        x = AveragePooling2D(
            pool_size=(stride, stride),
            strides=(stride, stride),
            padding="valid",
            name="sf_spatial_pool",
        )(x)
    h_p = int(x.shape[1])
    w_p = int(x.shape[2])

    # Spectral-first sequence: (B, L, h_p * w_p)
    x = Permute((3, 1, 2), name="sf_spectral_permute")(x)
    x = Reshape((L, h_p * w_p), name="sf_spectral_tokens")(x)

    # Group-wise Spectral Embedding (GSE)
    x = Conv1D(
        filters=embed_dim,
        kernel_size=band_group,
        strides=1,
        padding="same",
        name="gse_proj",
    )(x)

    x = ClassToken(name="sf_cls_token")(x)
    x = PositionalEmbedding(name="sf_pos_embed")(x)
    x = Dropout(dropout_rate, name="sf_embed_drop")(x)

    layer_outputs = []
    for i in range(depth):
        x = _transformer_encoder_block(
            x=x,
            embed_dim=embed_dim,
            num_heads=num_heads,
            mlp_dim=mlp_dim,
            dropout_rate=dropout_rate,
            block_idx=i,
        )
        if i >= 2:
            x = CrossLayerAdaptiveFusion(name="sf_caf_{}".format(i))([x, layer_outputs[i - 2]])
        layer_outputs.append(x)

    x = LayerNormalization(epsilon=1e-6, name="sf_final_ln")(x)
    cls_repr = ExtractClassToken(name="sf_extract_cls")(x)
    output_layer = Dense(output_units, activation="softmax", name="sf_head")(cls_repr)

    return Model(inputs=input_layer, outputs=output_layer)


def build_ssftt(
    S,
    L,
    output_units,
    num_tokens=4,
    embed_dim=64,
    depth=1,
    num_heads=8,
    mlp_dim=64,
    dropout_rate=0.1,
):
    # type: (int, int, int, int, int, int, int, int, float) -> Model
    """SSFTT (Sun et al., IEEE TGRS 2022): 3D-2D CNN + Gaussian Feature Tokenizer + Transformer."""
    if int(L) < 3:
        raise ValueError("SSFTT requires spectral/PCA dimension L >= 3, got L={}.".format(L))
    if int(S) < 5:
        raise ValueError("SSFTT requires spatial patch size S >= 5, got S={}.".format(S))

    input_layer = Input((S, S, L, 1))

    # Shallow 3D spectral-spatial convolution
    x = Conv3D(filters=8, kernel_size=(3, 3, 3), padding="valid", name="ssftt_conv3d")(input_layer)
    x = BatchNormalization(name="ssftt_bn3d")(x)
    x = Activation("relu", name="ssftt_relu3d")(x)

    h1, w1, d1, c1 = int(x.shape[1]), int(x.shape[2]), int(x.shape[3]), int(x.shape[4])
    x = Reshape((h1, w1, d1 * c1), name="ssftt_reshape_2d")(x)

    # Shallow 2D spatial convolution
    x = Conv2D(filters=64, kernel_size=(3, 3), padding="valid", name="ssftt_conv2d")(x)
    x = BatchNormalization(name="ssftt_bn2d")(x)
    x = Activation("relu", name="ssftt_relu2d")(x)

    h2, w2, c2 = int(x.shape[1]), int(x.shape[2]), int(x.shape[3])
    x = Reshape((h2 * w2, c2), name="ssftt_flatten_spatial")(x)

    # Semantic tokenization
    x = GaussianFeatureTokenizer(
        num_tokens=num_tokens, embed_dim=embed_dim, name="ssftt_tokenizer"
    )(x)
    x = ClassToken(name="ssftt_cls_token")(x)
    x = PositionalEmbedding(name="ssftt_pos_embed")(x)
    x = Dropout(dropout_rate, name="ssftt_embed_drop")(x)

    for i in range(depth):
        x = _transformer_encoder_block(
            x=x,
            embed_dim=embed_dim,
            num_heads=num_heads,
            mlp_dim=mlp_dim,
            dropout_rate=dropout_rate,
            block_idx=i,
        )

    x = LayerNormalization(epsilon=1e-6, name="ssftt_final_ln")(x)
    cls_repr = ExtractClassToken(name="ssftt_extract_cls")(x)
    output_layer = Dense(output_units, activation="softmax", name="ssftt_head")(cls_repr)

    return Model(inputs=input_layer, outputs=output_layer)
