"""Input layers: from a window of one modality to the tokens that the transformer reads.

Each token covers one spatial patch (a channel, an fNIRS pair or a brain area) and one
time patch. Tokens are ordered by spatial patch, then by time.
"""

import dataclasses
import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import numpy.typing as npt
import tensorflow as tf

#: Marks padded channels and missing channel features, as in the reference.
INVALID = -0.1
#: Columns of the iEEG and fNIRS channel features: position, two region codes, type.
N_POSITION, N_REGION, N_TYPE = 3, 2, 1
N_FEATURES = N_POSITION + N_REGION + N_TYPE
#: Rows of the region and type tables. The last row stands for "unknown".
N_REGION_ROWS, N_TYPE_ROWS = 106, 11

Tables = Mapping[str, npt.NDArray[Any]]


@dataclasses.dataclass(frozen=True)
class ConvConfig:
    """The convolution stack that reads one EEG, MEG or iEEG patch."""

    kernel_sizes: tuple[int, ...]
    strides: tuple[int, ...]
    paddings: tuple[int, ...]
    groups: int
    channels: int


@dataclasses.dataclass(frozen=True)
class InputConfig:
    """The settings of one modality's input layer."""

    modality: str
    sample_rate: float
    patch_samples: int
    projection: str
    position_encoding: str
    coordinate_scale: float
    interpolate_regions: bool = False
    time_start_seconds: float = 0.0
    channels_per_patch: int = 1
    conv: ConvConfig | None = None
    area_rank: int | None = None

    @property
    def position_columns(self) -> int:
        """Columns of ``channel_positions``; 0 for fMRI, which has none."""
        if self.modality == "fmri":
            return 0
        return {
            "ChannelPositionEmbeddings": N_POSITION,
            "MegSensorEmbeddings": 8,  # position, direction, coil class (one-hot)
            "ChannelFeatureEmbeddings": N_FEATURES,
        }[self.position_encoding]


def gelu(x: tf.Tensor) -> tf.Tensor:
    """Exact GELU, written with ``erf``: ``tf.nn.gelu`` uses ``erfc``, which ONNX lacks."""
    return 0.5 * x * (1.0 + tf.math.erf(x / math.sqrt(2.0)))


def is_invalid(rows: tf.Tensor) -> tf.Tensor:
    """Whether all columns of each row are ``INVALID``."""
    return tf.reduce_all(tf.equal(rows, INVALID), axis=-1)


class ConvBlock(tf.keras.layers.Layer):
    """A strided 1D convolution, group normalization and GELU, on ``(n, length, channels)``."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        padding: int,
        groups: int,
        epsilon: float,
        **kwargs: Any,
    ) -> None:
        super().__init__(dtype="float32", **kwargs)
        self.kernel_shape = (kernel_size, in_channels, out_channels)
        self.stride = stride
        self.padding = padding
        self.groups = groups
        self.epsilon = epsilon

    def build(self, input_shape: Any) -> None:
        channels = (self.kernel_shape[-1],)
        self.kernel = self.add_weight(name="kernel", shape=self.kernel_shape)
        self.bias = self.add_weight(name="bias", shape=channels, initializer="zeros")
        self.norm_scale = self.add_weight(name="norm_scale", shape=channels, initializer="ones")
        self.norm_offset = self.add_weight(name="norm_offset", shape=channels, initializer="zeros")
        self.built = True

    def call(self, x: tf.Tensor) -> tf.Tensor:
        # PyTorch pads both ends equally. TensorFlow's "SAME" does not when the stride is
        # above 1, so pad explicitly.
        x = tf.pad(x, ((0, 0), (self.padding, self.padding), (0, 0)))
        x = tf.nn.conv1d(x, self.kernel, stride=self.stride, padding="VALID") + self.bias

        length, channels = x.shape[1], x.shape[2]
        grouped = tf.reshape(x, (-1, length, self.groups, channels // self.groups))
        mean = tf.reduce_mean(grouped, axis=(1, 3), keepdims=True)
        variance = tf.reduce_mean(tf.square(grouped - mean), axis=(1, 3), keepdims=True)
        grouped = (grouped - mean) * tf.math.rsqrt(variance + self.epsilon)
        x = tf.reshape(grouped, (-1, length, channels))
        return gelu(x * self.norm_scale + self.norm_offset)


class ConvProjection(tf.keras.layers.Layer):
    """EEG, MEG and iEEG: each patch goes through a convolution stack and a linear layer."""

    def __init__(self, patch_dim: int, dim: int, conv: ConvConfig, epsilon: float, **kwargs: Any):
        super().__init__(dtype="float32", **kwargs)
        self.patch_dim = patch_dim
        self.dim = dim
        self.depth = len(conv.kernel_sizes)
        channels, length = 1, patch_dim
        for i in range(self.depth):
            kernel, stride, padding = conv.kernel_sizes[i], conv.strides[i], conv.paddings[i]
            block = ConvBlock(
                channels,
                conv.channels,
                kernel,
                stride,
                padding,
                math.gcd(conv.groups, conv.channels),
                epsilon,
                name=f"conv_{i}",
            )
            setattr(self, f"conv_{i}", block)
            channels, length = conv.channels, (length + 2 * padding - kernel) // stride + 1
        self.flat_dim = channels * length
        self.linear = tf.keras.layers.Dense(dim, name="linear", dtype="float32")

    def build(self, input_shape: Any) -> None:
        for i in range(self.depth):
            getattr(self, f"conv_{i}").build(None)
        self.linear.build((None, self.flat_dim))
        self.built = True

    def call(self, patches: tf.Tensor) -> tf.Tensor:
        shape = tf.shape(patches)
        x = tf.reshape(patches, (-1, self.patch_dim, 1))
        for i in range(self.depth):
            x = getattr(self, f"conv_{i}")(x)
        # PyTorch flattens (channels, length), so put the channels first.
        x = tf.reshape(tf.transpose(x, (0, 2, 1)), (-1, self.flat_dim))
        return tf.reshape(self.linear(x), (shape[0], shape[1], shape[2], self.dim))


class LinearProjection(tf.keras.layers.Layer):
    """fNIRS: one linear layer over the HbO and HbR samples of a pair."""

    def __init__(self, patch_dim: int, dim: int, **kwargs: Any) -> None:
        super().__init__(dtype="float32", **kwargs)
        self.patch_dim = patch_dim
        self.linear = tf.keras.layers.Dense(dim, name="linear", dtype="float32")

    def build(self, input_shape: Any) -> None:
        self.linear.build((None, None, None, self.patch_dim))
        self.built = True

    def call(self, patches: tf.Tensor) -> tf.Tensor:
        return self.linear(patches)


class AreaProjection(tf.keras.layers.Layer):
    """fMRI: a low-rank map with its own first stage for each brain area."""

    def __init__(self, n_areas: int, patch_dim: int, rank: int, dim: int, **kwargs: Any) -> None:
        super().__init__(dtype="float32", **kwargs)
        self.kernel_shape = (n_areas, patch_dim, rank)
        self.up = tf.keras.layers.Dense(dim, use_bias=False, name="up", dtype="float32")

    def build(self, input_shape: Any) -> None:
        n_areas, _, rank = self.kernel_shape
        self.kernel = self.add_weight(name="kernel", shape=self.kernel_shape)
        self.bias = self.add_weight(name="bias", shape=(n_areas, rank), initializer="zeros")
        self.up.build((None, None, None, rank))
        self.built = True

    def call(self, patches: tf.Tensor) -> tf.Tensor:  # (batch, areas, times, patch_dim)
        reduced = tf.einsum("bptc,pcd->bptd", patches, self.kernel)
        return self.up(reduced + self.bias[None, :, None, :])


class PositionEmbedding(tf.keras.layers.Layer):
    """Fourier features of xyz, and what the modality adds to them.

    MEG adds a linear map of the sensor's direction and coil class. iEEG and fNIRS add
    embeddings of the channel's brain region and type.
    """

    def __init__(self, dim: int, config: InputConfig, tables: Tables, **kwargs: Any) -> None:
        super().__init__(dtype="float32", **kwargs)
        self.dim = dim
        self.encoding = config.position_encoding
        self.angular_scale = 2.0 * math.pi * config.coordinate_scale
        self.n_frequencies = math.ceil(dim / (2 * N_POSITION))
        self.centroids: npt.NDArray[Any] | None = None
        if config.interpolate_regions:
            self.centroids = tables["region_centroids"]
        if self.encoding == "MegSensorEmbeddings":
            self.sensor = tf.keras.layers.Dense(dim, use_bias=False, name="sensor", dtype="float32")

    def build(self, input_shape: Any) -> None:
        self.frequencies = self.add_weight(
            name="frequencies", shape=(self.n_frequencies,), trainable=False
        )
        self.unknown = self.add_weight(name="unknown", shape=(self.dim,))
        if self.encoding == "MegSensorEmbeddings":
            self.sensor.build((None, None, 5))
        elif self.encoding == "ChannelFeatureEmbeddings":
            self.region_table = self.add_weight(
                name="region_table", shape=(N_REGION_ROWS, self.dim)
            )
            self.type_table = self.add_weight(name="type_table", shape=(N_TYPE_ROWS, self.dim))
        self.built = True

    def call(self, rows: tf.Tensor) -> tf.Tensor:
        """Embed ``(batch, patches, columns)`` position rows."""
        if self.encoding == "MegSensorEmbeddings":
            sensor = self.sensor(rows[..., N_POSITION:])
            sensor = tf.where(is_invalid(rows)[..., None], 0.0, sensor)
            return self._fourier(rows[..., :N_POSITION]) + sensor
        if self.encoding == "ChannelFeatureEmbeddings":
            regions = rows[..., N_POSITION : N_POSITION + N_REGION]
            types = rows[..., N_POSITION + N_REGION :]
            return (
                self._fourier(self._located(rows))
                + self._lookup(self.region_table, regions)
                + self._lookup(self.type_table, types)
            )
        return self._fourier(rows)

    def _fourier(self, xyz: tf.Tensor) -> tf.Tensor:
        """Sines and cosines of each coordinate: none for padded channels (all
        ``INVALID``), and a learned embedding for unknown positions (all zero)."""
        angles = self.angular_scale * xyz[..., None] * self.frequencies
        features = tf.concat([tf.sin(angles), tf.cos(angles)], axis=-1)
        shape = tf.shape(xyz)
        width = 2 * N_POSITION * self.n_frequencies  # at least dim
        features = tf.reshape(features, (shape[0], shape[1], width))[..., : self.dim]
        features = tf.where(is_invalid(xyz)[..., None], 0.0, features)
        unknown = tf.reduce_all(tf.equal(xyz, 0.0), axis=-1)
        return tf.where(unknown[..., None], self.unknown, features)

    def _located(self, rows: tf.Tensor) -> tf.Tensor:
        """The xyz of channel feature rows. A channel without a position goes to the mean
        centroid of its regions (iEEG only), or else gets zeros: an unknown position."""
        xyz = rows[..., :N_POSITION]
        located = tf.reduce_any(xyz != INVALID, axis=-1) & tf.reduce_any(xyz != 0.0, axis=-1)
        fallback = tf.zeros_like(xyz)
        if self.centroids is not None:
            regions = rows[..., N_POSITION : N_POSITION + N_REGION]
            has_centroid = ~np.isnan(self.centroids).any(axis=-1)
            ids = tf.maximum(tf.cast(regions, tf.int32), 0)
            usable = (regions != INVALID) & tf.gather(tf.constant(has_centroid), ids)
            weights = tf.cast(usable, xyz.dtype)
            count = tf.reduce_sum(weights, axis=-1, keepdims=True)
            centroids = tf.gather(tf.constant(np.nan_to_num(self.centroids), xyz.dtype), ids)
            total = tf.reduce_sum(centroids * weights[..., None], axis=-2)
            fallback = tf.where(count > 0, total / tf.maximum(count, 1.0), fallback)
        padded = is_invalid(rows)[..., None]
        return tf.where(located[..., None], xyz, tf.where(padded, INVALID, fallback))

    def _lookup(self, table: tf.Tensor, codes: tf.Tensor) -> tf.Tensor:
        """The mean embedding of the known codes, or the last row if none is known."""
        known = tf.not_equal(codes, INVALID)
        unknown_row = tf.shape(table)[0] - 1
        ids = tf.where(known, tf.cast(codes, tf.int32), unknown_row)
        weights = tf.cast(known, tf.float32)
        none_known = tf.cast(~tf.reduce_any(known, axis=-1, keepdims=True), tf.float32)
        weights = tf.concat([weights[..., :1] + none_known, weights[..., 1:]], axis=-1)
        weights /= tf.reduce_sum(weights, axis=-1, keepdims=True)
        return tf.reduce_sum(tf.gather(table, ids) * weights[..., None], axis=-2)


class TimeEmbedding(tf.keras.layers.Layer):
    """Fixed sinusoids of each token's time in seconds, taken at the centre of its samples."""

    def __init__(self, dim: int, **kwargs: Any) -> None:
        super().__init__(dtype="float32", **kwargs)
        self.dim = dim

    def build(self, input_shape: Any) -> None:
        self.omega = self.add_weight(name="omega", shape=(self.dim // 2,), trainable=False)
        self.built = True

    def call(self, seconds: tf.Tensor) -> tf.Tensor:
        angles = seconds[..., None] * self.omega
        return tf.concat([tf.sin(angles), tf.cos(angles)], axis=-1)


class InputLayer(tf.keras.layers.Layer):
    """Cuts a window into patches, projects them to tokens and adds the embeddings."""

    def __init__(
        self,
        dim: int,
        config: InputConfig,
        group_norm_epsilon: float,
        tables: Tables,
        **kwargs: Any,
    ) -> None:
        super().__init__(dtype="float32", **kwargs)
        self.dim = dim
        self.config = config
        patch_dim = config.patch_samples * config.channels_per_patch
        if config.projection == "ConvStackPatchCnn":
            assert config.conv is not None
            self.projection = ConvProjection(
                patch_dim, dim, config.conv, group_norm_epsilon, name="projection"
            )
        elif config.projection == "Mlp":
            self.projection = LinearProjection(patch_dim, dim, name="projection")
        elif config.projection == "PatchLayers":
            self.area_indices = tables["patch_indices"]  # (areas, grayordinates per area)
            self.area_centroids = tables["patch_centroids"]
            n_areas, width = self.area_indices.shape
            self.is_subcortical = np.arange(n_areas) >= int(tables["n_cortical_patches"])
            patch_dim = width * config.patch_samples
            assert config.area_rank is not None
            self.projection = AreaProjection(
                n_areas, patch_dim, config.area_rank, dim, name="projection"
            )
        else:
            raise ValueError(f"unknown projection {config.projection!r}")
        self.position = PositionEmbedding(dim, config, tables, name="position")
        self.time = TimeEmbedding(dim, name="time")

    def build(self, input_shape: Any) -> None:
        for layer in (self.projection, self.position, self.time):
            layer.build(None)
        self.modality_embedding = self.add_weight(name="modality_embedding", shape=(self.dim,))
        self.built = True

    def call(self, inputs: Mapping[str, tf.Tensor]) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        """Returns the projected patches and the embedded tokens, both ``(batch, tokens,
        dim)``, and the ``(batch, tokens)`` mask of valid tokens."""
        # Zero-pad the end to a whole number of time patches.
        x = inputs["x"]
        missing = tf.math.floormod(-tf.shape(x)[2], self.config.patch_samples)
        x = tf.pad(x, [[0, 0], [0, 0], [0, missing]])

        if self.config.modality == "fmri":
            times = tf.pad(inputs["sample_times"], [[0, 0], [0, missing], [0, 0]])
            patches, positions = self._area_patches(x)
            seconds, share = self._patch_times(times)
            seconds, time_valid = seconds[:, None, :], (share > 0)[:, None, :]
        else:
            patches, positions = self._channel_patches(x, inputs["channel_positions"])
            seconds = self._regular_times(tf.shape(patches)[2])[None, None, :]
            time_valid = tf.fill((1, 1, tf.shape(patches)[2]), True)

        # A window that is zero everywhere has no valid token.
        present = tf.reduce_any(patches != 0.0, axis=(1, 2, 3))[:, None, None]
        valid = present & ~is_invalid(positions)[:, :, None] & time_valid

        projected = self.projection(patches)
        tokens = projected + self.position(positions)[:, :, None, :]
        tokens = tokens + self.time(seconds + self.config.time_start_seconds)
        tokens = tokens + self.modality_embedding

        shape = tf.shape(patches)
        flat = (shape[0], shape[1] * shape[2])
        return (
            tf.reshape(projected, (*flat, self.dim)),
            tf.reshape(tokens, (*flat, self.dim)),
            tf.reshape(valid, flat),
        )

    def _regular_times(self, count: tf.Tensor) -> tf.Tensor:
        """The centre time of ``count`` consecutive patches."""
        token_rate = self.config.sample_rate / self.config.patch_samples
        offset = (1 / token_rate - 1 / self.config.sample_rate) / 2
        return tf.cast(tf.range(count), tf.float32) / token_rate + offset

    def _patch_times(self, sample_times: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        """The mean time of each patch's real samples, and their share, from ``(batch,
        samples, 2)`` rows of seconds and a flag that is 0 for padding."""
        size = self.config.patch_samples
        rows = tf.reshape(sample_times, (tf.shape(sample_times)[0], -1, size, 2))
        times, real = rows[..., 0], rows[..., 1]
        count = tf.reduce_sum(real, axis=2)
        seconds = tf.reduce_sum(times * real, axis=2) / tf.maximum(count, 1.0)
        return seconds, count / size

    def _channel_patches(self, x: tf.Tensor, positions: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        """``(batch, spaces, times, members x samples)`` patches, and their positions."""
        members, size = self.config.channels_per_patch, self.config.patch_samples
        batch, channels = tf.shape(x)[0], tf.shape(x)[1]
        patches = tf.reshape(x, (batch, channels // members, members, -1, size))
        patches = tf.transpose(patches, (0, 1, 3, 2, 4))
        times = tf.shape(patches)[2]
        patches = tf.reshape(patches, (batch, channels // members, times, members * size))
        if members > 1:
            columns = self.config.position_columns
            grouped = tf.reshape(positions, (batch, channels // members, members, columns))
            positions = tf.reduce_mean(grouped, axis=2)
        return patches, positions

    def _area_patches(self, x: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        """``(batch, areas, times, grayordinates x samples)`` patches, and their positions."""
        batch, n_grayordinates = tf.shape(x)[0], tf.shape(x)[1]
        # Areas smaller than the largest one read an added row of zeros, and so do the
        # subcortical areas of an input that holds the cortex only.
        x = tf.pad(x, ((0, 0), (0, 1), (0, 0)))
        indices = tf.minimum(tf.constant(self.area_indices, tf.int32), n_grayordinates)
        areas = tf.gather(x, indices, axis=1)  # (batch, areas, width, samples)
        n_areas, width = self.area_indices.shape
        size = self.config.patch_samples
        patches = tf.reshape(areas, (batch, n_areas, width, -1, size))
        patches = tf.transpose(patches, (0, 1, 3, 2, 4))
        times = tf.shape(patches)[2]
        patches = tf.reshape(patches, (batch, n_areas, times, width * size))

        # A subcortical area without any signal is missing. A cortical one never is.
        empty = tf.reduce_all(tf.equal(areas, 0.0), axis=(2, 3))
        missing = empty & tf.constant(self.is_subcortical)[None]
        centroids = tf.constant(self.area_centroids, tf.float32)[None]
        return patches, tf.where(missing[..., None], INVALID, centroids)


def channel_features(
    positions: tf.Tensor, regions: tf.Tensor | None = None, types: tf.Tensor | None = None
) -> tf.Tensor:
    """The six-column channel features that the iEEG and fNIRS input layers read.

    ``positions`` may already hold all six columns. Otherwise it holds xyz, with optional
    ``(batch, channels, 2)`` region codes and ``(batch, channels, 1)`` channel types, where
    -1 stands for "unknown".
    """
    if positions.shape[-1] == N_FEATURES:
        if regions is not None or types is not None:
            raise ValueError("channel_positions already holds the regions and types")
        return positions
    shape = tf.shape(positions)
    columns = [positions]
    for values, width in ((regions, N_REGION), (types, N_TYPE)):
        if values is None:
            columns.append(tf.fill((shape[0], shape[1], width), tf.constant(INVALID, tf.float32)))
        else:
            values = tf.reshape(tf.cast(values, tf.float32), (shape[0], shape[1], width))
            columns.append(tf.where(tf.equal(values, -1.0), INVALID, values))
    return tf.concat(columns, axis=-1)
