"""A frozen linear layer with a trainable low-rank update next to it."""

from collections.abc import Mapping
from typing import Any, Self

import numpy as np
import tensorflow as tf

from lorascope.lora.config import InitName, LoRAConfig


def _initializer(name: InitName, rank: int) -> Any:
    """The distributions that LoRA's authors and Hugging Face PEFT use under these names."""
    initializers = tf.keras.initializers
    if name == "kaiming_uniform":
        # PyTorch's kaiming_uniform_ with a=sqrt(5), which gives U(-1/sqrt(n), 1/sqrt(n)) for
        # n inputs. Keras's he_uniform is sqrt(6) times wider.
        return initializers.VarianceScaling(1 / 3, mode="fan_in", distribution="uniform")
    if name == "normal":
        return initializers.RandomNormal(stddev=1 / rank)
    if name == "xavier_uniform":
        return initializers.GlorotUniform()
    return initializers.Zeros()


@tf.keras.utils.register_keras_serializable(package="lorascope")
class LoRALinear(tf.keras.layers.Layer):
    """``base_layer(x) + (x @ A) @ B * scaling``, where only A and B are trainable.

    ``A`` is ``(in_features, rank)`` and ``B`` is ``(rank, out_features)``: both are stored
    like Keras kernels, which are the transpose of PyTorch's. B starts at zero, so a new
    layer returns exactly what ``base_layer`` returns.

    ``base_layer`` is a ``Dense`` layer without an activation. It is used and frozen as it
    is, not copied. It stays frozen even if ``trainable`` is set on this layer or its model.
    """

    def __init__(
        self, base_layer: Any, config: LoRAConfig, name: str | None = None, **kwargs: Any
    ) -> None:
        if isinstance(base_layer, LoRALinear):
            raise RuntimeError(f"{base_layer.name} already is a LoRA layer")
        if not isinstance(base_layer, tf.keras.layers.Dense):
            raise TypeError(f"LoRALinear wraps Dense layers, not {type(base_layer).__name__}")
        if base_layer.activation is not tf.keras.activations.linear:
            # The update must be a change of the kernel, so it belongs before the activation.
            raise ValueError(f"{base_layer.name} has an activation: apply it in its own layer")
        kwargs.setdefault("dtype", base_layer.dtype_policy)
        super().__init__(name=name or base_layer.name, **kwargs)
        self.base_layer = base_layer
        self.base_layer.trainable = False
        self.config = config
        self.rank, self.alpha, self.scaling = config.rank, config.alpha, config.scaling()
        self.dropout_layer = (
            tf.keras.layers.Dropout(config.dropout, name="dropout") if config.dropout > 0 else None
        )
        if base_layer.built:
            self.build((None, base_layer.kernel.shape[0]))

    def build(self, input_shape: Any) -> None:
        if not self.base_layer.built:
            self.base_layer.build(input_shape)
            self.base_layer.trainable = False  # again, for the variables that now exist
        self.in_features, self.out_features = self.base_layer.kernel.shape
        self.A = self.add_weight(
            name="A",
            shape=(self.in_features, self.rank),
            initializer=_initializer(self.config.init_a, self.rank),
        )
        self.B = self.add_weight(
            name="B",
            shape=(self.rank, self.out_features),
            initializer=_initializer(self.config.init_b, self.rank),
        )
        self.built = True

    @property
    def trainable(self) -> bool:
        """Whether A and B are trainable. The base layer never is."""
        return bool(self._trainable)

    @trainable.setter
    def trainable(self, value: bool) -> None:
        tf.keras.layers.Layer.trainable.fset(self, value)  # also sets it on the base layer
        self.base_layer.trainable = False

    def call(self, inputs: tf.Tensor, training: bool | None = None) -> tf.Tensor:
        x = inputs
        if self.dropout_layer is not None:
            x = self.dropout_layer(x, training=training)
        matmul = tf.keras.ops.matmul
        return self.base_layer(inputs) + matmul(matmul(x, self.A), self.B) * self.scaling

    def compute_output_shape(self, input_shape: Any) -> Any:
        return self.base_layer.compute_output_shape(input_shape)

    def lora_delta(self) -> tf.Tensor:
        """The change of the base layer's kernel that A and B stand for.

        ``A @ B * scaling``, of shape ``(in_features, out_features)`` like the kernel. In
        PyTorch's transposed layout this is the familiar ``B @ A * scaling``.

        On recent GPUs this is only precise if TF32 is off. Creating an ``Encoder`` turns it
        off for the whole process.
        """
        return tf.matmul(self.A.value, self.B.value) * self.scaling

    def get_lora_weights(self) -> dict[str, Any]:
        """Copies of A and B, with the settings that give them their meaning."""
        return {
            "A": self.A.numpy(),
            "B": self.B.numpy(),
            "rank": self.rank,
            "alpha": self.alpha,
            "scaling": self.scaling,
        }

    def set_lora_weights(self, weights: Mapping[str, Any]) -> None:
        """Take over what ``get_lora_weights`` returned.

        ``ValueError`` if it does not fit: under another scaling, the same A and B would
        stand for another update.
        """
        a, b = np.asarray(weights["A"]), np.asarray(weights["B"])
        if a.shape != tuple(self.A.shape) or b.shape != tuple(self.B.shape):
            raise ValueError(
                f"{self.name}: A {a.shape} and B {b.shape} do not fit "
                f"{tuple(self.A.shape)} and {tuple(self.B.shape)}"
            )
        if weights["scaling"] != self.scaling:
            raise ValueError(
                f"{self.name}: weights with scaling {weights['scaling']} do not fit "
                f"a layer with scaling {self.scaling}"
            )
        self.A.assign(a)
        self.B.assign(b)

    def get_config(self) -> dict[str, Any]:
        return {
            **super().get_config(),
            "base_layer": tf.keras.utils.serialize_keras_object(self.base_layer),
            "config": self.config.model_dump(),
        }

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Self:
        base_layer = tf.keras.utils.deserialize_keras_object(config["base_layer"])
        lora_config = LoRAConfig.model_validate(config["config"])
        return cls(**{**config, "base_layer": base_layer, "config": lora_config})


def wrap(base_layer: Any, config: LoRAConfig) -> LoRALinear:
    """Put a new LoRA update next to ``base_layer``, which is frozen."""
    return LoRALinear(base_layer, config)
