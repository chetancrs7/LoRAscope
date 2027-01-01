"""Runs all probes on a set of windows, for a training run or for a saved adapter."""

import json
import pickle
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import sklearn
import tensorflow as tf

from lorascope.encoder import Encoder
from lorascope.lora import LoRAAdapter, apply_adapter, lora_layers
from lorascope.probes.activations import (
    count_times,
    default_layers,
    evenly_spaced,
    layer_activations,
    pool_tokens,
    select_tokens,
    split_windows,
    valid_tokens,
)
from lorascope.probes.attention_divergence import attention_divergence_per_layer
from lorascope.probes.cka import cka_matrix
from lorascope.probes.config import Comparison, ProbeConfig
from lorascope.probes.layer_ablation import ablation_effect, adapted_blocks, block_name
from lorascope.probes.linear_probe import probe_all_layers
from lorascope.probes.procrustes import procrustes_per_layer, spread
from lorascope.probes.weight_delta import delta_per_module, delta_similarity
from lorascope.training import tracking

Array = npt.NDArray[Any]
Windows = Mapping[str, Any]

#: The names of all files that a run can write.
FILES = (
    "cka_matrix.npy",
    "layer_order.json",
    "jsd_heatmap.npz",
    "linear_probes.pkl",
    "linear_probes_skipped.json",
    "delta_spectra.npz",
    "ablation.json",
    "summary.json",
)


def probe_windows(dataset: tf.data.Dataset, config: ProbeConfig) -> dict[str, Array]:
    """The windows that a ``ProbeRunner`` with this configuration needs, evenly spaced.

    ``dataset`` has single windows as elements: dictionaries such as
    ``training.train.load_datasets`` returns.
    """
    wanted = config.batch_size
    if config.linear_probe.enabled:
        wanted = max(wanted, config.linear_probe.max_windows)
    if config.layer_ablation.enabled:
        wanted = max(wanted, config.layer_ablation.batch_size)
    count = int(dataset.cardinality())
    if count <= 0:
        raise ValueError("the dataset has no windows, or does not know how many")
    chosen = set(evenly_spaced(count, wanted).tolist())
    rows = [row for i, row in enumerate(dataset.as_numpy_iterator()) if i in chosen]
    return {name: np.stack([row[name] for row in rows]) for name in rows[0]}


class ProbeRunner:
    """Compares a frozen encoder with its adapted version.

    ``adapter`` is a saved adapter, or an encoder with LoRA layers. The latter may still be in
    training: every run measures its weights as they are at that time and leaves them as they
    are. Nothing here uses random numbers, so probing does not change the training either.

    ``labels`` has one class per window of the batches. Without it, the key ``label`` of the
    batch is used, and if there is none, the linear probe is skipped.

    Files go to the folder ``name`` in ``probe_config.output_dir``. It defaults to the ID of the
    MLflow run, or else to the name of the adapter. Every run replaces the files that the
    previous one wrote there.
    """

    def __init__(
        self,
        probe_config: ProbeConfig,
        encoder: Encoder,
        adapter: Encoder | LoRAAdapter,
        labels: Any = None,
        *,
        name: str | None = None,
    ) -> None:
        self.config = probe_config
        self.encoder = encoder
        if isinstance(adapter, LoRAAdapter):
            self.adapted = apply_adapter(encoder, adapter)
            name = name or adapter.name
        else:
            self.adapted = adapter
        if lora_layers(encoder) or not lora_layers(self.adapted):
            raise ValueError("the first encoder must be the frozen one, and the second adapted")
        self.labels = labels
        self.name = name
        self.layer_names = probe_config.layer_names or default_layers(encoder)
        if unknown := set(self.layer_names) - set(encoder.layer_names):
            raise ValueError(f"unknown layers {sorted(unknown)}, expected {encoder.layer_names}")
        chosen, blocks = probe_config.layer_ablation.layer_indices, adapted_blocks(self.adapted)
        self.ablated_layers = blocks if chosen == "all" else list(chosen)
        if missing := set(self.ablated_layers) - set(blocks):
            raise ValueError(f"cannot ablate {sorted(missing)}: only {blocks} have LoRA layers")
        # Both encoders run in one graph, which discards each map once it is compared. For MEG,
        # the maps of all blocks together would not fit on a small GPU.
        self._compare_attention = tf.function(
            lambda inputs: attention_divergence_per_layer(
                self.encoder.model(inputs).attention,  # type: ignore[misc]
                self.adapted.model(inputs).attention,  # type: ignore[misc]
            )["per_head"],
            autograph=False,
            reduce_retracing=True,
        )
        self._base_scores: tuple[Any, dict[str, Any]] | None = None

    def run(self, batch: Windows, step: int, mlflow_run: Any = None) -> dict[str, Any]:
        """Run every enabled probe on ``batch``, a dictionary of windows.

        The linear probe classifies all windows. The other probes use ``batch_size`` of them,
        evenly spaced, and compare their tokens.

        Returns ``metrics``, a flat dictionary of numbers, and ``artifacts``, the arrays by
        file name. The artifacts are also written to disk. With ``mlflow_run``, which must be
        the active run, both are logged there at ``step``.
        """
        config = self.config
        inputs = {name: values for name, values in batch.items() if name != "label"}
        labels = self.labels if self.labels is not None else batch.get("label")
        few = _take(inputs, config.batch_size)
        metrics: dict[str, float] = {}
        artifacts: dict[str, Any] = {}

        base, adapted, valid = self._tokens(self.encoder, self.adapted, few)
        self._run_cka(base, adapted, metrics, artifacts)
        if config.procrustes.enabled:
            self._run_procrustes(base, adapted, metrics)
        if config.attention_divergence.enabled:
            self._run_attention_divergence(few, valid, metrics, artifacts)
        if config.linear_probe.enabled:
            self._run_linear_probe(inputs, labels, step, metrics, artifacts)
        if config.weight_delta.enabled:
            self._run_weight_delta(metrics, artifacts)
        if config.layer_ablation.enabled:
            self._run_layer_ablation(inputs, labels, metrics, artifacts)
        artifacts["summary.json"] = {
            "step": step,
            "config": config.model_dump(mode="json"),
            "windows": len(inputs["x"]),
            "tokens": int(next(iter(base.values())).shape[0]),
            "metrics": metrics,
        }

        run_id = None if mlflow_run is None else mlflow_run.info.run_id
        paths = write_artifacts(artifacts, config.output_dir / (run_id or self.name or "unnamed"))
        if mlflow_run is not None:
            # The metrics come last: a step that has them is complete.
            tracking.log_probe_artifacts(paths, f"probes/step_{step:06d}")
            tracking.log_probe_metrics(metrics, step)
        return {"metrics": metrics, "artifacts": artifacts}

    def compare_two_adapters(
        self,
        encoder_a: Encoder,
        encoder_b: Encoder,
        batch: Windows,
        include: Sequence[Comparison] = ("cka", "procrustes", "delta_similarity"),
    ) -> dict[str, Any]:
        """Compare two adapted encoders with each other, instead of with the frozen one.

        ``metrics`` has one dictionary for each comparison in ``include``:

        - ``cka`` and ``procrustes`` by layer. ``procrustes_relative`` is the distance divided
          by the spread of the activations of ``encoder_a``.
        - ``delta_similarity``: the cosine similarity of the weight changes by module, and
          ``overall``. Those that are undefined, because a change is zero or the adapters have no
          module in common, are left out.
        - ``linear_probe``: the accuracy by layer as ``a/<layer>`` and ``b/<layer>``, and
          ``chance``. It is left out if there are too few labels; an artifact has the reason.

        ``artifacts`` are written to disk as ``run`` does it.
        """
        config = self.config
        inputs = {name: values for name, values in batch.items() if name != "label"}
        few = _take(inputs, config.batch_size)
        metrics: dict[str, dict[str, float]] = {}
        artifacts: dict[str, Any] = {}
        if {"cka", "procrustes"} & set(include):
            a, b, _ = self._tokens(encoder_a, encoder_b, few)
        if "cka" in include:
            result = cka_matrix(a, b, config.cka.kernel, config.cka.sigma)
            metrics["cka"] = {name: float(value) for name, value in result["per_layer"].items()}
            artifacts["cka_matrix.npy"] = result["matrix"].numpy()
            artifacts["layer_order.json"] = result["layer_order"]
        if "procrustes" in include:
            distances = {name: float(v) for name, v in procrustes_per_layer(a, b).items()}
            metrics["procrustes"] = distances
            metrics["procrustes_relative"] = {
                name: float(tf.math.divide_no_nan(distance, spread(a[name])))
                for name, distance in distances.items()
            }
        if "delta_similarity" in include:
            deltas = [
                {path: layer.lora_delta().numpy() for path, layer in lora_layers(encoder).items()}
                for encoder in (encoder_a, encoder_b)
            ]
            values = {}
            if deltas[0].keys() & deltas[1].keys():
                similarity = delta_similarity(deltas)
                values = {**similarity["summary"], "overall": float(similarity["matrix"][0, 1])}
            metrics["delta_similarity"] = {k: v for k, v in values.items() if np.isfinite(v)}
        if "linear_probe" in include:
            labels = self.labels if self.labels is not None else batch.get("label")
            results = {
                side: self._probe(encoder, inputs, labels)
                for side, encoder in (("a", encoder_a), ("b", encoder_b))
            }
            if results["a"]["skipped"]:
                artifacts["linear_probes_skipped.json"] = {"reason": results["a"]["reason"]}
            else:
                metrics["linear_probe"] = {
                    f"{side}/{name}": float(accuracy)
                    for side, result in results.items()
                    for name, accuracy in result["per_layer"].items()
                } | {"chance": results["a"]["chance"]}
        artifacts["summary.json"] = {
            "config": config.model_dump(mode="json"),
            "windows": len(inputs["x"]),
            "metrics": metrics,
        }
        write_artifacts(artifacts, config.output_dir / (self.name or "unnamed"))
        return {"metrics": metrics, "artifacts": artifacts}

    def _tokens(self, first: Encoder, second: Encoder, inputs: Windows) -> tuple[Any, Any, Any]:
        """The same tokens from the layers of two encoders, and which tokens are valid."""
        names = list(dict.fromkeys([*self.layer_names, "output"]))
        a = layer_activations(first, inputs, names)
        valid = valid_tokens(a["output"])
        a = select_tokens(a, valid, self.config.max_tokens)
        b = select_tokens(layer_activations(second, inputs, names), valid, self.config.max_tokens)
        a, b = ({name: x[name] for name in self.layer_names} for x in (a, b))
        return a, b, valid

    def _run_cka(self, base: Any, adapted: Any, metrics: Any, artifacts: Any) -> None:
        result = cka_matrix(base, adapted, self.config.cka.kernel, self.config.cka.sigma)
        metrics |= _named("cka", result["per_layer"])
        artifacts["cka_matrix.npy"] = result["matrix"].numpy()
        artifacts["layer_order.json"] = result["layer_order"]

    def _run_procrustes(self, base: Any, adapted: Any, metrics: Any) -> None:
        distances = procrustes_per_layer(base, adapted)
        metrics |= _named("procrustes", distances)
        relative = {
            name: tf.math.divide_no_nan(distance, spread(base[name]))
            for name, distance in distances.items()
        }
        metrics |= _named("procrustes_relative", relative)

    def _run_attention_divergence(
        self, inputs: Windows, valid: tf.Tensor, metrics: Any, artifacts: Any
    ) -> None:
        # Each portion gives a mean over its valid rows, so it counts by their number.
        rows = valid.numpy().sum(axis=1) + self.encoder.config.n_register_tokens
        names = [f"block_{i}" for i in range(self.encoder.config.depth)]
        heads, start = np.zeros((len(names), self.encoder.config.heads)), 0
        for part in split_windows(self.encoder, inputs):
            result = self._compare_attention(self.encoder.prepare(part))
            end = start + len(part["x"])
            weight = rows[start:end].sum() / rows.sum()
            heads += np.stack([result[name].numpy() for name in names]) * weight
            start = end
        for name, row in zip(names, heads, strict=True):
            if self.config.attention_divergence.reduce == "mean":
                metrics[f"jsd/{name}_attention"] = float(row.mean())
            else:
                metrics |= {
                    f"jsd/{name}_attention_head_{i}": float(value) for i, value in enumerate(row)
                }
        artifacts["jsd_heatmap.npz"] = {"jsd": heads, "blocks": np.array(names)}

    def _run_linear_probe(
        self, inputs: Windows, labels: Any, step: int, metrics: Any, artifacts: Any
    ) -> None:
        result = self._probe(self.adapted, inputs, labels)
        if result["skipped"]:
            artifacts["linear_probes_skipped.json"] = {"reason": result["reason"]}
            return
        # The frozen encoder gives the same scores every time, so they are computed once.
        if self._base_scores is None or self._base_scores[0] is not inputs["x"]:
            self._base_scores = inputs["x"], self._probe(self.encoder, inputs, labels)
        before = self._base_scores[1]["per_layer"]
        metrics |= _named("linear_probe/accuracy", result["per_layer"], "_")
        metrics |= _named("linear_probe/base_accuracy", before, "_")
        metrics["linear_probe/chance"] = result["chance"]
        artifacts["linear_probes.pkl"] = {
            "step": step,
            "models": {name: probe.model for name, probe in result["probes"].items()},
            "best_layer": result["best_layer"],
            "pooling": self.config.linear_probe.pooling,
            "sklearn_version": sklearn.__version__,
        }

    def _probe(self, encoder: Encoder, inputs: Windows, labels: Any) -> dict[str, Any]:
        settings, times = self.config.linear_probe, count_times(encoder, inputs)
        parts: list[dict[str, Array]] = []
        if labels is not None:
            for part in split_windows(encoder, inputs):
                values = encoder.get_layer_activations(part, [*self.layer_names, "output"])
                valid = valid_tokens(values["output"])
                parts.append(
                    {
                        name: pool_tokens(values[name], settings.pooling, times, valid).numpy()
                        for name in self.layer_names
                    }
                )
        names = self.layer_names if parts else ()
        pooled = {name: np.concatenate([part[name] for part in parts]) for name in names}
        return probe_all_layers(pooled, labels, self.layer_names, settings.C, settings.cv_folds)

    def _run_weight_delta(self, metrics: Any, artifacts: Any) -> None:
        result = delta_per_module(self.adapted, self.config.weight_delta.aggregate)
        metrics |= _named("weight_delta/frobenius", result["block_importance"])
        artifacts["delta_spectra.npz"] = {
            path: values["svd_spectrum"] for path, values in result["modules"].items()
        }

    def _run_layer_ablation(
        self, inputs: Windows, labels: Any, metrics: Any, artifacts: Any
    ) -> None:
        settings, linear = self.config.layer_ablation, self.config.linear_probe
        few, names = _take(inputs, settings.batch_size), list(self.layer_names)
        result = ablation_effect(
            self.adapted,
            None,
            layer_activations(self.encoder, few, names),
            few,
            self.ablated_layers,
            names,
            kernel=self.config.cka.kernel,
            sigma=self.config.cka.sigma,
            max_tokens=self.config.max_tokens,
            labels=labels if linear.enabled else None,
            labelled_inputs=inputs,
            linear_probe=linear,
        )
        effects = {block_name(i): v for i, v in result["per_ablated_layer"].items()}
        for block, effect in effects.items():
            metrics[f"ablation/cka_delta_{block}"] = effect["cka_delta"]
            # The mean hides late blocks, which leave most layers alone, so also the last one.
            metrics[f"ablation/{_flat(names[-1])}_cka_delta_{block}"] = effect[
                "cka_delta_by_layer"
            ][names[-1]]
            if effect["probe_delta"] is not None:
                metrics[f"ablation/probe_delta_{block}"] = effect["probe_delta"]
        artifacts["ablation.json"] = effects


def write_artifacts(artifacts: Mapping[str, Any], folder: Path) -> dict[str, Path]:
    """Write each artifact in the format that its name ends with, and return the paths.

    Those of an earlier run that are not written again are removed, because they would not
    belong to the others.
    A pickle can run code when it is opened: only open those that you have written yourself.
    """
    folder.mkdir(parents=True, exist_ok=True)
    for name in set(FILES) - set(artifacts):
        (folder / name).unlink(missing_ok=True)
    paths = {}
    for name, content in artifacts.items():
        path = paths[name] = folder / name
        if path.suffix == ".npy":
            np.save(path, content)
        elif path.suffix == ".npz":
            np.savez_compressed(path, **content)
        elif path.suffix == ".json":
            path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
        elif path.suffix == ".pkl":
            path.write_bytes(pickle.dumps(content))
        else:
            raise ValueError(f"no format for {name}")
    return paths


def _take(inputs: Windows, count: int) -> dict[str, Any]:
    chosen = evenly_spaced(len(inputs["x"]), count)
    return {name: np.asarray(values)[chosen] for name, values in inputs.items()}


def _flat(layer: str) -> str:
    """A layer's name without slashes: MLflow's file store would take them for folders, and
    could then not hold both ``block_0`` and ``block_0/mlp``."""
    return layer.replace("/", "_")


def _named(prefix: str, values: Mapping[str, Any], separator: str = "/") -> dict[str, float]:
    return {f"{prefix}{separator}{_flat(name)}": float(value) for name, value in values.items()}
