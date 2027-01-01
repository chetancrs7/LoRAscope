"""Makes an adapter the one that TensorFlow Serving serves.

MLflow decides which version that is: the one that the alias ``champion`` points to. This
command writes the encoder with this adapter as the next version of ``encoder_champion``.
TensorFlow Serving finds the new folder by itself and switches to it without a restart.
"""

import argparse
import datetime
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

from lorascope.api.errors import APIError
from lorascope.api.registry import AdapterRegistryClient
from lorascope.lora.adapter import REFS
from lorascope.serving.export import export_adapter_baked_savedmodel

ALIAS = "champion"
SERVING_MODEL = "encoder_champion"
SERVING_DIR = Path("outputs/serving/encoder_champion")
RECORDS = Path("outputs/promotions.jsonl")
#: The MLflow server of the stack in deploy/.
TRACKING_URI = "http://localhost:5000"


class Promotion(NamedTuple):
    """What ``promote`` did, or found already done."""

    record: dict[str, Any]
    is_new: bool


def promote(
    registry: AdapterRegistryClient,
    adapter: str,
    *,
    alias: str = ALIAS,
    serving_model: str = SERVING_MODEL,
    serving_dir: Path = SERVING_DIR,
    weights_dir: Path = REFS / "weights",
    records: Path = RECORDS,
) -> Promotion:
    """Export the version of ``adapter`` that ``alias`` points to, unless it is served already.

    Only the newest promotion of ``serving_model`` counts for that. An adapter that was served
    earlier can therefore be promoted again, which is how to go back to it.
    """
    found = registry.get_adapter(adapter, alias=alias)
    wanted = (found.name, found.version, alias)
    earlier = [r for r in read_records(records) if r["serving_model"] == serving_model]
    if earlier and Path(earlier[-1]["savedmodel_path"]).is_dir():
        last = earlier[-1]
        if (last["adapter_name"], last["adapter_version"], last["alias"]) == wanted:
            return Promotion(last, is_new=False)

    weights = registry.load_adapter(found.name, found.version)
    target = export_adapter_baked_savedmodel(
        weights_dir,
        weights,
        found.modality,
        serving_dir,
        registered=(found.name, found.version),
    )
    record = {
        "timestamp": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "adapter_name": found.name,
        "adapter_version": found.version,
        "alias": alias,
        "serving_model": serving_model,
        "savedmodel_version": int(target.name),
        "savedmodel_path": str(target),
        "encoder_sha": found.encoder_sha,
        "adapter_params": found.total_params,
    }
    records.parent.mkdir(parents=True, exist_ok=True)
    with records.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")
    return Promotion(record, is_new=True)


def read_records(path: Path) -> list[dict[str, Any]]:
    """All promotions so far, the oldest first."""
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--adapter", required=True, help="name of the registered model in MLflow")
    parser.add_argument("--alias", default=ALIAS)
    parser.add_argument("--version", help="first point the alias to this version")
    parser.add_argument("--serving-model", default=SERVING_MODEL)
    parser.add_argument("--serving-dir", type=Path, default=SERVING_DIR)
    parser.add_argument("--tracking-uri", default=TRACKING_URI)
    parser.add_argument("--weights-dir", type=Path, default=REFS / "weights")
    parser.add_argument("--records", type=Path, default=RECORDS)
    arguments = parser.parse_args(argv)
    registry = AdapterRegistryClient(arguments.tracking_uri)
    try:
        if arguments.version is not None:
            registry.set_alias(arguments.adapter, arguments.version, arguments.alias)
        promotion = promote(
            registry,
            arguments.adapter,
            alias=arguments.alias,
            serving_model=arguments.serving_model,
            serving_dir=arguments.serving_dir,
            weights_dir=arguments.weights_dir,
            records=arguments.records,
        )
    except APIError as error:
        details = f" ({error.details})" if error.details else ""
        print(f"ERROR: {error.message}{details}", file=sys.stderr)
        return 1
    finally:
        registry.close()
    record = promotion.record
    adapter = f"{record['adapter_name']}@{record['adapter_version']}"
    served = f"{record['serving_model']} version {record['savedmodel_version']}"
    if promotion.is_new:
        print(f"Promoted {adapter} (alias {record['alias']}) to {served}.")
    else:
        print(f"{adapter} (alias {record['alias']}) is already promoted to {served}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
