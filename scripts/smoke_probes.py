"""Calls the probes of the analysis API: ``python -m scripts.smoke_probes http://localhost:8000``.

It takes the first adapter in MLflow and the first condition of the same modality.
"""

import json
import sys
from pathlib import Path
from typing import Any

import httpx2


def cka(api: httpx2.Client, adapter: str, other: str | None, condition: str) -> dict[str, Any]:
    body = {
        "adapter_a": {"name": adapter},
        "adapter_b": other and {"name": other},
        "condition": {"name": condition, "split": "val", "batch_size": 4, "seed": 42},
        "kernel": "linear",
    }
    response = api.post("/probes/cka", json=body)
    if response.is_error:
        raise SystemExit(f"ERROR: /probes/cka answered {response.status_code}: {response.text}")
    result: dict[str, Any] = response.json()
    return result


def main() -> None:
    url, manifest = sys.argv[1], Path("data/manifest.json")
    with httpx2.Client(base_url=url, timeout=300) as api:
        adapters = api.get("/adapters").raise_for_status().json()
        if not adapters:
            raise SystemExit("ERROR: MLflow has no adapters. Train one first: make train")
        adapter = adapters[0]
        conditions = json.loads(manifest.read_text("utf-8"))["conditions"]
        condition = next(c["name"] for c in conditions if c["modality"] == adapter["modality"])

        # An adapter and itself must agree completely. An adapter and the frozen encoder do not.
        same = cka(api, adapter["name"], adapter["name"], condition)["per_layer"]
        worst = max(abs(value - 1) for value in same.values())
        print(f"{adapter['name']} and itself: {len(same)} layers, CKA is 1 within {worst:.1e}")
        if worst > 1e-5:
            raise SystemExit("ERROR: the CKA of an adapter and itself must be 1 in every layer")
        frozen = cka(api, adapter["name"], None, condition)["per_layer"]
        low, high = min(frozen.values()), max(frozen.values())
        print(f"{adapter['name']} and the frozen encoder: CKA from {low:.3f} to {high:.3f}")
        if not 0 < low <= high <= 1 + 1e-5:
            raise SystemExit("ERROR: CKA must be between 0 and 1")


if __name__ == "__main__":
    main()
