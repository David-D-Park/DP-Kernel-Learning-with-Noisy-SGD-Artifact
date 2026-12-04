"""Deterministic discovery of paired experiment result arrays."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re


RESULT_RE = re.compile(
    r"^(?P<algorithm>.+)_(?P<split>val|test)_ERROR_"
    r"(?P<loss>.+)_with_(?P<feature_map>RFF|RP|Nystrom)_under_"
    r"(?P<device>.+)\.npy$"
)


@dataclass(frozen=True)
class DiscoveryResult:
    selected: dict[tuple[str, str, str, str], dict[str, str]]
    incomplete: list[dict[str, object]]
    ignored_non_mse_closed_form: list[str]


def device_selection_key(device: str) -> tuple[int, int, str]:
    """Prefer GPU output, then cuda_0/GPU, with a stable tie-break."""
    lower = device.lower()
    is_gpu = lower == "gpu" or lower.startswith("cuda")
    is_primary = lower in {"gpu", "cuda_0"}
    return int(is_gpu), int(is_primary), device


def discover_result_pairs(result_dir: str | Path) -> DiscoveryResult:
    """Choose one complete validation/test pair per algorithm/loss/map.

    Validation and test are always selected from the same device suffix.
    Historical non-MSE Closed_Form arrays are intentionally ignored.
    """
    result_dir = Path(result_dir)
    candidates: dict[
        tuple[str, str, str], dict[str, dict[str, str]]
    ] = {}
    ignored: list[str] = []

    for path in sorted(result_dir.glob("*.npy")):
        match = RESULT_RE.match(path.name)
        if not match:
            continue
        item = match.groupdict()
        if item["algorithm"] == "Closed_Form" and item["loss"] != "MSE":
            ignored.append(path.name)
            continue
        run = (item["algorithm"], item["feature_map"], item["loss"])
        candidates.setdefault(run, {}).setdefault(item["device"], {})[
            item["split"]
        ] = path.name

    selected: dict[tuple[str, str, str, str], dict[str, str]] = {}
    incomplete: list[dict[str, object]] = []
    for (algorithm, feature_map, loss), by_device in sorted(candidates.items()):
        complete_devices = []
        for device, splits in sorted(by_device.items()):
            if {"val", "test"}.issubset(splits):
                complete_devices.append(device)
            else:
                incomplete.append(
                    {
                        "run": [algorithm, feature_map, loss],
                        "device": device,
                        "present_splits": sorted(splits),
                    }
                )
        if not complete_devices:
            continue
        device = max(complete_devices, key=device_selection_key)
        for split in ("val", "test"):
            selected[(algorithm, feature_map, split, loss)] = {
                "file": by_device[device][split],
                "device": device,
            }

    return DiscoveryResult(selected, incomplete, ignored)
