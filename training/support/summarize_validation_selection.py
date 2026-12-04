"""Summarize validation-selected test errors without generating plots."""

from __future__ import annotations

import argparse
import configparser
import hashlib
import json
from pathlib import Path

import numpy as np

from result_discovery import discover_result_pairs


def digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def parameter_axes(
    algorithm: str,
    params: np.lib.npyio.NpzFile,
    feature_map: str,
):
    training_key = "iteration" if "iteration" in params.files else "epoch"
    if algorithm == "Noisy_SGD":
        keys = [
            training_key,
            "batch_size",
            "stepsize",
            "gradient_clip",
            "k_mean_threshold",
            "kernel_bandwidth",
            "projection_dimension",
        ]
    elif algorithm == "Baseline":
        keys = [
            training_key,
            "stepsize",
            "k_mean_threshold",
            "kernel_bandwidth",
            "projection_dimension",
        ]
    elif algorithm in {"Closed_Form", "ObjPert"}:
        keys = [
            "ridge_lambda",
            "k_mean_threshold",
            "kernel_bandwidth",
            "projection_dimension",
        ]
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}")
    axes = []
    for key in keys:
        values = np.asarray(params[key]).reshape(-1)
        if key == "k_mean_threshold" and feature_map != "Nystrom":
            values = values[:1]
        axes.append((key, values))
    return axes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--algorithm", required=True)
    parser.add_argument("--loss", required=True)
    parser.add_argument("--feature-map", default="RFF")
    args = parser.parse_args()

    result_dir = args.experiment / "Results"
    discovery = discover_result_pairs(result_dir)
    val_info = discovery.selected[
        (args.algorithm, args.feature_map, "val", args.loss)
    ]
    test_info = discovery.selected[
        (args.algorithm, args.feature_map, "test", args.loss)
    ]
    if val_info["device"] != test_info["device"]:
        raise ValueError("Discovery returned a cross-device pair.")

    val_path = result_dir / val_info["file"]
    test_path = result_dir / test_info["file"]
    val = np.load(val_path)
    test = np.load(test_path)
    if val.shape != test.shape:
        raise ValueError(f"Shape mismatch: {val.shape} != {test.shape}")

    config = configparser.ConfigParser()
    config.read(args.experiment / "experiment_settings.ini")
    epsilons = [
        float(eval(item))
        for item in config["General"]["epsilon_list"].split(",")
    ]
    if val.shape[-1] != len(epsilons):
        raise ValueError("Saved epsilon axis does not match experiment settings.")

    with np.load(args.experiment / "parameter_generation" / "parameters.npz") as params:
        axes = parameter_axes(args.algorithm, params, args.feature_map)
        expected_shape = tuple(len(values) for _, values in axes)
        if val.shape[1:-1] != expected_shape:
            raise ValueError(
                f"Result grid {val.shape[1:-1]} does not match parameters "
                f"{expected_shape}."
            )
        mean_validation = val.mean(axis=0).reshape(-1, len(epsilons))
        best_flat = np.argmin(mean_validation, axis=0)
        epsilon_index = np.arange(len(epsilons))
        selected_test = test.reshape(test.shape[0], -1, len(epsilons))[
            :, best_flat, epsilon_index
        ]
        rows = []
        for index, epsilon in enumerate(epsilons):
            coordinates = np.unravel_index(best_flat[index], expected_shape)
            chosen = {
                name: values[coordinate].item()
                for (name, values), coordinate in zip(axes, coordinates)
            }
            rows.append(
                {
                    "epsilon": epsilon,
                    "validation_error": mean_validation[
                        best_flat[index], index
                    ].item(),
                    "test_error_mean": selected_test[:, index].mean().item(),
                    "test_error_sd": selected_test[:, index].std().item(),
                    "chosen": chosen,
                }
            )

    report = {
        "experiment": str(args.experiment.resolve()),
        "algorithm": args.algorithm,
        "loss": args.loss,
        "feature_map": args.feature_map,
        "device": val_info["device"],
        "validation_file": str(val_path.resolve()),
        "validation_sha256": digest(val_path),
        "test_file": str(test_path.resolve()),
        "test_sha256": digest(test_path),
        "shape": list(val.shape),
        "selection": "mean validation error; test evaluated only after selection",
        "rows": rows,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
