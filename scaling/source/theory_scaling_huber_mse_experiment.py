#!/usr/bin/env python3
"""Huber-training experiment for theory-predicted sample-size scaling laws.

The data distribution has capacity exponent alpha=1/2 and source exponent
r=3/4.  The script calibrates constants at n=2048 using an independent
validation set, freezes them, and then compares paper-noise Noisy-SGD with
Huber objective perturbation. All methods are reported using prediction MSE
so the new curves can be combined with the earlier squared-loss baselines.
Wall-clock timing is retained only as an
implementation diagnostic; the paper-facing output is the loss-versus-sample-
size plot.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


ALPHA = 0.5
SOURCE_R = 0.75
EPSILON = 1.0
GRADIENT_CLIP = 2.0
Y_BOUND = 0.6
TARGET_BOUND = 0.5
TARGET_FREQUENCIES = 4096
BASE_SEED = 20261101
CSV_FIELDS = [
    "method", "rep", "n", "M", "b", "T", "eta", "G", "epsilon",
    "delta", "ridge_lambda", "cM", "cb", "cT", "cE", "excess_loss",
    "unclipped_excess_loss", "validation_loss", "train_time_seconds",
    "search_time_seconds", "clip_fraction", "privacy_batch_lower_bound",
    "privacy_batch_ratio",
]


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-sizes", default="512,1024,2048,4096,8192")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--test-size", type=int, default=32768)
    parser.add_argument("--calibration-reps", type=int, default=3)
    parser.add_argument("--skip-calibration", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--reference-results", type=Path, default=None)
    return parser.parse_args()


def resolve_device(device_name: str) -> torch.device:
    device = torch.device(device_name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available on this compute node")
        torch.cuda.set_device(device)
    elif device.type != "cpu":
        raise ValueError(f"Unsupported device={device_name!r}")
    return device


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def append_row(path: Path, row: dict[str, object]) -> None:
    new_file = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in CSV_FIELDS})
        handle.flush()
        os.fsync(handle.fileno())


def existing_keys(path: Path) -> set[tuple[str, int, int]]:
    if not path.exists():
        return set()
    with path.open(newline="") as handle:
        return {
            (row["method"], int(row["rep"]), int(row["n"]))
            for row in csv.DictReader(handle)
        }


def target_coefficients() -> np.ndarray:
    j = np.arange(1, TARGET_FREQUENCIES + 1, dtype=np.float64)
    eigenvalues = 3.0 / (math.pi**2 * j**2)
    rng = np.random.default_rng(BASE_SEED)
    signs = rng.choice(np.array([-1.0, 1.0]), size=len(j))
    g = signs / (np.sqrt(j) * np.log(j + 1.0))
    g /= np.linalg.norm(g)
    theta = eigenvalues**SOURCE_R * g
    uniform_bound = math.sqrt(2.0) * np.sum(np.abs(theta))
    return theta * (TARGET_BOUND / uniform_bound)


TARGET_THETA = target_coefficients()


def target_function(x: np.ndarray, chunk: int = 1024) -> np.ndarray:
    result = np.empty(len(x), dtype=np.float64)
    j = np.arange(1, TARGET_FREQUENCIES + 1, dtype=np.float64)
    weighted = math.sqrt(2.0) * TARGET_THETA
    for start in range(0, len(x), chunk):
        stop = min(start + chunk, len(x))
        angles = 2.0 * math.pi * x[start:stop, None] * j[None, :]
        result[start:stop] = np.cos(angles) @ weighted
    return result


def make_base_data(max_n: int, test_size: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    x_train = rng.random(max_n)
    x_val = rng.random(max_n)
    x_test = rng.random(test_size)
    f_train = target_function(x_train)
    f_val = target_function(x_val)
    f_test = target_function(x_test)
    y_train = f_train + rng.uniform(-0.1, 0.1, max_n)
    y_val = f_val + rng.uniform(-0.1, 0.1, max_n)
    return {
        "x_train": x_train,
        "x_val": x_val,
        "x_test": x_test,
        "y_train": y_train,
        "y_val": y_val,
        "f_test": f_test,
    }


def feature_dimension(n: int, c_m: float) -> int:
    # Paired sine/cosine features require an even total dimension.
    return max(8, 2 * int(math.ceil(c_m * n**0.625 / 2.0)))


def sample_frequencies(max_m: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.zipf(2.0, size=max_m // 2).astype(np.float64)


def rff(x: np.ndarray, frequencies: np.ndarray, m: int) -> np.ndarray:
    q = m // 2
    angles = 2.0 * math.pi * x[:, None] * frequencies[None, :q]
    scale = 1.0 / math.sqrt(q)
    return np.concatenate((np.cos(angles), np.sin(angles)), axis=1) * scale


def to_tensor(value: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(value, dtype=torch.float64, device=device)


def clipped_predictions(z: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return torch.clamp(z @ w, -Y_BOUND, Y_BOUND)


def validation_loss(z: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> float:
    residual = clipped_predictions(z, w) - y
    return float(torch.mean(residual.square()).item())


def test_losses(z: torch.Tensor, f_star: torch.Tensor, w: torch.Tensor) -> tuple[float, float]:
    raw = z @ w
    clipped = torch.clamp(raw, -Y_BOUND, Y_BOUND)
    return (
        float(torch.mean((clipped - f_star).square()).item()),
        float(torch.mean((raw - f_star).square()).item()),
    )


def noisy_sgd_fit(
    z: torch.Tensor,
    y: torch.Tensor,
    *,
    eta: float,
    b: int,
    steps: int,
    sigma: float,
    seed: int,
    without_replacement: bool = False,
) -> tuple[torch.Tensor, float]:
    generator = torch.Generator(device=z.device)
    generator.manual_seed(seed)
    n, m = z.shape
    w = torch.zeros(m, dtype=z.dtype, device=z.device)
    w_sum = torch.zeros_like(w)
    count = 0
    clipped_count = 0
    total_count = 0
    for iteration in range(steps):
        if without_replacement:
            indices = torch.randperm(n, generator=generator, device=z.device)[:b]
        else:
            indices = torch.randint(0, n, (b,), generator=generator, device=z.device)
        z_batch = z[indices]
        residual_gradient = torch.clamp(
            z_batch @ w - y[indices],
            min=-1.0,
            max=1.0,
        )
        gradients = residual_gradient[:, None] * z_batch
        norms = torch.linalg.vector_norm(gradients, dim=1)
        scales = torch.clamp(GRADIENT_CLIP / torch.clamp(norms, min=1e-15), max=1.0)
        clipped_count += int(torch.count_nonzero(scales < 1.0).item())
        total_count += b
        gradient = torch.mean(gradients * scales[:, None], dim=0)
        noise = torch.randn(m, dtype=z.dtype, device=z.device, generator=generator)
        w -= eta * (gradient + sigma * noise)
        if iteration + 1 >= max(1, steps // 2):
            w_sum += w
            count += 1
    return w_sum / count, clipped_count / total_count


def output_perturbation_sigma(n: int, steps: int, eta: float, delta: float) -> float:
    # Same stability-based RFF baseline formula used by parameter_generation.py,
    # specialized to an exactly norm-one feature map and epsilon=1.
    c_value = 4.0 * math.sqrt(2.0 * math.log(2.0 / delta)) / EPSILON
    term = Y_BOUND * (1.0 + eta * math.sqrt(steps))
    prefactor = (
        4.0
        * math.e
        * eta**2
        * steps
        / n
        * (1.0 + c_value)
        * (1.0 + steps / n * (1.0 + c_value))
    )
    return math.sqrt(prefactor * term**2 * 2.0 * math.log(2.5 / delta)) / EPSILON


def output_perturbation_fit(
    z: torch.Tensor,
    y: torch.Tensor,
    *,
    eta: float,
    steps: int,
    delta: float,
    seed: int,
) -> torch.Tensor:
    generator = torch.Generator(device=z.device)
    generator.manual_seed(seed)
    n, m = z.shape
    w = torch.zeros(m, dtype=z.dtype, device=z.device)
    for _ in range(steps):
        index = int(torch.randint(0, n, (), generator=generator, device=z.device).item())
        w -= eta * ((z[index] @ w - y[index]) * z[index])
    sigma = output_perturbation_sigma(n, steps, eta, delta)
    noise = torch.randn(m, dtype=z.dtype, device=z.device, generator=generator)
    return w + sigma * noise


def ridge_noise_scales(n: int, delta: float) -> tuple[float, float]:
    base = 2.0 * (1.0 + math.sqrt(2.0 * math.log(2.0 / delta))) / (EPSILON * n)
    return 2.0 * base, math.sqrt(2.0) * Y_BOUND * base


def private_ridge_fit(
    z: torch.Tensor,
    y: torch.Tensor,
    *,
    ridge_lambda: float,
    delta: float,
    seed: int,
) -> torch.Tensor:
    generator = torch.Generator(device=z.device)
    generator.manual_seed(seed)
    n, m = z.shape
    covariance = (z.T @ z) / n
    moment = (z.T @ y) / n
    sigma_a, sigma_u = ridge_noise_scales(n, delta)
    noise = torch.randn((m, m), dtype=z.dtype, device=z.device, generator=generator)
    noise = (noise + noise.T) / 2.0
    covariance += sigma_a * noise
    moment += sigma_u * torch.randn(m, dtype=z.dtype, device=z.device, generator=generator)
    identity = torch.eye(m, dtype=z.dtype, device=z.device)
    return torch.linalg.solve(covariance + ridge_lambda * identity, moment)


def private_ridge_statistics(
    z: torch.Tensor,
    y: torch.Tensor,
    *,
    delta: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build one privatized sufficient-statistic pair shared across lambdas."""
    generator = torch.Generator(device=z.device)
    generator.manual_seed(seed)
    n, m = z.shape
    covariance = (z.T @ z) / n
    moment = (z.T @ y) / n
    sigma_a, sigma_u = ridge_noise_scales(n, delta)
    noise = torch.randn((m, m), dtype=z.dtype, device=z.device, generator=generator)
    covariance += sigma_a * (noise + noise.T) / 2.0
    moment += sigma_u * torch.randn(m, dtype=z.dtype, device=z.device, generator=generator)
    return covariance, moment


def objective_perturbation_fit(
    z_train: torch.Tensor,
    y_train: torch.Tensor,
    z_val: torch.Tensor,
    y_val: torch.Tensor,
    *,
    n: int,
    delta: float,
    seed: int,
    lambda_constants=(0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0),
) -> tuple[torch.Tensor, float, float, float]:
    """Fit Huber objective perturbation using the project's RFF constants."""
    start = time.perf_counter()
    base_lambdas = np.asarray(lambda_constants)
    candidates = base_lambdas / math.sqrt(n)
    structural_minimum = (
        1.0 / n / math.expm1(EPSILON / 4.0)
    )
    candidates = np.maximum(candidates, structural_minimum)
    noise_scale = (
        2.0
        * math.sqrt(2.0 * math.log(2.0 / delta) + EPSILON)
        / (EPSILON * n)
    )

    scores: list[float] = []
    fitted: list[torch.Tensor] = []
    for index, ridge_lambda in enumerate(candidates):
        generator = torch.Generator(device=z_train.device)
        generator.manual_seed(seed + index)
        perturbation = noise_scale * torch.randn(
            z_train.shape[1],
            dtype=z_train.dtype,
            device=z_train.device,
            generator=generator,
        )
        w = torch.zeros(
            z_train.shape[1],
            dtype=z_train.dtype,
            device=z_train.device,
            requires_grad=True,
        )
        optimizer = torch.optim.LBFGS(
            [w],
            lr=1.0,
            max_iter=100,
            tolerance_grad=1e-9,
            tolerance_change=1e-9,
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            residual = z_train @ w - y_train
            absolute = residual.abs()
            empirical = torch.where(
                absolute <= 1.0,
                0.5 * residual.square(),
                absolute - 0.5,
            ).mean()
            regularizer = 0.5 * float(ridge_lambda) * w.square().sum()
            # ``noise_scale`` is already the coefficient of the linear term
            # in the average objective and already contains its 1/n factor.
            perturbation_term = torch.dot(perturbation, w)
            objective = empirical + regularizer + perturbation_term
            objective.backward()
            return objective

        optimizer.step(closure)
        fitted_w = w.detach().clone()
        fitted.append(fitted_w)
        scores.append(validation_loss(z_val, y_val, fitted_w))

    selected = int(np.argmin(scores))
    return (
        fitted[selected],
        float(candidates[selected]),
        float(scores[selected]),
        time.perf_counter() - start,
    )


def prepare_features(
    data: dict[str, np.ndarray],
    frequencies: np.ndarray,
    n: int,
    m: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        to_tensor(rff(data["x_train"][:n], frequencies, m), device),
        to_tensor(rff(data["x_val"][:n], frequencies, m), device),
        to_tensor(rff(data["x_test"], frequencies, m), device),
    )


def calibrate(
    output_dir: Path,
    calibration_reps: int,
    device: torch.device,
) -> dict[str, float]:
    n = 2048
    delta = n**-2
    seeds = [BASE_SEED + 1000 + rep for rep in range(calibration_reps)]
    data_by_seed = {seed: make_base_data(n, 0, seed) for seed in seeds}
    max_m = feature_dimension(n, 2.0)
    frequencies = {
        seed: sample_frequencies(max_m, seed + 50000) for seed in seeds
    }

    stage1: list[dict[str, float]] = []
    for c_m in (0.5, 1.0, 2.0):
        for c_b in (0.5, 1.0, 2.0):
            scores = []
            m = feature_dimension(n, c_m)
            b = min(n, max(1, int(round(c_b * n**0.75))))
            steps = max(1, int(round(4.0 * math.sqrt(n))))
            sigma = GRADIENT_CLIP * math.sqrt(8.0 * steps * math.log(1.0 / delta)) / n
            for seed in seeds:
                data = data_by_seed[seed]
                z_train = to_tensor(rff(data["x_train"], frequencies[seed], m), device)
                z_val = to_tensor(rff(data["x_val"], frequencies[seed], m), device)
                y_train = to_tensor(data["y_train"], device)
                y_val = to_tensor(data["y_val"], device)
                w, _ = noisy_sgd_fit(
                    z_train,
                    y_train,
                    eta=0.03,
                    b=b,
                    steps=steps,
                    sigma=sigma,
                    seed=seed + 100000,
                )
                scores.append(validation_loss(z_val, y_val, w))
            stage1.append({"cM": c_m, "cb": c_b, "score": float(np.mean(scores))})
    selected_stage1 = min(stage1, key=lambda item: item["score"])

    stage2: list[dict[str, float]] = []
    c_m = selected_stage1["cM"]
    c_b = selected_stage1["cb"]
    m = feature_dimension(n, c_m)
    b = min(n, max(1, int(round(c_b * n**0.75))))
    for c_t in (1.0, 2.0, 4.0, 8.0):
        for eta in (0.003, 0.01, 0.03, 0.1):
            scores = []
            steps = max(1, int(round(c_t * math.sqrt(n))))
            sigma = GRADIENT_CLIP * math.sqrt(8.0 * steps * math.log(1.0 / delta)) / n
            for seed in seeds:
                data = data_by_seed[seed]
                z_train = to_tensor(rff(data["x_train"], frequencies[seed], m), device)
                z_val = to_tensor(rff(data["x_val"], frequencies[seed], m), device)
                y_train = to_tensor(data["y_train"], device)
                y_val = to_tensor(data["y_val"], device)
                w, _ = noisy_sgd_fit(
                    z_train,
                    y_train,
                    eta=eta,
                    b=b,
                    steps=steps,
                    sigma=sigma,
                    seed=seed + 200000,
                )
                scores.append(validation_loss(z_val, y_val, w))
            stage2.append({"cT": c_t, "eta": eta, "score": float(np.mean(scores))})
    selected_stage2 = min(stage2, key=lambda item: item["score"])

    output_grid: list[dict[str, float]] = []
    for c_e in (0.1, 0.3, 1.0, 3.0):
        for eta in (0.001, 0.003, 0.01, 0.03, 0.1):
            scores = []
            steps = max(1, int(round(c_e * n)))
            for seed in seeds:
                data = data_by_seed[seed]
                z_train = to_tensor(rff(data["x_train"], frequencies[seed], m), device)
                z_val = to_tensor(rff(data["x_val"], frequencies[seed], m), device)
                y_train = to_tensor(data["y_train"], device)
                y_val = to_tensor(data["y_val"], device)
                w = output_perturbation_fit(
                    z_train,
                    y_train,
                    eta=eta,
                    steps=steps,
                    delta=delta,
                    seed=seed + 300000,
                )
                scores.append(validation_loss(z_val, y_val, w))
            output_grid.append({"cE": c_e, "eta": eta, "score": float(np.mean(scores))})
    selected_output = min(output_grid, key=lambda item: item["score"])

    result = {
        "cM": float(c_m),
        "cb": float(c_b),
        "cT": float(selected_stage2["cT"]),
        "noisy_eta": float(selected_stage2["eta"]),
        "output_cE": float(selected_output["cE"]),
        "output_eta": float(selected_output["eta"]),
        "stage1": stage1,
        "stage2": stage2,
        "output_grid": output_grid,
        "calibration_n": n,
        "calibration_reps": calibration_reps,
    }
    atomic_json(output_dir / "calibration.json", result)
    return result


def choose_ridge_lambda(
    z_train: torch.Tensor,
    y_train: torch.Tensor,
    z_val: torch.Tensor,
    y_val: torch.Tensor,
    *,
    n: int,
    delta: float,
    seed: int,
) -> tuple[float, float, float]:
    start = time.perf_counter()
    candidates = np.asarray((0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)) / math.sqrt(n)
    covariance, moment = private_ridge_statistics(
        z_train,
        y_train,
        delta=delta,
        seed=seed,
    )
    identity = torch.eye(z_train.shape[1], dtype=z_train.dtype, device=z_train.device)
    scores = []
    for ridge_lambda in candidates:
        try:
            w = torch.linalg.solve(covariance + float(ridge_lambda) * identity, moment)
            scores.append(validation_loss(z_val, y_val, w))
        except torch.linalg.LinAlgError:
            scores.append(float("inf"))
    selected = int(np.argmin(scores))
    return float(candidates[selected]), float(scores[selected]), time.perf_counter() - start


def production(
    output_dir: Path,
    sample_sizes: list[int],
    reps: int,
    test_size: int,
    calibration: dict[str, float],
    device: torch.device,
) -> None:
    results_path = output_dir / "results.csv"
    completed = existing_keys(results_path)
    max_n = max(sample_sizes)
    max_m = feature_dimension(max_n, float(calibration["cM"]))
    for rep in range(reps):
        data_seed = BASE_SEED + 10000 + rep
        data = make_base_data(max_n, test_size, data_seed)
        frequencies = sample_frequencies(max_m, data_seed + 50000)
        for n in sample_sizes:
            delta = n**-2
            m = feature_dimension(n, float(calibration["cM"]))
            z_train, z_val, z_test = prepare_features(data, frequencies, n, m, device)
            y_train = to_tensor(data["y_train"][:n], device)
            y_val = to_tensor(data["y_val"][:n], device)
            f_test = to_tensor(data["f_test"], device)

            method = "Noisy-SGD (Huber)"
            if (method, rep, n) not in completed:
                b = min(n, max(1, int(round(float(calibration["cb"]) * n**0.75))))
                steps = max(1, int(round(float(calibration["cT"]) * math.sqrt(n))))
                eta = float(calibration["noisy_eta"])
                sigma = GRADIENT_CLIP * math.sqrt(8.0 * steps * math.log(1.0 / delta)) / (n * EPSILON)
                synchronize(device)
                start = time.perf_counter()
                w, clip_fraction = noisy_sgd_fit(
                    z_train,
                    y_train,
                    eta=eta,
                    b=b,
                    steps=steps,
                    sigma=sigma,
                    seed=data_seed + 100000 + n,
                )
                synchronize(device)
                train_time = time.perf_counter() - start
                loss_value, raw_loss = test_losses(z_test, f_test, w)
                lower_bound = n * math.sqrt(EPSILON / (4.0 * steps))
                append_row(results_path, {
                    "method": method, "rep": rep, "n": n, "M": m, "b": b,
                    "T": steps, "eta": eta, "G": GRADIENT_CLIP,
                    "epsilon": EPSILON, "delta": delta, "cM": calibration["cM"],
                    "cb": calibration["cb"], "cT": calibration["cT"],
                    "excess_loss": loss_value, "unclipped_excess_loss": raw_loss,
                    "validation_loss": validation_loss(z_val, y_val, w),
                    "train_time_seconds": train_time, "search_time_seconds": 0.0,
                    "clip_fraction": clip_fraction,
                    "privacy_batch_lower_bound": lower_bound,
                    "privacy_batch_ratio": b / lower_bound,
                })
                completed.add((method, rep, n))

            method = "Objective perturbation (Huber)"
            if (method, rep, n) not in completed:
                objective_seed = data_seed + 300000 + n
                synchronize(device)
                start = time.perf_counter()
                w, ridge_lambda, val_loss, search_time = objective_perturbation_fit(
                    z_train,
                    y_train,
                    z_val,
                    y_val,
                    n=n,
                    delta=delta,
                    seed=objective_seed,
                )
                synchronize(device)
                train_time = time.perf_counter() - start
                loss_value, raw_loss = test_losses(z_test, f_test, w)
                append_row(results_path, {
                    "method": method, "rep": rep, "n": n, "M": m,
                    "epsilon": EPSILON, "delta": delta,
                    "ridge_lambda": ridge_lambda, "cM": calibration["cM"],
                    "excess_loss": loss_value, "unclipped_excess_loss": raw_loss,
                    "validation_loss": val_loss, "train_time_seconds": train_time,
                    "search_time_seconds": search_time,
                })
                completed.add((method, rep, n))


def load_rows(
    path: Path,
    *,
    loss_multiplier: float = 1.0,
) -> list[dict[str, object]]:
    with path.open(newline="") as handle:
        rows = []
        for row in csv.DictReader(handle):
            converted: dict[str, object] = dict(row)
            converted["rep"] = int(row["rep"])
            converted["n"] = int(row["n"])
            converted["excess_loss"] = (
                loss_multiplier * float(row["excess_loss"])
            )
            converted["train_time_seconds"] = float(
                row["train_time_seconds"]
            )
            rows.append(converted)
        return rows


def summarize_and_plot(
    output_dir: Path,
    reference_results,
) -> None:
    rows = load_rows(output_dir / "results.csv")
    if reference_results is not None:
        # The original exp39 script stored half-MSE. Multiplying by two puts
        # those curves on the true-MSE scale used by this run.
        rows.extend(load_rows(reference_results, loss_multiplier=2.0))
    methods = (
        "Noisy-SGD",
        "Noisy-SGD (Huber)",
        "Output perturbation",
        "Private ridge",
        "Objective perturbation (Huber)",
    )
    colors = {
        "Noisy-SGD": "#0072B2",
        "Noisy-SGD (Huber)": "#56B4E9",
        "Output perturbation": "#E69F00",
        "Private ridge": "#009E73",
        "Objective perturbation (Huber)": "#D55E00",
    }
    labels = {
        "Noisy-SGD": "Alg. 1",
        "Noisy-SGD (Huber)": "Alg. 2",
        "Output perturbation": "OutPert",
        "Private ridge": "Ridge",
        "Objective perturbation (Huber)": "ObjPert",
    }
    summary: dict[str, object] = {}
    fig, axis = plt.subplots(1, 1, figsize=(6.4, 4.6))
    for method in methods:
        method_rows = [row for row in rows if row["method"] == method]
        if not method_rows:
            continue
        ns = sorted({int(row["n"]) for row in method_rows})
        loss_means, loss_ci = [], []
        for n in ns:
            group = [row for row in method_rows if int(row["n"]) == n]
            losses = np.asarray([float(row["excess_loss"]) for row in group])
            loss_means.append(float(np.mean(losses)))
            loss_ci.append(float(1.96 * np.std(losses, ddof=1) / math.sqrt(len(losses))) if len(losses) > 1 else 0.0)
        if len(ns) >= 3:
            loss_slope = float(np.polyfit(np.log(ns), np.log(loss_means), 1)[0])
        else:
            loss_slope = float("nan")
        summary[method] = {
            "n": ns, "loss_mean": loss_means, "loss_ci95": loss_ci,
            "loss_loglog_slope": loss_slope,
        }
        label = f"{labels[method]} (slope {loss_slope:.2f})"
        axis.errorbar(ns, loss_means, yerr=loss_ci, marker="o", capsize=3, color=colors[method], label=label)

    noisy = summary.get("Noisy-SGD") or summary.get("Noisy-SGD (Huber)")
    if noisy:
        ns = np.asarray(noisy["n"], dtype=float)
        anchor = float(noisy["loss_mean"][0])
        axis.plot(ns, anchor * (ns / ns[0]) ** (-0.75), "k--", alpha=0.65, label=r"$n^{-3/4}$")
        axis.plot(ns, anchor * (ns / ns[0]) ** (-0.8), "k:", alpha=0.75, label=r"$n^{-4/5}$")

    axis.set(xscale="log", yscale="log", xlabel="Training sample size n", ylabel="Excess prediction MSE")
    axis.grid(True, which="both", alpha=0.25)
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "theory_scaling_mse_combined.png", dpi=220)
    fig.savefig(output_dir / "theory_scaling_mse_combined.pdf")
    plt.close(fig)
    atomic_json(output_dir / "summary.json", summary)


def main() -> None:
    args = get_args()
    #device = resolve_device(args.device)
    #args.output_dir.mkdir(parents=True, exist_ok=True)
    #sample_sizes = [int(value) for value in args.sample_sizes.split(",")]
    #calibration_path = args.output_dir / "calibration.json"
    #if args.skip_calibration:
    #    calibration = json.loads(calibration_path.read_text())
    #elif calibration_path.exists():
    #    calibration = json.loads(calibration_path.read_text())
    #else:
    #    calibration = calibrate(args.output_dir, args.calibration_reps, device)
    #production(args.output_dir, sample_sizes, args.reps, args.test_size, calibration, device)
    summarize_and_plot(args.output_dir, args.reference_results)
    print(json.dumps({"status": "complete", "output_dir": str(args.output_dir)}, indent=2))


if __name__ == "__main__":
    main()
