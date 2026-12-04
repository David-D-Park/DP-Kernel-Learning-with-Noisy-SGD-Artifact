from __future__ import annotations

import argparse
import ast
import configparser
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import zarr

"""
CPU example (also works without a CUDA-capable PyTorch installation):

python Noisy_SGD_runtime_benchmark_T.py \
  --exp 36 --gpu-usage 0 --loss-type MSE --repeats 15 \
  --cpu-threads 1

GPU example:
python Noisy_SGD_runtime_benchmark_T.py \
  --exp 36 --gpu-usage 1 --gpu-device 0 --loss-type MSE --repeats 15

CPU results default to a separate *_cpu.csv file to prevent mixing with
GPU measurements. Use --input on the plotting script to read that CSV.
"""


LOSS_TYPES = ("MSE", "Huber", "Smoothed_Hinge", "LogCosh")
CLASSIFICATION_DATASETS = {
    "MNIST",
    "SUSY",
    "HIGGS",
    "GasSensorArrayDrift",
    "Bank",
    "magic04",
}

RESULT_FIELDS = [
    "exp",
    "data_type",
    "feature_type",
    "device",
    "loss_type",
    "learning_random_seed",
    "k_index",
    "h_index",
    "epsilon_index",
    "epsilon",
    "projection_index",
    "projection_dimension",
    "iteration_index",
    "requested_iterations",
    "batch_size_index",
    "batch_size",
    "iterations",
    "realized_epochs",
    "stepsize_index",
    "stepsize",
    "gradient_clip_index",
    "gradient_clip",
    "noise_std",
    "num_classes",
    "parallel_stepsize_count",
    "parallel_gradient_clip_count",
    "parallel_configuration_count",
    "repeats",
    "warmup_steps",
    "runtime_seconds",
    "runtime_mean_seconds",
    "runtime_std_seconds",
    "runtime_median_seconds",
    "runtime_min_seconds",
    "runtime_max_seconds",
    "runtime_per_iteration_microseconds",
    "processed_examples_per_second",
    "performance_metric",
    "validation_size",
    "evaluation_test_size",
    "validation_performance_repeat_values",
    "validation_performance_mean",
    "validation_performance_std",
    "performance_repeat_values",
    "performance_mean",
    "performance_std",
]

RESUME_KEY_FIELDS = (
    "device",
    "loss_type",
    "learning_random_seed",
    "k_index",
    "epsilon_index",
    "projection_index",
    "iteration_index",
    "batch_size_index",
    "stepsize_index",
    "gradient_clip_index",
    "repeats",
    "validation_size",
)


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Measure isolated Noisy-SGD runtime on an RFF grid indexed by "
            "a fixed iteration count T rather than by epoch."
        )
    )
    parser.add_argument("--exp", type=int, default=32)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--learning-random-seed",
        "--learning_random_seed",
        dest="learning_random_seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--gpu-usage",
        "--gpu_usage",
        dest="gpu_usage",
        type=int,
        choices=(0, 1),
        default=0,
        help="0: CPU (default), 1: CUDA GPU.",
    )
    parser.add_argument(
        "--gpu-device",
        "--gpu_device",
        dest="gpu_device",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=1,
        help=(
            "PyTorch intra-op CPU threads. Default: 1, to reduce thread "
            "overhead for small minibatches and make timings reproducible. "
            "Benchmark alternative settings before increasing."
        ),
    )
    parser.add_argument(
        "--loss-type",
        "--loss_type",
        dest="loss_type",
        choices=LOSS_TYPES,
        default="Huber",
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument(
        "--validation-size",
        type=int,
        default=None,
        help=(
            "Number of configured held-out examples reserved for validation. "
            "The remaining held-out examples are used for final test MSE. "
            "By default, experiments 36-38 reserve half of the held-out set; "
            "other experiments preserve the legacy all-test behavior."
        ),
    )
    parser.add_argument("--weight-projection-radius", type=float, default=100000.0)
    parser.add_argument("--k-index", type=int, default=0)
    parser.add_argument("--epsilon-index", type=int, default=0)
    parser.add_argument(
        "--projection-indices",
        default="all",
        help="Index selection such as 'all', '0,2,4', or '0-3,7'.",
    )
    parser.add_argument(
        "--iteration-indices",
        default="all",
        help=(
            "Indices into parameters.npz['iteration'], such as 'all', "
            "'0,2,4', or '0-3,7'."
        ),
    )
    parser.add_argument(
        "--batch-size-indices",
        default="all",
        help="Index selection such as 'all', '0,2,4', or '0-3,6'.",
    )
    parser.add_argument(
        "--stepsize-indices",
        default="all",
        help=(
            "Step sizes vectorized inside every timed computational group. "
            "Defaults to all values."
        ),
    )
    parser.add_argument(
        "--gradient-clip-indices",
        default="all",
        help=(
            "Clipping values vectorized inside every timed computational "
            "group. Defaults to all values."
        ),
    )
    parser.add_argument(
        "--noise-std",
        type=float,
        default=None,
        help=(
            "Override noise_level_NoisySGD_RFF. Random Gaussian generation is "
            "still included in the timed loop."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="CSV destination. Defaults to Experiment_<exp>/Results/.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Do not skip combinations already present in the output CSV.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and report the grid without running SGD.",
    )
    args = parser.parse_args()

    if args.repeats < 1:
        parser.error("--repeats must be at least 1.")
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be at least 1.")
    if args.warmup_steps < 0:
        parser.error("--warmup-steps cannot be negative.")
    if args.validation_size is not None and args.validation_size < 0:
        parser.error("--validation-size cannot be negative.")
    if args.weight_projection_radius <= 0:
        parser.error("--weight-projection-radius must be positive.")
    return args


def safe_numeric_eval(expression: str):
    """Evaluate numeric config expressions such as ``10**(0)`` safely."""
    tree = ast.parse(expression, mode="eval")
    allowed_nodes = (
        ast.Expression,
        ast.List,
        ast.Tuple,
        ast.Constant,
        ast.BinOp,
        ast.UnaryOp,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.Pow,
        ast.USub,
        ast.UAdd,
        ast.Load,
    )
    for node in ast.walk(tree):
        if not isinstance(node, allowed_nodes):
            raise ValueError(f"Unsupported config expression: {expression!r}")
    return eval(compile(tree, "<config>", "eval"), {"__builtins__": {}}, {})


def parse_indices(selection: str, size: int, name: str) -> list[int]:
    if size < 1:
        raise ValueError(f"{name} has no available values.")
    if selection.strip().lower() == "all":
        return list(range(size))

    indices: set[int] = set()
    for token in selection.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            left, right = token.split("-", maxsplit=1)
            start = int(left)
            end = int(right)
            if end < start:
                raise ValueError(f"Invalid decreasing range {token!r} for {name}.")
            indices.update(range(start, end + 1))
        else:
            indices.add(int(token))

    result = sorted(indices)
    if not result:
        raise ValueError(f"No indices selected for {name}.")
    invalid = [index for index in result if index < 0 or index >= size]
    if invalid:
        raise IndexError(
            f"Invalid {name} indices {invalid}; valid range is 0 to {size - 1}."
        )
    return result


def setup_device(gpu_usage: int, gpu_device: int) -> torch.device:
    if gpu_usage == 1:
        if not torch.cuda.is_available():
            raise RuntimeError("--gpu-usage 1 was requested, but CUDA is unavailable.")
        if gpu_device < 0 or gpu_device >= torch.cuda.device_count():
            raise IndexError(
                f"CUDA device {gpu_device} is unavailable; found "
                f"{torch.cuda.device_count()} devices."
            )
        torch.cuda.set_device(gpu_device)
        return torch.device(f"cuda:{gpu_device}")
    return torch.device("cpu")


def load_targets(
    experiment_path: Path,
    data_type: str,
    loss_type: str,
    device: torch.device,
) -> torch.Tensor:
    if data_type == "Synthetic":
        raw = np.load(experiment_path / "generated_data" / "generated_data.npy")
        if raw.ndim < 3:
            raise ValueError(
                "Synthetic generated_data.npy must have at least three dimensions."
            )
        y_numpy = raw[:, :, 0]
        y = torch.from_numpy(np.asarray(y_numpy)).to(device=device, dtype=torch.float32)
        return y.unsqueeze(-1)

    raw = np.load(experiment_path.parent / data_type / "data_to_use.npy")
    y = torch.from_numpy(np.asarray(raw[:, :, 0])).to(device=device)

    if data_type == "YearPredictionMSD":
        return y.reshape(1, -1, 1).to(torch.float32) - 1966.5

    if data_type not in CLASSIFICATION_DATASETS:
        return y.reshape(1, -1, 1).to(torch.float32)

    labels = y.reshape(-1)
    unique_labels = torch.unique(labels, sorted=True)
    num_classes = int(unique_labels.numel())
    matches = labels.unsqueeze(-1) == unique_labels.unsqueeze(0)

    if loss_type == "Smoothed_Hinge":
        background_value = -1.0
    elif num_classes > 1:
        background_value = -1.0 / (num_classes - 1)
    else:
        background_value = -1.0

    encoded = torch.full(
        (labels.numel(), num_classes),
        background_value,
        dtype=torch.float32,
        device=device,
    )
    encoded = torch.where(matches, torch.ones_like(encoded), encoded)
    return encoded.unsqueeze(0)


def loss_gradient_wrt_prediction(
    prediction: torch.Tensor,
    target: torch.Tensor,
    loss_type: str,
) -> torch.Tensor:
    if loss_type == "MSE":
        return prediction - target

    if loss_type == "Huber":
        residual = prediction - target
        return torch.where(
            residual.abs() <= 1.0,
            residual,
            residual.sign(),
        )

    if loss_type == "Smoothed_Hinge":
        margin = target * prediction
        return torch.where(
            margin >= 1.0,
            torch.zeros_like(margin),
            torch.where(
                margin > 0.0,
                target * (margin - 1.0),
                -target,
            ),
        )

    if loss_type == "LogCosh":
        return torch.tanh(prediction - target)

    raise ValueError(f"Unsupported loss type: {loss_type}")


@torch.no_grad()
def run_noisy_sgd_once(
    features: torch.Tensor,
    targets: torch.Tensor,
    iterations: int,
    batch_size: int,
    stepsizes: torch.Tensor,
    gradient_clips: torch.Tensor,
    noise_stds: torch.Tensor,
    loss_type: str,
    weight_projection_radius: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """Run one isolated (M,T,b) group, vectorizing all eta/clip models.

    The gradient of a linear prediction for observation i and class c is
    x_i * dloss/dprediction. Thus its L2 norm is
    ||x_i||_2 * |dloss/dprediction|, calculated WITHOUT creating a large
    (eta, clip, batch, M, classes) per-example gradient tensor.

    This is algebraically identical to the original per-example clipping,
    with possible small differences from floating-point operation order.
    Every parallel hyperparameter configuration receives the same sampled
    minibatch at a given iteration.  This common-random-number design reduces
    comparison variance while preserving the marginal SGD distribution of
    every configuration.  Gaussian noise remains independent across models.
    """
    sample_size, projection_dimension = features.shape
    num_classes = targets.shape[-1]
    device = features.device
    dtype = features.dtype
    num_stepsizes = int(stepsizes.numel())
    num_clips = int(gradient_clips.numel())

    weights = torch.zeros(
        (num_stepsizes, num_clips, projection_dimension, num_classes),
        device=device,
        dtype=dtype,
    )
    averaged_weights = torch.zeros_like(weights)
    averaging_start = max(1, iterations // 2)
    averaging_count = 0

    for iteration in range(iterations):
        sample_indices = torch.randint(
            low=0,
            high=sample_size,
            size=(batch_size,),
            device=device,
            generator=generator,
        )
        x_batch = features[sample_indices]
        y_batch = targets[sample_indices]

        prediction = torch.einsum("bm,egmc->egbc", x_batch, weights)
        grad_prediction = loss_gradient_wrt_prediction(
            prediction, y_batch, loss_type
        )

        # (eta, clip, batch, 1): Frobenius norm of the joint multiclass
        # per-example parameter gradient, before clipping.
        feature_norms = torch.linalg.vector_norm(
            x_batch, ord=2, dim=-1, keepdim=True
        )
        output_gradient_norms = torch.linalg.vector_norm(
            grad_prediction,
            ord=2,
            dim=-1,
            keepdim=True,
        )
        gradient_norms = feature_norms * output_gradient_norms
        gradient_scales = torch.clamp(
            gradient_clips.view(1, num_clips, 1, 1)
            / gradient_norms.clamp_min(1e-12),
            max=1.0,
        )

        # (eta, clip, M, classes), without a 5-D intermediate.
        scaled_prediction_grads = grad_prediction * gradient_scales
        mean_gradient = torch.einsum(
            "bm,egbc->egmc", x_batch, scaled_prediction_grads
        ) / batch_size

        noise = torch.randn(
            weights.shape, device=device, dtype=dtype, generator=generator
        )
        noise.mul_(noise_stds.view(1, num_clips, 1, 1))
        weights.sub_(
            stepsizes.view(num_stepsizes, 1, 1, 1) * (mean_gradient + noise)
        )

        if loss_type != "MSE":
            weight_norms = torch.sqrt(
                weights.square().sum(dim=(2, 3), keepdim=True)
            )
            weight_scales = torch.clamp(
                weight_projection_radius / weight_norms.clamp_min(1e-12),
                max=1.0,
            )
            weights.mul_(weight_scales)

        if (iteration + 1) >= averaging_start:
            averaged_weights.add_(weights)
            averaging_count += 1

    return averaged_weights / averaging_count


@torch.no_grad()
def evaluate_models(
    weights: torch.Tensor,
    test_features: torch.Tensor,
    test_targets: torch.Tensor,
    is_classification: bool,
    prediction_bounds: tuple[float, float] | None,
) -> torch.Tensor:
    """Return one test error for every parallel eta/clip model."""
    predictions = torch.einsum(
        "nm,egmc->egnc",
        test_features,
        weights,
    )
    if is_classification:
        predicted_class = predictions.argmax(dim=-1)
        true_class = test_targets.argmax(dim=-1).view(1, 1, -1)
        return (predicted_class != true_class).to(torch.float32).mean(dim=-1)

    if prediction_bounds is not None:
        predictions = predictions.clamp(*prediction_bounds)
    residual = predictions - test_targets.view(
        1,
        1,
        test_targets.shape[0],
        test_targets.shape[1],
    )
    return residual.square().mean(dim=(-2, -1))


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def make_generator(device: torch.device, seed: int) -> torch.Generator:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return generator


def measure_configuration(
    *,
    features: torch.Tensor,
    targets: torch.Tensor,
    test_features: torch.Tensor,
    test_targets: torch.Tensor,
    validation_features: torch.Tensor | None,
    validation_targets: torch.Tensor | None,
    iterations: int,
    batch_size: int,
    stepsizes: torch.Tensor,
    gradient_clips: torch.Tensor,
    noise_stds: torch.Tensor,
    loss_type: str,
    projection_radius: float,
    repeats: int,
    base_seed: int,
    device: torch.device,
    is_classification: bool,
    prediction_bounds: tuple[float, float] | None,
) -> tuple[list[float], np.ndarray, np.ndarray | None]:
    runtimes: list[float] = []
    performance_values: list[np.ndarray] = []
    validation_performance_values: list[np.ndarray] = []
    for repeat_index in range(repeats):
        generator = make_generator(device, base_seed + repeat_index)
        synchronize(device)
        start = time.perf_counter()
        result = run_noisy_sgd_once(
            features=features,
            targets=targets,
            iterations=iterations,
            batch_size=batch_size,
            stepsizes=stepsizes,
            gradient_clips=gradient_clips,
            noise_stds=noise_stds,
            loss_type=loss_type,
            weight_projection_radius=projection_radius,
            generator=generator,
        )
        synchronize(device)
        runtimes.append(time.perf_counter() - start)
        performance = evaluate_models(
            weights=result,
            test_features=test_features,
            test_targets=test_targets,
            is_classification=is_classification,
            prediction_bounds=prediction_bounds,
        )
        synchronize(device)
        performance_values.append(performance.cpu().numpy())
        if validation_features is not None and validation_targets is not None:
            validation_performance = evaluate_models(
                weights=result,
                test_features=validation_features,
                test_targets=validation_targets,
                is_classification=is_classification,
                prediction_bounds=prediction_bounds,
            )
            synchronize(device)
            validation_performance_values.append(
                validation_performance.cpu().numpy()
            )
        del result
    stacked_validation = (
        np.stack(validation_performance_values, axis=0)
        if validation_performance_values
        else None
    )
    return runtimes, np.stack(performance_values, axis=0), stacked_validation


def canonical_resume_key(row: dict[str, object]) -> tuple[str, ...]:
    return tuple(str(row[field]) for field in RESUME_KEY_FIELDS)


def load_completed_keys(
    output_path: Path, device: torch.device
) -> set[tuple[str, ...]]:
    if not output_path.exists():
        return set()
    with output_path.open("r", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != RESULT_FIELDS:
            raise ValueError(
                f"Existing output schema does not match this script: {output_path}"
            )
        rows = list(reader)
        existing_devices = {row["device"] for row in rows}
        if existing_devices and existing_devices != {str(device)}:
            raise ValueError(
                f"Existing CSV {output_path} contains device(s) "
                f"{sorted(existing_devices)}, but the current device is "
                f"{device}. Use a separate --output for CPU and GPU timing."
            )
        return {canonical_resume_key(row) for row in rows}


def open_result_writer(output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not output_path.exists() or output_path.stat().st_size == 0
    handle = output_path.open("a", newline="", buffering=1)
    writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
    if needs_header:
        writer.writeheader()
    return handle, writer


def main() -> None:
    args = get_args()
    device = setup_device(args.gpu_usage, args.gpu_device)
    if device.type == "cpu":
        torch.set_num_threads(args.cpu_threads)

    experiment_path = args.project_root / f"Experiment_{args.exp}"
    parameter_path = experiment_path / "parameter_generation"
    feature_path = experiment_path / "feature_maps"
    results_path = experiment_path / "Results"

    config = configparser.ConfigParser()
    settings_path = experiment_path / "experiment_settings.ini"
    if not config.read(settings_path):
        raise FileNotFoundError(settings_path)

    data_type = config.get("General", "data_type")
    data_section = (
        "Synthetic_Data" if data_type == "Synthetic" else f"{data_type}_Data"
    )
    sample_size = config.getint(data_section, "train_sample_size")
    configured_test_size = config.getint(data_section, "test_sample_size")
    validation_size = args.validation_size
    if validation_size is None:
        validation_size = (
            configured_test_size // 2 if args.exp in (36, 37, 38) else 0
        )
    if validation_size >= configured_test_size:
        raise ValueError(
            "--validation-size must leave at least one final test example; "
            f"received validation_size={validation_size} and "
            f"test_sample_size={configured_test_size}."
        )
    evaluation_test_size = configured_test_size - validation_size
    is_classification = data_type in CLASSIFICATION_DATASETS
    epsilon_array = np.atleast_1d(
        np.asarray(
            safe_numeric_eval(config.get("General", "epsilon_list")),
            dtype=float,
        )
    )

    with np.load(parameter_path / "parameters.npz") as parameter_file:
        projection_dimensions = np.asarray(
            parameter_file["projection_dimension"],
            dtype=int,
        )
        if "iteration" not in parameter_file:
            raise KeyError(
                "parameters.npz must contain an 'iteration' array for the "
                "fixed-T runtime experiment."
            )
        iteration_values = np.atleast_1d(
            np.asarray(parameter_file["iteration"], dtype=float)
        )
        if (
            not np.all(np.isfinite(iteration_values))
            or np.any(iteration_values < 1)
            or not np.all(iteration_values == np.floor(iteration_values))
        ):
            raise ValueError(
                "parameters.npz['iteration'] must contain positive integer "
                f"iteration counts; received {iteration_values}."
            )
        iteration_array = iteration_values.astype(np.int64)
        stepsize_array = np.asarray(parameter_file["stepsize"], dtype=float)
        gradient_clip_array = np.asarray(
            parameter_file["gradient_clip"],
            dtype=float,
        )
        batch_size_array = np.asarray(parameter_file["batch_size"], dtype=int)

    meta = np.load(feature_path / "RFF_meta.npy", allow_pickle=True).item()
    offsets = np.asarray(meta["offsets"], dtype=int)
    h_dims = tuple(int(value) for value in meta["H_flat_dims"])
    if len(h_dims) != 4:
        raise ValueError(f"Expected four RFF H dimensions, received {h_dims}.")
    if len(offsets) != len(projection_dimensions) + 1:
        raise ValueError(
            "RFF offsets do not match the projection_dimension array: "
            f"offsets={offsets}, projection_dimension={projection_dimensions}."
        )
    if not np.array_equal(np.diff(offsets), projection_dimensions):
        raise ValueError(
            "Each RFF offset interval must equal its projection dimension: "
            f"diff(offsets)={np.diff(offsets)}, "
            f"projection_dimension={projection_dimensions}."
        )

    if args.epsilon_index < 0 or args.epsilon_index >= len(epsilon_array):
        raise IndexError(
            f"epsilon index {args.epsilon_index} is outside 0..{len(epsilon_array)-1}."
        )
    if args.k_index < 0 or args.k_index >= h_dims[3]:
        raise IndexError(f"k index {args.k_index} is outside 0..{h_dims[3]-1}.")

    # The historical RFF converter stores its nontrivial H coordinates as
    # (replicate, bandwidth), although metadata declares
    # (bandwidth, replicate). This benchmark fixes bandwidth index zero, so
    # select the corresponding legacy physical row explicitly.
    if h_dims[0] != 1 or h_dims[1] != 1:
        raise ValueError(f"Unexpected RFF H dimensions: {h_dims}.")
    h_index = args.k_index * h_dims[2]

    projection_indices = parse_indices(
        args.projection_indices,
        len(projection_dimensions),
        "projection_dimension",
    )
    iteration_indices = parse_indices(
        args.iteration_indices,
        len(iteration_array),
        "iteration",
    )
    batch_size_indices = parse_indices(
        args.batch_size_indices,
        len(batch_size_array),
        "batch_size",
    )

    stepsize_indices = parse_indices(
        args.stepsize_indices,
        len(stepsize_array),
        "stepsize",
    )
    gradient_clip_indices = parse_indices(
        args.gradient_clip_indices,
        len(gradient_clip_array),
        "gradient_clip",
    )

    noise_table = None
    if args.noise_std is None:
        with np.load(parameter_path / "noise_level.npz") as noise_file:
            noise_table = np.asarray(
                noise_file["noise_level_NoisySGD_RFF"],
                dtype=float,
            )
        expected_shape = (
            len(iteration_array),
            len(batch_size_array),
            len(gradient_clip_array),
            len(epsilon_array),
        )
        if noise_table.shape != expected_shape:
            raise ValueError(
                "Unexpected noise_level_NoisySGD_RFF shape: "
                f"expected {expected_shape}, received {noise_table.shape}."
                " Its first axis must correspond to parameters.npz['iteration']."
            )

    targets_all = load_targets(
        experiment_path,
        data_type,
        args.loss_type,
        device,
    )
    if args.k_index >= targets_all.shape[0]:
        raise IndexError(
            f"Target k index {args.k_index} is outside 0..{targets_all.shape[0]-1}."
        )
    required_target_count = sample_size + configured_test_size
    if targets_all.shape[1] < required_target_count:
        raise ValueError(
            f"Only {targets_all.shape[1]} targets are available for "
            f"train_sample_size + test_sample_size={required_target_count}."
        )
    targets = targets_all[args.k_index, :sample_size].contiguous()
    heldout_targets = targets_all[
        args.k_index,
        sample_size:required_target_count,
    ].contiguous()
    if validation_size:
        validation_targets = heldout_targets[:validation_size].contiguous()
        test_targets = heldout_targets[validation_size:].contiguous()
    else:
        validation_targets = None
        test_targets = heldout_targets
    num_classes = int(targets.shape[-1])

    if args.loss_type == "Smoothed_Hinge" and data_type not in CLASSIFICATION_DATASETS:
        raise ValueError("Smoothed_Hinge requires a classification dataset.")

    prediction_bounds: tuple[float, float] | None = None
    if not is_classification:
        if data_type == "Synthetic":
            with np.load(
                experiment_path / "experiment_setting.npz"
            ) as setting:
                coefficients = np.asarray(setting["coeffs"], dtype=float)
            coefficient_bound = max(
                np.sum(np.clip(coefficients, 0, None)),
                np.sum(np.clip(-coefficients, 0, None)),
            )
            upper_bound = (
                coefficient_bound
                + config.getfloat("Synthetic_Data", "noise_level")
            )
            prediction_bounds = (-upper_bound, upper_bound)
        elif config.has_option(data_section, "y_lower_bound") and config.has_option(
            data_section,
            "y_upper_bound",
        ):
            prediction_bounds = (
                config.getfloat(data_section, "y_lower_bound"),
                config.getfloat(data_section, "y_upper_bound"),
            )

    feature_store_path = feature_path / "RFF.zarr"
    feature_store = zarr.open(str(feature_store_path), mode="r")
    required_feature_count = sample_size + configured_test_size
    if feature_store.shape[0] < required_feature_count:
        raise ValueError(
            f"RFF.zarr contains only {feature_store.shape[0]} samples; "
            f"need {required_feature_count}."
        )
    if feature_store.shape[1] <= h_index:
        raise IndexError(
            f"RFF H index {h_index} is outside the stored size "
            f"{feature_store.shape[1]}."
        )

    if args.output is None:
        suffix = "_cpu" if device.type == "cpu" else ""
        output_path = results_path / (
            f"Noisy_SGD_runtime_T_grid_exp{args.exp}_{args.loss_type}{suffix}.csv"
        )
    else:
        output_path = args.output
        if not output_path.is_absolute():
            output_path = args.project_root / output_path

    computational_group_count = (
        len(projection_indices)
        * len(iteration_indices)
        * len(batch_size_indices)
    )
    iterations_per_repeat = (
        len(projection_indices)
        * len(batch_size_indices)
        * sum(
            int(iteration_array[iteration_index])
            for iteration_index in iteration_indices
        )
    )

    print(f"Device: {device}")
    if device.type == "cpu":
        print(f"PyTorch CPU intra-op threads: {torch.get_num_threads()}")
        print("CPU runtime includes all step-size/clip configurations "
              "in one parallelized group.")
    print(f"Experiment: {args.exp}, data: {data_type}, RFF H index: {h_index}")
    print(f"Loss: {args.loss_type}, classes/outputs: {num_classes}")
    print(
        "Held-out split: "
        f"validation={validation_size}, test={evaluation_test_size}"
    )
    print(f"Computational groups (M, T, batch): {computational_group_count}")
    print(
        "Parallel models per group (stepsize x clip): "
        f"{len(stepsize_indices)} x {len(gradient_clip_indices)} = "
        f"{len(stepsize_indices) * len(gradient_clip_indices)}"
    )
    print(f"Total timed runs: {computational_group_count * args.repeats}")
    print(f"Total SGD iterations: {iterations_per_repeat * args.repeats}")
    print(f"Output: {output_path}")

    if args.dry_run:
        return

    # Always validate the output's device, even when --no-resume is set;
    # mixing CPU and CUDA rows would invalidate runtime comparisons.
    existing_keys = load_completed_keys(output_path, device)
    completed_keys = set() if args.no_resume else existing_keys
    result_handle, writer = open_result_writer(output_path)
    started_at = time.perf_counter()
    completed_groups_this_run = 0
    written_rows_this_run = 0
    group_position = 0
    warmed_shapes: set[tuple[int, int, int, int, str]] = set()

    selected_stepsizes = torch.tensor(
        stepsize_array[stepsize_indices],
        device=device,
        dtype=torch.float32,
    )
    selected_gradient_clips = torch.tensor(
        gradient_clip_array[gradient_clip_indices],
        device=device,
        dtype=torch.float32,
    )
    parallel_configuration_count = (
        len(stepsize_indices) * len(gradient_clip_indices)
    )
    performance_metric = (
        "classification_error" if is_classification else "MSE"
    )

    try:
        for projection_index in projection_indices:
            projection_dimension = int(projection_dimensions[projection_index])
            start_offset = int(offsets[projection_index])
            end_offset = int(offsets[projection_index + 1])

            # Data transfer is deliberately outside every timed region.
            feature_numpy = np.asarray(
                feature_store[
                    :sample_size,
                    h_index,
                    start_offset:end_offset,
                ]
            )
            features = torch.from_numpy(feature_numpy).to(
                device=device,
                dtype=torch.float32,
            ).contiguous()
            heldout_feature_numpy = np.asarray(
                feature_store[
                    sample_size:required_feature_count,
                    h_index,
                    start_offset:end_offset,
                ]
            )
            heldout_features = torch.from_numpy(heldout_feature_numpy).to(
                device=device,
                dtype=torch.float32,
            ).contiguous()
            if validation_size:
                validation_features = heldout_features[
                    :validation_size
                ].contiguous()
                test_features = heldout_features[
                    validation_size:
                ].contiguous()
            else:
                validation_features = None
                test_features = heldout_features
            synchronize(device)

            for iteration_index in iteration_indices:
                requested_iterations = int(
                    iteration_array[iteration_index]
                )

                for batch_size_index in batch_size_indices:
                    batch_size = int(batch_size_array[batch_size_index])
                    # T is the controlled hyperparameter. Epoch is now a
                    # derived quantity and therefore increases linearly in b.
                    iterations = requested_iterations
                    realized_epochs = batch_size * iterations / sample_size
                    group_position += 1

                    pending_cells: list[
                        tuple[int, int, int, int, tuple[str, ...]]
                    ] = []
                    for eta_position, stepsize_index in enumerate(
                        stepsize_indices
                    ):
                        for clip_position, gradient_clip_index in enumerate(
                            gradient_clip_indices
                        ):
                            key_values = {
                                "device": str(device),
                                "loss_type": args.loss_type,
                                "learning_random_seed": args.learning_random_seed,
                                "k_index": args.k_index,
                                "epsilon_index": args.epsilon_index,
                                "projection_index": projection_index,
                                "iteration_index": iteration_index,
                                "batch_size_index": batch_size_index,
                                "stepsize_index": stepsize_index,
                                "gradient_clip_index": gradient_clip_index,
                                "repeats": args.repeats,
                                "validation_size": validation_size,
                            }
                            resume_key = canonical_resume_key(key_values)
                            if resume_key not in completed_keys:
                                pending_cells.append(
                                    (
                                        eta_position,
                                        clip_position,
                                        stepsize_index,
                                        gradient_clip_index,
                                        resume_key,
                                    )
                                )
                    if not pending_cells:
                        continue

                    if args.noise_std is None:
                        assert noise_table is not None
                        noise_std_values = np.asarray(
                            [
                                noise_table[
                                    iteration_index,
                                    batch_size_index,
                                    gradient_clip_index,
                                    args.epsilon_index,
                                ]
                                for gradient_clip_index in gradient_clip_indices
                            ],
                            dtype=float,
                        )
                    else:
                        noise_std_values = np.full(
                            len(gradient_clip_indices),
                            float(args.noise_std),
                            dtype=float,
                        )
                    noise_stds = torch.tensor(
                        noise_std_values,
                        device=device,
                        dtype=torch.float32,
                    )

                    warmup_key = (
                        projection_dimension,
                        batch_size,
                        num_classes,
                        parallel_configuration_count,
                        args.loss_type,
                    )
                    if (
                        args.warmup_steps > 0
                        and warmup_key not in warmed_shapes
                    ):
                        warmup_generator = make_generator(
                            device,
                            args.learning_random_seed,
                        )
                        warmup_result = run_noisy_sgd_once(
                            features=features,
                            targets=targets,
                            iterations=min(iterations, args.warmup_steps),
                            batch_size=batch_size,
                            stepsizes=selected_stepsizes,
                            gradient_clips=selected_gradient_clips,
                            noise_stds=noise_stds,
                            loss_type=args.loss_type,
                            weight_projection_radius=(
                                args.weight_projection_radius
                            ),
                            generator=warmup_generator,
                        )
                        synchronize(device)
                        del warmup_result
                        warmed_shapes.add(warmup_key)

                    combination_seed = (
                        args.learning_random_seed
                        + 1_000_003 * projection_index
                        + 100_003 * iteration_index
                        + 10_007 * batch_size_index
                        + 17 * args.epsilon_index
                    )
                    (
                        runtimes,
                        performance_values,
                        validation_performance_values,
                    ) = measure_configuration(
                        features=features,
                        targets=targets,
                        test_features=test_features,
                        test_targets=test_targets,
                        validation_features=validation_features,
                        validation_targets=validation_targets,
                        iterations=iterations,
                        batch_size=batch_size,
                        stepsizes=selected_stepsizes,
                        gradient_clips=selected_gradient_clips,
                        noise_stds=noise_stds,
                        loss_type=args.loss_type,
                        projection_radius=args.weight_projection_radius,
                        repeats=args.repeats,
                        base_seed=combination_seed,
                        device=device,
                        is_classification=is_classification,
                        prediction_bounds=prediction_bounds,
                    )

                    runtime_array = np.asarray(runtimes, dtype=float)
                    runtime_mean = float(runtime_array.mean())
                    runtime_std = float(
                        runtime_array.std(ddof=1)
                        if len(runtime_array) > 1
                        else 0.0
                    )
                    aggregate_processed_examples = (
                        iterations
                        * batch_size
                        * parallel_configuration_count
                    )

                    for (
                        eta_position,
                        clip_position,
                        stepsize_index,
                        gradient_clip_index,
                        resume_key,
                    ) in pending_cells:
                        cell_performance = performance_values[
                            :,
                            eta_position,
                            clip_position,
                        ]
                        if validation_performance_values is None:
                            cell_validation_performance = None
                        else:
                            cell_validation_performance = (
                                validation_performance_values[
                                    :,
                                    eta_position,
                                    clip_position,
                                ]
                            )
                        row = {
                            "exp": args.exp,
                            "data_type": data_type,
                            "feature_type": "RFF",
                            "device": str(device),
                            "loss_type": args.loss_type,
                            "learning_random_seed": args.learning_random_seed,
                            "k_index": args.k_index,
                            "h_index": h_index,
                            "epsilon_index": args.epsilon_index,
                            "epsilon": float(epsilon_array[args.epsilon_index]),
                            "projection_index": projection_index,
                            "projection_dimension": projection_dimension,
                            "iteration_index": iteration_index,
                            "requested_iterations": requested_iterations,
                            "batch_size_index": batch_size_index,
                            "batch_size": batch_size,
                            "iterations": iterations,
                            "realized_epochs": realized_epochs,
                            "stepsize_index": stepsize_index,
                            "stepsize": float(stepsize_array[stepsize_index]),
                            "gradient_clip_index": gradient_clip_index,
                            "gradient_clip": float(
                                gradient_clip_array[gradient_clip_index]
                            ),
                            "noise_std": float(
                                noise_std_values[clip_position]
                            ),
                            "num_classes": num_classes,
                            "parallel_stepsize_count": len(stepsize_indices),
                            "parallel_gradient_clip_count": len(
                                gradient_clip_indices
                            ),
                            "parallel_configuration_count": (
                                parallel_configuration_count
                            ),
                            "repeats": args.repeats,
                            "warmup_steps": args.warmup_steps,
                            "runtime_seconds": json.dumps(runtimes),
                            "runtime_mean_seconds": runtime_mean,
                            "runtime_std_seconds": runtime_std,
                            "runtime_median_seconds": float(
                                np.median(runtime_array)
                            ),
                            "runtime_min_seconds": float(runtime_array.min()),
                            "runtime_max_seconds": float(runtime_array.max()),
                            "runtime_per_iteration_microseconds": (
                                1e6 * runtime_mean / iterations
                            ),
                            "processed_examples_per_second": (
                                aggregate_processed_examples / runtime_mean
                            ),
                            "performance_metric": performance_metric,
                            "validation_size": validation_size,
                            "evaluation_test_size": evaluation_test_size,
                            "validation_performance_repeat_values": (
                                json.dumps(cell_validation_performance.tolist())
                                if cell_validation_performance is not None
                                else ""
                            ),
                            "validation_performance_mean": (
                                float(cell_validation_performance.mean())
                                if cell_validation_performance is not None
                                else ""
                            ),
                            "validation_performance_std": (
                                float(
                                    cell_validation_performance.std(ddof=1)
                                    if len(cell_validation_performance) > 1
                                    else 0.0
                                )
                                if cell_validation_performance is not None
                                else ""
                            ),
                            "performance_repeat_values": json.dumps(
                                cell_performance.tolist()
                            ),
                            "performance_mean": float(
                                cell_performance.mean()
                            ),
                            "performance_std": float(
                                cell_performance.std(ddof=1)
                                if len(cell_performance) > 1
                                else 0.0
                            ),
                        }
                        writer.writerow(row)
                        completed_keys.add(resume_key)
                        written_rows_this_run += 1

                    completed_groups_this_run += 1
                    elapsed = time.perf_counter() - started_at
                    mean_group_time = elapsed / completed_groups_this_run
                    remaining_groups = max(
                        0,
                        computational_group_count - group_position,
                    )
                    estimated_remaining = mean_group_time * remaining_groups
                    selection_values = (
                        validation_performance_values
                        if validation_performance_values is not None
                        else performance_values
                    )
                    best_performance = float(
                        selection_values.mean(axis=0).min()
                    )
                    print(
                        f"[{group_position}/{computational_group_count}] "
                        f"M={projection_dimension:4d}, "
                        f"T={iterations:7d}, b={batch_size:4d}, "
                        f"epoch={realized_epochs:10.4g}: "
                        f"{runtime_mean:.6f} +/- {runtime_std:.6f} s, "
                        f"best {performance_metric}={best_performance:.6e} "
                        f"| estimated remaining {estimated_remaining/60:.1f} min"
                    )

            del features, test_features, heldout_features
            if validation_features is not None:
                del validation_features
            if device.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        result_handle.close()

    print(f"Completed {completed_groups_this_run} new computational groups.")
    print(f"Wrote {written_rows_this_run} eta/clip performance rows.")
    print(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
