
"""
python parameter_analyze.py --exp 30 --additional_budget 0
"""


import csv
import hashlib
import json
import os
import numpy as np
import configparser
import argparse
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from Private_Hyperparameter_Tuning_fixed import (
    report_noisy_min_gaussian)
from result_discovery import discover_result_pairs

# --- Setup ---
parser = argparse.ArgumentParser()
parser.add_argument('--exp', type=int, default=8)
parser.add_argument('--additional_budget', type=int, default=0)
args = parser.parse_args()

exp_folder = os.path.join(os.getcwd(), f"Experiment_{args.exp}")
path_results = os.path.join(exp_folder, "Results")
path_param_gen = os.path.join(exp_folder, "parameter_generation")
save_path = os.path.join(path_results, "analysis")
os.makedirs(save_path, exist_ok=True)

parameter_path = os.path.join(path_param_gen, 'parameters.npz')

# --- Auto-Detect Files ---
# Validation and test are selected as a pair from one device.  This prevents
# an incomplete cuda_0 run from being mixed with a complete cuda_1/cuda_2 run.
discovery = discover_result_pairs(path_results)
detected_runs = discovery.selected
discovery_warnings = discovery.incomplete

# --- Global Settings ---
config = configparser.ConfigParser()
config.read(os.path.join(exp_folder, 'experiment_settings.ini'))
epsilon_list = [float(eval(sig)) for sig in config['General']['epsilon_list'].split(',')]
data_type = config['General']['data_type']
train_sample_size = config.getint(str(data_type)+'_Data', 'train_sample_size')
val_sample_size = config.getint(
    str(data_type) + '_Data',
    'val_sample_size',
    fallback=0,
)
epsilon_array = np.asarray(epsilon_list)
params = np.load(parameter_path)

# Fail early with a precise message instead of crashing deep inside reduction
# or, worse, combining validation and test arrays from incompatible grids.
for (algo_type, f_map, dataset_type, loss_type), info in detected_runs.items():
    if dataset_type != 'val':
        continue
    test_info = detected_runs[(algo_type, f_map, 'test', loss_type)]
    val_path = os.path.join(path_results, info['file'])
    test_path = os.path.join(path_results, test_info['file'])
    val_shape = np.load(val_path, mmap_mode='r').shape
    test_shape = np.load(test_path, mmap_mode='r').shape
    if val_shape != test_shape:
        raise ValueError(
            f'Validation/test shape mismatch for {algo_type}/{loss_type}/'
            f'{f_map} on {info["device"]}: {val_shape} != {test_shape}'
        )
    if algo_type in {'Closed_Form', 'ObjPert'}:
        ridge_length = len(params['ridge_lambda'])
        if len(val_shape) < 2 or val_shape[1] != ridge_length:
            raise ValueError(
                f'Incompatible ridge axis for {algo_type}/{loss_type}/'
                f'{f_map} on {info["device"]}: result shape {val_shape}, '
                f'parameter ridge length {ridge_length}'
            )

# Record the precise inputs consumed by every plot/table in this invocation.
# This does not infer that identically shaped arrays share a training grid;
# retain the corresponding run manifest and parameter snapshot as well.
def input_digest(path):
    checksum = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()

with open(os.path.join(save_path, 'analysis_inputs.json'), 'w') as handle:
    json.dump({
        'experiment': args.exp,
        'additional_budget': args.additional_budget,
        'parameters': {'path': parameter_path, 'sha256': input_digest(parameter_path)},
        'discovery_warnings': discovery_warnings,
        'inputs': [{'run': list(key), 'path': os.path.join(path_results, info['file']),
                    'device': info['device'],
                    'sha256': input_digest(os.path.join(path_results, info['file']))}
                   for key, info in sorted(detected_runs.items())],
    }, handle, indent=2)


def synthetic_response_bound(experiment_folder, experiment_config):
    """Return the public uniform response bound from generator settings."""
    with np.load(
        os.path.join(experiment_folder, 'experiment_setting.npz')
    ) as setting:
        coefficients = np.asarray(setting['coeffs'], dtype=float)
    coefficient_bound = max(
        np.sum(np.clip(coefficients, 0, None)),
        np.sum(np.clip(-coefficients, 0, None)),
    )
    return (
        coefficient_bound
        + experiment_config.getfloat('Synthetic_Data', 'noise_level')
    )

colors_dict = {
    "Noisy_SGD RFF MSE": "red",
    "Noisy_SGD RFF LogCosh": "mediumvioletred",
    "Noisy_SGD RFF Huber": "magenta",
    "Noisy_SGD RFF Smoothed_Hinge": "darkviolet",
    "Baseline RFF MSE": "blue",
    "Baseline Nystrom MSE": "dodgerblue",
    "Closed_Form RFF MSE": "green",
    "Closed_Form Nystrom MSE": "limegreen",
    "Closed_Form RP MSE": "mediumaquamarine",
    # Closed_Form Huber: Darker green/teal family
    "Closed_Form RFF Huber": "darkgreen",
    "Closed_Form Nystrom Huber": "teal",
    "Closed_Form RP Huber": "mediumturquoise",
    # Closed_Form LogCosh: Forest/light green family
    "Closed_Form RFF LogCosh": "forestgreen",
    "Closed_Form Nystrom LogCosh": "seagreen",
    "Closed_Form RP LogCosh": "aquamarine",

    "Closed_Form RFF Smoothed_Hinge": "darkorchid",
    "Closed_Form Nystrom Smoothed_Hinge": "mediumorchid",
    "Closed_Form RP Smoothed_Hinge": "plum",
    # ObjPert MSE: light yellow family
    "ObjPert RFF MSE": "gold",
    "ObjPert Nystrom MSE": "yellow",
    "ObjPert RP MSE": "khaki",
    # ObjPert Huber: gold/orange family
    "ObjPert RFF Huber": "darkgoldenrod",
    "ObjPert Nystrom Huber": "orange",
    "ObjPert RP Huber": "wheat",
    # ObjPert LogCosh: dark-to-light brown family
    "ObjPert RFF LogCosh": "saddlebrown",
    "ObjPert Nystrom LogCosh": "peru",
    "ObjPert RP LogCosh": "burlywood",
    # ObjPert Smoothed_Hinge: olive/yellow-green family
    "ObjPert RFF Smoothed_Hinge": "olive",
    "ObjPert Nystrom Smoothed_Hinge": "yellowgreen",
    "ObjPert RP Smoothed_Hinge": "palegoldenrod",
}


# Algorithm is encoded by marker; loss is encoded independently by line style.
# This keeps coincident Huber/LogCosh curves visually distinguishable.
algorithm_markers = {
    "Noisy_SGD": "o",
    "Baseline": "^",
    "Closed_Form": "s",
    "ObjPert": "*",
}
loss_linestyles = {
    "MSE": "-",
    "Huber": "--",
    "LogCosh": "-.",
    "Smoothed_Hinge": ":",
}
loss_order = {
    "MSE": 0,
    "Huber": 1,
    "LogCosh": 2,
    "Smoothed_Hinge": 3,
}
epsilon_labels = [
    r'$\epsilon=10^{-1}$',
    r'$\epsilon=10^{-0.5}$',
    r'$\epsilon=10^{0}$',
    r'$\epsilon=10^{0.5}$',
    r'$\epsilon=10^{1}$'
]

hyperparameters_by_algo = {}

IS_PUMA = data_type in ['pumadyn-32nm', 'pumadyn-32nh', 'pumadyn-32fh', 'pumadyn-32fm']
if IS_PUMA:
    v = np.var(np.load(os.path.join(os.path.join(os.getcwd(), data_type), 'data_to_use.npy'))[:, :, 0])

# --- Processing & Plotting ---
for (algo_type, f_map, dataset_type, loss_type), info in detected_runs.items():
    data_file = info['file']
    current_plot_configs = []
    print(f"Processing {algo_type} ({f_map}) via {info['device']}... Dataset: {dataset_type}, Loss: {loss_type}")

    data = np.load(os.path.join(path_results, data_file))

    # 1. Mean over k (axis 0)
    #print(data.shape)
    mean_data = np.mean(data, axis=0)

    # 2. Define Plotting Configuration based on Feature Map
    # Initial shape after mean(k): (E, Eta, [k_th if Nystrom], Eps, Proj)
    cnt = 0
    training_budget_key = 'iteration' if 'iteration' in params.files else 'epoch'
    if algo_type == 'Baseline':
        current_plot_configs.append({'name': training_budget_key, 'key': training_budget_key, 'axis': cnt})
        cnt += 1
        current_plot_configs.append({'name': 'stepsize', 'key': 'stepsize', 'axis': cnt})
        cnt += 1
    elif algo_type == 'Closed_Form':
        current_plot_configs.append({'name': 'ridge_lambda', 'key': 'ridge_lambda', 'axis': cnt})
        cnt += 1
    elif algo_type == 'Noisy_SGD': #E, B, Eta, G
        current_plot_configs.append({'name': training_budget_key, 'key': training_budget_key, 'axis': cnt})
        cnt += 1
        current_plot_configs.append({'name': 'batch_size', 'key': 'batch_size', 'axis': cnt})
        cnt += 1
        current_plot_configs.append({'name': 'stepsize', 'key': 'stepsize', 'axis': cnt})
        cnt += 1
        current_plot_configs.append({'name': 'gradient_clip_level', 'key': 'gradient_clip', 'axis': cnt})
        cnt += 1
    else:
        current_plot_configs.append({'name': 'ridge_lambda', 'key': 'ridge_lambda', 'axis': cnt})
        cnt += 1

    current_plot_configs.append({'name': 'k_th', 'key': 'k_mean_threshold', 'axis': cnt})
    cnt += 1
    current_plot_configs.append({'name': 'kernel_bandwidth', 'key': 'kernel_bandwidth', 'axis': cnt})
    cnt += 1
    current_plot_configs.append({'name': 'projection_dimension', 'key': 'projection_dimension', 'axis': cnt})
    cnt += 1
    hyperparameters_by_algo[(algo_type, f_map, dataset_type, loss_type)] = current_plot_configs
    eps_axis = cnt

    # 3. Swap Eps to the last dimension to keep reduce_axes logic simple
    # If Nystrom: (E, Eta, k_th, Eps, Proj) -> (E, Eta, k_th, Proj, Eps)
    # Else: (E, Eta, Eps, Proj) -> (E, Eta, Proj, Eps)
    if mean_data.shape[-1] != len(epsilon_array):
        mean_data = np.swapaxes(mean_data, axis1=-2, axis2=-1)

        # Update axis for Proj in config because of the swap
        for cfg in current_plot_configs:
            if cfg['name'] == 'projection_dimension':
                cfg['axis'] = mean_data.ndim - 2

    num_eps = len(epsilon_array)
    cmap = plt.get_cmap('Greens_r')
    color_dict = {i: mcolors.to_hex(cmap(val)) for i, val in enumerate(np.linspace(0, 0.7, num_eps))}
    #print(mean_data.shape)
    for cfg in current_plot_configs:
        param_idx = cfg['axis']
        # Handle cases where k_th might be in parameters.npz or need a specific key
        #print(cfg['name'])
        param_key = cfg['key']
        param_values = params[param_key].squeeze()

        # Minimize over everything except current param and Epsilon (last axis)
        reduce_axes = tuple(i for i in range(mean_data.ndim) if i != param_idx and i != mean_data.ndim-1)
        #print(reduce_axes)
        plot_data = np.amin(mean_data, axis=reduce_axes)
        if IS_PUMA:
            plot_data = plot_data/v
        #print(plot_data)
        if len(plot_data.squeeze().reshape(-1,)) == len(epsilon_array):
            print(f"Skipping {cfg['name']}: dim 1")
            continue
        #print(param_key)
        #print(param_values)
        if np.asarray(param_values).ndim == 0:
            print(f"Skipping {cfg['name']}, diff")
            #print(f"Skipping {cfg['name']}: size {len(param_values)} != data {plot_data.shape[0]}")
            continue
        if len(param_values) != plot_data.shape[0]:
            print(f"Skipping {cfg['name']}: size {len(param_values)} != data {plot_data.shape[0]}")
            continue

        plt.figure(figsize=(8, 5))
        for e_idx in range(num_eps):
            plt.plot(param_values, plot_data[:, e_idx],
                     color=color_dict[e_idx],
                     label=epsilon_labels[e_idx])

        plt.yscale('log')
        if cfg['name'] in ['stepsize', 'epoch', 'iteration', 'ridge_lambda', 'batch_size', 'projection_dimension', 'gradient_clip_level']:
            plt.xscale('log')
        if cfg['name'] == 'batch_size':
            plt.xscale('log', base=2)
            plt.xticks(
                param_values,
                [str(int(value)) for value in param_values],
                rotation=45,
            )
        if cfg['name'] == 'gradient_clip_level':
            plt.ylim((0.001, 0.1))

        plt.xlabel(cfg['key'].replace('_', ' ').title())
        IS_CLASSIFICATION = False
        config = configparser.ConfigParser()
        config.read(os.path.join(exp_folder, 'experiment_settings.ini'))
        data_type = config['General']['data_type']
        if data_type in ['MNIST', 'SUSY', 'HIGGS', 'GasSensorArrayDrift', 'Bank', 'magic04']:
            IS_CLASSIFICATION = True
        if IS_CLASSIFICATION:
            plt.ylabel("Classification Error")
            plt.yscale('linear')
        else:
            plt.ylabel("Best MSE")

        plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3)
        #plt.title(f"{algo_type} ({f_map}) - {cfg['name']}")

        fname = f"{dataset_type}_{algo_type}_{f_map}_{loss_type}_{cfg['name']}_analysis.jpg"
        plt.savefig(os.path.join(save_path, fname), dpi=300, bbox_inches="tight")
        plt.close()

#print(f"Analysis complete. Results saved in {save_path}")
# --- Summary Plot: Best Mean Error by Epsilon ---
#plt.figure(figsize=(10, 6))
"""
plt.figure(figsize=(10, 6))
# Use a distinct color for each algorithm/feature map combination
colors = plt.cm.tab10(np.linspace(0, 1, len(detected_runs)))

IS_CLASSIFICATION = False
if data_type in ['MNIST', 'SUSY', 'HIGGS', 'GasSensorArrayDrift']:
    IS_CLASSIFICATION = True
IS_CLASSIFICATION = IS_CLASSIFICATION

print("Null error calculation:")
if data_type == 'Synthetic' and not IS_CLASSIFICATION:
    data_path = os.path.join(os.getcwd(), f'Experiment_{args.exp}', 'generated_data', 'generated_data.npy')
    null_error = 0
    data = np.load(data_path)
    Y_total = data[:, :, 0]
    Y_train = Y_total[:, :train_sample_size]
    Y_test = Y_total[:, train_sample_size:]
    Y_mean = np.mean(Y_train, axis = -1)
    synthetic_null_mse_by_repetition = np.mean(
        (Y_test - Y_mean[:, None])**2,
        axis=1,
    )
    null_error = np.mean(synthetic_null_mse_by_repetition)
    print(null_error)
    plt.axhline(y=null_error, color='r', linestyle='-', label='Null Error')
elif data_type != 'Synthetic' and not IS_CLASSIFICATION:
    data_path = os.path.join(os.getcwd(), f"{data_type}", 'data_to_use.npy')
    null_error = 0
    data = np.load(data_path)
    Y_total = data[:, :, 0]
    Y_train = Y_total[:, :train_sample_size]
    Y_test = Y_total[:, train_sample_size:]
    Y_mean = np.mean(Y_train, axis = -1)
    null_error = np.mean((Y_test - Y_mean[:, None])**2)
    print(null_error)
    plt.axhline(y=null_error, color='r', linestyle='-', label='Null Error')

if data_type == 'Synthetic':
    Y_UPPER_BOUND = synthetic_response_bound(exp_folder, config)
    Y_LOWER_BOUND = -Y_UPPER_BOUND
else:
    Y_UPPER_BOUND = config.getfloat(data_type+"_Data", 'y_upper_bound')
    Y_LOWER_BOUND = config.getfloat(data_type+"_Data", 'y_lower_bound')

for i, ((algo_type, f_map,dataset_type, loss_type), info) in enumerate(detected_runs.items()):
    if dataset_type != 'test':
        continue
    data_file = info['file']
    data = np.load(os.path.join(path_results, data_file)) # Shape: (k, ..., Proj, Eps)
    if algo_type not in ['Baseline', 'Noisy_SGD', 'Closed_Form', 'ObjPert']:
        print(data.shape)
    num_k = data.shape[0]
    last_dim = data.shape[-1]
    if last_dim != len(epsilon_array):
        data = np.swapaxes(data, axis1=-1, axis2=-2)

    # 1. Calculate Mean and Std over k (axis 0)
    mean_across_k = np.mean(data, axis=0)
    std_across_k = np.std(data, axis=0)

    # 2. Determine Epsilon axis (it's the second to last before any swap)
    eps_idx = mean_across_k.ndim - 1

    # 3. Find indices of the best hyperparameters for each Epsilon
    # We reduce all axes except the epsilon axis to find the best configuration
    reduce_axes = tuple(j for j in range(mean_across_k.ndim) if j != eps_idx)
    best_mean_mse = np.amin(mean_across_k, axis=reduce_axes)
    #print(algo_type)
    #print(f_map)
    #print(dataset_type)
    #print(reduce_axes)
    #print(best_mean_mse.shape)

    # 4. Extract the CI for those specific best configurations
    # We find where the minimum occurred to get the matching STD
    # np.argmin on flattened reduce_axes, then map back
    best_indices = np.argmin(mean_across_k.reshape(-1, len(epsilon_array)), axis=0)
    # This assumes Eps was the second to last dimension in the original data structure
    # To be safe and simple, we can minimize the STD using the same reduction logic
    # if the configurations are consistent:
    best_std = std_across_k.reshape(-1, len(epsilon_array))[best_indices, np.arange(len(epsilon_array))]

    # 5. Calculate CI (1.96 * SE)
    ci = 1.96 * (best_std / np.sqrt(num_k))

    # Plotting
    label = f"{algo_type} ({f_map}) - {loss_type}"
    line, = plt.plot(epsilon_array, best_mean_mse, marker='o', color=colors[i], label=label)
    plt.fill_between(epsilon_array,
                     (best_mean_mse - ci),
                     (best_mean_mse + ci),
                     color=line.get_color(), alpha=0.2)

plt.xscale('log')
plt.yscale('linear')
plt.xlabel("Privacy Budget (Epsilon)")
IS_CLASSIFICATION = False
config = configparser.ConfigParser()
config.read(os.path.join(exp_folder, 'experiment_settings.ini'))
data_type = config['General']['data_type']
if data_type in ['MNIST', 'SUSY', 'HIGGS', 'GasSensorArrayDrift']:
    IS_CLASSIFICATION = True
if IS_CLASSIFICATION:
    plt.ylabel("Best Classification Error")
else:
    plt.ylabel("Best Mean MSE")

plt.title("Algorithm Comparison: Best Performance with 95% CI")
plt.grid(True, which="both", ls="-", alpha=0.2)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

summary_fname = "comparison_best_mse_by_epsilon_with_CI.jpg"
plt.savefig(os.path.join(save_path, summary_fname), dpi=300, bbox_inches="tight")
plt.show()
plt.close()"""

# 1. Define a deterministic plotting order. Later loss variants receive a
# higher z-order, so dash-dot LogCosh curves remain visible over Huber curves.
order_mapping = {
    "Noisy_SGD": 0,
    "Baseline": 1,
    "Closed_Form": 2,
    "ObjPert": 3,
}
feature_order = {"RFF": 0, "Nystrom": 1, "RP": 2}

# 2. Sort the items (fallback to a high number like 99 if a key isn't found)
sorted_runs = sorted(
    detected_runs.items(),
    key=lambda item: (
        order_mapping.get(item[0][0], 99),
        feature_order.get(item[0][1], 99),
        loss_order.get(item[0][3], 99),
        item[0],
    ),
)


plt.figure(figsize=(10, 6))
colors = [plt.cm.tab10(i) for i in range(len(detected_runs))]
#print(colors)

IS_CLASSIFICATION = False
if data_type in ['MNIST', 'SUSY', 'HIGGS', 'GasSensorArrayDrift', 'Bank', 'magic04']:
    IS_CLASSIFICATION = True
IS_CLASSIFICATION = IS_CLASSIFICATION

print("Null error calculation:")
if data_type == 'Synthetic' and not IS_CLASSIFICATION:
    data_path = os.path.join(os.getcwd(), f'Experiment_{args.exp}', 'generated_data', 'generated_data.npy')
    null_error = 0
    data = np.load(data_path)
    Y_total = data[:, :, 0]
    Y_train = Y_total[:, :train_sample_size]
    Y_test = Y_total[:, train_sample_size:]
    Y_mean = np.mean(Y_train, axis = -1)
    synthetic_null_mse_by_repetition = np.mean(
        (Y_test - Y_mean[:, None])**2,
        axis=1,
    )
    null_error = np.mean(synthetic_null_mse_by_repetition)
    print(null_error)
    #plt.axhline(y=null_error, color='r', linestyle='-', label='Null Error')
elif data_type != 'Synthetic' and not IS_CLASSIFICATION:
    data_path = os.path.join(os.getcwd(), f"{data_type}", 'data_to_use.npy')
    null_error = 0
    data = np.load(data_path)
    Y_total = data[:, :, 0]
    Y_train = Y_total[:, :train_sample_size]
    Y_test = Y_total[:, train_sample_size:]
    Y_mean = np.mean(Y_train, axis = -1)
    null_error = np.mean((Y_test - Y_mean[:, None])**2)
    print(null_error)
    #plt.axhline(y=null_error, color='r', linestyle='-', label='Null Error')

if data_type == 'Synthetic':
    Y_UPPER_BOUND = synthetic_response_bound(exp_folder, config)
    Y_LOWER_BOUND = -Y_UPPER_BOUND
else:
    Y_UPPER_BOUND = config.getfloat(data_type+"_Data", 'y_upper_bound')
    Y_LOWER_BOUND = config.getfloat(data_type+"_Data", 'y_lower_bound')

plotted_best_series = []
synthetic_nmse_series = []

for i, ((algo_type, f_map,dataset_type, loss_type), info) in enumerate(sorted_runs):
    if dataset_type != 'test':
        continue
    data_file = info['file']
    data = np.load(os.path.join(path_results, data_file)) # Shape: (k, ..., Proj, Eps)
    if algo_type not in ['Baseline', 'Noisy_SGD', 'Closed_Form', 'ObjPert']:
        print(data.shape)
        continue
    #if args.exp == 21 or args.exp == 22:
    #    if f_map == 'Nystrom':
    #        continue
    num_k = data.shape[0]
    last_dim = data.shape[-1]
    if last_dim != len(epsilon_array):
        data = np.swapaxes(data, axis1=-1, axis2=-2)

    # 1. Calculate Mean and Std over k (axis 0)
    mean_across_k = np.mean(data, axis=0)
    std_across_k = np.std(data, axis=0)

    # 2. Determine Epsilon axis (last after the normalization above).
    eps_idx = mean_across_k.ndim - 1

    # 3. Choose every hyperparameter coordinate using validation error, then
    # report the test error at that frozen coordinate.  Applying this rule to
    # real and synthetic data alike prevents the summary plot from tuning on
    # the test set.  The separate private-selection analysis below additionally
    # accounts for the privacy cost of validation selection on real data.
    val_key = (algo_type, f_map, 'val', loss_type)
    if val_key not in detected_runs:
        raise ValueError(
            f"Missing validation result for {algo_type}, {f_map}, {loss_type}."
        )
    val_file = detected_runs[val_key]['file']
    val_data = np.load(os.path.join(path_results, val_file))
    if val_data.shape[-1] != len(epsilon_array):
        val_data = np.swapaxes(val_data, axis1=-1, axis2=-2)
    if val_data.shape != data.shape:
        raise ValueError(
            f"Validation/test shape mismatch for {algo_type}, {f_map}, "
            f"{loss_type}: {val_data.shape} != {data.shape}."
        )
    selection_mean = np.mean(val_data, axis=0)
    #print(algo_type)
    #print(f_map)
    #print(dataset_type)
    #print(reduce_axes)
    #print(best_mean_mse.shape)

    # 4. Extract the CI for those specific best configurations
    # We find where the minimum occurred to get the matching STD
    # np.argmin on flattened reduce_axes, then map back
    best_indices = np.argmin(
        selection_mean.reshape(-1, len(epsilon_array)),
        axis=0,
    )
    selected_test_errors = data.reshape(
        num_k,
        -1,
        len(epsilon_array),
    )[:, best_indices, np.arange(len(epsilon_array))]
    best_mean_mse = np.mean(selected_test_errors, axis=0)
    # This assumes Eps was the second to last dimension in the original data structure
    # To be safe and simple, we can minimize the STD using the same reduction logic
    # if the configurations are consistent:
    best_std = np.std(selected_test_errors, axis=0)

    if IS_PUMA:
        v = np.var(np.load(os.path.join(os.path.join(os.getcwd(), data_type), 'data_to_use.npy'))[:, :, 0])
        best_mean_mse = best_mean_mse/v
        best_std = best_std/v
    # 5. Calculate CI (1.96 * SE)
    ci = 1.96 * (best_std / np.sqrt(num_k))
    # Plotting
    label = f"{algo_type} ({f_map})"
    if f_map == 'Nystrom':
        f_map_ = 'Nyström'
        #if args.exp >= 24:
        #    continue
    else:
        f_map_ = f_map
    if algo_type == 'Noisy_SGD':
        if loss_type == 'MSE':
            label = 'Algorithm 1'
        else:
            label = f'Algorithm 2 ({loss_type})'
    elif algo_type == 'Baseline':
        label = f'OutPert ({f_map_})'
    elif algo_type == 'Closed_Form':
        label = f'Ridge ({f_map_})({loss_type})'
    else:
        label = f'ObjPert ({f_map_})({loss_type})'

    for previous_label, previous_values in plotted_best_series:
        if np.allclose(
            best_mean_mse,
            previous_values,
            rtol=1e-10,
            atol=1e-15,
        ):
            print(
                "VISUAL OVERLAP: "
                f"{label} and {previous_label} have numerically identical "
                "best-error curves. Distinct line styles/open markers are "
                "used so both components remain identifiable."
            )

    plotted_best_series.append((label, best_mean_mse.copy()))
    print(
        f"PLOTTED SERIES: {label}: "
        f"{np.array2string(best_mean_mse, precision=8)}"
    )

    color = colors_dict[f'{algo_type} {f_map} {loss_type}']
    marker_type = algorithm_markers.get(algo_type, 'D')
    line_style = loss_linestyles.get(loss_type, '-')
    series_zorder = 10 + loss_order.get(loss_type, 0)

    if data_type == 'Synthetic' and not IS_CLASSIFICATION:
        if len(synthetic_null_mse_by_repetition) != num_k:
            raise ValueError(
                "Synthetic null-model repetitions do not match the result "
                f"array: {len(synthetic_null_mse_by_repetition)} != {num_k}."
            )
        if np.any(synthetic_null_mse_by_repetition <= 0):
            raise ValueError("Synthetic null-model MSE must be positive.")
        nmse_by_repetition = (
            selected_test_errors
            / synthetic_null_mse_by_repetition[:, None]
        )
        synthetic_nmse_series.append({
            'label': label,
            'mean': np.mean(nmse_by_repetition, axis=0),
            'std': np.std(nmse_by_repetition, axis=0),
            'num_k': num_k,
            'color': color,
            'marker': marker_type,
            'linestyle': line_style,
            'zorder': series_zorder,
        })

    if IS_CLASSIFICATION:
        plt.yscale('linear')
    else:
        plt.yscale('log')

    # Draw uncertainty first, then the curve. Otherwise later uncertainty
    # bands can partially conceal earlier curves.
    plt.fill_between(epsilon_array,
                     (best_mean_mse - ci),
                     (best_mean_mse + ci),
                     color=color, alpha=0.12,
                     zorder=series_zorder - 5)

    line, = plt.plot(
        epsilon_array,
        best_mean_mse,
        marker=marker_type,
        linestyle=line_style,
        linewidth=2.0,
        markersize=7.5 if marker_type != '*' else 9.5,
        markerfacecolor='none' if loss_type == 'LogCosh' else color,
        markeredgecolor=color,
        markeredgewidth=1.7 if loss_type == 'LogCosh' else 0.8,
        label=label,
        color=color,
        zorder=series_zorder,
    )

plt.xscale('log')

plt.xlabel(r'Privacy Budget ($\epsilon$)')
IS_CLASSIFICATION = False
config = configparser.ConfigParser()
config.read(os.path.join(exp_folder, 'experiment_settings.ini'))
data_type = config['General']['data_type']
if data_type in ['MNIST', 'SUSY', 'HIGGS', 'GasSensorArrayDrift', 'Bank', 'magic04']:
    IS_CLASSIFICATION = True
if IS_CLASSIFICATION:
    plt.ylabel("Classification Error")
else:
    if IS_PUMA:
        plt.ylabel("NMSE")
    else:
        plt.ylabel("MSE")

#plt.title("Algorithm Comparison: Best Performance with 95% CI (LOG)")
plt.grid(True, which="both", ls="-", alpha=0.2)
if args.exp == 21 or args.exp == 22:
    plt.legend(loc="upper right")
elif args.exp == 20:
    plt.legend(loc=(0, 0.25))
else:
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3)

summary_fname = "comparison_best_mse_by_epsilon_with_CI (LOG).jpg"
plt.savefig(os.path.join(save_path, summary_fname), dpi=300, bbox_inches="tight")
plt.show()
plt.close()

if data_type == 'Synthetic' and not IS_CLASSIFICATION:
    plt.figure(figsize=(10, 6))
    nmse_csv_rows = []
    positive_floor = np.finfo(np.float64).tiny

    for series in synthetic_nmse_series:
        mean_nmse = series['mean']
        ci_nmse = 1.96 * series['std'] / np.sqrt(series['num_k'])
        lower = np.maximum(mean_nmse - ci_nmse, positive_floor)
        upper = mean_nmse + ci_nmse

        plt.fill_between(
            epsilon_array,
            lower,
            upper,
            color=series['color'],
            alpha=0.12,
            zorder=series['zorder'] - 5,
        )
        plt.plot(
            epsilon_array,
            mean_nmse,
            marker=series['marker'],
            linestyle=series['linestyle'],
            linewidth=2.0,
            markersize=7.5 if series['marker'] != '*' else 9.5,
            markerfacecolor=(
                'none'
                if series['linestyle'] == loss_linestyles['LogCosh']
                else series['color']
            ),
            markeredgecolor=series['color'],
            markeredgewidth=(
                1.7
                if series['linestyle'] == loss_linestyles['LogCosh']
                else 0.8
            ),
            label=series['label'],
            color=series['color'],
            zorder=series['zorder'],
        )

        for epsilon, mean_value, ci_value in zip(
            epsilon_array,
            mean_nmse,
            ci_nmse,
        ):
            nmse_csv_rows.append({
                'epsilon': epsilon,
                'algorithm': series['label'],
                'mean_nmse': mean_value,
                'ci95_half_width': ci_value,
            })

    plt.axhline(
        1.0,
        color='black',
        linestyle='--',
        linewidth=1.8,
        label='Training-mean null (NMSE = 1)',
        zorder=30,
    )
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel(r'Privacy Budget ($\epsilon$)')
    plt.ylabel('NMSE relative to training-mean null')
    plt.grid(True, which='both', ls='-', alpha=0.2)
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3)

    nmse_fname = "comparison_best_nmse_by_epsilon_with_CI (LOG).jpg"
    plt.savefig(
        os.path.join(save_path, nmse_fname),
        dpi=300,
        bbox_inches='tight',
    )
    plt.show()
    plt.close()

    nmse_csv_path = os.path.join(
        save_path,
        "comparison_best_nmse_by_epsilon_with_CI.csv",
    )
    with open(nmse_csv_path, 'w', newline='') as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                'epsilon',
                'algorithm',
                'mean_nmse',
                'ci95_half_width',
            ],
        )
        writer.writeheader()
        writer.writerows(nmse_csv_rows)

plt.figure(figsize=(10, 6))

# Use a distinct color for each algorithm/feature map combination
colors = plt.cm.tab10(np.linspace(0, 1, len(detected_runs)+1))

IS_CLASSIFICATION = data_type in [
    'MNIST',
    'SUSY',
    'HIGGS',
    'GasSensorArrayDrift',
    'Bank',
    'magic04',
]

if data_type == 'Synthetic' and not IS_CLASSIFICATION:
    data_path = os.path.join(os.getcwd(), f'Experiment_{args.exp}', 'generated_data', 'generated_data.npy')
    null_error = 0
    data = np.load(data_path)
    Y_total = data[:, :, 0]
    Y_train = Y_total[:, :train_sample_size]
    Y_test = Y_total[:, train_sample_size:]
    Y_mean = np.mean(Y_train, axis = -1)
    null_error = np.mean((Y_test - Y_mean[:, None])**2)
    plt.axhline(y=null_error, color='r', linestyle='-', label='Null Error')
elif data_type != 'Synthetic' and not IS_CLASSIFICATION:
    data_path = os.path.join(os.getcwd(), f"{data_type}", 'data_to_use.npy')
    null_error = 0
    data = np.load(data_path)
    Y_total = data[:, :, 0]
    Y_train = Y_total[:, :train_sample_size]
    Y_test = Y_total[:, train_sample_size:]
    Y_mean = np.mean(Y_train, axis = -1)
    null_error = np.mean((Y_test - Y_mean[:, None])**2)
    plt.axhline(y=null_error, color='r', linestyle='-', label='Null Error')

optimal_param = {}
Q_Lower_Bound = 0
Q_Upper_Bound = 0
sensitivity = 0


N_SELECTION_REPEATS = 10000
SELECTION_RANDOM_SEED = 42
LOWER_TAIL_PROBABILITY = 0.025
UPPER_TAIL_PROBABILITY = 0.975

selection_rng = np.random.default_rng(SELECTION_RANDOM_SEED)

import opendp.prelude as dp
dp.enable_features("contrib")

# Each value has shape:
# (N_SELECTION_REPEATS, number_of_hyperparameter_axes, number_of_epsilons)
optimal_param_repeats = {}

if data_type != "Synthetic":
    for (
        (algo_type, f_map, dataset_type, loss_type),
        info,
    ) in sorted_runs:

        if dataset_type != "val":
            continue
        if algo_type not in ["Baseline", "Noisy_SGD", "Closed_Form", "ObjPert"]:
            continue
        # Result arrays always contain the reported evaluation metric, not
        # the optimization loss.  Regression arrays contain squared error
        # even for Huber/LogCosh training, while classification arrays contain
        # a 0/1 error indicator.  Calibrate noisy-min to that actual score.
        Q_Lower_Bound = 0.0
        if IS_CLASSIFICATION:
            Q_Upper_Bound = 1.0
        else:
            Q_Upper_Bound = (Y_UPPER_BOUND - Y_LOWER_BOUND) ** 2
        sensitivity = Q_Upper_Bound - Q_Lower_Bound

        data_file = info["file"]
        data = np.load(os.path.join(path_results, data_file))

        if data.shape[-1] != len(epsilon_array):
            data = np.swapaxes(data, axis1=-1, axis2=-2)

        mean_validation_error = np.mean(data, axis=0)

        if mean_validation_error.shape[-1] != len(epsilon_array):
            raise ValueError(
                f"Unexpected epsilon dimension in {data_file}: "
                f"{mean_validation_error.shape}"
            )

        if f_map == "Nystrom":
            budget_for_selection = config.getfloat(
                "Budget",
                "budget_for_parameter_selection_nystrom",
            )
        else:
            budget_for_selection = config.getfloat(
                "Budget",
                "budget_for_parameter_selection",
            )

        if val_sample_size <= 0:
            raise ValueError(
                "Private hyperparameter selection requires val_sample_size > 0."
            )
        if budget_for_selection <= 0:
            raise ValueError(
                "Private hyperparameter-selection budget must be positive."
            )
        score_sensitivity = sensitivity / val_sample_size
        if args.additional_budget ==0:
            print("Using standard budget for private selection")
            scale_parameters = (
                2.0 * score_sensitivity
                / (epsilon_array * budget_for_selection)
            ) # Private selection uses the Laplace mechanism: adding more budget
        else:
            print("Using additional budget (1000) for private selection")
            scale_parameters = (
                2.0 * score_sensitivity
                / (epsilon_array * budget_for_selection + 1000)
            ) # Private selection uses the Laplace mechanism: adding more budget

        hyperparameter_shape = mean_validation_error.shape[:-1]
        num_hyperparameter_axes = len(hyperparameter_shape)
        num_eps = len(epsilon_array)

        repeated_best_indices = np.empty(
            (
                N_SELECTION_REPEATS,
                num_hyperparameter_axes,
                num_eps,
            ),
            dtype=np.intp,
        )

        print(
            f"Running {N_SELECTION_REPEATS} private selections for "
            f"{algo_type} ({f_map}) - {loss_type}"
        )

        noisy_minimizers = [
            dp.m.make_noisy_max(
                input_domain=dp.vector_domain(
                    dp.atom_domain(T=float, nan=False)
                ),
                input_metric=dp.linf_distance(T=float),
                output_measure=dp.max_divergence(),
                scale=scale_parameter,
                negate=True,
            )
            for scale_parameter in scale_parameters
        ]

        for repeat_idx in range(N_SELECTION_REPEATS):
            for eps_idx, eps in enumerate(epsilon_array):
                validation_queries = (
                    mean_validation_error[..., eps_idx].reshape(-1)
                )
                # Cast your input vector/array to float64
                validation_queries_64 = validation_queries.astype('float64')

                #flat_index = report_noisy_min_gaussian(
                #    queries=validation_queries,
                #    sensitivity=sensitivity,
                #    query_min=Q_Lower_Bound,
                #    query_max=Q_Upper_Bound,
                #    epsilon=float(eps) * budget_for_selection,
                #    rng=selection_rng,
                #    n_nodes=256,
                #    tol=1e-8,
                #)
                flat_index = noisy_minimizers[eps_idx](
                    validation_queries_64
                )

                coordinate = np.unravel_index(
                    flat_index,
                    hyperparameter_shape,
                )

                repeated_best_indices[
                    repeat_idx,
                    :,
                    eps_idx,
                ] = coordinate

        val_key = (
            algo_type,
            f_map,
            "val",
            loss_type,
        )
        optimal_param_repeats[val_key] = repeated_best_indices

        """# 1. Shape metadata and allocations
        hyperparameter_shape = mean_validation_error.shape[:-1]
        num_hyperparameter_axes = len(hyperparameter_shape)
        num_eps = len(epsilon_array)

        # Calculate the exact size of a single hyperparameter configuration layout
        # (excluding the trailing epsilon axis)
        num_flat_queries = int(np.prod(hyperparameter_shape))

        print(
            f"Running {N_SELECTION_REPEATS} private selections for "
            f"{algo_type} ({f_map}) - {loss_type}"
        )

        # 2. Re-arrange and flatten mean_validation_error identically to your loop
        # We move the epsilon axis to the front, then flatten the hyperparameter axes.
        # This matches how mean_validation_error[..., eps_idx].reshape(-1) behaves.
        # Shape becomes: (num_eps, num_flat_queries)
        # We expand it to (1, num_eps, num_flat_queries) to prepare for repeat broadcasting.
        error_transport = np.moveaxis(mean_validation_error, -1, 0)
        flat_validation_errors = error_transport.reshape(num_eps, num_flat_queries)
        flat_validation_errors_expanded = np.expand_dims(flat_validation_errors, axis=0)

        # 3. Reshape scale parameters to explicitly map across the epsilon axis
        # Shape: (1, num_eps, 1)
        scale_grid = np.array(scale_parameters, dtype=np.float64).reshape(1, num_eps, 1)

        # 4. Generate Exponential Noise matching the exact independent dimensions
        # Shape: (N_SELECTION_REPEATS, num_eps, num_flat_queries)
        exponential_noise = np.random.exponential(
            scale=1.0,
            size=(N_SELECTION_REPEATS, num_eps, num_flat_queries)
        )

        # 5. Add noise and search for the minimum across the flat query axis (axis=-1)
        noisy_queries = flat_validation_errors_expanded + (exponential_noise * scale_grid)
        flat_best_indices = np.argmin(noisy_queries, axis=-1)
        # flat_best_indices shape: (N_SELECTION_REPEATS, num_eps)

        # 6. Structurally mirror np.unravel_index without using loops
        # Instead of manual division which can mismatch shape orders, we pass the
        # entire 2D matrix directly to np.unravel_index to handle coordinate mappings perfectly.
        unraveled_coordinates = np.unravel_index(flat_best_indices, hyperparameter_shape)

        # unraveled_coordinates is a tuple of length (num_hyperparameter_axes)
        # each element in the tuple has shape: (N_SELECTION_REPEATS, num_eps)

        # 7. Stack the coordinates back into your target matrix output layout
        # Target Shape: (N_SELECTION_REPEATS, num_hyperparameter_axes, num_eps)
        repeated_best_indices = np.stack(unraveled_coordinates, axis=1)

        val_key = (
            algo_type,
            f_map,
            "val",
            loss_type,
        )
        optimal_param_repeats[val_key] = repeated_best_indices"""


import pandas as pd
from tabulate import tabulate


def extract_repeated_selected_errors(
    mean_test_error,
    repeated_best_indices,
):
    """
    Parameters
    ----------
    mean_test_error:
        Shape (*hyperparameter_shape, num_eps).

    repeated_best_indices:
        Shape (num_repeats, num_hyperparameter_axes, num_eps).

    Returns
    -------
    selected_errors:
        Shape (num_repeats, num_eps).
    """
    num_repeats = repeated_best_indices.shape[0]
    num_hyperparameter_axes = repeated_best_indices.shape[1]
    num_eps = repeated_best_indices.shape[2]

    if mean_test_error.shape[-1] != num_eps:
        raise ValueError(
            "The number of epsilon values in the test data does not "
            "match the validation selections."
        )

    selected_errors = np.empty(
        (num_repeats, num_eps),
        dtype=np.float64,
    )

    eps_coordinates = np.arange(num_eps)

    for repeat_idx in range(num_repeats):
        hyperparameter_coordinates = tuple(
            repeated_best_indices[
                repeat_idx,
                axis_idx,
                :,
            ]
            for axis_idx in range(num_hyperparameter_axes)
        )

        complete_index = hyperparameter_coordinates + (
            eps_coordinates,
        )

        selected_errors[repeat_idx] = mean_test_error[
            complete_index
        ]

    return selected_errors


# Numeric summaries are stored separately so the plot and table use exactly
# the same empirical distribution from all private-selection repetitions.
table_median = {}
table_lower = {}
table_upper = {}
table_mean = {}
table_mean_ci95_half_width = {}
all_repeated_errors = {}



plt.figure(figsize=(10, 6))

for plot_idx, (
    validation_key,
    repeated_best_indices,
) in enumerate(optimal_param_repeats.items()):

    algo_type, f_map, _, loss_type = validation_key

    test_key = (
        algo_type,
        f_map,
        "test",
        loss_type,
    )
    info = detected_runs[test_key]

    data_file = info["file"]
    data = np.load(os.path.join(path_results, data_file))

    # data shape: (k, *hyperparameter_shape, num_eps)
    if data.shape[-1] != len(epsilon_array):
        data = np.swapaxes(data, axis1=-1, axis2=-2)

    num_k = data.shape[0]

    # Each private-selection repetition is evaluated using the test error
    # averaged over the k experimental runs.
    mean_test_error_across_k = np.mean(data, axis=0)

    repeated_selected_errors = extract_repeated_selected_errors(
        mean_test_error=mean_test_error_across_k,
        repeated_best_indices=repeated_best_indices,
    )
    # Shape: (N_SELECTION_REPEATS, num_eps)

    column_name = f"{algo_type} + {f_map} + {loss_type}"

    all_repeated_errors[column_name] = repeated_selected_errors

    selected_error_median = np.median(
        repeated_selected_errors,
        axis=0,
    )
    selected_error_lower, selected_error_upper = np.quantile(
        repeated_selected_errors,
        q=(LOWER_TAIL_PROBABILITY, UPPER_TAIL_PROBABILITY),
        axis=0,
    )
    selected_error_mean = np.mean(
        repeated_selected_errors,
        axis=0,
    )
    selected_error_sample_std = np.std(
        repeated_selected_errors,
        axis=0,
        ddof=1,
    )
    selection_repeat_count = repeated_selected_errors.shape[0]
    selected_error_standard_error = (
        selected_error_sample_std
        / np.sqrt(selection_repeat_count)
    )
    selected_error_ci95_half_width = (
        1.96 * selected_error_standard_error
    )

    table_median[column_name] = selected_error_median
    table_lower[column_name] = selected_error_lower
    table_upper[column_name] = selected_error_upper
    table_mean[column_name] = selected_error_mean
    table_mean_ci95_half_width[column_name] = (
        selected_error_ci95_half_width
    )

    print(
        f"\n{column_name}: error over "
        f"{N_SELECTION_REPEATS} private selections"
    )

    for (
        eps,
        error_median,
        error_lower,
        error_upper,
        error_mean,
        error_ci95_half_width,
    ) in zip(
        epsilon_array,
        selected_error_median,
        selected_error_lower,
        selected_error_upper,
        selected_error_mean,
        selected_error_ci95_half_width,
    ):
        print(
            f"epsilon={eps:.6g}: "
            f"median={error_median:.6e}, "
            f"equal-tail 95% interval="
            f"[{error_lower:.6e}, {error_upper:.6e}], "
            f"mean={error_mean:.6e}, "
            f"normal 95% CI half-width={error_ci95_half_width:.6e}"
        )

    label = f"{algo_type} ({f_map}) - {loss_type}"
    color = colors_dict.get(
        f"{algo_type} {f_map} {loss_type}",
        colors[plot_idx % len(colors)],
    )

    line, = plt.plot(
        epsilon_array,
        np.maximum(selected_error_median, np.finfo(np.float64).tiny),
        marker="o",
        color=color,
        label=label,
    )

    # The shaded region is the central empirical 95% interval. It leaves
    # 2.5% of the private-selection outcomes in each tail.
    lower_bound = np.maximum(
        selected_error_lower,
        np.finfo(np.float64).tiny,
    )
    upper_bound = np.maximum(
        selected_error_upper,
        np.finfo(np.float64).tiny,
    )

    plt.fill_between(
        epsilon_array,
        lower_bound,
        upper_bound,
        color=line.get_color(),
        alpha=0.2,
    )


plt.xscale("log")
plt.yscale("log")
plt.xlabel("Privacy Budget (Epsilon)")

if IS_CLASSIFICATION:
    plt.ylabel("Selected Classification Error")
else:
    plt.ylabel("Selected Mean MSE")

plt.title(
    f"Median Selected Performance over {N_SELECTION_REPEATS} "
    "Private Hyperparameter Selections\n"
    "Shading: Equal-Tail 95% Empirical Interval"
)
plt.grid(True, which="both", linestyle="-", alpha=0.2)
plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3)
plt.tight_layout()

summary_fname = (
    "comparison_selected_error_median_equal_tail_95_"
    f"{N_SELECTION_REPEATS}_repeats.jpg"
)
plt.savefig(
    os.path.join(save_path, summary_fname),
    dpi=300,
    bbox_inches="tight",
)
plt.show()


# ------------------------------------------------------------
# Final median and equal-tail 95% empirical-interval table
# ------------------------------------------------------------

df_median = pd.DataFrame(table_median, index=epsilon_array)
df_lower = pd.DataFrame(table_lower, index=epsilon_array)
df_upper = pd.DataFrame(table_upper, index=epsilon_array)
if not IS_PUMA:
    v = 1.0
df_mean = pd.DataFrame(table_mean, index=epsilon_array)/v
df_mean_ci95_half_width = pd.DataFrame(
    table_mean_ci95_half_width,
    index=epsilon_array,
)/v

df_median.index.name = "Epsilon"
df_lower.index.name = "Epsilon"
df_upper.index.name = "Epsilon"
df_mean.index.name = "Epsilon"
df_mean_ci95_half_width.index.name = "Epsilon"

headers = ["Epsilon"] + list(df_median.columns)
table_rows = []

for eps in df_median.index:
    median_row = df_median.loc[eps]
    lower_row = df_lower.loc[eps]
    upper_row = df_upper.loc[eps]

    private_columns = [
        column
        for column in df_median.columns
        if not column.startswith("NonPrivate")
    ]

    if private_columns:
        best_column = median_row[private_columns].idxmin()
    else:
        best_column = None

    output_row = [f"{eps:.2e}"]

    for column in df_median.columns:
        error_median = median_row[column]
        error_lower = lower_row[column]
        error_upper = upper_row[column]

        formatted_value = (
            f"{error_median:.3e} "
            f"[{error_lower:.3e}, {error_upper:.3e}]"
        )

        if column == best_column:
            formatted_value = (
                f"\033[1m{formatted_value}\033[0m"
            )

        output_row.append(formatted_value)

    table_rows.append(output_row)


result_name = (
    "Classification Error"
    if IS_CLASSIFICATION
    else "MSE"
)

print("\n" + "=" * 100)
print(
    f"{result_name.upper()} OVER "
    f"{N_SELECTION_REPEATS} PRIVATE SELECTIONS "
    "(MEDIAN [2.5%, 97.5%])"
)
print("=" * 100)

print(
    tabulate(
        table_rows,
        headers=headers,
        tablefmt="simple",
        disable_numparse=True,
    )
)

print("=" * 100)


# ------------------------------------------------------------
# Final mean and normal-approximation 95% CI table
# Each entry is mean +/- 1.96 * sample_std / sqrt(num_repetitions).
# ------------------------------------------------------------

mean_headers = ["Epsilon"] + list(df_mean.columns)
mean_table_rows = []

for eps in df_mean.index:
    mean_row = df_mean.loc[eps]
    ci95_half_width_row = df_mean_ci95_half_width.loc[eps]

    private_columns = [
        column
        for column in df_mean.columns
        if not column.startswith("NonPrivate")
    ]

    if private_columns:
        best_column = mean_row[private_columns].idxmin()
    else:
        best_column = None

    output_row = [f"{eps:.2e}"]

    for column in df_mean.columns:
        error_mean = mean_row[column]
        error_ci95_half_width = ci95_half_width_row[column]

        formatted_value = (
            f"{error_mean:.3e} +/- "
            f"{error_ci95_half_width:.3e}"
        )

        if column == best_column:
            formatted_value = (
                f"\033[1m{formatted_value}\033[0m"
            )

        output_row.append(formatted_value)

    mean_table_rows.append(output_row)


print("\n" + "=" * 100)
print(
    f"{result_name.upper()} OVER "
    f"{N_SELECTION_REPEATS} PRIVATE SELECTIONS "
    "(MEAN +/- NORMAL 95% CI HALF-WIDTH)"
)
print(
    "Half-width = 1.96 * sample_std / "
    f"sqrt({N_SELECTION_REPEATS})"
)
print("=" * 100)

print(
    tabulate(
        mean_table_rows,
        headers=mean_headers,
        tablefmt="simple",
        disable_numparse=True,
    )
)

print("=" * 100)
