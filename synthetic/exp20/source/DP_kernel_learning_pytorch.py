#python DP_kernel_learning.py
import math
import random
import configparser
import argparse
import os
import time
import cpuinfo
import ast
import zarr
import numpy as np
import logging
import psutil
from typing import Final
import torch
import gc
# Set the logging level to Warning to suppress INFO/DEBUG dumps
logging.getLogger('zarr').setLevel(logging.WARNING)
"""
python DP_kernel_learning.py --exp 8 --algo_type Baseline --learning_random_seed 42 --gpu_usage 1 --gpu_device 1
python DP_kernel_learning.py --exp 8 --algo_type Closed_Form --learning_random_seed 42 --gpu_usage 1 --gpu_device 0
python DP_kernel_learning.py --exp 8 --algo_type Noisy_SGD --gpu_usage 1 --gpu_device 0
python DP_kernel_learning.py --exp 10 --algo_type Noisy_SGD --learning_random_seed 42 --gpu_usage 1

python DP_kernel_learning_pytorch.py --exp 13 --algo_type Baseline --learning_random_seed 42 --gpu_usage 1 --gpu_device 1
python DP_kernel_learning_pytorch.py --exp 24 --algo_type Noisy_SGD --gpu_usage 1 --gpu_device 0
python DP_kernel_learning_pytorch.py --exp 11 --algo_type Closed_Form --learning_random_seed 42 --gpu_usage 1 --gpu_device 1

CUDA_LAUNCH_BLOCKING=1 python DP_kernel_learning_pytorch.py --exp 35 --algo_type Baseline --learning_random_seed 42 --gpu_usage 1 --gpu_device 0
python DP_kernel_learning_pytorch.py --exp 35 --algo_type Noisy_SGD --gpu_usage 1 --gpu_device 1
python DP_kernel_learning_pytorch.py --exp 28 --algo_type Noisy_SGD --gpu_usage 1 --gpu_device 2
CUDA_LAUNCH_BLOCKING=1 python DP_kernel_learning_pytorch.py --exp 35 --algo_type Closed_Form --learning_random_seed 42 --gpu_usage 1 --gpu_device 0

python DP_kernel_learning_pytorch.py --exp 34 --algo_type ObjPert --learning_random_seed 42 --gpu_usage 1 --gpu_device 0 --loss_type Huber
python DP_kernel_learning_pytorch.py --exp 35 --algo_type ObjPert --learning_random_seed 42 --gpu_usage 1 --gpu_device 0 --loss_type Smoothed_Hinge

python DP_kernel_learning_pytorch.py --exp 35 --algo_type Noisy_SGD --learning_random_seed 42 --gpu_usage 1 --gpu_device 3 --loss_type Huber
python DP_kernel_learning_pytorch.py --exp 35 --algo_type Noisy_SGD --learning_random_seed 42 --gpu_usage 1 --gpu_device 3 --loss_type Smoothed_Hinge

python DP_kernel_learning_pytorch.py --exp 28 --algo_type NonPrivate --learning_random_seed 42 --gpu_usage 1 --gpu_device 2

"""
def get_args():
    parser = argparse.ArgumentParser(description="Select an experimental setting and a set of parameters for DP Kernel Learning, and run the experiment.")
    parser.add_argument('--exp', type=int, help='Experimental setting', default=1) # Argument for selecting the experimental setting, default is 1
    parser.add_argument('--algo_type', type=str, help='Algorithm type', choices=['Baseline', 'Noisy_SGD','Closed_Form', 'NonPrivate', 'ObjPert'], default='Baseline') # Argument for selecting the algorithm type, default is 1
    #parser.add_argument('--param_settings', type=int, help='Parameter Settings', default=1) # Argument for selecting the parameter settings, default is 1
    parser.add_argument('--learning_random_seed', type=int, help='Learning Random Seed', default=42) # Argument for selecting the learning random seed, default is 42
    parser.add_argument('--gpu_usage', type=int, choices = [0, 1], default = 1)
    parser.add_argument('--gpu_device', type=int, choices = [0, 1, 2, 3, 4, 5, 6,7], default = 0)
    parser.add_argument(
        '--loss_type',
        type=str,
        default='MSE',
        help='Loss function to use',
        choices=['MSE', 'Huber', 'Smoothed_Hinge', 'LogCosh'],
    )

    args = parser.parse_args()
    return args

args = get_args()

def setup_environment(args):
    global np
    PRECISION: Final = 64
    DEVICE_NUM: Final = args.gpu_device

    print(f"Precision: {PRECISION}")

    if args.gpu_usage == 1 and torch.cuda.is_available():
        DEVICE: Final = torch.device(f"cuda:{args.gpu_device}")
        # Clear CUDA Cache explicitly
        torch.cuda.empty_cache()
    else:
        DEVICE: Final = torch.device("cpu")

    # print(f"We are using {DEVICE} via PyTorch framework")
    # print("Is CUDA available?:", torch.cuda.is_available())
    # print("Total GPU count:", torch.cuda.device_count())
    if DEVICE.type == 'cuda':
        print("Current device index:", torch.cuda.current_device())
    else:
        print("Current device: CPU")
    #print(f"We are using {DEVICE}.")

    return PRECISION, DEVICE, DEVICE_NUM

PRECISION, DEVICE, DEVICE_NUM = setup_environment(args)

def create_directories(args):
    """Ensures output paths exist."""
    PATH: Final = os.path.join(os.getcwd(), f"Experiment_{args.exp}")
    PATH_RESULTS: Final = os.path.join(PATH, "Results")
    PATH_PARAM: Final = os.path.join(PATH, "parameter_generation")
    PATH_FEATURE: Final = os.path.join(PATH, "feature_maps")
    if not os.path.exists(PATH_RESULTS):
        os.makedirs(PATH_RESULTS)
        print(f"Creating The Directory: {PATH_RESULTS}")
    return PATH, PATH_PARAM, PATH_FEATURE, PATH_RESULTS

PATH, PATH_PARAM, PATH_FEATURE, PATH_RESULTS = create_directories(args)

# print(f"The experiment: {args.exp}, Algorithm type: {args.algo_type}, Loss function: {args.loss_type} @@@@@@@@@@@@@@@@@@@")

# (algo_type, loss_type, feature_type) pairs that are of interest for the current experimental setting


config_exp: Final = configparser.ConfigParser()
config_exp.read(os.path.join(PATH, 'experiment_settings.ini'))
# Accessing values
DATA_TYPE: Final = str(config_exp.get('General', 'data_type'))
EPSILON_ARRAY: Final = np.asarray(eval(config_exp.get('General', 'epsilon_list')), dtype=float)
config_general = configparser.ConfigParser()

DELTA: Final = config_exp.getfloat('General', 'delta')
M_MAX: Final = config_exp.getint('General', 'max_feature_num')
M_MAX_RANGE: Final = np.arange(M_MAX)

EPS: Final = len(EPSILON_ARRAY)
EPS_RANGE = np.arange(EPS)
kernel_bandwidth_list_str = config_exp.get('General', 'kernel_bandwidth_list')
if len(kernel_bandwidth_list_str.split(',')) == 2:
    kernel_bandwidth_list = float(eval(kernel_bandwidth_list_str.split(',')[0]))
    KERNEL_BANDWIDTH_ARRAY = np.ones((1,))* kernel_bandwidth_list
else:
    KERNEL_BANDWIDTH_ARRAY = np.array(eval(kernel_bandwidth_list_str))

if KERNEL_BANDWIDTH_ARRAY.ndim == 0:
    KERNEL_BANDWIDTH_ARRAY = np.atleast_1d(KERNEL_BANDWIDTH_ARRAY)
#print(KERNEL_BANDWIDTH_ARRAY)
#print(KERNEL_BANDWIDTH_ARRAY.ndim)

if DATA_TYPE == 'Synthetic':
    generated_data_num = config_exp.getint('Generation', 'generated_data_num')
    K: Final = generated_data_num
    SAMPLE_SIZE: Final = config_exp.getint('Synthetic_Data', 'train_sample_size')
    configured_test_size = config_exp.getint('Synthetic_Data', 'test_sample_size')
    configured_val_size = config_exp.getint(
        'Synthetic_Data',
        'val_sample_size',
        fallback=0,
    )
    if configured_val_size > 0:
        TEST_SIZE: Final = configured_test_size
        VAL_SIZE: Final = configured_val_size
    else:
        # Older synthetic configurations used ``test_sample_size`` for the
        # entire holdout set. Split that holdout deterministically so test
        # errors are not reused for hyperparameter selection.
        TEST_SIZE: Final = configured_test_size // 2
        VAL_SIZE: Final = configured_test_size - TEST_SIZE
        print(
            "Synthetic val_sample_size is absent; splitting the configured "
            f"holdout into test={TEST_SIZE} and validation={VAL_SIZE}."
        )
    with np.load(os.path.join(PATH, 'experiment_setting.npz')) as setting:
        synthetic_coefficients = np.asarray(setting['coeffs'], dtype=float)
    coefficient_bound = max(
        np.sum(np.clip(synthetic_coefficients, 0, None)),
        np.sum(np.clip(-synthetic_coefficients, 0, None)),
    )
    Y_UPPER_BOUND: Final = (
        coefficient_bound
        + config_exp.getfloat('Synthetic_Data', 'noise_level')
    )
    Y_LOWER_BOUND: Final = -Y_UPPER_BOUND
else:
    SAMPLE_SIZE: Final = config_exp.getint(DATA_TYPE+"_Data", 'train_sample_size')
    TEST_SIZE: Final = config_exp.getint(DATA_TYPE+"_Data", 'test_sample_size')
    VAL_SIZE: Final = config_exp.getint(DATA_TYPE+"_Data", 'val_sample_size')
    Y_UPPER_BOUND: Final = config_exp.getfloat(DATA_TYPE+"_Data", 'y_upper_bound')
    Y_LOWER_BOUND: Final = config_exp.getfloat(DATA_TYPE+"_Data", 'y_lower_bound')

    K: Final = 1

K_RANGE: Final = np.arange(K)
if KERNEL_BANDWIDTH_ARRAY.ndim == 0:
    SIG_LEN: Final = 1
else:
    SIG_LEN: Final = len(KERNEL_BANDWIDTH_ARRAY)
class ZarrRepeater:
    def __init__(self, original_zarr, num_features):
        self.zarr = original_zarr
        self.num_features = num_features
        # Report original shape to satisfy Zarr's internal bounds check
        self.shape = original_zarr.shape

    def __getitem__(self, selection):
        if selection is Ellipsis:
            return self.zarr[:]

        if isinstance(selection, tuple):
            selection_list = list(selection)
            
            # Dimension 1 is the 'H_flat' dimension in Z_train[:, h_idx_batch, :]
            h_idx = selection_list[1]
            
            # Apply modulo only if it's not a slice (i.e., it's the index array)
            if not isinstance(h_idx, slice):
                selection_list[1] = h_idx % self.num_features
                
            return self.zarr[tuple(selection_list)]
        
        return self.zarr[selection]


def physical_h_indices(flat_indices, logical_dims, physical_dims, feature_type):
    """Map logical (k-th, epsilon, bandwidth, replicate) rows to Zarr rows.

    Nystrom stores those four coordinates in the order declared by
    ``H_flat_dims``.  The historical RFF/RP converter stores its two
    nontrivial coordinates as (replicate, bandwidth), while its metadata
    declares (bandwidth, replicate).  Keeping that legacy storage mapping
    explicit prevents synthetic replicates from being mixed at training or
    evaluation time without rewriting the shared feature stores.
    """
    logical_dims = tuple(int(value) for value in logical_dims)
    physical_dims = tuple(int(value) for value in physical_dims)
    if len(logical_dims) != 4 or len(physical_dims) != 4:
        raise ValueError("H dimensions must be four-dimensional.")

    coordinates = []
    remainder = flat_indices
    for dimension in reversed(logical_dims):
        coordinates.append(remainder % dimension)
        remainder = torch.div(remainder, dimension, rounding_mode='floor')
    k_th_idx, epsilon_idx, bandwidth_idx, replicate_idx = reversed(coordinates)

    k_th_idx = k_th_idx % physical_dims[0]
    epsilon_idx = epsilon_idx % physical_dims[1]
    bandwidth_idx = bandwidth_idx % physical_dims[2]
    replicate_idx = replicate_idx % physical_dims[3]

    if feature_type in {'RFF', 'RP'}:
        if physical_dims[0] != 1 or physical_dims[1] != 1:
            raise ValueError(
                f"Unexpected {feature_type} H dimensions: {physical_dims}."
            )
        return replicate_idx * physical_dims[2] + bandwidth_idx

    return (
        (
            (k_th_idx * physical_dims[1] + epsilon_idx)
            * physical_dims[2]
            + bandwidth_idx
        )
        * physical_dims[3]
        + replicate_idx
    )


IS_CLASSIFICATION = False
if DATA_TYPE in ['MNIST', 'SUSY', 'HIGGS', 'GasSensorArrayDrift', 'Bank', 'magic04']:
    IS_CLASSIFICATION = True
IS_CLASSIFICATION: Final = IS_CLASSIFICATION

if IS_CLASSIFICATION:
    INTERESTED_EXPERIMENTS: Final =[
    ('Baseline', 'MSE', 'RFF'),
    ('Baseline', 'MSE', 'Nystrom'),
    ('Noisy_SGD', 'MSE', 'RFF'),
    ('Noisy_SGD', 'Huber', 'RFF'),
    ('Noisy_SGD', 'Smoothed_Hinge', 'RFF'),
    ('Closed_Form', 'MSE', 'RFF'),
    ('Closed_Form', 'MSE', 'Nystrom'),
    ('Closed_Form', 'MSE', 'RP'),
    ('ObjPert', 'Huber', 'RFF'),
    ('ObjPert', 'Smoothed_Hinge', 'RFF'),
    ('ObjPert', 'Huber', 'RP'),
    ('ObjPert', 'Smoothed_Hinge', 'RP'),
    ('ObjPert', 'Huber', 'Nystrom'),
    ('ObjPert', 'Smoothed_Hinge', 'Nystrom')
]
else:
    INTERESTED_EXPERIMENTS: Final =[
    ('Baseline', 'MSE', 'RFF'),
    ('Baseline', 'MSE', 'Nystrom'),
    ('Noisy_SGD', 'MSE', 'RFF'),
    ('Noisy_SGD', 'Huber', 'RFF'),
    ('Noisy_SGD', 'LogCosh', 'RFF'),
    ('Closed_Form', 'MSE', 'RFF'),
    ('Closed_Form', 'MSE', 'Nystrom'),
    ('Closed_Form', 'MSE', 'RP'),
    ('ObjPert', 'Huber', 'RFF'),
    ('ObjPert', 'LogCosh', 'RFF'),
    ('ObjPert', 'Huber', 'RP'),
    ('ObjPert', 'LogCosh', 'RP'),
    ('ObjPert', 'Huber', 'Nystrom'),
    ('ObjPert', 'LogCosh', 'Nystrom')
]

HYPERPARAMETERS = {}
with np.load(os.path.join(PATH_PARAM, "parameters.npz")) as data:
    HYPERPARAMETERS['projection_dimension'] = data['projection_dimension']
    HYPERPARAMETERS['k_mean_threshold'] = data['k_mean_threshold']
    K_TH: Final = len(HYPERPARAMETERS['k_mean_threshold'])
    TRAINING_BUDGET_KEY: Final = (
        'iteration' if 'iteration' in data.files else 'epoch'
    )
    if args.algo_type == 'Baseline':
        HYPERPARAMETERS[TRAINING_BUDGET_KEY] = data[TRAINING_BUDGET_KEY]
        HYPERPARAMETERS['stepsize'] = data['stepsize']
        E: Final = len(HYPERPARAMETERS[TRAINING_BUDGET_KEY])
        ETA: Final = len(HYPERPARAMETERS['stepsize'])
    elif args.algo_type == 'Noisy_SGD':
        HYPERPARAMETERS[TRAINING_BUDGET_KEY] = data[TRAINING_BUDGET_KEY]
        HYPERPARAMETERS['stepsize'] = data['stepsize']
        HYPERPARAMETERS['gradient_clip'] = data['gradient_clip']
        HYPERPARAMETERS['batch_size'] = data['batch_size']
        E: Final = len(HYPERPARAMETERS[TRAINING_BUDGET_KEY])
        ETA: Final = len(HYPERPARAMETERS['stepsize'])
        G: Final = len(HYPERPARAMETERS['gradient_clip'])
        B: Final = len(HYPERPARAMETERS['batch_size'])
    elif args.algo_type == 'Closed_Form':
        HYPERPARAMETERS['ridge_lambda'] = data['ridge_lambda']
        LAM: Final = len(HYPERPARAMETERS['ridge_lambda'])
    else:
        HYPERPARAMETERS['ridge_lambda'] = data['ridge_lambda']
        LAM: Final = len(HYPERPARAMETERS['ridge_lambda'])
HYPERPARAMETERS: Final = HYPERPARAMETERS

PROJ: Final = len(HYPERPARAMETERS['projection_dimension'])
PROJ_RANGE: Final = np.arange(PROJ)
MASK: Final = M_MAX_RANGE < np.array(HYPERPARAMETERS['projection_dimension'])[:, np.newaxis] # (Proj, M_max)

NOISE_LEVELS = {}
FEATURE_MAP = []
with np.load(os.path.join(PATH_PARAM, "noise_level.npz")) as data:
    if args.algo_type == 'Baseline':
        NOISE_LEVELS['RFF'] = data['noise_level_baseline_RFF']
        NOISE_LEVELS['Nystrom'] = data['noise_level_baseline_Nystrom']
        if os.path.exists(os.path.join(PATH_FEATURE, 'RFF.zarr')):
            FEATURE_MAP.append('RFF')
        if os.path.exists(os.path.join(PATH_FEATURE, 'Nystrom.zarr')):
            FEATURE_MAP.append('Nystrom')
    elif args.algo_type == 'Noisy_SGD':
        NOISE_LEVELS['RFF'] = data['noise_level_NoisySGD_RFF']
        if os.path.exists(os.path.join(PATH_FEATURE, 'RFF.zarr')):
            FEATURE_MAP.append('RFF')
        #if os.path.exists(os.path.join(PATH_FEATURE, 'Nystrom.zarr')):
        #    FEATURE_MAP.append('Nystrom')
    elif args.algo_type == 'Closed_Form':
        NOISE_LEVELS['RFF1'] = data['noise_level1_ClosedFrom_RFF']
        NOISE_LEVELS['Nystrom1'] = data['noise_level1_ClosedFrom_Nystrom']
        NOISE_LEVELS['RP1'] = data['noise_level1_ClosedFrom_RP']
        NOISE_LEVELS['RFF2'] = data['noise_level2_ClosedFrom_RFF']
        NOISE_LEVELS['Nystrom2'] = data['noise_level2_ClosedFrom_Nystrom']
        NOISE_LEVELS['RP2'] = data['noise_level2_ClosedFrom_RP']
        if os.path.exists(os.path.join(PATH_FEATURE, 'RFF.zarr')):
            FEATURE_MAP.append('RFF')
        if os.path.exists(os.path.join(PATH_FEATURE, 'RP.zarr')):
            FEATURE_MAP.append('RP')
        if os.path.exists(os.path.join(PATH_FEATURE, 'Nystrom.zarr')):
            FEATURE_MAP.append('Nystrom')
    else:
        NOISE_LEVELS['RFF'] = data['noise_level_ObjPert_RFF']
        NOISE_LEVELS['Nystrom'] = data['noise_level_ObjPert_Nystrom']
        NOISE_LEVELS['RP'] = data['noise_level_ObjPert_RP']
        if os.path.exists(os.path.join(PATH_FEATURE, 'RFF.zarr')):
            FEATURE_MAP.append('RFF')
        if os.path.exists(os.path.join(PATH_FEATURE, 'RP.zarr')):
            FEATURE_MAP.append('RP')
        if os.path.exists(os.path.join(PATH_FEATURE, 'Nystrom.zarr')):
            FEATURE_MAP.append('Nystrom')

NOISE_LEVELS: Final = NOISE_LEVELS
FEATURE_MAP: Final = FEATURE_MAP
K_REPEAT: Final = 10 # Number of repeats for each k in the real data generation

FEATURE_MAP_FILE_NAME_CONVERT: Final = {
    'RFF': 'Random Fourier Features',
    'Nystrom': 'Nystrom Features',
    'RP': 'Random Projections'
}

import torch
import torch.nn.functional as F
import numpy as np


def elementwise_loss(pred, y_true, loss_type=None, delta=1.0):
    """Return an unreduced loss with the same shape as ``pred``.

    The MSE convention is 0.5 * squared error, so its derivative agrees with
    the ``pred - y_true`` gradient used by SGD.  Objective perturbation sums
    this tensor and divides only by the number of samples; doing so preserves
    the independent hyperparameter/task dimensions and sums output classes.
    """
    loss_type = args.loss_type if loss_type is None else loss_type

    if loss_type == 'MSE':
        residual = pred - y_true
        return 0.5 * residual.square()

    if loss_type == 'Huber':
        residual = pred - y_true
        abs_residual = residual.abs()
        return torch.where(
            abs_residual <= delta,
            0.5 * residual.square(),
            delta * (abs_residual - 0.5 * delta),
        )

    if loss_type == 'Smoothed_Hinge':
        # Huberized hinge with transition region 0 < y*f(x) < 1.
        # This loss requires one-vs-rest targets in {-1, 1}.
        margin = y_true * pred
        return torch.where(
            margin >= 1.0,
            torch.zeros_like(margin),
            torch.where(
                margin > 0.0,
                0.5 * (1.0 - margin).square(),
                0.5 - margin,
            ),
        )

    if loss_type == 'LogCosh':
        residual = pred - y_true
        abs_residual = residual.abs()
        # Stable identity: log(cosh(x)) = |x| + softplus(-2|x|) - log(2).
        return abs_residual + F.softplus(-2.0 * abs_residual) - math.log(2.0)

    raise ValueError(f"Unsupported loss type: {loss_type}")


def loss_gradient_wrt_prediction(pred, y_true, loss_type=None, delta=1.0):
    """Analytic derivative of :func:`elementwise_loss` with respect to pred."""
    loss_type = args.loss_type if loss_type is None else loss_type

    if loss_type == 'MSE':
        return pred - y_true

    if loss_type == 'Huber':
        residual = pred - y_true
        return torch.where(
            residual.abs() <= delta,
            residual,
            delta * residual.sign(),
        )

    if loss_type == 'Smoothed_Hinge':
        margin = y_true * pred
        return torch.where(
            margin >= 1.0,
            torch.zeros_like(margin),
            torch.where(
                margin > 0.0,
                y_true * (margin - 1.0),
                -y_true,
            ),
        )

    if loss_type == 'LogCosh':
        return torch.tanh(pred - y_true)

    raise ValueError(f"Unsupported loss type: {loss_type}")


def loss(pred, y_true):
    """Backward-compatible entry point for the configured unreduced loss."""
    return elementwise_loss(pred, y_true, loss_type=args.loss_type)

def gradient_squared_loss(x, pred, y_true, offsets):
    # Dimensions expected by baseline: x (B_H, M_sum), pred (B_H, Proj, num_classes)
    # Dimensions expected by Noisy_SGD: x (B_H, B_b, M_sum), pred (B_H, B_b, M_sum, num_classes)
    
    diff = pred - y_true
    
    # Check the size of the projection/feature dimension (Dimension index 1 for baseline, index 2 for Noisy_SGD)
    pred_dim_size = pred.shape[-2] 
    x_dim_size = x.shape[-1]
    
    if pred_dim_size != x_dim_size:
        # --- BASELINE PATH ---
        # pred has size 'Proj' (e.g. 3), but x has size 'M_sum' (e.g. 9000)
        # We need map_idx to broadcast Proj up to M_sum.
        
        # Safe-guarding map_idx bounds just in case
        safe_map_idx = torch.clamp(map_idx, 0, diff.shape[-2] - 1)
        
        if diff.ndim == 3:  # Baseline format (B_H, Proj, num_classes)
            mapped_diff = diff[:, safe_map_idx, :]
        else:               # Batched baseline format (B_H, B_b, Proj, num_classes)
            mapped_diff = diff[:, :, safe_map_idx, :]
    else:
        # --- NOISY_SGD OPTIMIZED PATH ---
        # pred is already fully expanded to M_sum (9000) inside Noisy_SGD.
        # No mapping indexing required!
        mapped_diff = diff
        
    # Element-wise gradient computation
    grad = x.unsqueeze(-1) * mapped_diff
    return torch.clamp(grad, -1e9, 1e9)

def gradient_general_loss(x, pred, y_true, offsets=None, loss_type=None):
    """Per-example parameter gradient used by Noisy SGD.

    ``pred`` is already expanded from projection blocks to the concatenated
    feature dimension, so multiplying the prediction derivative by ``x``
    applies the chain rule independently to every feature and output class.
    """
    grad_pred = loss_gradient_wrt_prediction(
        pred,
        y_true,
        loss_type=loss_type,
    )
    grad = x.unsqueeze(-1) * grad_pred
    return torch.clamp(grad, -1e9, 1e9)


def gradient_huber_loss(x, pred, y_true, offsets, delta=1.0):
    return gradient_general_loss(
        x,
        pred,
        y_true,
        offsets=offsets,
        loss_type='Huber',
    )


def gradient_Smoothed_Hinge_loss(x, pred, y_true, offsets):
    return gradient_general_loss(
        x,
        pred,
        y_true,
        offsets=offsets,
        loss_type='Smoothed_Hinge',
    )


def gradient_log_cosh_loss(x, pred, y_true, offsets):
    return gradient_general_loss(
        x,
        pred,
        y_true,
        offsets=offsets,
        loss_type='LogCosh',
    )
import os
import numpy as np
import torch

import torch
import numpy as np

def baseline_learning(Z_train_zarr, Y_train, feature_type, meta):
    """
    Complete Cross-Grid Primal Vectorized Gradient Descent Solver.
    
    Fixed: Implemented explicit torch.clamp transformations on n_table index tensors.
    This guarantees that indexing operations inside the CUDA threads cannot exceed the 
    physical layout limits of the noise level array.
    """
    # Input Shapes:
    # Z_train_zarr: Zarr array pointer or array-like -> (SAMPLE_SIZE, H_real, M_sum)
    # Y_train: torch.Tensor or array-like -> (k, SAMPLE_SIZE, num_classes)
    # meta['H_flat_dims']: Tuple -> (k_th_eff, Eps_eff, sig_len, k)
    
    import gc
    import numpy as np
    import torch
    
    # ==========================================================================
    # 1. STRUCTURAL DIMENSION EXTRACTION & REALIGNMENT
    # ==========================================================================
    offsets = meta['offsets']                       # Shape: (num_projections + 1,)
    physical_h_dims = tuple(int(value) for value in meta['H_flat_dims'])
    h_dims = physical_h_dims                        # Tuple: (k_th_eff, Eps_eff, sig_len, k)
    k_th_eff, Eps_eff, sig_len, k = h_dims
    
    n_table_np = np.array(NOISE_LEVELS[feature_type])  # (E, ETA, k, EPS)
    H_real = int(np.prod(h_dims))                   # Scalar integer value
    
    if DATA_TYPE != 'Synthetic': # when k=1
        k_dim = K_REPEAT
        k = K_REPEAT
        h_dims = (k_th_eff, Eps_eff, sig_len, k_dim)
        
        Y_train = torch.repeat_interleave(Y_train, K_REPEAT, dim=0)
        Z_train_zarr = ZarrRepeater(Z_train_zarr, H_real)
        
        n_table_np = np.repeat(n_table_np, K_REPEAT, axis=2)

    # Swap Axis 2 (k) and Axis 3 (EPS) -> Final Shape: (E, ETA, EPS, k)
    n_table_np = n_table_np.transpose(0, 1, 3, 2)

    H_total = int(np.prod(h_dims))                  # Scalar integer value
    eta_array = torch.tensor(HYPERPARAMETERS['stepsize'], device=DEVICE) # Shape: (ETA,)
    
    if TRAINING_BUDGET_KEY == 'iteration':
        T_array_np = np.asarray(HYPERPARAMETERS['iteration'], dtype=int)
    else:
        T_array_np = (
            np.asarray(HYPERPARAMETERS['epoch']) * SAMPLE_SIZE
        ).astype(int)
    T_array = torch.tensor(T_array_np, dtype=torch.long, device=DEVICE)          # Shape: (E,)
    T_max = int(np.max(T_array_np))                 # Scalar integer value
    
    M_sum = int(np.sum(HYPERPARAMETERS['projection_dimension'])) # Scalar integer value
    virtual_h_dims = (k_th_eff, EPS, sig_len, k)    
    H_total_virtual = int(np.prod(virtual_h_dims))  
    num_classes = Y_train.shape[-1] if Y_train.ndim > 2 else 1 # Scalar integer value

    w_results = torch.zeros((ETA, H_total_virtual, E, M_sum, num_classes), device='cpu', dtype=torch.float64)

    coords = np.unravel_index(np.arange(H_total_virtual), virtual_h_dims) 
    k_indices_global = torch.tensor(coords[3], dtype=torch.long, device=DEVICE)   
    eps_indices_global = torch.tensor(coords[1], dtype=torch.long, device=DEVICE) 
    
    offsets_tensor = torch.tensor(offsets, dtype=torch.long, device=DEVICE)       
    segment_lengths = torch.diff(offsets_tensor)    
    
    # ==========================================================================
    # 2. VRAM AUTO-SIZING & PARALLELIZATION ENVELOPE CONFIGURATION
    # ==========================================================================
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize(device=DEVICE)
        free_mem, _ = torch.cuda.mem_get_info(device=DEVICE)
    else:
        free_mem = 4 * 1024 * 1024 * 1024 
        
    total_mega_virtual = int(H_total_virtual * ETA) 
    r = 0.2
    
    total_loading = (free_mem * r) > (H_total * SAMPLE_SIZE * M_sum * 8)
    
    if total_loading:
        Z_train_chunk = torch.from_numpy(np.array(Z_train_zarr[...])).to(DEVICE, dtype=torch.float64)
        B_task = total_mega_virtual
        print("Full loading")
        while (free_mem * r) < (SAMPLE_SIZE * B_task * M_sum * 8) and B_task > 1:
            B_task = B_task // 2
        B_task = max(1, int(B_task))
        if B_task != total_mega_virtual:
            B_task = 2**(math.floor(np.log2(B_task)))
    else:
        print("Partial loading")
        B_task = 2**np.floor(np.log2(total_mega_virtual))
        r = 0.1
        while (free_mem * r) < (SAMPLE_SIZE * B_task * M_sum * 8) and B_task > 1:
            B_task = B_task // 2
        B_task = max(1, int(B_task))
        
    print(f"PyTorch Safe Vectorized Batch Size: {B_task} / {total_mega_virtual}")
    n_table = torch.from_numpy(n_table_np).to(DEVICE) # Shape: (E, ETA, EPS, k)

    # Fetch physical dimensions of the table for defensive boundary indexing
    n_table_snap_limit = n_table.shape[0]
    n_table_eta_limit  = n_table.shape[1]
    n_table_eps_limit  = n_table.shape[2]
    n_table_k_limit    = n_table.shape[3]

    mega_idx_all = torch.arange(total_mega_virtual, device=DEVICE) 
    eta_idx_all = mega_idx_all // H_total_virtual                 
    h_idx_all = mega_idx_all % H_total_virtual                    

    # ==========================================================================
    # 3. VECTORIZED GRID EXECUTION CHUNKS
    # ==========================================================================
    for task_start in range(0, total_mega_virtual, B_task):
        task_end = min(task_start + B_task, total_mega_virtual)
        curr_B = task_end - task_start
        if curr_B <= 0:
            continue
            
        h_idx_batch = h_idx_all[task_start:task_end]  
        eta_idx_gpu = eta_idx_all[task_start:task_end]  
        
        k_idx_gpu = k_indices_global[h_idx_batch]      
        eps_idx_gpu = eps_indices_global[h_idx_batch]  
        
        w_local = torch.zeros((curr_B, M_sum, num_classes), device=DEVICE, dtype=torch.float64) 
        eta_local = eta_array[eta_idx_gpu].view(curr_B, 1, 1) 
        
        real_h_idx_gpu = physical_h_indices(
            h_idx_batch,
            virtual_h_dims,
            physical_h_dims,
            feature_type,
        )
        
        if not total_loading:
            real_h_idx_np = real_h_idx_gpu.cpu().numpy() 
            z_slice = np.array(Z_train_zarr[:, real_h_idx_np, :]) 
            Z_task_view = torch.from_numpy(z_slice).to(DEVICE, dtype=torch.float64).permute(1, 0, 2).contiguous() 
        else:
            Z_task_view = None 

        yi_task = Y_train[k_idx_gpu].permute(0, 2, 1).contiguous() 

        # ==========================================================================
        # 4. IN-PLACE OPTIMIZATION LOOP EXECUTION
        # ==========================================================================
        with torch.no_grad():
            batch_steps = torch.arange(curr_B, device=DEVICE) 
            
            for t in range(T_max):
                i_batch = torch.randint(0, SAMPLE_SIZE, (curr_B,), device=DEVICE) 
                
                if total_loading:
                    xi = Z_train_chunk[i_batch, real_h_idx_gpu, :] 
                else:
                    xi = Z_task_view[batch_steps, i_batch, :]      
                    
                yi = yi_task[batch_steps, :, i_batch].unsqueeze(1) 

                elem_prod = xi.unsqueeze(-1) * w_local             
                
                elem_prod_perm = elem_prod.transpose(0, 1).contiguous() 
                pred_perm = torch.segment_reduce(elem_prod_perm, reduce="sum", lengths=segment_lengths) 
                pred = pred_perm.transpose(0, 1)
                
                grad = gradient_squared_loss(xi, pred, yi, offsets) 
                w_local.sub_(eta_local * grad) 

                # ==========================================================================
                # 5. DIFFERENTIAL PRIVACY SNAPSHOTS & COORD INJECTION
                # ==========================================================================
                completed_iterations = t + 1
                if completed_iterations in T_array:
                    snap_idx = int(
                        torch.where(T_array == completed_iterations)[0][0].item()
                    )
                    
                    # --- FIXED: DEFENSIVE CLAMP BOUNDARIES PREVENT CUDA DSA FAULTS ---
                    safe_snap_idx = np.clip(snap_idx, 0, n_table_snap_limit - 1)
                    safe_eta_idx  = torch.clamp(eta_idx_gpu, 0, n_table_eta_limit - 1)
                    safe_eps_idx  = torch.clamp(eps_idx_gpu, 0, n_table_eps_limit - 1)
                    safe_k_idx    = torch.clamp(k_idx_gpu, 0, n_table_k_limit - 1)
                    
                    # Safely pull the multi-dimensional tracking metrics from the table
                    sigmas = n_table[safe_snap_idx, safe_eta_idx, safe_eps_idx, safe_k_idx].view(curr_B, 1, 1) 
                    noise = torch.randn_like(w_local) 
                    
                    w_noisy = torch.addcmul(w_local, sigmas, noise) 
                    
                    w_flat_view = w_results.view(-1, E, M_sum, num_classes) 
                    w_flat_view[task_start:task_end, snap_idx, :, :] = w_noisy.to('cpu') 

    # ==========================================================================
    # 6. MASTER FRAMEWORK DIMENSION LAYOUT PERMUTATION
    # ==========================================================================
    print("Optimization Complete. Finalizing framework grid shape transformation map...")
    
    w_results = w_results.view((ETA, *virtual_h_dims, E, M_sum, num_classes))
    w_results = w_results.permute(4, 5, 0, 1, 2, 3, 6, 7)
    
    print(f"Primal Model Tensor Built Successfully. Output Shape: {list(w_results.shape)}")
    print("k, E, Eta, k_th_eff, Eps, sig_len, M_sum, num_classes")
    return w_results, "k, E, Eta, k_th_eff, Eps, sig_len, M_sum, num_classes"

import os
import math
import numpy as np
import torch

def Noisy_SGD(Z_train, Y_train, feature_type, meta):
    """
    Differentially Private Noisy SGD Vectorized Optimization Suite.
    Corrected for clean 4D noise tracking, configuration safety boundaries,
    and structured task loop slicing based on baseline-aligned layout logic.
    """
    # 1. Setup metadata & configurations
    training_budget_array = torch.tensor(
        HYPERPARAMETERS[TRAINING_BUDGET_KEY],
        device=DEVICE,
    )
    batch_size_array = torch.tensor(HYPERPARAMETERS['batch_size'], device=DEVICE)
    
    if TRAINING_BUDGET_KEY == 'iteration':
        T_array = training_budget_array.to(torch.long).unsqueeze(1).expand(
            -1,
            len(batch_size_array),
        )
    else:
        T_array = (
            training_budget_array.unsqueeze(1)
            / batch_size_array.unsqueeze(0)
            * SAMPLE_SIZE
        )
    T_array = T_array.to(torch.long).clamp(min=1)
    T_0_array = (T_array // 2).clamp(min=1)
    
    offsets = torch.tensor(meta['offsets'], dtype=torch.long, device=DEVICE)
    
    M_sum = int(np.sum(HYPERPARAMETERS['projection_dimension']))
    segment_ids = torch.zeros(M_sum, dtype=torch.long, device=DEVICE)
    for idx, (start, end) in enumerate(zip(offsets[:-1], offsets[1:])):
        s_clamped = max(0, min(int(start.item()), M_sum))
        e_clamped = max(0, min(int(end.item()), M_sum))
        segment_ids[s_clamped:e_clamped] = idx
        
    num_projections = int(segment_ids.max().item()) + 1
    segment_ids = torch.clamp(segment_ids, 0, num_projections - 1)
    
    physical_h_dims = tuple(int(value) for value in meta['H_flat_dims'])
    h_dims = physical_h_dims  # Shape tracking: (k_th_eff, Eps_eff, sig_len, k)
    k_th_eff, Eps_eff, sig_len, k_dim_meta = h_dims
    H_real = int(np.prod(h_dims))
    
    if isinstance(Y_train, np.ndarray):
        Y_train_tensor = torch.from_numpy(Y_train).to(DEVICE, dtype=torch.float32)
    else:
        Y_train_tensor = Y_train.to(DEVICE, dtype=torch.float32)
        
    num_classes = Y_train_tensor.shape[-1] if Y_train_tensor.ndim > 2 else 1
    
    # Process original raw incoming matrix lookup parameters
    # Given shape profile is strictly 4D: (E, B, G, EPS)
    noise_level_np = np.array(NOISE_LEVELS[feature_type])
    
    if DATA_TYPE != 'Synthetic':
        k_dim = K_REPEAT
        h_dims = (k_th_eff, Eps_eff, sig_len, k_dim)
        Y_train_tensor = Y_train_tensor.repeat_interleave(K_REPEAT, dim=0) 
        Z_train = ZarrRepeater(Z_train, H_real)
        # Note: noise_level_np is strictly 4D (E, B, G, EPS) and has no 'k' axis to repeat.
    else:
        k_dim = k_dim_meta
        
    H_total = int(np.prod(h_dims))
    virtual_h_dims = (k_th_eff, EPS, sig_len, k_dim)
    H_total_virtual = int(np.prod(virtual_h_dims))
    
    E = len(HYPERPARAMETERS[TRAINING_BUDGET_KEY])
    B = len(HYPERPARAMETERS['batch_size'])
    ETA = len(HYPERPARAMETERS['stepsize'])
    G = len(HYPERPARAMETERS['gradient_clip'])
    
    # w_results Master Tracking Shape: (E, B, ETA, G, H_total_virtual, M_sum, num_classes)
    w_results = torch.zeros((E, B, ETA, G, H_total_virtual, M_sum, num_classes), device='cpu', dtype=torch.float32)
    
    flat_indices = torch.arange(H_total_virtual, device=DEVICE)
    coords = []
    rem = flat_indices
    for dim in reversed(virtual_h_dims):
        coords.append(rem % dim)
        rem = torch.div(rem, dim, rounding_mode='floor')
    coords.reverse()
    
    k_indices = coords[3]
    eps_indices = coords[1]
    
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize(device=DEVICE)
        free_mem, _ = torch.cuda.mem_get_info(device=DEVICE)
    else:
        free_mem = 4 * 1024**3
    
    # Batch size is evaluated by the explicit B loop below. Including B here
    # repeats every batch-size experiment B times and overwrites the same
    # output cells.
    total_mega_virtual = H_total_virtual * ETA * G
    total_loading = (free_mem * 0.5) > (H_real * SAMPLE_SIZE * M_sum * 4)
    
    if total_loading:
        r = 0.1
        print("Total Loading")
        Z_train_chunk = torch.from_numpy(np.array(Z_train[...])).to(DEVICE, dtype=torch.float32)
        B_task = int((free_mem * 0.9  - H_total * SAMPLE_SIZE * M_sum * 4 ) * r // (M_sum * 4 * 4 + SAMPLE_SIZE * M_sum * 4))
        B_task = min(B_task, total_mega_virtual)
        B_task = max(1, B_task)
        if B_task != total_mega_virtual:
            B_task = 2**(math.floor(np.log2(B_task)))
    else:
        r = 0.1
        print("Partial Loading")
        B_task = min(total_mega_virtual, 128)
        max_batch = int(max(HYPERPARAMETERS['batch_size']))
        while (free_mem * r) < (M_sum * 4 * 64 + max_batch * B_task * M_sum * 10) and B_task > 1:
            B_task //= 2
        B_task = min(B_task, total_mega_virtual)
        B_task = max(1, B_task)
    print(f"Task Execution Batch Size: {B_task}/{total_mega_virtual}")
    
    # Convert 4D noise layout array securely to target device -> (E, B, G, EPS)
    noise_level_array = torch.from_numpy(noise_level_np).to(DEVICE, dtype=torch.float32) 
    stepsize_lookup = torch.tensor(HYPERPARAMETERS['stepsize'], device=DEVICE, dtype=torch.float32)
    clip_lookup = torch.tensor(HYPERPARAMETERS['gradient_clip'], device=DEVICE, dtype=torch.float32)
    
    expand_seg = segment_ids.view(1, 1, M_sum, 1)

    # Each row identifies one independent projection block.  ``segment_ids``
    # was constructed from ``offsets``, so row p selects
    # offsets[p]:offsets[p + 1] rather than treating all M_sum coordinates as
    # one parameter vector.
    proj_mask = torch.zeros(
        (num_projections, M_sum),
        dtype=torch.float32,
        device=DEVICE,
    )
    proj_mask.scatter_(0, segment_ids.unsqueeze(0), 1.0)
    weight_projection_radius = 100000000.0
    
    # 2. Pipeline Processing Configurations Loop
    for task_start in range(0, total_mega_virtual, B_task):
        print(f"{task_start}/{total_mega_virtual}", end = '\r')
        task_end = min(task_start + B_task, total_mega_virtual)
        curr_B = task_end - task_start
        
        mega_idx = torch.arange(task_start, task_end, dtype=torch.long, device=DEVICE)
        
        h_idx_batch = mega_idx % H_total_virtual
        rem = mega_idx // H_total_virtual
        eta_idx_batch = rem % ETA
        rem = rem // ETA
        g_idx_batch = rem % G
        
        k_idx_gpu = k_indices[h_idx_batch]
        eps_idx_gpu = eps_indices[h_idx_batch]
        
        k_idx_gpu = torch.clamp(k_idx_gpu, 0, Y_train_tensor.shape[0] - 1)
        
        # Maps virtual layout indices back cleanly into real storage locations 
        real_h_idx_gpu = physical_h_indices(
            h_idx_batch,
            virtual_h_dims,
            physical_h_dims,
            feature_type,
        )
        
        eta_local = stepsize_lookup[eta_idx_batch].view(curr_B, 1, 1)
        clip_local = clip_lookup[g_idx_batch].view(curr_B, 1, 1, 1)
        
        if not total_loading:
            Z_train_chunk = torch.stack([torch.from_numpy(Z_train[idx.item(), :, :]).to(DEVICE, dtype=torch.float32) for idx in real_h_idx_gpu])
            
        for E_i in range(E):
            for B_i in range(B):
                current_batch = int(HYPERPARAMETERS['batch_size'][B_i])
                T = int(T_array[E_i, B_i].item())
                T_0 = int(T_0_array[E_i, B_i].item())
                
                w_E_B = torch.zeros((curr_B, M_sum, num_classes), dtype=torch.float32, device=DEVICE)
                w_E_B_sum = torch.zeros((curr_B, M_sum, num_classes), dtype=torch.float32, device=DEVICE)
                count = 0
                
                # --- FIXED: STRICT 4D LOOKUP USING ADVANCED TENSOR PAIR INDEXING ---
                # g_idx_batch and eps_idx_gpu map positionally to pull a (curr_B,) vector
                sigmas = noise_level_array[E_i, B_i, g_idx_batch, eps_idx_gpu] 
                sigmas = sigmas.view(curr_B, 1, 1) # Reshaped to (curr_B, 1, 1) to broadcast with w_E_B
                
                expand_seg_loop = expand_seg.expand(curr_B, current_batch, -1, num_classes)

                for t in range(T):
                    i_batch = torch.randint(0, SAMPLE_SIZE, (curr_B, current_batch), device=DEVICE) 
                    
                    if total_loading:
                        # --- BASELINE ALIGNED FIXED STRIDE SLICING ---
                        # Inverts Z_train_chunk to (H_real, SAMPLE_SIZE, M_sum) to prevent coordinate blending leaks
                        Z_trans = Z_train_chunk.permute(1, 0, 2)
                        xi = Z_trans[real_h_idx_gpu.unsqueeze(1), i_batch] # Shape: (curr_B, current_batch, M_sum)
                    else:
                        xi_list = []
                        for b_i in range(curr_B):
                            samples = i_batch[b_i].cpu().numpy()
                            xi_list.append(Z_train_chunk[b_i, samples, :])
                        xi = torch.stack(xi_list, dim=0)
                        
                    yi_list = []
                    for b_i in range(curr_B):
                        k_val = k_idx_gpu[b_i].item()
                        yi_list.append(Y_train_tensor[k_val, i_batch[b_i], :])
                    yi = torch.stack(yi_list, dim=0).unsqueeze(2) 
                    
                    prod_temp = xi.unsqueeze(-1) * w_E_B.unsqueeze(1) 

                    pred = torch.zeros((curr_B, current_batch, num_projections, num_classes), dtype=torch.float32, device=DEVICE)
                    
                    
                    expand_seg_loop = torch.clamp(expand_seg_loop, 0, num_projections - 1)
                    pred.scatter_add_(2, expand_seg_loop, prod_temp) 
                    
                    pred_expanded = torch.gather(pred, 2, segment_ids.view(1, 1, -1, 1).expand(curr_B, current_batch, -1, num_classes))
                    grad = gradient_general_loss(
                        xi,
                        pred_expanded,
                        yi,
                        offsets=offsets,
                        loss_type=args.loss_type,
                    )
                    
                    # Each class column is a separate M_i-dimensional parameter
                    # vector.  Sum only over the feature coordinates belonging
                    # to a projection block; retain task, sample, and class as
                    # independent axes.
                    #
                    # grad:             (curr_B, batch, M_sum, num_classes)
                    # grad_norms:       (curr_B, batch, num_projections, 1)
                    grad_squared = grad.square()
                    grad_sq_sum_proj = torch.matmul(
                        grad_squared.permute(0, 1, 3, 2),
                        proj_mask.t(),
                    ).permute(0, 1, 3, 2)
                    # A multiclass model is released jointly.  Clip the
                    # Frobenius norm over features and output classes for each
                    # projection candidate, rather than granting every class
                    # its own clipping budget.
                    grad_norms = torch.sqrt(
                        grad_sq_sum_proj.sum(dim=-1, keepdim=True) + 1e-10
                    )
                    scales = torch.clamp(clip_local / grad_norms, max=1.0)

                    # ``scales`` has a singleton class axis because clipping is
                    # joint across all output classes.  Select one scale per
                    # feature block and leave that axis singleton so it
                    # broadcasts across classes.  Expanding the gather index to
                    # ``num_classes`` is invalid when the source axis has size 1.
                    scales_expanded = scales[:, :, segment_ids, :]
                    grad *= scales_expanded
                    
                    grad_mean = torch.mean(grad, dim=1) 
                    noise = torch.randn_like(w_E_B) * sigmas 
                    
                    w_E_B -= eta_local * (grad_mean + noise)

                    if args.loss_type != "MSE":
                        # Project every independently trained feature block onto
                        # its own radius-R ball.  Shapes:
                        #   w_E_B:                 (curr_B, M_sum, num_classes)
                        #   weight_norms:          (curr_B, num_projections,
                        #                          1)
                        #   weight_scales_by_feat: (curr_B, M_sum,
                        #                           num_classes)
                        #
                        # The full multiclass parameter is released jointly,
                        # so the projection norm reduces feature and class
                        # axes together.
                        weight_squared = w_E_B.square()
                        weight_squared_by_block = torch.matmul(
                            weight_squared.permute(0, 2, 1),
                            proj_mask.t(),
                        ).permute(0, 2, 1)
                        weight_norms = torch.sqrt(
                            weight_squared_by_block.sum(
                                dim=-1,
                                keepdim=True,
                            )
                        )
                        weight_scales = torch.clamp(
                            weight_projection_radius
                            / weight_norms.clamp_min(1e-12),
                            max=1.0,
                        )
                        weight_scales_by_feature = weight_scales[
                            :, segment_ids
                        ]
                        w_E_B.mul_(weight_scales_by_feature)
                    
                    if (t + 1) >= T_0:
                        w_E_B_sum += w_E_B
                        count += 1
                        
                destination_tensor = w_E_B_sum / count
                w_results[E_i, B_i, eta_idx_batch.cpu(), g_idx_batch.cpu(), h_idx_batch.cpu(), :, :] = destination_tensor.to('cpu')
                
    # ==========================================================================
    # 6. MASTER FRAMEWORK DIMENSION LAYOUT PERMUTATION
    # ==========================================================================
    # 1. Unravel the flattened H-axis: (E, B, ETA, G, k_th_eff, EPS, sig_len, k, M_sum, num_classes)
    w_results = w_results.view(E, B, ETA, G, *virtual_h_dims, M_sum, num_classes)
    
    # 2. Permute exactly along the 10-dimensional space map index positions:
    # Target Layout Shape: (k, E, B, ETA, G, k_th_eff, EPS, sig_len, M_sum, num_classes)
    w_results = w_results.permute(7, 0, 1, 2, 3, 4, 5, 6, 8, 9)
    
    print(f"Noisy_SGD Primal Model Optimization Complete. Output Tensor Shape: {list(w_results.shape)}")
    #[10, 4, 1, 2, 1, 1, 5, 3, 5265, 1]
    return w_results, "k, E, B, Eta, G, k_th_eff, Eps, sig_len, M_sum, num_classes"

import math
import numpy as np
import torch

def Closed_Form(Z_train_zarr, Y_train, feature_type, meta):
    """
    Air-Tight, Pure-PyTorch Closed Form Ridge Regression Solver.
    Eliminates structural stride layout mismatches by assigning batch values
    directly to coordinate tensors rather than flattening configuration axes.
    """
    # Input Shapes:
    # Z_train_zarr: Zarr array pointer or array-like -> (SAMPLE_SIZE, H_real, M_sum)
    # Y_train: torch.Tensor or array-like -> (k_dim, SAMPLE_SIZE, num_classes)
    # meta['H_flat_dims']: Tuple -> (k_th_eff, Eps_eff, sig_len, k_dim)

    M_array = HYPERPARAMETERS['projection_dimension']  # Shape: (Proj,)
    physical_h_dims = tuple(int(value) for value in meta['H_flat_dims'])
    k_th_eff, Eps_eff, sig_len, k_dim = physical_h_dims
    true_Eps = EPS
    H_real = int(np.prod(meta['H_flat_dims']))          # k_th_eff * Eps_eff * sig_len * k_dim
    
    n2_table_np = np.array(NOISE_LEVELS[feature_type + '2']) # (ESP, k_dim): RFF, Nystrom, or (ESP, k_dim, Proj): RP
    num_classes = Y_train.shape[-1] if Y_train.ndim > 2 else 1
    
    if DATA_TYPE != 'Synthetic':  # Processing pipeline variations for Real Datasets
        k_dim = K_REPEAT
        Y_train = torch.repeat_interleave(Y_train if isinstance(Y_train, torch.Tensor) else torch.tensor(Y_train), K_REPEAT, dim=0)
        Z_train_zarr = ZarrRepeater(Z_train_zarr, H_real)
        n2_table_np = np.repeat(n2_table_np, K_REPEAT, axis=-1) 
    elif not isinstance(Y_train, torch.Tensor):
        Y_train = torch.tensor(Y_train, device='cpu', dtype=torch.float64)  # Shape: (k_dim, SAMPLE_SIZE, num_classes)

    h_dims = (k_th_eff, Eps_eff, sig_len, k_dim)
    virtual_h_dims = (k_th_eff, true_Eps, sig_len, k_dim)
    H_total_virtual = int(np.prod(virtual_h_dims))     # k_th_eff * EPS * sig_len * k_dim
    
    lambdas = torch.tensor(HYPERPARAMETERS['ridge_lambda'], device=DEVICE, dtype=torch.float64)  # Shape: (LAM,)
    LAM = lambdas.shape[0]
    
    # =========================================================================
    # PURE PYTORCH COORDINATE UNROLLING ENGINE
    # =========================================================================
    flat_indices = torch.arange(H_total_virtual, device=DEVICE, dtype=torch.long) # Shape: (H_total_virtual,)
    coords_list = []
    rem = flat_indices
    for dim in reversed(virtual_h_dims):
        coords_list.append(rem % dim)
        rem = torch.div(rem, dim, rounding_mode='floor')
    coords_list.reverse()
    
    # Extract coordinated axes matching your loop configurations perfectly
    idx_k_th_all = coords_list[0]  # Shape: (H_total_virtual,)
    idx_esp_all  = coords_list[1]  # Shape: (H_total_virtual,)
    idx_sig_all  = coords_list[2]  # Shape: (H_total_virtual,)
    idx_k_all    = coords_list[3]  # Shape: (H_total_virtual,)
    # =========================================================================
    
    M_sum = int(np.sum(M_array))
    m_offsets = meta['offsets']

    # CRITICAL STRUCTURAL FIX: Pre-allocate with true hyperparameter layouts 
    # instead of a flat H_total_virtual block to prevent stride distortion.
    w_results = torch.zeros((num_classes, LAM, k_th_eff, true_Eps, sig_len, k_dim, M_sum), device='cpu', dtype=torch.float64)
    
    # Memory Budget Diagnostics Engine
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize(device=DEVICE)
        free_mem, _ = torch.cuda.mem_get_info(device=DEVICE)
    else:
        free_mem = 4 * 1024 * 1024 * 1024

    r = 0.25
    total_loading = (free_mem * r) > (H_real * SAMPLE_SIZE * M_sum * 8)
    if total_loading and not hasattr(Z_train_zarr, 'is_torch_paged'):
        print("Pre-loading features dataset cleanly into VRAM...")
        Z_train_chunk = torch.from_numpy(np.array(Z_train_zarr[...])).to(DEVICE, dtype=torch.float64)  # Shape: (SAMPLE_SIZE, H_real, M_sum)
    else:
        Z_train_chunk = None

    for M_i, M in enumerate(M_array):
        M = int(M)
        I = torch.eye(M, device=DEVICE, dtype=torch.float64)  # Shape: (M, M)
        item_size = 8
        
        # Calculate optimal configuration streaming windows dynamically
        r_batch = 0.01
        B_H = min(H_total_virtual, 64) 
        M_A = (B_H * LAM * (M**2) * item_size + M * B_H * LAM * item_size) * 8
        while M_A > (free_mem * r_batch) and B_H > 1:
            B_H = B_H // 2
            M_A = (B_H * LAM * (M**2) * item_size + M * B_H * LAM * item_size) * 8
            
        B_n = int((free_mem - M_A) * 0.000001 // (B_H * (M + 1) * item_size))
        if B_n < 0:
            B_n = SAMPLE_SIZE
        else:
            B_n = max(1, (B_n // 4) * 4)
        
        B_n = min(B_n, SAMPLE_SIZE)
        print(f"Proj Matrix Dim [{M}] -> Batch Configurations Task: {B_H}, Sample Slice Chunk: {B_n}")

        for h_start in range(0, H_total_virtual, B_H):
            h_end = min(h_start + B_H, H_total_virtual)
            current_BH = h_end - h_start
            
            # Sub-task covariance accumulators
            A_M = torch.zeros((current_BH, M, M), device=DEVICE, dtype=torch.float64)               # Shape: (current_BH, M, M)
            u_M = torch.zeros((current_BH, M, num_classes), device=DEVICE, dtype=torch.float64)     # Shape: (current_BH, M, num_classes)
            
            # Map batch indices natively onto source coordinates
            b_k_th = idx_k_th_all[h_start:h_end]
            b_eps  = idx_esp_all[h_start:h_end]
            b_sig  = idx_sig_all[h_start:h_end]
            b_k    = idx_k_all[h_start:h_end]
            
            # Remap logical configurations to the physical Zarr storage
            # order, including the historical RFF/RP (replicate, bandwidth)
            # layout.
            zarr_indices_gpu = physical_h_indices(
                flat_indices[h_start:h_end],
                virtual_h_dims,
                physical_h_dims,
                feature_type,
            )
            
            if total_loading and Z_train_chunk is not None:
                max_valid_h_index = Z_train_chunk.shape[1]
                zarr_indices_gpu = zarr_indices_gpu % max_valid_h_index  # Shape: (current_BH,)
            
            # Extract ground-truth verification labels mapped directly to current task splits
            y_train_batch = Y_train[b_k.cpu(), :, :].to(DEVICE, dtype=torch.float64)  # Shape: (current_BH, SAMPLE_SIZE, num_classes)

            for n_start in range(0, SAMPLE_SIZE, B_n):
                n_end = min(n_start + B_n, SAMPLE_SIZE)
                curr_Bn = n_end - n_start
                
                if total_loading and Z_train_chunk is not None:
                    z_block = Z_train_chunk[n_start:n_end, zarr_indices_gpu, m_offsets[M_i]:m_offsets[M_i+1]] # (B_n, B_H, M)
                    z_block = z_block.permute(1, 2, 0).contiguous() # (B_H, M, B_n)
                else:
                    zarr_indices_np = zarr_indices_gpu.cpu().numpy()
                    unique_z_idx, inverse_map_np = np.unique(zarr_indices_np, return_inverse=True)
                    inverse_map = torch.tensor(inverse_map_np, dtype=torch.long, device=DEVICE)
                    
                    z_raw_np = np.array(Z_train_zarr[n_start:n_end, unique_z_idx, :]) 
                    z_raw = torch.from_numpy(z_raw_np).to(DEVICE, dtype=torch.float64)
                    
                    z_raw = z_raw[:, :, m_offsets[M_i]:m_offsets[M_i+1]]
                    z_block = z_raw[:, inverse_map, :]# (B_n, B_H, M)
                    z_block = z_block.permute(1, 2, 0).contiguous()# (B_H, M, B_n)
                
                y_block = y_train_batch[:, n_start:n_end, :]          # Shape: (current_BH, curr_Bn, num_classes)

                A_M += torch.bmm(z_block, z_block.transpose(1, 2))    
                u_M += torch.bmm(z_block, y_block)                    
                
            A_M /= SAMPLE_SIZE
            u_M /= SAMPLE_SIZE

            # Privacy Noise Matrix Generation Blocks
            noise_mat = torch.randn((M, M), device=DEVICE, dtype=torch.float64)
            noise_mat = (noise_mat + noise_mat.T) / 2
            
            n1_table = torch.tensor(NOISE_LEVELS[feature_type + '1'], device=DEVICE, dtype=torch.float64).squeeze() # (ESP, 1): Nystrom, RFF, (ESP, Proj): RP
            if n1_table.ndim == 2: 
                n1_table = n1_table[:, M_i] # (ESP)
            
            batch_sigmas1 = n1_table[b_eps].view(current_BH, 1, 1)  
            A_noisy = A_M + (noise_mat.unsqueeze(0) * batch_sigmas1) 

            noise_vec = torch.randn((M, num_classes), device=DEVICE, dtype=torch.float64)
            n2_table = torch.tensor(n2_table_np, device=DEVICE, dtype=torch.float64)
            if n2_table.ndim == 3: 
                n2_table = n2_table[..., M_i] # (ESP, k_dim)
            
            if DATA_TYPE == 'Synthetic':
                batch_sigmas2 = n2_table[b_eps, b_k].view(current_BH, 1, 1)  
            else:
                batch_sigmas2 = n2_table[b_eps, 0].view(current_BH, 1, 1)
            u_noisy = u_M + (noise_vec.unsqueeze(0) * batch_sigmas2)     
            
            # Construct final regularized system arrays
            A_final = A_noisy.unsqueeze(0) + (lambdas.view(LAM, 1, 1, 1) * I.view(1, 1, M, M))  # Shape: (LAM, current_BH, M, M)
            u_final = u_noisy.unsqueeze(0).expand(LAM, current_BH, M, num_classes)              # Shape: (LAM, current_BH, M, num_classes)
            

            if M >= 3000 and current_BH <= 4:
                w_batch = torch.zeros((num_classes, LAM, current_BH, M), device=DEVICE, dtype=torch.float64)
                for l_idx in range(LAM):
                    for b_idx in range(current_BH):
                        A_2d = A_final[l_idx, b_idx, :, :]  
                        u_2d = u_final[l_idx, b_idx, :, :]  
                        w_2d = torch.linalg.solve(A_2d, u_2d)
                        w_batch[:, l_idx, b_idx, :] = w_2d.T
            else:
                A_final_expanded = A_final.unsqueeze(0).expand(num_classes, LAM, current_BH, M, M)  
                
                u_final_expanded = u_final.permute(3, 0, 1, 2).contiguous()   
                                     
                w_batch = torch.linalg.solve(A_final_expanded, u_final_expanded.unsqueeze(-1)).squeeze(-1)  # Shape: (num_classes, LAM, current_BH, M)
            
            # --- FIXED STRUCTURAL ASSIGNMENT ---
            # Save batch results directly into target coordinates to guarantee alignment stability
            w_batch_cpu = w_batch.to('cpu')
            for b_idx in range(current_BH):
                w_results[
                    :, 
                    :, 
                    b_k_th[b_idx].item(), 
                    b_eps[b_idx].item(), 
                    b_sig[b_idx].item(), 
                    b_k[b_idx].item(), 
                    m_offsets[M_i]:m_offsets[M_i+1]
                ] = w_batch_cpu[:, :, b_idx, :]

        # =========================================================================
        # DEEP INTEGRITY CHECKER: INNER CROSS-VALIDATION ERROR SANITY TEST
        # =========================================================================
        print(f"\n--- Integrity Matrix Check [Projection Space Dimension M: {M}] ---")
        with torch.no_grad():
            # Extract sample from current projection chunk (lambda=0, k_th=0, eps=0, sig=0, k=0)
            w_sample = w_results[:, 0, 0, 0, 0, 0, m_offsets[M_i]:m_offsets[M_i+1]].to(DEVICE) # Shape: (num_classes, M)
            
            # Remap indices identically to verification script parameters
            zarr_idx_check = 0 * (Eps_eff * sig_len * k_dim) + (0 % Eps_eff) * (sig_len * k_dim) + 0 * k_dim + 0
            
            if total_loading and Z_train_chunk is not None:
                z_train_sample = Z_train_chunk[:SAMPLE_SIZE, zarr_idx_check, m_offsets[M_i]:m_offsets[M_i+1]]
            else:
                z_train_sample = torch.from_numpy(np.array(Z_train_zarr[:SAMPLE_SIZE, zarr_idx_check, m_offsets[M_i]:m_offsets[M_i+1]])).to(DEVICE, dtype=torch.float64)
                
            y_train_sample = Y_train[0, :, :].to(DEVICE, dtype=torch.float64) # Shape: (SAMPLE_SIZE, num_classes)
            
            pred_train = torch.matmul(z_train_sample, w_sample.T)
            
            if not IS_CLASSIFICATION:
                train_mse = torch.mean((pred_train - y_train_sample) ** 2).item()
                print(f"-> Verification Output Matrix Stride Test | Dimension [{M}] Train MSE: {train_mse:.4e}")
            else:
                train_acc = (torch.argmax(pred_train, dim=-1) == torch.argmax(y_train_sample, dim=-1)).float().mean().item()
                print(f"-> Verification Output Matrix Stride Test | Dimension [{M}] Train Accuracy: {train_acc * 100:.2f}%")
        # =========================================================================

    # Permute layout directly to match target testing format boundaries
    # Layout matches: (k_dim, LAM, k_th_eff, true_Eps, sig_len, M_sum, num_classes)
    print(w_results.permute(5, 1, 2, 3, 4, 6, 0).shape)
    print('k, lam, k_th_eff, Eps, sig_len, M_sum, num_classes')
    return w_results.permute(5, 1, 2, 3, 4, 6, 0).contiguous(), 'k, lam, k_th_eff, Eps, sig_len, M_sum, num_classes'

def lipchitz_smoothness(loss_type):
    """Scalar prediction-space constants used by objective perturbation.

    Huber(delta=1), unit-width smoothed hinge, and log-cosh all have
    |d loss / d prediction| <= 1 and 1-Lipschitz gradients.  Half-squared
    error is 1-smooth but is not globally Lipschitz, so it cannot be used by
    this unconstrained objective-perturbation implementation.
    """
    if loss_type in {'Huber', 'Smoothed_Hinge', 'LogCosh'}:
        return 1.0, 1.0
    if loss_type == 'MSE':
        return None, 1.0
    raise ValueError(f"Unsupported loss type: {loss_type}")

loss_lipschitz, loss_smoothness = lipchitz_smoothness(args.loss_type)

def ObjPert(Z_train, Y_train, feature_type, meta):
    """
    Completed and Fixed Objective Perturbation Optimizer Suite via Vectorized L-BFGS.
    """
    # Input Shapes:
    # Z_train_zarr: Zarr array pointer or array-like -> (n_total, H_real, M_sum)
    # Y_train: torch.Tensor or array-like -> (k_dim, SAMPLE_SIZE, num_classes)
    # meta['H_flat_dims']: Tuple -> (k_th_eff, Eps_eff, sig_len, k_dim)
    # H_real = int(np.prod(meta['H_flat_dims']))
    # Eps_eff = 1 (when feature_type =='RFF' or 'RP'), Eps_eff = EPS (when feature_type =='Nystrom')
    # k_th_eff = 1 (when feature_type =='RFF' or 'RP'), k_th_eff = 4 (when feature_type =='Nystrom')
    # The output learned parameter w should have this shape (k, lam, k_th_eff, Eps, sig_len, M_sum, num_classes)

    if args.loss_type == 'MSE':
        raise ValueError(
            "ObjPert does not support unconstrained MSE because squared loss "
            "is not globally Lipschitz. Use Huber or LogCosh for regression, "
            "or add and analyze an explicit bounded parameter/prediction domain."
        )

    # 0. Global Parameter Inferences (Extracted from project configuration scope)
    M_array = HYPERPARAMETERS['projection_dimension']
    physical_h_dims = tuple(int(value) for value in meta['H_flat_dims'])
    k_th_eff, Eps_eff, sig_len, k_dim = physical_h_dims
    true_Eps = EPS
    H_real = int(np.prod(meta['H_flat_dims']))
    num_classes = Y_train.shape[-1]
    objective_rng = np.random.default_rng(args.learning_random_seed)
    
    # Standardize data interfaces
    if DATA_TYPE != 'Synthetic':
        k_dim = K_REPEAT
        Y_train = torch.repeat_interleave(Y_train, K_REPEAT, dim=0)
        # Fix missing Z_train assignment reference mapping
        Z_train = ZarrRepeater(Z_train, H_real)
        
    h_dims = (k_th_eff, Eps_eff, sig_len, k_dim)
    virtual_h_dims = (k_th_eff, true_Eps, sig_len, k_dim)
    H_total_virtual = int(np.prod(virtual_h_dims))
    
    # The scalar losses have Lipschitz coefficient 1.  When all output-class
    # parameters are released jointly, the Euclidean norm of the concatenated
    # per-example gradient can grow by sqrt(num_classes).
    joint_output_lipschitz = loss_lipschitz * np.sqrt(num_classes)
    ntable = joint_output_lipschitz * NOISE_LEVELS[feature_type] # (Epsilon, Projection_dim) for RP, (Epsilon) for Nystrom
    ntable = ntable[:, None] if ntable.ndim == 1 else ntable # (Epsilon, 1 or Projection_dim)

    stable = None
    with np.load(os.path.join(PATH_PARAM, 'sensitivity.npz')) as data:
        stable = data[feature_type] 
    stable = stable * np.ones((1, 1)) if stable.ndim == 0 else stable[None, :] # (1, 1 or Projection_dim)

    # Fix the np.max structural type error -> use np.maximum elementwise comparison
    lambdas = np.array(HYPERPARAMETERS['ridge_lambda']) # (LAM,)
    lambda_0s = np.maximum(
        lambdas[:, None, None], 
        (loss_smoothness / SAMPLE_SIZE) * (stable[None, ...] ** 2) * (np.exp(EPSILON_ARRAY_FOR_LEARNING / 4)[None, :, None] - 1) ** (-1)
    ) # (LAM, EPS, 1 or Projection_dim)
    
    all_indices = np.arange(H_total_virtual)
    coords = np.unravel_index(all_indices, virtual_h_dims)
    idx_esp_all = coords[1]
    item_size = 4 # float32
    
    M_sum = int(np.sum(M_array))
    w_results = np.zeros((num_classes, LAM, H_total_virtual, M_sum))
    m_offsets = meta['offsets']
    
    for M_i, M in enumerate(M_array):
        M = int(M)
        r = 0.01
        
        # Safe CUDA device context check
        torch.cuda.synchronize()
        free = torch.cuda.mem_get_info()[0]
            
        B_H = H_total_virtual
        M_A = B_H * LAM * (M**2) * item_size + M * B_H * LAM * item_size
        while M_A > (free * r) and B_H > 1:
            B_H = B_H // 2
            M_A = B_H * LAM * (M**2) * item_size + M * B_H * LAM * item_size
            
        B_n = int((free * r - M_A) * r // (B_H * (M + 1) * item_size))
        if B_n < 0:
            B_n = SAMPLE_SIZE
        else:
            B_n = max(1, (B_n // 4) * 4)
        B_n = min(B_n, SAMPLE_SIZE)
        M_B = B_H * (M + 1) * item_size * B_n
        
        print(f"{M}: Batch Task: {B_H}, batch sample: {B_n}, memory :{M_A/1024**2:.0f}/{free/1024**2:.0f}, {M_B/1024**2:.0f}/{(free - M_A)/1024**2:.0f}")
        
        for h_start in range(0, H_total_virtual, B_H):
            h_end = min(h_start + B_H, H_total_virtual)
            current_BH = h_end - h_start
            if lambda_0s.shape[-1] != 1:
                lambda_0s_current = lambda_0s[:, idx_esp_all[h_start:h_end], M_i] # (LAM, B_H)
                ntable_current = ntable[idx_esp_all[h_start:h_end], M_i] # (B_H,)
            else:
                lambda_0s_current = lambda_0s[:, idx_esp_all[h_start:h_end], 0] # (LAM, B_H)
                ntable_current = ntable[idx_esp_all[h_start:h_end], 0] # (B_H,)

            noise_vector = objective_rng.standard_normal((num_classes, LAM, current_BH, M))
            noise_vector = noise_vector * ntable_current[None, None, :, None] 
            
            batch_indices = np.arange(h_start, h_end)
            c = np.unravel_index(batch_indices, virtual_h_dims)
            
            zarr_indices = physical_h_indices(
                torch.as_tensor(batch_indices, dtype=torch.long),
                virtual_h_dims,
                physical_h_dims,
                feature_type,
            ).cpu().numpy()
            batch_k_indices = c[3]
            
            full_z = []
            full_y = []

            # Stream chunks sequentially out of Zarr file system
            for n_start in range(0, SAMPLE_SIZE, B_n):
                n_end = min(n_start + B_n, SAMPLE_SIZE)
                
                unique_z_idx, inverse_map = np.unique(zarr_indices, return_inverse=True)
                z_raw = np.array(Z_train[n_start:n_end, unique_z_idx, m_offsets[M_i]:m_offsets[M_i+1]])
                z_block = z_raw[:, inverse_map, :] 
                z_block = z_block.transpose(1, 2, 0) 
                
                y_block = Y_train[batch_k_indices, n_start:n_end, :].cpu().detach().numpy()
                
                full_z.append(z_block)
                full_y.append(y_block)

            # Concatenate all sample chunks back into unified arrays
            Z_gpu = torch.from_numpy(np.concatenate(full_z, axis=-1)).cuda().to(torch.float32)
            Y_gpu = torch.from_numpy(np.concatenate(full_y, axis=1)).cuda().to(torch.float32)
            
            lambda_0s_gpu = torch.from_numpy(lambda_0s_current).cuda().to(torch.float32) 
            noise_gpu = torch.from_numpy(noise_vector).cuda().to(torch.float32) 
            N_samples = Z_gpu.shape[-1]

            # -----------------------------------------------------------------
            # PYTORCH VECTORIZED L-BFGS ITERATION
            # -----------------------------------------------------------------
            for lam_idx in range(LAM):
                l2_reg = lambda_0s_gpu[lam_idx, :, None] 
                
                w_tensor = torch.zeros((num_classes, current_BH, M), 
                                       dtype=torch.float32, 
                                       device="cuda", 
                                       requires_grad=True)
                
                current_noise = noise_gpu[:, lam_idx, :, :]

                optimizer = torch.optim.LBFGS(
                    [w_tensor],
                    lr=1.0,
                    max_iter=100, 
                    tolerance_grad=1e-9,
                    tolerance_change=1e-9,
                    line_search_fn="strong_wolfe" 
                )

                def closure():
                    optimizer.zero_grad()
                    
                    w_perm = w_tensor.permute(1, 0, 2) 
                    z_perm = Z_gpu.permute(0, 2, 1)    
                    
                    margins = torch.bmm(z_perm, w_perm.permute(0, 2, 1)) 
                    margins = margins.permute(2, 0, 1) 
                    y_perm = Y_gpu.permute(2, 0, 1) 
                    
                    # Average over samples only.  Summing the independent
                    # task and output-class dimensions gives a scalar objective
                    # without changing each task's relative regularization.
                    mean_empirical_loss = (
                        elementwise_loss(
                            margins,
                            y_perm,
                            loss_type=args.loss_type,
                        ).sum()
                        / N_samples
                    )
                    
                    # Structural regularization and perturbation
                    loss_reg = 0.5 * torch.sum(l2_reg[None, :, :] * (w_tensor ** 2))
                    # NOISE_LEVELS already contains the 1 / SAMPLE_SIZE
                    # factor for the coefficient of the linear perturbation
                    # in the average objective. Dividing here again would
                    # shrink the ObjPert noise by an erroneous second 1 / n.
                    loss_pert = torch.sum(current_noise * w_tensor)
                    
                    total_loss = mean_empirical_loss + loss_reg + loss_pert
                    total_loss.backward()
                    return total_loss

                optimizer.step(closure)
                
                # Assign outputs back safely to your CPU container array
                w_final_cpu = w_tensor.detach().cpu().numpy()
                w_results[:, lam_idx, h_start:h_end, m_offsets[M_i]:m_offsets[M_i+1]] = w_final_cpu

    print("Objective Perturbation execution complete. Optimization matrices finalized.")
    # 1. Unravel the H_total_virtual axis into its constituent dimensions:
    # (num_classes, LAM, H_total_virtual, M_sum) -> (num_classes, LAM, k_th_eff, true_Eps, sig_len, k_dim, M_sum)
    w_final = w_results.reshape(num_classes, LAM, k_th_eff, true_Eps, sig_len, k_dim, M_sum)
    
    # 2. Permute to the target layout: 
    # Target: (k_dim, LAM, k_th_eff, true_Eps, sig_len, M_sum, num_classes)
    # Current indices: (0:num_classes, 1:LAM, 2:k_th_eff, 3:true_Eps, 4:sig_len, 5:k_dim, 6:M_sum)
    # Target indices:  (5, 1, 2, 3, 4, 6, 0)
    w_final = w_final.transpose(5, 1, 2, 3, 4, 6, 0)
    print(w_final.shape) # shape: k, lam, k_th_eff, Eps, sig_len, M_sum, num_classes
    w_final = torch.from_numpy(w_final)
    return w_final, 'k, lam, k_th_eff, Eps, sig_len, M_sum, num_classes'


def direct_kernel_rmm_solver_system(Z_zarr, Y_train, meta=None, kernel_type='rbf'):
    """
    Solves Kernel Ridge Regression systems in a memory-bounded, batched manner.
    
    Z_zarr (pointer): Disk-backed array of shape (n_total, H_real, M_sum)
    Y_train (torch tensor): Shape (k, n_train, num_classes)
    """
    # 1. Parse and extract metadata geometry
    h_dims = meta['H_flat_dims']  # (k_th_eff, Eps_eff, sig_len, k)
    k_th_eff, Eps_eff, sig_len, k_total = h_dims
    H_real = np.prod(h_dims)
    
    num_classes = Y_train.shape[-1]
    m_offsets = meta['offsets']
    M_sum = m_offsets[-1]
    
    # Global hyperparameter config assumed to be globally available or in meta
    lambda_array = torch.tensor(HYPERPARAMETERS['ridge_lambda'], dtype=torch.float32, device=Y_train.device)
    LAM = lambda_array.shape[0]
    
    n_train = Y_train.shape[1]
    device = Y_train.device
    
    # Initialize the master weight tensor
    w = torch.zeros((k_total, LAM, k_th_eff, Eps_eff, sig_len, M_sum, num_classes), 
                    dtype=torch.float32, device=device)
    
    # Memory Tuning Parameters - Adjust based on your GPU VRAM
    BATCH_N = min(1024, SAMPLE_SIZE)

    # 2. Iterate through M chunks to minimize active feature dimension sizing
    for m_idx in range(len(m_offsets) - 1):
       
        m_start = m_offsets[m_idx]
        m_end = m_offsets[m_idx + 1]
        M_dim = m_end - m_start
        print(f"{M_dim}")
        
        # 3. Outer loop over k-fold index to isolate target vectors
        for k_i in range(k_total):
            
            # Setup localized tensor structure for X^T * X and X^T * Y
            # Shape layout: (k_th_eff, Eps_eff, sig_len, M_dim, M_dim)
            XTX = torch.zeros((k_th_eff, Eps_eff, sig_len, M_dim, M_dim), dtype=torch.float32, device=device)
            # Shape layout: (k_th_eff, Eps_eff, sig_len, M_dim, num_classes)
            XTY = torch.zeros((k_th_eff, Eps_eff, sig_len, M_dim, num_classes), dtype=torch.float32, device=device)
            
            # Target output vector for current k configuration
            Y_curr = Y_train[k_i].to(dtype=torch.float32) # (n_train, num_classes)
            
            # 4. Stream training samples in chunks to prevent OOM
            for n_start in range(0, n_train, BATCH_N):
                n_end = min(n_start + BATCH_N, n_train)
                
                # Fetch features from disk storage
                # Z_chunk shape: (batch_n, H_real, M_dim)
                Z_chunk = torch.tensor(Z_zarr[n_start:n_end, :, m_start:m_end], dtype=torch.float32, device=device)
                
                # Reshape from flat H_real into structural dimensions
                # Target layout: (batch_n, k_th_eff, Eps_eff, sig_len, k_total, M_dim)
                Z_structured = Z_chunk.view(Z_chunk.shape[0], k_th_eff, Eps_eff, sig_len, k_total, M_dim)
                
                # Isolate target cross-section corresponding to active k parameter
                # Resulting shape: (batch_n, k_th_eff, Eps_eff, sig_len, M_dim)
                X_batch = Z_structured[:, :, :, :, k_i, :]
                
                # Permute batch axis inward to treat hyperparams as a unified batch prefix
                # Resulting shape: (k_th_eff, Eps_eff, sig_len, batch_n, M_dim)
                X_batch = X_batch.permute(1, 2, 3, 0, 4)
                
                # Accumulate X^T * X matrix via batch matrix multiplication
                XTX += torch.matmul(X_batch.transpose(-1, -2), X_batch)
                
                # Accumulate X^T * Y vector 
                # Y_curr block: (batch_n, num_classes) -> aligned for bmm
                XTY += torch.matmul(X_batch.transpose(-1, -2), Y_curr[n_start:n_end])
                
                # Explicit cleanup to ensure VRAM recovery
                del Z_chunk, Z_structured, X_batch
                if n_start % (BATCH_N * 4) == 0:
                    gc.collect()
                    torch.cuda.empty_cache()
            
            # 5. Broadcast solution vector across all Lambda regularizers simultaneously
            # Reshape inputs into structural 1D Hyperparameter Batch rows
            # Flatten to: (B_H, M_dim, M_dim) where B_H = k_th_eff * Eps_eff * sig_len
            B_H = k_th_eff * Eps_eff * sig_len
            XTX_flat = XTX.view(B_H, M_dim, M_dim)
            XTY_flat = XTY.view(B_H, M_dim, num_classes)
            
            # Set up diagonal identity configurations
            identity = torch.eye(M_dim, device=device).unsqueeze(0) # (1, M_dim, M_dim)
            
            for l_idx in range(LAM):
                lam = lambda_array[l_idx]
                
                # Apply Ridge regularizer modification: (X^T * X + \lambda * I)
                A_sys = XTX_flat + (lam * identity)
                
                # Direct analytical system solve: A_sys * W = XTY_flat
                # Returns weight matrix shape: (B_H, M_dim, num_classes)
                w_sol = torch.linalg.solve(A_sys, XTY_flat)
                
                # Reshape flat solution back to explicit dimensional architecture
                w_sol = w_sol.view(k_th_eff, Eps_eff, sig_len, M_dim, num_classes)
                
                # Map back to global destination tensor
                w[k_i, l_idx, :, :, :, m_start:m_end, :] = w_sol
                
            # Cleanup step per structural k fold loop
            del XTX, XTY, XTX_flat, XTY_flat
            torch.cuda.empty_cache()

    return w, 'k, LAM, k_th_eff, Eps_eff, sig_len, M_sum, num_classes'



def learning_algorithm(Z_train, Y_train, algo_type, feature_type, meta):
    if algo_type == 'Baseline':
        return baseline_learning(Z_train, Y_train, feature_type, meta)
    elif algo_type == 'Noisy_SGD':
        feature_type = 'RFF'
        return Noisy_SGD(Z_train, Y_train, feature_type, meta)
    elif algo_type == 'Closed_Form':
        return Closed_Form(Z_train, Y_train, feature_type, meta)
    elif algo_type == 'ObjPert':
        return ObjPert(Z_train, Y_train, feature_type, meta)
    else:
        return direct_kernel_rmm_solver_system(Z_train, Y_train, meta, kernel_type='rbf')
# Robust label extraction: force yi_base to shape [curr_chunk, num_classes]

"""def testing(w, Z_test, Y_test, meta):
    import math
    import torch
    import torch.nn.functional as F
    import numpy as np

    # 1. Setup & Pre-processing
    w = w.to(DEVICE, dtype=torch.float64)
    num_classes = w.shape[-1]
    k_dim = w.shape[0]
    
    h_dims_raw = meta['H_flat_dims']
    h_dims = h_dims_raw[0] if isinstance(h_dims_raw, (list, tuple, np.ndarray)) else h_dims_raw
    
    m_offsets = meta['offsets']
    
    if Y_test.ndim <= 2:
        raise ValueError("Y_test must be 3D")
        
    n_test = Y_test.shape[1]
    proj_dim = len(m_offsets) - 1
    global_eps_dim = EPS

    # 2. Dynamic Memory Manager for Chunked Inference
    if "cuda" in str(DEVICE):
        safe_alloc_mem = torch.cuda.get_device_properties(DEVICE).total_memory * 0.5
    else:
        safe_alloc_mem = 2 * 1024**3
        
    bytes_per_sample = np.prod(np.shape(w))
    CHUNK_SIZE = max(2, min(n_test, math.floor(safe_alloc_mem / (bytes_per_sample * 100))))

    # 3. Allocation for final error matrix
    alg_dims_total = w.shape[1:-5]
    if logical_epsilon_dim != global_eps_dim:
        raise ValueError(
            f"Weight epsilon dimension {logical_epsilon_dim} does not match "
            f"the experiment epsilon dimension {global_eps_dim}."
        )
    if int(np.prod(physical_h_dims)) != Z_test.shape[1]:
        raise ValueError(
            f"Feature metadata {physical_h_dims} does not match Zarr H axis "
            f"of length {Z_test.shape[1]}."
        )

    logical_flat_indices = torch.arange(
        int(np.prod(logical_h_dims)),
        dtype=torch.long,
        device=DEVICE,
    )
    logical_to_physical = physical_h_indices(
        logical_flat_indices,
        logical_h_dims,
        physical_h_dims,
        feature_type,
    ).view(logical_h_dims).permute(3, 0, 1, 2).contiguous()

    error_matrix = torch.zeros(
        (n_test, k_dim, *alg_dims_total, h_dims, len(KERNEL_BANDWIDTH_ARRAY), proj_dim, global_eps_dim), 
        device=DEVICE
    )

    with torch.no_grad():
        for start_n in range(0, n_test, CHUNK_SIZE):
            end_n = min(start_n + CHUNK_SIZE, n_test)
            current_chunk = end_n - start_n
            max_feature_needed = max(m_offsets)
            
            x_test_raw = torch.tensor(
                Z_test[SAMPLE_SIZE + start_n : SAMPLE_SIZE + end_n, :max_feature_needed], 
                device=DEVICE, 
                dtype=torch.float64
            )

            for p_idx in range(proj_dim):
                m_start = m_offsets[p_idx]
                m_end = m_offsets[p_idx+1]
                
                # w_slice layout: [k_dim, ..., M, num_classes]
                w_slice = w[..., m_start:m_end, :]
                x_test_f = x_test_raw[:, :, m_start:m_end] # [B_n, H_real, M]

                # --- 🔮 ELLIPSIS EINSUM SOLUTION 🔮 ---
                pred = torch.einsum('bhm,...mc->bh...c', x_test_f, w_slice)
                pred = torch.sum(pred, dim=-1) 
                
                if pred.shape[1] == 1:
                    pred = pred.squeeze(1)
                else:
                    pred = pred.mean(dim=1) 

                # Align ground truth labels (yi)
                yi = Y_test[:, start_n:end_n, :].to(DEVICE)
                yi = yi.permute(1, 0, 2) 
                yi = torch.sum(yi, dim=-1) 
                
                for _ in range(pred.dim() - yi.dim()):
                    yi = yi.unsqueeze(-1)

                # 4. Error Mapping Logic
                if not IS_CLASSIFICATION:
                    err = (pred - yi) ** 2 
                else:
                    err = (torch.argmax(pred, dim=-1) != torch.argmax(yi, dim=-1)).float()

                # --- HYPERPARAMETER AXES LAYOUT ALIGNMENT ---
                target_slice_shape = list(error_matrix[start_n:end_n, ..., p_idx, :].shape)
                
                if err.shape[-1] != target_slice_shape[-1] and err.shape[-2] == target_slice_shape[-1]:
                    err = err.transpose(-1, -2)

                if list(err.shape) != target_slice_shape:
                    if err.ndim == len(target_slice_shape):
                        err = err.expand(*target_slice_shape[:-1], -1)
                    else:
                        err = err.reshape(target_slice_shape)

                # Store directly inside our global allocation layout
                error_matrix[start_n:end_n, ..., p_idx, :] = err

    # 5. Final Aggregation
    test_error = error_matrix[:TEST_SIZE].mean(dim=0).cpu().numpy()
    val_error = error_matrix[TEST_SIZE:].mean(dim=0).cpu().numpy() if n_test > TEST_SIZE else None
    
    print("Aggregated test matrix shape:", test_error.shape)
    return val_error, test_error"""



def testing(w, Z_test, Y_test, meta, feature_type):
    import math
    import torch
    import torch.nn.functional as F
    import numpy as np

    # 1. Setup & Pre-processing
    w = w.to(DEVICE, dtype=torch.float64) # 'k_dim, LAM, k_th_eff, Eps_eff, sig_len, M_sum, num_classes'
    if w.shape[-4] == 1:
        reps = [1] * w.ndim
        reps[-4] = EPS
        w = w.repeat(*reps)
    num_classes = w.shape[-1]
    k_dim = w.shape[0]
    
    physical_h_dims = tuple(int(value) for value in meta['H_flat_dims'])
    logical_k_th_dim = int(w.shape[-5])
    logical_epsilon_dim = int(w.shape[-4])
    logical_bandwidth_dim = int(w.shape[-3])
    logical_h_dims = (
        logical_k_th_dim,
        logical_epsilon_dim,
        logical_bandwidth_dim,
        k_dim,
    )

    if logical_epsilon_dim != EPS:
        raise ValueError(
            f"Weight epsilon dimension {logical_epsilon_dim} does not match "
            f"the experiment epsilon dimension {EPS}."
        )
    if int(np.prod(physical_h_dims)) != Z_test.shape[1]:
        raise ValueError(
            f"Feature metadata {physical_h_dims} does not match Zarr H axis "
            f"of length {Z_test.shape[1]}."
        )

    logical_flat_indices = torch.arange(
        int(np.prod(logical_h_dims)),
        dtype=torch.long,
        device=DEVICE,
    )
    logical_to_physical = physical_h_indices(
        logical_flat_indices,
        logical_h_dims,
        physical_h_dims,
        feature_type,
    ).view(logical_h_dims).permute(3, 0, 1, 2).contiguous()

    m_offsets = meta['offsets']
    
    if Y_test.ndim <= 2:
        raise ValueError("Y_test must be 3D")
        
    n_test = Y_test.shape[1]
    proj_dim = len(m_offsets) - 1
    global_eps_dim = EPS

    # 2. Dynamic Memory Manager for Chunked Inference
    if "cuda" in str(DEVICE):
        safe_alloc_mem = torch.cuda.get_device_properties(DEVICE).total_memory * 0.5
    else:
        safe_alloc_mem = 2 * 1024**3
        
    bytes_per_sample = np.prod(np.shape(w))
    CHUNK_SIZE = max(2, min(n_test, math.floor(safe_alloc_mem / (bytes_per_sample * 100))))

    # 3. Allocation for final error matrix
    alg_dims_total = w.shape[1:-5]
    error_matrix = torch.zeros(
        (
            n_test,
            k_dim,
            *alg_dims_total,
            logical_k_th_dim,
            logical_bandwidth_dim,
            proj_dim,
            global_eps_dim,
        ),
        device=DEVICE
    )

    with torch.no_grad():
        for start_n in range(0, n_test, CHUNK_SIZE):
            end_n = min(start_n + CHUNK_SIZE, n_test)
            current_chunk = end_n - start_n
            max_feature_needed = max(m_offsets)
            
            x_test_raw = torch.tensor(
                Z_test[SAMPLE_SIZE + start_n : SAMPLE_SIZE + end_n, :max_feature_needed], 
                device=DEVICE, 
                dtype=torch.float64
            )

            for p_idx in range(proj_dim):
                m_start = m_offsets[p_idx]
                m_end = m_offsets[p_idx+1]
                
                # w_slice layout:
                # [k, *algorithm_grid, k_th, epsilon, bandwidth, M, class]
                w_slice = w[..., m_start:m_end, :]
                x_test_f = x_test_raw[:, :, m_start:m_end] # [B_n, H_real, M]
                # Select the feature row matching each weight coordinate.
                # This produces [batch, k, k_th, epsilon, bandwidth, M]
                # and prevents the old cross-product/mean over unrelated
                # synthetic replicates.
                x_aligned = x_test_f[:, logical_to_physical, :]
                available_labels = "dfghijlnopqrtuvwxyz"
                if len(alg_dims_total) > len(available_labels):
                    raise ValueError("Too many algorithm hyperparameter axes.")
                algorithm_labels = available_labels[:len(alg_dims_total)]
                equation = (
                    f"bkaesm,k{algorithm_labels}aesmc"
                    f"->bk{algorithm_labels}aesc"
                )
                pred = torch.einsum(equation, x_aligned, w_slice)
                # Regression predictions are clipped to the declared output
                # range.  Classification scores must remain unclipped because
                # clipping logits can create artificial ties and change argmax.
                if not IS_CLASSIFICATION:
                    pred = torch.clamp(pred, Y_LOWER_BOUND, Y_UPPER_BOUND)
                
                # Cleanly align true targets (yi)
                yi = Y_test[:, start_n:end_n, :].to(DEVICE) # [k_dim, B_n, num_classes]
                yi = yi.permute(1, 0, 2) # [B_n, k_dim, num_classes]
                
                # Dynamically broadcast ground truth to match full hyperparameter layout of pred
                # Adds singleton dims right before the final class axis
                for _ in range(pred.dim() - yi.dim()):
                    yi = yi.unsqueeze(-2)
                
                # Broadcast yi across the full expanded hyperparameter shape of pred
                yi = yi.expand_as(pred)

                # 4. Error Mapping Logic
                if not IS_CLASSIFICATION:
                    # Regression: Mean Square Error computed over classes/targets axis
                    err = torch.mean((pred - yi) ** 2, dim=-1) 
                else:
                    # Classification: Cross-compare max logits along the class axis (dim=-1)
                    # Automatically drops the num_classes dimension, matching target slice rules!
                    err = (torch.argmax(pred, dim=-1) != torch.argmax(yi, dim=-1)).float()

                # --- HYPERPARAMETER AXES LAYOUT ALIGNMENT ---
                target_slice_shape = list(error_matrix[start_n:end_n, ..., p_idx, :].shape)
                
                # The saved result convention is (..., k_th, bandwidth,
                # projection, epsilon), whereas predictions above use the
                # logical feature order (..., k_th, epsilon, bandwidth).
                err = err.transpose(-1, -2)
                if list(err.shape) != target_slice_shape:
                    raise ValueError(
                        "Aligned evaluation shape mismatch: "
                        f"computed {list(err.shape)}, expected "
                        f"{target_slice_shape}."
                    )
                #print("w_slice:", w_slice.shape)
                #print("x_test_f:", x_test_f.shape)
                #print("pred before H collapse:", torch.einsum('bhm,...mc->bh...c', x_test_f, w_slice).shape)
                #print("Y_test:", Y_test.shape)
                #print("yi before broadcast:", yi.shape)
                #print("target slice:", error_matrix[start_n:end_n, ..., p_idx, :].shape)
                # Safely deposit into the correct pre-allocated matrix slice
                error_matrix[start_n:end_n, ..., p_idx, :] = err

    # 5. Final Aggregation
    test_error = error_matrix[:TEST_SIZE].mean(dim=0).cpu().numpy() 
    val_error = error_matrix[TEST_SIZE:].mean(dim=0).cpu().numpy() if n_test > TEST_SIZE else None
    
    print("Aggregated test matrix shape:", test_error.shape)
    return val_error, test_error




def verify_pipeline_via_adversarial_validation(Z_train_zarr, Z_test_zarr, meta):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score
    
    print("\n" + "="*80)
    print("RUNNING ADVERSARIAL VALIDATION ML DIAGNOSTIC")
    print("="*80)
    
    m_offsets = meta['offsets']
    m_start, m_end = m_offsets[-2], m_offsets[-1]
    
    # 1. Extract raw feature arrays for the first hyperparameter combination
    z_train_raw = np.array(Z_train_zarr[:, 0, m_start:m_end])
    z_test_raw = np.array(Z_test_zarr[:, 0, m_start:m_end])
    
    # 2. Build the adversarial dataset
    # Label Train as 0, Test as 1
    X_adv = np.concatenate([z_train_raw, z_test_raw], axis=0)
    y_adv = np.concatenate([np.zeros(z_train_raw.shape[0]), np.ones(z_test_raw.shape[0])], axis=0)
    
    # 3. Train a standard linear classifier
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_adv, y_adv)
    
    preds = clf.predict(X_adv)
    
    # ==========================================================================
    # --- METRIC REFACTOR ---
    # ==========================================================================
    balanced_acc = balanced_accuracy_score(y_adv, preds)
    kappa = cohen_kappa_score(y_adv, preds)
    
    print(f"-> Discriminator Balanced Accuracy: {balanced_acc * 100:.2f}% (50% is pure guessing)")
    print(f"-> Discriminator Cohen's Kappa: {kappa:.4f} (0.0 is pure guessing)")
    
    print("-"*80)
    # Balanced accuracy remains at 50% if the model merely relies on class imbalance distribution
    if balanced_acc > 0.65:
        print("DIAGNOSIS VERIFIED: FEATURE SPACE MISMATCH")
        print("Even accounting for class imbalance, a linear model separates train and test features.")
        print("This proves Z_train and Z_test inhabit completely separate randomized spaces.")
    else:
        print("DIAGNOSIS VERIFIED: FEATURE DISTRIBUTIONS ARE SANE")
        print("The classifier cannot distinguish train from test features (Random Guessing).")
        print("The feature spaces match perfectly. The bug is strictly a label-shuffling or indexing error.")
    print("="*80 + "\n")

def y_encoding(Y_total):
    if not IS_CLASSIFICATION:
        return Y_total
    else:
        # Y_total shape: (1, n_total) -> flatten to 1D
        y_flat = Y_total.flatten()
        
        # Find unique classes sorted automatically on the current device
        unique_Y = torch.unique(y_flat, sorted=True)
        num_classes = len(unique_Y)
        
        # Smoothed hinge is a one-vs-rest loss and requires targets in {-1, 1}.
        # The other losses retain the original simplex-style encoding.
        if args.loss_type == 'Smoothed_Hinge':
            b_val = -1.0
        elif num_classes > 1:
            b_val = -1.0 / (num_classes - 1)
        else:
            b_val = -1.0
        
        n_total = Y_total.shape[1]
        
        # Create a boolean comparison grid of shape (n_total, num_classes)
        # y_flat[:, None] is (n_total, 1) and unique_Y[None, :] is (1, num_classes)
        # This broadcasts into a matching equality check matrix!
        match_matrix = (y_flat.unsqueeze(-1) == unique_Y.unsqueeze(0))
        
        # Initialize output matrix populated with the background penalty value
        y_encoded = torch.full((n_total, num_classes), b_val, device=Y_total.device)
        
        # Where match_matrix is True, fill with 1.0, otherwise keep b_val
        y_encoded = torch.where(match_matrix, 1.0, y_encoded)
            
        # Restore outer dimension to return 3D shape: (1, n_total, num_classes)
        return y_encoded.unsqueeze(0)

def loading_Y():
    # 1. Load raw numpy array from disk
    if DATA_TYPE == 'Synthetic':
        path_gen = os.path.join(PATH, 'generated_data')
        y_raw = np.load(os.path.join(path_gen, 'generated_data.npy'))[:, :, 0]
    else:
        path_data = os.path.join(os.getcwd(), DATA_TYPE)
        y_raw = np.load(os.path.join(path_data, 'data_to_use.npy'))[:, :, 0]
    
    # 2. Convert to a PyTorch Tensor on your designated target device
    Y_total = torch.from_numpy(y_raw).to(DEVICE)
    
    # 3. Handle shape transformations per dataset type natively
    if DATA_TYPE == 'Synthetic':
        # Shape: (k, n_total, 1)
        Y_total = Y_total.unsqueeze(-1) 
        
    elif DATA_TYPE == 'YearPredictionMSD':
        # Shape: (1, n_total, 1) and apply mean normalization offset
        Y_total = Y_total.reshape(1, -1, 1) - 1966.5 
        
    elif IS_CLASSIFICATION:
        # Shape: (1, n_total)
        Y_total = Y_total.reshape(1, -1) 
        
    else:
        # Default fallback shape: (1, n_total, 1)
        Y_total = Y_total.reshape(1, -1, 1)
        
    # 4. Pass the PyTorch tensor to your encoding utility
    return y_encoding(Y_total)

def learning():
    # Y_total is now a native PyTorch tensor on DEVICE matching your updated loading_Y implementation
    Y_total = loading_Y()

    config_results = configparser.ConfigParser()
    if not os.path.exists(PATH_RESULTS+'/result.ini'):
        config_results = configparser.ConfigParser()
    else:
        config_results.read(PATH_RESULTS+'/result.ini')

    for feature_map_i in FEATURE_MAP:
        if (args.algo_type, args.loss_type, feature_map_i) not in INTERESTED_EXPERIMENTS:
            print(f"Skipping {args.algo_type} with {feature_map_i} under loss {args.loss_type}")
            continue
        section_key = f"{args.algo_type} with {feature_map_i} under loss {args.loss_type}"
        #if (config_results is not None) and (config_results.has_section(section_key)):
        #    print(f"We already have the results of {args.algo_type} with {feature_map_i}")
        #    continue
        print(f"Learning through {args.algo_type} with features: {feature_map_i} under loss {args.loss_type}")
        global EPSILON_ARRAY_FOR_LEARNING
        if feature_map_i == 'Nystrom':
            EPSILON_ARRAY_FOR_LEARNING= EPSILON_ARRAY * config_exp.getfloat('Budget', 'budget_for_learning_nystrom')
        else:
            EPSILON_ARRAY_FOR_LEARNING= EPSILON_ARRAY * config_exp.getfloat('Budget', 'budget_for_learning')

        # PyTorch native explicit memory and garbage collection pipeline clean-up
        if DEVICE.type == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device=DEVICE)

        path_feature = os.path.join(PATH_FEATURE, feature_map_i+'.zarr')
        Z_total_zarr = zarr.open(path_feature, mode='r')

        time_0_total = time.time()
        print(f"Loading {feature_map_i}")
        
        # Meta dictionary contains configuration values, we load it with numpy from disk
        meta = np.load(os.path.join(PATH_FEATURE, feature_map_i+'_meta.npy'), allow_pickle=True)
        meta_dict = meta.item()
        
        k_th_eff, Eps_eff, sig_len, k_dim = meta_dict['H_flat_dims']
        if Eps_eff != 1 and Eps_eff != EPS:
            raise ValueError(f"Eps_eff is neither 1 nor {EPS} (Epsilon given by Experiment setting)")
        if k_dim != K or sig_len != SIG_LEN:
            raise ValueError(f"The feature k: {k_dim} but in experiment generation {K} \n The feature sig_len : {sig_len} but in experiment generation {SIG_LEN}")
        
        M_sum = int(np.sum(HYPERPARAMETERS['projection_dimension']))
        
        # Track map indices as a native PyTorch tensor on the system's computing target
        global map_idx
        map_idx = torch.zeros(M_sum, dtype=torch.long, device=DEVICE)
        for i, start in enumerate(meta_dict['offsets']):
            end = meta_dict['offsets'][i+1] if i+1 < len(meta_dict['offsets']) else M_sum
            map_idx[start:end] = i
            
        print(f"Training")
        time_0 = time.time()
        
        # Native PyTorch reproducible environment random state synchronization
        torch.manual_seed(args.learning_random_seed)
        if DEVICE.type == 'cuda':
            torch.cuda.manual_seed_all(args.learning_random_seed)
        if args.algo_type == 'Closed_Form':
            verify_pipeline_via_adversarial_validation(Z_total_zarr[:SAMPLE_SIZE, :, :], Z_total_zarr[SAMPLE_SIZE:, :, :], meta=meta_dict)
        #verify_pipeline_alignment(Z_total_zarr[:SAMPLE_SIZE, :, :], Y_total[:, :SAMPLE_SIZE, :], Z_total_zarr[SAMPLE_SIZE:, :, :], Y_total[:, SAMPLE_SIZE:, :], meta=meta_dict)
        #print(torch.max(Y_total[:, :SAMPLE_SIZE, :]))
        #print(torch.min(Y_total[:, :SAMPLE_SIZE, :]))
        #print(torch.max(Y_total[:, :, :]))
        #print(torch.min(Y_total[:, :, :]))
        learned_w, label = learning_algorithm(
            Z_total_zarr, 
            Y_total[:, :SAMPLE_SIZE, :],
            args.algo_type, 
            feature_map_i,
            meta=meta_dict
        )
        time_1 = time.time()
        training_time = time_1 - time_0

        print(f"Testing")
        time_0 = time.time()
        
        # Testing metrics calculation loop output tensors
        # --- CALL TESTING ---
        val_MSE, test_MSE = testing(
            learned_w,
            Z_total_zarr,
            Y_total[:, SAMPLE_SIZE:, :],
            meta=meta_dict,
            feature_type=feature_map_i,
        )
        
        # FIX: Ensure outputs are pure PyTorch tensors for the saving logic below
        if val_MSE is not None:
            val_MSE = torch.as_tensor(val_MSE, device=DEVICE)
        if test_MSE is not None:
            test_MSE = torch.as_tensor(test_MSE, device=DEVICE)
        if val_MSE is None:
            raise ValueError(
                "No validation rows were available. Configure a distinct "
                "validation split; test error must not select hyperparameters."
            )

        time_1 = time.time()
        testing_time = time_1 - time_0

        del learned_w
        del Z_total_zarr

        time_1_total = time.time()
        total_time = time_1_total - time_0_total

        print(f"Saving Results")
        time_results = torch.tensor([training_time, testing_time, total_time], device=DEVICE).squeeze()

        # Parse Mean Error logic natively within PyTorch operations
        # FIXED: Safely compute the minimum across all reduction dimensions sequentially
        reduction_dims = tuple(range(1, val_MSE.ndim - 1))
        if len(reduction_dims) > 0:
            min_val = val_MSE
            # Loop backwards or always reduce the first hyperparameter dimension (dim=1)
            # because the tensor shrinks by 1 dimension on every single iteration!
            for _ in reduction_dims:
                min_val, _ = torch.min(min_val, dim=1)
            mean_err = torch.mean(min_val, dim=0).tolist()
        else:
            mean_err = torch.mean(val_MSE, dim=0).tolist()

        # Format array element maps to exponential notation strings safely
        if isinstance(mean_err, list):
            mean_err_str = [f"{x:.2e}" for x in mean_err]
        else:
            mean_err_str = [f"{mean_err:.2e}"]

        if DEVICE.type == 'cpu':
            info = cpuinfo.get_cpu_info()
            config_results[section_key] = {
                'Mean_ERROR': mean_err_str,
                'Training_Time': str(training_time),
                'Testing_Time': str(testing_time),
                'Total_Time': str(total_time),
                'CPU_Brand': info.get('brand_raw', 'Unknown'),
                'CPU_Arch': info.get('arch', 'Unknown'),
                'CPU_Cores': str(info.get('count', '0')),
                'CPU_Frequency': info.get('hz_advertised_friendly', 'Unknown')
            }
        else:
            # Native safe PyTorch CUDA device diagnostic hardware inspection props query
            props = torch.cuda.get_device_properties(DEVICE)
            config_results[section_key] = {
                'Mean_ERROR': mean_err_str,
                'Training_Time': str(training_time),
                'Testing_Time': str(testing_time),
                'Total_Time': str(total_time),
                'GPU_Name': str(props.name),
                'GPU_Total_Memory (GB)': f"{props.total_memory / 1e9:.2f}",
                'GPU_Compute_Capability': f"{props.major}.{props.minor}"
            }
            
        with open(os.path.join(PATH_RESULTS, "result.ini"), 'w') as configfile:
            config_results.write(configfile)
            
        # Push variables back to cpu numpy format exclusively for file IO saving operations
        device_str = str(DEVICE).replace(":", "_")
        np.save(os.path.join(PATH_RESULTS, f"{args.algo_type}_val_ERROR_{args.loss_type}_with_{feature_map_i}_under_{device_str}.npy"), val_MSE.cpu().numpy())
        
        np.save(os.path.join(PATH_RESULTS, f"{args.algo_type}_test_ERROR_{args.loss_type}_with_{feature_map_i}_under_{device_str}.npy"), test_MSE.cpu().numpy())
        np.save(os.path.join(PATH_RESULTS, f"{args.algo_type}_time_tracking_{args.loss_type}_with_{feature_map_i}_under_{device_str}.npy"), time_results.cpu().numpy())
        
        del test_MSE
        del time_results

#rng = setting_rng(args.algo_type)

print(f"Run DP kernel learning for {args.algo_type}")
print(f"Selected Feature Map Types: {FEATURE_MAP}")

learning()
