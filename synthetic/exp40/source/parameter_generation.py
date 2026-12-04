import os
import numpy as np
import configparser
import argparse
import math
import zarr
import ast
from scipy.special import comb
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF

from privacy_noise import (
    gaussian_noise_from_epochs,
    gaussian_noise_from_fixed_iterations,
    validate_noise_grid,
)

CLASSIFICATION_DATASETS = {
    'MNIST',
    'SUSY',
    'HIGGS',
    'GasSensorArrayDrift',
    'Bank',
    'magic04',
}

"""

python parameter_generation.py --exp 20 --epoch_start 0.01 --epoch_end 100 --epoch_length 9 --stepsize_start 10**-6 --stepsize_end 10**-1 --stepsize_length 11 --gradient_clip_start 0.1 --gradient_clip_end 4 --gradient_clip_length 3 --ridge_lambda_start 10**-2 --ridge_lambda_end 10**2 --ridge_lambda_length 33 --batch_size_start 1 --batch_size_end 1 --batch_size_length 1 --Wang_accountant 1
python parameter_generation.py --exp 21 --epoch_start 0.01 --epoch_end 100 --epoch_length 9 --stepsize_start 10**-6 --stepsize_end 10**-2 --stepsize_length 3 --gradient_clip_start 0.1 --gradient_clip_end 4 --gradient_clip_length 3 --ridge_lambda_start 10**-3 --ridge_lambda_end 10**1 --ridge_lambda_length 65 --batch_size_start 1 --batch_size_end 1 --batch_size_length 1 --Wang_accountant 1
python parameter_generation.py --exp 22 --epoch_start 0.01 --epoch_end 100 --epoch_length 9 --stepsize_start 10**-6 --stepsize_end 10**-2 --stepsize_length 3 --gradient_clip_start 0.1 --gradient_clip_end 4 --gradient_clip_length 3 --ridge_lambda_start 10**-3 --ridge_lambda_end 10**1 --ridge_lambda_length 65 --batch_size_start 1 --batch_size_end 1 --batch_size_length 1 --Wang_accountant 1

python parameter_generation.py --exp 23 --epoch_start 0.01 --epoch_end 100 --epoch_length 5 --stepsize_start 10**-2 --stepsize_end 10**-2 --stepsize_length 1 --gradient_clip_start 1 --gradient_clip_end 20 --gradient_clip_length 3 --ridge_lambda_start 10**-3 --ridge_lambda_end 10**1 --ridge_lambda_length 65 --batch_size_start 4 --batch_size_end 4 --batch_size_length 1

python parameter_generation.py --exp 24 --epoch_start 0.01 --epoch_end 100 --epoch_length 9 --stepsize_start 10**-6 --stepsize_end 10**-1 --stepsize_length 6 --gradient_clip_start 0.05 --gradient_clip_end 5 --gradient_clip_length 3 --ridge_lambda_start 10**-2 --ridge_lambda_end 10**1 --ridge_lambda_length 65 --batch_size_start 1 --batch_size_end 1 --batch_size_length 1 --Wang_accountant 1
python parameter_generation.py --exp 25 --epoch_start 0.01 --epoch_end 100 --epoch_length 9 --stepsize_start 10**-6 --stepsize_end 10**-1 --stepsize_length 6 --gradient_clip_start 0.05 --gradient_clip_end 5 --gradient_clip_length 3 --ridge_lambda_start 10**-2 --ridge_lambda_end 10**1 --ridge_lambda_length 65 --batch_size_start 1 --batch_size_end 1 --batch_size_length 1 --Wang_accountant 1
python parameter_generation.py --exp 26 --epoch_start 0.01 --epoch_end 100 --epoch_length 5 --stepsize_start 10**-2 --stepsize_end 10**-2 --stepsize_length 1 --gradient_clip_start 0.01 --gradient_clip_end 0.01 --gradient_clip_length 1 --ridge_lambda_start 10**-2 --ridge_lambda_end 10**1 --ridge_lambda_length 65 --batch_size_start 1 --batch_size_end 1 --batch_size_length 1
python parameter_generation.py --exp 27 --epoch_start 0.01 --epoch_end 100 --epoch_length 9 --stepsize_start 10**-7 --stepsize_end 10**-1 --stepsize_length 7 --gradient_clip_start 0.05 --gradient_clip_end 5 --gradient_clip_length 3 --ridge_lambda_start 10**-2 --ridge_lambda_end 10**1 --ridge_lambda_length 65 --batch_size_start 1 --batch_size_end 1 --batch_size_length 1 --Wang_accountant 1

python parameter_generation.py --exp 28 --epoch_start 0.01 --epoch_end 100 --epoch_length 9 --stepsize_start 10**-6 --stepsize_end 10**-1 --stepsize_length 6 --gradient_clip_start 0.05 --gradient_clip_end 1 --gradient_clip_length 3 --ridge_lambda_start 10**-2 --ridge_lambda_end 10**1 --ridge_lambda_length 65 --batch_size_start 1 --batch_size_end 1 --batch_size_length 1 --Wang_accountant 1
python parameter_generation.py --exp 30 --epoch_start 0.01 --epoch_end 100 --epoch_length 9 --stepsize_start 10**-6 --stepsize_end 10**-1 --stepsize_length 6 --gradient_clip_start 0.05 --gradient_clip_end 1 --gradient_clip_length 3 --ridge_lambda_start 10**-2 --ridge_lambda_end 10**1 --ridge_lambda_length 65 --batch_size_start 1 --batch_size_end 1 --batch_size_length 1 --Wang_accountant 1

python parameter_generation.py --exp 29 --epoch_start 0.01 --epoch_end 100 --epoch_length 5 --stepsize_start 10**-4 --stepsize_end 10**-0 --stepsize_length 3 --gradient_clip_start 0.1 --gradient_clip_end 0.1 --gradient_clip_length 1 --ridge_lambda_start 10**-2 --ridge_lambda_end 10**1 --ridge_lambda_length 65 --batch_size_start 4 --batch_size_end 4 --batch_size_length 1
python parameter_generation.py --exp 31 --epoch_start 0.01 --epoch_end 100 --epoch_length 5 --stepsize_start 10**-6 --stepsize_end 10**-1 --stepsize_length 4 --gradient_clip_start 0.1 --gradient_clip_end 0.1 --gradient_clip_length 1 --ridge_lambda_start 10**-2 --ridge_lambda_end 10**1 --ridge_lambda_length 65 --batch_size_start 4 --batch_size_end 4 --batch_size_length 1

python parameter_generation.py --exp 32 --epoch_start 0.01 --epoch_end 1000 --epoch_length 11 --stepsize_start 10**-5 --stepsize_end 10**-1 --stepsize_length 9 --gradient_clip_start 0.01 --gradient_clip_end 1 --gradient_clip_length 5 --ridge_lambda_start 10**-2 --ridge_lambda_end 10**-2 --ridge_lambda_length 1 --batch_size_start 1 --batch_size_end 1024 --batch_size_length 7
python parameter_generation.py --exp 33 --epoch_start 0.01 --epoch_end 100 --epoch_length 5 --stepsize_start 10**-6 --stepsize_end 10**-1 --stepsize_length 6 --gradient_clip_start 1 --gradient_clip_end 5 --gradient_clip_length 3 --ridge_lambda_start 10**-2 --ridge_lambda_end 10**1 --ridge_lambda_length 65 --batch_size_start 4 --batch_size_end 4 --batch_size_length 1

python parameter_generation.py --exp 34 --epoch_start 0.01 --epoch_end 100 --epoch_length 9 --stepsize_start 10**-6 --stepsize_end 10**-1 --stepsize_length 6 --gradient_clip_start 0.05 --gradient_clip_end 1 --gradient_clip_length 3 --ridge_lambda_start 10**-2 --ridge_lambda_end 10**1 --ridge_lambda_length 65 --batch_size_start 1 --batch_size_end 1 --batch_size_length 1 --Wang_accountant 1

python parameter_generation.py --exp 35 --epoch_start 0.01 --epoch_end 100 --epoch_length 5 --stepsize_start 10**-6 --stepsize_end 10**-1 --stepsize_length 6 --gradient_clip_start 0.01 --gradient_clip_end 1 --gradient_clip_length 3 --ridge_lambda_start 10**-2 --ridge_lambda_end 10**1 --ridge_lambda_length 65 --batch_size_start 4 --batch_size_end 4 --batch_size_length 1

python parameter_generation.py --exp 36 --iteration_start 0.01 --iteration_end 100 --iteration_length 9 --stepsize_start 10**-6 --stepsize_end 10**2 --stepsize_length 9 --gradient_clip_start 0.01 --gradient_clip_end 1 --gradient_clip_length 3 --ridge_lambda_start 10**-2 --ridge_lambda_end 10**-2 --ridge_lambda_length 1 --batch_size_start 1 --batch_size_end 1024 --batch_size_length 7
python parameter_generation.py --exp 37 --iteration_start 0.01 --iteration_end 10 --iteration_length 9 --stepsize_start 10**-6 --stepsize_end 10**2 --stepsize_length 9 --gradient_clip_start 0.01 --gradient_clip_end 1 --gradient_clip_length 3 --ridge_lambda_start 10**-2 --ridge_lambda_end 10**-2 --ridge_lambda_length 1 --batch_size_start 1 --batch_size_end 1024 --batch_size_length 7 --Wang_accountant -1
python parameter_generation.py --exp 38 --iteration_start 0.01 --iteration_end 10 --iteration_length 9 --stepsize_start 10**-3 --stepsize_end 10**0 --stepsize_length 9 --gradient_clip_start 0.1 --gradient_clip_end 4 --gradient_clip_length 6 --ridge_lambda_start 10**-2 --ridge_lambda_end 10**-2 --ridge_lambda_length 1 --batch_size_start 1 --batch_size_end 1024 --batch_size_length 7 --Wang_accountant -1
"""

parser = argparse.ArgumentParser(description="Generate Parameters for Experiment")
parser.add_argument('--exp', type=int, help='Experimental setting', default=1) # Argument for selecting the experimental setting, default is 1
parser.add_argument('--projection_dim_start', type=float, help='Starting projection dimension for training', default=100) # Argument for selecting the starting projection dimension for training, default is 1
parser.add_argument('--projection_dim_end', type=float, help='Ending projection dimension for training', default=1000) # Argument for selecting the ending projection dimension for training, default is 1000
parser.add_argument('--projection_dim_len', type=int, help='Ending projection dimension for training', default=10) # Argument for selecting the ending projection dimension for training, default is 1000
parser.add_argument('--epoch_start', type=float, help='Starting epoch for training', default=0.001) # Argument for selecting the starting epoch for training, default is 1
parser.add_argument('--epoch_end', type=float, help='Ending epoch for training', default=10) # Argument for selecting the ending epoch for training, default is 300
parser.add_argument('--epoch_length', type=float, help='Length of each epoch', default=5) # Argument for selecting the length of each epoch, default is 10
parser.add_argument('--stepsize_start', type=str, help='Starting stepsize for training', default='10**-6') # Argument for selecting the starting stepsize for training, default is 1
parser.add_argument('--stepsize_end', type=str, help='Ending stepsize for training', default='10**0') # Argument for selecting the ending stepsize for training, default is 300
parser.add_argument('--stepsize_length', type=int, help='Length of each stepsize', default=7) # Argument for selecting the length of each stepsize, default is 10
parser.add_argument('--gradient_clip_start', type=str, help='Starting gradient clip for training', default='10**-3') # Argument for selecting the starting gradient clip for training, default is 
parser.add_argument('--gradient_clip_end', type=str, help='Ending gradient clip for training', default='10**-1') # Argument for selecting the ending gradient clip for training, default is 
parser.add_argument('--gradient_clip_length', type=int, help='Length of each gradient clip', default=3) # Argument for selecting the length of each gradient clip, default is 
parser.add_argument('--ridge_lambda_start', type=str, help='Starting ridge_lambda for training', default='10**-3') # Argument for selecting the starting ridge_lambda for training, default is 
parser.add_argument('--ridge_lambda_end', type=str, help='Ending ridge_lambda for training', default='10**1') # Argument for selecting the ending ridge_lambda for training, default is 
parser.add_argument('--ridge_lambda_length', type=int, help='Length of each ridge_lambda', default=5) # Argument for selecting the length of each ridge_lambda, default is 
parser.add_argument('--batch_size_start', type=float, help='Starting batch size for training', default=1) # Argument for selecting the starting batch size for training, default is 
parser.add_argument('--batch_size_end', type=float, help='Ending batch size for training', default=1000) # Argument for selecting the ending batch size for training, default is 
parser.add_argument('--batch_size_length', type=int, help='Length of each batch size', default=10) # Argument for selecting the length of each batch size, default is 
parser.add_argument('--iteration_start', type=float, help='Starting iteration for training', default=1) # Argument for selecting the starting iteration for training, default is
parser.add_argument('--iteration_end', type=float, help='Ending iteration for training', default=100) # Argument for selecting the ending iteration for training, default is
parser.add_argument('--iteration_length', type=int, help='Length of each iteration', default=5) # Argument for selecting the length of each iteration, default is
parser.add_argument(
    '--Wang_accountant',
    type=int,
    choices=(-1, 0, 1),
    default=1,
    help=(
        'Use -1 or 0 for the paper formula. Value 1 is disabled because the '
        'historical Wang-accountant implementation is default.'
    ),
)
parser.add_argument('--projection_dim_list', type=str, default=None,
                    help='Optional comma-separated projection dimensions; overrides the built-in grid.')
parser.add_argument('--epoch_list', type=str, default=None,
                    help='Optional comma-separated epoch values; overrides epoch_start/end/length.')
parser.add_argument('--iteration_list', type=str, default=None,
                    help='Optional comma-separated integer T values for fixed-iteration experiments.')
parser.add_argument('--stepsize_list', type=str, default=None,
                    help='Optional comma-separated step sizes; overrides stepsize_start/end/length.')
parser.add_argument('--gradient_clip_list', type=str, default=None,
                    help='Optional comma-separated clipping thresholds; overrides the logspace grid.')
parser.add_argument('--batch_size_list', type=str, default=None,
                    help='Optional comma-separated integer minibatch sizes; overrides the logspace grid.')

#parser.add_argument('--algo_type', type=str, help='Algorithm type', choices=['Baseline', 'Noisy_SGD', 'Noisy_SGD_with_Wang',
#                                                                              'Noisy_SGD_with_Gradient_Clip', 'Noisy_SGD_with_Gradient_Clip_and_Wang',
#                                                                              'Ridge_Closed', 'Random_Projection', 'Nystrom'], default='Baseline') # Argument for selecting the algorithm type, default is 1
#parser.add_argument('--average_type', type=str, help='Choose one of [full, half, last]', choices=['full', 'half', 'last'], default='full')
#parser.add_argument('--parameter_clip_start', type=float, help='Starting parameter clip for training', default=1e-1) # Argument for selecting the starting parameter clip for training, default is 
#parser.add_argument('--parameter_clip_end', type=float, help='Ending parameter clip for training', default=1e1) # Argument for selecting the ending parameter clip for training, default is 
#parser.add_argument('--parameter_clip_length', type=float, help='Length of each parameter clip', default=3) # Argument for selecting the length of each parameter clip, default is 
#parser.add_argument('--y_clip_start', type=float, help='Starting y clip for training', default=5) # Argument for selecting the starting y clip for training, default is 
#parser.add_argument('--y_clip_end', type=float, help='Ending y clip for training', default=8) # Argument for selecting the ending y clip for training, default is 
#parser.add_argument('--y_clip_length', type=float, help='Length of each y clip', default=3) # Argument for selecting the length of each y clip, default is 
#parser.add_argument('--noise_level_start', type=float, help='Starting noise level for training', default=1e-1) # Argument for selecting the starting noise level for training, default is 
#parser.add_argument('--noise_level_end', type=float, help='Ending noise level for training', default=10) # Argument for selecting the ending noise level for training, default is 
#parser.add_argument('--noise_level_length', type=float, help='Length of each noise level', default=100) # Argument for selecting the length of each noise level, default is 
#parser.add_argument('--alpha_start', type=float, help='Starting alpha for Noisy_SGD_with_Wang', default=2) # Argument for selecting the starting alpha for Noisy_SGD_with_Wang, default is 2
#parser.add_argument('--alpha_end', type=float, help='Ending alpha for Noisy_SGD_with_Wang', default=1000) # Argument for selecting the ending alpha for Noisy_SGD
#parser.add_argument('--truncation_parameter_start', type=float, help='Starting truncation parameter for training', default=1) # Argument for selecting the starting gradient clip for training, default is 
#parser.add_argument('--truncation_parameter_end', type=float, help='Ending truncation parameter for training', default=9) # Argument for selecting the ending gradient clip for training, default is 
#parser.add_argument('--truncation_parameter_length', type=float, help='Length of each truncation parameter', default=5) # Argument for selecting the length of each gradient clip, default is 
#parser.add_argument('--k_mean_threshold_start', type=float, help='Starting k_mean_threshold for training', default=0.001) # Argument for selecting the starting k_mean_threshold for training, default is 
#parser.add_argument('--k_mean_threshold_end', type=float, help='Ending k_mean_threshold for training', default=1) # Argument for selecting the ending k_mean_threshold for training, default is 
#parser.add_argument('--k_mean_threshold_length', type=int, help='Length of each k_mean_threshold', default=10) # Argument for selecting the length of each k_mean_threshold, default is 

args = parser.parse_args()


def parse_numeric_list(raw_value, *, name, integer=False):
    """Parse an explicit positive comma-separated grid without ``eval``."""
    if raw_value is None:
        return None
    tokens = [token.strip() for token in raw_value.split(',') if token.strip()]
    if not tokens:
        raise ValueError(f"--{name} must contain at least one value.")
    values = np.asarray([float(token) for token in tokens], dtype=float)
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError(f"--{name} must contain only finite positive values.")
    if integer:
        if not np.all(values == np.floor(values)):
            raise ValueError(f"--{name} must contain only integers.")
        values = values.astype(int)
    if len(np.unique(values)) != len(values):
        raise ValueError(f"--{name} contains duplicate values.")
    return values

# Creat 'parameter_generation' folder if it does not exist, and create a subfolder for the algorithm type
path_exp = os.path.join(os.getcwd(), f"Experiment_{args.exp}")
path_param_generation = os.path.join(path_exp, 'parameter_generation')

if os.path.exists(path_exp):
    if not os.path.exists(path_param_generation):
        os.makedirs(path_param_generation)
        print(f"Created folder: parameter_generation in Experiment_{args.exp}")
    else:
        print(f"Parameter generation folder already exists in Experiment_{args.exp}. Please check the folder or change the experimental setting number to avoid overwriting existing parameters.")
        #exit()
else:
    print(f"Experiment folder does not exist: Experiment_{args.exp}. Please run experiments_generation.py to create the experiment folder and set the parameters in the config file.")

config_param = configparser.ConfigParser()

config = configparser.ConfigParser()
config.read(path_exp+'/experiment_settings.ini')
data_type = config.get('General', 'data_type')
sample_size = int(config[data_type+'_Data']['train_sample_size'])

# Save Paremters from Input
parameter_name_list = []

project_dim_gap = args.projection_dim_len
#projection_dim_start = args.projection_dim_start // project_dim_gap * project_dim_gap if args.projection_dim_start // project_dim_gap > 0 else project_dim_gap
"""if data_type == 'Synthetic':
    projection_dimension_array = np.asarray([5, 10, 25, 50, 75, 100, 500, 1000, 1500, 2000])
elif data_type == 'pumadyn-32fm' or data_type == 'pumadyn-32nm' or data_type == 'pumadyn-32nh' or data_type == 'pumadyn-32fh':
    projection_dimension_array = np.asarray([5, 10, 50, 100, 300, 500, 1000, 3000, 5000])
else:
    projection_dimension_array = np.asarray([int(x) for x in np.linspace(
                args.projection_dim_start,
                args.projection_dim_end,
                num = project_dim_gap
            )])"""

explicit_projection_dimensions = parse_numeric_list(
    args.projection_dim_list,
    name='projection_dim_list',
    integer=True,
)
if explicit_projection_dimensions is not None:
    projection_dimension_array = explicit_projection_dimensions
elif data_type == 'QSAR':
    projection_dimension_array = np.asarray([5, 25, 50, 75, 100, 150, 200, 250, 300, 382])
elif data_type == 'Bank':
    projection_dimension_array = np.asarray([5, 10, 25, 50, 75, 100, 250, 500, 750, 960])
elif args.exp == 32 or args.exp == 36 or args.exp == 37 or args.exp == 38:
    projection_dimension_array = np.asarray([5, 10, 25, 50, 75, 100, 250, 500, 750, 1024])
else:
    projection_dimension_array = np.asarray([5, 10, 25, 50, 75, 100, 500, 1000, 1500, 2000])

parameter_name_list.append('projection_dimension')
if  not (args.exp == 36 or args.exp == 37 or args.exp == 38):
    epoch_array = parse_numeric_list(args.epoch_list, name='epoch_list')
    if epoch_array is None:
        epoch_array = np.asarray([10**i for i in np.linspace(
                np.log10(args.epoch_start),
                np.log10(args.epoch_end),
                num=int(args.epoch_length)
                )])
    if args.iteration_list is not None:
        raise ValueError('--iteration_list is only valid for fixed-iteration experiments 36-38.')
    parameter_name_list.append('epoch')
else:
    iteration_array = parse_numeric_list(
        args.iteration_list,
        name='iteration_list',
        integer=True,
    )
    if iteration_array is None:
        iteration_array = np.asarray([int(10**i*sample_size) for i in np.linspace(
                np.log10(args.iteration_start),
                np.log10(args.iteration_end),
                num=int(args.iteration_length)
                )])
    if args.epoch_list is not None:
        raise ValueError('--epoch_list is not valid for fixed-iteration experiments 36-38.')
    epoch_array = iteration_array/sample_size
    parameter_name_list.append('iteration')

stepsize_array = parse_numeric_list(args.stepsize_list, name='stepsize_list')
if stepsize_array is None:
    stepsize_array = 10 ** np.linspace(
            np.log10(float(eval(args.stepsize_start))),
            np.log10(float(eval(args.stepsize_end))),
            num=int(args.stepsize_length)
        )
parameter_name_list.append('stepsize')

gradient_clip_array = parse_numeric_list(
    args.gradient_clip_list,
    name='gradient_clip_list',
)
if gradient_clip_array is None:
    gradient_clip_array = np.asarray(
        [10**x for x in np.linspace(
            np.log10(float(eval(args.gradient_clip_start))),
            np.log10(float(eval(args.gradient_clip_end))),
            num=int(args.gradient_clip_length)
        )],
        dtype=float
        )
parameter_name_list.append('gradient_clip')

ridge_lambda_array = 10 ** np.linspace(
        np.log10(float(eval(args.ridge_lambda_start))),
        np.log10(float(eval(args.ridge_lambda_end))),
        num=int(args.ridge_lambda_length)
    )
parameter_name_list.append('ridge_lambda')

batch_size_array = parse_numeric_list(
    args.batch_size_list,
    name='batch_size_list',
    integer=True,
)
if batch_size_array is None:
    batch_size_array = np.array(sorted(list(set(
        [int(2**math.floor(x)) for x in np.linspace(
            np.log2(args.batch_size_start),
            np.log2(args.batch_size_end),
            num=int(args.batch_size_length)
        )]
    ))), dtype=int)
if np.any(batch_size_array > sample_size):
    raise ValueError('Every batch size must be no larger than the training sample size.')


parameter_name_list.append('batch_size')

path_feature_maps = os.path.join(path_exp, 'feature_maps')

k_mean_threshold_array = np.load(os.path.join(path_feature_maps, 'hyperparam_nystrom_kmeanthresholds.npy'))

k_th = len(k_mean_threshold_array)

parameter_name_list.append('k_mean_threshold')

kernel_bandwidth_array = np.asarray(eval(config.get('General', 'kernel_bandwidth_list')), dtype=float)
kernel_bandwidth_array = [kernel_bandwidth_array ]
kernel_bandwidth_array =np.asarray(kernel_bandwidth_array )

#print(kernel_bandwidth_array)
#kernel_bandwidth_len = len(kernel_bandwidth_array)

parameter_name_list.append('kernel_bandwidth')

parameter_dict = {}
for name in parameter_name_list:
    parameter_dict[name] = eval(f"{name}_array")

if not os.path.exists(os.path.join(path_param_generation, 'parameters.npz')) or True:
    np.savez(os.path.join(path_param_generation, 'parameters.npz'), **parameter_dict)
    config_param['Parameters'] = {name: str(parameter_dict[name]) for name in parameter_name_list}

kernel_type = config.get('General', 'kernel_type')

if kernel_type.upper() == 'RBF':
    kappa = config.getfloat('RBF_Kernel', 'kappa')
else:
    print("Not Implemented (Other Kernels)")
    exit()

config_feature = configparser.ConfigParser()

# Calculating Features Maps
algorithm_name_list = ['Baseline', 'Noisy_SGD', 'Closed_Form']
delta = config.getfloat('General', 'delta')
epsilon_array = np.asarray(eval(config.get('General', 'epsilon_list')), dtype=float)
epsilon_array= np.atleast_1d(epsilon_array)

epsilon_array_for_learning = np.asarray(eval(config.get('General', 'epsilon_list')), dtype=float) * config.getfloat('Budget', 'budget_for_learning')
epsilon_array_for_learning = np.atleast_1d(epsilon_array_for_learning)

epsilon_array_for_learning_nystrom = np.asarray(eval(config.get('General', 'epsilon_list')), dtype=float) * config.getfloat('Budget', 'budget_for_learning_nystrom')
epsilon_array_for_learning_nystrom= np.atleast_1d(epsilon_array_for_learning_nystrom)

nystrom_budget = 1-config.getfloat('Budget', 'budget_for_parameter_selection_featuremap')

Eps = epsilon_array.size if isinstance(epsilon_array, np.ndarray) else 1
Esp =Eps
Proj = len(projection_dimension_array)
M_max = np.max(projection_dimension_array)
M_max_range = np.arange(M_max)

mask = M_max_range < np.array(projection_dimension_array)[:, np.newaxis] # (Proj, M_max)
if data_type == 'Synthetic':
    k = config.getint('Generation', 'generated_data_num')
else:
    k = 1

zarr_path = os.path.join(path_feature_maps, 'RFF.zarr')
path_feature = os.path.join(path_feature_maps, 'Random Fourier Features.npy')
offsets = np.cumsum([0] + [int(m) for m in projection_dimension_array])
if not os.path.exists(zarr_path):
    path_feature = os.path.join(path_feature_maps, 'Random Fourier Features.npy')
    
    if os.path.exists(path_feature):
        print("RFF: Creating Optimized Zarr Store...")
        
        # 1. Meta-data Loading
        Z_raw = np.load(path_feature, mmap_mode='r')
        k_dim, n_total, M_max, sig_len = Z_raw.shape
        
        # Axis 0: All hyperparameter combinations (k and sig_len)
        H_flat = k_dim * sig_len 
        
        # Axis 1: Pure feature sum (just M_i)
        sum_Mi = int(np.sum(projection_dimension_array))
        
        # 2. Rule-Based Chunking
        # Rule: H=1 (parallel flexibility), M=sum (contiguous read), N=64 (GPU strip)
        chunks = (64, 1, sum_Mi) 
        
        dset_rff = zarr.open(zarr_path, mode='w', 
                             shape=(n_total, H_flat, sum_Mi), 
                             chunks=chunks)
        
        # 3. Offsets for Axis 1 (M_i blocks)
        offsets = np.cumsum([0] + [int(m) for m in projection_dimension_array])

        # 4. Processing and Writing
        n_step = 128 
        for n_start in range(0, n_total, n_step):
            n_end = min(n_start + n_step, n_total)
            n_sub = n_end - n_start
            
            # Load raw block: (k, n_sub, M_max, sig_len)
            block = Z_raw[:, n_start:n_end, :, :]
            
            # --- FIX FOR SCRIPT 3 ---
            for p, Mi in enumerate(projection_dimension_array):
                Mi = int(Mi)
                # Slice out the current feature projection block
                sub_block = block[:, :, :Mi, :].copy()
                sub_block *= 1 / np.sqrt(Mi) * np.sqrt(M_max)
                
                # 1. Perform the explicit axis transpose
                transposed = sub_block.transpose(0, 3, 2, 1) # (k, sig_len, Mi, n_sub)
                
                # CRUCIAL FIX: Force memory alignment so axes do not leak into each other
                contiguous_transposed = np.ascontiguousarray(transposed)
                
                # 2. Reshape safely now that memory blocks are perfectly ordered
                flat_sub = contiguous_transposed.reshape(H_flat, Mi, n_sub)
                
                # 3. Final shift to match Zarr expectations: (n_sub, H_flat, Mi)
                flat_sub = flat_sub.transpose(2, 0, 1) 
                
                # 4. Securely stream directly into disk storage
                start_feat = offsets[p]
                end_feat = offsets[p+1]
                dset_rff[n_start:n_end, :, start_feat:end_feat] = flat_sub
            
            print(f"Compact Progress: {n_end}/{n_total} samples", end='\r')
        print("\nSaving metadata...")
        
        metadata = {
            'offsets': offsets,
            'H_flat_dims': (1, 1, sig_len, k), # Updated metadata
            'n_total': n_total,
        }
        np.save(os.path.join(path_feature_maps, 'RFF_meta.npy'), metadata)

zarr_path = os.path.join(path_feature_maps, 'RP.zarr')
path_feature = os.path.join(path_feature_maps, 'Random Projections.npy')

if not os.path.exists(zarr_path):
    if os.path.exists(path_feature):
        print("RP: Creating Optimized Zarr Store...")
        
        # 1. Meta-data Loading
        Z_raw = np.load(path_feature, mmap_mode='r')
        k_dim, n_total, M_max, sig_len = Z_raw.shape
        
        # Axis 0: All hyperparameter combinations (k and sig_len)
        H_flat = k_dim * sig_len 
        
        # Axis 1: Pure feature sum (just M_i)
        sum_Mi = int(np.sum(projection_dimension_array))
        
        # 2. Rule-Based Chunking
        chunks = (64, 1, sum_Mi) 
        
        dset_rp = zarr.open(zarr_path, mode='w', 
                             shape=(n_total, H_flat, sum_Mi), 
                             chunks=chunks)
        
        # 3. Offsets for Axis 1 (M_i blocks)
        offsets = np.cumsum([0] + [int(m) for m in projection_dimension_array])

        # 4. Processing and Writing
        n_step = 128 
        for n_start in range(0, n_total, n_step):
            n_end = min(n_start + n_step, n_total)
            n_sub = n_end - n_start
            
            # Load raw block: (k, n_sub, M_max, sig_len)
            block = Z_raw[:, n_start:n_end, :, :]
            
            for p, Mi in enumerate(projection_dimension_array):
                Mi = int(Mi)
                # Slice out the current feature projection block
                sub_block = block[:, :, :Mi, :].copy() 
                sub_block *= 1 / np.sqrt(Mi) * np.sqrt(M_max)
                
                # --- STRUCTURAL ALIGNMENT PRECISION FIX ---
                # 1. Perform explicit axis transpose: (k, n_sub, Mi, sig_len) -> (k, sig_len, Mi, n_sub)
                transposed = sub_block.transpose(0, 3, 2, 1)
                
                # 2. Force memory alignment to freeze boundaries
                contiguous_transposed = np.ascontiguousarray(transposed)
                
                # 3. Reshape safely now that memory blocks are perfectly linear
                flat_sub = contiguous_transposed.reshape(H_flat, Mi, n_sub)
                
                # 4. Final shift to match Zarr shape layout: (n_sub, H_flat, Mi)
                flat_sub = flat_sub.transpose(2, 0, 1) 
                
                # 5. Stream cleanly into disk chunking footprint
                start_feat = offsets[p]
                end_feat = offsets[p+1]
                dset_rp[n_start:n_end, :, start_feat:end_feat] = flat_sub
            
            print(f"Compact Progress: {n_end}/{n_total} samples", end='\r')
        print("\nSaving metadata...")

        metadata = {
            'offsets': offsets,
            'H_flat_dims': (1, 1, sig_len, k), 
            'n_total': n_total,
        }
        np.save(os.path.join(path_feature_maps, 'RP_meta.npy'), metadata)
zarr_path = os.path.join(path_feature_maps, 'Nystrom.zarr')
npz_path = os.path.join(path_feature_maps, 'Nystrom.npz')

if not os.path.exists(zarr_path):
    if os.path.exists(npz_path):
        print("Nystrom: Creating Optimized Zarr Store (H_flat, Sum_Mi, n)...")
        
        with np.load(npz_path) as data:
            kernel_matrices = data['kernel_matrices']       # (k_th, Eps, sig_len, k, M_max, M_max)
            kernel_evaluations = data['kernel_evaluations'] # (k_th, Eps, sig_len, k, n_total, M_max)
            
            # Unpack layout dimensions safely
            if len(kernel_evaluations.shape) == 6:
                k_th, Eps, sig_len, k, n_total, _ = kernel_evaluations.shape
            else:
                # True 5D Fallback layout
                k_th, Eps, k, n_total, _ = kernel_evaluations.shape
                sig_len = 1
            
            # Flattened Multi-Hyperparameter Task Space
            H_flat = k_th * Eps * sig_len * k
            
            # Total feature array size
            sum_Mi = int(np.sum(projection_dimension_array))
            
            # Rule-Based Chunking Configuration: H=1, M=sum, N=64
            dset_nystrom = zarr.open(zarr_path, mode='w', 
                                     shape=(n_total, H_flat, sum_Mi), 
                                     chunks=(64, 1, sum_Mi))
            
            # Feature Offsets tracking vector
            offsets = np.cumsum([0] + [int(m) for m in projection_dimension_array])

            # Process each Projection Subspace Block
            for p, Mi in enumerate(projection_dimension_array):
                Mi = int(Mi)
                print(f"Processing M_i = {Mi} ({p+1}/{len(projection_dimension_array)})")
                
                # Isolate the current slice matrix chunk
                K_M = kernel_matrices[..., :Mi, :Mi]
                
                # ==========================================================
                # --- CORE FIX: ROBUST STABILIZED SVD EVALUATION BATCH ---
                # ==========================================================
                try:
                    # Apply a tiny numerical regularization identity matrix across the batch trailing dims
                    # This prevents non-convergence due to floating-point underflow or duplicate samples
                    jitter = 1e-11 * np.eye(Mi, dtype=K_M.dtype)
                    Q, D, _ = np.linalg.svd(K_M + jitter)
                except np.linalg.LinAlgError:
                    print(f"--> Warning: Primary SVD non-convergence on M_i={Mi}. Applying robust fallback regularization...")
                    # Fallback step: Try slightly higher jitter scaling factor to pull it out of instability
                    jitter = 1e-9 * np.eye(Mi, dtype=K_M.dtype)
                    try:
                        Q, D, _ = np.linalg.svd(K_M + jitter)
                    except np.linalg.LinAlgError:
                        # Absolute emergency fallback: Loop manually across leading grid axes to isolate bad slices
                        print("--> Critical instability! Executing individual tensor-slice decomposition...")
                        orig_shape = K_M.shape
                        flat_KM = K_M.reshape(-1, Mi, Mi)
                        
                        flat_Q = np.zeros_like(flat_KM)
                        flat_D = np.zeros((flat_KM.shape[0], Mi), dtype=K_M.dtype)
                        
                        for idx in range(flat_KM.shape[0]):
                            try:
                                q_i, d_i, _ = np.linalg.svd(flat_KM[idx] + 1e-10 * np.eye(Mi))
                            except np.linalg.LinAlgError:
                                # If it still fails, use pinv/eigvals or force a soft solution
                                d_vals, q_i = np.linalg.eigh(flat_KM[idx] + 1e-8 * np.eye(Mi))
                                d_i = np.clip(d_vals, a_min=1e-12, a_max=None)
                                # Reverse columns since eigh sorts ascending and SVD sorts descending
                                d_i = d_i[::-1]
                                q_i = q_i[:, ::-1]
                            
                            flat_Q[idx] = q_i
                            flat_D[idx] = d_i
                        
                        Q = flat_Q.reshape(orig_shape)
                        D = flat_D.reshape(orig_shape[:-1])
                # ==========================================================
                
                # 2. Construct Projection Mapping Transformation Operator A
                # Clip D slightly above absolute zero to avoid dividing by 0 or inf
                D_clipped = np.clip(D, a_min=1e-12, a_max=None)
                A = (D_clipped**-0.5)[..., :, np.newaxis] * np.swapaxes(Q, -1, -2)
                
                n_step = 500 
                for n_start in range(0, n_total, n_step):
                    n_end = min(n_start + n_step, n_total)
                    n_sub = n_end - n_start
                    
                    # Target Slice Shape: (k_th, Eps, sig_len, k, n_sub, Mi)
                    K_eval_M = kernel_evaluations[..., n_start:n_end, :Mi]
                    
                    # Project: (A @ K_eval_M.T) -> Shape: (k_th, Eps, sig_len, k, Mi, n_sub)
                    proj = A @ np.swapaxes(K_eval_M, -1, -2)
                    rs_rf = proj / kappa 
                    
                    # --- STRUCTURAL ALIGNMENT PRECISION FIX ---
                    contiguous_proj = np.ascontiguousarray(rs_rf)
                    
                    # Flatten Task Axis cleanly into (H_flat, Mi, n_sub)
                    flat_features = contiguous_proj.reshape(H_flat, Mi, n_sub)
                    
                    # Shift positions to map cleanly to Zarr structure specifications: (n_sub, H_flat, Mi)
                    flat_features = flat_features.transpose(2, 0, 1) 
                    
                    # Stream chunk results directly to disk storage array
                    start_feat, end_feat = offsets[p], offsets[p+1]
                    dset_nystrom[n_start:n_end, :, start_feat:end_feat] = flat_features

        print("\nNystrom Zarr creation complete.")
        metadata = {
            'offsets': offsets,
            'H_flat_dims': (k_th, Eps, sig_len, k), 
            'n_total': n_total,
        }
        np.save(os.path.join(path_feature_maps, 'Nystrom_meta.npy'), metadata)
#offsets = np.cumsum([0] + [int(m) for m in projection_dimension_array])
#metadata = {
#    'offsets': offsets,
#    'H_flat_dims': (4, 5, 3, 1), # Updated metadata
#    'n_total': 13910,
#}
#np.save(os.path.join(path_feature_maps, 'Nystrom_meta.npy'), metadata)
# Noise Calculation for each algorithm
print("Noise Calculation")
max_train_y_array = None
if data_type == 'Synthetic':
    path_generated_data = os.path.join(path_exp, 'generated_data')
    stored_bounds = np.atleast_1d(
        np.asarray(
            np.load(os.path.join(path_generated_data, 'theoretical_y_bounds.npy')),
            dtype=float,
        )
    )
    with np.load(os.path.join(path_exp, 'experiment_setting.npz')) as setting:
        synthetic_coefficients = np.asarray(setting['coeffs'], dtype=float)
    coefficient_bound = max(
        np.sum(np.clip(synthetic_coefficients, 0, None)),
        np.sum(np.clip(-synthetic_coefficients, 0, None)),
    )
    declared_y_bound = (
        coefficient_bound
        + config.getfloat('Synthetic_Data', 'noise_level')
    )
    max_train_y_array = np.full(
        stored_bounds.shape,
        declared_y_bound,
        dtype=float,
    )
    if not np.allclose(stored_bounds, max_train_y_array):
        print(
            'Correcting legacy synthetic response bounds in memory: '
            f'stored={stored_bounds}, declared={max_train_y_array}'
        )
else:
    path_real_data = os.path.join(os.getcwd(), data_type)
    data = np.load(os.path.join(path_real_data, 'data_to_use.npy'))
    if data_type in CLASSIFICATION_DATASETS:
        class_count = len(np.unique(data[:, :sample_size, 0]))
        declared_y_bound = (
            np.sqrt(class_count / (class_count - 1))
            if class_count > 1
            else 1.0
        )
    else:
        declared_y_bound = max(
            abs(config.getfloat(data_type + '_Data', 'y_lower_bound')),
            abs(config.getfloat(data_type + '_Data', 'y_upper_bound')),
        )
    max_train_y_array = np.full(data.shape[0], declared_y_bound, dtype=float)

if not (args.exp == 36 or args.exp == 37 or args.exp == 38):
    T_array = epoch_array * sample_size # (E,)
else:
    T_array = iteration_array # (E,)

kappa_RFF = np.sqrt(2)
kappa_Nystrom = 1

log_term = np.log(sample_size * 2 / delta)

# shape: (E,)
a = 3 * sample_size * log_term / T_array 

# shape: (E,)
c_1d = np.maximum(np.sqrt(a), a)

# shape: (E, stepsize)
c = c_1d[:, None] + np.zeros((1, len(stepsize_array)))

# shape: (E, stepsize)
eta_T_sqrt = np.sqrt(stepsize_array[None, :] * T_array[:, None])

if max_train_y_array is None:
    raise ValueError("max_train_y_array is None. Please check the data generation step and make sure the max_train_y_array is saved in the experiment_setting.npz file.")

# shape: (gen_data,)
base_y_RFF = max_train_y_array * kappa_RFF

# shape: (E, stepsize, gen_data)
term_RFF = (
    base_y_RFF[None, None, :]
    + kappa_RFF* base_y_RFF[None, None, :] * eta_T_sqrt[:, :, None]
)

# shape: (gen_data,)
base_y_Nystrom = max_train_y_array * kappa_Nystrom

# shape: (E, stepsize, gen_data)
term_Nystrom = (
    base_y_Nystrom[None, None, :]
    + kappa_Nystrom* base_y_Nystrom[None, None, :] * eta_T_sqrt[:, :, None]
)

# shape: (E, stepsize)
prefactor = (
    4
    * np.exp(1)
    * stepsize_array[None, :]**2
    * T_array[:, None]
    / sample_size
    * (1 + c)
    * (1 + T_array[:, None] / sample_size * (1 + c))
)

# shape: (E, stepsize, gen_data)
L2S_RFF = prefactor[:, :, None] * term_RFF**2
L2S_Nystrom = prefactor[:, :, None] * term_Nystrom**2

# shape: (Eps,)
eps_factor = 2 * np.log(2.5 / delta) / (epsilon_array_for_learning**2)
eps_factor = np.atleast_1d(eps_factor)
eps_factor_nystrom = np.atleast_1d(
    2 * np.log(2.5 / delta)
    / (epsilon_array_for_learning_nystrom**2)
)

# shape: (E, stepsize, gen_data, Esp)
noise_level_baseline_RFF = np.sqrt(
    L2S_RFF[:, :, :, None] * eps_factor[None, None, None, :]
)

noise_level_baseline_Nystrom = np.sqrt(
    L2S_Nystrom[:, :, :, None]
    * eps_factor_nystrom[None, None, None, :]
)
config_param['Noise_Level_Baseline_RFF'] = {'shape': noise_level_baseline_RFF.shape, 'description': 'The noise level for the baseline algorithm. The shape is (E, stepsize, gen_data, Esp), where E is the number of epochs, stepsize is the number of stepsizes, gen_data is the number of generated data, and Esp is the number of epsilon values for learning.'}
config_param['Noise_Level_Baseline_Nystrom'] = {'shape': noise_level_baseline_Nystrom.shape, 'description': 'The noise level for the baseline algorithm. The shape is (E, stepsize, gen_data, Esp), where E is the number of epochs, stepsize is the number of stepsizes, gen_data is the number of generated data, and Esp is the number of epsilon values for learning.'}

if args.Wang_accountant == 1:
    alpha_max = config.getint('Tight_Composition', 'alpha_max')
    alpha_min = config.getfloat('Tight_Composition', 'alpha_min')
    alpha_len = config.getint('Tight_Composition', 'alpha_len')
    Lambda_max = config.getfloat('Tight_Composition', 'Lambda_max')
    Lambda_min = config.getfloat('Tight_Composition', 'Lambda_min')
    Lambda_len = config.getint('Tight_Composition', 'Lambda_len')
    A = alpha_len
    A_gap = int(A/10)
    E = len(epoch_array)
    B = len(batch_size_array)

    # sigma_array = np.asarray([10**x for x in np.linspace(-2, 9, num=600)]) # IMPORTANT FOR DEBUGGING: the range of Lambda_list should cover the optimal lambda for each epsilon, which can be calculated by the formula in the paper. The optimal lambda is of the order of (noise_level_baseline^2 / max_train_y_array^2)^(1/3). Therefore, the range of Lambda_list should cover the range of (noise_level_baseline^2 / max_train_y_array^2)^(1/3) for all epsilon and generated data.
    Lambda_array = 10**np.linspace(Lambda_min, Lambda_max, num=Lambda_len)
    alpha_array = 2**np.linspace(0, np.log2(alpha_max), num=alpha_len) # IMPORTANT FOR DEBUGGING: the range of alpha should cover the optimal alpha for each epsilon, which can be calculated by the formula in the paper. The optimal alpha is of the order of 1/delta, where delta is the privacy parameter. Therefore, the range of alpha should cover the range of 1/delta for all epsilon and generated data.
    alpha_array[-1] = math.floor(alpha_array[-1])
    alpha_array[0] = alpha_min
    alpha_array = np.minimum(alpha_array, math.floor(1/delta-1e-12))
    mu_candidate = np.asarray([ 2**i for i in np.linspace(0, 10, 100)]) #(mu_len,)
    S = len(Lambda_array)

    """
    import numpy as np
    from scipy.special import comb as sp_comb

    def M_term(sigma_array, max_k):
        Computes M_sigma,k for k in [0, max_k] based on Equation 44.
        M_sigma,k = sum_{l=2}^k (-1)^{k-l} * comb(k, l) * exp(2*l*(l-1)/sigma^2) + (-1)^{k-1}*(k-1)
        S = len(sigma_array)
        # result[s, k] will store M_sigma,k for the s-th sigma
        result = np.zeros((S, max_k + 1))
        
        # Base cases from the paper (page 17)
        result[:, 0] = 1.0  # M_sigma,0 = 1
        result[:, 1] = 0.0  # M_sigma,1 = 0
        
        # Reshape sigma for broadcasting: (S, 1)
        sig_sq = (sigma_array**2)[:, np.newaxis]
        
        for k in range(2, max_k + 1):
            # The constant part: (-1)^{k-1} * (k-1)
            term_const = ((-1)**(k - 1)) * (k - 1)
            
            # The summation part: l from 2 to k
            l_values = np.arange(2, k + 1)
            # Combination: comb(k, l)
            combinations = sp_comb(k, l_values)
            # Alternating sign: (-1)^{k-l}
            signs = ((-1)**(k - l_values))
            # Exponential: exp(2*l*(l-1)/sigma^2)
            # Note: 2*l*(l-1)/sigma^2 is equivalent to l*(l-1)/(sigma^2/2) in MGF
            # Inside M_term
            exponent_values = 2 * l_values * (l_values - 1) / sig_sq
            # Clip to prevent 'inf'
            exponent_values = np.clip(exponent_values, -700, 700) 

            log_term = np.log(combinations) + exponent_values
            log_term = np.clip(log_term, -700, 700)

            
            # Sum across l for each sigma
            sum_l = np.sum(signs * np.exp(log_term), axis=1)
            
            result[:, k] = term_const + sum_l
            
        return result

    # Usage for your specific configuration:
    # A is alpha_len, m is the Taylor order
    max_needed_k = alpha_max + m + 2
    M_array = M_term(sigma_array, max_needed_k) 

    def B_term(M_array, max_k):
        Computes \tilde{B}_sigma,k for k in [1, max_k] based on Equation 47.
        If k is even: \tilde{B} = M_sigma,k
        If k is odd:  \tilde{B} = (M_sigma,k-1 * M_sigma,k+1)**(1/2)
        S = M_array.shape[0]
        # result[:, k] will store \tilde{B}_sigma,k
        # We size it to max_k + 1 to keep k as the direct index
        result = np.zeros((S, max_k + 1))
        
        # We start from k=1 as per page 17 of the paper
        for k in range(1, max_k + 1):
            if k % 2 == 0:
                # Even case: B_k = M_k
                result[:, k] = M_array[:, k]
            else:
                # Odd case: B_k = sqrt(M_{k-1} * M_{k+1})
                # Ensure indices k-1 and k+1 are available in M_array
                print(k)
                print(M_array[:, k-1])
                print(M_array[:, k+1])
                log_term = np.log(np.abs(M_array[:, k-1])) + np.log(np.abs(M_array[:, k+1]))
                log_term = np.clip(log_term, -700, 700)
                result[:, k] = np.sqrt(np.exp(log_term))
                
        return result

    # Usage:
    # We need B terms up to A + m. 
    # Note: To compute B at (A+m), we need M up to (A+m+1), 
    # which is why we calculated M_term(sigma_array, A + m + 1) previously.
    max_needed_b = alpha_max + m +1
    B_array = B_term(M_array, max_needed_b)

    def F_3_term(alpha_array, M_array, B_array):
        Computes \tilde{F}_{alpha, sigma, 3} based on Equation 83 for k=3.
        Formula: (alpha-1)*alpha^2 * [ 3*sqrt(M_2 * M_4) + sum_{j=0}^3 comb(3,j) * |C_j| * \tilde{B}_3 ]
        where C_j is the product factor inside the summation.
        S = M_array.shape[0]
        A = len(alpha_array)
        
        # Factor outside: (alpha-1) * alpha^(k-1) for k=3
        # Shape: (A,)
        outer_factor = (alpha_array - 1) * (alpha_array**2)
        
        # First part of Eq 83: 3 * sqrt(M_{k-1} * M_{k+1}) for k=3 (odd case)
        # This is equivalent to 3 * B_array[:, 3]
        # Shape: (S, 1)
        term_odd_case = (3 * B_array[:, 3])[:, np.newaxis]
        
        # Second part: Summation over j from 0 to k (k=3)
        # Shape: (S, A)
        summation_term = np.zeros((S, A))
        
        for j in range(0, 4): # j = 0, 1, 2, 3
            # Product 1: prod_{l=0}^{j-1} (1 - l/alpha)
            p1 = np.ones(A)
            for l in range(0, j):
                p1 *= (1 - l / alpha_array)
                
            # Product 2: prod_{l=0}^{3-j-1} (1 + (l-1)/alpha)
            p2 = np.ones(A)
            for l in range(0, 3 - j):
                p2 *= (1 + (l - 1) / alpha_array)
                
            # C_j = | (alpha/(alpha-1)) * p1 * p2 - 1 |
            # Shape: (A,)
            c_j = np.abs((alpha_array / (alpha_array - 1)) * p1 * p2 - 1)
            
            # Add to sum: comb(3, j) * c_j * \tilde{B}_3
            # B_array[:, 3] is \tilde{B}_3. Shape: (S, A)
            summation_term += sp_comb(3, j) * c_j[np.newaxis, :] * B_array[:, 3][:, np.newaxis]
            
        # Result: outer_factor * (term_odd_case + summation_term)
        # Broadcasting (A,) across (S, A)
        result = outer_factor[np.newaxis, :] * (term_odd_case + summation_term)
        
        return result

    # Usage:
    F_3_array = F_3_term(alpha_array, M_array, B_array) # (S, A)

    import numpy as np
    from math import factorial

    def E_4_term(batch_size_array, alpha_array, B_array, sample_size): # shape: (B, S, A)
        Computes the remainder term E_tilde for m=4 based on Equation 90.
        batch_size_array: (B,)
        alpha_array: (A,)
        B_array: (S, max_k) - precomputed B_tilde values

        m = 4
        B_count = len(batch_size_array)
        S = B_array.shape[0]
        A = len(alpha_array)
        
        # Expand arrays for broadcasting: (B, S, A)
        q = (batch_size_array / sample_size)[:, np.newaxis, np.newaxis]
        alpha = alpha_array[np.newaxis, np.newaxis, :]
        
        # Precompute (1-q) factor used in multiple places
        one_minus_q = 1 - q
        
        # The term: q^m / m!
        total_remainder = np.zeros((B_count, S, A))
        
        for j in range(m + 1): # j = 0, 1, 2, 3, 4
            # prod_jk = prod_{l=0}^{j-1} |alpha - l| * prod_{l=0}^{m-j-1} (alpha + l - 1)
            # Factor 1: prod_{l=0}^{j-1} |alpha - l|
            f1 = np.ones((1, 1, A))
            for l in range(j):
                f1 *= np.abs(alpha - l)
                
            # Factor 2: prod_{l=0}^{m-j-1} (alpha + l - 1)
            f2 = np.ones((1, 1, A))
            for l in range(m - j):
                f2 *= (alpha + l - 1)
                
            # Term outside the bracket: (1-q)^{-(alpha + m - j - 1)} * comb(m, j) * f1 * f2
            outer_j = (one_minus_q ** (-(alpha + m - j - 1))) * sp_comb(m, j) * f1 * f2
            
            # Piecewise Term (K_alpha,m,j logic from Eq 90)
            k_term = np.zeros((B_count, S, A))
            
            # Case 1: alpha - j <= 0
            mask_le = (alpha_array - j <= 0)
            if np.any(mask_le):
                # (1-q)^{alpha-j} * B_m
                k_term[:, :, mask_le] = (one_minus_q ** (alpha[:, :, mask_le] - j)) * \
                                        B_array[:, m][np.newaxis, :, np.newaxis]
            
            # Case 2: alpha - j > 0
            mask_gt = ~mask_le
            if np.any(mask_gt):
                # Target array for mask_gt results
                sum_l = np.zeros((B_count, S, np.sum(mask_gt)))
                # Base starting value: B_m
                sum_l += B_array[:, m][np.newaxis, :, np.newaxis] 
                
                alpha_gt = alpha_array[mask_gt]
                ceil_alpha_j = np.ceil(alpha_gt).astype(int) - j
                max_l = int(np.max(ceil_alpha_j))
                
                for l in range(max_l + 1):
                    l_mask = (l <= ceil_alpha_j)
                    if not np.any(l_mask): continue
                    
                    # Compute coefficients only for elements satisfying l_mask
                    # Note: c represents (ceil(alpha) - j)
                    coeffs = np.array([
                        factorial(c) * factorial(m) / (factorial(c - l) * factorial(m + l)) 
                        for c in ceil_alpha_j[l_mask]
                    ])
                    
                    # Correct Broadcasting:
                    # q: (B, 1, 1)
                    # coeffs: (1, 1, subset_len)
                    # B_array: (1, S, 1)
                    term_l = (q ** l) * \
                            coeffs[np.newaxis, np.newaxis, :] * \
                            B_array[:, m + l][np.newaxis, :, np.newaxis]
                    
                    # Add back only to the columns where l_mask is True
                    sum_l[:, :, l_mask] += term_l
                    
                k_term[:, :, mask_gt] = sum_l
                
            total_remainder += outer_j * k_term
            
        return (q**m / factorial(m)) * total_remainder

    # Execution
    E_4_array = E_4_term(batch_size_array, alpha_array, B_array, sample_size) # shape: (B, S, A)

    def gamma_SGD(epoch_array, batch_array, sigma_array, alpha_array, F_3_array, E_4_array, sample_size):

        Computes the total privacy loss (epsilon) for T steps of DP-SGD.
        
        Shapes:
        epoch_array: (E,)
        batch_array: (B,)
        sigma_array: (S,)
        alpha_array: (A,)
        F_3_array:   (S, A)     <- Precomputed from F_3_term
        E_4_array:   (B, S, A)  <- Precomputed from E_4_term

        # 1. Expand parameters for 4D broadcasting: (E, B, S, A)
        # q depends on Batch size
        q = (batch_array / sample_size)[None, :, None, None] # (1, B, 1, 1)
        
        # alpha depends on Alpha array
        alpha = alpha_array[None, None, None, :]             # (1, 1, 1, A)
        
        # sigma depends on Sigma array
        sigma = sigma_array[None, None, :, None]             # (1, 1, S, 1)
        
        # T (iterations) depends on Epochs and Batch size
        # T = epochs * (N / batch_size)
        T_array = (epoch_array[:, None] * sample_size / batch_array[None, :]).astype(np.int32)
        T = T_array[:, :, np.newaxis, np.newaxis]            # (E, B, 1, 1)

        # 2. Leading Order Term (k=2) from Eq 15:
        # q^2 * alpha * (alpha - 1) * (exp(4/sigma^2) - exp(2/sigma^2))
        # Note: The paper uses q in the k=2 term as: q^2 * alpha * (alpha-1) * (...)
        # Replace the original term_k2 with:
        exp_factor = np.exp(np.clip(4 / sigma**2, -700, 700)) * (1 - np.exp(np.clip(-2 / sigma**2, -700, 700)))
        term_k2 = (q**2) * alpha * (alpha - 1) * exp_factor


        # 3. Higher Order Term (k=3): q^3 / 3! * F_3
        # F_3_array is (S, A), needs to broadcast to (1, 1, S, A)
        term_k3 = (q**3 / factorial(3)) * F_3_array[None, None, :, :]

        # 4. Remainder Term (m=4): E_4
        # E_4_array is (B, S, A), needs to broadcast to (1, B, S, A)
        term_remainder = E_4_array[None, :, :, :]

        # 5. Total Composition (Eq 15)
        # epsilon = T / (alpha - 1) * log(1 + term_k2 + term_k3 + term_remainder)
        log_argument = 1 + term_k2 + term_k3 + term_remainder
        
        # Ensure numerical stability: log(1+x) is better as np.log1p(x)
        gammas = (T / (alpha - 1)) * np.log(np.maximum(1e-20, log_argument))

        return gammas # Final shape: (E, B, S, A)
        """
    def gamma_SGD(epoch_array, batch_size_array, Lambda_array, alpha_array):
        # exp(e(1)) = Lambda_array
        alpha_ceil_array = np.ceil(alpha_array) # (A-1); from 2 to last_element
        alpha_ceil_array[0] =2
        alpha_ceil_array = np.array(alpha_ceil_array, dtype=np.int32)
        

        q_array = batch_size_array/ sample_size           # shape: (B,)
        multiplying_factor = np.exp(Lambda_array)              # shape: (S,)

        # shape: (S,)
        factor_base = np.minimum(
            2 * multiplying_factor**2 - 2,
            multiplying_factor**2
        )

        # reshape for broadcasting
        q = q_array[:, None]                         # shape: (B, 1)
        mf = multiplying_factor[None, :]                     # shape: (1, S)
        fb = factor_base[None, :]                            # shape: (1, S)
        log_q = np.log(q)
        log_mf = np.log(mf)
        log_fb = np.log(np.maximum(fb, 1e-45)) 

        D_gamma = np.zeros((len(batch_size_array), len(Lambda_array), len(alpha_ceil_array))) # (B, S, A-1)

        for i, a in enumerate(alpha_ceil_array):
            storage = np.full((len(batch_size_array), len(Lambda_array), a), -np.inf)
            storage[...,0] = 0
            storage[...,1] = np.log(2) + 2 * log_q + math.lgamma(a+1) - math.lgamma(2+1) - math.lgamma(a-2+1) + log_fb

            if a > 2:
                for j in range(3, a + 1):
                    storage[..., j-1] = np.log(2) + j*log_q+ (math.lgamma(a + 1) - math.lgamma(j + 1) - math.lgamma(a - j + 1)) + (j * (j - 1)) * log_mf
            max_term = np.max(storage, axis=-1)
            D_gamma[:, :, i] = (max_term + np.log(np.sum(np.exp(storage - max_term[..., None]), axis=-1))) / (a - 1)

        if not (args.exp == 36 or args.exp == 37 or args.exp == 38):
            T_array = np.ceil(epoch_array[:, None] / batch_size_array[None, :] *sample_size) # (E, B)
        else:
            T_array = iteration_array[:, None] # (E, 1)
        D_gamma = T_array[..., None, None] * D_gamma[None, ...] # (E, B, S, A-1)

        K_integer = D_gamma*(alpha_ceil_array-1)[None, None, None, :]# (E, B, S, A-1)
        K_integer = np.concatenate((np.zeros((len(epoch_array), len(batch_size_array), len(Lambda_array), 1)), K_integer), axis=-1) # (E, B, S, A)

        result_gamma = np.zeros((len(epoch_array), len(batch_size_array), len(Lambda_array), len(alpha_array)))
        for i_a, a in enumerate(alpha_array):
            lambda_a = a-1
            if i_a == len(alpha_array)-1:
                result_gamma[..., i_a] =  K_integer[..., i_a]
            # For a given alpha 'a', lambda is a - 1
            k_low = K_integer[..., i_a]
            k_high = K_integer[..., i_a + 1]
            # Linear interpolation of K
            K_interp = (1 - lambda_a + math.floor(lambda_a)) * k_low + (lambda_a - math.floor(lambda_a)) * k_high
            # Then convert to epsilon: eps = K / lambda
            result_gamma[..., i_a] = K_interp / lambda_a

        return result_gamma

    # (E, B, S, A)
    #gammas_SGD_array = gamma_SGD(epoch_array, batch_size_array, sigma_array, alpha_array, F_3_array, E_4_array, sample_size)
    print("Calculating Gamms of Noisy SGD")
    gammas_SGD_array = gamma_SGD(epoch_array, batch_size_array, Lambda_array, alpha_array)

    target_eps = epsilon_array_for_learning[:, None, None, None, None]
    def gamma_to_epsilon(gammas, alpha, delta):
        if np.ndim(alpha)==1:
            
            # Check condition: alpha * delta < 1
            if np.any(alpha * delta > 1):
                raise ValueError("Invalid alpha values: must satisfy alpha * delta < 1.")

            # zeta_alpha shape: (A,)
            log_zeta_alpha = -np.log(alpha) + (alpha-1) * (np.log(alpha-1) -np.log(alpha))

            # Reshape alpha and zeta_alpha to (1, ..., 1, A) to match gammas' leading dims
            # This ensures (..., A) * (..., A) operations work correctly
            alpha_reshaped = alpha.reshape((1,) * (gammas.ndim - 1) + (-1,))
            log_zeta_reshaped = log_zeta_alpha.reshape((1,) * (gammas.ndim - 1) + (-1,))

            # factor_1 calculation
            safe_gammas = np.maximum(gammas, 1e-45)
            pre_exp = np.log(alpha_reshaped - 1) + np.log(safe_gammas)
            pre_exp_clipped = np.clip(pre_exp, -700, 700)
            factor_1 = np.exp(pre_exp_clipped) - np.log(delta) + log_zeta_reshaped
            factor_1 = np.maximum(factor_1, 0)

            # factor_2 calculation
            x = np.exp(pre_exp_clipped)
            c = alpha_reshaped * delta
            # Clip x to prevent exp(x) from hitting inf
            x_clipped = np.clip(x, -700, 700)
            
            # Use x_clipped for term_small
            term_small = np.log(1+x_clipped / c)
            
            # For term_large, use the original x as it handles large values better
            # But clip the exp(-x) part to avoid underflow/overflow issues
            term_large = (
                x - np.log(c) + np.log1p(1+(c - 1.0) * np.exp(-x_clipped))
            )
            
            # If x was originally very large, factor_2 is effectively x - log(c)
            # We can handle x > 700 explicitly
            factor_2 = np.where(x < 0.1, term_small, term_large)
            factor_2 = np.where(x > 700, x - np.log(c), factor_2)


            # Result preserves (..., A)
            result = np.minimum(factor_1, factor_2)

            return result/(alpha_reshaped-1)
        elif np.ndim(alpha)==2:
            # alpha shape: (Eps, A)
            # gammas shape: (Eps, ..., A)
            alpha = np.asarray(alpha)
            
            if np.any(alpha * delta > 1):
                raise ValueError("Invalid alpha values: must satisfy alpha * delta < 1.")

            # zeta_alpha shape: (Eps, A)
            log_zeta_alpha = -np.log(alpha) + (alpha-1) * (np.log(alpha-1) -np.log(alpha))

            # We need to reshape alpha/zeta from (Eps, A) to (Eps, 1, 1, ..., A)
            # The number of 1s in the middle is gammas.ndim - 2
            new_shape = (alpha.shape[0],) + (1,) * (gammas.ndim - 2) + (alpha.shape[1],)
            
            alpha_reshaped = alpha.reshape(new_shape)
            log_zeta_reshaped = log_zeta_alpha.reshape(new_shape)

            # factor_1 calculation
            factor_1 = (alpha_reshaped - 1) * gammas - np.log(delta) + log_zeta_reshaped
            factor_1 = np.maximum(factor_1, 0)

            # factor_2 calculation
            x = (alpha_reshaped - 1) * gammas
            c = alpha_reshaped * delta
            # Clip x to prevent exp(x) from hitting inf
            x_clipped = np.clip(x, -700, 700)
            
            # Use x_clipped for term_small
            term_small = np.log(1+x_clipped / c)
            
            # For term_large, use the original x as it handles large values better
            # But clip the exp(-x) part to avoid underflow/overflow issues
            term_large = (
                x - np.log(c) + np.log1p(1+(c - 1.0) * np.exp(-x_clipped))
            )
            
            # If x was originally very large, factor_2 is effectively x - log(c)
            # We can handle x > 700 explicitly
            factor_2 = np.where(x < 0.1, term_small, term_large)
            factor_2 = np.where(x > 700, x - np.log(c), factor_2)


            # Result preserves (..., A)
            result = np.minimum(factor_1, factor_2)/(alpha_reshaped-1)

            return result

    print("Changing Gamma to Epsilon")######@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
    # (E, B, S, A)
    epsilon_SGD_array = gamma_to_epsilon(gammas_SGD_array, alpha_array, delta)

    # 2. Add Eps_L dimension to SGD array for comparison: (1, E, B, S)
    # feasible_mask shape: (Eps_L, E, B, S, A)
    feasible_mask = epsilon_SGD_array[None, ...] <= target_eps

    # For every RDP order, select the largest Lambda that still satisfies the
    # target (epsilon, delta) budget.  Lambda is increasing along axis 3, and
    # a larger Lambda means less Gaussian noise.
    S_len = feasible_mask.shape[3]
    last_indices_reversed = np.argmax(np.flip(feasible_mask, axis=3), axis=3)
    selected_Lambda_indices = (S_len - 1) - last_indices_reversed

    # np.argmax returns zero even when an entire slice is False.  Track those
    # slices explicitly so an infeasible RDP order can never be selected.
    feasible_for_alpha = np.any(feasible_mask, axis=3)
    feasible_for_configuration = np.any(feasible_for_alpha, axis=-1)
    if not np.all(feasible_for_configuration):
        bad_coordinates = np.argwhere(~feasible_for_configuration)
        raise ValueError(
            "The Wang-accountant Lambda grid has no feasible value for "
            f"{len(bad_coordinates)} (epsilon, epoch, batch) configurations."
        )

    # Map indices back to Lambda values.  Infeasible alpha slices are -inf so
    # the maximization over alpha below ignores them.
    selected_Lambda_array = Lambda_array[selected_Lambda_indices]
    selected_Lambda_array = np.where(
        feasible_for_alpha,
        selected_Lambda_array,
        -np.inf,
    )

    # 1. Create index arrays for broadcasting
    # E_idx: (1, E, 1, 1), B_idx: (1, 1, B, 1), A_idx: (1, 1, 1, A)
    # These allow NumPy to select the correct slice for every epsilon in selected_Lambda_indices
    E_idx = np.arange(len(epoch_array))[None, :, None, None]
    B_idx = np.arange(len(batch_size_array))[None, None, :, None]
    A_idx = np.arange(len(alpha_array))[None, None, None, :]

    # Extract the converted epsilon achieved by each alpha at its selected
    # Lambda.  This is only a post-selection verification diagnostic.
    # epsilon_SGD_array: (E, B, Lambda, A)
    # selected_Lambda_indices: (Eps_L, E, B, A)
    # Result shape: (Eps_L, E, B, A)
    selected_epsilon_array = epsilon_SGD_array[
        E_idx,
        B_idx,
        selected_Lambda_indices,
        A_idx,
    ]
    """
    # 3. Final reduction to find the maximum across Epoch (axis 1) and Batch (axis 2)
    # Resulting 'uniform_gammas_SGD_array' shape: (Eps_L, A)
    uniform_gammas_SGD_array = np.max(temp_all, axis=(1, 2))

    print(f"Smallest \'worst-case\' uniform gamma of Noisy SGD: {np.min(uniform_gammas_SGD_array, axis=(-1))}")

    best_epsilon_array = np.min(uniform_gammas_SGD_array, axis=-1) # (Esp)
    best_alpha_indices = np.argmin(uniform_gammas_SGD_array, axis=-1) # (Esp)
    best_alpha = alpha_array[best_alpha_indices]

    print(f"Minimum of the best alpha: {np.min(best_alpha)}")
    print(f"Average of the best alpha: {np.mean(best_alpha)}")
    print(f"Maximum of the best alpha: {np.max(best_alpha)}")

    print(f"The gamma by alpha under worst budget {[f"{i:.2e}" for i in uniform_gammas_SGD_array[0,:]][::A_gap]}")

    print("Calculating Noisy SGD with hyperparameter tuning")######@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@

    # 1. Calculate the 'ceiling' (max allowed epsilon_hat) for each alpha
    # Shape: (1, A)
    limit_per_alpha = np.log(1 + 1 / (alpha_array - 1)).reshape(1, -1)

    # 2. Broadcast to match (Esp, A)
    # target_limit shape: (Esp, A)
    target_limit = np.broadcast_to(limit_per_alpha, uniform_gammas_SGD_array.shape)

    # 3. Create the feasibility mask
    # Condition: RDP (gamma) must be strictly less than the ceiling
    alpha_correction_mask = uniform_gammas_SGD_array < target_limit

    # Print diagnostic info for the first and last budget targets
    print(f"Max valid alpha (Esp[0]): {np.max(alpha_array[alpha_correction_mask[0, :]], initial=0)}")
    print(f"Max valid alpha (Esp[-1]): {np.max(alpha_array[alpha_correction_mask[-1, :]], initial=0)}")

    #print(target_limit)
    #print(uniform_gammas_SGD_array)

    # 4. Define epsilon_hat for the conversion
    # We choose epsilon_hat to be slightly below the limit but above gamma.
    # A common stable choice is the midpoint or a 99% approach:
    selected_epsilon_hat = np.where(
        alpha_correction_mask,
        (uniform_gammas_SGD_array*10 + target_limit) / 11, # Midpoint is stable
        np.inf # Invalidate others
    )

    # 5. Calculate new_best_delta using selected_epsilon_hat
    # Use your existing formula logic but with the 'selected_epsilon_hat' 
    # instead of a fixed epsilon_diff.


    epilson_diff = uniform_gammas_SGD_array-selected_epsilon_hat # (Esp, A)
    reshaped_alpha_array = alpha_array.reshape((1,) * (uniform_gammas_SGD_array.ndim - 1)+(alpha_array.shape[0],)) # (Esp, A)

    # (..., A) = gammas_array
    pre_exp_temp = (reshaped_alpha_array-1)*epilson_diff - np.log(reshaped_alpha_array) + (reshaped_alpha_array-1)+np.log(reshaped_alpha_array-1) -np.log(reshaped_alpha_array)
    pre_exp_temp_clipped = np.clip(pre_exp_temp, -700, 700)
    new_best_delta = np.exp(pre_exp_temp_clipped)
    new_best_delta = np.where(alpha_correction_mask,new_best_delta, np.inf)


    mu_reshaped_array = mu_candidate.reshape((1,) * (new_best_delta.ndim)+(mu_candidate.shape[0],))
    uniform_gammas_SGD_array_reshaped = uniform_gammas_SGD_array[..., None]


    # (Esp, A, mu_len)
    new_gammas_SGD_array = uniform_gammas_SGD_array_reshaped + mu_reshaped_array * new_best_delta[..., None] + np.log(mu_reshaped_array)/(reshaped_alpha_array[..., None] -1)
    new_gammas_SGD_array = np.swapaxes(new_gammas_SGD_array, -1, -2) # (Esp, mu_len, A)


    print(f"Is all new_gamma_SGD valid? {np.all(new_gammas_SGD_array>0)}")

    if not np.all(new_gammas_SGD_array>0):
        print(f"Is new_gamma_SGD non-negative? {np.all(new_gammas_SGD_array>=0)}")
        if np.all(new_gammas_SGD_array>=0):
            new_gammas_SGD_array = np.maximum(new_gammas_SGD_array, 1e-12)
        else:
            print(new_gammas_SGD_array[new_gammas_SGD_array<=0])
            raise ValueError

    print(f"Smallest \'worst-case\' new gamma of Noisy SGD: {np.min(new_gammas_SGD_array, axis=(1, 2))}")

    best_epsilon_array = np.min(new_gammas_SGD_array, axis=-1) # (Esp, mu_len)
    best_alpha_indices = np.argmin(new_gammas_SGD_array, axis=-1) # (Esp, mu_len)
    best_alpha = alpha_array[best_alpha_indices]

    print(f"Minimum of the best alpha: {np.min(best_alpha)}")
    print(f"Average of the best alpha: {np.mean(best_alpha)}")
    print(f"Maximum of the best alpha: {np.max(best_alpha)}")

    print(f"The gamma by alpha under worst budget {[f"{i:.2e}" for i in np.min(new_gammas_SGD_array, axis=(1))[0,:]][::A_gap]}")

    mu_len = len(best_epsilon_array [0, :])
    mu_gap = int(mu_len/10)

    print([f"{i:.2e}" for i in best_epsilon_array [0,:]][::mu_gap])
    """

    # The accountant is minimized over alpha.  Since every alpha slice above
    # has already been inverted to its own largest feasible Lambda, the global
    # optimum is the largest Lambda attainable by any feasible alpha—not the
    # alpha with the smallest raw RDP value at different Lambda values.
    best_alpha_indices = np.argmax(selected_Lambda_array, axis=-1)
    best_alpha = alpha_array[best_alpha_indices]

    achieved_epsilon = np.take_along_axis(
        selected_epsilon_array,
        best_alpha_indices[..., None],
        axis=-1,
    ).squeeze(axis=-1)
    target_eps_3d = epsilon_array_for_learning[:, None, None]
    epsilon_tolerance = 1e-12 * np.maximum(1.0, target_eps_3d)
    if np.any(achieved_epsilon > target_eps_3d + epsilon_tolerance):
        raise ValueError(
            "Wang-accountant inversion selected a Lambda outside the target "
            "privacy budget."
        )

    print(
        "Largest achieved epsilon by target: "
        f"{np.max(achieved_epsilon, axis=(1, 2))}"
    )

    print(f"Minimum of the best alpha: {np.min(best_alpha)}")
    print(f"Average of the best alpha: {np.mean(best_alpha)}")
    print(f"Maximum of the best alpha: {np.max(best_alpha)}")

    print(
        "Achieved epsilon by target: "
        f"{[f'{value:.2e}' for value in np.max(achieved_epsilon, axis=(1, 2))]}"
    )

    #mu_len = len(best_epsilon_array[0, :])
    #mu_gap = int(mu_len/10)

    #print([f"{i:.2e}" for i in best_epsilon_array [0,:]][::mu_gap])
    """
    final_mu_array = np.zeros(Esp)
    final_alpha_array = np.zeros(Esp)
    best_uniform_alpha_indices = np.zeros(Esp, dtype=int)
    final_Lambda_array = np.zeros((Esp, E, B))
    # (Esp, mu_len) : best_epsilon_array
    for m, epsilon in enumerate(epsilon_array):
        valid_mu = best_epsilon_array[m, :] <= epsilon

        if not valid_mu.any():
            
            max_attained = np.max(best_epsilon_array[m, :])
            raise ValueError(
                f"Budget epsilon={epsilon} is too tight. "
                f"No (mu) pair works"
                f"Smallest 'worst-case' epsilon available is {max_attained:.4f}"
            )
        mu_len = len(best_epsilon_array[0,:])
        last_inx_reversed = np.argmax(np.flip(valid_mu))
        selected_Mu_inx = (mu_len - 1) - last_inx_reversed
        final_mu_array[m] = mu_candidate[selected_Mu_inx]
        best_uniform_alpha_indices[m] = best_alpha_indices[m, selected_Mu_inx]

    best_uniform_alpha_array = alpha_array[best_uniform_alpha_indices[:, None]]
    alpha_idx_4d = best_uniform_alpha_indices.reshape(Esp, 1, 1, 1)
    # Resulting shape after squeeze: (Esp, E, B)
    final_Lambda_array = np.take_along_axis(
        selected_Lambda_array, 
        alpha_idx_4d, 
        axis=3
    ).squeeze(axis=3)
    """
    # (Eps, E, B, A)
    alpha_idx_4d = best_alpha_indices.reshape(Esp, E, B, 1)
    final_Lambda_array = np.take_along_axis(
        selected_Lambda_array, 
        alpha_idx_4d, 
        axis=3
    ).squeeze(axis=3)
    # 3. Transpose to move Esp to the end: (E, B, Esp)
    final_Lambda_array = final_Lambda_array.transpose(1, 2, 0)

    # 4. Noise calculation: (E, B, G, Esp)
    # Ensure gradient_clip is aligned to axis 2
    noise_level_NoisySGD = np.sqrt(
        2 * gradient_clip_array[None, None, :, None]**2 / 
        (final_Lambda_array[:, :, None, :] * batch_size_array[None, :, None, None]**2)
    )
    #config_param['Mu_Noisy_SGD'] = {'mu': final_mu_array}
    best_alpha = np.atleast_3d(best_alpha)
    if best_alpha.shape[0] !=1:
        config_param['alpha_Noisy_SGD'] = {
            'alpha_min': list(np.min(best_alpha, axis=(-2, -1)).squeeze()),
            'alpha_mean': list(np.mean(best_alpha, axis=(-2, -1)).squeeze()),
            'alpha_max': list(np.max(best_alpha, axis=(-2, -1)).squeeze())
                                        }

    #print(f"mu final: {final_mu_array}")
    #print(f"alpha final: {list(best_uniform_alpha_array.squeeze())}")

    """
    def epsilon_to_gamma(epsilon_array, alpha_array, delta): # (Esp, alpha)
        if np.any(alpha_array*delta) >1:
            raise ValueError("np.any(alpha_array*delta) >1")
        # alpha_array (Esp, alpha)
        zeta_alpha = (1 / alpha_array) * (1 - 1 / alpha_array) ** (alpha_array - 1)   # shape: (Esp, A)
        epsilon_array =epsilon_array[:, None]
        g_term = epsilon_array - 1/ (alpha_array -1) * np.log(zeta_alpha/delta)
        f_term = epsilon_array + 1/ (alpha_array -1) * np.log((np.exp(epsilon_array) - alpha_array*delta)*((delta-1)/(delta- np.exp(epsilon_array)))**alpha_array+alpha_array*delta)
        result = np.maximum(f_term, g_term)
        return result

    common_largest_gamma = 1+1/(np.exp(epsilon_array_for_learning)-1)

    common_alpha_array = (1+1e-10) + (np.minimum(common_largest_gamma[:, None], math.floor(1/delta))-1+1e-10)/alpha_len*np.linspace(0, 1, num=alpha_len) # (Esp, A)

    common_gammas_array = epsilon_to_gamma(epsilon_array_for_learning, common_alpha_array, delta) # (Esp, A)
    common_gammas_array_reshaped = common_gammas_array[:, None, :]

    nystrom_largest_gamma = 1+1/(np.exp(epsilon_array_for_learning_nystrom)-1)

    nystrom_alpha_array = (1+1e-10) + (np.minimum(nystrom_largest_gamma[:, None], math.floor(1/delta))-1+1e-10)/alpha_len*np.linspace(0, 1, num=alpha_len)  # (Esp, A)

    nystrom_gammas_array = epsilon_to_gamma(epsilon_array_for_learning_nystrom, nystrom_alpha_array, delta) # (Esp, A)
    nystrom_gammas_array_reshaped = nystrom_gammas_array[:, None, :]

    mu_reshaped_array = mu_candidate.reshape((1,) * (common_gammas_array.ndim -1)+(mu_candidate.shape[0],) +(1,)) # (Esp, A, mu_len)
    new_common_gammas_array = common_gammas_array_reshaped + mu_reshaped_array * delta + np.log(mu_reshaped_array)/(common_alpha_array[:, None, :] -1)


    common_epsilon_array = gamma_to_epsilon(new_common_gammas_array, common_alpha_array, delta) # (Esp, mu_len, A)
    common_epsilon_array = np.min(common_epsilon_array, axis=-1) # (Esp, mu_len)

    common_mu_array = np.zeros((Esp,))
    for i, epsilon in enumerate(epsilon_array):
        idx = (common_epsilon_array[i, :] <= epsilon)
        common_mu_array[i] = np.max(mu_candidate[idx])

    mu_reshaped_array = mu_candidate.reshape((1,) * (nystrom_gammas_array.ndim-1)+(mu_candidate.shape[0],)+(1,)) # (Esp, mu_len, A)
    new_nystrom_gammas_array = nystrom_gammas_array_reshaped + mu_reshaped_array * delta + np.log(mu_reshaped_array)/(nystrom_alpha_array[:, None, :]  -1)

    nystrom_epsilon_array = gamma_to_epsilon(new_nystrom_gammas_array, nystrom_alpha_array, delta) # (Esp, mu_len, A)
    nystrom_epsilon_array = np.min(nystrom_epsilon_array, axis=-1) # (Esp, mu_len)

    nystrom_mu_array = np.zeros((Esp,))
    for i, epsilon in enumerate(epsilon_array*nystrom_budget):
        idx = (nystrom_epsilon_array[i, :] <= epsilon)
        nystrom_mu_array[i] = np.max(mu_candidate[idx])

    config_param['Mu_Nystrom'] = {'mu': nystrom_mu_array}
    config_param['Mu_General'] = {'mu': common_mu_array}
    """
else:
    print("No Wang's Accounting")
    if args.exp in (36, 37, 38):
        noise_level_NoisySGD = gaussian_noise_from_fixed_iterations(
            iteration_array,
            batch_size_array,
            gradient_clip_array,
            epsilon_array_for_learning,
            delta=delta,
            sample_size=sample_size,
        )
    else:
        noise_level_NoisySGD = gaussian_noise_from_epochs(
            epoch_array,
            batch_size_array,
            gradient_clip_array,
            epsilon_array_for_learning,
            delta=delta,
            sample_size=sample_size,
        )

validate_noise_grid(noise_level_NoisySGD, epsilon_array_for_learning)
# shape: (Epsilon,)
noise_base_rp = 2*(1+np.sqrt(2*np.log(4/delta)))/epsilon_array_for_learning/sample_size 
noise_base_rff = 2*(1+np.sqrt(2*np.log(2/delta)))/epsilon_array_for_learning/sample_size 
noise_base_nystrom = 2*(1+np.sqrt(2*np.log(2/delta)))/epsilon_array_for_learning_nystrom/sample_size 
# shape: (Projection_dim,)
c = np.log(8/delta)/projection_dimension_array 
# shape: (Projection_dim,)
max_z = np.sqrt(1+2*np.sqrt(c)+2*c) 
# shape: (Epsilon, Projection_dim)
noise_level1_ClosedFrom_RP = 2*kappa**2*max_z[None, :] * max_z[None, :] * noise_base_rp[:, None]
# shape: (Epsilon, gen_data, Projection_dim)
noise_level2_ClosedFrom_RP = 2*kappa*max_train_y_array[None, :, None] * max_z[None, None, :] * noise_base_rp[:, None, None]

# shape: (Epsilon)
noise_level1_ClosedFrom_RFF = 2 * noise_base_rff[:, None]
# shape: (Epsilon, gen_data)
noise_level2_ClosedFrom_RFF = np.sqrt(2) *max_train_y_array[None, :]  * noise_base_rff[:, None]

# shape: (Epsilon)
noise_level1_ClosedFrom_Nystrom = 1 * noise_base_nystrom[:, None]
# shape: (Epsilon, gen_data)
noise_level2_ClosedFrom_Nystrom = 1 *max_train_y_array[None, :]  * noise_base_nystrom[:, None]

noise_base_rp = 1 * np.sqrt( 1+ 2*np.sqrt(np.log(4/delta)/projection_dimension_array) + 2*np.log(4/delta)/projection_dimension_array ) # shape: (Projection_dim,)
noise_base_rff = np.sqrt(2)
noise_base_nystrom = np.sqrt(1)

# We should multiple Lipschitz parameter in training phaze (DP_keneral_learning.py)
noise_level_ObjPert_RP = np.sqrt(4* noise_base_rp[None, :]**2*(2 * np.log(4/delta)+epsilon_array_for_learning[:, None])/epsilon_array_for_learning[:, None]**2/sample_size**2) # shape: (Epsilon, Projection_dim)
noise_level_ObjPert_RFF = np.sqrt(4* noise_base_rff**2*(2 * np.log(2/delta)+epsilon_array_for_learning)/epsilon_array_for_learning**2/sample_size**2) # shape: (Epsilon,)
noise_level_ObjPert_Nystrom = np.sqrt(4* noise_base_nystrom**2*(2 * np.log(2/delta)+epsilon_array_for_learning_nystrom)/epsilon_array_for_learning_nystrom**2/sample_size**2) # shape: (Epsilon,)

config_param['Noise_Level_Noisy_SGD_RFF'] = {'shape': noise_level_NoisySGD.shape, 'description': 'The noise level for the Noisy_SGD algorithm. The shape is (E, B, G, M), where E is the number of epochs, B is the number of batch sizes, G is the number of gradient clip values, and M is the number of epsilon values for learning.'}
config_param['Noise_Level1_ClosedForm_RP'] = {'shape': noise_level1_ClosedFrom_RP.shape, 'description': 'The noise level 1 for the Closed-Form algorithm with Random Projection. The shape is (Epsilon, Projection_dim), where Epsilon is the number of epsilon values for learning, and Projection_dim is the number of projection dimensions.'}
config_param['Noise_Level2_ClosedForm_RP'] = {'shape': noise_level2_ClosedFrom_RP.shape, 'description': 'The noise level 2 for the Closed-Form algorithm with Random Projection. The shape is (Epsilon, gen_data, Projection_dim), where Epsilon is the number of epsilon values for learning, gen_data is the number of generated data, and Projection_dim is the number of projection dimensions.'}
config_param['Noise_Level1_ClosedForm_Nystrom'] = {'shape': noise_level1_ClosedFrom_Nystrom.shape, 'description': 'The noise level 1 for the Closed-Form algorithm with Nystrom approximation. The shape is (Epsilon, gen_data), where Epsilon is the number of epsilon values for learning, and gen_data is the number of generated data.'}
config_param['Noise_Level2_ClosedForm_Nystrom'] = {'shape': noise_level2_ClosedFrom_Nystrom.shape, 'description': 'The noise level 2 for the Closed-Form algorithm with Nystrom approximation. The shape is (Epsilon, gen_data), where Epsilon is the number of epsilon values for learning, and gen_data is the number of generated data.'}
config_param['Noise_Level1_ClosedForm_RFF'] = {'shape': noise_level1_ClosedFrom_RFF.shape, 'description': 'The noise level 1 for the Closed-Form algorithm with Random Fourier Features. The shape is (Epsilon,), where Epsilon is the number of epsilon values for learning.'}
config_param['Noise_Level2_ClosedForm_RFF'] = {'shape': noise_level2_ClosedFrom_RFF.shape, 'description': 'The noise level 2 for the Closed-Form algorithm with Random Fourier Features. The shape is (Epsilon, gen_data), where Epsilon is the number of epsilon values for learning, and gen_data is the number of generated data.'}
config_param['Noise_level_ObjectivePert_RFF'] = {'shape': noise_level_ObjPert_RFF.shape, 'description': 'The noise level for the Objective Perturbation algorithm with Random Fourier Features. The shape is (Epsilon,), where Epsilon is the number of epsilon values for learning.'}
config_param['Noise_level_ObjectivePert_RP'] = {'shape': noise_level_ObjPert_RP.shape, 'description': 'The noise level for the Objective Perturbation algorithm with Random Projection. The shape is (Epsilon, Projection_dim), where Epsilon is the number of epsilon values for learning, and Projection_dim is the number of projection dimensions.'}
config_param['Noise_level_ObjectivePert_Nystrom'] = {'shape': noise_level_ObjPert_Nystrom.shape, 'description': 'The noise level for the Objective Perturbation algorithm with Nystrom approximation. The shape is (Epsilon,), where Epsilon is the number of epsilon values for learning.'}
config_param['Sensitivity_ObjectivePert_RFF'] = {'shape': noise_base_rff.shape, 'description': 'The sensitivity for the Objective Perturbation algorithm with Random Fourier Features.'}
config_param['Sensitivity_ObjectivePert_RP'] = {'shape': noise_base_rp.shape, 'description': 'The sensitivity for the Objective Perturbation algorithm with Random Projection. The shape is (Projection_dim,), where Projection_dim is the number of projection dimensions.'}
config_param['Sensitivity_ObjectivePert_Nystrom'] = {'shape': noise_base_nystrom.shape, 'description': 'The sensitivity for the Objective Perturbation algorithm with Nystrom approximation.'}

with open(os.path.join(path_param_generation, "parameter_info.ini"), 'w') as configfile:
    config_param.write(configfile)

np.savez(os.path.join(path_param_generation, "noise_level.npz"), noise_level_baseline_RFF=noise_level_baseline_RFF,
         noise_level_baseline_Nystrom = noise_level_baseline_Nystrom, noise_level_NoisySGD_RFF=noise_level_NoisySGD,
          noise_level1_ClosedFrom_RP=noise_level1_ClosedFrom_RP, noise_level2_ClosedFrom_RP=noise_level2_ClosedFrom_RP,
            noise_level1_ClosedFrom_RFF=noise_level1_ClosedFrom_RFF, noise_level2_ClosedFrom_RFF=noise_level2_ClosedFrom_RFF,
            noise_level1_ClosedFrom_Nystrom = noise_level1_ClosedFrom_Nystrom, noise_level2_ClosedFrom_Nystrom=noise_level2_ClosedFrom_Nystrom,
            noise_level_ObjPert_RP=noise_level_ObjPert_RP, noise_level_ObjPert_RFF=noise_level_ObjPert_RFF, noise_level_ObjPert_Nystrom=noise_level_ObjPert_Nystrom)
np.savez(os.path.join(path_param_generation, "sensitivity.npz"), RFF=noise_base_rff, RP=noise_base_rp, Nystrom=noise_base_nystrom)
#np.savez(os.path.join(path_param_generation, "mu.npz"), Mu_Noisy_SGD = final_mu_array, Mu_Nystrom =nystrom_mu_array, Mu_General = common_mu_array)
"""
realdata = str(config.get('General', 'realdata'))

if realdata == 'no':
    # Accessing values
    sample_size = config.getint('General', 'sample_size')
    delta = config.getfloat('General', 'delta')
    data_dimension = config.getint('General', 'data_dimension')
    kernel_bandwidth = config.getfloat('General', 'kernel_bandwidth')
    kernel_type = config.get('General', 'kernel_type')
    number_of_coefficients = config.getint('General', 'number_of_coefficients')
    noise_level = config.getfloat('General', 'noise_level')
    max_rff_features = config.getint('General', 'max_rff_features')
    random_seed = config.getint('General', 'random_seed')
    if kernel_type.upper() == 'RBF':
        kappa = config.getfloat('RBF_Kernel', 'kappa')

    generated_data_num = config.getint('Generation', 'generated_data_num')
else: 
    sample_size = config.getint('General', 'train_sample_size')
    delta = config.getfloat('General', 'delta')
    data_dimension = config.getint('General', 'number_of_feature')
    max_rff_features = config.getint('General', 'max_rff_features')
    kernel_type = config.get('General', 'kernel_type')
    random_seed = config.getint('General', 'random_seed')
    if kernel_type.upper() == 'RBF':
        kappa = config.getfloat('RBF_Kernel', 'kappa')
    kernel_bandwidth_list_str = config.get('General', 'kernel_bandwidth_list')
    kernel_bandwidth_list = ast.literal_eval(kernel_bandwidth_list_str)
    generated_data_num = 1
    np.save(os.path.join(path_param_generation, 'kernel_bandwidth_list.npy'), np.asarray(kernel_bandwidth_list))
eta_list = 10 ** np.linspace(
        np.log10(float(eval(args.stepsize_start))),
        np.log10(float(eval(args.stepsize_end))),
        num=int(args.stepsize_length)
    )
if (args.projection_dim_start ==1 and args.projection_dim_end % 10 == 0 and args.projection_dim_length % 10 == 1 ):
    projection_dim_list = np.asarray([int(x) for x in np.linspace(
                args.projection_dim_start-1,
                args.projection_dim_end,
                num=int(args.projection_dim_length)
            )])
    projection_dim_list[0] = 1
else:
    projection_dim_list = np.asarray([int(x) for x in np.linspace(
            args.projection_dim_start,
            args.projection_dim_end,
            num=int(args.projection_dim_length)
        )])

if args.algo_type == 'Baseline':



    if realdata == 'no':
        # Read all max_y values once
        max_y_list = np.empty(generated_data_num, dtype=float)
        for k in range(generated_data_num):
            path_data = os.path.join(path, f"generated_data_{k+1}", "dataset_info.ini")
            config_data = configparser.ConfigParser()
            config_data.read(path_data)
            max_y_list[k] = config_data.getfloat("Details", "y_max")
    else:
        real_data_path = os.path.join(os.getcwd(), realdata)
        data_path = os.path.join(real_data_path, 'data_in_use.h5')
        with h5py.File(data_path, 'r') as f:
            y_dataset = f['y']
            n_samples = y_dataset.shape[0]
            block_size = 50000
            
            # Initialize with the first element
            current_max = y_dataset[0]
            
            # Iterate through the rest of the dataset in chunks
            for i in range(0, n_samples, block_size):
                end = min(i + block_size, n_samples)
                chunk = y_dataset[i:end]
                
                # Update the running maximum
                chunk_max = np.max(chunk)
                if chunk_max > current_max:
                    current_max = chunk_max
        max_y_list = np.asarray([current_max])


    # Shapes:
    # T_list         : (T,)
    # eta_list       : (E,)
    # max_y_list     : (G,)
    # epsilon_list   : (P,)

    config_data = configparser.ConfigParser()
    config_data['EPSILON'] = {'epsilon_list': epsilon_list}
    config_data['SUMMARY'] = {'T_start': args.epoch_start, 'T_end': args.epoch_end, 'T_length': args.epoch_length, 'eta_start': args.stepsize_start, 'eta_end': args.stepsize_end, 'eta_length': args.stepsize_length, 'projection_dim_start': args.projection_dim_start, 'projection_dim_end': args.projection_dim_end, 'projection_dim_length': args.projection_dim_length, 'average_type': 'last'}
    config_data['DETAIL'] = {'T_list': T_list, 'eta_list': eta_list, 'projection_dim_list': projection_dim_list}
    config_data['SIZE'] = {'generated_data_num': generated_data_num}
    config_data['CONSTRAINT'] = {'max_eta': 1/kappa**2/(np.log(max(T_list))+1)}
    config_data['Noise_Shape_Meaning'] = {'noise_level': 'shape (T, E, G, P) where T is epoch*sampleszie, E is stepsize, G is generated data, P is epsilon'}
    config_data['THE_LAST_NOISE_LEVEL']= {'numpy_size': noise_level_baseline[:, :, :, -1].shape, 'noise_level_range': (np.min(noise_level_baseline[:, :, :, -1]), np.max(noise_level_baseline[:, :, :, -1])), 'noise_level_mean': np.mean(noise_level_baseline[:, :, :, -1]), 'noise_level_std': np.std(noise_level_baseline[:, :, :, -1])}
    config_data['THE_FIRST_NOISE_LEVEL']={'numpy_size': noise_level_baseline[:, :, :, 0].shape, 'noise_level_range': (np.min(noise_level_baseline[:, :, :,  0]), np.max(noise_level_baseline[:, :, :, 0])), 'noise_level_mean': np.mean(noise_level_baseline[:, :, :, 0]), 'noise_level_std': np.std(noise_level_baseline[:, :, :, 0])}
    with open(os.path.join(path_param, "parameter_info.ini"), 'w') as configfile:
        config_data.write(configfile)
elif args.algo_type == 'Noisy_SGD':
    batch_list = (2 ** np.linspace(
    np.log2(args.batch_size_start),
    np.log2(args.batch_size_end),
    num=int(args.batch_size_length)
    )).astype(int)

    if (args.epoch_start ==1 and args.epoch_end % 10 == 0 and args.epoch_length % 10 == 1 ):
        epoch_list = np.linspace(
        args.epoch_start-1,
        args.epoch_end,
        num=int(args.epoch_length)
        ).astype(int)
        epoch_list[0] = 1
    else:
        epoch_list = np.asarray([int(10**i) for i in np.linspace(
        np.log10(args.epoch_start),
        np.log10(args.epoch_end),
        num=int(args.epoch_length)
        )])

    parameter_clip_list = 10 ** np.linspace(
        np.log10(args.parameter_clip_start),
        np.log10(args.parameter_clip_end),
        num=int(args.parameter_clip_length)
    )
    max_y_list = np.empty(generated_data_num, dtype=float)
    for k in range(generated_data_num):
        path_data = os.path.join(path, f"generated_data_{k+1}", "dataset_info.ini")
        config_data = configparser.ConfigParser()
        config_data.read(path_data)
        max_y_list[k] = config_data.getfloat("Details", "y_max")
    #y_clip_list = 10 ** np.linspace(
    #    np.log10(args.y_clip_start),
    #    np.log10(args.y_clip_end),
    #    num=int(args.y_clip_length)
    #)
    epsilon_list = np.asarray(epsilon_list)

    # L shape: (P, G)
    L = 2 * kappa * (
        max_y_list[None, :] + parameter_clip_list[:, None] * kappa
    )

    # factor shape: (E, B)
    epoch_batch_factor = (
        epoch_list[:, None] * sample_size / batch_list[None, :]
    )

    # epsilon factor shape: (M,)
    epsilon_factor = np.log(1 / delta) / (epsilon_list ** 2) / (sample_size**2)

    # noise_level shape: (E, B, P, G, M)
    noise_level = np.sqrt(
        8
        * (epoch_batch_factor[:, :, None, None, None])
        * (L[None, None, :, :, None] ** 2)
        * (epsilon_factor[None, None, None, None, :])
    )
    np.save(os.path.join(path_param, 'epsilon_list.npy'), np.array(epsilon_list))
    np.save(os.path.join(path_param, 'Projection_dim_list.npy'), np.array(projection_dim_list))
    np.save(os.path.join(path_param, 'epoch_list.npy'), np.array(epoch_list))
    np.save(os.path.join(path_param, 'batch_list.npy'), np.array(batch_list))
    np.save(os.path.join(path_param, 'eta_list.npy'), np.array(eta_list))
    np.save(os.path.join(path_param, 'parameter_clip_list.npy'), np.array(parameter_clip_list))
    #np.save(os.path.join(path_param, 'y_clip_list.npy'), np.array(y_clip_list))
    np.save(os.path.join(path_param, 'noise_level.npy'), noise_level)
    config_data = configparser.ConfigParser()
    config_data['EPSILON'] = {'epsilon_list': epsilon_list}
    config_data['SUMMARY'] = {'epoch_start': args.epoch_start, 'epoch_end': args.epoch_end, 'epoch_length': args.epoch_length, 'stepsize_start': args.stepsize_start, 'stepsize_end': args.stepsize_end, 'stepsize_length': args.stepsize_length, 'batch_size_start': args.batch_size_start, 'batch_size_end': args.batch_size_end, 'batch_size_length': args.batch_size_length, 'parameter_clip_start': args.parameter_clip_start, 'parameter_clip_end': args.parameter_clip_end, 'parameter_clip_length': args.parameter_clip_length, 'projection_dim_start': args.projection_dim_start, 'projection_dim_end': args.projection_dim_end, 'projection_dim_length': args.projection_dim_length, 'average_type': args.average_type}
    config_data['DETAIL'] = {'epoch_list': epoch_list, 'projection_dim_list': projection_dim_list, 'eta_list': eta_list, 'batch_list': batch_list, 'parameter_clip_list': parameter_clip_list}
    config_data['CONSTRAINT'] = {'max_epsilon':1, 'max_delta':1/sample_size**2}
    config_data['Noise_Shape_Meaning'] = {'noise_level': 'shape (E, B, P, G, M) where E is epoch, B is batch, P is parameter, G is y_max, M is epsilon'}
    config_data['THE_LAST_NOISE_LEVEL']= {'numpy_size': noise_level[:, :, :, :, -1].shape, 'noise_level_range': (np.min(noise_level[:, :, :, :, -1]), np.max(noise_level[:, :, :, :, -1])), 'noise_level_mean': np.mean(noise_level[:, :, :, :, -1]), 'noise_level_std': np.std(noise_level[:, :, :, :, -1])}
    config_data['THE_FIRST_NOISE_LEVEL']={'numpy_size': noise_level[:, :, :, :, 0].shape, 'noise_level_range': (np.min(noise_level[:, :, :, :, 0]), np.max(noise_level[:, :, :, :, 0])), 'noise_level_mean': np.mean(noise_level[:, :, :, :, 0]), 'noise_level_std': np.std(noise_level[:, :, :, :, 0])}
    with open(os.path.join(path_param, "parameter_info.ini"), 'w') as configfile:
        config_data.write(configfile)
elif args.algo_type == 'Noisy_SGD_with_Gradient_Clip':
    batch_list = (2 ** np.linspace(
    np.log2(args.batch_size_start),
    np.log2(args.batch_size_end),
    num=int(args.batch_size_length)
    )).astype(int)

    if (args.epoch_start ==1 and args.epoch_end % 10 == 0 and args.epoch_length % 10 == 1 ):
        epoch_list = np.linspace(
        args.epoch_start-1,
        args.epoch_end,
        num=int(args.epoch_length)
        ).astype(int)
        epoch_list[0] = 1
    else:
        epoch_list = np.asarray([10**i for i in np.linspace(
        np.log10(args.epoch_start),
        np.log10(args.epoch_end),
        num=int(args.epoch_length)
        )])

    gradient_clip_list = 10 ** np.linspace(
        np.log10(args.gradient_clip_start),
        np.log10(args.gradient_clip_end),
        num=int(args.gradient_clip_length)
    )

    epsilon_list = np.asarray(epsilon_list)

    # L shape: (G)
    L = gradient_clip_list

    # factor shape: (E, B)
    epoch_batch_factor = (
        epoch_list[:, None] * sample_size / batch_list[None, :]
    )

    # epsilon factor shape: (M,)
    epsilon_factor = np.log(1 / delta) / (epsilon_list ** 2) / (sample_size**2)

    # noise_level shape: (E, B, G, M)
    noise_level = np.sqrt(
        8
        * (epoch_batch_factor[:, :, None, None])
        * (L[None, None, :, None] ** 2)
        * (epsilon_factor[None, None, None, :])
    )
    np.save(os.path.join(path_param, 'epsilon_list.npy'), np.array(epsilon_list))
    np.save(os.path.join(path_param, 'Projection_dim_list.npy'), np.array(projection_dim_list))
    np.save(os.path.join(path_param, 'epoch_list.npy'), np.array(epoch_list))
    np.save(os.path.join(path_param, 'batch_list.npy'), np.array(batch_list))
    np.save(os.path.join(path_param, 'eta_list.npy'), np.array(eta_list))
    np.save(os.path.join(path_param, 'gradient_clip_list.npy'), np.array(gradient_clip_list))
    np.save(os.path.join(path_param, 'noise_level.npy'), noise_level)
    config_data = configparser.ConfigParser()
    config_data['EPSILON'] = {'epsilon_list': epsilon_list}
    config_data['SUMMARY'] = {'epoch_start': args.epoch_start, 'epoch_end': args.epoch_end, 'epoch_length': args.epoch_length, 'stepsize_start': args.stepsize_start, 'stepsize_end': args.stepsize_end, 'stepsize_length': args.stepsize_length, 'batch_size_start': args.batch_size_start, 'batch_size_end': args.batch_size_end, 'batch_size_length': args.batch_size_length, 'gradient_clip_start': args.gradient_clip_start, 'gradient_clip_end': args.gradient_clip_end, 'gradient_clip_length': args.gradient_clip_length, 'projection_dim_start': args.projection_dim_start, 'projection_dim_end': args.projection_dim_end, 'projection_dim_length': args.projection_dim_length, 'average_type': args.average_type}
    config_data['DETAIL'] = {'epoch_list': epoch_list, 'projection_dim_list': projection_dim_list, 'eta_list': eta_list, 'batch_list': batch_list, 'gradient_clip_list': gradient_clip_list}
    config_data['CONSTRAINT'] = {'max_epsilon':1, 'max_delta':1/sample_size**2}
    config_data['Noise_Shape_Meaning'] = {'noise_level': 'shape (E, B, G, M) where E is epoch, B is batch, G is gradient_clip, M is epsilon'}
    config_data['THE_LAST_NOISE_LEVEL']= {'numpy_size': noise_level[:, :, :, -1].shape, 'noise_level_range': (np.min(noise_level[:, :, :, -1]), np.max(noise_level[:, :, :, -1])), 'noise_level_mean': np.mean(noise_level[:, :, :, -1]), 'noise_level_std': np.std(noise_level[:, :, :, -1])}
    config_data['THE_FIRST_NOISE_LEVEL']={'numpy_size': noise_level[:, :, :, 0].shape, 'noise_level_range': (np.min(noise_level[:, :, :, 0]), np.max(noise_level[:, :, :, 0])), 'noise_level_mean': np.mean(noise_level[:, :, :, 0]), 'noise_level_std': np.std(noise_level[:, :, :, 0])}
    with open(os.path.join(path_param, "parameter_info.ini"), 'w') as configfile:
        config_data.write(configfile)
elif args.algo_type == 'Noisy_SGD_with_Wang':

    batch_list = [int(2**x) for x in np.linspace(
        np.log2(args.batch_size_start),
        np.log2(args.batch_size_end),
        num=int(args.batch_size_length)
    )]

    if (args.epoch_start ==1 and args.epoch_end % 10 == 0 and args.epoch_length % 10 == 1 ):
        epoch_list = np.linspace(
        args.epoch_start-1,
        args.epoch_end,
        num=int(args.epoch_length)
        ).astype(int)
        epoch_list[0] = 1
    else:
        epoch_list = np.asarray([10**i for i in np.linspace(
        np.log10(args.epoch_start),
        np.log10(args.epoch_end),
        num=int(args.epoch_length)
        )])

    Lambda_list = np.asarray([10**x for x in np.linspace(
        np.log10(args.noise_level_start),
        np.log10(args.noise_level_end),
        num=int(args.noise_level_length)
    )])

    parameter_clip_list = np.asarray(
    [10**x for x in np.linspace(
        np.log10(args.parameter_clip_start),
        np.log10(args.parameter_clip_end),
        num=int(args.parameter_clip_length)
    )],
    dtype=float
    )

    #y_clip_list = np.asarray(
    #    [10**x for x in np.linspace(
    #        np.log10(args.y_clip_start),
    #        np.log10(args.y_clip_end),
    #        num=int(args.y_clip_length)
    #    )],
    #    dtype=float
    #)
    max_y_list = np.empty(generated_data_num, dtype=float)
    for k in range(generated_data_num):
        path_data = os.path.join(path, f"generated_data_{k+1}", "dataset_info.ini")
        config_data = configparser.ConfigParser()
        config_data.read(path_data)
        max_y_list[k] = config_data.getfloat("Details", "y_max")

    def gamma(batch_list, Lambda_list, alpha=None):
        batch_list = np.asarray(batch_list, dtype=float)      # shape: (B,)
        Lambda_list = np.asarray(Lambda_list, dtype=float)    # shape: (L,)
        alpha = np.asarray(alpha, dtype=int)                  # shape: (A,)

        subsample_factor = batch_list / sample_size           # shape: (B,)
        multiplying_factor = np.exp(Lambda_list)              # shape: (L,)

        # shape: (L,)
        factor_base = np.minimum(
            2 * multiplying_factor**2 - 2,
            multiplying_factor**2
        )

        # reshape for broadcasting
        q = subsample_factor[:, None]                         # shape: (B, 1)
        mf = multiplying_factor[None, :]                     # shape: (1, L)
        fb = factor_base[None, :]                            # shape: (1, L)

        result = np.zeros((len(batch_list), len(Lambda_list), len(alpha)))

        for i, a in enumerate(alpha):
            s = 1 + 2 * (q**2) * math.comb(a, 2) * fb             # shape: (B, L)

            if a > 2:
                for j in range(3, a + 1):
                    s += np.exp(np.log(2) + j*np.log(q) + (math.lgamma(a + 1) - math.lgamma(j + 1) - math.lgamma(a - j + 1)) + (j * (j - 1)) * np.log(mf))
            result[:, :, i] = np.log(s) / (a - 1)

        return result


    def epsilon(epoch_list, batch_list, Lambda_list, alpha=None):
        epoch_list = np.asarray(epoch_list, dtype=float)      # shape: (E,)
        batch_list = np.asarray(batch_list, dtype=float)      # shape: (B,)
        alpha = np.asarray(alpha, dtype=float)                # shape: (A,)

        if np.any(alpha * delta >= 1):
            raise ValueError(
                "Invalid alpha values: must satisfy alpha * delta < 1 for all alpha."
            )

        # shape: (E, B)
        T_list = epoch_list[:, None] * sample_size / batch_list[None, :]

        # gamma shape: (B, L, A)
        gammas = gamma(batch_list, Lambda_list, alpha)
        #print(gammas[0, 0, :])  # Debugging: print gamma values for the first batch size and first Lambda value
        #exit()

        # broadcast to shape: (E, B, L, A)
        gammas = T_list[:, :, None, None] * gammas[None, :, :, :]

        zeta_alpha = (1 / alpha) * (1 - 1 / alpha) ** (alpha - 1)   # shape: (A,)

        factor_1 = (alpha[None, None, None, :] - 1) * gammas - np.log(
            delta / zeta_alpha[None, None, None, :]
        )
        factor_1 = np.maximum(factor_1, 0)

        x = (alpha[None, None, None, :] - 1) * gammas
        c = np.broadcast_to(alpha[None, None, None, :] * delta, x.shape)

        factor_2 = np.empty_like(x)

        small = x < 40
        large = ~small

        factor_2[small] = np.log1p(np.expm1(x[small]) / c[small])
        factor_2[large] = (
            x[large]
            - np.log(c[large])
            + np.log1p((c[large] - 1.0) * np.exp(-x[large]))
        )

        # keep alpha dimension; later you minimize over it
        result = np.minimum(factor_1, factor_2)

        return result  # shape: (E, B, L, A)


    alpha = np.arange(args.alpha_start, args.alpha_end, dtype=int)

    epsilon_cal = epsilon(epoch_list, batch_list, Lambda_list, alpha)
    best_alpha_indices = np.argmin(epsilon_cal, axis=-1)
    best_epsilon = np.min(epsilon_cal, axis=-1) # shape: (E, B, L)
    best_alpha = alpha[best_alpha_indices]

    np.save(os.path.join(path_param, 'epsilon_list.npy'), np.array(epsilon_list))
    np.save(os.path.join(path_param, 'Projection_dim_list.npy'), np.array(projection_dim_list))
    np.save(os.path.join(path_param, 'epoch_list.npy'), np.array(epoch_list))
    np.save(os.path.join(path_param, 'batch_list.npy'), np.array(batch_list))
    np.save(os.path.join(path_param, 'eta_list.npy'), np.array(eta_list))
    np.save(os.path.join(path_param, 'parameter_clip_list.npy'), np.array(parameter_clip_list))
    #np.save(os.path.join(path_param, 'y_clip_list.npy'), np.array(y_clip_list))
    np.save(os.path.join(path_param, 'Lambda_list.npy'), np.array(Lambda_list))
    np.save(os.path.join(path_param, 'best_alpha.npy'), np.array(best_alpha)) # shape: (E, B, L)
    np.save(os.path.join(path_param, 'best_epsilon.npy'), np.array(best_epsilon)) # shape: (E, B, L)

    E = len(epoch_list)
    B = len(batch_list)
    P = len(parameter_clip_list)
    G= len(max_y_list)
    M = len(epsilon_list)

    Lambda_arr = np.asarray(Lambda_list, dtype=float)
    parameter_clip_arr = np.asarray(parameter_clip_list, dtype=float)
    max_y_arr = np.asarray(max_y_list, dtype=float)
    best_epsilon_arr = np.asarray(best_epsilon, dtype=float)   # shape: (E, B, L)

    # shape: (P, G)
    L_i = 2 * kappa * (max_y_arr[None, :] + parameter_clip_arr[:, None] * kappa)

    # output shape: (E, B, P, G, M)
    noise_level = np.zeros((E, B, P, G, M), dtype=float)

    for m, epsilon in enumerate(epsilon_list):
        # shape: (E, B, L)
        feasible = (best_epsilon_arr <= epsilon)

        # shape: (E, B)
        has_feasible = feasible.any(axis=2)

        n_i = np.count_nonzero(has_feasible)
        if n_i < E * B:
            missing_idx = np.argwhere(~has_feasible)
            raise ValueError(
                f"For epsilon={epsilon}, only {n_i} feasible (epoch,batch) pairs out of {E*B}. "
                f"Missing feasible Lambda for {E*B - n_i} pairs. "
                f"First missing indices: {missing_idx[:10].tolist()}"
            )

        # largest feasible lambda index for each (E, B)
        rev_idx = feasible[:, :, ::-1].argmax(axis=2)         # shape: (E, B)
        lambda_idx = feasible.shape[2] - 1 - rev_idx          # shape: (E, B)

        # shape: (E, B)
        chosen_lambda = Lambda_arr[lambda_idx]

        # shape: (E, B, P, Y)
        noise_level[:, :, :, :, m] = np.sqrt(
            2 * L_i[None, None, :, :]**2
            / (sample_size**2 * chosen_lambda[:, :, None, None])
        )

    np.save(os.path.join(path_param, 'noise_level.npy'), noise_level)

    config_data = configparser.ConfigParser()
    config_data['EPSILON'] = {'epsilon_list': epsilon_list}
    config_data['SUMMARY'] = {'epoch_start': args.epoch_start, 'epoch_end': args.epoch_end, 'epoch_length': args.epoch_length, 'stepsize_start': args.stepsize_start, 'stepsize_end': args.stepsize_end, 'stepsize_length': args.stepsize_length, 'batch_size_start': args.batch_size_start, 'batch_size_end': args.batch_size_end, 'batch_size_length': args.batch_size_length, 'parameter_clip_start': args.parameter_clip_start, 'parameter_clip_end': args.parameter_clip_end, 'parameter_clip_length': args.parameter_clip_length, 'Lambda_start': args.noise_level_start, 'Lambda_end': args.noise_level_end, 'Lambda_length': args.noise_level_length, 'projection_dim_start': args.projection_dim_start, 'projection_dim_end': args.projection_dim_end, 'projection_dim_length': args.projection_dim_length, 'average_type': args.average_type}
    config_data['DETAIL'] = {'epoch_list': epoch_list, 'projection_dim_list': projection_dim_list, 'eta_list': eta_list, 'batch_list': batch_list, 'parameter_clip_list': parameter_clip_list, 'Lambda_list': Lambda_list}
    config_data['OPTIMIZATION'] = {'shape': best_alpha.shape, 'alpha_start': args.alpha_start, 'alpha_end': args.alpha_end, 'best_alpha': best_alpha, 'best_epsilon': best_epsilon}
    config_data['CONSTRAINT'] = {'max_alpha':int(1/delta)}
    config_data['Noise_Shape_Meaning'] = {'noise_level': 'shape (E, B, P, G, M) where E is epoch, B is batch, P is parameter_clip, Y is y_max, M is epsilon'}
    config_data['THE_LAST_NOISE_LEVEL']= {'numpy_size': noise_level[:, :, :, :, -1].shape, 'noise_level_range': (np.min(noise_level[:, :, :, :, -1]), np.max(noise_level[:, :, :, :, -1])), 'noise_level_mean': np.mean(noise_level[:, :, :, :, -1]), 'noise_level_std': np.std(noise_level[:, :, :, :, -1])}
    config_data['THE_FIRST_NOISE_LEVEL']={'numpy_size': noise_level[:, :, :, :, 0].shape, 'noise_level_range': (np.min(noise_level[:, :, :, :, 0]), np.max(noise_level[:, :, :, :, 0])), 'noise_level_mean': np.mean(noise_level[:, :, :, :, 0]), 'noise_level_std': np.std(noise_level[:, :, :, :, 0])}
    if noise_level[0].shape[0] ==0:
        print("ERROR TOO LARGE LAMBDA. NO VALID PARAMETER COMBINATION FOR THE FIRST EPSILON VALUE.")
    with open(os.path.join(path_param, "parameter_info.ini"), 'w') as configfile:
        config_data.write(configfile)
elif args.algo_type == 'Noisy_SGD_with_Gradient_Clip_and_Wang':

    batch_list = [int(2**x) for x in np.linspace(
        np.log2(args.batch_size_start),
        np.log2(args.batch_size_end),
        num=int(args.batch_size_length)
    )]

    if (args.epoch_start ==1 and args.epoch_end % 10 == 0 and args.epoch_length % 10 == 1 ):
        epoch_list = np.linspace(
        args.epoch_start-1,
        args.epoch_end,
        num=int(args.epoch_length)
        ).astype(int)
        epoch_list[0] = 1
    else:
        epoch_list = np.asarray([10**i for i in np.linspace(
        np.log10(args.epoch_start),
        np.log10(args.epoch_end),
        num=int(args.epoch_length)
        )])

    Lambda_list = np.asarray([10**x for x in np.linspace(
        np.log10(args.noise_level_start),
        np.log10(args.noise_level_end),
        num=int(args.noise_level_length)
    )])

    gradient_clip_list = np.asarray(
    [10**x for x in np.linspace(
        np.log10(args.gradient_clip_start),
        np.log10(args.gradient_clip_end),
        num=int(args.gradient_clip_length)
    )],
    dtype=float
    )

    def gamma(batch_list, Lambda_list, alpha=None):
        batch_list = np.asarray(batch_list, dtype=float)      # shape: (B,)
        Lambda_list = np.asarray(Lambda_list, dtype=float)    # shape: (L,)
        alpha = np.asarray(alpha, dtype=int)                  # shape: (A,)

        subsample_factor = batch_list / sample_size           # shape: (B,)
        multiplying_factor = np.exp(Lambda_list)              # shape: (L,)

        # shape: (L,)
        factor_base = np.minimum(
            2 * multiplying_factor**2 - 2,
            multiplying_factor**2
        )

        # reshape for broadcasting
        q = subsample_factor[:, None]                         # shape: (B, 1)
        mf = multiplying_factor[None, :]                     # shape: (1, L)
        fb = factor_base[None, :]                            # shape: (1, L)

        result = np.zeros((len(batch_list), len(Lambda_list), len(alpha)))

        for i, a in enumerate(alpha):
            s = 1 + 2 * (q**2) * math.comb(a, 2) * fb             # shape: (B, L)

            if a > 2:
                for j in range(3, a + 1):
                    s += np.exp(np.log(2) + j*np.log(q) + (math.lgamma(a + 1) - math.lgamma(j + 1) - math.lgamma(a - j + 1)) + (j * (j - 1)) * np.log(mf))
            result[:, :, i] = np.log(s) / (a - 1)

        return result


    def epsilon(epoch_list, batch_list, Lambda_list, alpha=None):
        epoch_list = np.asarray(epoch_list, dtype=float)      # shape: (E,)
        batch_list = np.asarray(batch_list, dtype=float)      # shape: (B,)
        alpha = np.asarray(alpha, dtype=float)                # shape: (A,)

        if np.any(alpha * delta >= 1):
            raise ValueError(
                "Invalid alpha values: must satisfy alpha * delta < 1 for all alpha."
            )

        # shape: (E, B)
        T_list = epoch_list[:, None] * sample_size / batch_list[None, :]

        # gamma shape: (B, L, A)
        gammas = gamma(batch_list, Lambda_list, alpha)
        #print(gammas[0, 0, :])  # Debugging: print gamma values for the first batch size and first Lambda value
        #exit()

        # broadcast to shape: (E, B, L, A)
        gammas = T_list[:, :, None, None] * gammas[None, :, :, :]

        zeta_alpha = (1 / alpha) * (1 - 1 / alpha) ** (alpha - 1)   # shape: (A,)

        factor_1 = (alpha[None, None, None, :] - 1) * gammas - np.log(
            delta / zeta_alpha[None, None, None, :]
        )
        factor_1 = np.maximum(factor_1, 0)

        x = (alpha[None, None, None, :] - 1) * gammas
        c = np.broadcast_to(alpha[None, None, None, :] * delta, x.shape)

        factor_2 = np.empty_like(x)

        small = x < 40
        large = ~small

        factor_2[small] = np.log1p(np.expm1(x[small]) / c[small])
        factor_2[large] = (
            x[large]
            - np.log(c[large])
            + np.log1p((c[large] - 1.0) * np.exp(-x[large]))
        )

        # keep alpha dimension; later you minimize over it
        result = np.minimum(factor_1, factor_2)

        return result  # shape: (E, B, L, A)


    alpha = np.arange(args.alpha_start, args.alpha_end, dtype=int)

    epsilon_cal = epsilon(epoch_list, batch_list, Lambda_list, alpha)
    best_alpha_indices = np.argmin(epsilon_cal, axis=-1)
    best_epsilon = np.min(epsilon_cal, axis=-1) # shape: (E, B, L)
    best_alpha = alpha[best_alpha_indices]

    np.save(os.path.join(path_param, 'epsilon_list.npy'), np.array(epsilon_list))
    np.save(os.path.join(path_param, 'Projection_dim_list.npy'), np.array(projection_dim_list))
    np.save(os.path.join(path_param, 'epoch_list.npy'), np.array(epoch_list))
    np.save(os.path.join(path_param, 'batch_list.npy'), np.array(batch_list))
    np.save(os.path.join(path_param, 'eta_list.npy'), np.array(eta_list))
    np.save(os.path.join(path_param, 'gradient_clip_list.npy'), np.array(gradient_clip_list))
    np.save(os.path.join(path_param, 'Lambda_list.npy'), np.array(Lambda_list))
    np.save(os.path.join(path_param, 'best_alpha.npy'), np.array(best_alpha)) # shape: (E, B, L)
    np.save(os.path.join(path_param, 'best_epsilon.npy'), np.array(best_epsilon)) # shape: (E, B, L)

    E = len(epoch_list)
    B = len(batch_list)
    G = len(gradient_clip_list)
    M = len(epsilon_list)

    Lambda_arr = np.asarray(Lambda_list, dtype=float)
    gradient_clip_arr = np.asarray(gradient_clip_list, dtype=float)
    best_epsilon_arr = np.asarray(best_epsilon, dtype=float)   # shape: (E, B, L)

    # shape: (G,)
    L_i = gradient_clip_arr

    # output shape: (E, B, G, M)
    noise_level = np.zeros((E, B, G, M), dtype=float)

    for m, epsilon in enumerate(epsilon_list):
        # shape: (E, B, L)
        feasible = (best_epsilon_arr <= epsilon)

        # shape: (E, B)
        has_feasible = feasible.any(axis=2)

        n_i = np.count_nonzero(has_feasible)
        if n_i < E * B:
            missing_idx = np.argwhere(~has_feasible)
            raise ValueError(
                f"For epsilon={epsilon}, only {n_i} feasible (epoch,batch) pairs out of {E*B}. "
                f"Missing feasible Lambda for {E*B - n_i} pairs. "
                f"First missing indices: {missing_idx[:10].tolist()}"
            )

        # largest feasible lambda index for each (E, B)
        rev_idx = feasible[:, :, ::-1].argmax(axis=2)         # shape: (E, B)
        lambda_idx = feasible.shape[2] - 1 - rev_idx          # shape: (E, B)

        # shape: (E, B)
        chosen_lambda = Lambda_arr[lambda_idx]

        # shape: (E, B, G)
        noise_level[:, :, :, m] = np.sqrt(
            2 * L_i[None, None, :]**2
            / (sample_size**2 * chosen_lambda[:, :, None])
        )

    np.save(os.path.join(path_param, 'noise_level.npy'), noise_level)

    config_data = configparser.ConfigParser()
    config_data['EPSILON'] = {'epsilon_list': epsilon_list}
    config_data['SUMMARY'] = {'epoch_start': args.epoch_start, 'epoch_end': args.epoch_end, 'epoch_length': args.epoch_length, 'stepsize_start': args.stepsize_start, 'stepsize_end': args.stepsize_end, 'stepsize_length': args.stepsize_length, 'batch_size_start': args.batch_size_start, 'batch_size_end': args.batch_size_end, 'batch_size_length': args.batch_size_length, 'gradient_clip_start': args.gradient_clip_start, 'gradient_clip_end': args.gradient_clip_end, 'Lambda_start': args.noise_level_start, 'Lambda_end': args.noise_level_end, 'Lambda_length': args.noise_level_length, 'projection_dim_start': args.projection_dim_start, 'projection_dim_end': args.projection_dim_end, 'projection_dim_length': args.projection_dim_length, 'average_type': args.average_type}
    config_data['DETAIL'] = {'epoch_list': epoch_list, 'projection_dim_list': projection_dim_list, 'eta_list': eta_list, 'batch_list': batch_list, 'gradient_clip_list': gradient_clip_list, 'Lambda_list': Lambda_list}
    config_data['OPTIMIZATION'] = {'shape': best_alpha.shape, 'alpha_start': args.alpha_start, 'alpha_end': args.alpha_end, 'best_alpha': best_alpha, 'best_epsilon': best_epsilon}
    config_data['CONSTRAINT'] = {'max_alpha':int(1/delta)}
    config_data['Noise_Shape_Meaning'] = {'noise_level': 'shape (E, B, G, M) where E is epoch, B is batch, G is gradient_clip, M is epsilon'}
    config_data['THE_LAST_NOISE_LEVEL']= {'numpy_size': noise_level[:, :, :, -1].shape, 'noise_level_range': (np.min(noise_level[:, :, :, -1]), np.max(noise_level[:, :, :, -1])), 'noise_level_mean': np.mean(noise_level[:, :, :, -1]), 'noise_level_std': np.std(noise_level[:, :, :, -1])}
    config_data['THE_FIRST_NOISE_LEVEL']={'numpy_size': noise_level[:, :, :, 0].shape, 'noise_level_range': (np.min(noise_level[:, :, :, 0]), np.max(noise_level[:, :, :, 0])), 'noise_level_mean': np.mean(noise_level[:, :, :, 0]), 'noise_level_std': np.std(noise_level[:, :, :, 0])}
    if noise_level[0].shape[0] ==0:
        print("ERROR TOO LARGE LAMBDA. NO VALID PARAMETER COMBINATION FOR THE FIRST EPSILON VALUE.")
    with open(os.path.join(path_param, "parameter_info.ini"), 'w') as configfile:
        config_data.write(configfile)
elif args.algo_type=='Ridge_Closed':
    # Projection Dimension M(RFF), penalty parameter lambda, Truncation level T

    epsilon_list = np.asarray(epsilon_list, dtype=float)

    k_mean_threshold_list = 10**np.linspace(
        np.log10(args.k_mean_threshold_start),
        np.log10(args.k_mean_threshold_end),
        num=int(args.k_mean_threshold_length)
    )

    ridge_lambda_list = 10**np.linspace(
        np.log10(float(eval(args.ridge_lambda_start))),
        np.log10(float(eval(args.ridge_lambda_end))),
        num=int(args.ridge_lambda_length)
    )

    noise_level = 2 * 2 * (1+ np.sqrt(2*np.log(2/delta)))/ sample_size / epsilon_list # Shape: (epsilon_len)

    np.save(os.path.join(path_param, "epsilon_list.npy"), epsilon_list)
    np.save(os.path.join(path_param, 'parameter_truncation_list.npy'), truncation_parameter_list)
    np.save(os.path.join(path_param, 'ridge_lambda_list.npy'), ridge_lambda_list)
    np.save(os.path.join(path_param, 'Projection_dim_list.npy'), np.array(projection_dim_list))
    np.save(os.path.join(path_param, 'noise_level1.npy'), noise_level1)
    np.save(os.path.join(path_param, 'noise_level2.npy'), noise_level2)

    config_data = configparser.ConfigParser()
    config_data['EPSILON'] = {'epsilon_list': epsilon_list}
    config_data['SUMMARY'] = {'projection_dim_start': args.projection_dim_start, 'projection_dim_end': args.projection_dim_end, 'projection_dim_length': args.projection_dim_length,
        'truncation_parameter_start': args.truncation_parameter_start, 'truncation_parameter_end': args.truncation_parameter_end, 'truncation_parameter_length': args.truncation_parameter_length,
    'ridge_lambda_start': args.ridge_lambda_start, 'ridge_lambda_end': args.ridge_lambda_end, 'ridge_lambda_length': args.ridge_lambda_length}
    config_data['DETAIL'] = {'truncation_parameter_list': truncation_parameter_list, 'projection_dim_list': projection_dim_list, 'ridge_lambda_list': ridge_lambda_list}
    config_data['Noise_Shape_Meaning'] = {'noise_level1': 'shape (M) M is epsilon',
    'noise_level2': 'shape (M, T) M is epsilon, T is truncation parameter'}

    with open(os.path.join(path_param, "parameter_info.ini"), 'w') as configfile:
        config_data.write(configfile)
elif args.algo_type == 'Random_Projection':
    epsilon_list = np.asarray(epsilon_list, dtype=float)

    truncation_parameter_list = np.linspace(
        args.truncation_parameter_start,
        args.truncation_parameter_end,
        num=int(args.truncation_parameter_length)
    )

    ridge_lambda_list = 10**np.linspace(
        np.log10(float(eval(args.ridge_lambda_start))),
        np.log10(float(eval(args.ridge_lambda_end))),
        num=int(args.ridge_lambda_length)
    )

    M_max = np.max(projection_dim_list)
    def rp_Z(X_train,X_test,sig,M_proj,random_state):
        # data processing
        if kernel_type.upper() == 'RBF':
            kernel = RBF(length_scale=sig)
        else:
            raise ValueError(f"Invalid kernel type: {kernel_type}. Please select from 'RBF'.")
        gp = GaussianProcessRegressor(kernel=kernel,n_restarts_optimizer=0,random_state=random_state)
        #K=gaussian_kernel(X,X)
        #Z=np.random.multivariate_normal(np.zeros(X.shape[0]), K, M_proj).T/np.sqrt(M_proj)
        Z_train=gp.sample_y(X_train,n_samples=M_proj)
        Z_test=np.zeros((X_test.shape[0],M_proj))
        for i in range(M_proj):
            print(f"Projection Dim: {i}")
            # Compute the predictive covariance
            gp = GaussianProcessRegressor(kernel=kernel,n_restarts_optimizer=0,random_state=random_state+i+1)
            gp.fit(X_train,Z_train[:,i])
            Z_test[:,i]=gp.sample_y(X_test,n_samples=1).reshape(X_test.shape[0])
        return Z_train/np.sqrt(M_proj), Z_test/np.sqrt(M_proj),random_state+M_proj+1
    if realdata == 'no':
        Y_data_dict = {}
        projected_data_dict = {}
        for k in range(1, generated_data_num+1):
            path_data = os.path.join(path, f"generated_data_{k}")
            with np.load(path_data + "/data.npz") as data:
                X_train = data['X_train']
                X_test = data['X_test']
                Y_train = data['Y_train']
                Y_test = data['Y_test']
                Y_data_dict[f"Y_train_{k}"] = Y_train
                Y_data_dict[f"Y_test_{k}"] = Y_test
                Z_train, Z_test, rs = rp_Z(X_train,X_test,sig=np.sqrt(kernel_bandwidth/2),M_proj=M_max,random_state=random_seed)
                projected_data_dict[f"Z_train_M_{M_max}_data_{k}"] = Z_train
                projected_data_dict[f"Z_test_M_{M_max}_data_{k}"] = Z_test
        np.savez(os.path.join(path_param, "projected_data.npz"), **projected_data_dict)
        np.savez(os.path.join(path_param, "Y_data.npz"), **Y_data_dict)
    else:
        raise ValueError(f"Real data is not supported for Random Projection. Please set realdata to 'no' and provide generated data.")



    np.save(os.path.join(path_param, "epsilon_list.npy"), epsilon_list)
    np.save(os.path.join(path_param, 'parameter_truncation_list.npy'), truncation_parameter_list)
    np.save(os.path.join(path_param, 'ridge_lambda_list.npy'), ridge_lambda_list)
    np.save(os.path.join(path_param, 'Projection_dim_list.npy'), np.array(projection_dim_list))
    np.save(os.path.join(path_param, 'noise_level1.npy'), noise_level1)
    np.save(os.path.join(path_param, 'noise_level2.npy'), noise_level2)

    config_data = configparser.ConfigParser()
    config_data['EPSILON'] = {'epsilon_list': epsilon_list}
    config_data['SUMMARY'] = {'projection_dim_start': args.projection_dim_start, 'projection_dim_end': args.projection_dim_end, 'projection_dim_length': args.projection_dim_length,
        'truncation_parameter_start': args.truncation_parameter_start, 'truncation_parameter_end': args.truncation_parameter_end, 'truncation_parameter_length': args.truncation_parameter_length,
    'ridge_lambda_start': args.ridge_lambda_start, 'ridge_lambda_end': args.ridge_lambda_end, 'ridge_lambda_length': args.ridge_lambda_length}
    config_data['DETAIL'] = {'truncation_parameter_list': truncation_parameter_list, 'projection_dim_list': projection_dim_list, 'ridge_lambda_list': ridge_lambda_list}
    config_data['Noise_Shape_Meaning'] = {'noise_level1': f'shape {noise_level1.shape} where the first dimension is epsilon and the second dimension is projection dimension',
    'noise_level2': f'shape {noise_level2.shape} where the first dimension is epsilon, the second dimension is truncation parameter, and the third dimension is projection dimension'}

    with open(os.path.join(path_param, "parameter_info.ini"), 'w') as configfile:
        config_data.write(configfile)
elif args.algo_type == 'Nystrom':
    epsilon_list = np.asarray(epsilon_list, dtype=float)

    truncation_parameter_list = np.linspace(
        args.truncation_parameter_start,
        args.truncation_parameter_end,
        num=int(args.truncation_parameter_length)
    )

    ridge_lambda_list = 10**np.linspace(
        np.log10(float(eval(args.ridge_lambda_start))),
        np.log10(float(eval(args.ridge_lambda_end))),
        num=int(args.ridge_lambda_length)
    )
elif args.algo_type!='Ridge_Closed':
    print(f"Invalid algorithm type: {args.algo_type}. Please select from 'Baseline', 'Noisy_SGD', 'Noisy_SGD_with_Wang'.")
    exit()

if realdata == 'no' and args.algo_type != 'Random_Projection':
    projected_data_list = []
    Y_data_list = []
    path = os.path.join(os.getcwd(), f"Experiment_{args.exp}")
    for k in range(1, generated_data_num+1):
        path_data = os.path.join(path, f"generated_data_{k}")
        with np.load(path_data + "/data.npz") as data:
            X_train = data['X_train']
            X_test = data['X_test']
            Y_train = data['Y_train']
            Y_test = data['Y_test']
            Y_data_list.append(Y_train)
            Y_data_list.append(Y_test)
            with np.load(path + "/experiment_setting.npz") as rff_data:
                w = rff_data['w']
                psi = rff_data['psi']
                M_max = np.max(projection_dim_list)
                Z_train_rff=np.cos(np.dot(X_train,w[:,:M_max])+psi[:,:M_max])*np.sqrt(2/M_max) # size sqrt(2)
                Z_test_rff=np.cos(np.dot(X_test,w[:,:M_max])+psi[:,:M_max])*np.sqrt(2/M_max) # size sqrt(2)
                projected_data_list.append(Z_train_rff)
                projected_data_list.append(Z_test_rff)

    M_max = np.max(projection_dim_list)
    projected_data_dict = {}
    Y_data_dict = {}
    M_len = len(projection_dim_list)
    for k in range(1, generated_data_num+1):
        projected_data_dict[f"Z_train_M_{M_max}_data_{k}"] = projected_data_list[(k-1)*2]
        projected_data_dict[f"Z_test_M_{M_max}_data_{k}"] = projected_data_list[(k-1)*2+1]
        Y_data_dict[f"Y_train_{k}"] = Y_data_list[2*k-2]
        Y_data_dict[f"Y_test_{k}"] = Y_data_list[2*k-1]
    np.savez(os.path.join(path_param, "projected_data.npz"), **projected_data_dict)
    np.savez(os.path.join(path_param, "Y_data.npz"), **Y_data_dict)
"""
