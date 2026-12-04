import os
import configparser
import argparse
import numpy as np
import ast

# python experiments_generation.py --exp_num 20 --sample_size 2000 --number_of_features 10 --number_of_coefficients 10 --noise_level 0.1 --random_seed 0 --epsilon_list '10**(-1),10**(-0.5),10**(0),10**(0.5),10**(1)' --delta 1e-6 --kernel_type rbf --kernel_bandwidth '1.0,'
# python experiments_generation.py --exp_num 21 --sample_size 2000 --number_of_features 20 --number_of_coefficients 10 --noise_level 0.1 --random_seed 0 --epsilon_list '10**(-1),10**(-0.5),10**(0),10**(0.5),10**(1)' --delta 1e-6 --kernel_type rbf --kernel_bandwidth '1.0,'
# python experiments_generation.py --exp_num 22 --sample_size 2000 --number_of_features 30 --number_of_coefficients 10 --noise_level 0.1 --random_seed 0 --epsilon_list '10**(-1),10**(-0.5),10**(0),10**(0.5),10**(1)' --delta 1e-6 --kernel_type rbf --kernel_bandwidth '1.0,'
# python experiments_generation.py --exp_num 23 --data_type 'YearPredictionMSD' --epsilon_list '10**(-1),10**(-0.5),10**(0),10**(0.5),10**(1)' --delta 1e-3 --kernel_type rbf --kernel_bandwidth '16,22.6,32'
# python experiments_generation.py --exp_num 24 --data_type 'pumadyn-32fh' --epsilon_list '10**(-1),10**(-0.5),10**(0),10**(0.5),10**(1)' --delta 1e-3 --kernel_type rbf --kernel_bandwidth '4,6,8'
# python experiments_generation.py --exp_num 25 --data_type 'pumadyn-32fm' --epsilon_list '10**(-1),10**(-0.5),10**(0),10**(0.5),10**(1)' --delta 1e-3 --kernel_type rbf --kernel_bandwidth '4,6,8'
# python experiments_generation.py --exp_num 26 --data_type 'pumadyn-32nh' --epsilon_list '10**(-1),10**(-0.5),10**(0),10**(0.5),10**(1)' --delta 1e-3 --kernel_type rbf --kernel_bandwidth '2,3,4'
# python experiments_generation.py --exp_num 27 --data_type 'pumadyn-32nm' --epsilon_list '10**(-1),10**(-0.5),10**(0),10**(0.5),10**(1)' --delta 1e-3 --kernel_type rbf --kernel_bandwidth '3,4,5'
# python experiments_generation.py --exp_num 28 --data_type 'GasSensorArrayDrift' --epsilon_list '10**(-1),10**(-0.5),10**(0),10**(0.5),10**(1)' --delta 1e-3 --kernel_type rbf --kernel_bandwidth '8,10,12'
# python experiments_generation.py --exp_num 29 --data_type 'MNIST' --epsilon_list '10**(-1),10**(-0.5),10**(0),10**(0.5),10**(1)' --delta 1e-3 --kernel_type rbf --kernel_bandwidth '2,3.5,5'
# python experiments_generation.py --exp_num 30 --data_type 'SUSY' --epsilon_list '10**(-1),10**(-0.5),10**(0),10**(0.5),10**(1)' --delta 1e-3 --kernel_type rbf --kernel_bandwidth '3,4,5'
# python experiments_generation.py --exp_num 31 --data_type 'HIGGS' --epsilon_list '10**(-1),10**(-0.5),10**(0),10**(0.5),10**(1)' --delta 1e-3 --kernel_type rbf --kernel_bandwidth '4,5,6'
# python experiments_generation.py --exp_num 32 --sample_size 1024 --number_of_features 10 --number_of_coefficients 10 --noise_level 0.1 --random_seed 0 --epsilon_list '10**(0)' --delta 1e-6 --kernel_type rbf --kernel_bandwidth '1.0,'
# python experiments_generation.py --exp_num 33 --data_type 'QSAR' --epsilon_list '10**(-1),10**(-0.5),10**(0),10**(0.5),10**(1)' --delta 1e-3 --kernel_type rbf --kernel_bandwidth '0.05,0.1,0.2'
# python experiments_generation.py --exp_num 34 --data_type 'Bank' --epsilon_list '10**(-1),10**(-0.5),10**(0),10**(0.5),10**(1)' --delta 1e-3 --kernel_type rbf --kernel_bandwidth '0.5,0.6,0.7'
# python experiments_generation.py --exp_num 35 --data_type 'magic04' --epsilon_list '10**(-1),10**(-0.5),10**(0),10**(0.5),10**(1)' --delta 1e-3 --kernel_type rbf --kernel_bandwidth '0.05,0.1,0.15'
# python experiments_generation.py --exp_num 36 --sample_size 1024 --number_of_features 10 --number_of_coefficients 10 --noise_level 0.1 --random_seed 0 --epsilon_list '10**(0)' --delta 1e-6 --kernel_type rbf --kernel_bandwidth '1.0,'
# python experiments_generation.py --exp_num 37 --sample_size 1024 --number_of_features 10 --number_of_coefficients 10 --noise_level 0.1 --random_seed 0 --epsilon_list '10**(0)' --delta 1e-6 --kernel_type rbf --kernel_bandwidth '1.0,'

parser = argparse.ArgumentParser(description="Select Experimental Setting") # Description of the program
#sigma_list=np.array([2**(4+i/2) for i in range(5)]) # minimum sigma=2**7.25
parser.add_argument('--exp_num', type=int, help='Experiment Number', default=1) # Argument for selecting the experimental setting, default is 1

# Experiment Type
parser.add_argument('--data_type', type=str, help='Data Type', default='Synthetic', choices=['Synthetic',
                                                                                              'YearPredictionMSD',
                                                                                                'GasSensorArrayDrift',
                                                                                                'pumadyn-32fh',
                                                                                                'pumadyn-32fm',
                                                                                                'pumadyn-32nh',
                                                                                                'pumadyn-32nm',
                                                                                                'SUSY',
                                                                                                'MNIST',
                                                                                                'HIGGS',
                                                                                                'QSAR',
                                                                                                'Bank',
                                                                                                'magic04']) # Argument for selecting the data type, default is 'no'

# Privacy settings
parser.add_argument('--epsilon_list', type=str, help='List of epsilon values for DP algorithms, separated by commas', default='10**(-1),10**(-0.5),10**(0),10**(0.5),10**(1)') # Argument for selecting the list of epsilon values for DP algorithms, default is '0.1,0.5,1,2,4'
parser.add_argument('--delta', type=float, help='Delta for Differential Privacy', default=1e-6) # Argument for selecting the delta for differential privacy, default is 1e-5

# Kernel settings
parser.add_argument('--kernel_type', type=str, help='Kernel Type', default='rbf') # Argument for selecting the kernel type, default is 'rbf'
parser.add_argument('--kernel_bandwidth_list', type=str, default = '1.0,') # Argument for selecting the list of kernel bandwidth values for DP algorithms, separated by commas, default is '1.0'

# Projecting dimension settings
parser.add_argument('--max_feature_num', type=int, help='Max Number of Features', default=None) # Argument for selecting the maximum number of RFF features, default is 1000

# Data generation settings
parser.add_argument('--sample_size', type=int, help='Sample Size', default=1000) # Argument for selecting the sample size, default is 1000
parser.add_argument('--number_of_features', type=int, help='Number of Features', default=10) # Argument for selecting the number of features, default is 10
parser.add_argument('--number_of_coefficients', type=int, help='Number of Coefficients', default=10) # Argument for selecting the number of coefficients, default is 10
parser.add_argument('--noise_level', type=float, help='Noise Level', default=0.1) # Argument for selecting the noise level
parser.add_argument('--random_seed', type=int, help='Random Seed for Data Generation', default=0) # Argument for selecting the random seed for data generation, default is 0

args = parser.parse_args()

if args.max_feature_num is None:
    if args.data_type == 'Synthetic':
        args.max_feature_num = int(args.sample_size)
    elif args.data_type == 'YearPredictionMSD':
        args.max_feature_num = int(2000) # I am not sure with this
    elif args.data_type == 'GasSensorArrayDrift':
        args.max_feature_num = int(2000) # I am not sure with this
    elif args.data_type == 'pumadyn-32fh':
        args.max_feature_num = int(2000) # I am not sure with this
    elif args.data_type == 'pumadyn-32fm':
        args.max_feature_num = int(2000) # I am not sure with this
    elif args.data_type == 'pumadyn-32nh':
        args.max_feature_num = int(2000) # I am not sure with this
    elif args.data_type == 'pumadyn-32nm':
        args.max_feature_num = int(2000) # I am not sure with this
    elif args.data_type == 'SUSY':
        args.max_feature_num = int(2000) # I am not sure with this
    elif args.data_type == 'HIGGS':
        args.max_feature_num = int(2000) # I am not sure with this
    elif args.data_type == 'MNIST':
        args.max_feature_num = int(2000) # I am not sure with this
    elif args.data_type == 'QSAR':
        args.max_feature_num = int(382) # I am not sure with this
    elif args.data_type == 'Bank':
        args.max_feature_num = int(960) # I am not sure with this
    elif args.data_type == 'magic04':
        args.max_feature_num = int(2000) # I am not sure with this

# Accessing the variable
print(f"Experiment Number: {args.exp_num}")
print(f"Data Type: {args.data_type}")
print(f"Kernel Type: {args.kernel_type}")
epsilon_list = [float(eval(sig)) for sig in args.epsilon_list.split(',')]

kernel_bandwidth_list = list(ast.literal_eval(args.kernel_bandwidth_list))
"""if args.data_type == 'Synthetic':
    kernel_bandwidth_list = str((args.number_of_features)**(0.5))"""


path = os.getcwd()
exp_directory = f"Experiment_{args.exp_num}"

# Check the existence of the experiment folder, if not exist, create it. If exist, exit the program to avoid overwriting existing data.
if not os.path.exists(os.path.join(path, exp_directory)):
    os.makedirs(os.path.join(path, exp_directory))
    print(f"Created folder: {exp_directory}")
else:
    print(f"Folder already exists: {exp_directory}")
    exit()

path_exp = os.path.join(path, exp_directory)

config = configparser.ConfigParser()

# Save General Values (Common ground of all experiments)
config['General'] = {
    'exp_num': str(args.exp_num),
    'data_type': args.data_type,
    'kernel_type': args.kernel_type,
    'epsilon_list': args.epsilon_list,
    'delta': str(args.delta),
    'kernel_bandwidth_list': kernel_bandwidth_list,
    'max_feature_num': str(args.max_feature_num)
}
if args.data_type == 'Synthetic':
    config['Budget'] = {
        'budget_for_learning': 1.0,
        'budget_for_parameter_selection': 0,
        'budget_for_learning_nystrom': 0.8,
        'budget_for_parameter_selection_nystrom': 0,
        'budget_for_parameter_selection_featuremap': 0.2
    }
else:
    config['Budget'] = {
        'budget_for_learning': 0.7,
        'budget_for_parameter_selection': 0.3,
        'budget_for_learning_nystrom': 0.7,
        'budget_for_parameter_selection_nystrom': 0.2,
        'budget_for_parameter_selection_featuremap': 0.1
    }

config['Tight_Composition'] = {
    'alpha_min': 1.00001,
    'alpha_max': 1000,
    'alpha_len': 10000,
    'lambda_min': -17,
    'lambda_max': 2.5,
    'lambda_len': 100
}
if args.kernel_type == 'rbf':
    config['RBF_Kernel'] = {
        "kappa": str(1),
    }

if args.data_type == 'Synthetic':
    np.random.seed(args.random_seed)

    points=np.random.rand(args.number_of_coefficients, args.number_of_features)
    coefficient = np.random.rand(args.number_of_coefficients)

    config['Synthetic_Data'] = {
        'train_sample_size': str(args.sample_size),
        'test_sample_size': str(args.sample_size),
        'number_of_features': str(args.number_of_features),
        'number_of_coefficients': str(args.number_of_coefficients),
        'noise_level': str(args.noise_level),
        'random_seed': str(args.random_seed)
    }

    config['Detail'] = {
        'mean_Points': np.mean(points),
        'std_Points': np.std(points),
        'mean_Coefficients': np.mean(coefficient),
        'std_Coefficients': np.std(coefficient)
    }

    np.savez(os.path.join(path_exp, "experiment_setting.npz"), points = points, coeffs = coefficient)
elif args.data_type == 'YearPredictionMSD':
    args.sample_size = 463715
    args.number_of_features = 90

    config[args.data_type+'_Data'] = {
        'train_sample_size': 2000,#412276,
        'test_sample_size': 2000,#51535,
        'val_sample_size': 2000,#51534,
        'number_of_features': 90,
        'y_upper_bound': 44.5,
        'y_lower_bound': -44.5
    }
elif args.data_type == 'GasSensorArrayDrift':

    config[args.data_type+'_Data'] = {
        'train_sample_size': 2000,#9737,
        'test_sample_size': 2000,#2087,
        'val_sample_size': 2000,#2086,
        'number_of_features': 128,
        'y_upper_bound': 1,
        'y_lower_bound': -0.2
    }
elif args.data_type == 'pumadyn-32fh' or args.data_type == 'pumadyn-32fm' or args.data_type == 'pumadyn-32nh' or args.data_type == 'pumadyn-32nm':

    config[args.data_type+'_Data'] = {
        'train_sample_size': 2000,#5735,
        'test_sample_size': 2000,#1228,
        'val_sample_size': 2000,#1227,
        'number_of_features': 32,
        'y_upper_bound': 5,
        'y_lower_bound': -5
    }
elif args.data_type == 'SUSY':
    config[args.data_type+'_Data'] = {
        'train_sample_size': 2000,#400000,
        'test_sample_size': 2000,#50000,
        'val_sample_size': 2000,#50000,
        'number_of_features': 18,
        'y_upper_bound': 1,
        'y_lower_bound': 0
    }
elif args.data_type == 'HIGGS':
    config[args.data_type+'_Data'] = {
        'train_sample_size': 2000,#8800000,
        'test_sample_size': 2000,#1100000,
        'val_sample_size': 2000,#1100000,
        'number_of_features': 28,
        'y_upper_bound': 1,
        'y_lower_bound': 0
    }
elif args.data_type == 'MNIST':
    config[args.data_type+'_Data'] = {
        'train_sample_size': 2000,#56000,
        'test_sample_size': 2000,#7000,
        'val_sample_size': 2000,#7000,
        'number_of_features': 784,
        'y_upper_bound': 1,
        'y_lower_bound': -0.12
    }
elif args.data_type == 'QSAR':
    config[args.data_type+'_Data'] = {
        'train_sample_size': 382,#56000,
        'test_sample_size': 82,#7000,
        'val_sample_size': 82,#7000,
        'number_of_features': 8,
        'y_upper_bound': 10,
        'y_lower_bound': -1
    }
elif args.data_type == 'Bank':
    config[args.data_type+'_Data'] = {
        'train_sample_size': 960,#56000,
        'test_sample_size': 206,#7000,
        'val_sample_size': 206,#7000,
        'number_of_features': 4,
        'y_upper_bound': 1,
        'y_lower_bound': 0
    }
elif args.data_type == 'magic04':
    config[args.data_type+'_Data'] = {
        'train_sample_size': 2000,#56000,
        'test_sample_size': 2000,#7000,
        'val_sample_size': 2000,#7000,
        'number_of_features': 10,
        'y_upper_bound': 1,
        'y_lower_bound': 0
    }
with open(os.path.join(path_exp, 'experiment_settings.ini'), 'w') as configfile:
    config.write(configfile)
