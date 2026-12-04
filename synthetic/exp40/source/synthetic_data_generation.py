import numpy as np

import configparser
import os
import scipy

import argparse

"""
python synthetic_data_generation.py --exp 37 --num 10

"""
# Initialize the parser
parser = argparse.ArgumentParser(description="Select Experimental Setting") # Description of the program

parser.add_argument('--exp', type=int, help='Experimental setting', default=1) # Argument for selecting the experimental setting, default is 1
parser.add_argument('--num', type=int, help='Number of data generations', default=10) # Argument for selecting the experimental setting, default is 1

# Parse the arguments from the terminal
args = parser.parse_args()

# Access the variable
exp = args.exp
exp_num = args.num

print(f"Data Generating for experimental setting: {exp}")
print(f"Number of data generations: {exp_num}")

path_exp = os.path.join(os.getcwd(), f"Experiment_{exp}") # Define the file path

if not os.path.exists(path_exp):
    print(f"Experiment folder does not exist: Experiment_{exp}.")
    exit()

if not os.path.exists(os.path.join(path_exp, 'experiment_setting.npz')):
    print(f"Experiment setting file does not exist: experiment_setting.npz in Experiment_{exp}.")
    exit()

config = configparser.ConfigParser()
config.read(os.path.join(path_exp, 'experiment_settings.ini'))

data_type = config.get('General', 'data_type')
if data_type != 'Synthetic':
    print(f"Data type is not Synthetic, but {data_type}. Data generation is only for synthetic data. Please check the data type in the config file.")
    exit()

kernel_type = config.get('General', 'kernel_type')

def kernel_assiganment(kernel_type):
    if kernel_type.lower() == 'rbf':
        return rbf_kernel
    else:
        print(f"Kernel type {kernel_type} is not supported. Please check the kernel type in the config file.")
        exit()


def rbf_kernel(X, Y, kernel_bandwidth):
    """
    Compute the Gaussian (RBF) kernel matrix between two input matrices.

    Parameters:
        X (np.ndarray): An n x d input matrix.
        Y (np.ndarray): An m x d input matrix.
        sigma (float): The bandwidth parameter for the Gaussian kernel.

    Returns:
        np.ndarray: The kernel matrix of shape n x m.
    """
    # Compute the squared Euclidean distance between each pair of points
    X_norm = np.sum(X ** 2, axis=1).reshape(-1, 1)
    Y_norm = np.sum(Y ** 2, axis=1).reshape(1, -1)
    distances_2 = X_norm + Y_norm - 2 * np.dot(X, Y.T)

    # Apply the Gaussian kernel formula
    kernel_matrix = np.exp(-distances_2 / (2*kernel_bandwidth ** 2))
    return kernel_matrix

def data_generation(n_train, n_test, n_val, kernel_bandwidth, coeffs, points, noise):
    # 1. Generate a single combined data matrix to ensure uniform spatial coverage
    total_samples = n_train + n_test + n_val
    X_pool = np.random.rand(total_samples, points.shape[1])
    
    # 2. Compute signals on the unified pool
    pool_signals = np.matmul(kernel_assiganment(kernel_type)(X_pool, points, kernel_bandwidth), coeffs)
    if len(pool_signals.shape) > 1:
        pool_signals = pool_signals.reshape(pool_signals.shape[0])
        
    # 3. Add noise uniformly across the pool
    trunc_normal = scipy.stats.truncnorm(-1, 1, loc=0, scale=1)
    noises = noise * trunc_normal.rvs(total_samples)
    Y_pool = pool_signals + noises
    
    # 4. Create a completely random index mask to split the pool
    # This guarantees that train and test share the exact same sparse spatial pockets
    indices = np.arange(total_samples)
    np.random.shuffle(indices)
    
    train_idx = indices[:n_train]
    holdout_idx = indices[n_train:]
    
    X_train, Y_train = X_pool[train_idx], Y_pool[train_idx]
    X_holdout, Y_holdout = X_pool[holdout_idx], Y_pool[holdout_idx]
    
    # Since every RBF kernel value lies in [0, 1], a valid uniform signal
    # bound is the larger of the total positive and total negative coefficient
    # mass.  Do not cap individual coefficients at one: that would understate
    # the bound whenever a coefficient has magnitude greater than one.
    positive_mass = np.sum(np.clip(coeffs, 0, None))
    negative_mass = np.sum(np.clip(-coeffs, 0, None))
    max_y = noise + max(positive_mass, negative_mass)
    return X_train, Y_train, X_holdout, Y_holdout, max_y

# Accessing values
kernel_bandwidth_list_str = config.get('General', 'kernel_bandwidth_list')
if len(kernel_bandwidth_list_str.split(',')) == 2:
    kernel_bandwidth_list = float(eval(kernel_bandwidth_list_str.split(',')[0]))
    kernel_bandwidth  = np.ones((1,))* kernel_bandwidth_list
else:
    kernel_bandwidth  = np.array(eval(kernel_bandwidth_list_str))

if kernel_bandwidth.ndim == 0:
    kernel_bandwidth = np.atleast_1d(kernel_bandwidth)


train_sample_size = config.getint('Synthetic_Data', 'train_sample_size')
test_sample_size = config.getint('Synthetic_Data', 'test_sample_size')
val_sample_size = config.getint('Synthetic_Data', 'val_sample_size', fallback=0)
number_of_features = config.getint('Synthetic_Data', 'number_of_features')
number_of_coefficients = config.getint('Synthetic_Data', 'number_of_coefficients')
noise_level = config.getfloat('Synthetic_Data', 'noise_level')
random_seed = config.getint('Synthetic_Data', 'random_seed')

try:
    generated_data_num = config.getint('Generation', 'generated_data_num')
    print(f"Generated data number specified in the config file: {generated_data_num}")
except:
    generated_data_num = 0
    print("No generated data number specified in the config file. Setting generated_data_num to 0.")

path_data = os.path.join(path_exp, "generated_data")
if not os.path.exists(path_data):
    print(f"Folder 'generated_data' does not exist. Creating folder for generated data.")
    os.makedirs(path_data)
    print(f"Folder 'generated_data' created.")
else:
    print(f"Folder 'generated_data' already exists.")

np.random.seed(random_seed)
with np.load(os.path.join(path_exp, "experiment_setting.npz")) as data:
    points=data["points"]
    coeffs = data['coeffs']
    generated_data_directory = "generated_data.npy"
    path_generated_data = os.path.join(path_data, generated_data_directory)
    theoretical_y_bound_directory = "theoretical_y_bounds.npy"
    path_theoretical_y_bounds = os.path.join(path_data, theoretical_y_bound_directory)
    if not os.path.exists(path_generated_data) and generated_data_num == 0:
        total_data = None
        total_theoretical_y_bounds = None
    elif os.path.exists(path_generated_data) and generated_data_num != 0:
        total_data = np.load(path_generated_data)
        total_theoretical_y_bounds = np.load(path_theoretical_y_bounds)
    else:
        print(f"Existence of previous dataset: {os.path.exists(path_generated_data)}")
        print("The generated data directory and the generated data number in the config file are not consistent. Please check the generated data directory and the generated data number in the config file.")
        exit()

    for i in range(0, generated_data_num+1):
        X_train,Y_train,X_test,Y_test,max_y=data_generation(train_sample_size,
                                                            test_sample_size,
                                                            val_sample_size,
                                                            kernel_bandwidth,
                                                            coeffs,
                                                            points,
                                                            noise_level)
    for i in range(generated_data_num+1, exp_num+1):
        print(f"Data Generation {i}/{exp_num}")
        
        X_train,Y_train,X_test,Y_test,max_y=data_generation(train_sample_size,
                                                            test_sample_size,
                                                            val_sample_size,
                                                            kernel_bandwidth,
                                                            coeffs,
                                                            points,
                                                            noise_level)
        if total_data is None:
            X_total = np.concatenate((X_train, X_test), axis=0)
            Y_total = np.concatenate((Y_train, Y_test), axis=0)
            total_data = np.concatenate((Y_total.reshape(-1, 1), X_total), axis=1)
            total_data = total_data[np.newaxis, ...] # add a new axis for the data generation index
            total_theoretical_y_bounds = np.array([max_y])
        else:
            X_total = np.concatenate((X_train, X_test), axis=0)
            Y_total = np.concatenate((Y_train, Y_test), axis=0)
            data = np.concatenate((Y_total.reshape(-1, 1), X_total), axis=1)
            data = data[np.newaxis, ...] # add a new axis for the data generation index
            total_data = np.concatenate((total_data, data), axis=0)
            total_theoretical_y_bounds = np.concatenate((total_theoretical_y_bounds, np.array([max_y])), axis=0)
    print("Saving generated data...")
    np.save(path_generated_data, total_data)
    np.save(path_theoretical_y_bounds, total_theoretical_y_bounds)
    config_new = configparser.ConfigParser()
    train_targets = total_data[:, :train_sample_size, 0]
    mean_train_y = np.mean(train_targets, axis=1)
    max_train_y = np.max(train_targets, axis=1)

    config_new['Data_info'] = {'shape': total_data.shape, 
                               'train_sample_size': str(train_sample_size), 
                               'test_sample_size': str(test_sample_size),
                               'val_sample_size': str(val_sample_size),
                               'number_of_features': str(number_of_features),
                               'description': f"The first column is the target variable, and the rest are the features. The first {train_sample_size} rows are training data, the next {test_sample_size} rows are test data, and the final {val_sample_size} rows are validation data."}

    data_stats = np.stack([max_train_y, mean_train_y, total_theoretical_y_bounds], axis=0)

    config_new['Data_stats'] = {'data_stats_shape': str(data_stats.shape),
                                'max_train_y_shape': str(max_train_y.shape[0]),
                                'mean_train_y_shape': str(mean_train_y.shape[0]),
                                'theoretical_y_bounds_shape': str(total_theoretical_y_bounds.shape[0]),
                                'Average_max_train_y': str(np.mean(max_train_y)),
                                'Average_mean_train_y': str(np.mean(mean_train_y)),
                                'Average_theoretical_y_bounds': str(np.mean(total_theoretical_y_bounds))}

    with open(os.path.join(path_data, "dataset_info.ini"), 'w') as configfile:
        config_new.write(configfile)
    np.savez(os.path.join(path_data, "data_stats"), data_stats)



config['Generation'] = {'generated_data_num': exp_num}
with open(path_exp+'/experiment_settings.ini', 'w') as configfile:
    config.write(configfile)
