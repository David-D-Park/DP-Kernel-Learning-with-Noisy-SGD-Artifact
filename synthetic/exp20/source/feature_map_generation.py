import numpy as np
import configparser
import argparse
import os
import psutil
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from diffprivlib.models import KMeans
from scipy.stats import truncnorm
import h5py
import ast
from data_preprocessing import dataset_preprocessing

from sklearn.utils import check_array

# Define a manual validation function that matches what diffprivlib expects
def manual_validate_data(self, X, **kwargs):
    # diffprivlib calls this with: X, accept_sparse=False, dtype=[np.float64, np.float32]
    # We use sklearn's public check_array to do the work safely
    return check_array(X, accept_sparse=kwargs.get('accept_sparse', False))

# Inject it into the KMeans class
KMeans._validate_data = manual_validate_data
"""
python feature_map_generation.py --exp_num 37 --feature_map_type 'Random Fourier Features' --random_seed 153
python feature_map_generation.py --exp_num 35 --feature_map_type 'Random Projections' --random_seed 153
python feature_map_generation.py --exp_num 34 --feature_map_type 'Nystrom' --random_seed 153
"""

parser = argparse.ArgumentParser(description="Select Feature Map Setting") # Description of the program

parser.add_argument('--exp_num', type=int, help='Experiment Number', default=1) # Argument for selecting the experiment number, default is 1
parser.add_argument('--feature_map_type', type=str, help='Feature Map Type', default='Random Fourier Features', choices=['Random Fourier Features',
                                                                                                                          'Random Projections',
                                                                                                                           'Nystrom' ]) # Argument for selecting the feature map types, default is 'Random Fourier Features'
parser.add_argument('--loading_data_type', type=str, help='Loading Data Type', default='numpy', choices=['numpy', 'h5py']) # Argument for selecting the maximum number of RFF features, default is None, which means it will be determined by the experiment settings in the config file.
parser.add_argument('--random_seed', type=int, help='Random Seed', default=153) # Argument for selecting the random seed, default is 153
parser.add_argument('--threshold_list', type=str, help='Threshold for Nystrom', default='0.01,0.05,0.1,0.5') # Argument for selecting the threshold for selecting the feature map type when the available memory size is less than 4 GB, default is 0.5

args = parser.parse_args()

config_general = configparser.ConfigParser()

path = os.getcwd()
path_exp = os.path.join(path, f"Experiment_{args.exp_num}")
config_general.read(os.path.join(path_exp, 'experiment_settings.ini'))

data_type = config_general['General']['data_type']
kernel_type = config_general['General']['kernel_type']
max_feature_num = int(config_general['General']['max_feature_num'])
kernel_bandwidth_list = config_general['General']['kernel_bandwidth_list']

if len(kernel_bandwidth_list.split(',')) == 2:
    kernel_bandwidth_list = float(eval(kernel_bandwidth_list.split(',')[0]))
    kernel_bandwidth_array = np.ones((1,))* kernel_bandwidth_list
else:
    kernel_bandwidth_array = np.array(eval(kernel_bandwidth_list))

epsilon_list = [float(eval(sig)) for sig in config_general['General']['epsilon_list'].split(',')]
epsilon_array = np.asarray(epsilon_list)
epsilon_array_for_feature_map = epsilon_array * config_general.getfloat('Budget', 'budget_for_parameter_selection_featuremap')
threshold_list = [float(eval(sig)) for sig in args.threshold_list.split(',')]
threshold_array = np.asarray(threshold_list)

data_category = data_type + '_Data'

train_sample_size = int(config_general[data_category]['train_sample_size'])
test_sample_size = int(config_general[data_category]['test_sample_size'])
number_of_features = int(config_general[data_category]['number_of_features'])

total_sample_size = train_sample_size + test_sample_size


mem = psutil.virtual_memory()
mem_available_gb = mem.available / 1073741824

# Let's determine the storing method
storing_method = None
file_size = None
if data_type == 'Synthetic':
    path_generated_data = os.path.join(path_exp, "generated_data")
    path_whole_data = os.path.join(path_generated_data, "generated_data.npy")
    generated_data_num = int(config_general['Generation']['generated_data_num'])
    file_size = total_sample_size * max_feature_num *generated_data_num * 4 / 1073741824 # in GB
    if args.feature_map_type == 'Nystrom':
        file_size = (min(max_feature_num, train_sample_size)**2 +train_sample_size)* len(epsilon_list) * len(threshold_list)*generated_data_num * 4 / 1073741824
else:
    path_real_data = os.path.join(path, data_type)
    path_whole_data = os.path.join(path_real_data, 'data_to_use.npy')
    if not os.path.exists(path_whole_data):
        print('Making feature')
        dataset_preprocessing(args.exp_num, data_type)
    
    file_size = total_sample_size * max_feature_num * 4 / 1073741824 # in GB
    if args.feature_map_type == 'Nystrom':
        file_size = (min(max_feature_num, train_sample_size)**2 +train_sample_size)* len(epsilon_list) * len(threshold_list)* 4 / 1073741824

print(f"The total file size: {file_size:.2f} GB.")
print(f"The available memory size is {mem_available_gb:.2f} GB.")
storing_method = 'numpy'

# Let's forget about lazy loading for now, and just focus on the npz and h5py files. 
if storing_method == 'lazy_loading':
    print("The storing method is lazy loading, which is not implemented yet. We will implement it in the future.")
    exit()

def feature_map_generation(X):
    if args.feature_map_type == 'Random Fourier Features':
        return rff(X, random_state=args.random_seed)
    elif args.feature_map_type == 'Random Projections':
        return rp(X, random_state=args.random_seed)
    elif args.feature_map_type == 'Nystrom':
        np.random.seed(args.random_seed)
        return nystrom(X)
    else:
        print(f"Feature map type {args.feature_map_type} is not supported yet. We will implement it in the future.")
        exit()

import numpy as np

def rff(X, kernel_type='RBF', random_state=None, batch_size=1000):
    """
    CPU-only RFF implementation.
    X shape: (k, n, d)
    """
    k, n, d = X.shape
    len_sig = len(kernel_bandwidth_array)
    
    if random_state is not None:
        np.random.seed(random_state)

    # 1. Generate W and b on CPU
    if kernel_type.upper() == 'RBF':
        # Generate standard normal projection vectors
        W = np.random.normal(0, 1, size=(d, max_feature_num, len_sig))
        
        # CORRECT MATH: Divide by kernel bandwidth instead of multiplying
        W /= np.array(kernel_bandwidth_array)[None, None, :]
    else:
        raise NotImplementedError(f"Kernel {kernel_type} not supported.")

    b = np.random.uniform(0, 2*np.pi, size=(max_feature_num, len_sig))

    # 2. Prepare output container using Memory Mapping
    # This creates a file on disk instead of using 300GB of RAM
    save_path = os.path.join(os.getcwd(), "Z_feature_map.npy")
    Z = np.memmap(save_path, dtype=np.float64, mode='w+', 
                  shape=(k, n, max_feature_num, len_sig))

    # 3. Batch processing (Keep this logic)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        X_batch = X[:, start:end, :]
        
        proj = np.tensordot(X_batch, W, axes=([-1], [0]))
        proj += b[None, ...]
        
        # This writes directly to the disk file
        Z[:, start:end, :, :] = np.sqrt(2 / max_feature_num) * np.cos(proj)
        
        # Ensure data is flushed to disk
        Z.flush() 
        print(f"{end/n*100:.2f}% Done.", end='\r')
    print()
    return Z

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel

def rp(X, kernel_type='RBF', random_state=None, batch_size=5000):
    k_dim, n_total, d_dim = X.shape
    len_sig = len(kernel_bandwidth_array)
    
    # Pre-allocate output on CPU as float32 to save 50% memory vs float64
    Z = np.zeros((k_dim, n_total, max_feature_num, len_sig), dtype=np.float32)

    for k in range(k_dim):
        X_train = X[k, :train_sample_size, :]
        X_test = X[k, train_sample_size:, :]
        
        for i, sig in enumerate(kernel_bandwidth_array):
            print(f"\nProcessing Data {k+1}, Sigma {sig}...")
            
            if kernel_type.upper() == 'RBF':
                # CRUCIAL: Fix noise bounds to 'fixed' to prevent scikit-learn from optimizing it
                kernel = RBF(length_scale=sig) + WhiteKernel(noise_level=1e-7, noise_level_bounds='fixed')
            else:
                raise ValueError("Only RBF supported.")

            # CRUCIAL FIX: Set optimizer=None to skip hyperparameter tuning entirely.
            # This completely removes the ConvergenceWarning and runs significantly faster.
            gp = GaussianProcessRegressor(kernel=kernel, alpha=1e-7, optimizer=None, random_state=random_state)

            # 1. Generate Training Projections
            feat_batch = 100  # Adjust based on RAM
            for f_start in range(0, max_feature_num, feat_batch):
                f_end = min(f_start + feat_batch, max_feature_num)
                num_to_draw = f_end - f_start
                
                # Z_train_chunk shape: (train_sample_size, num_to_draw)
                Z_train_chunk = gp.sample_y(X_train, n_samples=num_to_draw, random_state=random_state + f_start if random_state else None)
                Z[k, :train_sample_size, f_start:f_end, i] = Z_train_chunk / np.sqrt(max_feature_num)
                
                # 2. Generate Test Projections via Prediction
                for f_idx in range(f_start, f_end):
                    y_train_feat = Z[k, :train_sample_size, f_idx, i] * np.sqrt(max_feature_num)
                    
                    # Fit with optimizer=None simply caches training values for fast prediction
                    gp.fit(X_train, y_train_feat)
                    
                    # Predict test data in batches to avoid OOM
                    test_n = X_test.shape[0]
                    for t_start in range(0, test_n, batch_size):
                        t_end = min(t_start + batch_size, test_n)
                        y_pred = gp.predict(X_test[t_start:t_end, :])
                        Z[k, train_sample_size + t_start : train_sample_size + t_end, f_idx, i] = y_pred / np.sqrt(max_feature_num)

    return Z


def nystrom(X,ernel_type='RBF', batch_size=100):
    
    k_dim, total_sample_size, _ = X.shape
    M_max = min(max_feature_num, train_sample_size)
    num_th = len(threshold_array)
    num_eps = len(epsilon_array_for_feature_map)
    num_bw = len(kernel_bandwidth_array)
    
    # 1. Landmark Generation
    landmarks = np.empty((num_th, num_eps, k_dim), dtype=object)
    
    for i_th, m_0 in enumerate(threshold_array):
        for i_eps, eps in enumerate(epsilon_array_for_feature_map):
            num_cl = int(np.clip(train_sample_size * m_0 * eps, 2, M_max))
            
            for i_data in range(k_dim):
                data_to_fit = X[i_data, :train_sample_size, :]
                
                # KMeans to find initial clusters
                safe_min, safe_max = -10.0, 10.0
                data_to_fit = np.clip(data_to_fit, safe_min, safe_max)

                # Now pass these public bounds to KMeans to satisfy diffprivlib
                kmeans = KMeans(
                    n_clusters=num_cl, 
                    bounds=(safe_min, safe_max), 
                    epsilon=eps
                ).fit(data_to_fit)
                l_kmeans = kmeans.cluster_centers_
                
                if num_cl < M_max:
                    # vectorized distance to find nearest neighbors
                    sq_norms = np.sum(l_kmeans**2, axis=1)
                    dist_matrix = sq_norms[:, None] + sq_norms[None, :] - 2 * np.dot(l_kmeans, l_kmeans.T)
                    np.fill_diagonal(dist_matrix, np.inf)
                    nearest_dist = np.sqrt(np.maximum(np.min(dist_matrix, axis=1), 1e-10))
                    
                    # Vectorized Truncated Normal Sampling
                    num_to_sample = M_max - num_cl
                    indices = np.arange(num_to_sample) % num_cl
                    centers = l_kmeans[indices]
                    scales = nearest_dist[indices] / 2
                    
                    a, b = (0 - centers) / scales[:, None], (1 - centers) / scales[:, None]
                    l_rs = truncnorm.rvs(a, b, loc=centers, scale=scales[:, None])
                    landmarks[i_th, i_eps, i_data] = np.vstack([l_kmeans, l_rs])
                else:
                    landmarks[i_th, i_eps, i_data] = l_kmeans

    # 2. Kernel Matrix Calculations (Memory Efficient)
    # Warning: (Th, Eps, K, N, M) is HUGE. We add a Bandwidth dimension too.
    # To save RAM, we only pre-allocate if strictly necessary.
    out_evals = np.zeros((num_th, num_eps, num_bw, k_dim, total_sample_size, M_max))
    out_mats = np.zeros((num_th, num_eps, num_bw, k_dim, M_max, M_max))

    for i_th in range(num_th):
        for i_eps in range(num_eps):
            for i_data in range(k_dim):
                L = landmarks[i_th, i_eps, i_data]
                L_norm = np.sum(L**2, axis=1)
                
                for i_bw, bw in enumerate(kernel_bandwidth_array):
                    # K(L, L)
                    dist_LL = L_norm[:, None] + L_norm[None, :] - 2 * np.dot(L, L.T)
                    out_mats[i_th, i_eps, i_bw, i_data] = np.exp(-dist_LL / (2 * bw**2))
                    
                    # Batch processing for K(X, L)
                    for start in range(0, total_sample_size, batch_size):
                        end = min(start + batch_size, total_sample_size)
                        X_chunk = X[i_data, start:end, :]
                        X_norm = np.sum(X_chunk**2, axis=1)
                        
                        dist_XL = X_norm[:, None] + L_norm[None, :] - 2 * np.dot(X_chunk, L.T)
                        out_evals[i_th, i_eps, i_bw, i_data, start:end, :] = np.exp(-dist_XL / (2 * bw**2))
                        
    return out_mats, out_evals, landmarks

def verify_pipeline_via_adversarial_validation(Z_train_zarr, Z_test_zarr):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score
    
    print("\n" + "="*80)
    print("RUNNING ADVERSARIAL VALIDATION ML DIAGNOSTIC")
    print("="*80)
    
    # 1. Extract raw feature arrays
    z_train_raw = np.array(Z_train_zarr)
    z_test_raw = np.array(Z_test_zarr)
    
    # 2. Build the adversarial dataset
    X_adv = np.concatenate([z_train_raw, z_test_raw], axis=0)
    y_adv = np.concatenate([np.zeros(z_train_raw.shape[0]), np.ones(z_test_raw.shape[0])], axis=0)
    
    # 3. Train the linear classifier
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_adv, y_adv)
    
    preds = clf.predict(X_adv)
    
    # ==========================================================================
    # --- METRIC UPGRADE: IMPROVING IMBALANCED EVALUATION ---
    # ==========================================================================
    balanced_acc = balanced_accuracy_score(y_adv, preds)
    kappa = cohen_kappa_score(y_adv, preds)
    
    print(f"-> Discriminator Balanced Accuracy: {balanced_acc * 100:.2f}% (50% is pure guessing)")
    print(f"-> Discriminator Cohen's Kappa: {kappa:.4f} (0.0 is pure guessing)")
    
    print("-"*80)
    # Balanced accuracy stays strictly at 50% if the model is just exploiting the 7/3 split size
    if balanced_acc > 0.65:
        print("DIAGNOSIS VERIFIED: GENUINE FEATURE SPACE MISMATCH")
        print("Even accounting for class imbalance, the model easily separates train and test.")
    else:
        print("DIAGNOSIS VERIFIED: FEATURE DISTRIBUTIONS ARE PERFECTLY SANE")
        print("The features themselves are perfectly mixed and indistinguishable.")
    print("="*80 + "\n")


feature_maps_directory = "feature_maps"
path_feature_maps = os.path.join(path_exp, feature_maps_directory)
if not os.path.exists(path_feature_maps):
    os.makedirs(path_feature_maps)
    print(f"Created folder: {feature_maps_directory}")
else:
    print(f"Folder already exists: {feature_maps_directory}")
np.save(os.path.join(path_feature_maps,'hyperparam_nystrom_kmeanthresholds.npy'), threshold_array)
config_new = configparser.ConfigParser()

if args.loading_data_type == 'numpy':
    print(f"Loading data with numpy files.")
    whole_data = np.load(path_whole_data)
    X = whole_data[..., 1:] # the first column is the target variable, and the rest are the features

    # Shuffle both X and Y with the exact same permutation map
    # =============================
    print(X.shape)
    if data_type == 'Synthetic':
        #X_train_mean = np.mean(X[:, :train_sample_size, :], axis=1)
        #X_train_std = np.std(X[:, :train_sample_size, :], axis=1)
        description = f"The first column is the number of generated data, the second column is the total sample size, the third column is the projected dimension, and the last column is the kernel bandwidth list. The first {train_sample_size} rows in the second axis are the training data, and the next {test_sample_size} rows in the second axis are the test data."
        scale = f"1/sqrt(M)"
        #X = (X - X_train_mean[:, np.newaxis, :]) / (X_train_std[:, np.newaxis, :] + 1e-8)
    else:
        scale = f"1/sqrt(M)"
        description = f"The first column is the number of generated data, the second column is the total sample size, the third column is the projected dimension, and the last column is the kernel bandwidth list. The first {train_sample_size} rows in the second axis are the training data, and the next {test_sample_size} rows in the second axis are the test data."
elif args.loading_data_type == 'h5py':
    exit(f"Loading data with h5py files is not implemented yet. We will implement it in the future.")

if args.feature_map_type == 'Nystrom':
    kernel_matrices, kernel_evaluations, _ = feature_map_generation(X)
    description = f"The kernel matrices are of shape (len(threshold_list), len(epsilon_list), number of data, M_max, M_max), and the kernel evaluations are of shape (len(threshold_list), len(epsilon_list), number of data, total_sample_size, M_max). The kernel matrices are the kernel evaluations between the landmark points, and the kernel evaluations are the kernel evaluations between the data points and the landmark points. The kernel bandwidth list is {kernel_bandwidth_list}."
    config_new[args.feature_map_type] = {'shape of kernel_matrices': kernel_matrices.shape,
                                            'shape of kernel_evaluations': kernel_evaluations.shape,
                                            'description': description}
else:
    verify_pipeline_via_adversarial_validation(X[0, :train_sample_size, :], X[0, train_sample_size:, :])
    Z = feature_map_generation(X)
    print(Z.shape)
    verify_pipeline_via_adversarial_validation(Z[0, :train_sample_size, :, 0], Z[0, train_sample_size:, :, 0])

    config_new[args.feature_map_type] = {'shape': Z.shape,
                                        'description': description,
                                        'scale': scale}

if storing_method == 'numpy':
    if args.feature_map_type == 'Nystrom':
        np.savez(os.path.join(path_feature_maps, f"{args.feature_map_type}.npz"), kernel_matrices=kernel_matrices, kernel_evaluations=kernel_evaluations)
        np.save(os.path.join(path_feature_maps, f"hyperparam_nystrom_kmeanthresholds.npy"), threshold_array) # the target variable
    else:
        np.save(os.path.join(path_feature_maps, f"{args.feature_map_type}.npy"), Z)
        
elif storing_method == 'h5py':
    with h5py.File(args.feature_map_type+'_results.h5', 'w') as f:
        if args.feature_map_type == 'Nystrom':
            kernel_matrices, kernel_evaluations, _ = feature_map_generation(X)
            f.create_dataset('kernel_matrices', data=kernel_matrices, compression="gzip", compression_opts=4)
            f.create_dataset('kernel_evaluations', data=kernel_evaluations, compression="gzip", compression_opts=4)
            description = f"The kernel matrices are of shape (len(threshold_list), len(epsilon_list), number of data, M_max, M_max), and the kernel evaluations are of shape (len(threshold_list), len(epsilon_list), number of data, total_sample_size, M_max). The kernel matrices are the kernel evaluations between the landmark points, and the kernel evaluations are the kernel evaluations between the data points and the landmark points. The kernel bandwidth list is {kernel_bandwidth_list}."
            config_new[args.feature_map_type] = {'shape of kernel_matrices': kernel_matrices.shape,
                                                 'shape of kernel_evaluations': kernel_evaluations.shape,
                                                 'description': description}
            np.save(os.path.join(path_feature_maps, f"hyperparam_nystrom_kmeanthresholds.npy"), threshold_array) # the target variable
        else:
            f.create_dataset('feature_map', data=Z, compression="gzip", compression_opts=4)
            f.create_dataset('Y', data=whole_data[..., 0], compression="gzip", compression_opts=4) # the target variable

with open(os.path.join(path_feature_maps, "Feature_Map_info.ini"), 'a') as f:
    config_new.write(f)
print(f"Feature map of {args.feature_map_type} saved with numpy files.")