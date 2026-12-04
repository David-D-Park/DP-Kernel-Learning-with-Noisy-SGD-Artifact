import os
import gzip
import numpy as np
import configparser
from sklearn.preprocessing import StandardScaler
from sklearn.utils import shuffle

def dataset_preprocessing(exp_num, name):
    # 1. Setup paths
    path = os.path.join(os.getcwd(), name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"The directory {path} does not exist.")
    
    # 2. Locate and validate the file target structures
    target_files = []
    is_pumadyn_gz = False
    is_susy_gz = False
    is_higgs_gz = False
    is_qsar_csv = False
    is_gas_sensor_dat = False
    is_mnist_csv = False
    is_bank_text = False
    is_magic04_data = False
    
    pumadyn_gz_path = os.path.join(path, 'Dataset.data.gz')
    qsar_gz_path = os.path.join(path, 'qsar_aquatic_toxicity.csv')
    susy_gz_path = os.path.join(path, 'SUSY.csv.gz')
    higgs_gz_path = os.path.join(path, 'HIGGS.csv.gz')
    mnist_train_path = os.path.join(path, 'mnist_train.csv')
    mnist_test_path = os.path.join(path, 'mnist_test.csv')
    bank_text_path = os.path.join(path, 'Bank.txt') 
    magic04_path = os.path.join(path, 'magic04.data')

    # Check A: Pumadyn compressed archive
    if os.path.exists(pumadyn_gz_path):
        target_files = [pumadyn_gz_path]
        is_pumadyn_gz = True
    # Check B: SUSY compressed CSV archive
    elif os.path.exists(susy_gz_path):
        target_files = [susy_gz_path]
        is_susy_gz = True
    # Check B: HIGGS compressed CSV archive
    elif os.path.exists(higgs_gz_path):
        target_files = [higgs_gz_path]
        is_higgs_gz = True
    # Check C: QSAR CSV archive
    elif os.path.exists(qsar_gz_path):
        target_files = [qsar_gz_path]
        is_qsar_csv = True
    # Check C: MNIST Train/Test CSV splits
    elif os.path.exists(mnist_train_path) and os.path.exists(mnist_test_path):
        target_files = [mnist_train_path, mnist_test_path]
        is_mnist_csv = True
    # Check D: Bank text file
    elif os.path.exists(bank_text_path):
        target_files = [bank_text_path]
        is_bank_text = True
    # Check E: magic04 data file
    elif os.path.exists(magic04_path):
        target_files = [magic04_path]
        is_magic04_data = True
    else:
        # Check D: GasSensorArrayDrift batches (batch1.dat to batch10.dat)
        dat_files = [os.path.join(path, f"batch{i}.dat") for i in range(1, 11)]
        if all(os.path.exists(f) for f in dat_files):
            target_files = dat_files
            is_gas_sensor_dat = True
        else:
            # Check E: Standard single text files (e.g., YearPredictionMSD)
            for file in os.listdir(path):
                if name in file and file.endswith('.txt'):
                    target_files = [os.path.join(path, file)]
                    break
                
    if not target_files:
        raise FileNotFoundError(f"No valid file architecture found for '{name}' in {path}.")

    # 3. Read sample sizes from experiment_settings.ini
    config_path = os.path.join(os.getcwd(), f"Experiment_{exp_num}", 'experiment_settings.ini')
    config = configparser.ConfigParser()
    
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found at {config_path}")
        
    config.read(config_path)
    try:
        train_sample_size = int(config.get(name+'_Data', 'train_sample_size'))
        test_sample_size = int(config.get(name+'_Data', 'test_sample_size'))
        val_sample_size = int(config.get(name+'_Data', 'val_sample_size'))
    except (configparser.NoSectionError, configparser.NoOptionError):
        raise KeyError(f"Section '{name}_Data' or sample keys missing in {config_path}")

    # 4. Read and Partition the dataset based on layout structure types
    if is_pumadyn_gz:
        print(f"Reading compressed Pumadyn archive: {target_files[0]}")
        with gzip.open(target_files[0], 'rt') as f:
            raw_data = np.loadtxt(f, comments='#')
            data = np.hstack((raw_data[:, -1:], raw_data[:, :-1]))
        
        data = shuffle(data, random_state=42)
        val_end_idx = train_sample_size + val_sample_size
        train_chunk = data[0:train_sample_size, :]
        val_chunk = data[train_sample_size:val_end_idx, :]
        test_chunk = data[val_end_idx:val_end_idx + test_sample_size, :]
        
    elif is_susy_gz:
        print(f"Reading compressed SUSY archive: {target_files[0]}")
        with gzip.open(target_files[0], 'rt') as f:
            # SUSY is comma-delimited text. We stream it efficiently into loadtxt.
            data = np.loadtxt(f, delimiter=',')
            
        data = shuffle(data, random_state=42)
        val_end_idx = train_sample_size + val_sample_size
        train_chunk = data[0:train_sample_size, :]
        val_chunk = data[train_sample_size:val_end_idx, :]
        test_chunk = data[val_end_idx:val_end_idx + test_sample_size, :]
    elif is_higgs_gz:
        print(f"Reading compressed HIGGS archive: {target_files[0]}")
        with gzip.open(target_files[0], 'rt') as f:
            # SUSY is comma-delimited text. We stream it efficiently into loadtxt.
            data = np.loadtxt(f, delimiter=',')
            
        data = shuffle(data, random_state=42)
        val_end_idx = train_sample_size + val_sample_size
        train_chunk = data[0:train_sample_size, :]
        val_chunk = data[train_sample_size:val_end_idx, :]
        test_chunk = data[val_end_idx:val_end_idx + test_sample_size, :]

    elif is_qsar_csv:
        print(f"Reading QSAR CSV file: {target_files[0]}")
        data = np.loadtxt(target_files[0], delimiter=';')
        
        data = shuffle(data, random_state=42)
        val_end_idx = train_sample_size + val_sample_size
        train_chunk = data[0:train_sample_size, :]
        val_chunk = data[train_sample_size:val_end_idx, :]
        test_chunk = data[val_end_idx:val_end_idx + test_sample_size, :]

    elif is_bank_text:
        print(f"Reading Bank text file: {target_files[0]}")
        data = np.loadtxt(target_files[0], delimiter=',')
        
        data = shuffle(data, random_state=42)
        val_end_idx = train_sample_size + val_sample_size
        train_chunk = data[0:train_sample_size, :]
        val_chunk = data[train_sample_size:val_end_idx, :]
        test_chunk = data[val_end_idx:val_end_idx + test_sample_size, :]
    elif is_magic04_data:
        print(f"Reading magic04 data file: {target_files[0]}")
        # 1. Load the entire file as strings
        data = np.loadtxt(target_files[0], delimiter=',', dtype=str)

        # 2. Convert the last column labels to binary (1 or 0) as strings
        data[:, -1] = np.where(data[:, -1] == 'g', '1', '0')

        # 3. Cast the entire array to floats for machine learning processing
        data = data.astype(float)
        
        data = shuffle(data, random_state=42)

        val_end_idx = train_sample_size + val_sample_size
        train_chunk = data[0:train_sample_size, :]
        val_chunk = data[train_sample_size:val_end_idx, :]
        test_chunk = data[val_end_idx:val_end_idx + test_sample_size, :]
    elif is_gas_sensor_dat:
        print(f"Compiling and parsing 10 GasSensor batch files from {path}...")
        combined_batches = []
        for file_path in target_files:
            batch_list = []
            with open(file_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    label = float(parts[0])
                    features = [float(token.split(':')[1]) for token in parts[1:]]
                    batch_list.append([label] + features)
            combined_batches.append(np.array(batch_list))
        data = np.vstack(combined_batches)
        
        data = shuffle(data, random_state=42)
        val_end_idx = train_sample_size + val_sample_size
        train_chunk = data[0:train_sample_size, :]
        val_chunk = data[train_sample_size:val_end_idx, :]
        test_chunk = data[val_end_idx:val_end_idx + test_sample_size, :]
        
    elif is_mnist_csv:
        print(f"Parsing MNIST custom structural split files...")
        # Load train file, skipping the header row
        raw_train_file = np.loadtxt(target_files[0], delimiter=',', skiprows=1)
        raw_train_file = shuffle(raw_train_file, random_state=42)
        
        if raw_train_file.shape[0] < (train_sample_size + val_sample_size):
            raise ValueError(f"mnist_train.csv has only {raw_train_file.shape[0]} rows, but requested Train+Val is {train_sample_size + val_sample_size}.")
            
        train_chunk = raw_train_file[0:train_sample_size, :]
        val_chunk = raw_train_file[train_sample_size:train_sample_size + val_sample_size, :]
        
        # Load test file, skipping the header row
        raw_test_file = np.loadtxt(target_files[1], delimiter=',', skiprows=1)
        raw_test_file = shuffle(raw_test_file, random_state=42)
        
        if raw_test_file.shape[0] < test_sample_size:
            raise ValueError(f"mnist_test.csv has only {raw_test_file.shape[0]} rows, but requested Test is {test_sample_size}.")
            
        test_chunk = raw_test_file[0:test_sample_size, :]
        
    else:
        print(f"Reading standard text data file: {target_files[0]}")
        data = np.loadtxt(target_files[0], delimiter=',')
        
        data = shuffle(data, random_state=42)
        val_end_idx = train_sample_size + val_sample_size
        train_chunk = data[0:train_sample_size, :]
        val_chunk = data[train_sample_size:val_end_idx, :]
        test_chunk = data[val_end_idx:val_end_idx + test_sample_size, :]

    # ==========================================================================
    # --- 5. RE-STACK ORDERED MATRIX GENERATION ---
    # ==========================================================================
    stacked_data = np.vstack((train_chunk, val_chunk, test_chunk))

    # 6. Split Response and Features from the ordered continuum matrix
    if is_qsar_csv or is_bank_text or is_magic04_data:
        y = stacked_data[:, -1]
        X = stacked_data[:, :-1]
        if y.ndim == 1:
            y = y.reshape(-1, 1)  # Ensure y is a column vector
    else:
        y = stacked_data[:, 0:1]
        X = stacked_data[:, 1:]

    # 7. Standardize features based strictly on the Train window (0 : train_sample_size)
    X_train = X[0:train_sample_size, :]
    
    scaler = StandardScaler()
    scaler.fit(X_train)
    
    X_scaled = scaler.transform(X)

    # 8. Recombine and Reshape to standard 3D framework layout standard
    combined = np.hstack((y, X_scaled))
    final_output = combined.reshape(1, combined.shape[0], combined.shape[1])

    # 9. Save as numpy binary file
    save_path = os.path.join(path, f"data_to_use.npy")
    np.save(save_path, final_output)
    
    print(f"File saved to {save_path} with shape {final_output.shape}")
    print(f"-> Sub-splits check: Train={train_sample_size}, Val={val_sample_size}, Test={test_sample_size}")
    return final_output