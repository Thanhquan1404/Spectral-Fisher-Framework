from datetime import datetime
import sys
import os
import pandas as pd
import numpy as np
import time
import os
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_score, recall_score, f1_score,
    accuracy_score, matthews_corrcoef
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler, QuantileTransformer, RobustScaler, MinMaxScaler, MaxAbsScaler, Normalizer
from scipy.spatial.distance import cdist
from models.SFF_OD import SFF_OD 
import traceback
import time
import psutil
import gc

# dataset_name1 = np.array([  # Classical Datasets
#     "1_ALOI", "2_annthyroid", "6_cardio", "8_celeba", "9_census", "10_cover", "11_donors", "14_glass",  "20_letter", 
#     "21_Lymphography", "23_mammography", "24_mnist", "27_PageBlocks", "32_shuttle", "36_speech", "37_Stamps", "38_thyroid", "40_vowels", 
#     "44_Wilt"
# ])

dataset_name1 = np.array([
    "11_donors" # Testing in case of different sample sizes 
])

dataset_links = {
    'Classical': './adbench/Classical/',  # Path to Classical domain datasets
}


columns = [
    "Dataset", "Model", "KFold", "Peak Memory (MB)", "Memory Delta Fit (MB)"   
]

sample_sizes = [10000, 
                50000, 100000, 150000, 200000, 250000, 300000, 350000, 400000, 450000, 500000
            ]


output_file = "SFF_computational_efficiency_resource_used_with_different_sample_sizes.csv"

def preprocess_data(train_data, test_data):
    """
    Preprocess the train and test data by separating features and labels,
    and return the preprocessed feature sets and labels.

    Parameters:
    - train_data (pd.DataFrame): The training data which includes both features and labels.
    - test_data (pd.DataFrame): The test data which includes both features and labels.

    Returns:
    - X_train (np.ndarray): The feature set for training data (excluding the labels).
    - y_train (np.ndarray): The label set for training data (the last column).
    - X_test (np.ndarray): The feature set for test data (excluding the labels).
    - y_test (np.ndarray): The label set for test data (the last column).
    """
    print("..............................Data Overview................................")
    print("Train Data Shape:", train_data.shape)
    print("Test Data Shape:", test_data.shape)

    # Convert to numpy for easier manipulation
    X_train_total = train_data.iloc[:, :-1].to_numpy()  # Extract features (all columns except last)
    y_train_total = train_data.iloc[:, -1].to_numpy()   # Extract labels (last column)

    # Filter training data for the class label 0 (normal class)
    X_train = X_train_total[y_train_total == 0]
    y_train = y_train_total[y_train_total == 0]

    print("Train Data Labels [0]:", np.unique(y_train))  # Print the unique labels for training data

    # Prepare test data
    X_test = test_data.iloc[:, :-1].to_numpy()  # Extract features from test data
    y_test = test_data.iloc[:, -1].to_numpy()   # Extract labels from test data

    # Display the number of samples and features in training data
    n_samples = X_train.shape[0]
    n_features = X_train.shape[1]
    print("Number of samples:", n_samples)
    print("Number of features:", n_features)

    # Return the preprocessed data
    return X_train, y_train, X_test, y_test


def Model_evaluating(y_true, y_predict, y_scores ):
    print("..............................Report Parameter...............................")

    mcc = matthews_corrcoef(y_true, y_predict)

    f1 = f1_score(y_true, y_predict)

    ppv = precision_score(y_true, y_predict)

    tpr = recall_score(y_true, y_predict)

    accuracy = accuracy_score(y_true, y_predict)

    AUC = roc_auc_score(y_true, y_scores[:,1])

    AUCPR = average_precision_score(y_true, y_scores[:,1])

    # Print out the evaluation metrics
    print("AUCROC:", AUC * 100)
    print("AUCPR:", AUCPR * 100)
    print("Accuracy:", accuracy * 100)
    print("MCC:", mcc)
    print("F1 score:", f1)
    print("PPV (Precision):", ppv)
    print("TPR (Recall):", tpr)
    return [AUC *100, AUCPR * 100, accuracy * 100, mcc, f1, ppv, tpr]

def load_and_process_dataset(name, domain):
    """
    Load and preprocess a dataset for a given domain and scaler.

    Parameters:
    - name (str): The name of the dataset (e.g., '1_ALOI', '20news_0').
    - domain (str): The domain of the dataset (e.g., 'Classical', 'NLP', 'CV').

    Returns:
    - data (dict): A dictionary containing 'X' (features) and 'y' (labels) if loading is successful.
    """
    try:
        # Construct the dataset path based on the domain
        dataset_path = f"{dataset_links[domain]}{name}.npz"

        # Load the dataset from the path using np.load
        data = np.load(dataset_path, allow_pickle=True)

        # Return the data in the form of {'X': X_data, 'y': y_data}
        return data
    except Exception as e:
        # In case of an error during loading, print the error and return None
        print(f"Error loading {domain} dataset {name}: {e}")
        return None

def Get_Scaler(name):
  # (StandardScaler, MinMaxScaler, RobustScaler, Normalizer)
  if name == "StandardScaler":
    return StandardScaler()
  if name == "MinMaxScaler":
    return MinMaxScaler()
  if name == "RobustScaler":
    return RobustScaler()
  if name == "Normalizer":
    return Normalizer()
  if name == "QuantileTransformer":
      return QuantileTransformer(output_distribution = "normal", random_state=42)
  if name == "MaxAbsScaler":
      return MaxAbsScaler()
  return None


if __name__ == "__main__":
    n_splits = 5
    kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    __SCALER = "StandardScaler"
    output_dir = "./results/RQ4_model_computational_efficiency/RQ4.2_model_computational_efficiency_resource_used_with_different_sample_sizes"
    os.makedirs(output_dir, exist_ok=True)

    process = psutil.Process(os.getpid())

    all_results = []
    for name in dataset_name1:
        for sample_size in sample_sizes:
            data = load_and_process_dataset(name, "Classical")
            if data is None:
                continue

            try:
                features, labels = data['X'], data['y']
                print("Original data size:", len(labels))

                if len(labels) > sample_size:
                    print(f"Reducing data size to {sample_size}")
                    _, features, _, labels = train_test_split(features, labels, test_size=sample_size, random_state=42)

                results = []

                for fold, (train_idx, test_idx) in enumerate(kf.split(features, labels), 1):
                    print("="*20 + f" {name} is running on KFOLD={fold}/{n_splits} " + "="*20)

                    X_train_fold, X_test_fold = features[train_idx], features[test_idx]
                    y_train_fold, y_test_fold = labels[train_idx], labels[test_idx]

                    scaler = Get_Scaler(__SCALER)
                    X_train_fold = scaler.fit_transform(X_train_fold)
                    X_test_fold = scaler.transform(X_test_fold)

                    df_train = pd.concat([pd.DataFrame(X_train_fold), pd.DataFrame(y_train_fold)], axis=1, ignore_index=True)
                    df_test = pd.concat([pd.DataFrame(X_test_fold), pd.DataFrame(y_test_fold)], axis=1, ignore_index=True)

                    train_data, train_label, test_data, test_label = preprocess_data(df_train, df_test)

                    model = SFF_OD()

                    print(f"\n==================== Running SFF on dataset {name} (sample size={sample_size}) ====================")

                    gc.collect()
                    mem_before_fit = process.memory_info().rss / (1024 ** 2)

                    t0 = time.time()
                    model.fit(X_train=train_data)
                    t1 = time.time()

                    gc.collect()
                    mem_after_fit = process.memory_info().rss / (1024 ** 2)

                    y_predict, y_scores = model.predict(X=test_data)
                    t2 = time.time()

                    gc.collect()
                    mem_after_predict = process.memory_info().rss / (1024 ** 2)

                    peak_memory = max(mem_before_fit, mem_after_fit, mem_after_predict)
                    memory_delta_fit = mem_after_fit - mem_before_fit

                    v = Model_evaluating(test_label, y_predict, y_scores)

                    t_train = t1 - t0
                    t_test = t2 - t1

                    result = [
                        f"{name}_{sample_size}",               # Dataset
                        # f"{name}",               # Dataset
                        "SFF",              # Model
                        fold,               # KFold
                        peak_memory,        # Peak Memory (MB)
                        memory_delta_fit    # Memory Delta Fit (MB)
                    ]
                    results.append(result)
                    
                    del model
                    gc.collect()
        
                all_results.extend(results)

            except Exception as e:
                print(f"Error processing dataset {name}: {e}")
                traceback.print_exc()

    output_path = os.path.join(output_dir, output_file)
    final_df = pd.DataFrame(all_results, columns=columns)
    final_df.to_csv(output_path, index=False)