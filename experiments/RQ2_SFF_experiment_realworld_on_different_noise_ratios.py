import sys
import os

import pandas as pd
import numpy as np
import time
import os
import random
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_score, recall_score, f1_score,
    accuracy_score, matthews_corrcoef
)
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler, QuantileTransformer, RobustScaler, MinMaxScaler, MaxAbsScaler, Normalizer
from sklearn.model_selection import StratifiedKFold
from models.SFF_OD import SFF_OD
from datetime import datetime


dataset_name1 = np.array([  
     "1_ALOI", "2_annthyroid", "6_cardio", "8_celeba", "9_census", "10_cover", "11_donors", "14_glass",  "20_letter", 
    "21_Lymphography", "23_mammography", "24_mnist", "27_PageBlocks", "32_shuttle", "36_speech", "37_Stamps", "38_thyroid", "40_vowels", 
    "44_Wilt"
])

dataset_links = {
    'Classical': './adbench/Classical/',  
}

columns = ["Dataset", "Model", "KFold", "AUCROC", "AUCPR", "Accuracy", "MCC", "F1 Score",
           "Precision", "Recall", "Time Train", "Time Test", "Noise Type", "Noise Value"]

class NoiseTechniqueClass:
    '''
    Here we also consider the robustness of baseline models, where three types of noise can be added
    1. Duplicated anomalies, which should be added to training and testing set, respectively
    2. Irrelevant features, which should be added to both training and testing set
    3. Annotation errors (Label flips), which should be only added to the training set
    '''
    def add_duplicated_anomalies(self, X, y, duplicate_times:int=2):
        if duplicate_times <= 1:
            pass
        else:
            # index of normal and anomaly data
            idx_n = np.where(y==0)[0]
            idx_a = np.where(y==1)[0]

            # generate duplicated anomalies
            idx_a = np.random.choice(idx_a, int(len(idx_a) * duplicate_times))

            idx = np.append(idx_n, idx_a)
            random.shuffle(idx)
            X = X[idx]
            y = y[idx]

        return X, y
    
    def add_irrelevant_features(self, X, y, noise_ratio:float = 0.05):
        # adding uniform noise
        if noise_ratio == 0.0:
            pass
        else:
            noise_dim = int(noise_ratio / (1 - noise_ratio) * X.shape[1])
            if noise_dim > 0:
                X_noise = []
                for i in range(noise_dim):
                    idx = np.random.choice(np.arange(X.shape[1]), 1)
                    X_min = np.min(X[:, idx])
                    X_max = np.max(X[:, idx])

                    X_noise.append(np.random.uniform(X_min, X_max, size=(X.shape[0], 1)))

                # concat the irrelevant noise feature
                X_noise = np.hstack(X_noise)
                X = np.concatenate((X, X_noise), axis=1)
                # shuffle the dimension
                idx = np.random.choice(np.arange(X.shape[1]), X.shape[1], replace=False)
                X = X[:, idx]

        return X, y

    def add_label_contamination(self, X, y, noise_ratio:float = 0.05):
        if noise_ratio == 0.0:
            pass
        else:
            # here we consider the label flips situation: a label is randomly filpped to another class with probability p (i.e., noise ratio)
            idx_flips = np.random.choice(np.arange(len(y)), int(len(y) * noise_ratio), replace=False)
            y[idx_flips] = 1 - y[idx_flips] # change 0 to 1 and 1 to 0

        return X, y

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

def run_noise_experiment(dataset_names, dataset_type, output_dir: str,
                         output_file: str = 'SFF_irrelevant_features_realworld_data.csv', 
                        noise_type: str = 'irrelevant_features',
                        noise_ratio: float = 0.05, duplicate_times: int = 2):
    __SCALER = "StandardScaler"
    os.makedirs(output_dir, exist_ok=True)
    
    n_splits = 5
    kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    noise = NoiseTechniqueClass()

    print(f"\n\n=================== Running with Scaler: {__SCALER} | Noise: {noise_type} ===================")

    output_path = os.path.join(output_dir, output_file)

    for dataset_array, domain in zip([dataset_name1], 
                                     ['Classical']):
        
        results = []
        for name in dataset_array:
            data = load_and_process_dataset(name=name, domain=domain)
            if data is None:
                continue

            try:
                X, y = data['X'], data['y']

                df = pd.concat([pd.DataFrame(X), pd.DataFrame(y)], axis=1)
                features = df.iloc[:, :-1]
                labels = df.iloc[:, -1]

                if len(labels) > 10000:
                    print("Reducing data size to 10000")
                    _, features, _, labels = train_test_split(
                        features, labels, test_size=10000, random_state=42, stratify=labels
                    )

                for fold, (train_idx, test_idx) in enumerate(kf.split(features, labels), 1):
                    print("="*20 + f" {name} - Fold {fold}/{n_splits} " + "="*20)

                    X_train_fold = features.iloc[train_idx].values
                    y_train_fold = labels.iloc[train_idx].values
                    X_test_fold = features.iloc[test_idx].values
                    y_test_fold = labels.iloc[test_idx].values

                    if noise_type == 'label_contamination':
                        X_train_fold, y_train_fold = noise.add_label_contamination(
                            X_train_fold, y_train_fold, noise_ratio=noise_ratio
                        )
                    elif noise_type == 'duplicated_anomalies':
                        X_train_fold, y_train_fold = noise.add_duplicated_anomalies(
                            X_train_fold, y_train_fold, duplicate_times=duplicate_times
                        )
                    elif noise_type == 'irrelevant_features':
                        X_train_fold, _ = noise.add_irrelevant_features(
                            X_train_fold, y_train_fold, noise_ratio=noise_ratio
                        )
                        X_test_fold, _ = noise.add_irrelevant_features(
                            X_test_fold, y_test_fold, noise_ratio=noise_ratio
                        )
                    else:
                        raise ValueError("Unknown noise type!")

                    selector = VarianceThreshold(threshold=1e-6)
                    X_train_fold = selector.fit_transform(X_train_fold)
                    X_test_fold = selector.transform(X_test_fold)

                    scaler = Get_Scaler(__SCALER)
                    if scaler is None:
                        scaler = StandardScaler()
                    
                    X_train_fold = scaler.fit_transform(X_train_fold)
                    X_test_fold = scaler.transform(X_test_fold)

                    df_train = pd.concat([
                        pd.DataFrame(X_train_fold),
                        pd.DataFrame(y_train_fold)
                    ], axis=1, ignore_index=True)

                    df_test = pd.concat([
                        pd.DataFrame(X_test_fold),
                        pd.DataFrame(y_test_fold)
                    ], axis=1, ignore_index=True)

                    X_train, y_train, X_test, y_test = preprocess_data(df_train, df_test)

                    model_name = "SFF"
                    model = SFF_OD()

                    t0 = time.time()
                    model.fit(X_train)
                    t1 = time.time()

                    y_predict, y_scores = model.predict(X_test)
                    t2 = time.time()

                    v = Model_evaluating(y_test, y_predict, y_scores)

                    t_train = t1 - t0
                    t_test = t2 - t1

                    noise_value = noise_ratio if noise_type != 'duplicated_anomalies' else duplicate_times

                    result = [
                        name, model_name, fold,
                        v[0], v[1], v[2], v[3], v[4], v[5], v[6],
                        t_train, t_test,
                        noise_type, noise_value
                    ]
                    results.append(result)


            except Exception as e:
                print(f"Error processing dataset {name}: {e}")
                import traceback
                traceback.print_exc()
                continue

    if results:
        results_df = pd.DataFrame(results, columns=columns)
        results_df.to_csv(output_path, mode='a', index=False, header=not os.path.exists(output_path))
        print(f"\nSuccessfully! Save {len(results)} into: {output_path}")
    else:
        print("\nNo results have been saved yet.")

for noise_ratio in [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]:
    run_noise_experiment(
        dataset_names=dataset_name1, 
        dataset_type='Classical', 
        output_file='SFF_irrelevant_features_realworld_data.csv', 
        output_dir='./results/RQ2_realworld_noise_experiment_result/irrelevant_features', 
        noise_type='irrelevant_features', 
        noise_ratio=noise_ratio
    )

# for duplicate_times in [2, 3, 4, 5, 6, 7, 8, 9, 10]:
#     run_noise_experiment(
#         dataset_names=dataset_name1, 
#         dataset_type='Classical',
#         output_file=f'SFF_duplicated_anomalies_realworld_data.csv', 
#         output_dir='./results/RQ2_realworld_noise_experiment_result/duplicated_anomalies', 
#         noise_type='duplicated_anomalies', 
#         duplicate_times=duplicate_times
#     )

# for noise_ratio in [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]:
#     run_noise_experiment(
#         dataset_names=dataset_name1, 
#         dataset_type='Classical', 
#         output_file='SFF_label_contamination_realworld_data.csv', 
#         output_dir='./results/RQ2_realworld_noise_experiment_result/label_contamination', 
#         noise_type='label_contamination', 
#         noise_ratio=noise_ratio
#     )