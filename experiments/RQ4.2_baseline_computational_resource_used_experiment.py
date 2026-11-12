import os
import numpy as np
import pandas as pd
import time
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    matthews_corrcoef, f1_score, precision_score, recall_score,
    accuracy_score, roc_auc_score, average_precision_score
)
from torch.utils.data import  Dataset
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
# Add imports for PyOD models
from pyod.models.knn import KNN
from pyod.models.iforest import IForest
from pyod.models.ocsvm import OCSVM
from pyod.models.lof import LOF
from pyod.models.deep_svdd import DeepSVDD
from pyod.models.pca import PCA
from pyod.models.ecod import ECOD
from pyod.models.copod import COPOD
from pyod.models.auto_encoder import AutoEncoder
from pyod.models.lunar import LUNAR
from pyod.models.dif import DIF
from models.DRLAD import DRLAD
from models.KNFST import KNFST
from models.NeuTralAD import NeuTraLAD
from models.DVM_AD import DVM_AD
import psutil
import gc

class CustomDataset(Dataset):
    """
    Custom PyTorch Dataset for features and labels.
    """
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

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

def evaluate_model(y_true, y_pred, y_scores=None, y_probabilities=None):
    """
    Evaluates the model using multiple metrics and prints the results.
    This version includes AUCROC and AUCPR using predicted probabilities.

    Parameters:
    - y_true (np.ndarray): True labels of the test data.
    - y_pred (np.ndarray): Predicted labels of the test data.
    - y_scores (np.ndarray, optional): Scores used to compute AUCROC and AUCPR.
    - y_probabilities (np.ndarray, optional): Predicted probabilities for each class.

    Returns:
    - metrics (list): A list containing AUCROC, AUCPR, accuracy, MCC, F1 score, precision, and recall.
    """
    print("..............................Evaluation Metrics...............................")

    mcc = matthews_corrcoef(y_true, y_pred)  # Matthew's correlation coefficient
    f1 = f1_score(y_true, y_pred)  # F1 score
    precision = precision_score(y_true, y_pred)  # Precision
    recall = recall_score(y_true, y_pred)  # Recall
    accuracy = accuracy_score(y_true, y_pred)  # Accuracy

    auc_roc, auc_pr = None, None
    if y_probabilities is not None:
        auc_roc = roc_auc_score(y_true, y_probabilities[:, 1])  
        auc_pr = average_precision_score(y_true, y_probabilities[:, 1]) 

    print(f"AUCROC: {auc_roc * 100 if auc_roc else 'N/A'}")
    print(f"AUCPR: {auc_pr * 100 if auc_pr else 'N/A'}")
    print(f"Accuracy: {accuracy * 100:.2f}")
    print(f"MCC: {mcc:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")

    return [auc_roc * 100 if auc_roc else None, auc_pr * 100 if auc_pr else None,
            accuracy * 100, mcc, f1, precision, recall]

def get_model(name, **kwargs):
    """
    Returns the appropriate PyOD model based on the provided name.

    Parameters:
    - name (str): The name of the anomaly detection model (e.g., 'CBLOF', 'KNN').
    - kwargs (dict): Additional parameters to initialize the model.

    Returns:
    - model (object): An instance of the specified anomaly detection model.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_dict = {
        "KNN": KNN,
        "IForest": IForest,
        "OCSVM": OCSVM,
        "DeepSVDD": DeepSVDD,
        "PCA": PCA,
        "ECOD": ECOD,
        "COPOD": COPOD,
        "AutoEncoder": AutoEncoder,
        "LUNAR": LUNAR,
        "DIF": DIF,
        "LOF": LOF,
        "DRLAD": DRLAD,
        "KNFST": KNFST,
        "NeuTraLAD": NeuTraLAD,
        "DVM": DVM_AD,
    }

    model_class = model_dict.get(name)
    if model_class is None:
        raise ValueError(f"Model {name} not found.")

    if name == "NeuTraLAD":
        return model_class(
            in_features=kwargs.get('in_features', 10),
            fc_1_out=kwargs.get('fc_1_out', 128),
            fc_last_out=kwargs.get('fc_last_out', 32),
            compression_unit=kwargs.get('compression_unit', 16),
            n_transforms=kwargs.get('n_transforms', 4),
            n_layers=kwargs.get('n_layers', 3),
            trans_type=kwargs.get('trans_type', 'mlp'),
            temperature=kwargs.get('temperature', 0.07),
            device=device
        )
    elif name == "DROCC":
        return model_class(
            in_dim=kwargs.get('in_features', 10),
            hid_dim=kwargs.get('hid_dim', 128),
            lamda=kwargs.get('lamda', 1.0),
            radius=kwargs.get('radius', 0.2),
            gamma=kwargs.get('gamma', 2.0),
            lr=kwargs.get('lr', 0.001),
            batch_size=kwargs.get('batch_size', 128),
            num_epochs=kwargs.get('num_epochs', 50),
            device=device
        )
    elif name == "DeepSVDD":
        return model_class(n_features=kwargs.get('in_features', 10))
    elif name == "DRLAD":
        return model_class(
            in_features=kwargs.get("in_features", 10),
            hidden_dim=128,
            en_nlayers=3,
            de_nlayers=3,
            basis_vector_num=10,       
            diversity=True,
            plearn=False,              
            input_info=True,
            input_info_ratio=0.1,
            cl=True,
            cl_ratio=0.06,
            epochs=200,
            learning_rate=1e-3,         
            sche_gamma=0.98,
            batch_size=256,
            weight_decay=1e-5,
            device="cuda:0" if torch.cuda.is_available() else "cpu",
            random_seed=42
        )
    else:
        return model_class(**kwargs)
    
def distance_vector(point_X, point_Y):
    norm_X = np.sum(point_X**2, axis=1)
    norm_Y = np.sum(point_Y**2, axis=1)
    dot_product = np.dot(point_Y, point_X.T)
    distance = np.sqrt(np.abs(norm_Y[:, np.newaxis] + norm_X[np.newaxis, :] - 2 * dot_product))
    return distance

# dataset_name1 = np.array([  # Classical Datasets
#     "1_ALOI", "2_annthyroid", "6_cardio", "8_celeba", "9_census", "10_cover", "11_donors", "14_glass",  "20_letter", 
#     "21_Lymphography", "23_mammography", "24_mnist", "27_PageBlocks", "32_shuttle", "36_speech", "37_Stamps", "38_thyroid", "40_vowels", 
#     "44_Wilt"
# ])

dataset_name1 = np.array([
    "11_donors" # Testing in case of different sample sizes 
])

# Dataset links
dataset_links = {
    'Classical': './adbench/Classical/',
}

models_list = [
    # "KNN",
    # "IForest",
    # "OCSVM",
    # "DeepSVDD",
    # "PCA",
    # "ECOD",
    # "COPOD",
    # "AutoEncoder",
    # "NeuTraLAD",
    # "LUNAR",
    # "DIF",
    # "LOF",
    # "DRLAD",
    # "KNFST",
    # "DVM"
]

columns = ["Dataset", "Model", "KFold", "Peak Memory (MB)", "Memory Delta Fit (MB)" ]


# Define a function to run the model training and evaluation
def run_experiment(dataset_names, dataset_type):
    n_splits = 5
    kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scaler = StandardScaler()

    process = psutil.Process(os.getpid())

    for model_name in models_list:
        output_file = f"./results/RQ4_computational_resource_used_result/RQ4.2_model_computational_efficiency_resource_used_with_different_sample_sizes/{model_name}_computational_efficiency_resource_used_with_different_sample_sizes.csv"
        # output_file = f"./results/RQ4_computational_resource_used_result/RQ4.2_model_computational_efficiency_resource_used_with_different_dataset_types/{model_name}_computational_efficiency_resource_used_with_different_dataset_types.csv"

        if os.path.exists(output_file):
            pd.DataFrame(columns=columns).to_csv(output_file, index=False)

        
        all_result = []

        for name in dataset_names:
            try:
                for sample_size in [
                    10000,
                    50000, 100000, 150000, 200000, 250000, 300000, 350000, 400000, 450000, 500000
                ]:
                    print(f"\nRunning dataset {name} with model {model_name}")

                    dataset_path = f"{dataset_links[dataset_type]}{name}.npz"
                    if not os.path.exists(dataset_path):
                        print(f"Dataset {name} not found, skipping.")
                        continue

                    data = np.load(dataset_path, allow_pickle=True)
                    features, labels = pd.DataFrame(data['X']), pd.DataFrame(data['y'])

                    if len(labels) > sample_size:
                        print(f"Reducing data size to {sample_size}")
                        _, features, _, labels = train_test_split(features, labels, test_size=sample_size, random_state=42)
                
                    for fold, (train_idx, test_idx) in enumerate(kf.split(features, labels), 1):
                        print("="*20 + f" {name} is running on KFOLD={fold}/{n_splits} " + "="*20)

                        X_train_fold, X_test_fold = features.iloc[train_idx], features.iloc[test_idx]
                        y_train_fold, y_test_fold = labels.iloc[train_idx], labels.iloc[test_idx]

                        df_train = pd.concat([pd.DataFrame(X_train_fold), pd.DataFrame(y_train_fold)], axis=1, ignore_index=True)
                        df_test = pd.concat([pd.DataFrame(X_test_fold), pd.DataFrame(y_test_fold)], axis=1, ignore_index=True)

                        X_train, y_train, X_test, y_test = preprocess_data(df_train, df_test)

                        X_train = scaler.fit_transform(X_train)
                        X_test = scaler.fit_transform(X_test)

                        gc.collect()
                        mem_before_fit = process.memory_info().rss / (1024 ** 2)

                        start_time = time.time()
                        n_features = X_train.shape[1]
                        if model_name in ['NeuTraLAD', 'DROCC']:
                            model = get_model(model_name, in_features=n_features, batch_size=128, num_epochs=50, lr=0.001)
                            model.fit(X_train, y_train)
                        elif model_name == 'DeepSVDD':
                            model = get_model(model_name, in_features=n_features)
                            model.fit(X_train)
                        elif model_name == 'DevNet':
                            model = get_model(model_name)
                            model.fit(X_train, y_train)
                        elif model_name == 'XGBClassifier':
                            model = get_model(model_name)
                            model.fit(X_train, y_train)
                        elif model_name == "DRLAD":
                            model = get_model(model_name, in_features=n_features)
                            model.fit(X_train, y_train)
                        elif model_name == "KNFST":
                            model = get_model(model_name, gamma='scale')
                            model.fit(X_train)
                        elif model_name == "DVM":
                            model = get_model(model_name)
                            model.fit(X_train, y_train)
                        else:
                            model = get_model(model_name)
                            model.fit(X_train)
                        train_time = time.time() - start_time

                        gc.collect()
                        mem_after_fit = process.memory_info().rss / (1024 ** 2)

                        start_time = time.time()

                        if model_name == "KNFST":
                            y_scores = model.predict(X_test)
                            primitive_threshold = np.max(model.train_scores_)
                            y_pred = (y_scores > primitive_threshold).astype(int)
                        else:
                            y_pred = model.predict(X_test)

                        y_probabilities = None
                        if model_name == "KNFST":
                            y_probabilities = np.stack([np.zeros_like(y_scores), y_scores], axis=1)
                        elif model_name == "DVM":
                            scores = model.predict(X_test)
                            y_train_score = model.transform(X_train)
                            train_score_tmp = distance_vector(y_train_score, y_train_score)
                            np.fill_diagonal(train_score_tmp, 1e9)
                            train_score = np.amin(train_score_tmp, axis=1)

                            y_probabilities = np.zeros((len(scores), 2))
                            y_probabilities[:, 1] = np.minimum(scores / np.max(train_score), 1)
                            y_probabilities[:, 0] = 1 - y_probabilities[:, 1]
                            y_pred = (y_probabilities[:, 1] > 0.5).astype(int)
                        elif hasattr(model, "predict_proba"):
                            y_probabilities = model.predict_proba(X_test)
                        elif hasattr(model, "decision_function"):
                            y_probabilities = model.decision_function(X_test)
                            if y_probabilities.ndim == 1:
                                y_probabilities = np.stack([1 - y_probabilities, y_probabilities], axis=1)

                        test_time = time.time() - start_time

                        gc.collect()
                        mem_after_predict = process.memory_info().rss / (1024 ** 2)

                        peak_memory = max(mem_before_fit, mem_after_fit, mem_after_predict)
                        memory_delta_fit = mem_after_fit - mem_before_fit

                        metrics = evaluate_model(y_test, y_pred, y_scores=None, y_probabilities=y_probabilities)
                        result = [f"{name}_{sample_size}", model_name, fold] + [peak_memory,  memory_delta_fit]    
                        # result = [f"{name}", model_name, fold] + [peak_memory,  memory_delta_fit]    
                        all_result.append(result)

                        print(f"Results saved for {name} with model {model_name}")
                        del model
                        gc.collect()
                
            except Exception as e:
                print(f"Error with dataset {name}, model {model_name}: {e}")

            all_result_df = pd.DataFrame(all_result, columns=columns)
            all_result_df.to_csv(output_file, mode='w', index=False)

run_experiment(dataset_name1, 'Classical')