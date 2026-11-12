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
import random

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
from models.NeuTralAD import NeuTraLAD
from models.DRLAD import DRLAD
from models.KNFST import KNFST
from models.DVM_AD import DVM_AD

from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler

dataset_name1 = np.array([  
    "1_ALOI", "2_annthyroid", "6_cardio", "8_celeba", "9_census", "10_cover", "11_donors", "14_glass",  "20_letter", 
    "21_Lymphography", "23_mammography", "24_mnist", "27_PageBlocks", "32_shuttle", "36_speech", "37_Stamps", "38_thyroid", "40_vowels", 
    "44_Wilt"
])

dataset_links = {
    'Classical': './adbench/Classical/',
}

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
    print(f"Using device: {device}")
    print(f"Using gpu name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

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
        "NeuTraLAD": NeuTraLAD,
        "DRLAD": DRLAD,
        "KNFST": KNFST,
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
    else:
        return model_class(**kwargs)
    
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

    mcc = matthews_corrcoef(y_true, y_pred)  
    f1 = f1_score(y_true, y_pred)  
    precision = precision_score(y_true, y_pred)  
    recall = recall_score(y_true, y_pred)  
    accuracy = accuracy_score(y_true, y_pred) 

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

def distance_vector(point_X, point_Y):
    norm_X = np.sum(point_X**2, axis=1)
    norm_Y = np.sum(point_Y**2, axis=1)
    dot_product = np.dot(point_Y, point_X.T)
    distance = np.sqrt(np.abs(norm_Y[:, np.newaxis] + norm_X[np.newaxis, :] - 2 * dot_product))
    return distance

model_list = [
    # "LUNAR",
    # "AutoEncoder",
    "KNN",
    # "OCSVM", 
    # "DVM",
    # "KNFST",
    # "PCA",
    # "DIF",
    # "IForest",
    # "NeuTraLAD",
    # "DeepSVDD",
    # "LOF",
    # "ECOD",
    # "COPOD",
    # "DRLAD",
]

columns = ["Dataset", "Model", "KFold", "AUCROC", "AUCPR", "Accuracy", "MCC", 
           "F1 Score", "Precision", "Recall", "Time Train", "Time Test", 
           "Noise Type", "Noise Value"]


def run_noise_experiment(dataset_names, dataset_type, output_dir: str, 
                        noise_type: str = 'irrelevant_features', 
                        noise_ratio: float = 0.05, duplicate_times: int = 2):
    n_splits = 5
    kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    noise = NoiseTechniqueClass()

    for model_name in model_list:
        output_file = f"{model_name}_{noise_type}_realworld_data.csv"
        output_path = os.path.join(output_dir, output_file)

        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        if not os.path.exists(output_path):
            pd.DataFrame(columns=columns).to_csv(output_path, index=False)

        all_result = []
        
        for name in dataset_names:
            try:
                print(f"\nRunning dataset {name} with model {model_name}")
                dataset_path = f"{dataset_links[dataset_type]}{name}.npz"
                
                if not os.path.exists(dataset_path):
                    print(f"Dataset {name} not found, skipping.")
                    continue

                data = np.load(dataset_path, allow_pickle=True)
                X, y = data['X'], data['y']
                
                if len(y) > 10000:
                    print("Reducing data size to 10000")
                    _, X, _, y = train_test_split(X, y, test_size=10000, random_state=42, stratify=y)
                
                features = pd.DataFrame(X)
                labels = pd.Series(y)

                for fold, (train_idx, test_idx) in enumerate(kf.split(features, labels), 1):
                    print("="*20 + f" {name} - Fold {fold}/{n_splits} " + "="*20)

                    # Split data
                    X_train_fold = features.iloc[train_idx].values.copy()
                    y_train_fold = labels.iloc[train_idx].values.copy()
                    X_test_fold = features.iloc[test_idx].values.copy()
                    y_test_fold = labels.iloc[test_idx].values.copy()

                    if noise_type == 'duplicated_anomalies':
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
                        
                    elif noise_type == 'label_contamination':
                        X_train_fold, y_train_fold = noise.add_label_contamination(
                            X_train_fold, y_train_fold, noise_ratio=noise_ratio
                        )
                    else:
                        print("Unknown noise type!")
                        return

                    selector = VarianceThreshold(threshold=1e-6)
                    X_train_fold = selector.fit_transform(X_train_fold)
                    X_test_fold = selector.transform(X_test_fold)

                    scaler = StandardScaler()
                    
                    X_train_fold = scaler.fit_transform(X_train_fold)
                    X_test_fold = scaler.transform(X_test_fold)

                    df_train = pd.concat([pd.DataFrame(X_train_fold), 
                                        pd.DataFrame(y_train_fold)], axis=1, ignore_index=True)
                    df_test = pd.concat([pd.DataFrame(X_test_fold), 
                                       pd.DataFrame(y_test_fold)], axis=1, ignore_index=True)

                    X_train, y_train, X_test, y_test = preprocess_data(df_train, df_test)

                    start_time = time.time()
                    n_features = X_train.shape[1]

                    if model_name in ['NeuTraLAD', 'DROCC']:
                        model = get_model(model_name, in_features=n_features, 
                                        batch_size=128, num_epochs=50, lr=0.001)
                        model.fit(X_train, y_train)
                        
                    elif model_name == 'DeepSVDD':
                        model = get_model(model_name, in_features=n_features)
                        model.fit(X_train)
                        
                    elif model_name == 'XGBClassifier':
                        model = get_model('XGBClassifier')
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

                    start_time = time.time()
                    y_probabilities = None
                    if model_name == "KNFST":
                        y_scores = model.predict(X_test)
                        primitive_threshold = np.max(model.train_scores_)
                        y_pred = (y_scores > primitive_threshold).astype(int)
                    else:
                        y_pred = model.predict(X_test)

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
                        scores = model.decision_function(X_test)
                        if scores.ndim == 1:
                            y_probabilities = np.stack([1 - scores, scores], axis=1)
                    

                    test_time = time.time() - start_time

                    metrics = evaluate_model(y_test, y_pred, y_probabilities=y_probabilities)
                    
                    noise_value = noise_ratio if noise_type in ['irrelevant_features', 'label_contamination'] else duplicate_times
                    
                    result = [name, model_name, fold] + metrics + [train_time, test_time, noise_type, noise_value]
                    all_result.append(result)

            except Exception as e:
                print(f"Error with dataset {name}, model {model_name}: {str(e)}")
                continue

        if all_result:
            all_result_df = pd.DataFrame(all_result, columns=columns)
            all_result_df.to_csv(output_path, mode='a', index=False, header=False)
            print(f"Finished model {model_name} - Saved to {output_file}")


for noise_ratio in [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]:
    run_noise_experiment(
        dataset_names=dataset_name1, 
        dataset_type='Classical', 
        output_dir="./results/RQ2_realworld_noise_experiment_result/irrelevant_features", 
        noise_type="irrelevant_features", 
        noise_ratio=noise_ratio
    )

# for duplicate_times in [2, 3, 4, 5, 6, 7, 8, 9, 10]:
#     run_noise_experiment(dataset_names=dataset_name1, 
#                          dataset_type='Classical', 
#                          output_dir="./results/RQ2_realworld_noise_experiment_result/duplicated_anomalies", 
#                          noise_type="duplicated_anomalies", 
#                          duplicate_times=duplicate_times
#                         )

# for noise_ratio in [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]:
#     run_noise_experiment(dataset_names=dataset_name1, 
#                          dataset_type='Classical', 
#                          output_dir="./results/RQ2_realworld_noise_experiment_result/label_contamination", 
#                          noise_type="label_contamination", 
#                          noise_ratio=noise_ratio)





