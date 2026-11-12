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
from sklearn.preprocessing import StandardScaler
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
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_selection import VarianceThreshold


def load_and_process_dataset_X(dataset_links, dataset_name):
    """
    Loads the features (X) dataset from a CSV file.
    """
    try:
        path = os.path.join(dataset_links, f"{dataset_name}_X.csv")
        data = pd.read_csv(path)
        return data
    except Exception as e:
        print(f"Error loading X dataset {dataset_name}: {e}")
        return None

def load_and_process_dataset_y(dataset_links, dataset_name):
    """
    Loads the labels (y) dataset from a CSV file.
    """
    try:
        path = os.path.join(dataset_links, f"{dataset_name}_y.csv")
        data = pd.read_csv(path)
        return data
    except Exception as e:
        print(f"Error loading y dataset {dataset_name}: {e}")
        return None

def preprocess_data(train_data, test_data):
    """
    Preprocesses the training and test data by separating features (X) and labels (y).
    """
    print("..............................Data Overview................................")
    print("Train Data Shape:", train_data.shape)
    print("Test Data Shape:", test_data.shape)

    X_train_total = train_data.iloc[:, :-1].to_numpy()
    y_train_total = train_data.iloc[:, -1].to_numpy()
    X_train = X_train_total[y_train_total == 0]
    y_train = y_train_total[y_train_total == 0]

    print("Train Data Labels [0]:", np.unique(y_train))

    X_test = test_data.iloc[:, :-1].to_numpy()
    y_test = test_data.iloc[:, -1].to_numpy()

    n_samples = X_train.shape[0]
    n_features = X_train.shape[1]
    print("Number of samples:", n_samples)
    print("Number of features:", n_features)

    return X_train, y_train, X_test, y_test

def evaluate_model(y_true, y_pred, y_scores=None, y_probabilities=None):
    """
    Evaluates the model using multiple metrics and prints the results.
    """
    print("..............................Evaluation Metrics...............................")

    mcc = matthews_corrcoef(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    accuracy = accuracy_score(y_true, y_pred)

    auc_roc, auc_pr = None, None
    if y_probabilities is not None:
        auc_roc = roc_auc_score(y_true, y_probabilities[:, 1] if y_probabilities.shape[-1] == 2 else y_probabilities)
        auc_pr = average_precision_score(y_true, y_probabilities[:, 1] if y_probabilities.shape[-1] == 2 else y_probabilities)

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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_dict = {
        "KNN": KNN,
        "IForest": IForest,
        "OCSVM": OCSVM,
        "LOF": LOF,
        "DeepSVDD": DeepSVDD,
        "PCA": PCA,
        "ECOD": ECOD,
        "COPOD": COPOD,
        "AutoEncoder": AutoEncoder,
        "LUNAR": LUNAR,
        "DIF": DIF,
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
        return model_class()
    
def distance_vector(point_X, point_Y):
    norm_X = np.sum(point_X**2, axis=1)
    norm_Y = np.sum(point_Y**2, axis=1)
    dot_product = np.dot(point_Y, point_X.T)
    distance = np.sqrt(np.abs(norm_Y[:, np.newaxis] + norm_X[np.newaxis, :] - 2 * dot_product))
    return distance
    
dataset_names = np.array([
    "1_ALOI", "2_annthyroid", "6_cardio", "8_celeba", "9_census", "10_cover", "11_donors", "14_glass",  "20_letter", 
    "21_Lymphography", "23_mammography", "24_mnist", "27_PageBlocks", "32_shuttle", "36_speech", "37_Stamps", "38_thyroid", "40_vowels", 
    "44_Wilt"
])

models_list = [
    # "DRLAD",
    # "LUNAR",
    # "NeuTraLAD",
    # "AutoEncoder",
    # "DeepSVDD",
    # "KNN",
    # "OCSVM", 
    # "DVM",
    # "KNFST",
    # "PCA",
    # "DIF",
    # "IForest",
    # "LOF",
    # "ECOD",
    # "COPOD",
]

__TYPE = "cluster" # local, dependency, cluster, global
output_dir = f'./results/RQ3_synthetic_data_result/{__TYPE}'

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

columns = ["Dataset", "Model", "KFold","AUCROC", "AUCPR", "Accuracy", "MCC", "F1 Score",
           "Precision", "Recall", "Time Train", "Time Test", "Synthetic Type"]

def run_experiment(dataset_names, synthetic_type: str = "local"):
    n_splits = 5
    kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    for model_name in models_list:
        dataset_links = f"./adbench/Synthetic_Datasets/{synthetic_type}_outliers_datasets"
        output_file = f"{output_dir}/{model_name}_{synthetic_type}_synthetic_data.csv"

        if os.path.exists(output_file):
            pd.DataFrame(columns=columns).to_csv(output_file, index=False)

        all_results = []

        for idx, name in enumerate(dataset_names, 1):
            try:
                X = load_and_process_dataset_X(dataset_links, name)
                y = load_and_process_dataset_y(dataset_links, name)

                if len(y) > 10000: 
                    _, X, _, y = train_test_split(X, y, test_size=10000, random_state=42, stratify=y)

                features = pd.DataFrame(X)
                labels = pd.DataFrame(y)

                for fold, (train_idx, test_idx) in enumerate(kf.split(features, labels), 1):

                    X_train_fold = features.iloc[train_idx].values.copy()
                    y_train_fold = labels.iloc[train_idx].values.copy()
                    X_test_fold = features.iloc[test_idx].values.copy()
                    y_test_fold = labels.iloc[test_idx].values.copy()

                    selector = VarianceThreshold(threshold=1e-6)
                    X_train_fold = selector.fit_transform(X_train_fold)
                    X_test_fold = selector.transform(X_test_fold)

                    scaler = StandardScaler()

                    X_train_fold = scaler.fit_transform(X_train_fold)
                    X_test_fold = scaler.fit_transform(X_test_fold)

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

                    result = [name, model_name, fold] + metrics + [train_time, test_time] + [synthetic_type]
                    all_results.append(result)

            except Exception as e:
                print(f"   [ERROR] Dataset {name}, model {model_name}, fold {fold}: {type(e).__name__} - {e}")

        result_df = pd.DataFrame(all_results, columns=columns)
        result_df.to_csv(output_file, mode='w', index=False)

run_experiment(dataset_names, synthetic_type=__TYPE)