import pandas as pd
import numpy as np
import time
import os 

from models.SFF_OD import SFF_OD

from sklearn.metrics import (roc_auc_score, precision_score, average_precision_score,
                             recall_score, f1_score, accuracy_score, matthews_corrcoef)
from sklearn.preprocessing import Normalizer, StandardScaler, QuantileTransformer, RobustScaler, MinMaxScaler, MaxAbsScaler
from sklearn.model_selection import StratifiedKFold


def load_and_process_dataset_X(dataset_name, dataset_links):
    try:
        path = f"{dataset_links}/{dataset_name}_X.csv"
        data = pd.read_csv(path)
        return data
    except Exception as e:
        print(f"Error loading X dataset {dataset_name}: {e}")
        return None

def load_and_process_dataset_y(dataset_name, dataset_links):
    try:
        path = f"{dataset_links}/{dataset_name}_y.csv"
        data = pd.read_csv(path)
        return data
    except Exception as e:
        print(f"Error loading y dataset {dataset_name}: {e}")
        return None

def preprocess_data_OC(train_data, test_data):
    print("..............................Data Overview................................")
    print("Train Data Shape:", train_data.shape)
    print("Test Data Shape:", test_data.shape)

    X_train_total = train_data.iloc[:, :-1].to_numpy()
    y_train_total = train_data.iloc[:, -1].to_numpy()

    X_train = X_train_total[y_train_total == 0]
    y_train = y_train_total[y_train_total == 0]

    X_test = test_data.iloc[:, :-1].to_numpy()
    y_test = test_data.iloc[:, -1].to_numpy()

    print("Train Data Labels [0]:", np.unique(y_train))
    return X_train, y_train, X_test, y_test


def Model_evaluating(y_true, y_predict, y_scores):
    print("..............................Report Parameter...............................")
    
    mcc = matthews_corrcoef(y_true, y_predict)
    f1 = f1_score(y_true, y_predict)
    ppv = precision_score(y_true, y_predict)
    tpr = recall_score(y_true, y_predict)
    accuracy = accuracy_score(y_true, y_predict)

    AUC = roc_auc_score(y_true, y_scores[:, 1])
    AUCPR = average_precision_score(y_true, y_scores[:, 1])

    print("AUCROC:", AUC * 100)
    print("AUCPR:", AUCPR * 100)
    print("Accuracy:", accuracy * 100)
    print("MCC:", mcc)
    print("F1 score:", f1)
    print("PPV (Precision):", ppv)
    print("TPR (Recall):", tpr)

    return [AUC * 100, AUCPR * 100, accuracy * 100, mcc, f1, ppv, tpr]

def Get_Scaler(name):
    if name == "None":
        return None
    if name == "StandardScaler":
        return StandardScaler()
    if name == "MinMaxScaler":
        return MinMaxScaler()
    if name == "RobustScaler":
        return RobustScaler()
    if name == "Normalizer":
        return Normalizer()
    if name == "QuantileTransformer":
        return QuantileTransformer(output_distribution="normal", random_state=42)
    if name == "MaxAbsScaler":
        return MaxAbsScaler()
    return None

dataset_names = np.array([  # Classical Datasets -> From Anomaly Detection Bench datasets
    "1_ALOI", "2_annthyroid", "6_cardio", "8_celeba", "9_census", "10_cover", "11_donors", "14_glass",  "20_letter", 
    "21_Lymphography", "23_mammography", "24_mnist", "27_PageBlocks", "32_shuttle", "36_speech", "37_Stamps", "38_thyroid", "40_vowels", 
    "44_Wilt"
])

__TYPE = [
    "cluster", "global", "dependency", "local"
]

__SCALER = "StandardScaler"

columns = ["Dataset", "Model", "KFold","AUCROC", "AUCPR", "Accuracy", "MCC", "F1 Score",
           "Precision", "Recall", "Time Train", "Time Test", "Synthetic Type"]

if __name__ == "__main__":
    
    for type_ in __TYPE:

        config = {
            "output_file": f"SFF_{type_}_synthetic_data.csv",
            "output_dir": f"./results/RQ3_synthetic_data_result/{type_}",
            "dataset_links": f"./adbench/Synthetic_Datasets/{type_}_outliers_datasets"
        }

        if not os.path.exists(os.path.join(config['output_dir'])):
            os.makedirs(config['output_dir'])

        n_splits = 5
        kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)


        if not os.path.exists(os.path.join(config["output_dir"], config["output_file"])):
            pd.DataFrame(columns=columns).to_csv(os.path.join(config["output_dir"], config["output_file"]), index=False)

        all_results = []

        for dataset_name in dataset_names:

            X_df = load_and_process_dataset_X(dataset_name, config['dataset_links'])
            y_df = load_and_process_dataset_y(dataset_name, config['dataset_links'])

            X = X_df.to_numpy()
            y = y_df.to_numpy().ravel()

            if X is None or y is None:
                continue

            try:
                print("Original data size:", len(y))


                for fold, (train_idx, test_idx) in enumerate(kf.split(X, y), 1):
                    print("="*20 + f" {dataset_name} is running on KFOLD={fold}/{n_splits} " + "="*20)

                    X_train_fold, X_test_fold = X[train_idx], X[test_idx]
                    y_train_fold, y_test_fold = y[train_idx], y[test_idx]

                    scaler = Get_Scaler(__SCALER)
                    X_train_fold = scaler.fit_transform(X_train_fold)
                    X_test_fold = scaler.transform(X_test_fold)

                    df_train = pd.concat([pd.DataFrame(X_train_fold), pd.DataFrame(y_train_fold)], axis=1, ignore_index=True)
                    df_test = pd.concat([pd.DataFrame(X_test_fold), pd.DataFrame(y_test_fold)], axis=1, ignore_index=True)

                    train_data, train_label, test_data, test_label = preprocess_data_OC(
                        df_train, df_test
                    )

                    models = [
                        ("SFF", SFF_OD())
                    ]

                    for model_name, model in models:
                        print(f"\n==================== Running {model_name} on dataset {dataset_name} with scaler {__SCALER} ====================")

                        t0 = time.time()
                        model.fit(train_data)
                        t1 = time.time()

                        y_predict, y_scores = model.predict(test_data)
                        t2 = time.time()

                        v = Model_evaluating(test_label, y_predict, y_scores)

                        t_train = t1 - t0
                        t_test = t2 - t1
                        print("training time", t_train)
                        print("testing time", t_test)

                        result = [
                            dataset_name,               # Dataset
                            model_name,                 # Model
                            fold,                       # KFold
                            v[0],                       # AUCROC
                            v[1],                       # AUCPR
                            v[2],                       # Accuracy
                            v[3],                       # MCC
                            v[4],                       # F1 Score
                            v[5],                       # Precision
                            v[6],                       # Recall
                            t_train,                    # Time Train
                            t_test,                     # Time Test
                            type_,                      # Synthetic type
                        ]
                        print(f"Result for {model_name} on {dataset_name} appended to {config['output_file']}")

                        all_results.append(result)
             
            except Exception as e:
                print(f"Error processing dataset {dataset_name}: {e}")
        
        all_results_df = pd.DataFrame(all_results, columns=columns)
        all_results_df.to_csv(os.path.join(config['output_dir'], config['output_file']), mode='w', index=False) # Change model='a' if want to override on existed file
