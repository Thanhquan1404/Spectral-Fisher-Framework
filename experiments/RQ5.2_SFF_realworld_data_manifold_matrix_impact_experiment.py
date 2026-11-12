import numpy as np
from sklearn.neighbors import NearestNeighbors, kneighbors_graph
from scipy.linalg import eigh
from sklearn.preprocessing import StandardScaler
from scipy import sparse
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
import traceback
import time

class SFF_OD:
    """
    Spectral Fisher Framework for Outlier Detection (SFF-OD).

    Transforms the data into a subspace that preserves local manifold structure
    while amplifying deviations from that structure. Outliers are identified by
    high reconstruction error (Structural Deviance Score) in the learned subspace.
    """

    def __init__(self, k_neighbors=10, contamination=0.01,
                 min_eigenvalue=1e-6, gamma=1e-3, W_matrix_type='binary'):
        """
        Parameters
        ----------
        k_neighbors : int
            Number of neighbors for building the manifold graph.
        contamination : float
            Expected proportion of outliers, used to set the decision threshold.
        min_eigenvalue : float
            Small positive constant to avoid division by zero.
        p : int
            (Reserved) norm order.
        gamma : float
            Regularization strength for local diffusion scatter.
        """
        self.k_neighbors = k_neighbors
        self.contamination = contamination
        self.min_eigenvalue = min_eigenvalue
        self.gamma = gamma
        self.W_matrix_type = W_matrix_type

        self.theta = None
        self.threshold = None
        self.nn_model = None
        self.scaler = StandardScaler()

    def _compute_manifold_matrices(self, X, sigma=1.0):
        """
        Construct the intrinsic (Laplacian) scatter and global (degree) scatter matrices.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Input data.

        Returns
        -------
        S_int : ndarray of shape (n_features, n_features)
            Intrinsic scatter matrix (X^T L X).
        S_glob : ndarray of shape (n_features, n_features)
            Global scatter matrix (X^T D X).
        """
        N, D_dim = X.shape

        if self.W_matrix_type == 'identity':
            W = sparse.identity(N, format='csr')
            d_vec = np.ones(N)
            D_mat = sparse.diags(d_vec)
            L = D_mat - W  
            S_int = X.T @ (L @ X)     
            S_glob = X.T @ (D_mat @ X) 
            return S_int, S_glob

        if self.W_matrix_type == 'binary':
            W = kneighbors_graph(
                X, n_neighbors=self.k_neighbors, mode='connectivity', include_self=False
            )
            W = W.minimum(W.T) 

        elif self.W_matrix_type == 'heat':
            W_dist = kneighbors_graph(
                X, n_neighbors=self.k_neighbors, mode='distance', include_self=False
            )
            W_dist = W_dist.minimum(W_dist.T)  

            W = W_dist.copy()
            W.data = np.exp(-(W_dist.data ** 2) / (2 * sigma ** 2))

        elif self.W_matrix_type == 'cosine':
            W_struct = kneighbors_graph(
                X, n_neighbors=self.k_neighbors, mode='connectivity', include_self=False
            )
            W_struct = W_struct.minimum(W_struct.T)

            norms = np.linalg.norm(X, axis=1)
            norms[norms == 0] = 1e-10  # tránh chia cho 0
            X_normalized = X / norms[:, None]

            W_struct = W_struct.tocoo()
            rows, cols = W_struct.row, W_struct.col
            cos_vals = np.sum(X_normalized[rows] * X_normalized[cols], axis=1)

            W = sparse.csr_matrix((cos_vals, (rows, cols)), shape=(N, N))

        else:
            raise ValueError(
                "W matrix type only include: 'binary', 'heat', 'cosine', 'identity'."
            )

        d_vec = np.array(W.sum(axis=1)).flatten()
        D_mat = np.diag(d_vec)
        L = D_mat - W

        S_int = X.T @ L @ X
        S_glob = X.T @ D_mat @ X

        return S_int, S_glob

    def _compute_projection_matrix(self, S_int, S_glob):
        """
        Compute the optimal projection matrix Theta via Spectral Fisher.

        Parameters
        ----------
        S_int : ndarray
            Intrinsic scatter matrix.
        S_glob : ndarray
            Global scatter matrix.

        Returns
        -------
        theta : ndarray
            Projection matrix of shape (n_features, n_components).
        """
        eigvals_g, Q = eigh(S_glob)
        idx_g = np.argsort(eigvals_g)[::-1]
        eigvals_g = eigvals_g[idx_g]
        Q = Q[:, idx_g]

        mask = eigvals_g > self.min_eigenvalue
        Sigma_k = eigvals_g[mask]
        Q_k = Q[:, mask]
        k = len(Sigma_k)

        inv_sqrt_Sigma = 1.0 / np.sqrt(Sigma_k)
        D_inv_sqrt = np.diag(inv_sqrt_Sigma)

        S_projected = D_inv_sqrt @ (Q_k.T @ S_int @ Q_k) @ D_inv_sqrt

        gamma = self.gamma * np.trace(S_projected) / k
        S_reg = S_projected + gamma * np.eye(k)

        eigvals_prime, B = eigh(S_reg)
        idx_p = np.argsort(eigvals_prime)
        B_sorted = B[:, idx_p]
        eigvals_prime_sorted = eigvals_prime[idx_p]

        inv_sqrt_prime = 1.0 / np.sqrt(np.maximum(eigvals_prime_sorted, self.min_eigenvalue))
        theta = Q_k @ D_inv_sqrt @ B_sorted @ np.diag(inv_sqrt_prime)

        return theta

    def fit(self, X_train, sigma=1.0):
        """
        Fit the model to the training data.

        Parameters
        ----------
        X_train : ndarray of shape (n_samples, n_features)
            Training data (assumed to be mostly inliers).

        Returns
        -------
        self : object
            Returns the instance itself.
        """
        X_scaled = self.scaler.fit_transform(X_train)

        S_int, S_glob = self._compute_manifold_matrices(X_scaled, sigma=sigma)
        self.theta = self._compute_projection_matrix(S_int, S_glob)

        projected_train = self.transform(X_train)

        self.nn_model = NearestNeighbors(n_neighbors=self.k_neighbors, algorithm='auto', n_jobs=-1).fit(projected_train)

        distances, _ = self.nn_model.kneighbors(projected_train)
        train_scores = distances[:, 1]

        self.threshold = np.quantile(train_scores, 1 - self.contamination)

        return self

    def transform(self, X):
        """
        Project data into the learned structural subspace.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Data to project.

        Returns
        -------
        projected : ndarray of shape (n_samples, n_components)
            Projected data.
        """
        if self.theta is None:
            raise RuntimeError("Model is not fitted.")
        X_scaled = self.scaler.transform(X)
        return X_scaled @ self.theta

    def decision_function(self, X):
        """
        Compute the Structural Deviance Score for each sample.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Input data.

        Returns
        -------
        scores : ndarray of shape (n_samples,)
            Outlier scores. Higher values indicate more anomalous.
        """
        projected_test = self.transform(X)
        distances, _ = self.nn_model.kneighbors(projected_test, n_neighbors=1)
        return distances.ravel()

    def predict(self, X):
        """
        Predict whether each sample is an outlier or normal.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Input data.

        Returns
        -------
        y_predict : ndarray of shape (n_samples,)
            Binary labels: 1 for outliers, 0 for normal.
        y_scores : ndarray of shape (n_samples, 2)
            Probability estimates for normal and outlier classes.
        """
        scores = self.decision_function(X).ravel()
        prob_anomaly = np.clip(scores / self.threshold, 0, 1).ravel()
        prob_normal = (1 - prob_anomaly).ravel()
        y_scores = np.column_stack([prob_normal, prob_anomaly])
        y_predict = (scores > self.threshold).astype(int)
        return y_predict, y_scores
    
# dataset_name1 = np.array([  # In case of different dataset types
    # '1_ALOI',
    # '2_annthyroid', '3_backdoor', '4_breastw', '5_campaign',
    # '6_cardio', '7_Cardiotocography', '8_celeba', '9_census', '10_cover', 
    # '11_donors', 
    # '12_fault', '13_fraud', '14_glass',
    # '15_Hepatitis', '16_http', '17_InternetAds', '18_Ionosphere', '19_landsat', '20_letter',
    # '21_Lymphography', '22_magic.gamma', '23_mammography',
    # '24_mnist', '25_musk', '26_optdigits', '27_PageBlocks',
    # '28_pendigits', '29_Pima', '30_satellite',
    #  '31_satimage-2', '32_shuttle','33_skin', '34_smtp', '35_SpamBase',
    #  '36_speech', '37_Stamps', '38_thyroid', '39_vertebral',
    #  '40_vowels', '41_Waveform', '42_WBC', '43_WDBC', '44_Wilt',
    # '45_wine', '46_WPBC', '47_yeast'
# ])

dataset_name1 = np.array([  # In case of different sample sizes
    '11_donors'
])

dataset_links = {
    'Classical': './adbench/Classical/',  # Path to Classical domain datasets
}


columns = ["Dataset", "Model", "KFold", "AUCROC", "AUCPR", "Accuracy", "MCC", "F1 Score",
           "Precision", "Recall", "Time Train", "Time Test", "Manifold matrix type"]  

output_file = "SFF_realworld_data_manifold_matrix_impact_result_different_sample_sizes.csv"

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
    output_dir = "./results/RQ5.2_realworld_data_manifold_matrix_impact_result"
    os.makedirs(output_dir, exist_ok=True)
    
    all_results=[]
    for dataset_array, domain in zip(
        [dataset_name1],
        ['Classical']
    ):
        for name in dataset_array:
            data = load_and_process_dataset(name, domain)
            if data is None:
                continue

            try:
                features, labels = data['X'], data['y']
                print("Original data size:", len(labels))

                for sample_size in [
                    10000,
                    50000, 100000, 150000, 200000, 250000, 300000, 350000, 400000, 450000, 500000 
                ]:

                    if len(labels) > sample_size:
                        print(f"Reducing data size to {sample_size}")
                        _, features, _, labels = train_test_split(features, labels, test_size=10000, random_state=42)

                    results = []

                    for fold, (train_idx, test_idx) in enumerate(kf.split(features, labels), 1):
                        print("="*20 + f" {name} is running on KFOLD={fold}/{n_splits} " + "="*20)

                        # Chia dữ liệu theo Fold
                        X_train_fold, X_test_fold = features[train_idx], features[test_idx]
                        y_train_fold, y_test_fold = labels[train_idx], labels[test_idx]

                        scaler = Get_Scaler(__SCALER)
                        X_train_fold = scaler.fit_transform(X_train_fold)
                        X_test_fold = scaler.transform(X_test_fold)

                        df_train = pd.concat([pd.DataFrame(X_train_fold), pd.DataFrame(y_train_fold)], axis=1, ignore_index=True)
                        df_test = pd.concat([pd.DataFrame(X_test_fold), pd.DataFrame(y_test_fold)], axis=1, ignore_index=True)

                        train_data, train_label, test_data, test_label = preprocess_data(df_train, df_test)

                        for W_matrix in ['binary', 'heat', 'cosine', 'identity']:
                            model = SFF_OD(W_matrix_type=W_matrix)

                            print(f"\n==================== Running SFF on dataset {name}, Manifold matrix={W_matrix} ====================")

                            t0 = time.time()
                            model.fit(X_train=train_data)
                            t1 = time.time()

                            y_predict, y_scores = model.predict(X=test_data)
                            t2 = time.time()

                            # Evaluate performance
                            v = Model_evaluating(test_label, y_predict, y_scores)

                            t_train = t1 - t0
                            t_test = t2 - t1
                            print("training time", t_train)
                            print("testing time", t_test)

                            # Save individual result
                            result = [
                                name + f"_{sample_size}",               # Dataset
                                "SFF",              # Model
                                fold,               # KFold
                                v[0],               # AUCROC
                                v[1],               # AUCPR
                                v[2],               # Accuracy
                                v[3],               # MCC
                                v[4],               # F1 Score
                                v[5],               # Precision
                                v[6],               # Recall
                                t_train,            # Time Train
                                t_test,             # Time Test
                                W_matrix,           # Manifold matrix type

                            ]
                            print(f"Result for SFF on {name} appended to {output_file}")
                            results.append(result)
                
                    all_results.extend(results)

            except Exception as e:
                print(f"Error processing dataset {name}: {e}")
                traceback.print_exc()

    output_path = os.path.join(output_dir, output_file)
    results_df = pd.DataFrame(all_results, columns=columns)
    results_df.to_csv(output_path, mode='w', index=False) 
