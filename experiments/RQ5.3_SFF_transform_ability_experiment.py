import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns 
import os 
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from sklearn.model_selection import train_test_split
from models.SFF_OD import SFF_OD
from sklearn.neighbors import NearestNeighbors
from sklearn.manifold import TSNE

dataset_links = {
    'Classical': './adbench/Classical/',  # Path to Classical domain datasets
}

dataset_name1 = np.array([ "1_ALOI", "2_annthyroid", "6_cardio", "8_celeba", "9_census", "10_cover", "11_donors", "14_glass",  "20_letter", 
    "21_Lymphography", "23_mammography", "24_mnist", "27_PageBlocks", "32_shuttle", "36_speech", "37_Stamps", "38_thyroid", "40_vowels", 
    "44_Wilt"])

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

for dataset_name in dataset_name1:
    output_dir = "./figures/RQ5.3-SFF_transform_visualize/Histogram_visalization"

    os.makedirs(output_dir, exist_ok=True)
    data = load_and_process_dataset(dataset_name, "Classical")

    if data is not None:
        features, labels = data["X"], data["y"]

        if len(labels) > 10000:
            print("Reducing data size to 10000")
            _, features, _, labels = train_test_split(
                features, labels, test_size=10000, random_state=42
            )

        X_train, X_test, y_train, y_test = train_test_split(
            features, labels, test_size=0.3, random_state=42
        )

        df_train = pd.concat(
            [pd.DataFrame(X_train), pd.DataFrame(y_train)],
            axis=1,
            ignore_index=True,
        )
        df_test = pd.concat(
            [pd.DataFrame(X_test), pd.DataFrame(y_test)],
            axis=1,
            ignore_index=True,
        )

        train_data, train_label, test_data, test_label = preprocess_data(
            df_train, df_test
        )

        model = SFF_OD(contamination=0.1)
        model.fit(X_train=train_data)

        NORMAL_LABEL = 0
        ANOMALY_LABEL = 1

        test_label_arr = np.array(test_label).flatten()

        X_test_normal = test_data[test_label_arr == NORMAL_LABEL]
        X_test_anomaly = test_data[test_label_arr == ANOMALY_LABEL]

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(
            f"SFF Normalized Anomaly Scores p(x) - Dataset: {dataset_name}",
            fontsize=13,
            fontweight="bold",
            y=1.02,
        )

        contamination = getattr(model, "contamination", 0.01)

        ax1 = axes[0]

        nn_train_orig = NearestNeighbors(
            n_neighbors=2, metric="minkowski", p=2
        ).fit(train_data)
        train_dists_orig, _ = nn_train_orig.kneighbors(train_data)
        train_self_dist_orig = train_dists_orig[:, 1]

        threshold_orig = np.percentile(
            train_self_dist_orig, 100 * (1 - contamination)
        )
        if threshold_orig == 0:
            threshold_orig = 1e-8  

        nn_orig = NearestNeighbors(
            n_neighbors=1, metric="minkowski", p=2
        ).fit(train_data)
        dist_normal_orig, _ = nn_orig.kneighbors(X_test_normal)
        dist_anomaly_orig, _ = nn_orig.kneighbors(X_test_anomaly)

        unclipped_scaled_normal = dist_normal_orig.flatten() / threshold_orig
        unclipped_scaled_anomaly = dist_anomaly_orig.flatten() / threshold_orig

        sns.histplot(
            unclipped_scaled_normal,
            color="#4C72B0",
            label="Normal",
            stat="density",
            kde=True,
            ax=ax1,
            alpha=0.5,
            bins=35,
        )
        sns.histplot(
            unclipped_scaled_anomaly,
            color="#C44E52",
            label="Anomaly",
            stat="density",
            kde=True,
            ax=ax1,
            alpha=0.5,
            bins=35,
        )

        ax1.axvline(x=1.0, color='green', linestyle='--', linewidth=2, label='Threshold')

        ax1.set_title("Before Projection", fontsize=11)
        ax1.set_xlabel("Anomaly score", fontsize=10)
        ax1.set_ylabel("Density", fontsize=10)
        ax1.legend(loc="upper right")
        ax1.grid(True, linestyle=":", alpha=0.5)

        ax2 = axes[1]

        train_data_trans = model.transform(train_data)
        X_test_normal_trans = model.transform(X_test_normal)
        X_test_anomaly_trans = model.transform(X_test_anomaly)

        if (
            hasattr(model, "threshold")
            and model.threshold is not None
            and model.threshold > 0
        ):
            threshold_trans = model.threshold
        else:
            nn_train_trans = NearestNeighbors(
                n_neighbors=2, metric="minkowski", p=2
            ).fit(train_data_trans)
            train_dists_trans, _ = nn_train_trans.kneighbors(train_data_trans)
            threshold_trans = np.percentile(
                train_dists_trans[:, 1], 100 * (1 - contamination)
            )
            if threshold_trans == 0:
                threshold_trans = 1e-8

        nn_trans = NearestNeighbors(
            n_neighbors=1, metric="minkowski", p=2
        ).fit(train_data_trans)
        dist_normal_trans, _ = nn_trans.kneighbors(X_test_normal_trans) / threshold_trans
        dist_anomaly_trans, _ = nn_trans.kneighbors(X_test_anomaly_trans) / threshold_trans

        unclipped_scaled_normal_trans = (
            dist_normal_trans.flatten() 
        )
        unclipped_scaled_anomaly_trans = (
            dist_anomaly_trans.flatten()
        )

        sns.histplot(
            unclipped_scaled_normal_trans,
            color="#4C72B0",
            label="Normal",
            stat="density",
            kde=True,
            ax=ax2,
            alpha=0.5,
            bins=35,
        )
        sns.histplot(
            unclipped_scaled_anomaly_trans,
            color="#C44E52",
            label="Anomaly",
            stat="density",
            kde=True,
            ax=ax2,
            alpha=0.5,
            bins=35,
        )

        ax2.axvline(x=1.0, color='green', linestyle='--', linewidth=2, label='Threshold')


        ax2.set_title("After Projection", fontsize=11)
        ax2.set_xlabel("Anomaly score", fontsize=10)
        ax2.set_ylabel("Density", fontsize=10)
        ax2.legend(loc="upper right")
        ax2.grid(True, linestyle=":", alpha=0.5)

        plt.tight_layout()
        save_path = os.path.join(
            output_dir, f"RQ5.3_histogram_{dataset_name}_SFF_transform_visualize.png"
        )
        plt.show()

for dataset_name in dataset_name1:
    output_dir = "./figures/RQ5.3-SFF_transform_visualize/TSNE_visualization"
    os.makedirs(output_dir, exist_ok=True)  

    data = load_and_process_dataset(dataset_name, "Classical")

    if data is not None:
        features, labels = data["X"], data["y"]

        if len(labels) > 10000:
            print("Reducing data size to 10000")
            _, features, _, labels = train_test_split(features, labels, test_size=10000, random_state=42)
        
        X_train, X_test, y_train, y_test = train_test_split(
            features, labels, test_size=0.3, random_state=42
        )

        df_train = pd.concat([pd.DataFrame(X_train), pd.DataFrame(y_train)], axis=1, ignore_index=True)
        df_test = pd.concat([pd.DataFrame(X_test), pd.DataFrame(y_test)], axis=1, ignore_index=True)

        train_data, train_label, test_data, test_label = preprocess_data(df_train, df_test)


        model = SFF_OD()
        model.fit(X_train=train_data)

        features_before_train = train_data
        features_before_test = test_data

        features_after_train = model.transform(train_data)
        features_after_test = model.transform(test_data)


        hue_train = np.full(len(train_label), "Train Normal")          
        hue_test = np.where(test_label == 0, "Test Normal", "Test Anomaly")

        X_before_combined = np.vstack([features_before_train, features_before_test])
        hue_before_combined = np.concatenate([hue_train, hue_test])

        X_after_combined = np.vstack([features_after_train, features_after_test])
        hue_after_combined = np.concatenate([hue_train, hue_test])

        reducer_before = TSNE(n_components=2, random_state=42)
        reducer_after = TSNE(n_components=2, random_state=42)

        x_before_2d = reducer_before.fit_transform(X_before_combined)

        x_after_2d = reducer_after.fit_transform(X_after_combined)

        fig, axes = plt.subplots(1, 2, figsize=(16, 7))

        color_palette = {
            "Train Normal": "#1f77b4",  
            "Test Normal": "#1fcc1f",   
            "Test Anomaly": "#d62728"   
        }

        sns.scatterplot(
            x=x_before_2d[:, 0],
            y=x_before_2d[:, 1],
            hue=hue_before_combined,
            palette=color_palette,
            alpha=0.6,
            ax=axes[0],
        )
        axes[0].set_title(f"{dataset_name} before transform by SFF", fontsize=13)
        axes[0].set_xlabel("t-SNE Component 1")
        axes[0].set_ylabel("t-SNE Component 2")
        axes[0].legend(title="Data Type")

        sns.scatterplot(
            x=x_after_2d[:, 0],
            y=x_after_2d[:, 1],
            hue=hue_after_combined,
            palette=color_palette,
            alpha=0.6,
            ax=axes[1],
        )
        axes[1].set_title(f"{dataset_name} after transform by SFF", fontsize=13)
        axes[1].set_xlabel("t-SNE Component 1")
        axes[1].set_ylabel("t-SNE Component 2")
        axes[1].legend(title="Data Type")

        plt.tight_layout()
        fig.savefig(os.path.join(output_dir, f"RQ5.3_TSNE_{dataset_name}_SFF_transform_visualize.png"))
        plt.show()
        plt.close(fig)  

    else:
        print(f" ERROR: Can not load dataset {dataset_name}. Ignore...")
        print("\n\n\n=====================================================================\n\n\n")