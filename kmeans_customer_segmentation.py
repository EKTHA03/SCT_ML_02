"""
K-means customer segmentation script (fixed)
- Generates a synthetic dataset of customer purchase history
- Preprocesses (drops ID, scales features)
- Runs KMeans clustering
- Visualizes clusters (Annual Income vs Spending Score + PCA 2D projection)
- Prints cluster centers (original space) and cluster sizes
- Saves dataset with cluster labels to customer_data.csv
"""
from __future__ import annotations

import sys

# Import third-party libraries with a helpful error if missing
try:
    import numpy as np
    import pandas as pd
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    import matplotlib.pyplot as plt
    import seaborn as sns
except Exception as e:  # pragma: no cover
    print("Missing required package. Please install requirements: pip install numpy pandas scikit-learn matplotlib seaborn")
    raise

# Reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


def generate_synthetic_customers(n_customers: int = 400, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """
    Generate synthetic customer purchase history.
    Returns a DataFrame with columns:
      CustomerID, AnnualIncome_k$, SpendingScore, PurchasesPerMonth, AvgPurchaseValue_$, TrueCluster
    """
    np.random.seed(random_state)

    # Define realistic cluster centers (Annual Income in k$, Spending Score 1-100, Purchases/month, Avg purchase $)
    cluster_centers = np.array([
        [25, 80, 18, 35],   # low income, high spenders, frequent small purchases
        [85, 35, 4, 200],   # high income, low spenders, infrequent expensive purchases
        [50, 60, 10, 90],   # mid income, moderate spenders
        [18, 20, 2, 25],    # low income, low spenders
        [120, 90, 22, 240], # very high income, very high spenders, frequent very expensive purchases
    ])

    # Assign approximate sizes for each generated cluster (multinomial)
    cluster_sizes = np.random.multinomial(n_customers, [1/5]*5)

    rows = []
    for i, (center, size) in enumerate(zip(cluster_centers, cluster_sizes)):
        income_c, score_c, purchases_c, avg_val_c = center

        # If size == 0 skip (robustness)
        if size == 0:
            continue

        incomes = np.random.normal(income_c, 8, size)
        scores = np.random.normal(score_c, 10, size)
        purchases = np.random.normal(purchases_c, 3, size)
        avg_vals = np.random.normal(avg_val_c, 25, size)

        # Clip to realistic bounds
        incomes = np.clip(incomes, 10, 250)  # in thousands
        scores = np.clip(scores, 1, 100)
        purchases = np.clip(purchases, 0, 60)
        avg_vals = np.clip(avg_vals, 1, 500)

        for inc, sc, pur, av in zip(incomes, scores, purchases, avg_vals):
            rows.append({
                "AnnualIncome_k$": round(float(inc), 2),
                "SpendingScore": round(float(sc), 2),
                "PurchasesPerMonth": int(round(pur)),
                "AvgPurchaseValue_$": round(float(av), 2),
                "TrueCluster": int(i)  # ground truth cluster id from generation
            })

    df = pd.DataFrame(rows)
    df.insert(0, "CustomerID", range(1, len(df) + 1))

    # Shuffle rows for realism
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)

    return df


def run_kmeans_and_visualize(df: pd.DataFrame, n_clusters: int = 5, save_csv: bool = True) -> None:
    """
    Preprocess, run KMeans clustering, print insights and visualize results.
    """
    # Features to use for clustering (drop ID and TrueCluster)
    features = ["AnnualIncome_k$", "SpendingScore", "PurchasesPerMonth", "AvgPurchaseValue_$"]
    X = df[features].astype(float).copy()  # ensure numeric dtype

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Fit KMeans
    # Use n_init=10 which is widely supported across sklearn versions
    kmeans = KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=10)
    kmeans.fit(X_scaled)
    labels = kmeans.labels_

    # Add cluster labels to dataframe
    df["Cluster"] = labels

    # Cluster centers -> inverse transform back to original feature space
    centers_original = scaler.inverse_transform(kmeans.cluster_centers_)
    centers_df = pd.DataFrame(centers_original, columns=features)
    centers_df.index.name = "Cluster"

    # Print basic insights
    print("\nCluster centers (approximate, original feature space):")
    print(centers_df.round(2))

    print("\nNumber of customers in each cluster:")
    print(df["Cluster"].value_counts().sort_index())

    # Visualization setup
    sns.set(style="whitegrid", palette="tab10")

    # Scatter: Annual Income vs Spending Score
    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        data=df,
        x="AnnualIncome_k$",
        y="SpendingScore",
        hue="Cluster",
        palette="tab10",
        legend="full",
        s=50,
        alpha=0.85
    )
    plt.title("Customers: Annual Income vs Spending Score (KMeans clusters)")
    plt.xlabel("Annual Income (k$)")
    plt.ylabel("Spending Score")
    plt.legend(title="Cluster")
    plt.tight_layout()
    plt.show()

    # PCA for 2D visualization of all features
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)
    centers_pca = pca.transform(kmeans.cluster_centers_)

    pca_df = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
    pca_df["Cluster"] = labels

    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        data=pca_df,
        x="PC1",
        y="PC2",
        hue="Cluster",
        palette="tab10",
        legend="full",
        s=50,
        alpha=0.85
    )
    plt.scatter(centers_pca[:, 0], centers_pca[:, 1], c="black", s=150, marker="X", label="Centroids")
    plt.title("PCA projection (2D) of customers with cluster centroids")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Optionally save dataset with cluster labels
    if save_csv:
        output_csv = "customer_data.csv"
        df.to_csv(output_csv, index=False)
        print(f"\nSaved generated dataset with cluster labels to '{output_csv}'")


def main() -> None:
    df = generate_synthetic_customers(n_customers=400, random_state=RANDOM_STATE)
    # Choose number of clusters between 3 and 6 (script generated 5 clusters)
    run_kmeans_and_visualize(df, n_clusters=5, save_csv=True)


if __name__ == "__main__":
    main()