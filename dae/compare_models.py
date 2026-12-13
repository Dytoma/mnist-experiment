from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, normalized_mutual_info_score
import numpy as np
import torch
from data_clustering_models import run_pca, run_tsne, run_umap

# Subsample 10,000 points for fast, fair comparison
def compare_embeddings(
        X: np.ndarray,
        y_true: np.ndarray,
        model,
        random_state=42
) -> None:
    """
    Compare the performance of different embedding methods.
    :param X: The input data.
    :param y_true: The true labels.
    :param model: The dae trained model.
    :param random_state: The random state for reproducibility.
    :return:
    """
    rng = np.random.default_rng(42)
    idx = rng.choice(len(X), size=10_000, replace=False)
    X_sub = X[idx]
    y_sub = y_true[idx]

    # 1. Extract 2D embeddings for all four methods
    model.eval()
    with torch.no_grad():
        Z_dae = model.encoder(torch.from_numpy(X_sub)).numpy()

    Z_pca = run_pca(X_sub)
    Z_tsne = run_tsne(X_sub, 30)
    Z_umap = run_umap(X_sub, 15, 0.1)

    embeddings = {
        "PCA": Z_pca,
        "DAE (2D)": Z_dae,
        "t-SNE": Z_tsne,
        "UMAP": Z_umap,
    }

    # 2. Evaluate each 2D embedding with k-means (k=10)
    print(f"{'Method':<12} | {'Silhouette (k-means)':>20} | {'k-means NMI':>12}")
    print("-" * 50)

    for name, Z_emb in embeddings.items():
        kmeans = KMeans(n_clusters=10, n_init=10, random_state=42)
        pred_clusters = kmeans.fit_predict(Z_emb)

        sil = silhouette_score(Z_emb, pred_clusters)
        nmi = normalized_mutual_info_score(y_sub, pred_clusters)
        print(f"{name:<12} | {sil:>20.4f} | {nmi:>12.4f}")
