import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap
import time

def run_pca(X: np.ndarray) -> np.ndarray:
    """
    Run PCA on the dataset.
    :param X: Input data of shape (N, D).
    :return: PCA transformed data of shape (N, 2).
    """
    print(f"Running PCA on {X.shape[0]} samples...")
    start_time = time.time()
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X)
    print(f"PCA finished in {time.time() - start_time:.2f} seconds.")

    return X_pca


# 4. Run t-SNE
# Note: t-SNE is computationally expensive and scales O(N^2). It will take several minutes.
def run_tsne(X: np.ndarray, perplexity: float) -> np.ndarray:
    """
    Run t-SNE on the dataset.
    :param X: Input data of shape (N, D).
    :param perplexity: Perplexity parameter for t-SNE.
    :return: t-SNE transformed data of shape (N, 2).
    """
    print(f"Running t-SNE on {X.shape[0]} samples with perplexity {perplexity}...")
    start_time = time.time()
    tsne = TSNE(n_components=2, random_state=42, n_jobs=-1, perplexity=perplexity)
    X_tsne = tsne.fit_transform(X)
    print(f"t-SNE finished in {time.time() - start_time:.2f} seconds.")

    return X_tsne

# 5. Run UMAP
def run_umap(X: np.ndarray, n_neighbors: int, min_dist: float) -> np.ndarray:
    """
    Run UMAP on the dataset.
    :param X: Input data of shape (N, D).
    :param n_neighbors: Number of neighbors for UMAP.
    :param min_dist: Minimum distance for UMAP.
    :return: UMAP transformed data of shape (N, 2).
    """
    print(f"Running UMAP on {X.shape[0]} samples with {n_neighbors} neighbors and min_dist {min_dist}...")
    start_time = time.time()
    reducer = umap.UMAP(
        n_components=2,
        random_state=42,
        n_jobs=-1,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        compatibility_layout=False
    )
    X_umap = reducer.fit_transform(X)
    print(f"UMAP finished in {time.time() - start_time:.2f} seconds.")

    return X_umap
