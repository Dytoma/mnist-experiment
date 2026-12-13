import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import argparse

from mnist_data_utils import load_mnist_data, flatten_and_normalize
from compare_models import compare_embeddings

def parse_arguments():
    parser = argparse.ArgumentParser(description="Run Deep Autoencoder on MNIST dataset.")
    parser.add_argument("--data_dir", type=str, default="MNISTdata", help="Directory where MNIST files are located.")
    parser.add_argument("--reconstruction_path", type=str, default=None, help="Optional path to save reconstruction plots.")
    return parser.parse_args()

# 1. Define Deep Autoencoder with a 2D linear bottleneck
class DeepAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(784, 512), nn.ReLU(),
            nn.Linear(512, 128), nn.ReLU(),
            nn.Linear(128, 32),  nn.ReLU(),
            nn.Linear(32, 2)  # Linear 2D bottleneck (no activation)
        )
        self.decoder = nn.Sequential(
            nn.Linear(2, 32),    nn.ReLU(),
            nn.Linear(32, 128),  nn.ReLU(),
            nn.Linear(128, 512), nn.ReLU(),
            nn.Linear(512, 784), nn.Sigmoid()  # Matches [0, 1] pixel range
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z



# 2. Train unsupervised (reconstruct x from x)
def train_autoencoder(
        model,
        loader,
        x: np.ndarray,
        epochs=20,
        lr=1e-3) -> None:
    """
    Train the deep autoencoder model.

    :param model: Model to be trained.
    :param loader: DataLoader for training data.
    :param x: Input data of shape (N, 784).
    :param epochs: Number of training epochs.
    :param lr: Learning rate for the optimizer.
    :return: None
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCELoss()

    for epoch in range(epochs):
        total_loss = 0.0
        for (batch_x,) in loader:
            recon, _ = model(batch_x)
            loss = criterion(recon, batch_x)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch_x)

        print(f"Epoch {epoch+1:02d} | BCE Loss: {total_loss / len(x):.4f}")


def plot_reconstructions(model, X, output_path: str, n=10):
    model.eval()
    samples = torch.from_numpy(X[:n])
    with torch.no_grad():
        recons, _ = model(samples)
    recons = recons.numpy()

    fig, axes = plt.subplots(2, n, figsize=(12, 2.8))
    for i in range(n):
        # Original
        axes[0, i].imshow(X[i].reshape(28, 28), cmap="gray")
        axes[0, i].axis("off")
        # Reconstructed from 2D code
        axes[1, i].imshow(recons[i].reshape(28, 28), cmap="gray")
        axes[1, i].axis("off")

    axes[0, 0].set_title("Original", loc="left", fontsize=10)
    axes[1, 0].set_title("Reconstructed (2D)", loc="left", fontsize=10)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"\nReconstruction plots saved to '{output_path}'.")


# 3. Extract 2D codes and visualize
def extract_and_plot_latent_codes(
        model: DeepAutoencoder,
        x: np.ndarray,
        y_true: np.ndarray):
    """
    Extract 2D latent codes from the autoencoder and plot them.

    :param model: Trained autoencoder model.
    :param x: Input data of shape (N, 784).
    :param y_true: True labels for coloring the scatter plot.
    :return: None
    """
    model.eval()
    with torch.no_grad():
        Z = model.encoder(torch.from_numpy(x)).numpy()

    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(Z[:, 0], Z[:, 1], c=y_true, cmap="tab10", s=2, alpha=0.6)
    plt.colorbar(scatter, ticks=range(10), label="Digit (for evaluation only)")
    plt.title("MNIST 2D Representation (Deep Autoencoder)")
    plt.xlabel("Latent Dim 1")
    plt.ylabel("Latent Dim 2")
    plt.tight_layout()
    plt.show()


def main():
    args = parse_arguments()
    X_raw, y_true = load_mnist_data(args.data_dir)
    X = flatten_and_normalize(X_raw)
    loader = DataLoader(TensorDataset(torch.from_numpy(X)), batch_size=256, shuffle=True)
    model = DeepAutoencoder()

    train_autoencoder(model, loader, X, epochs=25)
    if args.reconstruction_path is not None:
        os.makedirs(os.path.dirname(args.reconstruction_path), exist_ok=True)
        plot_reconstructions(model, X, args.reconstruction_path)
    extract_and_plot_latent_codes(model, X, y_true)
    compare_embeddings(X, y_true, model)


if __name__ == "__main__":
    main()
