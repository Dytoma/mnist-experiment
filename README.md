# ML2026BJ – HW10: CNN classification and Deep Autoencoder on MNIST

This project holds two experiments on the MNIST training set:

| Folder | Experiment | Entry point |
|--------|------------|-------------|
| `cnn/` | CNN digit classifier (train / validation / test split, learning curves, classification report, confusion matrix, misclassified samples) | `cnn/cnn_training.py` |
| `dae/` | Deep Autoencoder with a 2D bottleneck, compared with PCA, t-SNE and UMAP embeddings (K-Means, silhouette score, NMI) | `dae/dae_experiment.py` |

The figures from our runs are in `results/`, and the write-up is `MNIST_experiment_report.pdf`.

## Project layout

```
ML2026BJ_HW10_2026400598/
├── MNISTdata/                  <-- must be added by you (see below)
├── cnn/
│   ├── cnn_training.py          # entry point
│   ├── cnn_baseline_model.py
│   ├── cnn_model_v2.py
│   ├── dataset_sampling_for_training.py
│   ├── model_assessment.py
│   └── mnist_data_utils.py
├── dae/
│   ├── dae_experiment.py        # entry point
│   ├── compare_models.py
│   ├── data_clustering_models.py
│   └── mnist_data_utils.py
├── results/
├── requirements.txt
└── README.md
```

## 1. Data: `MNISTdata/` must be in the root folder

The dataset is not included. Download it from [Kaggle (MNIST Dataset)](https://www.kaggle.com/datasets/hojjatk/mnist-dataset) and extract it into a `MNISTdata` folder in the project root (next to `cnn/` and `dae/`), with this structure:

```
MNISTdata/
├── train-images-idx3-ubyte/
│   └── train-images.idx3-ubyte
└── train-labels-idx1-ubyte/
    └── train-labels.idx1-ubyte
```

Both experiments load the data from the relative path `MNISTdata`, so **run every command below from the project root**. If you run a script from inside `cnn/` or `dae/`, it stops with `FileNotFoundError: MNIST data files not found`.

## 2. Create the shared environment

Both experiments use one environment. Python 3.10 or newer is required (the code uses `tuple[...]` type hints); it was tested with Python 3.12.

From the project root:

```bash
# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

python3 -m pip install --upgrade pip

# 1) PyTorch, CPU-only build (from the PyTorch index)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 2) All other dependencies
pip install -r requirements.txt
```

PyTorch is installed in a separate step because the CPU build comes from PyTorch's own package index. A plain `pip install torch` on Linux downloads the much larger CUDA build.

### Using conda instead

```bash
conda create -n hw10 python=3.12 -y
conda activate hw10
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### Check the installation

```bash
python -c "import torch, torchvision, sklearn, umap, idx2numpy; print(torch.__version__, 'CUDA:', torch.cuda.is_available())"
```

With the CPU build, this prints a version ending in `+cpu` and `CUDA: False`.

## 3. Run the CNN experiment

From the project root:

```bash
python3 cnn/cnn_training.py
```

What it does:

- Splits the 60,000 training images into 70% train, 20% validation and 10% test (stratified, `random_state=42`), standardised with training-set statistics only.
- Trains `MNISTCNNv2` (from `cnn/cnn_model_v2.py`) for 15 epochs with Adam (lr = 1e-3). To train the baseline model instead, replace `MNISTCNNv2` with `MNISTCNN` in `main()` of `cnn/cnn_training.py`.
- Uses a GPU when one is available, otherwise the CPU.

Outputs, written to the project root:

| File | Content |
|------|---------|
| `best_mnist_cnn.pt` | Weights of the epoch with the lowest validation loss |
| `Learning_curves.png` | Training and validation loss / accuracy |
| `CR_CM.png` | Confusion matrix (the classification report is printed in the terminal) |
| `misclassified_samples.png` | Test images the model got wrong |

The figures are saved to files only; no plot window opens.

## 4. Run the DAE experiment

From the project root:

```bash
python3 dae/dae_experiment.py
```

Optional arguments:

| Argument | Default | Description |
|----------|---------|-------------|
| `--data_dir` | `MNISTdata` | Folder holding the MNIST files |
| `--reconstruction_path` | none | If given, saves a figure of original vs. reconstructed digits to this path |

Example that also saves the reconstructions:

```bash
python dae/dae_experiment.py --reconstruction_path results/dae_reconstruction.png
```

What it does:

1. Flattens and normalises the images to [0, 1].
2. Trains a deep autoencoder (784 → 512 → 128 → 32 → **2** → 32 → 128 → 512 → 784) for 25 epochs.
3. Shows the 2D latent space coloured by digit label (labels are used only for the plot and the evaluation).
4. Compares the autoencoder embedding with PCA, t-SNE and UMAP using K-Means clustering, and prints a table of silhouette scores and NMI.

The latent-space plot opens in a window; close it to let the script continue. t-SNE and UMAP on 60,000 samples take several minutes on a CPU.

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `FileNotFoundError: MNIST data files not found` | Run from the project root, and check the `MNISTdata/` structure in section 1. |
| `ModuleNotFoundError: No module named 'umap'` | Install `umap-learn` (not `umap`): `pip install umap-learn`. |
| No display available (e.g. over SSH) | Run `export MPLBACKEND=Agg` first. The DAE latent-space plot is then skipped (it is shown, never saved), and the script keeps running. |
