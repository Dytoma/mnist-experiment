import numpy as np
import torch
from mnist_data_utils import load_mnist_data
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split

X_all, y_all = load_mnist_data("MNISTdata")

# 2. First split: hold out 10% (6,000) as the untouched Test set
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X_all, y_all, test_size=0.10, random_state=42, stratify=y_all
)

# 3. Second split: carve 20% of the total (2/9 of remaining) as the Validation set
# Result: 70% Train (42,000) / 20% Val (12,000) / 10% Test (6,000)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=(2 / 9), random_state=42, stratify=y_train_val
)

# 4. Standardize using ONLY training split statistics to avoid data leakage
mean = X_train.mean()
std = X_train.std()

X_test_normalised  = (X_test - mean) / std
X_test_normalised  = X_test_normalised[:, np.newaxis, :, :]

train_transform = transforms.Compose([
    transforms.RandomAffine(
        degrees=10,              # +/- 10 degree rotation
        translate=(0.1, 0.1),    # +/- 10% horizontal/vertical shift
        scale=(0.9, 1.1),        # +/- 10% zoom
        fill=0.0                 # black background fill
    ),
    transforms.Normalize((mean,), (std,))
])

eval_transform = transforms.Compose([
    transforms.Normalize((mean,), (std,))
])

class MNISTDataset(Dataset):
    def __init__(self, X, y, transform=None):
        # Store as (N, 1, 28, 28) float tensors in [0, 1]
        self.X = torch.tensor(X[:, np.newaxis, :, :], dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.transform = transform

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        img = self.X[idx]
        if self.transform:
            img = self.transform(img)
        return img, self.y[idx]

train_loader = DataLoader(MNISTDataset(X_train, y_train, train_transform), batch_size=64, shuffle=True)
val_loader   = DataLoader(MNISTDataset(X_val, y_val, eval_transform), batch_size=256, shuffle=False)
test_loader  = DataLoader(MNISTDataset(X_test, y_test, eval_transform), batch_size=256, shuffle=False)
