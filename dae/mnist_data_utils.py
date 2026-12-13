import idx2numpy
import os
import numpy as np

def load_mnist_data(data_dir: str = "MNISTdata") -> tuple[np.ndarray, np.ndarray]:
    """
    Load MNIST dataset from the specified directory.
    :param data_dir: Directory where MNIST files are located.
    :return: Tuple of images and labels.
    """
    file_images = f"{data_dir}/train-images-idx3-ubyte/train-images.idx3-ubyte"
    file_labels = f"{data_dir}/train-labels-idx1-ubyte/train-labels.idx1-ubyte"
    if not (os.path.exists(file_images) and os.path.exists(file_labels)):
        raise FileNotFoundError("MNIST data files not found. Please ensure they are in the correct directory.")

    print("Loading MNIST data...")
    images = idx2numpy.convert_from_file(file_images)
    labels = idx2numpy.convert_from_file(file_labels)

    return images, labels

def flatten_and_normalize(images: np.ndarray) -> np.ndarray:
    """
    Flatten and normalize the images.
    :param images: Original images of shape (N, 28, 28).
    :return: Flattened and normalized images of shape (N, 784).
    """
    print("Flattening and normalizing images...")
    X = images.reshape(images.shape[0], -1).astype(np.float32) / 255.0
    return X
