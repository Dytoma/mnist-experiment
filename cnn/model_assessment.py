import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import numpy as np
import torch

from dataset_sampling_for_training import test_loader, X_test_normalised


def plot_training_history(history, output_path="Learning_curves.png"):
    """
    Plot the training and validation loss and accuracy curves.
    :param history: Dictionary containing 'train_loss', 'val_loss', 'train_acc', 'val_acc'.
    :param output_path: Path to save the figure.
    :return: None
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history["train_loss"], label="Train")
    axes[0].plot(history["val_loss"], label="Validation")
    axes[0].set_title("Loss Curve"); axes[0].set_xlabel("Epoch"); axes[0].legend()

    axes[1].plot(history["train_acc"], label="Train")
    axes[1].plot(history["val_acc"], label="Validation")
    axes[1].set_title("Accuracy Curve"); axes[1].set_xlabel("Epoch"); axes[1].legend()
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path)
        plt.close()
    else:
        plt.show()


def __error_analysis(
        y_pred,
        y_true,
        Output_path="misclassified_samples.png"
) -> None:
    """
    Analyze and visualize misclassified samples from the test set.
    :param y_pred: Predicted labels.
    :param y_true: True labels.
    :param Output_path: Path to save the figure.
    :return: None
    """
    wrong_idx = np.where(y_pred != y_true)[0]
    print(f"Total misclassified: {len(wrong_idx)} / {len(y_true)}")
    X_test = X_test_normalised

    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    for ax, idx in zip(axes.flat, wrong_idx[:10]):
        ax.imshow(X_test[idx, 0], cmap="gray")
        ax.set_title(f"True: {y_true[idx]} | Pred: {y_pred[idx]}")
        ax.axis("off")
    plt.tight_layout()
    if Output_path:
        plt.savefig(Output_path)
        plt.close()
    else:
        plt.show()


def plot_cr_cm(
        model,
        device,
        output_path="CR_CM.png",
) -> None:
    """
    Plot the classification report and confusion matrix for the trained model on the test set.
    :param model: MNISTCNN model to evaluate.
    :param device: Device to run the model on.
    :param output_path: Path to save the figure.
    :return: None
    """
    model.load_state_dict(torch.load("best_mnist_cnn.pt"))
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            logits = model(X_batch.to(device))
            all_preds.append(logits.argmax(dim=1).cpu().numpy())
            all_labels.append(y_batch.numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)

    print(classification_report(y_true, y_pred, digits=4))

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=range(10))
    disp.plot(cmap="Blues", values_format="d")
    plt.title("MNIST Test Confusion Matrix")
    if output_path:
        plt.savefig(output_path)
        plt.close()
    else:
        plt.show()
    __error_analysis(y_pred, y_true)

