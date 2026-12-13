import torch
import torch.nn as nn

from cnn_baseline_model import MNISTCNN
from cnn_model_v2 import MNISTCNNv2
from dataset_sampling_for_training import train_loader, val_loader
from model_assessment import plot_training_history, plot_cr_cm


def cnn_train(
        device,
        model: MNISTCNN | MNISTCNNv2,
        optimizer,
        criterion,
        epochs=10
) -> dict:
    """
    Train the CNN model on the MNIST dataset.
    :param device: torch device
    :param model: CNN model to be trained.
    :param optimizer: Optimizer for training.
    :param criterion: Loss function.
    :param epochs: Number of training epochs.
    :return: Dictionary containing training history.
    """
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        # --- Training ---
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            tr_loss += loss.item() * X_batch.size(0)
            tr_correct += (logits.argmax(dim=1) == y_batch).sum().item()
            tr_total += X_batch.size(0)

        scheduler.step()
        # --- Validation ---
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                logits = model(X_batch)
                loss = criterion(logits, y_batch)
                val_loss += loss.item() * X_batch.size(0)
                val_correct += (logits.argmax(dim=1) == y_batch).sum().item()
                val_total += X_batch.size(0)

        tr_loss /= tr_total
        val_loss /= val_total
        tr_acc = tr_correct / tr_total
        val_acc = val_correct / val_total

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(val_acc)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "best_mnist_cnn.pt")

        current_lr = scheduler.get_last_lr()[0]
        print(
            f"Epoch {epoch:02d} (LR: {current_lr:.5f}) | Train Loss: {tr_loss:.4f}, Acc: {tr_acc:.4f} | Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")
    return history


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MNISTCNNv2().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = cnn_train(device, model, optimizer, criterion, epochs=15)
    plot_training_history(history)
    plot_cr_cm(model, device)

if __name__ == "__main__":
    main()
