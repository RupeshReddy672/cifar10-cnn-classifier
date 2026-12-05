"""The training loop, written by hand: one epoch of training, one pass of evaluation, and fit()."""

import time

import torch
from torch import nn


def get_device():
    """Use an NVIDIA GPU (Colab), then Apple Silicon (MPS), then the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_one_epoch(model, loader, loss_fn, optimizer, device, scheduler=None):
    model.train()  # dropout on, batch norm uses batch statistics
    total_loss, correct, n = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        logits = model(images)            # 1. forward pass
        loss = loss_fn(logits, labels)    # 2. how wrong are we?

        optimizer.zero_grad()             # 3. clear old gradients
        loss.backward()                   # 4. backpropagation
        optimizer.step()                  # 5. update the weights
        if scheduler is not None:
            scheduler.step()              # OneCycleLR changes the learning rate every batch

        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        n += labels.size(0)
    return total_loss / n, correct / n


@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    model.eval()  # dropout off, batch norm uses running statistics
    total_loss, correct, n = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        total_loss += loss_fn(logits, labels).item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        n += labels.size(0)
    return total_loss / n, correct / n


def fit(model, train_loader, val_loader, epochs, device, lr=1e-3, weight_decay=5e-4,
        one_cycle=True, verbose=True, log_file="results/training_log.txt"):
    """Train with AdamW (and optionally a one-cycle learning-rate schedule). Returns the history."""
    model.to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = None
    if one_cycle:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=lr, epochs=epochs, steps_per_epoch=len(train_loader))

    history = {"epoch": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "seconds": []}
    for epoch in range(1, epochs + 1):
        start = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, loss_fn, optimizer, device, scheduler)
        val_loss, val_acc = evaluate(model, val_loader, loss_fn, device)
        secs = time.time() - start
        for key, value in zip(history, [epoch, train_loss, train_acc, val_loss, val_acc, secs]):
            history[key].append(value)
        line = (f"epoch {epoch:2d} | train loss {train_loss:.3f} acc {train_acc:.3f} | "
                f"val loss {val_loss:.3f} acc {val_acc:.3f} | {secs:.0f}s")
        if verbose:
            print(line, flush=True)
        if log_file:
            with open(log_file, "a") as f:
                f.write(f"{type(model).__name__} {line}\n")
    return history


@torch.no_grad()
def predict(model, loader, device):
    """Return (predicted labels, true labels, probabilities) for a whole loader."""
    model.eval()
    preds, trues, probs = [], [], []
    for images, labels in loader:
        logits = model(images.to(device))
        p = torch.softmax(logits, dim=1).cpu()
        probs.append(p)
        preds.append(p.argmax(dim=1))
        trues.append(labels)
    return torch.cat(preds).numpy(), torch.cat(trues).numpy(), torch.cat(probs).numpy()
