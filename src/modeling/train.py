"""Training loop from the course notebooks (SGD + CrossEntropyLoss), with validation and early stopping."""

from __future__ import annotations

import copy
from typing import Callable

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

from src.modeling.utils import get_device

Transform = Callable[[torch.Tensor], torch.Tensor]


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    X: torch.Tensor,
    transform: Transform | None = None,
    batch_size: int = 128,
) -> torch.Tensor:
    """Logits for X in batches, in eval mode, returned on CPU."""
    device = next(model.parameters()).device
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = X[i : i + batch_size].to(device)
        if transform is not None:
            xb = transform(xb)
        out.append(model(xb).cpu())
    return torch.cat(out)


def _keep_frozen_batchnorm_in_eval(model: nn.Module) -> None:
    # A frozen BatchNorm still updates its running stats in train mode; eval mode keeps the pretrained ones.
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in m.parameters()):
            m.eval()


def train(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    n_epochs: int = 100,
    lr: float = 0.01,
    val_data: tuple[torch.Tensor, torch.Tensor] | None = None,
    patience: int = 10,
    momentum: float = 0.9,
    augment: Transform | None = None,
    transform: Transform | None = None,
    device: torch.device | None = None,
    weight_decay: float = 0.0,
    label_smoothing: float = 0.0,
    optimizer_name: str = "sgd",
    use_cosine_scheduler: bool = False,
) -> dict:
    """Train with SGD or AdamW. With val_data, stop when val macro-F1 has not improved for `patience` epochs
    and restore the weights of the best epoch.

    transform runs on train and val batches (e.g. uint8 to normalized float for ResNet);
    augment runs after it, on train batches only.
    """
    device = device or get_device()
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt_key = optimizer_name.lower()
    if opt_key == "sgd":
        optimizer = torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
    elif opt_key == "adamw":
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer_name {optimizer_name!r}; expected 'sgd' or 'adamw'.")

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, n_epochs))
        if use_cosine_scheduler
        else None
    )
    train_loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    eval_loss_fn = nn.CrossEntropyLoss()

    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_f1": [], "best_epoch": None, "best_val_f1": None}
    best_state, best_f1, epochs_without_gain = None, -1.0, 0

    for epoch in range(n_epochs):
        model.train()
        _keep_frozen_batchnorm_in_eval(model)
        losses = []
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            if transform is not None:
                xb = transform(xb)
            if augment is not None:
                xb = augment(xb)
            optimizer.zero_grad()
            loss = train_loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        if scheduler is not None:
            scheduler.step()
        train_loss = sum(losses) / len(losses)
        history["train_loss"].append(train_loss)

        if val_data is None:
            print(f"Epoch {epoch + 1}/{n_epochs}  loss={train_loss:.4f}")
            continue

        X_val, y_val = val_data
        logits = predict_logits(model, X_val, transform=transform)
        y_pred = logits.argmax(dim=1).numpy()
        val_loss = eval_loss_fn(logits, y_val).item()
        val_acc = accuracy_score(y_val.numpy(), y_pred)
        val_f1 = f1_score(y_val.numpy(), y_pred, average="macro")
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)
        print(
            f"Epoch {epoch + 1}/{n_epochs}  loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
            f"val_acc={val_acc:.4f}  val_f1={val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1, epochs_without_gain = val_f1, 0
            best_state = copy.deepcopy(model.state_dict())
            history["best_epoch"], history["best_val_f1"] = epoch + 1, val_f1
        else:
            epochs_without_gain += 1
            if epochs_without_gain >= patience:
                print(f"Early stopping. Best epoch: {history['best_epoch']} (val_f1={best_f1:.4f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return history
