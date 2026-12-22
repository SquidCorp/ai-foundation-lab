import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from labs.tp01.dataset import FEATURE_COLUMNS, generate_dataset
from labs.tp01.model import AgentBehaviourClassifier
from labs.tp01.preprocessing import Standardizer, split_dataset, to_tensors

SEED = 42
BATCH_SIZE = 32
EPOCHS = 12
LR = 0.01


def make_loaders(
    seed: int = SEED,
    batch_size: int = BATCH_SIZE,
) -> tuple[DataLoader, DataLoader]:
    raw = generate_dataset(seed=SEED)
    train_df, val_df, _test_df = split_dataset(raw, seed=SEED)
    scaler = Standardizer().fit(train_df[FEATURE_COLUMNS])
    X_train, y_train = to_tensors(train_df, scaler)
    X_val, y_val = to_tensors(val_df, scaler)

    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        generator=generator,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )
    return train_loader, val_loader


def train_one_epoch(model, loader, criterion, optimizer) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0

    for xb, yb in loader:
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = criterion(logits, yb)
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Non-finite training loss detected")
        loss.backward()
        optimizer.step()

        batch_size = xb.shape[0]
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


def evaluate_loss(model, loader, criterion) -> float:
    model.eval()
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb)
            loss = criterion(logits, yb)
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Non-finite validation loss detected")

            batch_size = xb.shape[0]
            total_loss += loss.item() * batch_size
            total_samples += batch_size

    return total_loss / total_samples


def fresh_run(lr: float = LR, seed: int = SEED):
    torch.manual_seed(seed)
    network = AgentBehaviourClassifier()
    optimizer = torch.optim.Adam(network.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    train_loader, val_loader = make_loaders(seed=seed)
    return network, optimizer, criterion, train_loader, val_loader


def run_experiment(lr: float = LR, epochs: int = EPOCHS, seed: int = SEED):
    network, opt, crit, tr, va = fresh_run(lr=lr, seed=seed)
    initial = [p.detach().clone() for p in network.parameters()]
    ordered = DataLoader(tr.dataset, batch_size=BATCH_SIZE, shuffle=False)
    rows = [
        {
            "epoch": 0,
            "train_loss": evaluate_loss(network, ordered, crit),
            "val_loss": evaluate_loss(network, va, crit),
        }
    ]
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(network, tr, crit, opt)
        val_loss = evaluate_loss(network, va, crit)
        rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
            }
        )
    max_change = max(
        (p.detach() - q).abs().max().item()
        for p, q in zip(network.parameters(), initial)
    )
    return network, pd.DataFrame(rows), max_change
