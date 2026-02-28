import random
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from tqdm.auto import tqdm

from optimizers import build_optimizer


@dataclass
class RunResult:
    optimizer: str
    seed: int
    best_acc: float
    final_acc: float
    final_test_loss: float
    time_sec: float
    test_loss_trajectory: list[float]
    test_loss_steps: list[int]


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loaders(data_dir: str, batch_size: int, workers: int):
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)

    train_tfms = T.Compose(
        [
            T.RandomCrop(32, padding=4),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(mean, std),
        ]
    )
    test_tfms = T.Compose([T.ToTensor(), T.Normalize(mean, std)])

    train_ds = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=train_tfms
    )
    test_ds = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=test_tfms
    )
    test_ds = torch.utils.data.Subset(test_ds, range(min(1000, len(test_ds))))

    train_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
    )
    test_loader = torch.utils.data.DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
    )
    return train_loader, test_loader


def build_model():
    class SmallCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 64, 3, padding=1),
                nn.BatchNorm2d(64),
                nn.GELU(),
                nn.Conv2d(64, 64, 3, padding=1),
                nn.BatchNorm2d(64),
                nn.GELU(),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 128, 3, padding=1),
                nn.BatchNorm2d(128),
                nn.GELU(),
                nn.Conv2d(128, 128, 3, padding=1),
                nn.BatchNorm2d(128),
                nn.GELU(),
                nn.MaxPool2d(2),
                nn.Conv2d(128, 256, 3, padding=1),
                nn.BatchNorm2d(256),
                nn.GELU(),
                nn.AdaptiveAvgPool2d((1, 1)),
            )
            self.head = nn.Linear(256, 10)

        def forward(self, x):
            x = self.features(x)
            x = x.flatten(1)
            return self.head(x)

    return SmallCNN()


def evaluate(model, loader, device, criterion):
    model.eval()
    correct = 0
    total = 0
    total_loss = 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            loss = criterion(logits, y)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.numel()
            total_loss += loss.item() * y.size(0)
    acc = 100.0 * correct / max(total, 1)
    avg_loss = total_loss / max(total, 1)
    return acc, avg_loss


def train_one_run(
    optimizer_name: str,
    seed: int,
    data_dir: str,
    batch_size: int,
    epochs: int,
    workers: int,
    device: str,
    lr: float | None = None,
) -> RunResult:
    set_seed(seed)
    train_loader, test_loader = make_loaders(data_dir, batch_size, workers)
    model = build_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(optimizer_name, model, lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0
    test_loss_trajectory: list[float] = []
    test_loss_steps: list[int] = []
    global_step = 0
    start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_start = time.time()
        train_iter = tqdm(
            train_loader,
            desc=f"{optimizer_name} seed={seed} epoch={epoch:02d}/{epochs}",
            leave=False,
            dynamic_ncols=True,
        )
        latest_acc = 0.0
        latest_test_loss = 0.0
        for x, y in train_iter:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            global_step += 1

            acc, test_loss = evaluate(model, test_loader, device, criterion)
            test_loss_trajectory.append(test_loss)
            test_loss_steps.append(global_step)
            best_acc = max(best_acc, acc)
            latest_acc = acc
            latest_test_loss = test_loss
            train_iter.set_postfix(train_loss=f"{loss.item():.4f}")

        scheduler.step()
        epoch_time = time.time() - epoch_start
        print(
            f"[{optimizer_name:5s}] seed={seed} epoch={epoch:02d}/{epochs} "
            f"val_acc={latest_acc:.2f}% test_loss={latest_test_loss:.4f} best={best_acc:.2f}% "
            f"epoch_time={epoch_time:.1f}s"
        )

    elapsed = time.time() - start
    final_acc, final_test_loss = evaluate(model, test_loader, device, criterion)
    return RunResult(
        optimizer=optimizer_name,
        seed=seed,
        best_acc=best_acc,
        final_acc=final_acc,
        final_test_loss=final_test_loss,
        time_sec=elapsed,
        test_loss_trajectory=test_loss_trajectory,
        test_loss_steps=test_loss_steps,
    )


def summarize(results: list[RunResult]) -> dict:
    from collections import defaultdict

    grouped = defaultdict(list)
    for r in results:
        grouped[r.optimizer].append(r)

    summary = {}
    for opt, rows in grouped.items():
        summary[opt] = {
            "mean_best_acc": sum(r.best_acc for r in rows) / len(rows),
            "mean_final_acc": sum(r.final_acc for r in rows) / len(rows),
            "mean_time_sec": sum(r.time_sec for r in rows) / len(rows),
            "runs": [r.__dict__ for r in rows],
        }
    return summary


def pick_device(device_arg: str) -> str:
    if device_arg == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return device_arg


def parse_seeds(seeds_arg: str) -> list[int]:
    return [int(s.strip()) for s in seeds_arg.split(",") if s.strip()]
