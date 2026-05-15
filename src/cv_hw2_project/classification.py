from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import ResNet18_Weights, resnet18
from tqdm.auto import tqdm

from .config import DEVICE, OUTPUT_DIR, PET_ROOT, cfg


NUM_CLASSES = 37


def build_transforms():
    train_tfms = transforms.Compose([
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    eval_tfms = transforms.Compose([
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return train_tfms, eval_tfms


def build_loaders():
    train_tfms, eval_tfms = build_transforms()
    train_ds = datasets.OxfordIIITPet(
        root=PET_ROOT,
        split="trainval",
        target_types="category",
        transform=train_tfms,
        download=False,
    )
    test_ds = datasets.OxfordIIITPet(
        root=PET_ROOT,
        split="test",
        target_types="category",
        transform=eval_tfms,
        download=False,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, test_loader


def build_resnet18(pretrained: bool = False):
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model


def build_seresnet18(pretrained: bool = False):
    import timm

    return timm.create_model("seresnet18", pretrained=pretrained, num_classes=NUM_CLASSES)


def train_one_epoch(model, loader, optimizer, criterion, desc: str):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in tqdm(loader, desc=desc, leave=True, dynamic_ncols=True):
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += images.size(0)
    return {"loss": total_loss / total, "accuracy": correct / total}


@torch.no_grad()
def evaluate(model, loader, criterion, desc: str):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in tqdm(loader, desc=desc, leave=True, dynamic_ncols=True):
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)
        total_loss += loss.item() * images.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += images.size(0)
    return {"loss": total_loss / total, "accuracy": correct / total}


def run_experiment(name: str, model: nn.Module, train_loader, test_loader, epochs: int, force: bool = False):
    save_path = OUTPUT_DIR / "task1" / f"{name}.pt"
    history_path = OUTPUT_DIR / "task1" / f"{name}_history.csv"
    if not force and save_path.exists() and history_path.exists():
        history = pd.read_csv(history_path).to_dict("records")
        print(f"{name}: loaded existing results; pass --force to train again")
        return history, save_path, history_path

    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    history = []
    best_acc = 0.0

    for epoch in range(1, epochs + 1):
        print(f"{name}: epoch {epoch}/{epochs}")
        train_metrics = train_one_epoch(model, train_loader, optimizer, criterion, desc=f"{name} train {epoch}/{epochs}")
        test_metrics = evaluate(model, test_loader, criterion, desc=f"{name} test {epoch}/{epochs}")
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_acc": train_metrics["accuracy"],
            "test_loss": test_metrics["loss"],
            "test_acc": test_metrics["accuracy"],
        }
        history.append(row)
        if row["test_acc"] > best_acc:
            best_acc = row["test_acc"]
            torch.save(model.state_dict(), save_path)
        pd.DataFrame(history).to_csv(history_path, index=False)
        print(name, row)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return history, save_path, history_path


def run_classification(models: list[str] | None = None, epochs: int = cfg.epochs, force: bool = False):
    selected = set(models or ["c1", "c2", "c3"])
    train_loader, test_loader = build_loaders()
    results = []

    specs = {
        "c1": ("c1_resnet18_scratch", "C1", "ResNet-18", "random", lambda: build_resnet18(False)),
        "c2": ("c2_resnet18_imagenet", "C2", "ResNet-18", "ImageNet", lambda: build_resnet18(True)),
        "c3": ("c3_seresnet18_attention", "C3", "SE-ResNet-18", "random", lambda: build_seresnet18(False)),
    }
    for key, (name, experiment, model_name, init, factory) in specs.items():
        if key not in selected:
            continue
        history, ckpt, csv_path = run_experiment(name, factory(), train_loader, test_loader, epochs, force=force)
        results.append({
            "experiment": experiment,
            "model": model_name,
            "init": init,
            "best_acc": max(row["test_acc"] for row in history),
            "checkpoint": str(ckpt),
            "history": str(csv_path),
        })

    summary_path = OUTPUT_DIR / "task1" / "classification_summary.csv"
    df = pd.DataFrame(results)
    if not df.empty:
        df.to_csv(summary_path, index=False)
    return df
