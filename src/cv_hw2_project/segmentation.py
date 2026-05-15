import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode
from tqdm.auto import tqdm

from .config import DEVICE, OUTPUT_DIR, PET_ROOT, cfg


SEG_SIZE = 256
SEG_CLASSES = 3


image_tfms = transforms.Compose([
    transforms.Resize((SEG_SIZE, SEG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

mask_tfms = transforms.Compose([
    transforms.Resize((SEG_SIZE, SEG_SIZE), interpolation=InterpolationMode.NEAREST),
    transforms.PILToTensor(),
])


def normalize_pet_mask(mask_tensor):
    return mask_tensor.squeeze(0).long() - 1


class PetSegmentationDataset(torch.utils.data.Dataset):
    def __init__(self, split: str):
        self.ds = datasets.OxfordIIITPet(
            root=PET_ROOT,
            split=split,
            target_types="segmentation",
            transform=image_tfms,
            target_transform=mask_tfms,
            download=False,
        )

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        image, mask = self.ds[idx]
        return image, normalize_pet_mask(mask)


def build_loaders():
    train_ds = PetSegmentationDataset("trainval")
    test_ds = PetSegmentationDataset("test")
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.seg_batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.seg_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, test_loader


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=SEG_CLASSES, features=(64, 128, 256, 512)):
        super().__init__()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        channels = in_channels
        for feature in features:
            self.downs.append(DoubleConv(channels, feature))
            channels = feature

        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        for feature in reversed(features):
            self.ups.append(nn.ConvTranspose2d(feature * 2, feature, kernel_size=2, stride=2))
            self.ups.append(DoubleConv(feature * 2, feature))

        self.final_conv = nn.Conv2d(features[0], num_classes, kernel_size=1)

    def forward(self, x):
        skips = []
        for down in self.downs:
            x = down(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skips = skips[::-1]

        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x)
            skip = skips[idx // 2]
            if x.shape != skip.shape:
                x = torch.nn.functional.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat((skip, x), dim=1)
            x = self.ups[idx + 1](x)
        return self.final_conv(x)


def dice_loss(logits, targets, eps=1e-6):
    probs = torch.softmax(logits, dim=1)
    one_hot = torch.nn.functional.one_hot(targets, num_classes=SEG_CLASSES)
    one_hot = one_hot.permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    intersection = torch.sum(probs * one_hot, dims)
    cardinality = torch.sum(probs + one_hot, dims)
    dice = (2.0 * intersection + eps) / (cardinality + eps)
    return 1.0 - dice.mean()


def build_loss(name: str):
    ce = nn.CrossEntropyLoss()
    if name == "ce":
        return ce
    if name == "dice":
        return dice_loss
    if name == "ce_dice":
        return lambda logits, targets: ce(logits, targets) + dice_loss(logits, targets)
    raise ValueError(f"unsupported loss: {name}")


@torch.no_grad()
def mean_iou(logits, targets, num_classes=SEG_CLASSES):
    preds = logits.argmax(dim=1)
    ious = []
    for cls in range(num_classes):
        pred_mask = preds == cls
        target_mask = targets == cls
        intersection = torch.logical_and(pred_mask, target_mask).sum().item()
        union = torch.logical_or(pred_mask, target_mask).sum().item()
        if union > 0:
            ious.append(intersection / union)
    return sum(ious) / len(ious) if ious else 0.0


def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, total_miou, total = 0.0, 0.0, 0
    for images, masks in tqdm(loader, leave=False):
        images = images.to(DEVICE, non_blocking=True)
        masks = masks.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_miou += mean_iou(logits, masks) * batch_size
        total += batch_size
    return {"loss": total_loss / total, "miou": total_miou / total}


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, total_miou, total = 0.0, 0.0, 0
    for images, masks in tqdm(loader, leave=False):
        images = images.to(DEVICE, non_blocking=True)
        masks = masks.to(DEVICE, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, masks)

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_miou += mean_iou(logits, masks) * batch_size
        total += batch_size
    return {"loss": total_loss / total, "miou": total_miou / total}


def run_experiment(loss_name: str, train_loader, test_loader, epochs: int, force: bool = False):
    save_path = OUTPUT_DIR / "task3" / f"unet_{loss_name}.pt"
    history_path = OUTPUT_DIR / "task3" / f"unet_{loss_name}_history.csv"
    if not force and save_path.exists() and history_path.exists():
        history = pd.read_csv(history_path).to_dict("records")
        print(f"{loss_name}: loaded existing results")
        return history, save_path, history_path

    model = UNet().to(DEVICE)
    criterion = build_loss(loss_name)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    history = []
    best_miou = 0.0

    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, optimizer, criterion)
        test_metrics = evaluate(model, test_loader, criterion)
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_miou": train_metrics["miou"],
            "test_loss": test_metrics["loss"],
            "test_miou": test_metrics["miou"],
        }
        history.append(row)
        if row["test_miou"] > best_miou:
            best_miou = row["test_miou"]
            torch.save(model.state_dict(), save_path)
        pd.DataFrame(history).to_csv(history_path, index=False)
        print(loss_name, row)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return history, save_path, history_path


def run_segmentation(losses: list[str] | None = None, epochs: int = cfg.epochs, force: bool = False):
    selected = losses or ["ce", "dice", "ce_dice"]
    labels = {"ce": "CrossEntropy", "dice": "Dice", "ce_dice": "CE + Dice"}
    train_loader, test_loader = build_loaders()
    results = []
    for loss_name in selected:
        history, ckpt, csv_path = run_experiment(loss_name, train_loader, test_loader, epochs, force=force)
        results.append({
            "loss": labels[loss_name],
            "best_miou": max(row["test_miou"] for row in history),
            "checkpoint": str(ckpt),
            "history": str(csv_path),
        })

    summary_path = OUTPUT_DIR / "task3" / "segmentation_summary.csv"
    df = pd.DataFrame(results)
    if not df.empty:
        df.to_csv(summary_path, index=False)
    return df

