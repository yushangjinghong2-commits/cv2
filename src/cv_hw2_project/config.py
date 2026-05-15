from dataclasses import dataclass
from pathlib import Path
import os
import random

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = Path(os.environ.get("CV_HW2_ROOT", PROJECT_ROOT.parent))
DATA_DIR = WORKSPACE_ROOT / "data"
PROJECT_DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = WORKSPACE_ROOT / "outputs"
PET_ROOT = DATA_DIR / "oxford_iiit_pet_fixed"
VISDRONE_ROOT = PROJECT_DATA_DIR / "visdrone"
ULTRALYTICS_CONFIG_DIR = PROJECT_ROOT / ".ultralytics"

os.environ.setdefault("YOLO_CONFIG_DIR", str(ULTRALYTICS_CONFIG_DIR))

for path in [
    PET_ROOT,
    VISDRONE_ROOT,
    PROJECT_DATA_DIR,
    OUTPUT_DIR / "task1",
    OUTPUT_DIR / "task2",
    OUTPUT_DIR / "task3",
    ULTRALYTICS_CONFIG_DIR,
]:
    path.mkdir(parents=True, exist_ok=True)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class TrainConfig:
    batch_size: int = 16
    learning_rate: float = 1e-3
    epochs: int = 20
    num_workers: int = 0
    image_size: int = 224
    weight_decay: float = 1e-4
    seg_batch_size: int = 4


cfg = TrainConfig()


def print_environment() -> None:
    print("workspace:", WORKSPACE_ROOT)
    print("project:", PROJECT_ROOT)
    print("data:", DATA_DIR)
    print("project_data:", PROJECT_DATA_DIR)
    print("outputs:", OUTPUT_DIR)
    print("device:", DEVICE)
    if torch.cuda.is_available():
        print("gpu:", torch.cuda.get_device_name(0))
    print("batch_size:", cfg.batch_size)
    print("seg_batch_size:", cfg.seg_batch_size)
    print("num_workers:", cfg.num_workers)
