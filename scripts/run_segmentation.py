import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cv_hw2_project.config import cfg, print_environment
from cv_hw2_project.segmentation import run_segmentation


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--losses", nargs="+", choices=["ce", "dice", "ce_dice"], default=["ce", "dice", "ce_dice"])
    parser.add_argument("--epochs", type=int, default=cfg.epochs)
    parser.add_argument("--batch-size", type=int, default=cfg.seg_batch_size)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg.seg_batch_size = args.batch_size
    print_environment()
    df = run_segmentation(losses=args.losses, epochs=args.epochs, force=args.force)
    print(df)


if __name__ == "__main__":
    main()

