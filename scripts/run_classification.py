import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cv_hw2_project.classification import run_classification
from cv_hw2_project.config import cfg, print_environment


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=["c1", "c2", "c3"], default=["c1", "c2", "c3"])
    parser.add_argument("--epochs", type=int, default=cfg.epochs)
    parser.add_argument("--batch-size", type=int, default=cfg.batch_size)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg.batch_size = args.batch_size
    print_environment()
    df = run_classification(models=args.models, epochs=args.epochs, force=args.force)
    print(df)


if __name__ == "__main__":
    main()

