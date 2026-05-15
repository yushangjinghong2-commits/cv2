import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cv_hw2_project.classification import build_loaders, build_resnet18, run_experiment
from cv_hw2_project.config import OUTPUT_DIR, cfg, print_environment


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=["grid", "around20"], default="grid")
    parser.add_argument("--models", nargs="+", choices=["c1", "c2"], default=["c1", "c2"])
    parser.add_argument("--lrs", nargs="+", type=float, default=[1e-4, 3e-4, 1e-3])
    parser.add_argument("--epochs", nargs="+", type=int, default=[10, 20])
    parser.add_argument("--weight-decays", nargs="+", type=float, default=[cfg.weight_decay])
    parser.add_argument("--batch-size", type=int, default=cfg.batch_size)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def around20_plan():
    return [
        {"model": "c1", "lr": 1e-4, "epochs": 10, "batch_size": 16, "weight_decay": 1e-4},
        {"model": "c1", "lr": 3e-4, "epochs": 10, "batch_size": 16, "weight_decay": 1e-4},
        {"model": "c1", "lr": 1e-3, "epochs": 10, "batch_size": 16, "weight_decay": 1e-4},
        {"model": "c1", "lr": 3e-3, "epochs": 10, "batch_size": 16, "weight_decay": 1e-4},
        {"model": "c1", "lr": 3e-4, "epochs": 20, "batch_size": 16, "weight_decay": 1e-4},
        {"model": "c1", "lr": 1e-3, "epochs": 20, "batch_size": 16, "weight_decay": 1e-4},
        {"model": "c1", "lr": 1e-3, "epochs": 20, "batch_size": 8, "weight_decay": 1e-4},
        {"model": "c1", "lr": 1e-3, "epochs": 20, "batch_size": 32, "weight_decay": 1e-4},
        {"model": "c1", "lr": 1e-3, "epochs": 20, "batch_size": 16, "weight_decay": 1e-5},
        {"model": "c1", "lr": 1e-3, "epochs": 20, "batch_size": 16, "weight_decay": 5e-4},
        {"model": "c2", "lr": 1e-5, "epochs": 10, "batch_size": 16, "weight_decay": 1e-4},
        {"model": "c2", "lr": 3e-5, "epochs": 10, "batch_size": 16, "weight_decay": 1e-4},
        {"model": "c2", "lr": 1e-4, "epochs": 10, "batch_size": 16, "weight_decay": 1e-4},
        {"model": "c2", "lr": 3e-4, "epochs": 10, "batch_size": 16, "weight_decay": 1e-4},
        {"model": "c2", "lr": 1e-3, "epochs": 10, "batch_size": 16, "weight_decay": 1e-4},
        {"model": "c2", "lr": 1e-4, "epochs": 20, "batch_size": 16, "weight_decay": 1e-4},
        {"model": "c2", "lr": 3e-4, "epochs": 20, "batch_size": 16, "weight_decay": 1e-4},
        {"model": "c2", "lr": 3e-4, "epochs": 20, "batch_size": 8, "weight_decay": 1e-4},
        {"model": "c2", "lr": 3e-4, "epochs": 20, "batch_size": 32, "weight_decay": 1e-4},
        {"model": "c2", "lr": 3e-4, "epochs": 20, "batch_size": 16, "weight_decay": 1e-5},
        {"model": "c2", "lr": 3e-4, "epochs": 20, "batch_size": 16, "weight_decay": 5e-4},
    ]


def grid_plan(args):
    return [
        {"model": model, "lr": lr, "epochs": epochs, "batch_size": args.batch_size, "weight_decay": wd}
        for model in args.models
        for lr in args.lrs
        for epochs in args.epochs
        for wd in args.weight_decays
    ]


def main():
    args = parse_args()
    plan = around20_plan() if args.preset == "around20" else grid_plan(args)
    plan = [row for row in plan if row["model"] in set(args.models)]
    print_environment()
    rows = []
    specs = {
        "c1": ("ResNet-18", "random", lambda: build_resnet18(False)),
        "c2": ("ResNet-18", "ImageNet", lambda: build_resnet18(True)),
    }

    loaders_by_batch = {}
    for item in plan:
        model_key = item["model"]
        model_name, init, factory = specs[model_key]
        cfg.learning_rate = item["lr"]
        cfg.weight_decay = item["weight_decay"]
        cfg.batch_size = item["batch_size"]
        if cfg.batch_size not in loaders_by_batch:
            loaders_by_batch[cfg.batch_size] = build_loaders()
        train_loader, test_loader = loaders_by_batch[cfg.batch_size]

        run_name = (
            f"{model_key}_lr{item['lr']:g}_ep{item['epochs']}_"
            f"bs{item['batch_size']}_wd{item['weight_decay']:g}"
        ).replace(".", "p")
        history, ckpt, history_path = run_experiment(
            run_name,
            factory(),
            train_loader,
            test_loader,
            epochs=item["epochs"],
            force=args.force,
        )
        best_row = max(history, key=lambda row: row["test_acc"])
        rows.append({
            "experiment": model_key.upper(),
            "model": model_name,
            "init": init,
            "learning_rate": item["lr"],
            "epochs": item["epochs"],
            "batch_size": item["batch_size"],
            "weight_decay": item["weight_decay"],
            "best_epoch": int(best_row["epoch"]),
            "best_test_acc": best_row["test_acc"],
            "final_test_acc": history[-1]["test_acc"],
            "checkpoint": str(ckpt),
            "history": str(history_path),
        })

    df = pd.DataFrame(rows).sort_values(["experiment", "best_test_acc"], ascending=[True, False])
    out_path = OUTPUT_DIR / "task1" / "hparam_summary.csv"
    df.to_csv(out_path, index=False)
    print(df.to_string(index=False))
    print("saved:", out_path)


if __name__ == "__main__":
    main()
