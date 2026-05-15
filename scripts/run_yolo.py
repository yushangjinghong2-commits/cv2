import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cv_hw2_project.config import print_environment
from cv_hw2_project.config import OUTPUT_DIR
from cv_hw2_project.yolo_task import (
    save_tracking_analysis,
    train_yolov8,
    validate_yolov8,
    run_tracking,
    write_visdrone_yaml,
)


def parse_args():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("write-yaml")

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--model", default="yolov8n.pt")
    train_parser.add_argument("--epochs", type=int, default=100)
    train_parser.add_argument("--imgsz", type=int, default=640)
    train_parser.add_argument("--batch", type=int, default=4)
    train_parser.add_argument("--device", default=None)
    train_parser.add_argument("--workers", type=int, default=0)

    val_parser = subparsers.add_parser("val")
    val_parser.add_argument("--weights", required=True)

    track_parser = subparsers.add_parser("track")
    track_parser.add_argument("--weights", required=True)
    track_parser.add_argument("--source", required=True)
    track_parser.add_argument("--tracker", default="bytetrack.yaml")
    track_parser.add_argument("--line-axis", choices=["x", "y"], default="x")
    track_parser.add_argument("--line-value", type=float, default=0.5)
    return parser.parse_args()


def main():
    args = parse_args()
    print_environment()
    if args.command == "write-yaml":
        print(write_visdrone_yaml())
    elif args.command == "train":
        train_yolov8(
            args.model,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
        )
    elif args.command == "val":
        validate_yolov8(args.weights)
    elif args.command == "track":
        results = run_tracking(args.weights, args.source, tracker=args.tracker)
        output_dir = OUTPUT_DIR / "task2" / f"analysis_{Path(args.source).stem}"
        save_tracking_analysis(results, output_dir, line_axis=args.line_axis, line_value=args.line_value)


if __name__ == "__main__":
    main()
