from pathlib import Path

import pandas as pd

from .config import OUTPUT_DIR, VISDRONE_ROOT


YOLO_DATASET_DIR = VISDRONE_ROOT / "yolo"
YOLO_YAML = YOLO_DATASET_DIR / "visdrone.yaml"

VISDRONE_CLASSES = [
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
]


def write_visdrone_yaml(output_root: Path = YOLO_DATASET_DIR):
    output_root.mkdir(parents=True, exist_ok=True)
    yaml_text = "\n".join([
        f"path: {output_root.as_posix()}",
        "train: images/train",
        "val: images/val",
        "names:",
        *[f"  {idx}: {name}" for idx, name in enumerate(VISDRONE_CLASSES)],
        "",
    ])
    yaml_path = output_root / "visdrone.yaml"
    yaml_path.write_text(yaml_text, encoding="utf-8")
    return yaml_path


def require_yolo():
    from ultralytics import YOLO

    if not YOLO_YAML.exists():
        raise FileNotFoundError(f"missing VisDrone YOLO yaml: {YOLO_YAML}")
    return YOLO


def train_yolov8(
    model_size: str = "yolov8n.pt",
    epochs: int = 100,
    imgsz: int = 640,
    batch: int = 4,
    device: str | int | None = None,
    workers: int = 0,
):
    YOLO = require_yolo()
    model = YOLO(model_size)
    kwargs = {
        "data": str(YOLO_YAML),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "workers": workers,
        "project": str(OUTPUT_DIR / "task2"),
        "name": f"det_{Path(model_size).stem}_img{imgsz}_bs{batch}",
    }
    if device is not None:
        kwargs["device"] = device
    return model.train(
        **kwargs,
    )


def validate_yolov8(weights_path: str):
    YOLO = require_yolo()
    model = YOLO(weights_path)
    metrics = model.val(data=str(YOLO_YAML), project=str(OUTPUT_DIR / "task2"), name="val")
    print("mAP50:", metrics.box.map50)
    print("mAP50-95:", metrics.box.map)
    return metrics


def run_tracking(weights_path: str, source: str, tracker: str = "bytetrack.yaml"):
    YOLO = require_yolo()
    model = YOLO(weights_path)
    results = model.track(
        source=source,
        tracker=tracker,
        persist=True,
        save=True,
        project=str(OUTPUT_DIR / "task2"),
        name=f"track_{Path(source).stem}",
    )
    return results


def box_center_xyxy(box):
    x1, y1, x2, y2 = box
    return float((x1 + x2) / 2), float((y1 + y2) / 2)


def collect_tracking_stats(track_results):
    rows = []
    for frame_idx, result in enumerate(track_results):
        boxes = result.boxes
        if boxes is None or boxes.id is None:
            rows.append({"frame": frame_idx, "num_boxes": 0, "num_track_ids": 0, "track_ids": []})
            continue
        ids = boxes.id.detach().cpu().numpy().astype(int).tolist()
        classes = boxes.cls.detach().cpu().numpy().astype(int).tolist()
        xyxy = boxes.xyxy.detach().cpu().numpy().tolist()
        centers = [box_center_xyxy(box) for box in xyxy]
        rows.append({
            "frame": frame_idx,
            "num_boxes": len(ids),
            "num_track_ids": len(set(ids)),
            "track_ids": ids,
            "classes": classes,
            "centers": centers,
        })
    return pd.DataFrame(rows)


def count_line_crossings(track_results, line_axis: str = "x", line_value: float = 0.5, normalized: bool = True):
    previous_side = {}
    counted_ids = set()
    crossing_rows = []

    for frame_idx, result in enumerate(track_results):
        boxes = result.boxes
        if boxes is None or boxes.id is None:
            continue

        ids = boxes.id.detach().cpu().numpy().astype(int).tolist()
        xyxy = boxes.xyxy.detach().cpu().numpy().tolist()
        height, width = result.orig_shape

        for track_id, box in zip(ids, xyxy):
            cx, cy = box_center_xyxy(box)
            coord = cx if line_axis == "x" else cy
            threshold = line_value * (width if line_axis == "x" else height) if normalized else line_value
            side = coord >= threshold

            if track_id in previous_side and previous_side[track_id] != side and track_id not in counted_ids:
                counted_ids.add(track_id)
                crossing_rows.append({
                    "track_id": track_id,
                    "frame": frame_idx,
                    "line_axis": line_axis,
                    "line_value": line_value,
                    "center_x": cx,
                    "center_y": cy,
                })
            previous_side[track_id] = side

    return pd.DataFrame(crossing_rows)


def save_tracking_analysis(track_results, output_dir: Path, line_axis: str = "x", line_value: float = 0.5):
    output_dir.mkdir(parents=True, exist_ok=True)
    stats = collect_tracking_stats(track_results)
    crossings = count_line_crossings(track_results, line_axis=line_axis, line_value=line_value)
    stats_path = output_dir / "tracking_stats.csv"
    crossings_path = output_dir / "line_crossings.csv"
    stats.to_csv(stats_path, index=False)
    crossings.to_csv(crossings_path, index=False)
    print("tracking_stats:", stats_path)
    print("line_crossings:", crossings_path)
    print("crossing_count:", len(crossings))
    return stats, crossings
