import argparse
import shutil
import sys
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

from PIL import Image
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cv_hw2_project.config import VISDRONE_ROOT


ASSETS_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0"
ARCHIVES = {
    "train": "VisDrone2019-DET-train.zip",
    "val": "VisDrone2019-DET-val.zip",
    "test": "VisDrone2019-DET-test-dev.zip",
}


class DownloadProgress:
    def __init__(self, path: Path):
        self.path = path
        self.bar = None

    def __call__(self, block_num, block_size, total_size):
        if self.bar is None:
            self.bar = tqdm(total=total_size, unit="B", unit_scale=True, desc=self.path.name)
        downloaded = block_num * block_size
        self.bar.update(min(downloaded, total_size) - self.bar.n)
        if downloaded >= total_size:
            self.bar.close()


def download_archive(name: str, archive_dir: Path, force: bool = False) -> Path:
    archive_dir.mkdir(parents=True, exist_ok=True)
    filename = ARCHIVES[name]
    archive_path = archive_dir / filename
    if archive_path.exists() and not force:
        print(f"exists: {archive_path}")
        return archive_path
    url = f"{ASSETS_URL}/{filename}"
    print(f"download: {url}")
    urlretrieve(url, archive_path, DownloadProgress(archive_path))
    return archive_path


def extract_archive(archive_path: Path, raw_dir: Path, force: bool = False) -> Path:
    folder_name = archive_path.stem
    out_dir = raw_dir / folder_name
    if out_dir.exists() and not force:
        print(f"exists: {out_dir}")
        return out_dir
    if out_dir.exists():
        shutil.rmtree(out_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"extract: {archive_path}")
    with zipfile.ZipFile(archive_path) as zf:
        zf.extractall(raw_dir)
    return out_dir


def convert_visdrone_to_yolo(source_dir: Path, split: str, yolo_dir: Path):
    image_source = source_dir / "images"
    ann_source = source_dir / "annotations"
    image_target = yolo_dir / "images" / split
    label_target = yolo_dir / "labels" / split
    image_target.mkdir(parents=True, exist_ok=True)
    label_target.mkdir(parents=True, exist_ok=True)

    for image_path in tqdm(list(image_source.glob("*.jpg")), desc=f"convert {split}"):
        target_image = image_target / image_path.name
        if not target_image.exists():
            shutil.copy2(image_path, target_image)

        with Image.open(image_path) as im:
            width, height = im.size
        dw, dh = 1.0 / width, 1.0 / height

        ann_path = ann_source / f"{image_path.stem}.txt"
        lines = []
        if ann_path.exists():
            for row in ann_path.read_text(encoding="utf-8").strip().splitlines():
                fields = row.split(",")
                if len(fields) < 8:
                    continue
                x, y, w, h = map(float, fields[:4])
                score = int(float(fields[4]))
                category = int(float(fields[5]))
                if score == 0 or category <= 0:
                    continue
                cls = category - 1
                x_center = (x + w / 2) * dw
                y_center = (y + h / 2) * dh
                w_norm = w * dw
                h_norm = h * dh
                lines.append(f"{cls} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}\n")
        (label_target / f"{image_path.stem}.txt").write_text("".join(lines), encoding="utf-8")


def write_yaml(yolo_dir: Path):
    names = [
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
    text = "\n".join([
        f"path: {yolo_dir.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
        *[f"  {i}: {name}" for i, name in enumerate(names)],
        "",
    ])
    path = yolo_dir / "visdrone.yaml"
    path.write_text(text, encoding="utf-8")
    print(f"yaml: {path}")
    return path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", choices=["train", "val", "test"], default=["train", "val", "test"])
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--force-extract", action="store_true")
    parser.add_argument("--keep-raw", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    archive_dir = VISDRONE_ROOT / "archives"
    raw_dir = VISDRONE_ROOT / "raw"
    yolo_dir = VISDRONE_ROOT / "yolo"

    print("target:", VISDRONE_ROOT.resolve())
    for split in args.splits:
        archive_path = download_archive(split, archive_dir, force=args.force_download)
        source_dir = extract_archive(archive_path, raw_dir, force=args.force_extract)
        convert_visdrone_to_yolo(source_dir, split, yolo_dir)
    write_yaml(yolo_dir)

    if not args.keep_raw and raw_dir.exists():
        shutil.rmtree(raw_dir)
        print(f"removed raw: {raw_dir}")


if __name__ == "__main__":
    main()
