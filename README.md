# CV HW2 Project

This directory contains script-based experiment code for the CV HW2 tasks. It avoids Jupyter runtime state and writes results to the shared `../outputs` directory.

## Environment

Run commands from the repository root:

```powershell
python -m pip install -r requirements.txt
```

The code uses `../data/oxford_iiit_pet_fixed` for Oxford-IIIT Pet and `cv_hw2_project/data/visdrone/yolo/visdrone.yaml` for VisDrone.

## Task 1: Classification

Run all classification experiments:

```powershell
python .\cv_hw2_project\scripts\run_classification.py
```

Run only the SE-ResNet experiment:

```powershell
python .\cv_hw2_project\scripts\run_classification.py --models c3
```

Existing complete results are reused unless `--force` is passed.

Hyperparameter sweep for C1/C2:

```powershell
python .\cv_hw2_project\scripts\sweep_classification_hparams.py --models c1 c2 --lrs 0.0001 0.0003 0.001 --epochs 10 20
```

Run the preset with about 20 experiments:

```powershell
.\cv_hw2_project\scripts\run_hparam_around20.ps1
```

The sweep writes `outputs/task1/hparam_summary.csv`.

## Task 2: YOLOv8 Detection and Tracking

Download and convert VisDrone DET into YOLO format:

```powershell
python .\cv_hw2_project\scripts\download_visdrone_det.py
```

Create the VisDrone YAML after preparing YOLO-format data manually:

```powershell
python .\cv_hw2_project\scripts\run_yolo.py write-yaml
```

Train YOLOv8. For an 8 GB GPU, start with the low-memory command:

```powershell
python .\cv_hw2_project\scripts\run_yolo.py train --model yolov8n.pt --epochs 100 --imgsz 512 --batch 4 --device 0 --workers 0
```

If CUDA still runs out of memory, reduce both image size and batch:

```powershell
python .\cv_hw2_project\scripts\run_yolo.py train --model yolov8n.pt --epochs 100 --imgsz 416 --batch 2 --device 0 --workers 0
```

Validate or track:

```powershell
python .\cv_hw2_project\scripts\run_yolo.py val --weights outputs\task2\det_yolov8n_img512_bs4\weights\best.pt
python .\cv_hw2_project\scripts\run_yolo.py track --weights outputs\task2\det_yolov8n_img512_bs4\weights\best.pt --source path\to\video.mp4
```

## Task 3: Segmentation

Run all segmentation loss experiments:

```powershell
python .\cv_hw2_project\scripts\run_segmentation.py
```

Run one loss:

```powershell
python .\cv_hw2_project\scripts\run_segmentation.py --losses ce
```

Outputs are saved under `outputs/task1`, `outputs/task2`, and `outputs/task3`.
