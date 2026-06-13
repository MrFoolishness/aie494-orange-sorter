# AI-Powered Smart Vegetable/Fruit Sorting Machine Prototype

AIE494 graduation project code for detecting `good_orange` and `spoiled_orange` on a conveyor-belt prototype. The trained YOLO model classifies the orange in the camera frame; spoiled oranges are scheduled for side rejection by a servo arm, while good oranges continue forward on the belt.

Student ID: `222101206`

## Repository Contents

```text
configs/                  Roboflow source configuration
dataset/                  YOLO data.yaml, attribution, and empty dataset folders
docs/demo_video.mp4       Recorded prototype demo video
models/best.pt            Final trained YOLO weights
results/training/         Training args, metrics CSV, plots, and prediction examples
scripts/                  Dataset, training, prediction, export, and camera capture scripts
src/                      Real-time conveyor sorting examples
```

The raw dataset images, Roboflow downloads, virtual environment, cache files, and full Ultralytics `runs/` folder are intentionally excluded from GitHub.

## Prototype Logic

- Camera captures the orange from above the conveyor inspection area.
- YOLO predicts `good_orange` or `spoiled_orange`.
- `good_orange`: no reject command is scheduled.
- `spoiled_orange`: reject command is delayed until the orange reaches the side servo arm.
- Servo signal uses Raspberry Pi `GPIO18` / physical pin `12`.
- Servo power wiring used in the prototype:
  - phone charger `+5V` to servo red wire
  - phone charger `GND` to servo brown wire
  - phone charger `GND` to Raspberry Pi `GND` / physical pin `6`
  - servo signal to `GPIO18` / physical pin `12`

## Classes

| Class ID | Class name |
|---:|---|
| 0 | `good_orange` |
| 1 | `spoiled_orange` |

## Dataset

The merged dataset was prepared from public Roboflow Universe exports listed in `configs/roboflow_sources.yaml` and `dataset/ATTRIBUTION.md`.

Final local split used during training:

| Split | Images |
|---|---:|
| Train | 8,396 |
| Validation | 1,542 |
| Test | 790 |

Dataset images and labels are not committed to this repository. Rebuild the local dataset with the Roboflow scripts.

## Final Training Run

Training configuration saved in `results/training/args.yaml`:

| Item | Value |
|---|---|
| Model | `yolo11s.pt` |
| Epoch setting | `100` |
| Early stopping | stopped at epoch `76`, best epoch `56` |
| Image size | `640` |
| Batch | `8` |
| Device | CUDA device `0` |
| Workers | `2` |
| AMP | enabled |

Final validation result from `best.pt`:

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| all | 0.922 | 0.885 | 0.950 | 0.867 |
| `good_orange` | 0.875 | 0.830 | 0.925 | 0.795 |
| `spoiled_orange` | 0.970 | 0.940 | 0.974 | 0.938 |

Measured validation inference speed: `3.2 ms` per image.

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On Raspberry Pi, install the optional GPIO dependency:

```bash
pip install -r requirements-pi.txt
```

## Rebuild Dataset From Roboflow

Set your Roboflow API key:

```powershell
$env:ROBOFLOW_API_KEY="YOUR_KEY_HERE"
```

Download and merge:

```powershell
python scripts/download_roboflow.py
python scripts/merge_roboflow.py --reset
python scripts/check_dataset.py
```

## Train

```powershell
python scripts/train.py --model yolo11s.pt --epochs 100 --imgsz 640 --batch 8 --device 0 --workers 2
```

The trained model is saved by Ultralytics under:

```text
runs/orange_sorter/train/weights/best.pt
```

## Predict On Images Or Video

```powershell
python scripts/predict.py --weights models/best.pt --source dataset/images/test --conf 0.35
```

Use a video file:

```powershell
python scripts/predict.py --weights models/best.pt --source docs/demo_video.mp4 --conf 0.35
```

## Run Camera Test

Dry-run camera test without GPIO:

```powershell
python src/realtime_sorter_example.py --weights models/best.pt --camera 0 --conf 0.35 --delay 0.8
```

Raspberry Pi GPIO18 servo version:

```bash
python src/realtime_sorter_gpio18.py --weights models/best.pt --camera 0 --conf 0.35 --delay 0.8
```

GPIO dry run:

```bash
python src/realtime_sorter_gpio18.py --weights models/best.pt --camera 0 --dry-run
```

## Export Model

```powershell
python scripts/export_model.py --weights models/best.pt --format onnx --imgsz 640
```

## Demo Video

`docs/demo_video.mp4` shows the physical prototype running with orange samples. The good orange continues forward on the conveyor. The spoiled orange reaches the reject point and is moved sideways by the servo arm.
