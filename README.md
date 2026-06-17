# UAVD-CBRA Local Reproduction

This repository contains local reproduction material for the paper
*Investigation of UAV Detection in Images with Complex Backgrounds and Rainy
Artifacts* using four pretrained detectors:

- YOLOv5m
- YOLOv8m
- Faster R-CNN
- RetinaNet

The original detector notebooks are in `UAVD-CBRA/`. The top-level Python
scripts are the local, non-Colab replication path.

## What You Need

- Miniconda or Anaconda
- NVIDIA GPU recommended
- Local dataset under `Complex_Background_Dataset(CBD)/`
- Pretrained weights under `Weights/`
- Local YOLOv5 checkout under `yolov5/`

The expected weights are:

```text
Weights/
|-- Faster_model_final.pth
|-- Retina_model_final.pth
|-- Yolov5_best.pt
`-- Yolov8_best.pt
```

The class order must stay:

```text
0 = UAV
1 = Bird
```

## Download Dataset and Weights

The dataset and pretrained weights are distributed as Google Drive files. Replace
the placeholder URLs below with the final shared links before publishing a
replication package.

### Option A: Download in a Browser

Download the CBD archive from Google Drive:

```text
<CBD_DATASET_GOOGLE_DRIVE_URL>
```

Place it at the project root as:

```text
Complex_Background_Dataset(CBD).zip
```

Then extract it:

```bash
unzip 'Complex_Background_Dataset(CBD).zip' -d .
```

Download the four pretrained weight files from Google Drive:

```text
YOLOv5:     <YOLOV5_WEIGHTS_GOOGLE_DRIVE_URL>
YOLOv8:     <YOLOV8_WEIGHTS_GOOGLE_DRIVE_URL>
Faster R-CNN: <FASTER_RCNN_WEIGHTS_GOOGLE_DRIVE_URL>
RetinaNet:  <RETINANET_WEIGHTS_GOOGLE_DRIVE_URL>
```

Place them under `Weights/` with these exact filenames:

```text
Weights/Yolov5_best.pt
Weights/Yolov8_best.pt
Weights/Faster_model_final.pth
Weights/Retina_model_final.pth
```

### Option B: Download with `gdown`

Install `gdown` in the active environment:

```bash
python -m pip install gdown
```

Download and extract the dataset:

```bash
gdown --fuzzy '<CBD_DATASET_GOOGLE_DRIVE_URL>' -O 'Complex_Background_Dataset(CBD).zip'
unzip 'Complex_Background_Dataset(CBD).zip' -d .
```

Download the weights:

```bash
mkdir -p Weights
gdown --fuzzy '<YOLOV5_WEIGHTS_GOOGLE_DRIVE_URL>' -O Weights/Yolov5_best.pt
gdown --fuzzy '<YOLOV8_WEIGHTS_GOOGLE_DRIVE_URL>' -O Weights/Yolov8_best.pt
gdown --fuzzy '<FASTER_RCNN_WEIGHTS_GOOGLE_DRIVE_URL>' -O Weights/Faster_model_final.pth
gdown --fuzzy '<RETINANET_WEIGHTS_GOOGLE_DRIVE_URL>' -O Weights/Retina_model_final.pth
```

After extraction, confirm that the dataset matches the layout below. If the
archive extracts into a nested directory, move or rename it so the final folder
is exactly `Complex_Background_Dataset(CBD)/`.

## Dataset Layout

The scripts expect this layout:

```text
Complex_Background_Dataset(CBD)/
|-- images/
|   |-- train/
|   |-- val/
|   |-- test_clean/
|   |-- test_drizzle/
|   |-- test_heavy/
|   `-- test_torrential/
`-- labels/
    |-- train/
    |-- val/
    |-- test_clean/
    |-- test_drizzle/
    |-- test_heavy/
    `-- test_torrential/
```

Labels must be YOLO TXT files with the same stem as the image:

```text
images/test_clean/Bird & Drone 1.jpeg
labels/test_clean/Bird & Drone 1.txt
```

Each label line is:

```text
<class_id> <x_center> <y_center> <width> <height>
```

All coordinates must be normalized to `0..1`. Use empty `.txt` files for images
with no objects.

## Environment Setup

From the project root:

```bash
source ~/miniconda3/etc/profile.d/conda.sh
bash setup_uavd_cbra_env.sh
conda activate UAVD-CBRA
```

If conda is installed somewhere else:

```bash
CONDA_SH=/path/to/conda.sh bash setup_uavd_cbra_env.sh
```

Verify the environment:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python -c "import detectron2; print(detectron2.__version__)"
python -c "from ultralytics import YOLO; print('ultralytics ok')"
```

### YOLOv5 Folder

`setup_uavd_cbra_env.sh` clones YOLOv5 automatically if `yolov5/` is missing.
To set it up manually instead:

```bash
git clone https://github.com/ultralytics/yolov5 yolov5
python -m pip install -r yolov5/requirements.txt
```

The scripts default to `./yolov5`. If YOLOv5 is located elsewhere, pass:

```bash
python run_validation_all_models.py --yolov5-dir /path/to/yolov5
python run_test_validation_all_models.py --yolov5-dir /path/to/yolov5
```

## Reproduction Workflow

Always run scripts from the top-level project directory:

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate UAVD-CBRA
```

### 1. Validate Original Validation Split

Runs all four models on `images/val` and `labels/val`.

```bash
python run_validation_all_models.py
```

Outputs:

```text
results/validation_all_models/
|-- summary_metrics.csv
|-- summary_metrics.md
|-- summary_metrics.json
|-- cbd_local.yaml
|-- cbd_val_coco.json
|-- yolov5/
|-- yolov8/
|-- faster_rcnn/
`-- retinanet/
```

### 2. Validate Clean and Rainy Test Splits

First check that every image has a matching label:

```bash
python run_test_validation_all_models.py --check-labels-only
```

Then run all four models on clean, drizzle, heavy, and torrential splits:

```bash
python run_test_validation_all_models.py
```

Outputs:

```text
results/test_validation_all_models/
|-- summary_metrics.csv
|-- summary_metrics.md
|-- summary_metrics.json
|-- test_clean/
|-- test_drizzle/
|-- test_heavy/
`-- test_torrential/
```

The test summary includes:

- precision
- recall
- mAP50
- mAP50-95
- validation seconds
- inference milliseconds per image

### 3. Render Complex Background Comparison Grid

Runs inference on `images/test_clean` style images only if you point the script
at that folder. The script's historical default was the older `test_images/`
folder, so pass the current image directory explicitly:

```bash
python run_complex_background_test.py \
  --image-dir 'Complex_Background_Dataset(CBD)/images/test_clean'
```

Output:

```text
results/complex_background_test/model_comparison_grid_4xN.jpg
```

### 4. Render Rainy Comparison Grids

`run_rainy_test.py` was originally written for:

```text
test_images/
test_images_rain/drizzle/
test_images_rain/heavy/
test_images_rain/torrential/
```

If your dataset uses the current `images/test_*` layout, use the validation
script for quantitative results. For qualitative rainy grids, either adapt
`run_rainy_test.py` paths or recreate the older folder names.

## Metric Notes

YOLOv5 and YOLOv8 report precision, recall, mAP50, and mAP50-95 through their
native validators.

Detectron2's COCO evaluator reports AP and AP50, which are written as
`map50_95` and `map50`. It does not directly provide the same single
thresholded precision and recall values as YOLO. For easier comparison, the
local scripts also compute Detectron precision and recall by matching predicted
boxes to YOLO ground truth with:

```text
same class
score >= --conf-thres
IoU >= --pr-iou-thres
```

The default IoU threshold is `0.50`:

```bash
python run_validation_all_models.py --pr-iou-thres 0.5
python run_test_validation_all_models.py --pr-iou-thres 0.5
```

Raw Detectron thresholded counts are saved as `thresholded_pr_raw.json` under
each Detectron result folder.

## Useful Options

Force CPU:

```bash
python run_validation_all_models.py --device cpu
```

Use a custom YOLOv5 checkout:

```bash
python run_validation_all_models.py --yolov5-dir /path/to/yolov5
```

Change confidence threshold:

```bash
python run_test_validation_all_models.py --conf-thres 0.25
```

Run only selected test splits:

```bash
python run_test_validation_all_models.py --splits test_clean test_heavy
```

## Troubleshooting

If `conda activate UAVD-CBRA` fails, load conda first:

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate UAVD-CBRA
```

If Python imports packages from `~/.local`, keep the environment isolated:

```bash
export PYTHONNOUSERSITE=1
```

If Detectron2 fails to build, confirm PyTorch is installed first and rerun with
`CUDA_HOME` unset:

```bash
unset CUDA_HOME
python -m pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git'
```

If validation reports missing labels, ensure every image stem has a matching
`.txt` file in the corresponding `labels/<split>/` folder.

## Main Files

- `run_validation_all_models.py`: validates all four models on `images/val`.
- `run_test_validation_all_models.py`: validates all four models on labeled
  clean/rain test splits and records timing.
- `run_complex_background_test.py`: renders a 4 x N qualitative comparison grid.
- `run_rainy_test.py`: renders 4 x 4 rainy comparison grids for the older folder
  layout.
- `setup_uavd_cbra_env.sh`: installs the local conda environment.
- `requirements-uavd-cbra.txt`: repeatable pip dependency list.
