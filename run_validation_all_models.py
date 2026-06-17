#!/usr/bin/env python3
"""
Run local CBD validation for YOLOv5, YOLOv8, Faster R-CNN, and RetinaNet.

Expected usage:
    conda activate UAVD-CBRA
    python run_validation_all_models.py --yolov5-dir ./yolov5

The script expects YOLO-format validation labels under:
    Complex_Background_Dataset(CBD)/images/val
    Complex_Background_Dataset(CBD)/labels/val
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


CLASS_NAMES = ["UAV", "Bird"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

PAPER_REFERENCES = {
    "YOLOv5m": {"paper_cbd_val_map50": 0.956, "paper_cbd_val_map50_95": 0.575},
    "YOLOv8m": {"paper_cbd_val_map50": 0.913, "paper_cbd_val_map50_95": 0.581},
    "Faster R-CNN": {"paper_cbd_val_map50": 0.7804, "paper_cbd_val_map50_95": 0.4134},
    "RetinaNet": {"paper_cbd_val_map50": 0.8085, "paper_cbd_val_map50_95": 0.4439},
}

SUMMARY_COLUMNS = [
    "model",
    "framework",
    "checkpoint",
    "precision",
    "recall",
    "map50",
    "map50_95",
    "images",
    "instances",
    "paper_cbd_val_map50",
    "paper_cbd_val_map50_95",
    "delta_map50_vs_paper",
    "delta_map50_95_vs_paper",
]


def default_project_root() -> Path:
    return Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    root = default_project_root()

    parser = argparse.ArgumentParser(
        description="Validate all UAVD-CBRA models locally and consolidate metrics."
    )
    parser.add_argument("--project-root", type=Path, default=root)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=root / "Complex_Background_Dataset(CBD)",
        help="CBD dataset root containing images/ and labels/.",
    )
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=root / "Weights",
        help="Directory containing Yolov5_best.pt, Yolov8_best.pt, and Detectron2 weights.",
    )
    parser.add_argument(
        "--yolov5-dir",
        type=Path,
        default=root / "yolov5",
        help="Local clone of https://github.com/ultralytics/yolov5.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "results" / "validation_all_models",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--conf-thres", type=float, default=0.25)
    parser.add_argument(
        "--pr-iou-thres",
        type=float,
        default=0.50,
        help="IoU threshold used for Detectron2 thresholded precision/recall.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Use cuda if available by default; choose cpu to force CPU execution.",
    )
    return parser.parse_args()


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested

    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def yolo_device_arg(device: str) -> str:
    return "0" if device == "cuda" else "cpu"


def assert_paths(paths: list[Path]) -> None:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required paths:\n" + "\n".join(missing))


def image_files(image_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def write_yolo_data_yaml(dataset_root: Path, out_path: Path) -> None:
    dataset_root_text = json.dumps(str(dataset_root.resolve()))
    yaml_text = (
        f"path: {dataset_root_text}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/val\n"
        "nc: 2\n"
        "names: ['UAV', 'Bird']\n"
    )
    out_path.write_text(yaml_text)
    print(f"Wrote YOLO data file: {out_path}")


def run_command(cmd: list[str], name: str, log_path: Path) -> str:
    print(f"\n========== {name} ==========")
    print(" ".join(cmd))
    result = subprocess.run(
        cmd,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    log_path.write_text(result.stdout)
    print(result.stdout[-3000:])
    return result.stdout


def yolo_to_coco_json(image_dir: Path, label_dir: Path, out_json: Path) -> dict[str, int]:
    import cv2

    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    ann_id = 1

    for img_id, img_path in enumerate(image_files(image_dir), start=1):
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"Skipping unreadable image: {img_path}")
            continue

        height, width = img.shape[:2]
        images.append(
            {
                "id": img_id,
                "file_name": img_path.name,
                "width": width,
                "height": height,
            }
        )

        label_path = label_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            continue

        for line in label_path.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue

            try:
                cls_float, x_center, y_center, box_width, box_height = map(float, parts)
            except ValueError:
                continue

            cls_id = int(cls_float)
            if cls_id not in (0, 1):
                continue

            x_min = (x_center - box_width / 2.0) * width
            y_min = (y_center - box_height / 2.0) * height
            abs_width = box_width * width
            abs_height = box_height * height

            if abs_width <= 0 or abs_height <= 0:
                continue

            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cls_id + 1,
                    "bbox": [x_min, y_min, abs_width, abs_height],
                    "area": abs_width * abs_height,
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    coco = {
        "info": {"description": "UAVD-CBRA CBD validation converted from YOLO labels"},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": 1, "name": "UAV", "supercategory": "object"},
            {"id": 2, "name": "Bird", "supercategory": "object"},
        ],
    }
    out_json.write_text(json.dumps(coco, indent=2))
    print(f"Wrote COCO validation annotations: {out_json}")
    print(f"Images: {len(images)}")
    print(f"Annotations: {len(annotations)}")
    return {"images": len(images), "instances": len(annotations)}


def parse_yolov5_metrics(log_text: str) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "precision": None,
        "recall": None,
        "map50": None,
        "map50_95": None,
        "images": None,
        "instances": None,
    }
    ansi = re.compile(r"\x1b\[[0-9;]*m")

    for line in log_text.splitlines():
        clean = ansi.sub("", line)
        clean = re.sub(r"\s+", " ", clean.strip())
        if not clean.startswith("all "):
            continue

        parts = clean.split(" ")
        if len(parts) < 7:
            continue

        try:
            metrics["images"] = int(float(parts[1]))
            metrics["instances"] = int(float(parts[2]))
            metrics["precision"] = float(parts[3])
            metrics["recall"] = float(parts[4])
            metrics["map50"] = float(parts[5])
            metrics["map50_95"] = float(parts[6])
            return metrics
        except ValueError:
            continue

    return metrics


def parse_yolov8_metrics(metrics_obj: Any) -> dict[str, Any]:
    results_dict = getattr(metrics_obj, "results_dict", {})
    return {
        "precision": results_dict.get("metrics/precision(B)"),
        "recall": results_dict.get("metrics/recall(B)"),
        "map50": results_dict.get("metrics/mAP50(B)"),
        "map50_95": results_dict.get("metrics/mAP50-95(B)"),
        "images": None,
        "instances": None,
    }


def parse_detectron_metrics(results: dict[str, Any]) -> dict[str, Any]:
    bbox = results.get("bbox", {})
    ap = bbox.get("AP")
    ap50 = bbox.get("AP50")
    return {
        "precision": None,
        "recall": None,
        "map50": None if ap50 is None else ap50 / 100.0,
        "map50_95": None if ap is None else ap / 100.0,
        "images": None,
        "instances": None,
    }


def validate_yolov5(args: argparse.Namespace, data_yaml: Path, device: str) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(args.yolov5_dir / "val.py"),
        "--weights",
        str(args.weights_dir / "Yolov5_best.pt"),
        "--data",
        str(data_yaml),
        "--imgsz",
        str(args.imgsz),
        "--batch-size",
        str(args.batch_size),
        "--project",
        str(args.output_dir),
        "--name",
        "yolov5",
        "--exist-ok",
        "--device",
        yolo_device_arg(device),
    ]
    log = run_command(cmd, "YOLOv5 validation", args.output_dir / "yolov5_validation.log")
    return {
        "model": "YOLOv5m",
        "framework": "YOLOv5",
        "checkpoint": str(args.weights_dir / "Yolov5_best.pt"),
        **parse_yolov5_metrics(log),
    }


def validate_yolov8(args: argparse.Namespace, data_yaml: Path, device: str) -> dict[str, Any]:
    from ultralytics import YOLO

    print("\n========== YOLOv8 validation ==========")
    model = YOLO(str(args.weights_dir / "Yolov8_best.pt"))
    metrics = model.val(
        data=str(data_yaml),
        imgsz=args.imgsz,
        batch=args.batch_size,
        project=str(args.output_dir),
        name="yolov8",
        exist_ok=True,
        save_json=True,
        device=yolo_device_arg(device),
    )

    raw_metrics = getattr(metrics, "results_dict", {})
    (args.output_dir / "yolov8_metrics_raw.json").write_text(
        json.dumps(raw_metrics, indent=2)
    )
    return {
        "model": "YOLOv8m",
        "framework": "Ultralytics YOLOv8",
        "checkpoint": str(args.weights_dir / "Yolov8_best.pt"),
        **parse_yolov8_metrics(metrics),
    }


def register_detectron_dataset(dataset_name: str, coco_json: Path, image_dir: Path) -> None:
    from detectron2.data import DatasetCatalog, MetadataCatalog
    from detectron2.data.datasets import register_coco_instances

    if dataset_name in DatasetCatalog.list():
        DatasetCatalog.remove(dataset_name)
        try:
            MetadataCatalog.remove(dataset_name)
        except AttributeError:
            pass

    register_coco_instances(dataset_name, {}, str(coco_json), str(image_dir))
    MetadataCatalog.get(dataset_name).thing_classes = CLASS_NAMES


def build_detectron_cfg(
    model_key: str,
    weight_path: Path,
    output_dir: Path,
    dataset_name: str,
    device: str,
    conf_thres: float,
) -> Any:
    from detectron2 import model_zoo
    from detectron2.config import get_cfg

    config_files = {
        "faster_rcnn": "COCO-Detection/faster_rcnn_X_101_32x8d_FPN_3x.yaml",
        "retinanet": "COCO-Detection/retinanet_R_101_FPN_3x.yaml",
    }

    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(config_files[model_key]))
    cfg.MODEL.WEIGHTS = str(weight_path)
    cfg.MODEL.DEVICE = device
    cfg.OUTPUT_DIR = str(output_dir)
    cfg.DATASETS.TRAIN = ()
    cfg.DATASETS.TEST = (dataset_name,)
    cfg.DATALOADER.NUM_WORKERS = 2
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 2
    cfg.MODEL.RETINANET.NUM_CLASSES = 2
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = conf_thres
    cfg.MODEL.RETINANET.SCORE_THRESH_TEST = conf_thres
    return cfg


def make_coco_evaluator(dataset_name: str, cfg: Any, output_dir: Path) -> Any:
    from detectron2.evaluation import COCOEvaluator

    try:
        return COCOEvaluator(dataset_name, output_dir=str(output_dir))
    except TypeError:
        return COCOEvaluator(dataset_name, cfg, False, output_dir=str(output_dir))


def yolo_label_boxes(label_path: Path, image_width: int, image_height: int) -> list[dict[str, Any]]:
    boxes: list[dict[str, Any]] = []
    if not label_path.exists():
        return boxes

    for line in label_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue

        cls_id, x_center, y_center, box_width, box_height = map(float, parts)
        x_min = (x_center - box_width / 2.0) * image_width
        y_min = (y_center - box_height / 2.0) * image_height
        x_max = (x_center + box_width / 2.0) * image_width
        y_max = (y_center + box_height / 2.0) * image_height
        boxes.append(
            {
                "class_id": int(cls_id),
                "bbox": [x_min, y_min, x_max, y_max],
                "matched": False,
            }
        )

    return boxes


def bbox_iou(box_a: list[float], box_b: list[float]) -> float:
    x_min = max(box_a[0], box_b[0])
    y_min = max(box_a[1], box_b[1])
    x_max = min(box_a[2], box_b[2])
    y_max = min(box_a[3], box_b[3])

    intersection = max(0.0, x_max - x_min) * max(0.0, y_max - y_min)
    if intersection == 0.0:
        return 0.0

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    return 0.0 if union <= 0.0 else intersection / union


def detectron_predictions(outputs: dict[str, Any], conf_thres: float) -> list[dict[str, Any]]:
    instances = outputs["instances"].to("cpu")
    boxes = instances.pred_boxes.tensor.tolist()
    scores = instances.scores.tolist()
    classes = instances.pred_classes.tolist()

    predictions = []
    for box, score, cls_id in zip(boxes, scores, classes):
        if float(score) < conf_thres:
            continue

        predictions.append(
            {
                "class_id": int(cls_id),
                "score": float(score),
                "bbox": [float(value) for value in box],
            }
        )

    return sorted(predictions, key=lambda item: item["score"], reverse=True)


def match_predictions(
    predictions: list[dict[str, Any]],
    ground_truths: list[dict[str, Any]],
    iou_threshold: float,
) -> tuple[int, int, int]:
    true_positives = 0
    false_positives = 0

    for prediction in predictions:
        best_iou = 0.0
        best_gt: dict[str, Any] | None = None

        for ground_truth in ground_truths:
            if ground_truth["matched"]:
                continue
            if ground_truth["class_id"] != prediction["class_id"]:
                continue

            iou = bbox_iou(prediction["bbox"], ground_truth["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_gt = ground_truth

        if best_gt is not None and best_iou >= iou_threshold:
            best_gt["matched"] = True
            true_positives += 1
        else:
            false_positives += 1

    false_negatives = sum(1 for ground_truth in ground_truths if not ground_truth["matched"])
    return true_positives, false_positives, false_negatives


def calculate_detectron_precision_recall(
    predictor: Any,
    image_dir: Path,
    label_dir: Path,
    conf_thres: float,
    iou_threshold: float,
) -> dict[str, float | int | None]:
    import cv2

    true_positives = 0
    false_positives = 0
    false_negatives = 0

    for image_path in image_files(image_dir):
        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError(f"Could not read image for precision/recall: {image_path}")

        outputs = predictor(image)
        height, width = image.shape[:2]
        ground_truths = yolo_label_boxes(label_dir / f"{image_path.stem}.txt", width, height)
        predictions = detectron_predictions(outputs, conf_thres)
        tp, fp, fn = match_predictions(predictions, ground_truths, iou_threshold)
        true_positives += tp
        false_positives += fp
        false_negatives += fn

    precision_denominator = true_positives + false_positives
    recall_denominator = true_positives + false_negatives

    return {
        "precision": None if precision_denominator == 0 else true_positives / precision_denominator,
        "recall": None if recall_denominator == 0 else true_positives / recall_denominator,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }


def validate_detectron(
    args: argparse.Namespace,
    model_label: str,
    model_key: str,
    weight_path: Path,
    dataset_name: str,
    image_dir: Path,
    label_dir: Path,
    device: str,
) -> dict[str, Any]:
    from detectron2.data import build_detection_test_loader
    from detectron2.engine import DefaultPredictor
    from detectron2.evaluation import inference_on_dataset

    print(f"\n========== {model_label} validation ==========")
    output_dir = args.output_dir / model_key
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg = build_detectron_cfg(
        model_key,
        weight_path,
        output_dir,
        dataset_name,
        device,
        args.conf_thres,
    )
    evaluator = make_coco_evaluator(dataset_name, cfg, output_dir)
    val_loader = build_detection_test_loader(cfg, dataset_name)
    predictor = DefaultPredictor(cfg)
    results = inference_on_dataset(predictor.model, val_loader, evaluator)
    thresholded_metrics = calculate_detectron_precision_recall(
        predictor,
        image_dir,
        label_dir,
        args.conf_thres,
        args.pr_iou_thres,
    )

    (output_dir / "metrics_raw.json").write_text(json.dumps(results, indent=2))
    (output_dir / "thresholded_pr_raw.json").write_text(
        json.dumps(thresholded_metrics, indent=2)
    )
    row = {
        "model": model_label,
        "framework": "Detectron2",
        "checkpoint": str(weight_path),
        **parse_detectron_metrics(results),
    }
    row["precision"] = thresholded_metrics["precision"]
    row["recall"] = thresholded_metrics["recall"]
    return row


def with_paper_reference(row: dict[str, Any]) -> dict[str, Any]:
    refs = PAPER_REFERENCES.get(row["model"], {})
    row["paper_cbd_val_map50"] = refs.get("paper_cbd_val_map50")
    row["paper_cbd_val_map50_95"] = refs.get("paper_cbd_val_map50_95")

    map50 = row.get("map50")
    map50_95 = row.get("map50_95")
    row["delta_map50_vs_paper"] = (
        None
        if map50 is None or row["paper_cbd_val_map50"] is None
        else map50 - row["paper_cbd_val_map50"]
    )
    row["delta_map50_95_vs_paper"] = (
        None
        if map50_95 is None or row["paper_cbd_val_map50_95"] is None
        else map50_95 - row["paper_cbd_val_map50_95"]
    )
    return row


def format_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def write_summary(rows: list[dict[str, Any]], output_dir: Path) -> None:
    rows = [with_paper_reference(row) for row in rows]
    csv_path = output_dir / "summary_metrics.csv"
    md_path = output_dir / "summary_metrics.md"
    json_path = output_dir / "summary_metrics.json"

    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    widths = {
        column: max(len(column), *(len(format_value(row.get(column))) for row in rows))
        for column in SUMMARY_COLUMNS
    }
    header = "| " + " | ".join(column.ljust(widths[column]) for column in SUMMARY_COLUMNS) + " |"
    divider = "| " + " | ".join("-" * widths[column] for column in SUMMARY_COLUMNS) + " |"
    body = [
        "| "
        + " | ".join(format_value(row.get(column)).ljust(widths[column]) for column in SUMMARY_COLUMNS)
        + " |"
        for row in rows
    ]
    md_path.write_text("\n".join([header, divider, *body]) + "\n")
    json_path.write_text(json.dumps(rows, indent=2))

    print("\n========== CONSOLIDATED METRICS ==========")
    print(md_path.read_text())
    print("Saved:")
    print(csv_path)
    print(md_path)
    print(json_path)


def main() -> None:
    args = parse_args()
    args.project_root = args.project_root.resolve()
    args.dataset_root = args.dataset_root.resolve()
    args.weights_dir = args.weights_dir.resolve()
    args.yolov5_dir = args.yolov5_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    image_val = args.dataset_root / "images" / "val"
    label_val = args.dataset_root / "labels" / "val"
    assert_paths(
        [
            image_val,
            label_val,
            args.weights_dir / "Yolov5_best.pt",
            args.weights_dir / "Yolov8_best.pt",
            args.weights_dir / "Faster_model_final.pth",
            args.weights_dir / "Retina_model_final.pth",
            args.yolov5_dir / "val.py",
        ]
    )

    device = resolve_device(args.device)
    print(f"Using device: {device}")

    data_yaml = args.output_dir / "cbd_local.yaml"
    coco_json = args.output_dir / "cbd_val_coco.json"
    write_yolo_data_yaml(args.dataset_root, data_yaml)
    yolo_to_coco_json(image_val, label_val, coco_json)

    dataset_name = "uavd_cbra_cbd_val"
    rows = [
        validate_yolov5(args, data_yaml, device),
        validate_yolov8(args, data_yaml, device),
    ]

    register_detectron_dataset(dataset_name, coco_json, image_val)
    rows.append(
        validate_detectron(
            args,
            "Faster R-CNN",
            "faster_rcnn",
            args.weights_dir / "Faster_model_final.pth",
            dataset_name,
            image_val,
            label_val,
            device,
        )
    )
    rows.append(
        validate_detectron(
            args,
            "RetinaNet",
            "retinanet",
            args.weights_dir / "Retina_model_final.pth",
            dataset_name,
            image_val,
            label_val,
            device,
        )
    )

    write_summary(rows, args.output_dir)


if __name__ == "__main__":
    main()
