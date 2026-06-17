#!/usr/bin/env python3
"""
Validate YOLOv5, YOLOv8, Faster R-CNN, and RetinaNet on labeled test splits.

Expected layout:
    Complex_Background_Dataset(CBD)/
    ├── images/
    │   ├── test_clean/
    │   ├── test_drizzle/
    │   ├── test_heavy/
    │   └── test_torrential/
    └── labels/
        ├── test_clean/
        ├── test_drizzle/
        ├── test_heavy/
        └── test_torrential/

Expected usage:
    conda activate UAVD-CBRA
    python run_test_validation_all_models.py
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

from run_validation_all_models import (
    CLASS_NAMES,
    IMAGE_EXTENSIONS,
    assert_paths,
    build_detectron_cfg,
    default_project_root,
    image_files,
    make_coco_evaluator,
    parse_detectron_metrics,
    parse_yolov5_metrics,
    parse_yolov8_metrics,
    register_detectron_dataset,
    resolve_device,
    run_command,
    yolo_device_arg,
    yolo_to_coco_json,
)


DEFAULT_SPLITS = ["test_clean", "test_drizzle", "test_heavy", "test_torrential"]
SUMMARY_COLUMNS = [
    "split",
    "model",
    "framework",
    "checkpoint",
    "precision",
    "recall",
    "map50",
    "map50_95",
    "images",
    "instances",
    "validation_seconds",
    "inference_ms_per_image",
    "timing_source",
]


def parse_args() -> argparse.Namespace:
    root = default_project_root()

    parser = argparse.ArgumentParser(
        description="Validate all UAVD-CBRA models on labeled clean/rain test splits."
    )
    parser.add_argument("--project-root", type=Path, default=root)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=root / "Complex_Background_Dataset(CBD)",
        help="CBD dataset root containing images/ and labels/.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=DEFAULT_SPLITS,
        help="Image/label split names under images/ and labels/.",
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
        default=root / "results" / "test_validation_all_models",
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
    parser.add_argument("--detectron-timing-warmup", type=int, default=1)
    parser.add_argument(
        "--check-labels-only",
        action="store_true",
        help="Only check split image/label consistency and YOLO label syntax.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Use cuda if available by default; choose cpu to force CPU execution.",
    )
    return parser.parse_args()


def format_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def write_yolo_data_yaml(dataset_root: Path, split: str, out_path: Path) -> None:
    dataset_root_text = json.dumps(str(dataset_root.resolve()))
    yaml_text = (
        f"path: {dataset_root_text}\n"
        "train: images/train\n"
        f"val: images/{split}\n"
        f"test: images/{split}\n"
        "nc: 2\n"
        "names: ['UAV', 'Bird']\n"
    )
    out_path.write_text(yaml_text)
    print(f"Wrote YOLO data file: {out_path}")


def validate_yolo_labels(image_dir: Path, label_dir: Path) -> dict[str, int]:
    images = image_files(image_dir)
    image_stems = {path.stem for path in images}
    label_paths = sorted(label_dir.glob("*.txt"))
    label_stems = {path.stem for path in label_paths}

    missing_labels = sorted(image_stems - label_stems)
    orphan_labels = sorted(label_stems - image_stems)
    errors: list[str] = []

    if missing_labels:
        errors.append("Missing label files: " + ", ".join(missing_labels))
    if orphan_labels:
        errors.append("Label files without matching images: " + ", ".join(orphan_labels))

    instances = 0
    for label_path in label_paths:
        for line_number, line in enumerate(label_path.read_text().splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue

            parts = stripped.split()
            if len(parts) != 5:
                errors.append(f"{label_path}:{line_number}: expected 5 fields, got {len(parts)}")
                continue

            try:
                cls_float, x_center, y_center, box_width, box_height = map(float, parts)
            except ValueError:
                errors.append(f"{label_path}:{line_number}: fields must be numeric")
                continue

            cls_id = int(cls_float)
            if cls_float != cls_id or cls_id not in range(len(CLASS_NAMES)):
                errors.append(
                    f"{label_path}:{line_number}: class id must be 0..{len(CLASS_NAMES) - 1}"
                )
            if not all(0.0 <= value <= 1.0 for value in (x_center, y_center, box_width, box_height)):
                errors.append(f"{label_path}:{line_number}: box values must be normalized 0..1")
            if box_width <= 0.0 or box_height <= 0.0:
                errors.append(f"{label_path}:{line_number}: width and height must be positive")

            instances += 1

    if errors:
        raise ValueError(
            f"Invalid YOLO labels for {image_dir.name}:\n" + "\n".join(f"- {error}" for error in errors)
        )

    return {"images": len(images), "labels": len(label_paths), "instances": instances}


def parse_yolov5_speed(log_text: str) -> float | None:
    ansi = re.compile(r"\x1b\[[0-9;]*m")
    pattern = re.compile(
        r"Speed:\s*[\d.]+ms pre-process,\s*([\d.]+)ms inference,\s*[\d.]+ms NMS per image"
    )

    for line in log_text.splitlines():
        clean = ansi.sub("", line)
        match = pattern.search(clean)
        if match:
            return float(match.group(1))
    return None


def sync_cuda(device: str) -> None:
    if device != "cuda":
        return

    try:
        import torch

        torch.cuda.synchronize()
    except Exception:
        pass


def finalize_row(
    row: dict[str, Any],
    split: str,
    counts: dict[str, int],
    validation_seconds: float,
    inference_ms_per_image: float | None,
    timing_source: str,
) -> dict[str, Any]:
    row["split"] = split
    row["images"] = row.get("images") or counts["images"]
    row["instances"] = row.get("instances") or counts["instances"]
    row["validation_seconds"] = validation_seconds
    row["inference_ms_per_image"] = inference_ms_per_image
    row["timing_source"] = timing_source
    return row


def validate_yolov5(
    args: argparse.Namespace,
    split: str,
    data_yaml: Path,
    counts: dict[str, int],
    device: str,
) -> dict[str, Any]:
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
        str(args.output_dir / split),
        "--name",
        "yolov5",
        "--exist-ok",
        "--device",
        yolo_device_arg(device),
    ]

    sync_cuda(device)
    start = time.perf_counter()
    log = run_command(cmd, f"YOLOv5 validation: {split}", args.output_dir / split / "yolov5_validation.log")
    sync_cuda(device)
    validation_seconds = time.perf_counter() - start

    row = {
        "model": "YOLOv5m",
        "framework": "YOLOv5",
        "checkpoint": str(args.weights_dir / "Yolov5_best.pt"),
        **parse_yolov5_metrics(log),
    }
    return finalize_row(
        row,
        split,
        counts,
        validation_seconds,
        parse_yolov5_speed(log),
        "yolov5_val_reported_inference",
    )


def validate_yolov8(
    args: argparse.Namespace,
    split: str,
    data_yaml: Path,
    counts: dict[str, int],
    device: str,
) -> dict[str, Any]:
    from ultralytics import YOLO

    print(f"\n========== YOLOv8 validation: {split} ==========")
    model = YOLO(str(args.weights_dir / "Yolov8_best.pt"))

    sync_cuda(device)
    start = time.perf_counter()
    metrics = model.val(
        data=str(data_yaml),
        imgsz=args.imgsz,
        batch=args.batch_size,
        project=str(args.output_dir / split),
        name="yolov8",
        exist_ok=True,
        save_json=True,
        device=yolo_device_arg(device),
    )
    sync_cuda(device)
    validation_seconds = time.perf_counter() - start

    raw_metrics = getattr(metrics, "results_dict", {})
    (args.output_dir / split / "yolov8_metrics_raw.json").write_text(
        json.dumps(raw_metrics, indent=2)
    )
    speed = getattr(metrics, "speed", {}) or {}
    row = {
        "model": "YOLOv8m",
        "framework": "Ultralytics YOLOv8",
        "checkpoint": str(args.weights_dir / "Yolov8_best.pt"),
        **parse_yolov8_metrics(metrics),
    }
    return finalize_row(
        row,
        split,
        counts,
        validation_seconds,
        speed.get("inference"),
        "yolov8_val_reported_inference",
    )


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
    boxes = instances.pred_boxes.tensor.numpy()
    scores = instances.scores.numpy()
    classes = instances.pred_classes.numpy()

    predictions = []
    for box, score, cls_id in zip(boxes, scores, classes):
        if float(score) < conf_thres:
            continue

        predictions.append(
            {
                "class_id": int(cls_id),
                "score": float(score),
                "bbox": [float(value) for value in box.tolist()],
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


def measure_detectron_predictor_and_pr(
    predictor: Any,
    image_dir: Path,
    label_dir: Path,
    device: str,
    warmup: int,
    conf_thres: float,
    iou_threshold: float,
) -> dict[str, float | int | None]:
    import cv2

    images = []
    for image_path in image_files(image_dir):
        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError(f"Could not read image for timing: {image_path}")
        images.append((image_path, image))

    if not images:
        return {
            "precision": None,
            "recall": None,
            "inference_ms_per_image": None,
            "true_positives": 0,
            "false_positives": 0,
            "false_negatives": 0,
        }

    for _, image in images[: max(0, warmup)]:
        predictor(image)
    sync_cuda(device)

    true_positives = 0
    false_positives = 0
    false_negatives = 0

    start = time.perf_counter()
    for image_path, image in images:
        outputs = predictor(image)
        height, width = image.shape[:2]
        ground_truths = yolo_label_boxes(label_dir / f"{image_path.stem}.txt", width, height)
        predictions = detectron_predictions(outputs, conf_thres)
        tp, fp, fn = match_predictions(predictions, ground_truths, iou_threshold)
        true_positives += tp
        false_positives += fp
        false_negatives += fn
    sync_cuda(device)

    inference_ms = ((time.perf_counter() - start) * 1000.0) / len(images)
    precision_denominator = true_positives + false_positives
    recall_denominator = true_positives + false_negatives

    return {
        "precision": None if precision_denominator == 0 else true_positives / precision_denominator,
        "recall": None if recall_denominator == 0 else true_positives / recall_denominator,
        "inference_ms_per_image": inference_ms,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }


def validate_detectron(
    args: argparse.Namespace,
    split: str,
    image_dir: Path,
    label_dir: Path,
    counts: dict[str, int],
    model_label: str,
    model_key: str,
    weight_path: Path,
    dataset_name: str,
    device: str,
) -> dict[str, Any]:
    from detectron2.data import build_detection_test_loader
    from detectron2.engine import DefaultPredictor
    from detectron2.evaluation import inference_on_dataset

    print(f"\n========== {model_label} validation: {split} ==========")
    output_dir = args.output_dir / split / model_key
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

    sync_cuda(device)
    start = time.perf_counter()
    results = inference_on_dataset(predictor.model, val_loader, evaluator)
    sync_cuda(device)
    validation_seconds = time.perf_counter() - start

    thresholded_metrics = measure_detectron_predictor_and_pr(
        predictor,
        image_dir,
        label_dir,
        device,
        args.detectron_timing_warmup,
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
    return finalize_row(
        row,
        split,
        counts,
        validation_seconds,
        thresholded_metrics["inference_ms_per_image"],
        f"detectron_default_predictor_wall_clock_pr_iou_{args.pr_iou_thres:g}",
    )


def write_summary(rows: list[dict[str, Any]], output_dir: Path) -> None:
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

    print("\n========== TEST/RAIN VALIDATION METRICS ==========")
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

    split_counts: dict[str, dict[str, int]] = {}
    for split in args.splits:
        image_dir = args.dataset_root / "images" / split
        label_dir = args.dataset_root / "labels" / split
        assert_paths([image_dir, label_dir])
        counts = validate_yolo_labels(image_dir, label_dir)
        split_counts[split] = counts
        print(
            f"{split}: {counts['images']} images, "
            f"{counts['labels']} label files, {counts['instances']} instances"
        )

    if args.check_labels_only:
        print("Label check passed.")
        return

    assert_paths(
        [
            args.weights_dir / "Yolov5_best.pt",
            args.weights_dir / "Yolov8_best.pt",
            args.weights_dir / "Faster_model_final.pth",
            args.weights_dir / "Retina_model_final.pth",
            args.yolov5_dir / "val.py",
        ]
    )

    device = resolve_device(args.device)
    print(f"Using device: {device}")

    rows: list[dict[str, Any]] = []
    for split in args.splits:
        split_dir = args.output_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        image_dir = args.dataset_root / "images" / split
        label_dir = args.dataset_root / "labels" / split
        counts = split_counts[split]

        data_yaml = split_dir / f"{split}.yaml"
        coco_json = split_dir / f"{split}_coco.json"
        write_yolo_data_yaml(args.dataset_root, split, data_yaml)
        yolo_to_coco_json(image_dir, label_dir, coco_json)

        dataset_name = f"uavd_cbra_{split}"
        rows.append(validate_yolov5(args, split, data_yaml, counts, device))
        rows.append(validate_yolov8(args, split, data_yaml, counts, device))

        register_detectron_dataset(dataset_name, coco_json, image_dir)
        rows.append(
            validate_detectron(
                args,
                split,
                image_dir,
                label_dir,
                counts,
                "Faster R-CNN",
                "faster_rcnn",
                args.weights_dir / "Faster_model_final.pth",
                dataset_name,
                device,
            )
        )
        rows.append(
            validate_detectron(
                args,
                split,
                image_dir,
                label_dir,
                counts,
                "RetinaNet",
                "retinanet",
                args.weights_dir / "Retina_model_final.pth",
                dataset_name,
                device,
            )
        )

    write_summary(rows, args.output_dir)


if __name__ == "__main__":
    main()
