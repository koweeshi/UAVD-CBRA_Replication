#!/usr/bin/env python3
"""
Run local inference on CBD complex-background test images for all four models.

Output:
    results/complex_background_test/model_comparison_grid_4xN.jpg

Expected usage:
    conda activate UAVD-CBRA
    python run_complex_background_test.py --yolov5-dir ./yolov5
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


CLASS_NAMES = ["UAV", "Bird"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MODEL_ORDER = ["YOLOv5m", "YOLOv8m", "Faster R-CNN", "RetinaNet"]


def default_project_root() -> Path:
    return Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    root = default_project_root()

    parser = argparse.ArgumentParser(
        description="Run all models on CBD test_images and build a 4 x N grid."
    )
    parser.add_argument("--project-root", type=Path, default=root)
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=root / "Complex_Background_Dataset(CBD)" / "test_images",
    )
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=root / "Weights",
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
        default=root / "results" / "complex_background_test",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf-thres", type=float, default=0.25)
    parser.add_argument("--limit", type=int, default=0, help="0 means use every image.")
    parser.add_argument("--cell-width", type=int, default=480)
    parser.add_argument("--cell-height", type=int, default=320)
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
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


def run_command(cmd: list[str], name: str) -> None:
    print(f"\n========== {name} ==========")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def rendered_path_for(run_dir: Path, image_path: Path) -> Path:
    exact = run_dir / image_path.name
    if exact.exists():
        return exact

    candidates = sorted(
        path
        for path in run_dir.glob(f"{re.escape(image_path.stem)}.*")
        if path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not candidates:
        candidates = sorted(
            path
            for path in run_dir.iterdir()
            if path.is_file()
            and path.stem == image_path.stem
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    if not candidates:
        raise FileNotFoundError(f"Could not find rendered output for {image_path}")
    return candidates[0]


def run_yolov5(
    args: argparse.Namespace,
    images: list[Path],
    render_root: Path,
    device: str,
) -> dict[str, Path]:
    run_name = "yolov5"
    run_dir = render_root / run_name
    cmd = [
        sys.executable,
        str(args.yolov5_dir / "detect.py"),
        "--weights",
        str(args.weights_dir / "Yolov5_best.pt"),
        "--source",
        str(args.image_dir),
        "--imgsz",
        str(args.imgsz),
        "--conf-thres",
        str(args.conf_thres),
        "--project",
        str(render_root),
        "--name",
        run_name,
        "--exist-ok",
        "--device",
        yolo_device_arg(device),
    ]
    run_command(cmd, "YOLOv5 inference")
    return {image.name: rendered_path_for(run_dir, image) for image in images}


def run_yolov8(
    args: argparse.Namespace,
    images: list[Path],
    render_root: Path,
    device: str,
) -> dict[str, Path]:
    import cv2
    from ultralytics import YOLO

    print("\n========== YOLOv8 inference ==========")
    out_dir = render_root / "yolov8"
    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.weights_dir / "Yolov8_best.pt"))
    outputs: dict[str, Path] = {}

    for image in images:
        print(image.name)
        results = model.predict(
            source=str(image),
            imgsz=args.imgsz,
            conf=args.conf_thres,
            verbose=False,
            device=yolo_device_arg(device),
        )
        out_path = out_dir / image.name
        cv2.imwrite(str(out_path), results[0].plot())
        outputs[image.name] = out_path

    return outputs


def build_detectron_cfg(
    model_key: str,
    weight_path: Path,
    output_dir: Path,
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
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 2
    cfg.MODEL.RETINANET.NUM_CLASSES = 2
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = conf_thres
    cfg.MODEL.RETINANET.SCORE_THRESH_TEST = conf_thres
    return cfg


def run_detectron(
    args: argparse.Namespace,
    images: list[Path],
    render_root: Path,
    device: str,
    model_label: str,
    model_key: str,
    weight_name: str,
) -> dict[str, Path]:
    import cv2
    from detectron2.data import MetadataCatalog
    from detectron2.engine import DefaultPredictor
    from detectron2.utils.visualizer import Visualizer

    print(f"\n========== {model_label} inference ==========")
    out_dir = render_root / model_key
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = build_detectron_cfg(
        model_key,
        args.weights_dir / weight_name,
        out_dir,
        device,
        args.conf_thres,
    )
    predictor = DefaultPredictor(cfg)
    metadata = MetadataCatalog.get(f"uavd_cbra_{model_key}_metadata")
    metadata.thing_classes = CLASS_NAMES
    outputs: dict[str, Path] = {}

    for image in images:
        print(image.name)
        img = cv2.imread(str(image))
        if img is None:
            raise RuntimeError(f"Could not read image: {image}")

        prediction = predictor(img)
        visualizer = Visualizer(img[:, :, ::-1], metadata=metadata, scale=1.0)
        rendered = visualizer.draw_instance_predictions(
            prediction["instances"].to("cpu")
        ).get_image()[:, :, ::-1]
        out_path = out_dir / image.name
        cv2.imwrite(str(out_path), rendered)
        outputs[image.name] = out_path

    return outputs


def fit_text_scale(text: str, width: int, font: int, thickness: int, max_scale: float) -> float:
    scale = max_scale
    while scale > 0.35:
        text_width = cv2_get_text_size(text, font, scale, thickness)[0]
        if text_width <= width - 18:
            return scale
        scale -= 0.05
    return scale


def cv2_get_text_size(text: str, font: int, scale: float, thickness: int) -> tuple[int, int]:
    import cv2

    size, _ = cv2.getTextSize(text, font, scale, thickness)
    return size


def make_cell(image_path: Path, label: str, width: int, height: int) -> Any:
    import cv2
    import numpy as np

    img = cv2.imread(str(image_path))
    if img is None:
        raise RuntimeError(f"Could not read rendered image: {image_path}")

    label_height = 38
    image_height = height - label_height
    src_height, src_width = img.shape[:2]
    scale = min(width / src_width, image_height / src_height)
    new_width = max(1, int(src_width * scale))
    new_height = max(1, int(src_height * scale))
    resized = cv2.resize(img, (new_width, new_height))

    cell = np.full((height, width, 3), 24, dtype=np.uint8)
    y_offset = label_height + (image_height - new_height) // 2
    x_offset = (width - new_width) // 2
    cell[y_offset : y_offset + new_height, x_offset : x_offset + new_width] = resized

    cell[:label_height, :, :] = 0
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 2
    scale_text = fit_text_scale(label, width, font, thickness, 0.62)
    cv2.putText(
        cell,
        label,
        (9, 26),
        font,
        scale_text,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )
    return cell


def make_grid(
    model_outputs: dict[str, dict[str, Path]],
    images: list[Path],
    output_path: Path,
    cell_width: int,
    cell_height: int,
) -> None:
    import cv2
    import numpy as np

    rows = []
    for model_name in MODEL_ORDER:
        cells = []
        for image in images:
            label = f"{model_name} | {image.stem}"
            cells.append(
                make_cell(
                    model_outputs[model_name][image.name],
                    label,
                    cell_width,
                    cell_height,
                )
            )
        rows.append(np.hstack(cells))

    grid = np.vstack(rows)
    cv2.imwrite(str(output_path), grid)
    print(f"\nSaved grid: {output_path}")


def main() -> None:
    args = parse_args()
    args.project_root = args.project_root.resolve()
    args.image_dir = args.image_dir.resolve()
    args.weights_dir = args.weights_dir.resolve()
    args.yolov5_dir = args.yolov5_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    assert_paths(
        [
            args.image_dir,
            args.weights_dir / "Yolov5_best.pt",
            args.weights_dir / "Yolov8_best.pt",
            args.weights_dir / "Faster_model_final.pth",
            args.weights_dir / "Retina_model_final.pth",
            args.yolov5_dir / "detect.py",
        ]
    )

    images = image_files(args.image_dir)
    if args.limit > 0:
        images = images[: args.limit]
    if not images:
        raise FileNotFoundError(f"No images found in {args.image_dir}")

    device = resolve_device(args.device)
    print(f"Using device: {device}")
    print(f"Images: {len(images)}")

    render_root = args.output_dir / "rendered"
    render_root.mkdir(parents=True, exist_ok=True)

    model_outputs = {
        "YOLOv5m": run_yolov5(args, images, render_root, device),
        "YOLOv8m": run_yolov8(args, images, render_root, device),
        "Faster R-CNN": run_detectron(
            args,
            images,
            render_root,
            device,
            "Faster R-CNN",
            "faster_rcnn",
            "Faster_model_final.pth",
        ),
        "RetinaNet": run_detectron(
            args,
            images,
            render_root,
            device,
            "RetinaNet",
            "retinanet",
            "Retina_model_final.pth",
        ),
    }

    manifest = {
        model: {name: str(path) for name, path in outputs.items()}
        for model, outputs in model_outputs.items()
    }
    (args.output_dir / "rendered_outputs_manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )

    grid_path = args.output_dir / f"model_comparison_grid_4x{len(images)}.jpg"
    make_grid(model_outputs, images, grid_path, args.cell_width, args.cell_height)


if __name__ == "__main__":
    main()
