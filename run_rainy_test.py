#!/usr/bin/env python3
"""
Run local inference on clean and rainy CBD test images for all four models.

For each clean image, this script expects matching filenames in:
    test_images_rain/drizzle
    test_images_rain/heavy
    test_images_rain/torrential

Output:
    results/rainy_test/grids/<image>_rain_grid_4x4.jpg

Expected usage:
    conda activate UAVD-CBRA
    python run_rainy_test.py --yolov5-dir ./yolov5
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
MODEL_ORDER = ["YOLOv5m", "YOLOv8m", "Faster R-CNN", "RetinaNet"]
VERSION_ORDER = ["clean", "drizzle", "heavy", "torrential"]
VERSION_LABELS = {
    "clean": "Clean",
    "drizzle": "Drizzle",
    "heavy": "Heavy",
    "torrential": "Torrential",
}


def default_project_root() -> Path:
    return Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    root = default_project_root()
    dataset_root = root / "Complex_Background_Dataset(CBD)"

    parser = argparse.ArgumentParser(
        description="Run all models on clean and rainy test images, then build 4 x 4 grids."
    )
    parser.add_argument("--project-root", type=Path, default=root)
    parser.add_argument("--clean-dir", type=Path, default=dataset_root / "test_images")
    parser.add_argument("--rain-root", type=Path, default=dataset_root / "test_images_rain")
    parser.add_argument("--weights-dir", type=Path, default=root / "Weights")
    parser.add_argument(
        "--yolov5-dir",
        type=Path,
        default=root / "yolov5",
        help="Local clone of https://github.com/ultralytics/yolov5.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "results" / "rainy_test",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf-thres", type=float, default=0.25)
    parser.add_argument("--limit", type=int, default=0, help="0 means use every clean image.")
    parser.add_argument("--cell-width", type=int, default=480)
    parser.add_argument("--cell-height", type=int, default=320)
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Skip images with missing rain variants instead of failing.",
    )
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


def version_dirs(args: argparse.Namespace) -> dict[str, Path]:
    return {
        "clean": args.clean_dir,
        "drizzle": args.rain_root / "drizzle",
        "heavy": args.rain_root / "heavy",
        "torrential": args.rain_root / "torrential",
    }


def collect_image_sets(
    args: argparse.Namespace,
) -> tuple[list[Path], dict[str, dict[str, Path]]]:
    dirs = version_dirs(args)
    clean_images = image_files(dirs["clean"])
    if args.limit > 0:
        clean_images = clean_images[: args.limit]

    selected_clean: list[Path] = []
    by_version: dict[str, dict[str, Path]] = {version: {} for version in VERSION_ORDER}
    skipped: list[tuple[str, list[str]]] = []

    for clean_image in clean_images:
        candidate_paths = {
            "clean": clean_image,
            "drizzle": dirs["drizzle"] / clean_image.name,
            "heavy": dirs["heavy"] / clean_image.name,
            "torrential": dirs["torrential"] / clean_image.name,
        }
        missing = [str(path) for path in candidate_paths.values() if not path.exists()]
        if missing:
            if args.allow_missing:
                skipped.append((clean_image.name, missing))
                continue
            raise FileNotFoundError(
                f"Missing rain variants for {clean_image.name}:\n" + "\n".join(missing)
            )

        selected_clean.append(clean_image)
        for version, image_path in candidate_paths.items():
            by_version[version][clean_image.name] = image_path

    if skipped:
        print("\nSkipped images with missing variants:")
        for image_name, missing in skipped:
            print(f"{image_name}:")
            for path in missing:
                print(f"  {path}")

    if not selected_clean:
        raise FileNotFoundError("No complete clean/rain image sets were found.")

    return selected_clean, by_version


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
    by_version: dict[str, dict[str, Path]],
    render_root: Path,
    device: str,
) -> dict[str, dict[str, Path]]:
    outputs: dict[str, dict[str, Path]] = {}

    for version in VERSION_ORDER:
        source_dir = version_dirs(args)[version]
        run_name = f"yolov5_{version}"
        run_dir = render_root / run_name
        cmd = [
            sys.executable,
            str(args.yolov5_dir / "detect.py"),
            "--weights",
            str(args.weights_dir / "Yolov5_best.pt"),
            "--source",
            str(source_dir),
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
        run_command(cmd, f"YOLOv5 inference: {version}")
        outputs[version] = {
            image_name: rendered_path_for(run_dir, image_path)
            for image_name, image_path in by_version[version].items()
        }

    return outputs


def run_yolov8(
    args: argparse.Namespace,
    by_version: dict[str, dict[str, Path]],
    render_root: Path,
    device: str,
) -> dict[str, dict[str, Path]]:
    import cv2
    from ultralytics import YOLO

    print("\n========== YOLOv8 inference ==========")
    model = YOLO(str(args.weights_dir / "Yolov8_best.pt"))
    outputs: dict[str, dict[str, Path]] = {}

    for version in VERSION_ORDER:
        out_dir = render_root / "yolov8" / version
        out_dir.mkdir(parents=True, exist_ok=True)
        outputs[version] = {}

        for image_name, image_path in by_version[version].items():
            print(f"{version}: {image_name}")
            results = model.predict(
                source=str(image_path),
                imgsz=args.imgsz,
                conf=args.conf_thres,
                verbose=False,
                device=yolo_device_arg(device),
            )
            out_path = out_dir / image_name
            cv2.imwrite(str(out_path), results[0].plot())
            outputs[version][image_name] = out_path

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
    by_version: dict[str, dict[str, Path]],
    render_root: Path,
    device: str,
    model_label: str,
    model_key: str,
    weight_name: str,
) -> dict[str, dict[str, Path]]:
    import cv2
    from detectron2.data import MetadataCatalog
    from detectron2.engine import DefaultPredictor
    from detectron2.utils.visualizer import Visualizer

    print(f"\n========== {model_label} inference ==========")
    model_root = render_root / model_key
    model_root.mkdir(parents=True, exist_ok=True)
    cfg = build_detectron_cfg(
        model_key,
        args.weights_dir / weight_name,
        model_root,
        device,
        args.conf_thres,
    )
    predictor = DefaultPredictor(cfg)
    metadata = MetadataCatalog.get(f"uavd_cbra_{model_key}_rain_metadata")
    metadata.thing_classes = CLASS_NAMES
    outputs: dict[str, dict[str, Path]] = {}

    for version in VERSION_ORDER:
        out_dir = model_root / version
        out_dir.mkdir(parents=True, exist_ok=True)
        outputs[version] = {}

        for image_name, image_path in by_version[version].items():
            print(f"{version}: {image_name}")
            img = cv2.imread(str(image_path))
            if img is None:
                raise RuntimeError(f"Could not read image: {image_path}")

            prediction = predictor(img)
            visualizer = Visualizer(img[:, :, ::-1], metadata=metadata, scale=1.0)
            rendered = visualizer.draw_instance_predictions(
                prediction["instances"].to("cpu")
            ).get_image()[:, :, ::-1]
            out_path = out_dir / image_name
            cv2.imwrite(str(out_path), rendered)
            outputs[version][image_name] = out_path

    return outputs


def cv2_get_text_size(text: str, font: int, scale: float, thickness: int) -> tuple[int, int]:
    import cv2

    size, _ = cv2.getTextSize(text, font, scale, thickness)
    return size


def fit_text_scale(text: str, width: int, font: int, thickness: int, max_scale: float) -> float:
    scale = max_scale
    while scale > 0.35:
        text_width = cv2_get_text_size(text, font, scale, thickness)[0]
        if text_width <= width - 18:
            return scale
        scale -= 0.05
    return scale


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


def safe_stem(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")
    return slug or "image"


def make_rain_grid(
    image_name: str,
    model_outputs: dict[str, dict[str, dict[str, Path]]],
    output_path: Path,
    cell_width: int,
    cell_height: int,
) -> None:
    import cv2
    import numpy as np

    rows = []
    for version in VERSION_ORDER:
        cells = []
        for model_name in MODEL_ORDER:
            label = f"{VERSION_LABELS[version]} | {model_name}"
            cells.append(
                make_cell(
                    model_outputs[model_name][version][image_name],
                    label,
                    cell_width,
                    cell_height,
                )
            )
        rows.append(np.hstack(cells))

    grid = np.vstack(rows)
    cv2.imwrite(str(output_path), grid)


def write_grid_index(index_rows: list[dict[str, str]], output_dir: Path) -> None:
    csv_path = output_dir / "rain_grid_index.csv"
    json_path = output_dir / "rain_grid_index.json"

    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image", "grid_path"])
        writer.writeheader()
        writer.writerows(index_rows)

    json_path.write_text(json.dumps(index_rows, indent=2))
    print(f"\nSaved grid index: {csv_path}")
    print(f"Saved grid index: {json_path}")


def main() -> None:
    args = parse_args()
    args.project_root = args.project_root.resolve()
    args.clean_dir = args.clean_dir.resolve()
    args.rain_root = args.rain_root.resolve()
    args.weights_dir = args.weights_dir.resolve()
    args.yolov5_dir = args.yolov5_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dirs = version_dirs(args)
    assert_paths(
        [
            dirs["clean"],
            dirs["drizzle"],
            dirs["heavy"],
            dirs["torrential"],
            args.weights_dir / "Yolov5_best.pt",
            args.weights_dir / "Yolov8_best.pt",
            args.weights_dir / "Faster_model_final.pth",
            args.weights_dir / "Retina_model_final.pth",
            args.yolov5_dir / "detect.py",
        ]
    )

    clean_images, by_version = collect_image_sets(args)
    device = resolve_device(args.device)
    print(f"Using device: {device}")
    print(f"Complete image sets: {len(clean_images)}")

    render_root = args.output_dir / "rendered"
    render_root.mkdir(parents=True, exist_ok=True)

    model_outputs = {
        "YOLOv5m": run_yolov5(args, by_version, render_root, device),
        "YOLOv8m": run_yolov8(args, by_version, render_root, device),
        "Faster R-CNN": run_detectron(
            args,
            by_version,
            render_root,
            device,
            "Faster R-CNN",
            "faster_rcnn",
            "Faster_model_final.pth",
        ),
        "RetinaNet": run_detectron(
            args,
            by_version,
            render_root,
            device,
            "RetinaNet",
            "retinanet",
            "Retina_model_final.pth",
        ),
    }

    manifest = {
        model: {
            version: {name: str(path) for name, path in version_outputs.items()}
            for version, version_outputs in outputs.items()
        }
        for model, outputs in model_outputs.items()
    }
    (args.output_dir / "rendered_outputs_manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )

    grids_dir = args.output_dir / "grids"
    grids_dir.mkdir(parents=True, exist_ok=True)
    index_rows: list[dict[str, str]] = []

    for clean_image in clean_images:
        grid_path = grids_dir / f"{safe_stem(clean_image.stem)}_rain_grid_4x4.jpg"
        make_rain_grid(
            clean_image.name,
            model_outputs,
            grid_path,
            args.cell_width,
            args.cell_height,
        )
        index_rows.append({"image": clean_image.name, "grid_path": str(grid_path)})
        print(f"Saved grid: {grid_path}")

    write_grid_index(index_rows, args.output_dir)


if __name__ == "__main__":
    main()
