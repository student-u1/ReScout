#!/usr/bin/env python3
"""Export ReScout predictions and qualitative panels for BraTS2023."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.ndimage import binary_erosion, distance_transform_edt


MODALITIES = ("FLAIR", "T1ce", "T1", "T2")
TABLE_PATTERNS = (
    ("C1", "T2", (0, 0, 0, 1)),
    ("C2", "T1ce", (0, 1, 0, 0)),
    ("C3", "T1", (0, 0, 1, 0)),
    ("C4", "FLAIR", (1, 0, 0, 0)),
    ("C5", "T1ce-T2", (0, 1, 0, 1)),
    ("C6", "T1ce-T1", (0, 1, 1, 0)),
    ("C7", "FLAIR-T1", (1, 0, 1, 0)),
    ("C8", "T1-T2", (0, 0, 1, 1)),
    ("C9", "FLAIR-T2", (1, 0, 0, 1)),
    ("C10", "FLAIR-T1ce", (1, 1, 0, 0)),
    ("C11", "FLAIR-T1ce-T1", (1, 1, 1, 0)),
    ("C12", "FLAIR-T1-T2", (1, 0, 1, 1)),
    ("C13", "FLAIR-T1ce-T2", (1, 1, 0, 1)),
    ("C14", "T1ce-T1-T2", (0, 1, 1, 1)),
    ("C15", "ALL", (1, 1, 1, 1)),
)
METRICS = ("dice_wt", "dice_tc", "dice_et", "hd95_wt", "hd95_tc", "hd95_et")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-dir", type=Path, required=True)
    parser.add_argument("--data-parent", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--pretrain-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-name", default="ReScout")
    parser.add_argument("--crop-size", type=int, default=96)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--et-threshold", type=int, default=500)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--patterns", default="all")
    parser.add_argument("--roi-size", type=int, default=32)
    parser.add_argument("--roi-initial", type=int, default=2)
    parser.add_argument("--roi-rescue", type=int, default=2)
    parser.add_argument("--roi-routing", default="scout")
    parser.add_argument("--export-visuals", action="store_true")
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--model-label", default="Prediction")
    return parser.parse_args()


def dice_score(prediction: np.ndarray, target: np.ndarray) -> float:
    pred_count, target_count = int(prediction.sum()), int(target.sum())
    if pred_count == 0 and target_count == 0:
        return 1.0
    if pred_count == 0 or target_count == 0:
        return 0.0
    intersection = int(np.logical_and(prediction, target).sum())
    return 2.0 * intersection / float(pred_count + target_count)


def hd95_score(prediction: np.ndarray, target: np.ndarray) -> float:
    pred_count, target_count = int(prediction.sum()), int(target.sum())
    if pred_count == 0 and target_count == 0:
        return 0.0
    if pred_count == 0 or target_count == 0:
        return math.sqrt(sum((size - 1) ** 2 for size in prediction.shape))
    structure = np.ones((3, 3, 3), dtype=bool)
    pred_surface = np.logical_xor(
        prediction, binary_erosion(prediction, structure=structure, border_value=0)
    )
    target_surface = np.logical_xor(
        target, binary_erosion(target, structure=structure, border_value=0)
    )
    distance_to_target = distance_transform_edt(~target_surface)
    distance_to_pred = distance_transform_edt(~pred_surface)
    distances = np.concatenate(
        (distance_to_target[pred_surface], distance_to_pred[target_surface])
    )
    return float(np.percentile(distances, 95))


def region_masks(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return labels > 0, np.logical_or(labels == 1, labels == 3), labels == 3


def select_patterns(value: str):
    if value.lower() == "all":
        return list(TABLE_PATTERNS)
    requested = {item.strip().upper() for item in value.split(",") if item.strip()}
    selected = [item for item in TABLE_PATTERNS if item[0] in requested]
    found = {item[0] for item in selected}
    if found != requested:
        raise ValueError(f"Unknown patterns: {sorted(requested - found)}")
    return selected


def completed_jobs(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as stream:
        return {(row["case"], row["pattern"]) for row in csv.DictReader(stream)}


def write_summary(per_case_path: Path, summary_path: Path) -> None:
    with per_case_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row["pattern"], []).append(row)
    pattern_means: list[list[float]] = []
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("pattern", "modalities", "n", *METRICS))
        for pattern, modalities, _mask in TABLE_PATTERNS:
            values = grouped.get(pattern, [])
            if not values:
                continue
            means = [float(np.mean([float(row[key]) for row in values])) for key in METRICS]
            pattern_means.append(means)
            writer.writerow((pattern, modalities, len(values), *means))
        if pattern_means:
            writer.writerow(
                ("Avg", "equal-pattern-average", "", *np.mean(pattern_means, axis=0).tolist())
            )


def normalize_slice(image: np.ndarray) -> np.ndarray:
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        return np.zeros(image.shape, dtype=np.uint8)
    low, high = np.percentile(finite, (1.0, 99.0))
    if high <= low:
        return np.zeros(image.shape, dtype=np.uint8)
    normalized = np.clip((image - low) / (high - low), 0.0, 1.0)
    return np.round(normalized * 255.0).astype(np.uint8)


def label_rgb(labels: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*labels.shape, 3), dtype=np.uint8)
    rgb[labels == 1] = (255, 45, 45)
    rgb[labels == 2] = (255, 210, 31)
    rgb[labels == 3] = (24, 208, 91)
    return rgb


def panel_tile(array: np.ndarray, title: str, size: int = 240, nearest: bool = False) -> Image.Image:
    if array.ndim == 2:
        image = Image.fromarray(array, mode="L").convert("RGB")
    else:
        image = Image.fromarray(array, mode="RGB")
    resampling = Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR
    image = ImageOps.contain(image, (size, size), method=resampling)
    tile = Image.new("RGB", (size, size + 28), (18, 25, 35))
    tile.paste(image, ((size - image.width) // 2, 28 + (size - image.height) // 2))
    draw = ImageDraw.Draw(tile)
    font = ImageFont.load_default()
    box = draw.textbbox((0, 0), title, font=font)
    draw.text(((size - (box[2] - box[0])) // 2, 8), title, fill="white", font=font)
    return tile


def save_panel(
    path: Path,
    volume: np.ndarray,
    prediction: np.ndarray,
    target: np.ndarray,
    mask_values: tuple[int, ...],
    slice_index: int,
    model_label: str,
) -> None:
    available = [index for index, enabled in enumerate(mask_values) if enabled]
    columns = max(2, len(available))
    tile_w, tile_h = 240, 268
    canvas = Image.new("RGB", (columns * tile_w, 2 * tile_h), (18, 25, 35))
    for column, modality_index in enumerate(available):
        image = normalize_slice(volume[modality_index, :, :, slice_index])
        canvas.paste(panel_tile(image, MODALITIES[modality_index]), (column * tile_w, 0))
    pred_column = max(0, columns - 2)
    gt_column = columns - 1
    canvas.paste(
        panel_tile(label_rgb(prediction[:, :, slice_index]), model_label, nearest=True),
        (pred_column * tile_w, tile_h),
    )
    canvas.paste(
        panel_tile(label_rgb(target[:, :, slice_index]), "GT", nearest=True),
        (gt_column * tile_w, tile_h),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.png")
    canvas.save(temporary, format="PNG", optimize=True)
    os.replace(temporary, path)


def atomic_save_npy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.npy")
    np.save(temporary, value)
    os.replace(temporary, path)


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not 0.0 <= args.overlap < 1.0:
        raise ValueError("overlap must be in [0, 1)")
    for path in (args.official_dir, args.checkpoint, args.pretrain_checkpoint):
        if not path.exists():
            raise FileNotFoundError(path)

    sys.path.insert(0, str(args.official_dir.resolve()))
    from models import get_model  # pylint: disable=import-outside-toplevel
    from source.config import TrainingConfig  # pylint: disable=import-outside-toplevel
    from source.core import sliding_window_inference  # pylint: disable=import-outside-toplevel
    from source.dataset import setup_dataloader  # pylint: disable=import-outside-toplevel
    from source.utils.runtime import (  # pylint: disable=import-outside-toplevel
        load_model_state_dict_compat,
        set_model_is_training,
    )

    device = torch.device("cuda:0")
    config = TrainingConfig(
        data_path=str(args.data_parent), dataset_name="BRATS2023", split_type="Normal",
        batch_size=1, crop_size=args.crop_size, num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0, prefetch_factor=2, seed=40,
        model_name=args.model_name, num_classes=4, compile=False,
    )
    _train_loader, _val_loader, test_loader = setup_dataloader(config)
    if args.max_cases > 0:
        test_loader.dataset.names = test_loader.dataset.names[:args.max_cases]
        test_loader.dataset.volpaths = test_loader.dataset.volpaths[:args.max_cases]
        test_loader.dataset.segpaths = test_loader.dataset.segpaths[:args.max_cases]

    model_class = get_model(args.model_name)
    model_kwargs = dict(
        num_modals=4, num_classes=4, layer_decay=0.75,
        encoder_name="UniEncoder", pretrained_path=str(args.pretrain_checkpoint),
    )
    if args.model_name.lower().startswith("rescout"):
        model_kwargs.update(
            roi_size=args.roi_size,
            roi_initial=args.roi_initial,
            roi_rescue=args.roi_rescue,
            roi_routing=args.roi_routing,
        )
    model = model_class(**model_kwargs)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    load_model_state_dict_compat(model, checkpoint["model_state_dict"])
    model.to(device).eval()
    set_model_is_training(model, False)

    patterns = select_patterns(args.patterns)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_case_path = args.output_dir / "test_per_case.csv"
    summary_path = args.output_dir / "test_summary.csv"
    done = completed_jobs(per_case_path)
    write_header = not per_case_path.exists()
    total = len(test_loader.dataset) * len(patterns)
    job = 0

    with per_case_path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        if write_header:
            writer.writerow(("case", "pattern", "modalities", *METRICS, "et_voxels_before", "seconds"))

        for pattern, modalities, mask_values in patterns:
            mask = torch.tensor(mask_values, dtype=torch.bool, device=device).unsqueeze(0)
            folder = modalities.replace("-", "_")
            for inputs, targets, _random_mask, names in test_loader:
                case_id = names[0]
                job += 1
                png_path = args.output_dir / "png" / folder / f"{case_id}.png"
                npy_path = args.output_dir / "npy" / folder / f"{case_id}_pred.npy"
                metadata_path = args.output_dir / "metadata" / folder / f"{case_id}.json"
                assets_ok = (not args.export_visuals or png_path.exists()) and (
                    not args.save_predictions or npy_path.exists()
                )
                if (case_id, pattern) in done and assets_ok:
                    print(f"[{job}/{total}] skip {case_id} {pattern}", flush=True)
                    continue
                started = time.perf_counter()
                volume = inputs[0].numpy().astype(np.float32, copy=False)
                inputs = inputs.to(device, non_blocking=True)
                target = torch.argmax(targets, dim=1)[0].numpy().astype(np.uint8)
                with torch.inference_mode():
                    prediction = sliding_window_inference(
                        model=model, inputs=inputs, num_classes=4,
                        crop_size=args.crop_size, overlap=args.overlap, masks=mask,
                    )[0].cpu().numpy().astype(np.uint8)

                et_voxels = int((prediction == 3).sum())
                if args.et_threshold > 0 and et_voxels < args.et_threshold:
                    prediction[prediction == 3] = 1
                pred_regions = region_masks(prediction)
                target_regions = region_masks(target)
                dice = [dice_score(pred, truth) for pred, truth in zip(pred_regions, target_regions)]
                hd95 = [hd95_score(pred, truth) for pred, truth in zip(pred_regions, target_regions)]
                elapsed = time.perf_counter() - started
                slice_index = int(np.argmax((target > 0).sum(axis=(0, 1))))
                if args.save_predictions:
                    atomic_save_npy(npy_path, prediction)
                if args.export_visuals:
                    save_panel(
                        png_path, volume, prediction, target, mask_values,
                        slice_index, args.model_label,
                    )
                if args.export_visuals or args.save_predictions:
                    metadata_path.parent.mkdir(parents=True, exist_ok=True)
                    metadata_path.write_text(
                        json.dumps(
                            {
                                "case": case_id,
                                "pattern": pattern,
                                "modalities": modalities.split("-"),
                                "slice_index": slice_index,
                                "dice": dict(zip(("WT", "TC", "ET"), dice)),
                                "hd95": dict(zip(("WT", "TC", "ET"), hd95)),
                                "et_voxels_before_postprocessing": et_voxels,
                                "prediction": str(npy_path) if args.save_predictions else None,
                                "visual": str(png_path) if args.export_visuals else None,
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                writer.writerow((case_id, pattern, modalities, *dice, *hd95, et_voxels, elapsed))
                stream.flush()
                done.add((case_id, pattern))
                print(
                    f"[{job}/{total}] {case_id} {pattern} "
                    f"DSC={dice[0]:.4f}/{dice[1]:.4f}/{dice[2]:.4f} "
                    f"HD95={hd95[0]:.2f}/{hd95[1]:.2f}/{hd95[2]:.2f} sec={elapsed:.1f}",
                    flush=True,
                )

    write_summary(per_case_path, summary_path)
    print(f"Completed: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
