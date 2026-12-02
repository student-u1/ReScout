#!/usr/bin/env python3
"""Profile ReScout parameters, forward FLOPs, latency and peak memory."""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode


PATTERNS = (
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--pretrain-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--crop-size", type=int, default=96)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--patterns", default="all")
    parser.add_argument("--roi-size", type=int, default=32)
    parser.add_argument("--roi-initial", type=int, default=2)
    parser.add_argument("--roi-rescue", type=int, default=2)
    parser.add_argument("--roi-routing", default="scout")
    return parser.parse_args()


def selected_patterns(value: str):
    if value.lower() == "all":
        return list(PATTERNS)
    requested = {part.strip().upper() for part in value.split(",") if part.strip()}
    result = [row for row in PATTERNS if row[0] in requested]
    found = {row[0] for row in result}
    if found != requested:
        raise ValueError(f"Unknown patterns: {sorted(requested - found)}")
    return result


def synchronize() -> None:
    torch.cuda.synchronize()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    for path in (args.official_dir, args.checkpoint, args.pretrain_checkpoint):
        if not path.exists():
            raise FileNotFoundError(path)

    sys.path.insert(0, str(args.official_dir.resolve()))
    from models import get_model  # pylint: disable=import-outside-toplevel
    from source.utils.runtime import (  # pylint: disable=import-outside-toplevel
        load_model_state_dict_compat,
        set_model_is_training,
    )

    device = torch.device("cuda:0")
    model_class = get_model("ReScout")
    model = model_class(
        num_modals=4,
        num_classes=4,
        layer_decay=0.75,
        encoder_name="UniEncoder",
        pretrained_path=str(args.pretrain_checkpoint),
        roi_size=args.roi_size,
        roi_initial=args.roi_initial,
        roi_rescue=args.roi_rescue,
        roi_routing=args.roi_routing,
    )
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    load_model_state_dict_compat(model, checkpoint["model_state_dict"])
    model.to(device).eval()
    set_model_is_training(model, False)

    total_params = sum(parameter.numel() for parameter in model.parameters())
    trainable_params = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    crop = int(args.crop_size)
    generator = torch.Generator(device=device).manual_seed(40)
    inputs = torch.randn((1, 4, crop, crop, crop), device=device, generator=generator)
    rows = []

    for pattern, modalities, values in selected_patterns(args.patterns):
        mask = torch.tensor(values, dtype=torch.bool, device=device).unsqueeze(0)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(args.warmup):
                _ = model(inputs, mask)
        synchronize()

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            with FlopCounterMode(display=False) as counter:
                output = model(inputs, mask)
        synchronize()
        flops = int(counter.get_total_flops())

        torch.cuda.reset_peak_memory_stats(device)
        timings_ms = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(args.repetitions):
                synchronize()
                start = time.perf_counter()
                output = model(inputs, mask)
                synchronize()
                timings_ms.append((time.perf_counter() - start) * 1000.0)

        peak_bytes = int(torch.cuda.max_memory_allocated(device))
        row = {
            "pattern": pattern,
            "modalities": modalities,
            "input_shape": list(inputs.shape),
            "output_shape": list(output.shape),
            "flops": flops,
            "gflops": flops / 1e9,
            "tflops": flops / 1e12,
            "latency_mean_ms": statistics.mean(timings_ms),
            "latency_median_ms": statistics.median(timings_ms),
            "peak_memory_gib": peak_bytes / 1024**3,
        }
        rows.append(row)
        print(
            f"{pattern:>3s} {modalities:<18s} "
            f"FLOPs={row['gflops']:.3f}G latency={row['latency_mean_ms']:.2f}ms "
            f"peak={row['peak_memory_gib']:.3f}GiB",
            flush=True,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "rescout_flops.csv"
    json_path = args.output_dir / "rescout_flops.json"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        fieldnames = (
            "pattern", "modalities", "input_shape", "output_shape", "flops", "gflops",
            "tflops", "latency_mean_ms", "latency_median_ms", "peak_memory_gib",
        )
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    payload = {
        "definition": "forward-pass FLOPs for one [1,4,96,96,96] patch; one fused multiply-add follows PyTorch FlopCounterMode convention",
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(device),
        "checkpoint": str(args.checkpoint),
        "parameters": total_params,
        "trainable_parameters": trainable_params,
        "patterns": rows,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Parameters: {total_params:,} ({total_params / 1e6:.3f}M)")
    print(f"Saved: {csv_path}")
    print(f"Saved: {json_path}")


if __name__ == "__main__":
    main()
