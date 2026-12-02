# ReScout

ReScout is a 3D brain-tumor segmentation model for incomplete multi-modal MRI. It combines representation-before-fusion encoding with region-aware initial proposals and scout-guided rescue regions.

This repository contains the model, independent stage-1 pretraining, stage-2 training, 15-pattern BraTS evaluation (DSC and HD95), qualitative export, and parameter/FLOP profiling. Dataset files and checkpoints are intentionally not distributed.

## Repository layout

```text
models/                 ReScout and backbone modules
pretrain_models/        stage-1 UniEncoder
source/                 data loading, losses, training, inference, metrics
scripts/                reproducible shell entry points and preprocessing
tools/evaluate.py       DSC/HD95 evaluation for all 15 modality subsets
tools/export_visuals.py qualitative PNG/NPY export
tools/profile_complexity.py parameters, FLOPs, latency, and memory
tests/                  region-routing unit tests
```

## Environment

The reference run used Python 3.10, PyTorch 2.6, CUDA 12.4, and an NVIDIA RTX 3090. Install a PyTorch build appropriate for your CUDA driver first, then install the remaining packages:

```bash
conda create -n rescout python=3.10 -y
conda activate rescout
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

`torch.compile` is optional and disabled in the supplied scripts for portability.

## Data

Download BraTS 2023 from its official provider and accept its terms. This repository does not redistribute BraTS data. Convert the data with:

```bash
python scripts/prepare_brats2023.py \
  --raw-dir /path/to/raw/BraTS2023 \
  --out-dir /path/to/data/BRATS2023
```

The expected structure is:

```text
DATA_ROOT/
└── BRATS2023/
    ├── vol/       # <case>_vol.npy, shape [H,W,D,4]
    ├── seg/       # <case>_seg.npy, labels 0,1,2,3
    ├── train.txt
    ├── val.txt
    └── test.txt
```

The modality order is FLAIR, T1ce, T1, T2.

## Reproduce the 600-epoch protocol

Set paths once:

```bash
export DATA_ROOT=/path/to/data
export OUTPUT_ROOT=/path/to/experiments
export CUDA_VISIBLE_DEVICES=0
```

Stage 1 trains the UniEncoder independently; no external pretrained weights are required:

```bash
bash scripts/pretrain.sh
```

Stage 2 loads the stage-1 checkpoint and trains ReScout:

```bash
export PRETRAIN_CKPT="$OUTPUT_ROOT/pretrain/BRATS2023-40-Normal/UniEncoder/ema_best_checkpoint.pth"
bash scripts/train.sh
```

The reference protocol uses seed 40, crop size 96, 600 epochs, 250 optimizer updates per epoch, BF16, batch size 1 with four-step gradient accumulation, AdamW, base learning rate `3e-4`, layer decay `0.75`, and all 15 non-empty modality subsets. ReScout uses ROI size 32, two initial regions, two rescue regions, scout routing, and loss weights 0.5/0.25/0.2.

To resume, set `RESUME_CKPT` before running `scripts/train.sh`:

```bash
export RESUME_CKPT=/path/to/checkpoint.pth
bash scripts/train.sh
```

## Evaluation

Evaluate all 15 modality combinations with DSC and HD95:

```bash
export FINETUNE_CKPT=/path/to/best_checkpoint.pth
bash scripts/evaluate.sh
```

The output directory contains `test_per_case.csv` and `test_summary.csv`. HD95 is reported in voxel units because the processed arrays do not retain physical spacing. For millimetres, preserve voxel spacing during preprocessing and pass it to the distance transform.

## Qualitative results

```bash
bash scripts/export_visuals.sh
```

This exports one directory per modality subset, with PNG panels, NPY arrays, and metadata. Use `MAX_CASES=0` for the complete test split or a positive value for a quick check.

## Parameters and FLOPs

```bash
bash scripts/profile_complexity.sh
```

The profiler reports total/trainable parameters, forward-pass FLOPs, BF16 latency, and peak allocated memory for a `[1,4,96,96,96]` input. FLOPs follow PyTorch `FlopCounterMode`; state this convention when comparing with other papers because some tools count a multiply-add differently.

## Reproduced result

Under the local 600-epoch, seed-40 run, the selected ReScout checkpoint was epoch 599. Averaged over the 15 missing-modality patterns, the reproduced DSC was:

| WT | TC | ET (post-processed) | Mean |
|---:|---:|---:|---:|
| 90.55 | 84.54 | 75.10 | 83.40 |

These are reproduced experimental results, not claimed paper values. Exact results depend on the split, preprocessing, library versions, and checkpoint-selection rule.

## Tests

```bash
pytest -q tests
```

## Weights and citation

Add checkpoint download links and the final paper citation after the public artifact and bibliographic record are available. Do not commit BraTS data or private checkpoints to Git.

## Acknowledgements

ReScout builds on UniME and related missing-modality segmentation work. Please cite the original [UniME repository](https://github.com/Hooorace-S/UniME) and the upstream works acknowledged there when using this code.

## License status

No license has been selected for this release package. Before publishing, review `PUBLICATION_CHECKLIST.md`, verify the upstream UniME license and all third-party code obligations, then add a compatible `LICENSE` file. Without a license, GitHub visitors do not receive permission to reuse the code.
