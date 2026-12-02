"""Revisable 3D ROI experiment. Routing never receives segmentation labels.

The original four CNN encoders and ViT remain dense. Only the new high-resolution
refiner is patch-sparse; speed/memory gains over ReScout must be measured.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def to_tiles(x: torch.Tensor, size: int) -> torch.Tensor:
    b, c, d, h, w = x.shape
    if min(d, h, w) < size or any(v % size for v in (d, h, w)):
        raise ValueError(f"Volume {(d, h, w)} must be divisible by ROI size {size}.")
    return (x.reshape(b, c, d // size, size, h // size, size, w // size, size)
            .permute(0, 2, 4, 6, 1, 3, 5, 7)
            .reshape(b, -1, c, size, size, size))


def from_tiles(tiles: torch.Tensor, shape: tuple[int, int, int]) -> torch.Tensor:
    b, _, c, p, _, _ = tiles.shape
    d, h, w = shape
    return (tiles.reshape(b, d // p, h // p, w // p, c, p, p, p)
            .permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(b, c, d, h, w))


def select_tiles(score: torch.Tensor, size: int, count: int,
                 excluded: torch.Tensor | None = None) -> torch.Tensor:
    """Fixed disjoint grid: every rescue tile is outside the initial selection."""
    pooled = F.max_pool3d(score.detach().float(), size, size).flatten(1)
    available = pooled.shape[1] - (0 if excluded is None else excluded.shape[1])
    count = min(count, available)
    if count < 1:
        return torch.empty(score.shape[0], 0, dtype=torch.long, device=score.device)
    if excluded is not None:
        pooled = pooled.scatter(1, excluded, -float("inf"))
    return pooled.topk(count, dim=1, sorted=True).indices


def coverage_map(indices: torch.Tensor, shape: tuple[int, int, int],
                 size: int, dtype: torch.dtype) -> torch.Tensor:
    grid = tuple(v // size for v in shape)
    n = grid[0] * grid[1] * grid[2]
    flags = torch.zeros(indices.shape[0], n, device=indices.device, dtype=dtype)
    flags.scatter_(1, indices, 1)
    flags = flags.reshape(indices.shape[0], 1, *grid)
    return flags.repeat_interleave(size, 2).repeat_interleave(size, 3).repeat_interleave(size, 4)


class PatchRefiner(nn.Module):
    def __init__(self, classes: int, width: int = 16, halo: int = 2):
        super().__init__()
        self.halo = halo
        # Images, current class probabilities, modality-presence maps.
        self.body = nn.Sequential(
            nn.Conv3d(8 + classes, width, 3, padding=1),
            nn.GroupNorm(4, width), nn.GELU(),
            nn.Conv3d(width, width, 3, padding=1),
            nn.GroupNorm(4, width), nn.GELU(),
            nn.Conv3d(width, classes, 1),
        )
        # Small residual, but nonzero so the whole refiner gets gradients at step 1.
        nn.init.normal_(self.body[-1].weight, std=1e-3)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, images: torch.Tensor, logits: torch.Tensor,
                mask: torch.Tensor, indices: torch.Tensor, size: int) -> torch.Tensor:
        if indices.shape[1] == 0:
            return logits
        b, c, d, h, w = logits.shape
        presence = mask[:, :, None, None, None].to(images).expand(-1, -1, d, h, w)
        # Crop context halos, process patches, scatter only their central cores.
        inputs = torch.cat((images, logits.softmax(1), presence), dim=1)
        halo = self.halo
        padded = F.pad(inputs, (halo,) * 6, mode="replicate")
        windows = (padded.unfold(2, size + 2 * halo, size)
                   .unfold(3, size + 2 * halo, size)
                   .unfold(4, size + 2 * halo, size))
        gh, gw = h // size, w // size
        z = indices // (gh * gw)
        y = (indices // gw) % gh
        x = indices % gw
        batch = torch.arange(b, device=indices.device)[:, None].expand_as(indices)
        patches = windows.permute(0, 2, 3, 4, 1, 5, 6, 7)[batch, z, y, x]
        patch_shape = patches.shape
        residual = self.body(patches.reshape(-1, *patch_shape[2:]))
        if halo:
            residual = residual[:, :, halo:-halo, halo:-halo, halo:-halo]
        residual = residual.reshape(b, indices.shape[1], c, size, size, size)
        tiles = to_tiles(logits, size)
        scatter_index = indices[:, :, None, None, None, None].expand_as(residual)
        return from_tiles(tiles.scatter_add(1, scatter_index, residual), (d, h, w))


class RevisableROI(nn.Module):
    def __init__(self, feature_channels: int, classes: int, size: int = 32,
                 initial: int = 2, rescue: int = 2, width: int = 16,
                 routing: str = "scout"):
        super().__init__()
        if size < 8 or size % 4 or min(initial, rescue) < 0 or initial < 1:
            raise ValueError("ROI size must be >=8 and divisible by 4; initial>=1, rescue>=0.")
        if routing not in {"scout", "coarse", "random"}:
            raise ValueError("routing must be scout, coarse, or random")
        self.size, self.initial, self.rescue = size, initial, rescue
        self.routing = routing
        self.refiner = PatchRefiner(classes, width)
        # Global context + pooled images + probabilities + entropy + coverage + presence.
        self.scout = nn.Sequential(
            nn.Conv3d(feature_channels + 4 + classes + 1 + 1 + 4, width, 3, padding=1),
            nn.GroupNorm(4, width), nn.GELU(),
            nn.Conv3d(width, width, 3, padding=1),
            nn.GroupNorm(4, width), nn.GELU(),
            nn.Conv3d(width, 1, 1),
        )

    def forward(self, images: torch.Tensor, coarse: torch.Tensor,
                feature: torch.Tensor, mask: torch.Tensor):
        shape = tuple(images.shape[-3:])
        if min(shape) < self.size or any(s % self.size for s in shape):
            raise ValueError(f"Input {shape} must be divisible by roi_size={self.size}.")
        foreground = 1.0 - coarse.detach().float().softmax(1)[:, :1]
        initial_indices = select_tiles(foreground, self.size, self.initial)
        coverage = coverage_map(initial_indices, shape, self.size, coarse.dtype)
        initial_logits = self.refiner(images, coarse, mask, initial_indices, self.size)

        # Patrol at quarter resolution, including all regions outside initial ROIs.
        scout_shape = tuple(v // 4 for v in shape)
        probs = F.adaptive_avg_pool3d(initial_logits.detach().float().softmax(1), scout_shape)
        entropy = -(probs * probs.clamp_min(1e-7).log()).sum(1, keepdim=True)
        context = F.interpolate(feature, size=scout_shape, mode="trilinear", align_corners=False)
        pooled_images = F.adaptive_avg_pool3d(images, scout_shape)
        pooled_coverage = F.adaptive_max_pool3d(coverage, scout_shape)
        presence = mask[:, :, None, None, None].to(images).expand(-1, -1, *scout_shape)
        scout_input = torch.cat((context, pooled_images, probs.to(context), entropy.to(context),
                                 pooled_coverage.to(context), presence), dim=1)
        scout_logits = self.scout(scout_input)
        if self.routing == "scout":
            rescue_score = F.interpolate(scout_logits.detach().float().sigmoid(), size=shape,
                                         mode="trilinear", align_corners=False)
        elif self.routing == "coarse":
            rescue_score = foreground
        else:
            # Seeded stochastic ablation; not the default inference policy.
            rescue_score = torch.rand_like(foreground)
        rescue_indices = select_tiles(rescue_score, self.size, self.rescue, initial_indices)
        final_logits = self.refiner(images, initial_logits, mask, rescue_indices, self.size)
        final_coverage = coverage_map(torch.cat((initial_indices, rescue_indices), 1),
                                      shape, self.size, coarse.dtype)
        return final_logits, {
            "coarse_logits": coarse,
            "initial_logits": initial_logits,
            "scout_logits": scout_logits,
            "initial_coverage": coverage,
            "final_coverage": final_coverage,
            "initial_indices": initial_indices,
            "rescue_indices": rescue_indices,
        }


def reroi_loss(details: dict, target: torch.Tensor,
               coarse_weight: float = 0.5, initial_weight: float = 0.25,
               scout_weight: float = 0.2):
    """One-hot labels [B,C,D,H,W]; no labels are passed into routing.

    Scout target is lesion occupancy OUTSIDE the initial ROI, not uncertainty.
    Adaptive max pooling retains tiny lesions. Covered cells have zero loss.
    """
    labels = target.argmax(1)
    coarse_loss = F.cross_entropy(details["coarse_logits"].float(), labels)
    initial_loss = F.cross_entropy(details["initial_logits"].float(), labels)
    scout = details["scout_logits"].float()
    lesion = (1.0 - target[:, :1].float())
    occupancy = F.adaptive_max_pool3d(lesion, scout.shape[-3:])
    covered = F.adaptive_max_pool3d(details["initial_coverage"].float(), scout.shape[-3:])
    valid = 1.0 - covered
    positive, negative = occupancy * valid, (1.0 - occupancy) * valid
    bce = F.binary_cross_entropy_with_logits(scout, occupancy, reduction="none")
    dims = (1, 2, 3, 4)
    np_, nn_ = positive.sum(dims), negative.sum(dims)
    pos_loss = (bce * positive).sum(dims) / np_.clamp_min(1)
    neg_loss = (bce * negative).sum(dims) / nn_.clamp_min(1)
    groups = (np_ > 0).float() + (nn_ > 0).float()
    scout_loss = ((pos_loss + neg_loss) / groups.clamp_min(1)).mean()
    total = coarse_weight * coarse_loss + initial_weight * initial_loss + scout_weight * scout_loss
    with torch.no_grad():
        # Region definitions for BraTS labels after remapping 4 -> 3:
        # WT = labels {1,2,3}; TC = labels {1,3}; ET = label {3}.
        labels_map = target.argmax(1)
        wt = (labels_map > 0).float().unsqueeze(1)
        tc = ((labels_map == 1) | (labels_map == 3)).float().unsqueeze(1)
        et = (labels_map == 3).float().unsqueeze(1)

        initial_cov = details["initial_coverage"].float()
        final_cov = details["final_coverage"].float()

        def region_coverage(region: torch.Tensor, coverage: torch.Tensor):
            denom = region.sum(dims)
            nonempty = denom > 0
            ratio = (region * coverage).sum(dims) / denom.clamp_min(1)
            n = nonempty.sum().clamp_min(1)
            return (ratio * nonempty).sum() / n, nonempty

        wt_before, wt_nonempty = region_coverage(wt, initial_cov)
        wt_after, _ = region_coverage(wt, final_cov)
        tc_before, tc_nonempty = region_coverage(tc, initial_cov)
        tc_after, _ = region_coverage(tc, final_cov)
        et_before, et_nonempty = region_coverage(et, initial_cov)
        et_after, _ = region_coverage(et, final_cov)

        metrics = {
            "roi_coarse_ce": coarse_loss.detach(),
            "roi_initial_ce": initial_loss.detach(),
            "roi_scout_bce": scout_loss.detach(),
            "roi_coverage_before": wt_before,
            "roi_coverage_after": wt_after,
            "roi_coverage_WT_before": wt_before,
            "roi_coverage_WT_after": wt_after,
            "roi_coverage_TC_before": tc_before,
            "roi_coverage_TC_after": tc_after,
            "roi_coverage_ET_before": et_before,
            "roi_coverage_ET_after": et_after,
            "roi_nonempty_WT": wt_nonempty.sum().float(),
            "roi_nonempty_TC": tc_nonempty.sum().float(),
            "roi_nonempty_ET": et_nonempty.sum().float(),
            "roi_nonempty_crops": wt_nonempty.sum().float(),
            "roi_processed_fraction": final_cov.mean(),
        }
    return total, metrics
