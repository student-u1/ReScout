"""ReScout + half-resolution global decoder + sparse revisable ROI refiner."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from models.ReScout.configs import LAYER_DECAY_DEFAULT, get_scale_spec
from models.ReScout.networks import ReScoutBackbone
from models.ReScout.reroi import RevisableROI


class ReScout(ReScoutBackbone):
    def __init__(self, num_modals=4, num_classes=4, layer_decay=LAYER_DECAY_DEFAULT,
                 encoder_name=None, pretrained_path=None, scale="Original",
                 roi_size=32, roi_initial=2, roi_rescue=2, roi_routing="scout",
                 mode="finetune", require_pretrained=True):
        if num_modals != 4:
            raise ValueError("ReScout expects FLAIR,T1ce,T1,T2 (4 channels).")
        super().__init__(scale=scale, num_classes=num_classes, num_modals=num_modals,
                         mode=mode, layer_decay=layer_decay, encoder_name=encoder_name,
                         pretrained_path=pretrained_path)
        if require_pretrained and mode != "scratch" and not self.uni_encoder._pretrained_loaded:
            raise FileNotFoundError("A matching Stage-1 checkpoint is required. Set "
                                    "--uni_encoder_checkpoint to its path (or use smoke test).")
        if require_pretrained and mode != "scratch" and (
            getattr(self.uni_encoder, "pretrained_missing_keys", []) or
            getattr(self.uni_encoder, "pretrained_skipped_keys", [])
        ):
            raise ValueError("Uni-Encoder checkpoint is incomplete or incompatible with this scale. "
                             "Use UniEncoder for ReScout; UniEncoderNano for ReScoutNano.")
        width = get_scale_spec(scale)["basic_dims"]
        # The full-resolution dense stage is replaced, not left as unused DDP parameters.
        del self.decoder_fuse.stages[2]
        self.roi = RevisableROI(width * 2, num_classes, roi_size, roi_initial,
                                roi_rescue, routing=roi_routing)
        self.input_shape = tuple(self.uni_encoder.config.crop_shape)

    def _coarse_decode(self, x1, x2, global_feature, output_shape):
        decoder = self.decoder_fuse
        feature = decoder.stage_fusion(global_feature)
        predictions = [decoder.stage_head(feature)]
        for stage, skip in zip(decoder.stages, (x2, x1)):
            if decoder.use_checkpoint and self.training:
                feature, pred = decoder._checkpoint_decoder_stage(stage, feature, skip)
            else:
                feature, pred = decoder._decoder_stage_forward(stage, feature, skip)
            predictions.append(pred)
        resized = tuple(F.interpolate(p, size=output_shape, mode="trilinear", align_corners=False)
                        for p in predictions)
        return resized[-1], feature, resized[:-1]

    def forward(self, x, mask, return_details=False):
        if tuple(x.shape[-3:]) != self.input_shape:
            raise ValueError(f"Uni-Encoder requires crop {self.input_shape}, got {tuple(x.shape[-3:])}.")
        if mask.shape != (x.shape[0], 4) or not torch.all(mask.sum(1) > 0):
            raise ValueError("mask must be [B,4] with at least one available modality per sample.")
        # Mask BEFORE every encoder: unavailable channels cannot affect any output.
        mask = mask.to(device=x.device, dtype=torch.bool)
        images = x * mask[:, :, None, None, None].to(x)
        encoders = (self.flair_encoder, self.t1ce_encoder, self.t1_encoder, self.t2_encoder)
        features = tuple(enc(images[:, i:i+1]) for i, enc in enumerate(encoders))
        auxiliary = tuple(self.regularizer(*feats) for feats in features) if self.is_training else ()
        global_feature = self.uni_encoder(images)
        if isinstance(global_feature, tuple):
            global_feature = global_feature[0]
        x1 = self.masker(torch.stack(tuple(f[1] for f in features), dim=1), mask)
        x2 = self.masker(torch.stack(tuple(f[2] for f in features), dim=1), mask)
        coarse, context, deep = self._coarse_decode(x1, x2, global_feature, x.shape[-3:])
        logits, details = self.roi(images, coarse, context, mask)
        if self.is_training:
            return logits, auxiliary, deep, details
        if return_details:
            return logits, details
        return logits


class ReScoutNano(ReScout):
    def __init__(self, **kwargs):
        kwargs.setdefault("scale", "Nano")
        super().__init__(**kwargs)
