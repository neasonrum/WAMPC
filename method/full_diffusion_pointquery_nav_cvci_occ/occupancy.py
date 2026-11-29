"""Decode expert-action BEV forecasts with the frozen TF++ semantic head."""

import torch
from torch import nn
from torch.nn import functional as F

from method.full_diffusionv8.world_geometry import metric_grid


CLASS_COUNT = 11
IGNORE_INDEX = -100
BEV_EXTENT_M = 32.0
SEMANTIC_EXTENT_M = 64.0


def validation_occupancy(confusion, ce_sum):
    valid_cells = int(confusion.sum())
    if not valid_cells:
        raise RuntimeError("No valid semantic cells in the fixed validation set")

    def ious(matrix):
        correct = matrix.diag()
        union = matrix.sum(0) + matrix.sum(1) - correct
        iou = (correct[union > 0] / union[union > 0]).mean()
        return {
            "miou": float(iou) if bool((union > 0).any()) else None,
            "vehicle_iou": float(correct[9] / union[9]) if union[9] else None,
            "pedestrian_iou": float(correct[10] / union[10]) if union[10] else None,
        }

    return {
        "cross_entropy": float(ce_sum) / valid_cells, "valid_cells": valid_cells,
        **ious(confusion.sum(0)),
        "by_horizon": [
            {"seconds": (index + 1) * 0.5, "valid_cells": int(matrix.sum()), **ious(matrix)}
            for index, matrix in enumerate(confusion)
        ],
    }


class FutureOccupancy(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        state = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
        with torch.random.fork_rng(devices=[]):
            self.decoder = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, CLASS_COUNT, 1))
        self.decoder.load_state_dict({
            name: state[f"bev_semantic_decoder.{name}"] for name in self.decoder.state_dict()
        }, strict=True)
        visibility = state["valid_bev_pixels"].detach().float()
        if visibility.shape != (1, 1, 256, 256) or not torch.all((visibility == 0) | (visibility == 1)):
            raise ValueError("Expected the binary TF++ visibility mask")
        self.register_buffer("visibility", visibility, persistent=False)
        self.decoder.requires_grad_(False)

    @torch.no_grad()
    def targets(self, labels, future_pose, feature_coverage, valid_horizon):
        batch, horizons = labels.shape[:2]
        with torch.autocast(device_type=labels.device.type, enabled=False):
            pose = future_pose.flatten(0, 1).float()
            grid = metric_grid(labels.device, extent=BEV_EXTENT_M)[None] - pose[:, None, None, :2]
            cosine = pose[:, 2, None, None].cos()
            sine = pose[:, 2, None, None].sin()
            x, y = grid.unbind(-1)
            source = torch.stack((cosine * x + sine * y, -sine * x + cosine * y), dim=-1)
            label_maps = labels.flatten(0, 1).unsqueeze(1).float()
            targets = F.grid_sample(label_maps, source / SEMANTIC_EXTENT_M,
                                    mode="nearest", align_corners=False)[:, 0].long()
            visible = F.grid_sample(self.visibility.expand(len(pose), -1, -1, -1), source / BEV_EXTENT_M,
                                    mode="nearest", align_corners=False)[:, 0].bool()
            covered = (source.abs() <= SEMANTIC_EXTENT_M - 0.25).all(-1)
        # Source-frame support follows the pose even when future features are unavailable.
        if feature_coverage is None:
            feature_limit = BEV_EXTENT_M - BEV_EXTENT_M / source.shape[1]
            valid_bev = (source.abs() <= feature_limit + 1e-5).all(-1)
        else:
            valid_bev = feature_coverage.flatten(0, 1)[:, 0]
        valid = visible & covered & valid_bev
        valid &= valid_horizon.flatten()[:, None, None]
        return targets.masked_fill(~valid, IGNORE_INDEX).unflatten(0, (batch, horizons))

    def forward(self, prediction, batch, feature_coverage, valid_horizon, measure=False):
        target = self.targets(batch["future_semantic_bev"], batch["world_target_poses"],
                              feature_coverage, valid_horizon)
        with torch.autocast(device_type=prediction.device.type, dtype=torch.bfloat16, enabled=prediction.is_cuda):
            logits = self.decoder(prediction.flatten(0, 1))
        supervised = target != IGNORE_INDEX
        count = supervised.sum()
        ce = F.cross_entropy(logits.float(), target.flatten(0, 1), ignore_index=IGNORE_INDEX, reduction="sum")
        result = {"occ_ce": ce / count.clamp_min(1), "occ_valid_cells": count}
        if measure:
            with torch.no_grad():
                predicted = logits.argmax(1).reshape_as(target)
                offset = torch.arange(target.shape[1], device=target.device)[None, :, None, None]
                keys = offset * CLASS_COUNT**2 + target * CLASS_COUNT + predicted
                result["occ_confusion"] = torch.bincount(
                    keys[supervised], minlength=target.shape[1] * CLASS_COUNT**2,
                ).reshape(-1, CLASS_COUNT, CLASS_COUNT)
        return result
