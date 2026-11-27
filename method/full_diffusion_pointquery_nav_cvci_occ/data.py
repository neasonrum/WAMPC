"""Read future semantic rasters for the existing fixed validation and training split."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

from method.full_diffusion2.snapshot import retry_read
from method.full_diffusion_pointquery_nav_cvci.data import JointDataset as BaseDataset


FUTURE_FRAME_OFFSETS = (2, 4, 6, 8, 10, 12)


class JointDataset(BaseDataset):
    @lru_cache(maxsize=128)
    def semantic_frame(self, route_id, frame):
        path = Path(self.manifest["data_root"]) / self.routes[route_id] / "bev_semantics" / f"{frame:04}.png"
        blob = retry_read(path.read_bytes, str(path))
        labels = cv2.imdecode(np.frombuffer(blob, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if labels is None or labels.dtype != np.uint8 or labels.shape != (256, 256) or labels.max() > 10:
            raise ValueError(f"Invalid Garage semantic BEV: {path}")
        return labels

    def __getitem__(self, index):
        example = super().__getitem__(index)
        route_id, _, frame = map(int, self.samples[index])
        frames = [self.semantic_frame(route_id, frame + offset) for offset in FUTURE_FRAME_OFFSETS]
        example["future_semantic_bev"] = torch.from_numpy(np.stack(frames))
        return example
