"""Read the fixed samples as cached TF++ features, ego actions, and future semantics."""
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from method.full_diffusion2.snapshot import retry_read
from method.full_diffusionv8.legacy import module


motion_targets = module("data").motion_targets


class CachedWorldDataset(Dataset):
    def __init__(self, directory, split, *, include_feature_targets=True):
        directory = Path(directory)
        self.manifest = json.loads((directory / "manifest.json").read_text())
        self.routes = json.loads((directory / "routes.json").read_text())
        self.rows = np.load(directory / f"{split}.npy", allow_pickle=False)
        self.feature_valid = None
        if include_feature_targets:
            self.feature_valid = np.load(directory / f"{split}_world_mask.npy", allow_pickle=False)
            if self.feature_valid.shape != (len(self.rows), 6) or self.feature_valid.dtype != np.bool_:
                raise ValueError(f"Invalid feature mask: {split}")
        self.source = Path(self.manifest["source_index"])
        self.cache = Path(self.manifest["teacher_cache"])
        self.data_root = Path(self.manifest["data_root"])

    def __len__(self):
        return len(self.rows)

    @lru_cache(maxsize=24)
    def metadata(self, route):
        path = self.source / "metadata" / f"{route:05}.npz"

        def load():
            with np.load(path, allow_pickle=False) as raw:
                return raw["frames"], raw["poses"], raw["speed"]

        return retry_read(load, str(path))

    @lru_cache(maxsize=64)
    def feature(self, route, frame):
        path = self.cache / self.routes[route] / f"{frame:04}.npy"
        raw = retry_read(lambda: np.load(path, allow_pickle=False), str(path))
        if raw.shape != (64, 64, 64) or raw.dtype != np.uint16:
            raise ValueError(f"Invalid cached TF++ feature: {path}")
        return torch.from_numpy(raw).view(torch.bfloat16)

    @lru_cache(maxsize=64)
    def semantic(self, route, frame):
        path = self.data_root / self.routes[route] / "bev_semantics" / f"{frame:04}.png"
        raw = retry_read(path.read_bytes, str(path))
        labels = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if labels is None or labels.shape != (256, 256) or labels.dtype != np.uint8 or labels.max() > 10:
            raise ValueError(f"Invalid Garage semantic labels: {path}")
        return torch.from_numpy(labels)

    def __getitem__(self, index):
        route, anchor, frame = map(int, self.rows[index])
        frames, poses, speeds = self.metadata(route)
        if anchor < 2 or not np.array_equal(frames[anchor - 2:anchor + 13], np.arange(frame - 2, frame + 13)):
            raise ValueError(f"Discontinuous physical frames at route {route}, frame {frame}")
        delta, _, relative, slots = motion_targets(poses, anchor)
        physical = [int(value) for value in frames[slots]]
        batch = {
            "history_bev": torch.stack([self.feature(route, frame) for frame in physical[:3]]),
            "history_poses": torch.from_numpy(relative[:3]),
            "temporal_delta": torch.from_numpy(delta),
            "speed": torch.tensor(speeds[anchor], dtype=torch.float32),
            "world_target_poses": torch.from_numpy(relative[3:]),
            "future_semantic_bev": torch.stack([self.semantic(route, frame) for frame in physical[3:]]),
            "route_id": route,
        }
        if self.feature_valid is not None:
            target_valid = self.feature_valid[index]
            future = torch.zeros(6, 64, 64, 64, dtype=torch.bfloat16)
            for horizon in np.flatnonzero(target_valid):
                future[horizon] = self.feature(route, physical[horizon + 3])
            batch["world_target_bev"] = future
            batch["world_target_valid"] = torch.from_numpy(target_valid.copy())
        return batch
