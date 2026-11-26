"""Reuse immutable CVCI rows and verified sensor reopening from the navigation run."""
from method.full_diffusionv8.data import JointDataset as BaseDataset, collate_with_predecessors
from method.full_diffusion_pointquery_nav.recovery_data import ReopeningSnapshot
from .utils import ROOT


class JointDataset(BaseDataset):
    def __init__(self, output, config, split="train"):
        super().__init__(output, config, split)
        original = self.loader.sensor_snapshot
        original.close()
        self.loader.sensor_snapshot = ReopeningSnapshot(original.directory, ROOT / config["retained_index"])
