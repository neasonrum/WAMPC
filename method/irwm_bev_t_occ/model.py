"""Preserve the BCDE feature interface while supervising its semantics."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from method.full_diffusion_pointquery_nav_cvci_occ.occupancy import FutureOccupancy
from method.full_diffusionv8.world import JointBCDE
from method.full_diffusionv8.world_network import ActionBEVWorldModel
from method.full_diffusionv8.world_geometry import align_to_anchor, path_corridor
from method.full_diffusionv8.world_loss import error_metrics, loss_components


class SemanticWorld(nn.Module):
    def __init__(self, config, teacher_path):
        super().__init__()
        if config.get("initialization") == "scratch":
            self.model = ActionBEVWorldModel(**config["model"])
        else:
            source = config["world"]
            self.model = JointBCDE(source["checkpoint"], teacher_path, source["checkpoint_sha256"]).model
        self.occupancy = FutureOccupancy(teacher_path).eval()
        self.occupancy_only = config.get("occupancy_only", False)
        self.feature_settings = config.get("feature_validation", config.get("feature_loss"))
        self.feature_weight = config.get("feature_weight", 0.)
        self.occupancy_weight = config["occupancy_weight"]

    @staticmethod
    def aligned(bev, poses):
        maps, valid = align_to_anchor(bev.flatten(0, 1), poses.flatten(0, 1))
        return maps.unflatten(0, bev.shape[:2]), valid.unflatten(0, bev.shape[:2])

    def forward(self, batch, *, measure=False, teacher_reference=False):
        with torch.no_grad():
            history, history_valid = self.aligned(batch["history_bev"], batch["history_poses"])
            action = batch["temporal_delta"]
            action_valid = torch.ones(action.shape[:2], device=action.device, dtype=torch.bool)
            coverage = None
            if measure or not self.occupancy_only:
                target, coverage = self.aligned(batch["world_target_bev"], batch["world_target_poses"])
                target_valid = batch["world_target_valid"]
                path = action.cumsum(1)
                corridor = path_corridor(path, action_valid, path, action_valid)

        inputs = (history, history_valid, action, batch["speed"])
        with torch.autocast(device_type=history.device.type, dtype=torch.bfloat16, enabled=history.is_cuda):
            if torch.is_grad_enabled():
                prediction = checkpoint(self.model, *inputs, use_reentrant=False)
            else:
                prediction = self.model(*inputs)
        occupancy = self.occupancy(prediction, batch, coverage, action_valid, measure=measure)
        if self.occupancy_only and not measure:
            return {"loss": occupancy["occ_ce"], **occupancy}
        feature_args = (target, coverage, target_valid, corridor, history[:, -1],
                        history_valid[:, -1], self.feature_settings)
        if measure:
            result = error_metrics(prediction, *feature_args)
            result.update(occupancy)
            result["feature_valid"] = target_valid & coverage.flatten(2).any(-1)
            if teacher_reference:
                result["teacher_occupancy"] = self.occupancy(target, batch, coverage, target_valid, measure=True)
            return result
        features = loss_components(prediction, *feature_args)
        total = self.feature_weight * features["loss"] + self.occupancy_weight * occupancy["occ_ce"]
        return {"loss": total, "feature_loss": features["loss"], "nmse": features["nmse"],
                "dynamic_nmse": features["dynamic_nmse"], **occupancy}
