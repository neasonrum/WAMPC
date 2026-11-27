"""Attach semantic supervision to the expert-action world rollout."""

import torch

from method.full_diffusion_pointquery_cvci.joint_policy import JointPlanner
from method.full_diffusionv8.geometry import align_history, cumulative_valid
from method.full_diffusionv8.world_geometry import align_to_anchor, path_corridor
from method.full_diffusionv8.world_loss import loss_components

from .occupancy import FutureOccupancy


class OccupancyJointPlanner(JointPlanner):
    def __init__(self, planner, world, diffusion, config, decoder_checkpoint):
        super().__init__(planner, world, diffusion, config)
        self.occupancy = FutureOccupancy(decoder_checkpoint)

    def world_losses(self, batch, *, measure_occupancy=False):
        with torch.no_grad():
            raw = batch["raw_bev"].detach()
            history, history_valid = align_history(raw, batch["history_transforms"], batch["history_mask"])
            action = batch["temporal_delta"].detach().float()
            valid_horizon = cumulative_valid(batch["temporal_mask"].bool()) & batch["history_mask"].all(-1)[:, None]
            path = action.masked_fill(~valid_horizon[..., None], 0).cumsum(1)
            corridor = path_corridor(path, valid_horizon, path, valid_horizon)
            teacher = batch["world_target_bev"].detach()
            pose = batch["world_target_poses"].flatten(0, 1)
            target, coverage = align_to_anchor(teacher.flatten(0, 1), pose)
            target = target.unflatten(0, teacher.shape[:2])
            coverage = coverage.unflatten(0, teacher.shape[:2])
            feature_valid = valid_horizon & batch["world_target_valid"].bool()
        prediction = self.world.rollout(history, history_valid, action, valid_horizon, batch["speed"])
        features = loss_components(prediction, target, coverage, feature_valid, corridor, history[:, -1],
                                   history_valid[:, -1], self.config["world_supervision"]["loss"])
        occupancy = self.occupancy(prediction, batch, coverage, valid_horizon, measure=measure_occupancy)
        return {**features, **occupancy}

    def forward(self, batch, prior, prior_valid, ages, generator):
        planning = self.planning_step(batch, prior, prior_valid, ages, generator)
        world = self.world_losses(batch)
        total = (planning["loss"] + self.config["world_supervision"]["weight"] * world["loss"]
                 + self.config["occupancy_supervision"]["weight"] * world["occ_ce"])
        return {
            **planning, "loss": total, "planner_loss": planning["loss"].detach(),
            "world_loss": world["loss"].detach(), "world_nmse": world["nmse"].detach(),
            "world_target_count": batch["world_target_valid"].float().sum(),
            "occ_ce": world["occ_ce"].detach(), "occ_valid_cells": world["occ_valid_cells"].float(),
        }
