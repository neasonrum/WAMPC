"""Fixed-set validation and BCDE-compatible checkpoint export."""
import json
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset

from method.full_diffusion_pointquery_nav_cvci_occ.occupancy import CLASS_COUNT, validation_occupancy
from method.full_diffusion_pointquery.utils import atomic_json, atomic_save, move, sha
from method.full_diffusionv8.world import JointBCDE
from method.full_diffusionv8.world_loss import METRICS


def occupancy_totals(device):
    return (torch.zeros(6, CLASS_COUNT, CLASS_COUNT, dtype=torch.int64, device=device),
            torch.zeros((), dtype=torch.float64, device=device))


def add_occupancy(totals, batch):
    confusion, ce_sum = totals
    confusion.add_(batch["occ_confusion"])
    ce_sum.add_(batch["occ_ce"].double() * batch["occ_valid_cells"])


@torch.no_grad()
def validate(model, dataset, settings, device, rank, world_size, include_teacher):
    loader = DataLoader(Subset(dataset, range(rank, len(dataset), world_size)),
                        batch_size=settings["validation_batch"], num_workers=2,
                        pin_memory=True, timeout=180,
                        generator=torch.Generator().manual_seed(settings["seed"] + rank))
    count = len(METRICS)
    route_totals = torch.zeros(len(dataset.routes), count + 1, dtype=torch.float64, device=device)
    time_totals = torch.zeros(6, count + 1, dtype=torch.float64, device=device)
    occupancy = occupancy_totals(device)
    oracle = occupancy_totals(device)
    for batch in loader:
        batch = move(batch, device)
        result = model(batch, measure=True, teacher_reference=include_teacher)
        valid = result["feature_valid"]
        values = torch.stack([result[key] for key in METRICS], dim=-1).double()
        valid_count = valid.sum(1, keepdim=True)
        sequence = (values * valid[..., None]).sum(1) / valid_count.clamp_min(1)
        route_totals.index_add_(0, batch["route_id"], torch.cat((sequence, (valid_count > 0).double()), 1))
        time_totals[:, :-1] += (values * valid[..., None]).sum(0)
        time_totals[:, -1] += valid.sum(0)
        add_occupancy(occupancy, result)
        if include_teacher:
            add_occupancy(oracle, result["teacher_occupancy"])
    totals = (route_totals, time_totals, *occupancy, *oracle) if include_teacher else (
        route_totals, time_totals, *occupancy)
    for tensor in totals:
        dist.all_reduce(tensor)
    route_totals, time_totals = route_totals.cpu(), time_totals.cpu()
    present = route_totals[:, -1] > 0
    routes = int(present.sum())
    samples = int(route_totals[:, -1].sum())
    if routes != 44 or samples != len(dataset) or (time_totals[:, -1] <= 0).any():
        raise RuntimeError(f"Fixed validation incomplete: {routes} routes, {samples} feature samples")
    per_route = route_totals[present, :-1] / route_totals[present, -1, None]
    if not torch.isfinite(per_route).all():
        raise FloatingPointError("Nonfinite validation features")
    result = {
        "routes": routes, "samples": samples,
        "features": dict(zip(METRICS, per_route.mean(0).tolist())),
        "features_by_horizon": [
            {"seconds": (index + 1) * .5, "samples": int(row[-1]),
             **dict(zip(METRICS, (row[:-1] / row[-1]).tolist()))}
            for index, row in enumerate(time_totals)
        ],
        "occupancy": validation_occupancy(*(tensor.cpu() for tensor in occupancy)),
    }
    if include_teacher:
        result["observed_tfpp_reference"] = validation_occupancy(*(tensor.cpu() for tensor in oracle))
    dynamic = [result["occupancy"][key] for key in ("vehicle_iou", "pedestrian_iou")]
    if any(value is None for value in dynamic):
        raise RuntimeError("Fixed validation must cover both vehicle and pedestrian classes")
    result["agent_miou"] = sum(dynamic) / len(dynamic)
    return result


class Checkpoints:
    def __init__(self, output, config, teacher, protocol):
        self.output = output
        self.checkpoint_sha256 = sha(output / "config.json")
        self.teacher = teacher
        original = torch.load(config["world"]["checkpoint"], map_location="cpu", weights_only=False, mmap=True)
        self.interface = {
            "config": {key: original["config"][key] for key in ("method", "architecture", "model")},
            "dataset": {key: original["dataset"][key] for key in (
                "teacher_sha256", "teacher_config_sha256", "query_times_seconds", "action_contract")},
            "training": {
                "initialization": config.get("initialization", "pretrained"),
                "comparison_checkpoint": config["world"], "training_config": config,
                "data_protocol_sha256": protocol["protocol_sha256"],
                "train_samples": protocol["train_samples"],
                "validation_samples": protocol["validation_samples"],
            }
        }

    def save(self, model, optimizer, scheduler, progress, rank, world_size, metrics=None):
        rng = {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state()}
        rank_rng = [None] * world_size if rank == 0 else None
        dist.gather_object(rng, rank_rng, dst=0)
        if rank == 0:
            weights = {**self.interface, "model": model.model.state_dict(),
                       "progress": progress, "validation": metrics}
            if metrics is not None:
                epoch = progress["epoch"]
                atomic_json(self.output / f"validation_epoch_{epoch:02d}.json", metrics)
                if epoch:
                    atomic_save(self.output / f"epoch_{epoch:02d}.pt", weights)
                if epoch == progress["best_epoch"]:
                    candidate = self.output / "best.pt"
                    atomic_save(candidate, weights)
                    digest = sha(candidate)
                    JointBCDE(candidate, self.teacher, digest)
                    atomic_json(self.output / "best.json", {
                        "epoch": epoch, "sha256": digest, "joint_bcde_strict_load": True,
                        "features": metrics["features"], "agent_miou": metrics["agent_miou"],
                        "occupancy": metrics["occupancy"],
                    })
            state = {**weights, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                     "rng_by_rank": rank_rng, "run_config_sha256": self.checkpoint_sha256}
            atomic_save(self.output / "latest.pt", state)
            atomic_json(self.output / "latest.json", progress)
        dist.barrier(device_ids=[torch.cuda.current_device()])

    def resume(self, model, optimizer, scheduler, rank):
        state = torch.load(self.output / "latest.pt", map_location="cpu", weights_only=False)
        if state["run_config_sha256"] != self.checkpoint_sha256:
            raise ValueError("Resume configuration differs from the saved experiment")
        model.model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        return state["progress"], state["rng_by_rank"][rank]
