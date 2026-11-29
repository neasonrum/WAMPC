"""Fine-tune only the trajectory-conditioned BCDE world model."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import signal
import time

import cv2
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, default_collate

from method.full_diffusion_pointquery.utils import ROOT, atomic_json, move, verify_data
from method.full_diffusionv3_ego12.allocation import job_memory
from method.full_diffusionv8.optimization import make_scheduler, world_group
from .data import CachedWorldDataset
from .model import SemanticWorld
from .runtime import Checkpoints, validate


class EpochBatches:
    """Shuffle short consecutive blocks for reuse of adjacent cached frames."""

    def __init__(self, length, config, rank):
        self.length = length
        self.block = config["shuffle_block"]
        self.local = config["batch_per_gpu"]
        self.total = config["world_size"] * self.local
        self.rank = rank
        self.seed = config["seed"]
        self.epoch = self.start = 0
        if self.local % self.block or self.total > length:
            raise ValueError("Invalid fixed batch geometry")

    def __len__(self):
        return self.length // self.total - self.start

    def __iter__(self):
        rng = torch.Generator().manual_seed(self.seed + self.epoch)
        offset = int(torch.randint(self.length, (1,), generator=rng))
        order = torch.randperm(self.length // self.block, generator=rng)
        indices = (order[:, None] * self.block + torch.arange(self.block) + offset) % self.length
        steps = self.length // self.total
        per_rank = indices.flatten()[:steps * self.total].reshape(steps, -1, self.local)
        yield from per_rank[self.start:, self.rank].tolist()


def optimizer_for(model, config):
    if config.get("initialization") == "scratch":
        return torch.optim.AdamW(model.model.parameters(), lr=config["learning_rate"],
                                 weight_decay=config["weight_decay"], fused=True)
    groups = {}
    for name, parameter in model.model.named_parameters():
        group = world_group(name)
        decay = config["weight_decay"] if parameter.ndim > 1 else 0.
        groups.setdefault((group, decay), []).append(parameter)
    return torch.optim.AdamW(
        [{"params": params, "lr": config["learning_rates"][group], "weight_decay": decay}
         for (group, decay), params in groups.items()],
        fused=True,
    )


def update(model, batch, optimizer, config):
    optimizer.zero_grad(set_to_none=True)
    result = model(batch)
    result["loss"].backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"], error_if_nonfinite=True)
    optimizer.step()
    return result, norm


def memory_status(job):
    gib = 2**30
    return {"peak_allocated_gib": torch.cuda.max_memory_allocated() / gib,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / gib,
            "job_memory": job_memory(job)}


def preflight(config, teacher, job):
    protocol = verify_data(config)
    occupancy_only = config.get("occupancy_only", False)
    dataset = CachedWorldDataset(config["index_directory"], "train", include_feature_targets=not occupancy_only)
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.manual_seed(config["seed"])
    model = SemanticWorld(config, teacher).to(device)
    initialization = config.get("initialization", "pretrained")
    if initialization == "scratch" and torch.count_nonzero(model.model.decode.output.weight):
        raise RuntimeError("The scratch decoder must use the fresh BCDE initialization")
    if any(parameter.requires_grad for parameter in model.occupancy.parameters()):
        raise RuntimeError("The TF++ semantic head must be frozen")
    optimizer = optimizer_for(model, config)
    output = Path(config["output"])
    probe_parameter = model.model.decode.output.weight
    probes = []
    for size in sorted({4, config["batch_per_gpu"]}):
        raw = default_collate([dataset[index] for index in range(size)])
        batch = move(raw, device)
        before = probe_parameter.detach().clone()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        gradient_norm = None
        if not probes:
            estimate = model(batch)
            if occupancy_only and ("world_target_bev" in batch or estimate["loss"] is not estimate["occ_ce"]):
                raise RuntimeError("OCC-only training must use semantic targets alone")
            gradient = torch.autograd.grad(estimate["occ_ce"], probe_parameter)[0]
            gradient_norm = float(gradient.norm())
            if not gradient_norm > 0 or not torch.isfinite(gradient).all():
                raise RuntimeError("OCC supervision does not reach the BCDE features")
            del gradient, estimate
        result, norm = update(model, batch, optimizer, config)
        torch.cuda.synchronize()
        memory = memory_status(job)
        if (torch.equal(before, probe_parameter) or int(result["occ_valid_cells"]) <= 0
                or memory["peak_reserved_gib"] > .85 * torch.cuda.get_device_properties(device).total_memory / 2**30):
            raise RuntimeError(f"Invalid optimizer update or insufficient GPU headroom at batch {size}: {memory}")
        probes.append({"batch": size, "seconds": time.perf_counter() - start, "loss": float(result["loss"]),
                       "gradient_norm": float(norm), "occ_only_gradient_norm": gradient_norm, **memory})
        del result, batch, raw
    atomic_json(output / "preflight.json", {"passed": True, "initialization": initialization,
                                            "occupancy_only": occupancy_only, "data": protocol, "probes": probes})
    print(json.dumps(probes), flush=True)


def train(config, teacher, job, resume):
    rank, local_rank, world = (int(os.environ[key]) for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    torch.manual_seed(config["seed"] + rank)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if world != config["world_size"]:
        raise ValueError("The ranks do not match the configured world size")
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=6))
    output = Path(config["output"])
    protocol = json.loads((output / "preflight.json").read_text())["data"]
    model = SemanticWorld(config, teacher).to(device)
    ddp = DistributedDataParallel(model, device_ids=[local_rank], broadcast_buffers=False,
                                  gradient_as_bucket_view=True)
    optimizer = optimizer_for(model, config)
    train_data = CachedWorldDataset(config["index_directory"], "train",
                                    include_feature_targets=not model.occupancy_only)
    validation = CachedWorldDataset(config["index_directory"], "val")
    batches = EpochBatches(len(train_data), config, rank)
    steps = len(batches)
    scheduler = make_scheduler(optimizer, config, config["epochs"] * steps)
    loader = DataLoader(train_data, batch_sampler=batches, num_workers=config["workers_per_rank"],
                        prefetch_factor=config["prefetch_factor"], pin_memory=True, persistent_workers=True,
                        timeout=180, generator=torch.Generator().manual_seed(config["seed"] + rank))
    checkpoints = Checkpoints(output, config, teacher, protocol)
    progress = {"epoch": 0, "next_batch": 0, "updates": 0, "best_epoch": None,
                "best_agent_miou": None, "best_feature_nmse": None}
    requested = False

    def request_stop(*_):
        nonlocal requested
        requested = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    def save_validation(epoch):
        training = model.model.training
        model.eval()
        metrics = validate(model, validation, config, device, rank, world,
                           include_teacher=epoch == 0 and config.get("initialization") != "scratch")
        if training:
            model.train()
        metrics["initialization"] = config.get("initialization", "pretrained")
        score = metrics["agent_miou"]
        nmse = metrics["features"]["nmse"]
        select = epoch > 0 or config.get("initialization") != "scratch"
        better = (progress["best_epoch"] is None or score > progress["best_agent_miou"])
        if not model.occupancy_only and score == progress["best_agent_miou"]:
            better = nmse < progress["best_feature_nmse"]
        if select and better:
            progress.update(best_epoch=epoch, best_agent_miou=score, best_feature_nmse=nmse)
        progress.update(epoch=epoch, next_batch=0)
        checkpoints.save(model, optimizer, scheduler, progress, rank, world, metrics)
        if rank == 0:
            print(json.dumps({"epoch": epoch, "metrics": metrics}), flush=True)

    try:
        if resume:
            progress, rng = checkpoints.resume(model, optimizer, scheduler, rank)
            torch.set_rng_state(rng["cpu"])
            torch.cuda.set_rng_state(rng["cuda"])
        else:
            save_validation(0)
        torch.cuda.reset_peak_memory_stats()
        for epoch in range(progress["epoch"], config["epochs"]):
            batches.epoch, batches.start = epoch, progress["next_batch"]
            tick = time.perf_counter()
            for step, raw in enumerate(loader, start=batches.start + 1):
                batch = move(raw, device)
                result, norm = update(ddp, batch, optimizer, config)
                scheduler.step()
                progress.update(epoch=epoch, next_batch=step, updates=progress["updates"] + 1)
                updates = progress["updates"]
                log = updates == 1 or updates % config["log_every"] == 0
                if log:
                    memory = memory_status(job)
                    reading = {"rank": rank, "job": job, "epoch": epoch + 1, "step": step, "steps": steps,
                               "updates": updates, "loss": float(result["loss"].detach()),
                               "occ_ce": float(result["occ_ce"].detach()),
                               "gradient_norm": float(norm), "interval_seconds": time.perf_counter() - tick,
                               "unix": time.time(), **memory}
                    if "nmse" in result:
                        reading["nmse"] = float(result["nmse"].detach())
                    atomic_json(output / f"rank_{rank}.json", reading)
                    print(json.dumps(reading), flush=True)
                    tick = time.perf_counter()
                    ram = memory["job_memory"]
                    requested |= ram["noncache_bytes"] > .85 * ram["limit_bytes"] or bool(ram["oom"])
                del batch, result
                check_stop = log or updates % 10 == 0 or step == steps
                if check_stop:
                    stop = torch.tensor(int(requested or (output / "STOP").is_file()
                                            or time.time() >= config["train_stop_unix"]), device=device)
                    dist.all_reduce(stop, op=dist.ReduceOp.MAX)
                    if int(stop):
                        checkpoints.save(model, optimizer, scheduler, progress, rank, world)
                        if rank == 0:
                            atomic_json(output / "paused.json", progress)
                        return
                if updates % config["checkpoint_every"] == 0 and step != steps:
                    checkpoints.save(model, optimizer, scheduler, progress, rank, world)
            save_validation(epoch + 1)
        if rank == 0:
            atomic_json(output / "completed.json", progress)
        dist.barrier(device_ids=[local_rank])
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    teacher = ROOT / config["backbone_directory"] / "model_0030_1.pth"
    if args.preflight:
        preflight(config, teacher, args.job)
    else:
        train(config, teacher, args.job, args.resume)


if __name__ == "__main__":
    main()
