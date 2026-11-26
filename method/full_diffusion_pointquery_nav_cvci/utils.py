"""Allocation checks for a 2 + 2 + 4 GPU rank layout."""
import os
import socket
import subprocess
import time

from method.full_diffusion_pointquery.utils import ROOT, atomic_json, atomic_save, sha, verify_data
from method.full_diffusionv3_ego12.allocation import job_cgroup, job_memory
from method.full_diffusionv8.utils import barrier, move, seed, rng_state, restore_rng


def inspect_allocation(config, job, idle=False):
    entry = config["jobs"][job]
    cgroup = job_cgroup(job)
    start = int(cgroup.name.rsplit(".", 1)[-1])
    if entry["deadline_unix"] != start + entry["run_limit_seconds"]:
        raise RuntimeError(f"LSF start/run limit differs for {job}")
    if time.time() >= min(config["train_stop_unix"], entry["deadline_unix"] - 1800):
        raise RuntimeError(f"The safe job deadline has passed for {job}")
    affinity = sorted(os.sched_getaffinity(0))
    total = len(entry["gpu_uuids"])
    if socket.gethostname().split(".")[0] != entry["host"] or total * (1 + entry["workers_per_rank"]) > len(affinity):
        raise RuntimeError(f"CPU or host differs from the launch plan for {job}")
    memory = job_memory(job)
    if (memory["limit_bytes"] != entry["slots"] * entry["mem_per_slot_mb"] * 2**20
            or memory["noncache_bytes"] > .7 * memory["limit_bytes"]
            or memory["oom"] or memory["oom_kill"]):
        raise RuntimeError(f"LSF job RAM does not match the budget: {memory}")
    raw = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used", "--format=csv,noheader,nounits"],
        text=True, timeout=20,
    )
    gpus = [[value.strip() for value in row.split(",")] for row in raw.strip().splitlines()]
    if ([row[0] for row in gpus] != list(map(str, range(total)))
            or [row[1] for row in gpus] != entry["gpu_uuids"]
            or any("A100" not in row[2] or int(row[3]) < 79000 for row in gpus)):
        raise RuntimeError(f"Allocation-visible GPU identities differ: {gpus}")
    if idle:
        active = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader,nounits"],
            text=True, timeout=20,
        ).strip()
        if active or any(int(row[4]) > 512 for row in gpus):
            raise RuntimeError(f"Existing GPU workloads in allocation {job}")
    return {"job": job, "host": entry["host"], "affinity": affinity, "gpus": gpus, "memory": memory,
            "cgroup": str(cgroup), "deadline_unix": entry["deadline_unix"], "unix": time.time()}
