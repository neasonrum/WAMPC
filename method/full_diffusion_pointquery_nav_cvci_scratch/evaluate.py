"""Evaluate the validation-selected model using the existing CARLA route queue."""
import argparse
import fcntl
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET

from evaluation.carla_eval_resources import evaluation_runtime_root, memory_snapshot
from evaluation.carla_route_queue import RouteQueue
from . import METHOD
from method.full_diffusion_pointquery_nav_cvci.utils import ROOT, atomic_json, inspect_allocation, job_memory, sha


def read(path):
    return json.loads(path.read_text())


def prepare(config, output):
    completed = json.loads((output / "completed.json").read_text())
    best = json.loads((output / "best.json").read_text())
    progress = completed['progress']
    if (progress["epoch"] != config["training"]["epochs"] or progress["validation_pending"]
            or progress["updates"] != completed["expected_updates"]
            or progress["best_epoch"] != best["epoch"] or progress["best_score"] != best["score"]
            or best["selection_metric"] != config["validation"]["selection_metric"]):
        raise RuntimeError("The configured training budget or checkpoint selection is incomplete")
    if sha(output / "best.pt") != best["checkpoint_sha256"]:
        raise RuntimeError("Selected best checkpoint checksum differs")
    directory = output / "carla25"
    directory.mkdir(exist_ok=True)
    (directory / "allocations").mkdir(exist_ok=True)
    if (directory / "ready.json").exists():
        raise RuntimeError("Existing closed-loop run must be inspected before restart")
    private = directory / "selected_best.pt"
    shutil.copy2(output / "best.pt", private)
    hashes = json.loads((output / "source_sha256.json").read_text())
    changed = [name for name, expected in hashes.items() if sha(ROOT / name) != expected]
    if changed:
        raise RuntimeError(f"Code changed since this experiment was launched: {changed}")
    atomic_json(directory / "source_sha256.json", hashes)
    atomic_json(directory / "ready.json", {"checkpoint": str(private), "checkpoint_sha256": sha(private),
                "selected_epoch": best["epoch"], "selection_metric": best["selection_metric"],
                "validation_score": best["score"], "routes": 220, "inference_steps": 25, "unix": time.time()})


def evaluate(config, output, job):
    entry = config["jobs"][job]
    directory = output / "carla25"
    if entry["rank_start"] == 0:
        prepare(config, output)
    timeout = time.monotonic() + 900
    while not (directory / "ready.json").is_file():
        if time.monotonic() > timeout:
            raise TimeoutError("No validation-selected checkpoint was prepared")
        time.sleep(2)
    proof = inspect_allocation(config, job, idle=True)
    ready = read(directory / "ready.json")
    sources = read(directory / "source_sha256.json")
    if sha(ready["checkpoint"]) != ready["checkpoint_sha256"] or ready["inference_steps"] != 25:
        raise RuntimeError("The selected checkpoint changed")
    routes_file = ROOT / "leaderboard/data/bench2drive220.xml"
    if sources["leaderboard/data/bench2drive220.xml"] != sha(routes_file):
        raise RuntimeError("B2D route XML changed")
    routes = [{"id": route.attrib["id"], "town": route.attrib["town"]}
              for route in ET.parse(routes_file).getroot().findall("route")]
    if len(routes) != 220 or len({route["id"] for route in routes}) != 220:
        raise ValueError("Expected the official set of 220 unique routes")
    routes.sort(key=lambda route: (route["town"], int(route["id"])))
    identity = {"method": METHOD, "backend": "direct", "inference_steps": 25, "seed": config["seed"],
                "checkpoint_sha256": ready["checkpoint_sha256"], "source_sha256": sources}
    RouteQueue(directory).initialize(routes, identity)
    env = {**os.environ, "WMMPC_CARLA_RESULTS_ROOT": str(output.parent), "SLOWER": "0"}
    os.environ["WMMPC_CARLA_RESULTS_ROOT"] = str(output.parent)
    processes = []
    try:
        for gpu, uuid in enumerate(entry["gpu_uuids"]):
            group = f"{job}_gpu{gpu}"
            folder = directory / "groups" / group
            folder.mkdir(parents=True)
            start = gpu * entry["eval_cpus_per_gpu"]
            cpus = proof["affinity"][start:start + entry["eval_cpus_per_gpu"]]
            if len(cpus) != entry["eval_cpus_per_gpu"]:
                raise RuntimeError(f"Insufficient assigned CPUs for {group}")
            atomic_json(folder / "manifest.json", {"job_id": job, "gpu_uuid": uuid, "logical_gpu": gpu,
                        "cpu_affinity": cpus, "identity": identity, "lanes": 1, "unix": time.time()})
            command = [sys.executable, "-u", "-m", __spec__.name,
                       "--config", str(output / "config.json"), "--job", job, "--gpu", str(gpu)]
            with (folder / "lane0.controller.log").open("xb") as log:
                worker = subprocess.Popen(command, cwd=ROOT, env=dict(env, CUDA_VISIBLE_DEVICES=uuid),
                                          stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            processes.append(worker)
            atomic_json(folder / "processes.json", {"parent_pid": os.getpid(), "children": [worker.pid]})
        from evaluation.summarize_parallel_carla import summarize
        began = time.time()
        while any(worker.poll() is None for worker in processes):
            memory = job_memory(job)
            if (memory["oom"] or memory["oom_kill"]
                    or memory["noncache_bytes"] > .75 * memory["limit_bytes"]
                    or time.time() >= min(entry["deadline_unix"] - 1800, began + 16 * 3600)):
                raise RuntimeError(f"CARLA resource budget reached on {job}: {memory}")
            atomic_json(directory / f"status_{job}.json", {"unix": time.time(), "memory": memory,
                        "worker_codes": [worker.poll() for worker in processes]})
            if entry["rank_start"] == 0:
                atomic_json(directory / "summary.json", summarize(directory))
            time.sleep(10)
        codes = [worker.wait() for worker in processes]
    finally:
        from method.full_diffusion_pointquery_cvci.eval_controller import stop_owned
        for worker in processes:
            stop_owned(worker)
    atomic_json(directory / f"job_{job}.json", {"return_codes": codes, "unix": time.time()})
    if entry["rank_start"] == 0:
        deadline = time.time() + 16 * 3600
        while not all((directory / f"job_{other}.json").is_file() for other in config["jobs"]):
            if time.time() >= deadline:
                break
            atomic_json(directory / "summary.json", summarize(directory))
            time.sleep(30)
        atomic_json(directory / "summary.json", summarize(directory, extended=True, merge=True))
    if any(codes):
        raise RuntimeError(f"CARLA worker exit codes on {job}: {codes}")


def lane(config, job, gpu):
    from method.full_diffusion_pointquery_cvci import eval_controller as base
    from method.full_diffusionv3_ego12.allocation import job_cgroup

    job_cgroup(job)
    directory = Path(config["output"]) / "carla25"
    entry = config["jobs"][job]
    uuid = entry["gpu_uuids"][gpu]
    if os.environ.get("CUDA_VISIBLE_DEVICES") != uuid:
        raise RuntimeError("CARLA worker GPU UUID differs from its assigned GPU")
    group_id = f"{job}_gpu{gpu}"
    manifest = read(directory / "groups" / group_id / "manifest.json")
    os.sched_setaffinity(0, manifest["cpu_affinity"])
    index = entry["rank_start"] + gpu

    def configure_policy(args, method):
        if method != METHOD:
            raise ValueError(f"Expected {METHOD}, got {method}")
        args.method = method
        args.agent = str(Path(__file__).with_name("fast_agent.py"))
        return args

    resources = base.fast.resources

    def resilient_resources():
        try:
            return resources()
        except subprocess.TimeoutExpired:
            return {"unix": time.time(), "gpu_monitor_timeout": True, **memory_snapshot()}

    base.configure_policy = configure_policy
    base.fast.resources = resilient_resources
    locks = evaluation_runtime_root() / "carla_gpu_locks"
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / f"{uuid}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        base.lane(SimpleNamespace(run_root=directory, group_id=group_id, lane=0, lanes=1,
            gpu=gpu, gpu_uuid=uuid, slot_base=3750 + 80 * index, tm_base=51500 + 600 * index,
            job_id=job, method=METHOD, checkpoint=Path(read(directory / "ready.json")["checkpoint"]),
            carla_root=ROOT / ".runtime/carla_0.9.15_v1", seed=config["seed"], backend="direct",
            startup_wait="rpc", server_mode="warm", routes_per_server=32, inference_steps=25,
            sampler_name="SpatialTemporalVPFullDiffusion (DDIM 25)", capture_first_policy_call=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--gpu", type=int, required=True)
    options = parser.parse_args()
    lane(read(options.config), options.job, options.gpu)
