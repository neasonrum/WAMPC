"""Start one DDP process per GPU within the current allocation."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from method.full_diffusion_pointquery_nav_cvci.utils import ROOT, atomic_json, inspect_allocation, sha


def wait_ranks(processes, attempt, job, output):
    stop_requested = False

    def stop(*_):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    while any(worker.poll() is None for worker in processes):
        failed = [worker.returncode for worker in processes if worker.poll() not in (None, 0)]
        if failed:
            atomic_json(attempt / f"failed_{job}.json", {"codes": failed, "unix": time.time()})
        peer_failed = any(attempt.glob("failed_*.json"))
        if stop_requested:
            (output / "STOP").touch()
        if peer_failed:
            break
        time.sleep(3)
    return [worker.poll() for worker in processes]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job")
    parser.add_argument("config", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--attempt", default="initial")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", args.attempt) or (args.resume and args.attempt == "initial"):
        parser.error("Use a fresh named attempt when resuming")
    config = json.loads(args.config.read_text())
    output = Path(config["output"])
    attempt = output / "launches" / args.attempt
    attempt.mkdir(parents=True, exist_ok=True)
    setting = config["jobs"][args.job]
    with (output / f".job_{args.job}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        proof = inspect_allocation(config, args.job, idle=True)
        preflight_path = output / "preflight.json"
        deadline = time.monotonic() + 900
        while not preflight_path.is_file():
            if (output / "preflight_failed.json").is_file():
                raise RuntimeError((output / "preflight_failed.json").read_text())
            if time.monotonic() >= deadline:
                raise TimeoutError("The scratch-planner preflight has not completed")
            time.sleep(2)
        preflight = json.loads(preflight_path.read_text())
        initialization = preflight["planner_initialization"]
        if (not preflight["passed"] or not preflight["online_acceptance_passed"]
                or preflight["inference_steps"] != 25 or preflight["planner_tensors_receiving_world_loss"] != 0
                or not preflight["occupancy_check"]["frozen_decoder"]
                or preflight["occupancy_check"]["world_gradient_norm"] <= 0
                or preflight["occupancy_check"]["planner_gradient_tensors"] != 0
                or initialization["mode"] != "random" or initialization["loaded_tensors"] != 0
                or initialization["seed"] != config["seed"]):
            raise RuntimeError("The scratch navigation joint preflight has not passed")
        if (output / "completed.json").exists() or (output / "latest.pt").exists() != args.resume:
            raise RuntimeError("Training state does not match the requested launch")
        if (output / "STOP").exists():
            raise RuntimeError("A cooperative stop is still requested")
        if (attempt / f"ready_{args.job}.json").exists() or list(attempt.glob("failed_*.json")):
            raise RuntimeError("This launch attempt has already been used")
        count = len(setting["gpu_uuids"])
        assigned = [rank for entry in config["jobs"].values()
                    for rank in range(entry["rank_start"], entry["rank_start"] + len(entry["gpu_uuids"]))]
        if sorted(assigned) != list(range(config["world_size"])):
            raise RuntimeError("Ranks must cover eight distinct allocation-visible GPUs")
        atomic_json(attempt / f"ready_{args.job}.json", {
            **proof, "rank_start": setting["rank_start"], "local_world_size": count, "config_sha256": sha(args.config),
        })
        deadline = time.monotonic() + 180
        while not all((attempt / f"ready_{job}.json").is_file() for job in config["jobs"]):
            if time.monotonic() >= deadline:
                raise TimeoutError("The three supplied allocations did not all reach the launch barrier")
            time.sleep(1)
        if any(json.loads((attempt / f"ready_{job}.json").read_text())["config_sha256"] != sha(args.config)
               for job in config["jobs"]):
            raise RuntimeError("Allocations disagree on the experiment configuration")
        env = {**os.environ, "NCCL_SOCKET_IFNAME": "=bond0", "GLOO_SOCKET_IFNAME": "bond0",
               "NCCL_SOCKET_FAMILY": "AF_INET", "NCCL_IB_DISABLE": "1", "NCCL_P2P_DISABLE": "1",
               "NCCL_CUMEM_HOST_ENABLE": "0", "NCCL_NVLS_ENABLE": "0", "NCCL_DEBUG": "WARN",
               "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1", "CUDA_MODULE_LOADING": "LAZY",
               "MASTER_ADDR": config["master_address"], "MASTER_PORT": str(config["master_port"]),
               "WORLD_SIZE": str(config["world_size"]), "LOCAL_WORLD_SIZE": str(count)}
        env.pop("TORCHELASTIC_RESTART_COUNT", None)
        command = [sys.executable, "-u", "-m", "method.full_diffusion_pointquery_nav_cvci_occ.train",
                   "--config", str(args.config), "--job-id", args.job]
        if args.resume:
            command.append("--resume")
        processes = []
        try:
            for local in range(count):
                rank = setting["rank_start"] + local
                rank_env = dict(env, RANK=str(rank), LOCAL_RANK=str(local))
                with (attempt / f"rank_{rank}.log").open("xb") as log:
                    worker = subprocess.Popen(command, cwd=ROOT, env=rank_env, stdout=log,
                                              stderr=subprocess.STDOUT, start_new_session=True)
                processes.append(worker)
            atomic_json(output / f"node_{args.job}.json", {"state": "launching", "attempt": args.attempt,
                        "ranks": list(range(setting["rank_start"], setting["rank_start"] + count)),
                        "pids": [p.pid for p in processes], "unix": time.time()})
            codes = wait_ranks(processes, attempt, args.job, output)
        finally:
            for worker in processes:
                if worker.poll() is None:
                    os.killpg(worker.pid, signal.SIGTERM)
            for worker in processes:
                try:
                    worker.wait(timeout=35)
                except subprocess.TimeoutExpired:
                    os.killpg(worker.pid, signal.SIGKILL)
                    worker.wait(timeout=8)
        if any(code != 0 for code in codes):
            atomic_json(attempt / f"failed_{args.job}.json", {"codes": codes, "unix": time.time()})
            atomic_json(output / f"node_{args.job}.json", {"state": "failed", "codes": codes, "unix": time.time()})
            raise RuntimeError(f"Joint training ranks returned {codes}")
        complete = (output / "completed.json").is_file()
        atomic_json(output / f"node_{args.job}.json", {
            "state": "completed" if complete else "paused", "codes": codes, "unix": time.time(),
        })
        if complete and config["validation"]["automatic_closed_loop"]:
            from .evaluate import evaluate
            atomic_json(output / f"node_{args.job}.json", {"state": "closed_loop", "unix": time.time()})
            evaluate(config, output, args.job)
            atomic_json(output / f"node_{args.job}.json", {"state": "evaluation_workers_finished", "unix": time.time()})


if __name__ == "__main__":
    main()
