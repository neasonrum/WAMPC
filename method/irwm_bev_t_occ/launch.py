"""Launch the pure WM ranks from within the corresponding existing LSF jobs."""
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
from method.full_diffusion_pointquery_nav_cvci_occ.run_job import wait_ranks


def wait_for(paths, attempt, timeout):
    deadline = time.monotonic() + timeout
    while not all(path.is_file() for path in paths):
        if any(attempt.glob("failed_*.json")):
            raise RuntimeError("Another node failed during WM startup")
        if time.monotonic() >= deadline:
            raise TimeoutError("The supplied allocations did not all become ready")
        time.sleep(2)


def launch(args, config, output, attempt):
    job = args.job
    setting = config["jobs"][job]
    count = len(setting["gpu_uuids"])
    proof = inspect_allocation(config, job, idle=True)
    proof["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    assigned = [rank for entry in config["jobs"].values()
                for rank in range(entry["rank_start"], entry["rank_start"] + len(entry["gpu_uuids"]))]
    if sorted(assigned) != list(range(config["world_size"])):
        raise RuntimeError("LSF allocation ranks must be distinct and contiguous")
    config_hash = sha(args.config)
    ready = attempt / f"ready_{job}.json"
    if ready.exists() or (output / "completed.json").exists() or (output / "STOP").exists():
        raise RuntimeError("Choose a fresh launch attempt for an active training run")
    if (output / "latest.pt").exists() != args.resume:
        raise RuntimeError("Launch resume setting does not match the checkpoint")
    atomic_json(ready, {**proof, "config_sha256": config_hash})
    config_files = [attempt / f"ready_{key}.json" for key in config["jobs"]]
    wait_for(config_files, attempt, timeout=240)
    if any(json.loads(path.read_text())["config_sha256"] != config_hash for path in config_files):
        raise RuntimeError("Allocations have different experiment configurations")

    command = [sys.executable, "-u", "-m", "method.irwm_bev_t_occ.train",
               "--config", str(args.config), "--job", job]
    preflight = output / "preflight.json"
    if setting["rank_start"] == 0 and not args.resume:
        with (output / "preflight.log").open("x") as log:
            subprocess.run(command + ["--preflight"], cwd=ROOT, stdout=log,
                           stderr=subprocess.STDOUT, check=True, timeout=360)
        inspect_allocation(config, job, idle=True)
    wait_for([preflight], attempt, timeout=420)
    if not json.loads(preflight.read_text())["passed"]:
        raise RuntimeError("Pure world model preflight has not passed")
    if args.resume:
        command.append("--resume")
    env = {
        **os.environ,
        "MASTER_ADDR": config["master_address"], "MASTER_PORT": str(config["master_port"]),
        "WORLD_SIZE": str(config["world_size"]), "LOCAL_WORLD_SIZE": str(count),
        "NCCL_SOCKET_IFNAME": "=bond0", "NCCL_SOCKET_FAMILY": "AF_INET", "NCCL_IB_DISABLE": "1",
        "NCCL_P2P_DISABLE": "1", "NCCL_CUMEM_HOST_ENABLE": "0", "NCCL_NVLS_ENABLE": "0",
        "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1", "CUDA_MODULE_LOADING": "LAZY", "NCCL_DEBUG": "WARN",
    }
    processes = []
    node = output / f"node_{job}.json"
    try:
        for local in range(count):
            rank = setting["rank_start"] + local
            rank_env = dict(env, RANK=str(rank), LOCAL_RANK=str(local))
            with (attempt / f"rank_{rank}.log").open("xb") as log:
                process = subprocess.Popen(command, cwd=ROOT, env=rank_env, stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=True)
            processes.append(process)
        atomic_json(node, {"state": "training", "pids": [p.pid for p in processes], "unix": time.time()})
        codes = wait_ranks(processes, attempt, job, output)
    finally:
        for process in processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
        for process in processes:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=8)
    if any(code != 0 for code in codes):
        raise RuntimeError(f"Pure world model ranks exited with {codes}")
    state = "completed" if (output / "completed.json").is_file() else "paused"
    atomic_json(node, {"state": state, "codes": codes, "unix": time.time()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job")
    parser.add_argument("config", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--attempt", default="initial")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", args.attempt) or (args.resume and args.attempt == "initial"):
        parser.error("Provide a new named resume attempt")
    config = json.loads(args.config.read_text())
    output = Path(config["output"])
    if args.config.resolve() != (output / "config.json").resolve():
        raise ValueError("Use the saved experiment configuration")
    attempt = output / "launches" / args.attempt
    attempt.mkdir(parents=True, exist_ok=True)
    with (output / f".job_{args.job}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            launch(args, config, output, attempt)
        except Exception as error:
            atomic_json(attempt / f"failed_{args.job}.json", {"error": repr(error), "unix": time.time()})
            raise


if __name__ == "__main__":
    main()
