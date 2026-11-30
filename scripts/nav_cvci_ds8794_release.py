"""Fetch and restore the complete DS87.94 navigation/CVCI checkpoint release."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "releases/nav_cvci_ds8794_20261130"
REPO = "neasonrum/WAMPC"
TAG = "wmmpc-nav-cvci-ds8794-20261130"

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""): h.update(block)
    return h.hexdigest()

def manifest():
    return json.loads((RELEASE / "manifest.json").read_text())

def verify(assets):
    expected = manifest()
    for name, row in expected["assets"].items():
        path = assets / name
        if not path.is_file() or path.stat().st_size != row["bytes"] or digest(path) != row["sha256"]:
            raise RuntimeError("Missing or different release asset: " + str(path))
    return expected

def install_file(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if digest(source) != digest(destination):
            raise FileExistsError("Refusing to replace different existing file: " + str(destination))
        return
    shutil.copy2(source, destination)

def environment():
    os.environ["WMMPC_ROOT"] = str(ROOT)
    os.environ["WMMPC_BRIDGE_MODULES"] = str(RELEASE / "dependencies/bridgedrive_modules")
    os.environ["WMMPC_CARLA_NAVIGATION_PATH"] = str(ROOT / "third_party/carla_navigation_0_9_15")
    sys.path.insert(0, str(ROOT))
    import torch
    torch.set_num_threads(1)
    return torch

def prepare(assets, carla_root=None):
    report = verify(assets)
    torch = environment()
    backbone = ROOT / "ckps/full_diffusion/backbone/all_towns_seed1"
    install_file(assets / "tfpp_all_towns_seed1.pth", backbone / "model_0030_1.pth")
    for filename in ("config.json", "args.txt", "source.json"):
        install_file(RELEASE / "backbone" / filename, backbone / filename)
    if carla_root:
        directory = Path(carla_root).expanduser().resolve()
        if not (directory / "PythonAPI/carla").is_dir():
            raise ValueError("--carla-root must contain PythonAPI/carla")
        paths = json.loads((ROOT / "configs/paths.json").read_text())
        paths["carla_root"] = str(directory)
        (ROOT / "configs/paths.json").write_text(json.dumps(paths, indent=2) + "\n")
    destination = assets.parent / "runtime"
    destination.mkdir(exist_ok=True)
    checkpoint_path = destination / "best.pt"
    if checkpoint_path.exists():
        raise FileExistsError("Runtime already prepared; original assets remain unchanged: " + str(checkpoint_path))
    state = torch.load(assets / "joint_epoch10.pt", map_location="cpu", weights_only=False)
    assert state["progress"]["epoch"] == 10 and state["progress"]["updates"] == 9270
    config = copy.deepcopy(state["config"])
    config["planner_checkpoint"] = str((assets / "navigation_initializer.pt").resolve())
    config["world"]["checkpoint"] = str((assets / "world_initializer.pt").resolve())
    config["backbone_directory"] = "ckps/full_diffusion/backbone/all_towns_seed1"
    config["output"] = str(destination)
    state["config"] = config
    torch.save(state, checkpoint_path)
    (destination / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    receipt = {"original_checkpoint_sha256": report["assets"]["joint_epoch10.pt"]["sha256"],
        "runtime_checkpoint": str(checkpoint_path), "runtime_sha256": digest(checkpoint_path),
        "rebased_fields": ["config.planner_checkpoint", "config.world.checkpoint",
                           "config.backbone_directory", "config.output"],
        "model_tensor_values_changed": False}
    (destination / "preparation.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return checkpoint_path

def smoke(assets, with_backbone=False):
    verify(assets)
    torch = environment()
    from method.full_diffusion_pointquery_nav_cvci.train import build
    state = torch.load(assets.parent / "runtime/best.pt", map_location="cpu", weights_only=False)
    original = torch.load(assets / "joint_epoch10.pt", map_location="cpu", weights_only=False)
    for key in ("planner_base", "adapter", "world_model"):
        assert original[key].keys() == state[key].keys()
        assert all(torch.equal(original[key][name], state[key][name]) for name in state[key])
    policy, _ = build(state["config"], torch.device("cpu"))
    counts = {}
    for attribute, key in ((policy.planner.base, "planner_base"),
                           (policy.planner.adapter, "adapter"), (policy.world.model, "world_model")):
        attribute.load_state_dict(state[key], strict=True)
        counts[key] = len(state[key])
    policy.eval()
    with torch.inference_mode():
        generator = torch.Generator().manual_seed(901)
        batch = {
            "raw_bev": torch.randn(1, 3, 64, 64, 64, generator=generator) * .1,
            "history_transforms": torch.eye(3)[None, None].repeat(1, 3, 1, 1),
            "history_mask": torch.ones(1, 3, dtype=torch.bool),
            "memory": torch.randn(1, 65, 256, generator=generator),
            "ego": torch.randn(1, 11, 256, generator=generator),
            "target_point": torch.tensor([[10., 0.]]),
            "speed": torch.tensor([[2.]]),
            "command": torch.tensor([[0., 0., 0., 1., 0., 0.]])}
        prior = torch.tensor([[[1., 0.]] * 6])
        valid = torch.tensor([[True, True, True, True, True, False]])
        future = policy.future(batch, prior, valid, torch.tensor([.25]))
        assert future is not None and bool(future["valid"].any())
        condition = policy.condition(batch, future)
        path, delta = policy.sample(condition, 1, torch.device("cpu"), generator, 25)
        assert path.shape == (1, 10, 2) and delta.shape == (1, 6, 2)
        assert torch.isfinite(path).all() and torch.isfinite(delta).all()
    if with_backbone:
        from method.full_diffusion2.perception import FrozenPlannerPerception
        perception = FrozenPlannerPerception(ROOT / "ckps/full_diffusion/backbone/all_towns_seed1")
        assert all(not p.requires_grad for p in perception.parameters())
    result = {"passed": True, "strict_components": counts, "runtime_tensors_equal_original": True,
        "synthetic_world_and_25_ddim_forward": True, "path_shape": list(path.shape),
        "temporal_delta_shape": list(delta.shape), "frozen_tfpp_strictly_loaded": with_backbone}
    print(json.dumps(result))
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("download", "verify", "prepare", "smoke"))
    parser.add_argument("--assets-dir", type=Path, default=ROOT / "ckps/nav_cvci_ds8794/assets")
    parser.add_argument("--carla-root")
    parser.add_argument("--with-backbone", action="store_true")
    args = parser.parse_args()
    assets = args.assets_dir.expanduser().resolve()
    if args.operation == "download":
        assets.mkdir(parents=True, exist_ok=True)
        for name, row in manifest()["assets"].items():
            target = assets / name
            if target.exists():
                if digest(target) != row["sha256"]: raise RuntimeError("Different existing asset: " + str(target))
                continue
            subprocess.run(["gh", "release", "download", TAG, "--repo", REPO,
                            "--pattern", name, "--dir", str(assets)], check=True)
        verify(assets)
        print("All release assets downloaded and SHA256 verified")
    elif args.operation == "verify":
        verify(assets)
        print("All release assets match manifest.json")
    elif args.operation == "prepare":
        print(prepare(assets, args.carla_root))
    else:
        smoke(assets, args.with_backbone)

if __name__ == "__main__": main()
