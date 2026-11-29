"""Load the released OCC-only WM and predict six fixed-frame future BEV features."""
import hashlib
from pathlib import Path
import torch
from method.full_diffusionv8.world_network import ActionBEVWorldModel
from method.full_diffusionv8.world_geometry import align_to_anchor

CHECKPOINT_SHA256 = "f39f11167957c3e6713f463310e5779d344b9ba55d1cd521fb37666cfd3c8a60"
DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[2] / "ckps/irwm_bev_t_occ_only/release/epoch_17.pt"

def load_world(checkpoint=DEFAULT_CHECKPOINT, device="cpu"):
    checkpoint=Path(checkpoint)
    digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != CHECKPOINT_SHA256:
        raise ValueError("This loader requires the selected OCC-only epoch17 release")
    state=torch.load(checkpoint,map_location="cpu",weights_only=False)
    training=state["training"]["training_config"]
    if (state["progress"]["epoch"] != 17 or not training["occupancy_only"]
            or training["initialization"] != "scratch"
            or state["dataset"]["query_times_seconds"] != [.5,1.,1.5,2.,2.5,3.]):
        raise ValueError("Unexpected training or time-interface provenance")
    model=ActionBEVWorldModel(**state["config"]["model"])
    model.load_state_dict(state["model"],strict=True)
    return model.to(device).eval()

def predict_future(model, history_bev, history_poses, temporal_delta, speed):
    """Return [B,6,64,64,64], all maps in the current observation's ego frame.

    history_bev: [B,3,64,64,64], TF++ features at -0.5,-0.25,0 seconds.
    history_poses: [B,3,3], each source pose (x,y,yaw radians) in current ego.
    temporal_delta: [B,6,2], consecutive metric XY displacements for 0.5s
        intervals, all expressed in current ego coordinates.
    speed: [B] or [B,1], current measured speed in m/s.

    Differentiable by default so planning loss can update the WM in joint work.
    Use torch.inference_mode() around this call for deployment.
    """
    if history_bev.ndim != 5 or history_bev.shape[1:] != (3,64,64,64):
        raise ValueError("Expected three historical TF++ feature maps")
    if history_poses.shape != (len(history_bev),3,3):
        raise ValueError("Expected relative source poses [B,3,(x,y,yaw)]")
    aligned,valid=align_to_anchor(history_bev.flatten(0,1),history_poses.flatten(0,1))
    aligned=aligned.unflatten(0,(len(history_bev),3))
    valid=valid.unflatten(0,(len(history_bev),3))
    return model(aligned,valid,temporal_delta,speed)
