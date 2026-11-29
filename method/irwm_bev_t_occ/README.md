# OCC-only trajectory-conditioned BEV world model

This branch publishes the standalone WM trained from scratch for 24 epochs.
The selected checkpoint is epoch 17, chosen on the fixed 44-route development
set by mean vehicle/pedestrian IoU. No planner or E2E weights initialize this WM.

- Weights: [epoch_17.pt](../../ckps/irwm_bev_t_occ_only/release/epoch_17.pt), 59,384,015 bytes.
- SHA256: f39f11167957c3e6713f463310e5779d344b9ba55d1cd521fb37666cfd3c8a60.
- Validation: vehicle IoU 61.50%, pedestrian IoU 43.31%, their mean 52.41%.
  All-present-class pooled mIoU 65.56%.
- Training objective: masked 2D semantic occupancy cross-entropy only.
  Feature MSE/NMSE values in validation reports are diagnostics, not losses.
- Label source: Garage bev_semantics, 11 classes, projected to 64x64 at 1m/cell.
  The TF++ semantic decoder and backbone remain frozen.
- History: TF++ BEV features at -0.5,-0.25,0 seconds.
- Action: six consecutive XY displacements in metres for 0.5s intervals.
- Forecast: six [64,64,64] feature maps at 0.5,1.0,...,3.0 seconds.
  Every output map stays in the input observation's current ego frame.
  Tensor width is ego x forward; tensor height is ego y right.
- Model: multiscale recurrent BCDE, hidden 192 and coarse 384.
- Training: seed 901, global batch 32 (8x4), AdamW 2e-4, weight decay 0.01,
  500 warmup updates; 237,351 train samples, 2,223 validation samples/44 routes.
  Selection does not use the subsequently captured dev50 set.

## Load and predict

Run from the repository root with a PyTorch version providing
torch.nn.attention.sdpa_kernel. The inference loader itself needs PyTorch and
the shipped model source; it does not need the old WM initialization checkpoint
or local datasets.

~~~python
import torch
from method.irwm_bev_t_occ.release import load_world, predict_future

device = "cuda"
wm = load_world(device=device)
# history_bev: [B,3,64,64,64] frozen TF++ observations
# history_poses: [B,3,3], each historical (x,y,yaw) in current ego frame
# temporal_delta: [B,6,2] metric increments, not normalized coordinates
# speed: [B] current measured m/s
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    future_bev = predict_future(wm, history_bev, history_poses, temporal_delta, speed)
assert future_bev.shape[1:] == (6,64,64,64)
~~~

Use method.irwm_bev_t.interface.deltas_from_positions if a caller provides six
absolute positions. Existing planner last_temporal_delta is already increments;
do not difference it again. Rebase prior endpoints into current ego before
constructing a shifted action sequence. Sampling a shorter common horizon
requires an explicit validity mask, as in full_diffusionv8.world.JointBCDE.

The release.py call remains differentiable for later joint planning loss.
The original standalone training code is train.py; launch.py is LSF-specific.
Use config_occ_only_scratch.json as the exact historical run configuration.
The portable example under ckps/irwm_bev_t_occ_only/release describes path
overrides. Original absolute paths/allocations are provenance, not portable defaults.
For scratch retraining, world.checkpoint supplies checkpoint-interface metadata
to runtime.Checkpoints; initialization=scratch still creates fresh model weights.

## Reproduction dependencies

The raw Garage/PDM-Lite images, LiDAR and semantic labels, historical TF++ feature
cache, source motion metadata and TF++ backbone weights are external data.
They are not embedded in this source release. The pinned teacher identity is
0ff5062a234f5919385957c4b46df8a10adcf09a88a427198e0e2e655b5935cb.
Keep feature extraction/normalization, poses and teacher configuration identical.
The exact fixed sample and route lists are included under
docs/irwm_bev_t_occ_only/dev44_protocol with original checksums.

Best epoch 17 contains model weights, architecture/interface, validation and
training provenance. It does not contain optimizer state. The latest epoch 24
checkpoint with optimizer/scheduler/RNG is retained on the training server.
