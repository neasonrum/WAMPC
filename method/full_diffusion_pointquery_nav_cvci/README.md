# Navigation point-query E2E with CVCI future tokens

The planner strictly loads the navigation E2E epoch-10 checkpoint that scored
DS 87.37 and SR 71.69% on 219 scored Bench2Drive routes. The world model starts
from the same pretrained timed BCDE as the original CVCI experiment.

The decoder keeps navigation concat on every 10-point and 6-point query.
The CVCI sampler extracts up to 95 tokens from five predicted BEV maps after
their separate 64-to-256 projection. It uses the previous plan from t-0.25 s
with the observed ego pose. Both branches read the shared pool through their
own attention layers and sigmoid channel gates initialized at 0.01.
At 20 Hz the prior is exactly k-5, with BEV observations k-10, k-5 and k.

Reuse the previous trajectory and world supervision weights. The trajectory
loss updates planner, future reader and world model. Feature reconstruction
uses the separate world-only gradient path. TF++ stays frozen.

Use the fixed PDM-Lite dev44 index, 8 A100 across the supplied 2+2+4 allocations,
batch 32 per GPU without accumulation, and 10 additional epochs. Select by
temporal ADE on 44 routes with the established 25 DDIM steps. Periodic latest.pt
includes optimizer, scheduler, eight rolling plans, sampler cursors and RNG.
Then evaluate the selected checkpoint on the shared 220-route CARLA queue.

Differences against the prior E2E checkpoint include joint training updates
and route-stream ordering. The experiment measures the gain of the full joint
setup over the navigation E2E baseline.
