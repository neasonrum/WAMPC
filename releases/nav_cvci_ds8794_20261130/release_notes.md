Archive the exact single-navigation E2E + CVCI world model checkpoint evaluated on 219 Bench2Drive routes: DS87.94284, SR71.23288% (156/219). Route3800 has no score after a CARLA infrastructure failure, so this is not a complete220-route result.

Includes final joint planner/adapter/WM parameters, frozen TF++ weights, the original initializer checkpoints, and a latest checkpoint with optimizer, scheduler and all8 rank states. SHA256 checksums, exact configuration, route records, source snapshot and a portable recovery/smoke tool are included. Inference settings:25 DDIM steps, seed901,20Hz, original35km/h overspeed brake threshold.

See releases/nav_cvci_ds8794_20261130/README.md on the release branch for download and loading commands.
