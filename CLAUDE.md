# CLAUDE.md

OptiGrasp (IROS 2025, arXiv 2409.19494): suction grasp pixel and two angles from one RGB crop and an object mask.
Inference only; training code is in Soofiyan/NBV-GP (see `docs/training.md`).

## Architecture
- `src/optigrasp/grasp.py`: `load_model`, `preprocess` (squash to 224 x 224, bicubic, no antialiasing), `predict` (argmax of the affordance map).
- `src/optigrasp/model.py`: DINOv2 ViT-S/14 backbone + DPT head with affordance, roll and pitch maps, multiplied by the mask.
- `src/optigrasp/_dinov2/`: vendored DINOv2. `tests/`: 4 workcell crops with recorded outputs (the tests need CUDA).
- Angles: roll = about the image's vertical axis (+-20 deg), pitch = about the horizontal axis (+-10 deg).

## Docker
- Build: `docker build -t osrr/au-rmr__optigrasp:demo .` (weights are fetched and checked by sha256 at build time).
- Demo: `docker run --rm --init --network none [--gpus all] osrr/au-rmr__optigrasp:demo`; about 7 s, prints `[demo] RESULT: PASS`.
- Tests: `docker run --rm --gpus all osrr/au-rmr__optigrasp:demo python -m pytest -v -p no:cacheprovider tests`
- `docker/checks.py`: behaviour checks (flip, rotation, shift, brightness, masks). Needs `OUT_DIR`.
- `docker/hope_proxy.py`: flatness proxy on HOPE val (BOP format). Needs `HOPE_DIR`, `OUT_DIR`. Not the paper's metric.
