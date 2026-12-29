---
venue: IROS
year: 2025
repo: au-rmr__optigrasp
url: https://github.com/au-rmr/optigrasp
commit: e2de532
paper: "OptiGrasp: Optimized Grasp Pose Detection Using RGB Images for Warehouse Picking Robots"
languages: Python
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, docker/demo.py, docker/checks.py, docker/hope_proxy.py
base_image: python:3.10-slim-bookworm
gpu_required: optional
data: bundled (4 workcell crops); weights 100 MB from the GitHub release; HOPE val 154 MB for our own proxy test
demo: released weights on the 4 recorded workcell crops, compared with the recorded outputs; table, figure, PASS/FAIL
run_command: docker build -t osrr/au-rmr__optigrasp:demo . && docker run --rm --init --network none osrr/au-rmr__optigrasp:demo
result: partial
result_detail: "5/5 upstream tests pass on GPU; GPU and CPU give the recorded pixel on 4/4 crops (maps within 0.007, angles within 0.006 deg); no paper number could be reproduced (robot trials, evaluation images and labels not public)"
fixes: "wheels-only install over PyPI + PyTorch indexes; weights placed so that the non-root user can read them; no upstream file changed"
image_size: 5.7 GB
build_minutes: 8
work_minutes: 20
date: "2026-12-29"
---
## Summary
The released model runs and repeats what the original code did on the workcell, on GPU and CPU. That checks the port, not the paper: none of the success rates can be recomputed from public material. In our own flatness test on public RGB-D images the predicted point is much better than a random point on the object, but not better than the mask centroid. The predicted angles follow the surface orientation.
## Repository
Inference code, 4 crops with recorded outputs, and weights (release v0.1.0, sha256 as in the README). Not public, as far as we found: evaluation or synthetic images, labels, robot code. Looked at: this repository and its release; the file list of Soofiyan/NBV-GP (Depth-Anything assets, label generator, a run log; no dataset, no releases); optigrasp.github.io, the site named in the paper (HTTP 404).
## Steps
1. The pass criterion was written before the first run (`criterion.txt`); later additions are marked "post hoc".
2. First build failed: the PyTorch index offered `typing_extensions` only as source. Fixed by resolving over both indexes, wheels only (torch 2.5.1+cu121).
3. First run failed: weights not readable by the non-root user (`ADD --chmod=644` on a new folder). Moved to `/opt`. All runs on a Quadro P3000.
## Result
```
crop              pixel    roll   pitch     d_map  d_px   d_deg on_mask       (GPU; CPU gives the same pixels and angles)
24_12_10_41  (275, 200)  -18.80    0.05  1.09e-03   0.0  0.0033 True
24_12_10_57  (185, 270)   -4.60    7.10  9.69e-04   0.0  0.0019 True
24_12_16_33   (213, 66)   -2.80   -0.33  4.72e-03   0.0  0.0056 empty
24_12_24_24   (279, 52)    6.13   -1.24  6.74e-03   0.0  0.0034 True
[demo] RESULT: PASS (4 crops against the recorded workcell outputs)
```
CPU maximum map difference: 0.0068. Our own post-processing gives the same pixels and angles. The README states 0.003 for the maps on an RTX-class GPU; the porting notes state 0.008.
Time per crop, 2 CPU threads: 26 ms on the GPU, 225 ms on the CPU.

**Which model is it?** ViT-S/14, while the paper says ViT-base. All 175 backbone tensors equal the public Depth-Anything ViT-S weights, so the backbone was frozen, as described. The DPT head was changed by training; 10 tensors in unused branches still equal Depth-Anything's, so it started from those weights. This fits the first row of Table V (DPT fine-tuned: 88.9 % real) better than the second (not fine-tuned: 82.3 %), although 82.3 % is the paper's headline number.

**Behaviour on the 4 crops** (no labels: a description, not accuracy; pixels of the crop)
| Change | Shift of the grasp pixel, per crop | Note |
|---|---|---|
| antialias=True | 18, 23, 171, 2 | 171 is about 129 network pixels, so the note's "129 px" is probably in network pixels |
| horizontal flip, mapped back | 42, 37, 127, 0 | roll changes sign on crop 1 only; on crop 4 the pixel is the same but roll is +1.3 instead of -6.1 |
| image shifted by 4 px to the right | 53, 24, 175, 2 | affordance is almost flat over the object, so the argmax jumps |
| rotation by 90/180/270 deg; brightness x0.5 to x1.5 | 0 to 182; 0 to 173 | |
| padded to square (no squash) | 35, 167, 40, 20 | |
| mask eroded or dilated by 3 or 8 px | 0 | |
| mask all zero (3 crops with a mask) | 0, 158, 48 | on the object in 1 of 3 |

- Crop 24_12_16_33 has an empty mask: the recorded grasp is on the back wall of the bin, above the bottle.
- With another object's mask the grasp follows the given mask (in 4 of 9 cases the pixel lands just outside it).
- Distance to the mask centroid 25, 111, 7 px (masks 122x160, 142x279, 117x34 px); to the mask edge 34, 25, 14 px.
- Angles: the code can only return roll within +-20 and pitch within +-10 deg; the paper says +-30 for both. From the label generator, roll turns about the image's vertical axis (the paper's yaw) and pitch about the horizontal axis (the paper's pitch). The public training script rescales the labels by 1.33 and 1.71, which we could not match to the 40/20 deg decoding.
- Label rule: a mask with labels 1 and 2 and no zero pixel selects 2; the README says the smallest non-zero label.

**Our proxy test (not the paper's metric, not warehouse bins).** HOPE val: toy groceries on a table, 637 crops of 128 physical objects in 10 scenes. "Flat" = disc of 17.5 mm radius with at least 95 % on the object, at least 80 % valid depth and plane-fit residual of at most 2 mm. The model sees RGB and mask only.
| Point | Flat | OptiGrasp minus this, 95 % interval over objects |
|---|---|---|
| OptiGrasp | 55.1 % | |
| Mask centroid | 63.6 % | -8.5 points [-16.7, 0.0] |
| Deepest mask point | 62.3 % | -7.2 [-14.9, +0.3] |
| Random mask points | 17.3 % | +37.8 [+31.6, +43.9] |
| Flattest of 150 points | 95.1 % | -40.0 [-46.2, -34.0] |

Against the centroid: borderline, equal or slightly worse. With a tighter window (1.3 x the box instead of 2 x) the difference is -12.2 [-20.6, -3.6]. The test ignores weight, balance, texture and reachability.
Angles, where the disc is flat (363 crops): mean error to the measured normal 33.9 deg, against 42.3 deg for zero angles: -8.4 [-9.9, -6.8]. Correlation with the measured tilt: 0.69 (roll), 0.84 (pitch). Most surfaces are tilted beyond the model's range. Post hoc: below 15 deg of tilt (31 crops) the model is worse than zero angles (15.6 against 8.4 deg).

**Arithmetic of the paper**
- Table III: exactly one split of 215 grasps fits all 12 rates: 77 easy, 52 medium, 86 hard. It gives 176 and 145 successes for OptiGrasp with and without angles, as printed. It gives 124 for the centroid (printed 123) and 97 for DexNet 3.0 (printed 87, so 45.1 % instead of 40.5 %).
- 176/215 is 81.9 % (Table III); the abstract and conclusion say 82.3 %.
- Table IV: 78.0 % and 48.5 % are not whole numbers of 230 objects (179 is 77.8 %, 180 is 78.3 %).
- Wilson 95 % intervals: OptiGrasp 81.9 [76.2, 86.4], without angles 67.4 [60.9, 73.4], centroid 57.2 [50.5, 63.6], DexNet 40.5 [34.1, 47.1]. The printed ranking does not depend on the errors above.
## How to reproduce
```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/au-rmr__optigrasp.git
cd au-rmr__optigrasp
docker build -t osrr/au-rmr__optigrasp:demo .
docker run --rm --init --network none osrr/au-rmr__optigrasp:demo              # add --gpus all for the GPU
docker run --rm --init --gpus all osrr/au-rmr__optigrasp:demo python -m pytest -v -p no:cacheprovider tests
# proxy test: unpack hope_val_realsense.zip from huggingface.co/datasets/bop-benchmark/hope into <data>, create <out>
docker run --rm --init --gpus all --user "$(id -u)" -v <data>/val:/hope:ro -v <out>:/out -e HOPE_DIR=/hope -e OUT_DIR=/out \
  osrr/au-rmr__optigrasp:demo python docker/hope_proxy.py
```
## Limitations / notes
- Not reproduced: Tables III, IV and V. They need the robot, the evaluation images or the synthetic labels.
- Only 4 of the 16 crops of the porting notes are public.
- The proxy criterion, crop size and thresholds are ours. The angle signs were fixed from the label generator before the run.
- Review (main session), own code on the raw files: the grasp pixels and angles were taken again from the saved maps and equal the recorded ones on 4/4 crops (largest map difference 0.0068). Proxy test: 55.1 % against 63.6 % for the centroid, -8.5 [-16.7, -0.2] with other random draws, so the interval ends at zero within its sampling noise: treat it as borderline. Angles -8.4 [-9.9, -6.8] deg on 363 crops, correlations 0.69 and 0.84. The disc measurements themselves were not recomputed from the depth images.
- Table III: an own search over all splits of 215 into three sets (at least 5 each) finds 77/52/86 as the only one that fits all 12 percentages, with sums 176, 145, 124 and 97. This assumes that every method was tried on the same 215 grasps, as the table suggests. We do not know whether the rates or the totals are the misprint.
