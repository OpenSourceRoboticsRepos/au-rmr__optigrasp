"""Suction-seal PROXY on public RGB-D images (HOPE val, BOP format). Our own test, not the paper's metric or its data.

For each object crop: grasp from the RGB image only; the depth image then tells how flat a cup-sized disc is at the
predicted pixel, at the mask centroid, at random mask points, at the deepest mask point and at the flattest point.
Usage: HOPE_DIR=<folder with 000001...> OUT_DIR=<folder> python docker/hope_proxy.py
"""
import csv
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch

import optigrasp

RADIUS, MIN_VALID, MIN_ON, MAX_RMS, NRAND, NFLAT = 0.0175, 0.8, 0.95, 2.0, 20, 150
DEV = os.environ.get("DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")


def disc(depth, mask, cam, px, z0):
    """Plane fit (total least squares) of the depth points in the disc. Returns rms mm, valid, on-mask, normal, seal."""
    fx, fy, cx, cy = cam
    r = fx * RADIUS / z0
    x0, y0, n = int(px[0]), int(px[1]), int(np.ceil(r))
    step = max(1, n // 16)
    dy, dx = np.mgrid[-n:n + 1:step, -n:n + 1:step]
    keep = dx ** 2 + dy ** 2 <= r * r
    xs, ys = x0 + dx[keep], y0 + dy[keep]
    ins = (xs >= 0) & (ys >= 0) & (xs < depth.shape[1]) & (ys < depth.shape[0])
    total, xs, ys = len(xs), xs[ins], ys[ins]
    on = mask[ys, xs].sum() / total
    z = depth[ys, xs]
    v = z > 0
    valid = v.sum() / total
    if v.sum() < 10:
        return np.nan, valid, on, np.full(3, np.nan), False
    z = z[v]
    pts = np.stack([(xs[v] - cx) * z / fx, (ys[v] - cy) * z / fy, z], 1)
    val, vec = np.linalg.eigh(np.cov(pts.T, bias=True))
    nrm = vec[:, 0] * (-1 if vec[2, 0] > 0 else 1)
    rms = 1000 * np.sqrt(max(val[0], 0))
    return rms, valid, on, nrm, bool(valid >= MIN_VALID and on >= MIN_ON and rms <= MAX_RMS)


def main():
    model = optigrasp.load_model(os.environ["OPTIGRASP_WEIGHTS"], device=DEV)
    rng = np.random.default_rng(0)
    rows, skipped = [], 0
    for scene in sorted(p for p in Path(os.environ["HOPE_DIR"]).iterdir() if p.is_dir()):
        cams = json.loads((scene / "scene_camera.json").read_text())
        infos = json.loads((scene / "scene_gt_info.json").read_text())
        gts = json.loads((scene / "scene_gt.json").read_text())
        for im, info in infos.items():
            stem = f"{int(im):06d}"
            bgr = cv2.imread(str(next((scene / "rgb").glob(stem + ".*"))))
            depth = cv2.imread(str(scene / "depth" / f"{stem}.png"), cv2.IMREAD_UNCHANGED) * cams[im]["depth_scale"] / 1000.0
            k = cams[im]["cam_K"]
            cam = (k[0], k[4], k[2], k[5])
            for i, gi in enumerate(info):
                mask = cv2.imread(str(scene / "mask_visib" / f"{stem}_{i:06d}.png"), cv2.IMREAD_UNCHANGED) > 0
                zs = depth[mask & (depth > 0)]
                if gi["visib_fract"] < 0.8 or len(zs) == 0:
                    skipped += 1
                    continue
                zm = float(np.median(zs))
                if mask.sum() < 2 * np.pi * (cam[0] * RADIUS / zm) ** 2:
                    skipped += 1
                    continue
                ys, xs = np.nonzero(mask)
                cen = np.array([xs.mean(), ys.mean()])
                pick = rng.choice(len(xs), NRAND + NFLAT, replace=len(xs) < NRAND + NFLAT)
                edge = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
                deep = np.unravel_index(edge.argmax(), edge.shape)[::-1]
                row = {"scene": scene.name, "image": im, "inst": i, "obj": gts[im][i]["obj_id"], "z": zm,
                       "cx": cen[0], "cy": cen[1], "radius_px": cam[0] * RADIUS / zm, "edge_max": float(edge.max())}
                for tag, scale in (("og", 2.0), ("og13", 1.3)):
                    side = int(min(scale * max(np.ptp(xs) + 1, np.ptp(ys) + 1), *mask.shape))
                    ox = int(np.clip((xs.min() + xs.max()) / 2 - side / 2, 0, mask.shape[1] - side))
                    oy = int(np.clip((ys.min() + ys.max()) / 2 - side / 2, 0, mask.shape[0] - side))
                    win = np.s_[oy:oy + side, ox:ox + side]
                    g = optigrasp.predict(model, bgr[win], mask[win].astype(np.uint8), device=DEV)
                    px = g.pixel + [ox, oy]
                    rms, val, on, nrm, seal = disc(depth, mask, cam, px, zm)
                    ray = np.array([(px[0] - cam[2]) / cam[0], (px[1] - cam[3]) / cam[1], 1.0])
                    row.update({f"{tag}_x": px[0], f"{tag}_y": px[1], f"{tag}_roll": g.roll, f"{tag}_pitch": g.pitch,
                                f"{tag}_aff": float(g.affordance.max()), f"{tag}_rms": rms, f"{tag}_valid": val,
                                f"{tag}_on": on, f"{tag}_seal": int(seal), f"{tag}_nx": nrm[0], f"{tag}_ny": nrm[1],
                                f"{tag}_nz": nrm[2], f"{tag}_edge": float(edge[px[1], px[0]]),
                                f"{tag}_rayx": ray[0], f"{tag}_rayy": ray[1]})
                for tag, px in (("cen", cen), ("deep", deep)):
                    rms, val, on, _, seal = disc(depth, mask, cam, px, zm)
                    row.update({f"{tag}_rms": rms, f"{tag}_valid": val, f"{tag}_on": on, f"{tag}_seal": int(seal)})
                res = [disc(depth, mask, cam, (xs[j], ys[j]), zm) for j in pick]
                rnd = res[:NRAND]
                row["rnd_seal"] = np.mean([r[4] for r in rnd])
                row["rnd_rms"] = np.nanmedian([r[0] for r in rnd] + [np.inf])
                good = [r[0] for r in res[NRAND:] if r[1] >= MIN_VALID and r[2] >= MIN_ON]
                row["flat_rms"] = min(good) if good else np.nan
                row["flat_seal"] = int(any(r[4] for r in res[NRAND:]))
                rows.append(row)
    with open(Path(os.environ["OUT_DIR"]) / "hope_proxy.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)
    print(f"[proxy] {len(rows)} crops, {skipped} instances skipped by the size and visibility rule")


if __name__ == "__main__":
    main()
