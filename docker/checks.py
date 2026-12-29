"""Behaviour checks on the 4 recorded crops (no labels: descriptions, not accuracy). Writes checks.csv to OUT_DIR."""
import csv
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

import optigrasp

DATA = Path(__file__).resolve().parent.parent / "tests" / "data"
DEV = os.environ.get("DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
MODEL = optigrasp.load_model(os.environ["OPTIGRASP_WEIGHTS"], device=DEV)
ROWS = []


def run(bgr, mask):
    g = optigrasp.predict(MODEL, bgr, mask, device=DEV)
    return np.array(g.pixel, float), np.degrees([g.roll, g.pitch]), g


@torch.no_grad()
def variant(bgr, mask, antialias=False, mask_mode="bicubic"):
    """predict() again with other resizing; antialias=False and bicubic is the released behaviour."""
    rgb = torch.from_numpy(np.ascontiguousarray(bgr[..., ::-1])).permute(2, 0, 1).float() / 255
    img = TF.normalize(rgb, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    img = TF.resize(img, [224, 224], InterpolationMode.BICUBIC, antialias=antialias)
    lab = np.unique(mask)
    m = torch.from_numpy(mask == (lab[1] if len(lab) > 1 else lab[0])).float()[None].to(DEV)
    if mask_mode == "nearest":
        m = TF.resize(m, [224, 224], InterpolationMode.NEAREST)
    else:
        m = TF.resize(m, [224, 224], InterpolationMode.BICUBIC, antialias=antialias)
        if mask_mode == "clamped":
            m = m.clamp(0, 1)
    _, a, r, p = MODEL(img[None].to(DEV), m[None])
    a, r, p = (t[0, 0].cpu().numpy() for t in (a, r, p))
    y, x = np.unravel_index(a.argmax(), a.shape)
    h, w = mask.shape
    return (np.array([int(x * w / 224), int(y * h / 224)], float),
            np.array([(r[y, x] - .5) * 40, (p[y, x] - .5) * 20]), float(m.max()), float(a.max()))


def add(name, test, px, ang, ref_px, ref_ang, note=""):
    d = float(np.linalg.norm(px - ref_px))
    ROWS.append([name, test, *np.round(px, 1), *np.round(ang, 2), round(d, 1), *np.round(ang - ref_ang, 2), note])


def main():
    runs = sorted(p.name for p in DATA.iterdir() if p.is_dir())
    crops = {r: (cv2.imread(str(DATA / r / "rgb.png")), cv2.imread(str(DATA / r / "mask.png"), cv2.IMREAD_UNCHANGED))
             for r in runs}
    for name, (bgr, mask) in crops.items():
        h, w = mask.shape
        p0, a0, g0 = run(bgr, mask)
        note = f"aff_max={g0.affordance.max():.4f}"
        if mask.any():
            ys, xs = np.nonzero(mask)
            cen = np.array([xs.mean(), ys.mean()])
            edge = cv2.distanceTransform(np.pad((mask > 0).astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
            note += (f" to_centroid={np.linalg.norm(p0 - cen):.1f} to_edge={edge[int(p0[1]), int(p0[0])]:.1f}"
                     f" centroid_to_edge={edge[int(cen[1]), int(cen[0])]:.1f} edge_max={edge.max():.1f}"
                     f" bbox={np.ptp(xs) + 1}x{np.ptp(ys) + 1}")
        add(name, "reference", p0, a0, p0, a0, note)
        for label, kw in (("own_preprocess", {}), ("antialias_true", {"antialias": True}),
                          ("mask_clamped_0_1", {"mask_mode": "clamped"}), ("mask_nearest", {"mask_mode": "nearest"})):
            p, a, mm, am = variant(bgr, mask, **kw)
            add(name, label, p, a, p0, a0, f"mask_max={mm:.3f} aff_max={am:.4f}")
        # flip: grasp mapped back; roll (about the image's vertical axis) should change sign, pitch should not
        p, a, _ = run(bgr[:, ::-1].copy(), mask[:, ::-1].copy())
        add(name, "hflip_back", np.array([w - 1 - p[0], p[1]]), a * [-1, 1], p0, a0, "roll sign already undone")
        for k in (1, 2, 3):
            p, a, _ = run(np.rot90(bgr, k).copy(), np.rot90(mask, k).copy())
            for i in range(k):     # undo one counter-clockwise quarter turn at a time
                ww = w if (k - 1 - i) % 2 == 0 else h
                p = np.array([ww - 1 - p[1], p[0]])
                a = np.array([a[1], -a[0]])
            add(name, f"rot{90 * k}_back", p, a, p0, a0, "angles turned back")
        for f in (0.5, 0.75, 1.25, 1.5):
            p, a, _ = run(np.clip(bgr * f, 0, 255).astype(np.uint8), mask)
            add(name, f"brightness_{f}", p, a, p0, a0)
        for dx, dy in ((4, 0), (-4, 0), (0, 4), (0, -4), (12, 0), (-12, 0)):
            mat = np.float32([[1, 0, dx], [0, 1, dy]])
            p, a, _ = run(cv2.warpAffine(bgr, mat, (w, h), borderMode=cv2.BORDER_REPLICATE),
                          cv2.warpAffine(mask, mat, (w, h), flags=cv2.INTER_NEAREST))
            add(name, f"shift_{dx}_{dy}", p - [dx, dy], a, p0, a0)
        pad = w - h
        p, a, _ = run(cv2.copyMakeBorder(bgr, pad // 2, pad - pad // 2, 0, 0, cv2.BORDER_REPLICATE),
                      cv2.copyMakeBorder(mask, pad // 2, pad - pad // 2, 0, 0, cv2.BORDER_CONSTANT, value=0))
        add(name, "square_padded", p - [0, pad // 2], a, p0, a0, "aspect ratio kept")
        if mask.any():
            for r in (3, 8):
                ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
                for lab, fn in (("erode", cv2.erode), ("dilate", cv2.dilate)):
                    p, a, _ = run(bgr, fn(mask, ker))
                    add(name, f"mask_{lab}_{r}", p, a, p0, a0, f"on_mask={bool(mask[int(p[1]), int(p[0])])}")
            p, a, _ = run(bgr, np.zeros_like(mask))
            add(name, "mask_all_zero", p, a, p0, a0, f"on_object={bool(mask[int(p[1]), int(p[0])])}")
        for other in runs:
            if other != name and crops[other][1].any():
                m2 = cv2.resize(crops[other][1], (w, h), interpolation=cv2.INTER_NEAREST)
                p, a, _ = run(bgr, m2)
                add(name, f"mask_of_{other}", p, a, p0, a0,
                    f"on_given_mask={bool(m2[int(p[1]), int(p[0])])} on_own_object={bool(mask[int(p[1]), int(p[0])])}")
    # label rule: README says "smallest non-zero label"; try a mask without any background pixel
    bgr, mask = crops[runs[0]]
    _, m = optigrasp.preprocess(bgr, (mask + 1).astype(np.uint8), device=DEV)
    ROWS.append([runs[0], "labels_1_2_no_zero", "", "", "", "", "", "", "",
                 f"selected label {'1' if float(m.mean()) > 0.5 else '2'}; README: smallest non-zero = 1"])
    with open(Path(os.environ["OUT_DIR"]) / f"checks_{DEV}.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow("crop test x y roll pitch d_px d_roll d_pitch note".split())
        wr.writerows(ROWS)
    for r in ROWS:
        print(*r, sep=",")
    bgr, mask = crops[runs[0]]
    ts = []
    for _ in range(30 if DEV == "cuda" else 12):
        t = time.time()
        optigrasp.predict(MODEL, bgr, mask, device=DEV)
        ts.append(1000 * (time.time() - t))
    print(f"[time] {DEV} threads={torch.get_num_threads()} first {ts[0]:.0f} ms, median of the rest {np.median(ts[2:]):.1f} ms,"
          f" load {os.getloadavg()[0]:.1f}; GPU peak {torch.cuda.max_memory_allocated() / 1e6 if DEV == 'cuda' else 0:.0f} MB")


if __name__ == "__main__":
    main()
