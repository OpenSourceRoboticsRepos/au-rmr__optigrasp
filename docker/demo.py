"""Demo: the released OptiGrasp weights on the 4 recorded workcell crops, compared with the recorded outputs.

CPU by default, GPU when one is visible. Same tolerances as tests/test_reference.py. This shows that the released
code does what it did on the workcell; it is not a grasp success rate.
"""
import hashlib
import os
import sys
import tempfile
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch

import optigrasp

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SHA = "0da4738de666148a893f0c08d0f3aaeaf5fbe2a81d4e450d8985d688379360b3"
DATA = Path(__file__).resolve().parent.parent / "tests" / "data"


def own_grasp(aff, roll, pitch, shape):
    """Post-processing written again from the documentation, without the package's code."""
    best = max(range(aff.size), key=aff.ravel().__getitem__)
    y, x = divmod(best, aff.shape[1])
    px = (int(x * shape[1] / 224), int(y * shape[0] / 224))
    return px, ((roll[y, x] - 0.5) * 40, (pitch[y, x] - 0.5) * 20)


def main():
    weights = os.environ["OPTIGRASP_WEIGHTS"]
    if hashlib.sha256(Path(weights).read_bytes()).hexdigest() != SHA:
        sys.exit("[demo] RESULT: FAIL (weights checksum)")
    device = os.environ.get("DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(os.environ.get("OUT_DIR") or tempfile.mkdtemp(prefix="optigrasp_"))
    print(f"[demo] torch {torch.__version__}, device {device}, weights sha256 ok")
    model = optigrasp.load_model(weights, device=device)
    ok, raw = True, {}
    runs = sorted(p for p in DATA.iterdir() if p.is_dir())
    fig, axes = plt.subplots(2, len(runs), figsize=(4 * len(runs), 6.5))
    print(f"{'crop':12s} {'pixel':>10s} {'roll':>7s} {'pitch':>7s} {'d_map':>9s} {'d_px':>5s} {'d_deg':>7s} on_mask  ms")
    for ax, run in zip(axes.T, runs):
        bgr = cv2.imread(str(run / "rgb.png"), cv2.IMREAD_UNCHANGED)
        mask = cv2.imread(str(run / "mask.png"), cv2.IMREAD_UNCHANGED)
        want = np.load(run / "expected.npz")
        t = time.time()
        g = optigrasp.predict(model, bgr, mask, device=device)
        ms = 1000 * (time.time() - t)
        dm = max(float(np.abs(a - want[k]).max())
                 for a, k in ((g.affordance, "affordance"), (g.roll_map, "roll"), (g.pitch_map, "pitch")))
        dp = float(np.linalg.norm(g.pixel_net - want["grasp_point"]))
        ang = np.degrees([g.roll, g.pitch])
        da = float(np.abs(ang - np.degrees(want["grasp_angle"])).max())
        px, own = own_grasp(g.affordance, g.roll_map, g.pitch_map, mask.shape)
        same = px == tuple(g.pixel) and np.allclose(own, ang, atol=1e-4)
        on = "empty" if not mask.any() else str(bool(mask[g.pixel[1], g.pixel[0]]))
        good = dm <= 0.02 and dp <= 3 and da <= 1 and same and on != "False"
        ok &= good
        print(f"{run.name:12s} {str(tuple(int(v) for v in g.pixel)):>10s} {ang[0]:7.2f} {ang[1]:7.2f} {dm:9.2e} {dp:5.1f}"
              f" {da:7.4f} {on:7s} {ms:4.0f} {'ok' if good else 'BAD'}")
        raw.update({f"{run.name}_{k}": v for k, v in (
            ("affordance", g.affordance), ("roll", g.roll_map), ("pitch", g.pitch_map),
            ("pixel", g.pixel), ("pixel_net", g.pixel_net), ("deg", ang))})
        rgb = bgr[..., ::-1]
        ax[0].imshow(rgb)
        if mask.any():
            ax[0].contour(mask > 0, [0.5], colors="cyan", linewidths=1)
        ax[0].plot(*g.pixel, "o", mfc="none", mec="red", ms=14, mew=2)
        ax[0].set_title(f"{run.name}\nroll {ang[0]:.1f}, pitch {ang[1]:.1f} deg" + ("" if mask.any() else " (empty mask)"))
        ax[1].imshow(g.affordance, vmin=0, vmax=1, extent=(0, mask.shape[1], mask.shape[0], 0))
        ax[1].set_title("affordance")
        for a in ax:
            a.axis("off")
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / "grasps.png", dpi=80)
    np.savez_compressed(out / f"maps_{device}.npz", **raw)
    print(f"[demo] figure and maps in {out}")
    print(f"[demo] RESULT: {'PASS' if ok else 'FAIL'} ({len(runs)} crops against the recorded workcell outputs)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
