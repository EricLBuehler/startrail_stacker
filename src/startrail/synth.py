"""Synthetic star trail sequences with known ground truth, for testing the pipeline.

Renders a night scene from a fixed camera: a sky glow, stars that turn about
a pole, and a dark textured foreground with a lit window. Each frame gets
Bayer sampling, shot and read noise, and fixed hot pixels. The camera can
creep, be bumped part-way through, and shake during single exposures.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

CFA = np.array([[0, 1], [1, 2]])  # RGGB
BLACK = 512.0
WHITE = 16383.0
WB = np.array([2.0, 1.0, 1.5])  # camera multipliers that the pipeline must undo


def _fnoise(shape, sigmas, rng):
    out = np.zeros(shape, np.float32)
    for s in sigmas:
        n = cv2.GaussianBlur(rng.standard_normal(shape).astype(np.float32), (0, 0), s)
        out += n / n.std() * s
    return out / out.std()


def make_ground(H: int, W: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Foreground brightness (H, W, 3) in white-balanced units and its mask (1 = ground, 0 = sky)."""
    x = np.arange(W, dtype=np.float32)
    ridge = 0.72 * H + 0.06 * H * _fnoise((1, W), [W / 40, W / 12, W / 4], rng)[0]
    for _ in range(max(6, W // 60)):  # trees
        cx, hgt, wid = rng.uniform(0, W), rng.uniform(0.04, 0.16) * H, rng.uniform(4, 14)
        ridge = np.minimum(ridge, ridge.mean() - hgt * np.clip(1 - np.abs(x - cx) / wid, 0, 1))
    yy = np.arange(H, dtype=np.float32)[:, None]
    mask = np.clip(yy - ridge[None, :] + 0.5, 0, 1)
    texture = 1 + 0.5 * _fnoise((H, W), [1.2, 3, 8], rng)
    level = 22.0 * np.clip(texture, 0.2, 3)  # dim, a few tens of data numbers
    ground = level[..., None] * np.array([1.0, 0.95, 0.8], np.float32)
    # A lit window: bright, fixed, extended.
    wy, wx = int(0.86 * H), int(0.3 * W)
    ground[wy : wy + max(6, H // 60), wx : wx + max(10, W // 60)] = np.array([2600.0, 1900.0, 800.0])
    return ground.astype(np.float32), mask.astype(np.float32)


def generate(out: Path, frames=40, sensor=(800, 1200), seed=0, stars=350, pole=(0.62, 0.3), step_deg=0.35,
             sky_dn=140.0, creep=(0.0, 0.0), bump=None, shaken=(), hot=120, gain_e_per_dn=1.2, read_dn=3.5,
             psf=0.85, duty=0.97, darks=0):  # fmt: skip
    """Write `frames` synthetic .npz raw files plus truth.npz into `out`.

    pole is the centre of rotation as a fraction of (width, height). creep is
    the camera drift per frame in pixels; bump is (frame, dx, dy): from that
    frame on the camera sits that much further over. Frames listed in `shaken`
    are blurred as if the camera vibrated during the exposure. With `darks`,
    that many lens-cap frames go into a "darks" subfolder.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    H, W = sensor
    ground, mask = make_ground(H, W, rng)
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    glow = sky_dn * (0.7 + 0.6 * yy / H)  # brighter towards the horizon
    sky = glow[..., None] * np.array([0.9, 1.0, 1.25], np.float32)

    px, py = pole[0] * W, pole[1] * H
    reach = float(np.hypot(max(px, W - px), max(py, H - py)))
    r = reach * np.sqrt(rng.uniform(0.0004, 1, stars))
    phi = rng.uniform(0, 2 * np.pi, stars)
    flux = 900.0 * rng.uniform(0.02, 1, stars) ** -1.1  # total data numbers a star delivers per frame
    temp = rng.uniform(-1, 1, stars)[:, None]
    colour = np.clip(np.array([1.0, 1.0, 1.0]) + temp * np.array([0.35, 0.0, -0.45]), 0.3, 2).astype(np.float32)

    step = np.radians(step_deg)
    hot_yx = np.stack([rng.integers(0, H, hot), rng.integers(0, W, hot)], 1)
    hot_dn = 40.0 * rng.uniform(0.02, 1, hot) ** -1.2

    shifts = np.zeros((frames, 2))
    truth_sum = np.zeros((H, W, 3), np.float64)
    truth_max = np.zeros((H, W, 3), np.float32)
    for i in range(frames):
        shifts[i] = np.array(creep) * i + (np.array(bump[1:]) if bump is not None and i >= bump[0] else 0)
        # Each star smears along its arc for the open part of the frame's interval.
        arc = r * step * duty
        k = int(np.clip(np.ceil(arc.max() * 2), 2, 400))
        a = phi[:, None] + step * (i + duty * (np.arange(k)[None, :] + 0.5) / k)
        sx, sy = (px + r[:, None] * np.cos(a)).ravel(), (py + r[:, None] * np.sin(a)).ravel()
        f = np.repeat(flux / k, k)[:, None] * np.repeat(colour, k, axis=0)
        x0, y0 = np.floor(sx).astype(int), np.floor(sy).astype(int)
        fx, fy = (sx - x0).astype(np.float32), (sy - y0).astype(np.float32)
        img = np.zeros((H, W, 3), np.float32)
        for dy, dx, wgt in ((0, 0, (1 - fx) * (1 - fy)), (0, 1, fx * (1 - fy)), (1, 0, (1 - fx) * fy), (1, 1, fx * fy)):
            ok = (x0 + dx >= 0) & (x0 + dx < W) & (y0 + dy >= 0) & (y0 + dy < H)
            np.add.at(img, (y0[ok] + dy, x0[ok] + dx), f[ok] * wgt[ok, None])
        img = cv2.GaussianBlur(img, (0, 0), psf)
        scene = (sky + img) * (1 - mask[..., None]) + ground * mask[..., None]
        truth_sum += scene
        np.maximum(truth_max, scene, out=truth_max)

        shot = scene
        if i in shaken:
            kern = np.zeros((7, 7), np.float32)
            kern[3, :] = 1 / 7
            shot = cv2.filter2D(shot, -1, kern, borderType=cv2.BORDER_REPLICATE)
        if np.any(shifts[i]):
            M = np.array([[1, 0, shifts[i, 0]], [0, 1, shifts[i, 1]]], np.float32)
            shot = cv2.warpAffine(shot, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        cam = np.clip(shot, 0, None) / WB.astype(np.float32)
        mosaic = np.empty((H, W), np.float32)
        for ty in range(2):
            for tx in range(2):
                mosaic[ty::2, tx::2] = cam[ty::2, tx::2, CFA[ty, tx]]
        mosaic[hot_yx[:, 0], hot_yx[:, 1]] += hot_dn
        e = rng.poisson(mosaic * gain_e_per_dn).astype(np.float32) / gain_e_per_dn
        dn = e + rng.normal(0, read_dn, e.shape).astype(np.float32) + BLACK
        bayer = np.clip(np.round(dn), 0, WHITE).astype(np.uint16)
        np.savez(out / f"synth_{i:04d}.npz", bayer=bayer, cfa=CFA, black=np.full((2, 2), BLACK), white=WHITE, wb=WB)
    if darks:
        (out / "darks").mkdir(exist_ok=True)
        for i in range(darks):
            mosaic = np.zeros((H, W), np.float32)
            mosaic[hot_yx[:, 0], hot_yx[:, 1]] += hot_dn
            e = rng.poisson(mosaic * gain_e_per_dn).astype(np.float32) / gain_e_per_dn
            dn = e + rng.normal(0, read_dn, e.shape).astype(np.float32) + BLACK
            bayer = np.clip(np.round(dn), 0, WHITE).astype(np.uint16)
            np.savez(out / "darks" / f"dark_{i:04d}.npz", bayer=bayer, cfa=CFA, black=np.full((2, 2), BLACK), white=WHITE, wb=WB)
    truth = {
        "mean": (truth_sum / frames).astype(np.float32),  # white-balanced data numbers above black
        "max": truth_max,
        "shifts": shifts,
        "hot_yx": hot_yx,
        "hot_dn": hot_dn,
        "ground": mask,
        "shaken": np.array(sorted(shaken), dtype=np.int64),
    }
    np.savez(out / "truth.npz", **truth)
    return truth


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="startrail-synth", description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--width", type=int, default=1800)
    ap.add_argument("--height", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bump", type=float, nargs=3, metavar=("FRAME", "DX", "DY"), help="bump the camera at FRAME by (DX, DY) pixels")
    ap.add_argument("--creep", type=float, nargs=2, metavar=("DX", "DY"), default=(0.0, 0.0), help="camera drift per frame, pixels")
    ap.add_argument("--shaken", type=int, nargs="*", default=(), help="frames blurred by vibration")
    ap.add_argument("--darks", type=int, default=0, help="also write this many dark frames into OUT/darks")
    a = ap.parse_args(argv)
    bump = (int(a.bump[0]), a.bump[1], a.bump[2]) if a.bump else None
    generate(a.out, a.frames, (a.height, a.width), a.seed, bump=bump, creep=tuple(a.creep), shaken=tuple(a.shaken), darks=a.darks)
    print(f"wrote {a.frames} frames to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
