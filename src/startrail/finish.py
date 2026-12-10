"""Turning a finished stack into pictures.

`prepare` does the work that does not depend on the look: hot pixels, the
noise model, and where the trails are. `render` then makes any of the
pictures from that in a fraction of a second, at full resolution or as a
reduced preview.

The idea behind the main picture: the mean of all frames is very clean but
has no trails; the brightest value per pixel has the trails but also the
worst noise of every pixel. So the picture is the mean, plus the part of the
brightest value that noise cannot explain.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.stats import norm

from . import kernels

_XYZ_FROM_SRGB = np.array(
    [[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]]
)
VIEWS = {"clean": 0, "trails": 1, "classic": 2}
HEADROOM = 0.9  # a site this far up the sensor's range counts as blown
TRAIL_TARGET = 0.065  # where a typical trail lands, linear, before the tone curve
SKY_TARGET = 0.045  # displayed linear brightness of the typical (median) pixel at exposure 0
BLOCK = 32  # block size, in samples of one colour plane, for the noise fit
CURVE_TOP = 16.0  # brightest input, as a multiple of display white, the tone curve covers


def camera_to_srgb(cam_xyz: np.ndarray | None) -> np.ndarray:
    """Matrix from white-balanced camera RGB to linear sRGB (dcraw's method)."""
    if cam_xyz is None:
        return np.eye(3, dtype=np.float32)
    cam_rgb = np.asarray(cam_xyz, np.float64) @ _XYZ_FROM_SRGB
    cam_rgb /= cam_rgb.sum(axis=1, keepdims=True)
    return np.linalg.inv(cam_rgb).astype(np.float32)


def srgb_encode(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


_ENCODE = np.round(srgb_encode(np.arange(65536) / 65535.0) * 65535).astype(np.uint16)


def apply_flip(img: np.ndarray, flip: int) -> np.ndarray:
    """Apply the camera orientation tag (LibRaw codes)."""
    if flip == 3:
        return np.ascontiguousarray(img[::-1, ::-1])
    if flip == 5:
        return np.ascontiguousarray(np.rot90(img, 1))
    if flip == 6:
        return np.ascontiguousarray(np.rot90(img, -1))
    return img


def max_of_normals(n: int) -> tuple[float, float, float]:
    """Where the largest of n standard normal samples falls: its 30th percentile, median, and half-spread."""
    q = lambda p: float(norm.ppf(p ** (1.0 / n)))  # noqa: E731
    return q(0.30), q(0.50), 0.5 * (q(0.8413) - q(0.1587))


def noise_from_pair(a: np.ndarray, b: np.ndarray, black, cfa) -> dict | None:
    """Per-frame noise as a function of brightness, measured from two frames of the same scene.

    Their difference holds no scene, only noise (and the few stars that
    moved, which a median ignores). Differencing neighbouring same-colour
    sites as well removes any slow change of the sky between the two. Blocks
    of different brightness then give variance = A*level + B for each colour.
    Returns {"A": [3], "B": [3]} or None if the frames cannot tell.
    """
    black = np.asarray(black, np.float32)
    cfa = np.asarray(cfa)
    A, B = [0.0] * 3, [0.0] * 3
    for colour in range(3):
        ms, vs = [], []
        for p in range(2):
            for q in range(2):
                if cfa[p, q] != colour:
                    continue
                pa, pb = a[p::2, q::2][::3].astype(np.float32), b[p::2, q::2][::3].astype(np.float32)  # every third row
                d = pa - pb
                dd = d[:, :-1] - d[:, 1:]
                lv = 0.5 * (pa + pb)[:, :-1] - black[p, q]
                nby, nbx = dd.shape[0] // 16, dd.shape[1] // 48
                if nby < 2 or nbx < 2:
                    continue
                cut = lambda v: v[: nby * 16, : nbx * 48].reshape(nby, 16, nbx, 48).transpose(0, 2, 1, 3).reshape(nby * nbx, -1)  # noqa: E731
                ddb, lvb = cut(dd), cut(lv)
                mad = np.median(np.abs(ddb - np.median(ddb, axis=1, keepdims=True)), axis=1)
                ms.append(np.median(lvb, axis=1))
                vs.append((1.4826 * mad) ** 2 / 4.0)  # two frames, two sites
        if not ms:
            return None
        m, v = np.concatenate(ms).astype(np.float64), np.concatenate(vs).astype(np.float64)
        keep = np.isfinite(m) & np.isfinite(v) & (m > -50) & (m < 0.5 * float(m.max()) + 1e9)
        a_fit, b_fit = 0.0, float(np.median(v[keep]))
        for _ in range(6):
            mm, vv = m[keep], v[keep]
            if len(mm) < 20 or np.ptp(mm) < 1e-6:
                break
            wgt = 1.0 / np.maximum(a_fit * mm + b_fit, 1e-3)
            sol, *_ = np.linalg.lstsq(np.stack([mm, np.ones_like(mm)], 1) * wgt[:, None], vv * wgt, rcond=None)
            a_fit, b_fit = max(float(sol[0]), 0.0), max(float(sol[1]), 1e-3)
            rel = (v - (a_fit * m + b_fit)) / np.maximum(a_fit * m + b_fit, 1e-3)
            keep = np.isfinite(rel) & (np.abs(rel) < 0.5)
        A[colour], B[colour] = a_fit, b_fit
    return {"A": [round(x, 5) for x in A], "B": [round(x, 3) for x in B]}


def fit_noise(mu: np.ndarray, mx: np.ndarray, cfa: np.ndarray, n_frames: int) -> dict:
    """Per-frame noise as a function of brightness, read off the stack itself. A fallback: see noise_from_pair.

    In a patch of plain sky, how far the brightest moment of a Bayer cell
    sits above the cell's mean is set by the noise alone. Measuring that
    distance (its 30th percentile, so that trails crossing the patch do not
    count) over many small blocks of different brightness gives
    variance = A*level + B, here taken to be the same for every colour.
    It reads too high where nearly every pixel has had a star cross it.
    """
    z30, z50, spread = max_of_normals(n_frames)
    cell = lambda v: v[0::2, 0::2] + v[0::2, 1::2] + v[1::2, 0::2] + v[1::2, 1::2]  # noqa: E731
    m, d = cell(mu), cell(mx) - cell(mu)
    nb_y, nb_x = m.shape[0] // BLOCK, m.shape[1] // BLOCK
    a_fit, b_fit, used = 0.0, 4.0, 0
    if nb_y >= 1 and nb_x >= 1:
        cut = lambda v: v[: nb_y * BLOCK, : nb_x * BLOCK].reshape(nb_y, BLOCK, nb_x, BLOCK)[:, ::2, :, ::2]  # noqa: E731
        mb = np.median(cut(m).transpose(0, 2, 1, 3).reshape(nb_y * nb_x, -1), axis=1).astype(np.float64)
        q = np.percentile(cut(d).transpose(0, 2, 1, 3).reshape(nb_y * nb_x, -1), 30, axis=1).astype(np.float64)
        var = (np.maximum(q, 0) / z30) ** 2  # per-frame variance of the cell sum that each block implies
        keep = np.isfinite(var) & np.isfinite(mb)
        b_fit = float(np.median(var[keep])) if keep.any() else 4.0
        for _ in range(8):
            mm, vv = mb[keep], var[keep]
            if len(mm) < 8:
                break
            X = np.stack([mm, np.ones_like(mm)], 1)
            # Relative errors matter: a bright block is allowed a proportionally larger miss.
            wgt = 1.0 / np.maximum(a_fit * mm + b_fit, 1e-6)
            sol, *_ = np.linalg.lstsq(X * wgt[:, None], vv * wgt, rcond=None)
            a_fit, b_fit = float(sol[0]), float(sol[1])
            if a_fit < 0:  # brightness does not explain the noise here: use one level
                a_fit, b_fit = 0.0, float(np.median(vv))
            if b_fit <= 0:
                a_fit, b_fit = float(np.sum(mm * vv) / max(np.sum(mm * mm), 1e-9)), 4e-3
            rel = (var - (a_fit * mb + b_fit)) / np.maximum(a_fit * mb + b_fit, 1e-6)
            centre = float(np.median(rel[keep]))
            sd = 1.4826 * float(np.median(np.abs(rel[keep] - centre))) + 1e-6
            # Blocks crossed by many trails, or with something moving in them, read high. Drop those.
            new = np.isfinite(rel) & (rel < centre + 2.0 * sd) & (rel > centre - 4.0 * sd)
            if np.array_equal(new, keep):
                break
            keep = new
        used = int(keep.sum())
    # The cell's variance is the sum over its four sites: A is shared, B is split evenly.
    A = np.full((2, 2), a_fit, np.float32)
    B = np.full((2, 2), max(b_fit / 4.0, 1e-3), np.float32)
    fits = {"all": {"per_dn": round(a_fit, 5), "floor": round(max(b_fit / 4.0, 1e-3), 3), "blocks": used}}
    return {"A": A, "B": B, "k_mid": z50, "k_spread": spread, "fits": fits}


@dataclass
class Prepared:
    """A stack reduced to what every picture is made from."""

    mu: np.ndarray  # mean above black, float32 mosaic
    excess: np.ndarray  # brightest value minus what noise alone would give
    score: np.ndarray  # how surely each site lies on a trail, in standard deviations
    sky: np.ndarray  # the open sky's own glow at every site, a smooth float32 mosaic
    sky_grid: np.ndarray  # the same on a coarse grid, per colour
    A: np.ndarray
    B: np.ndarray
    k_mid: float
    cfa: np.ndarray
    white_span: float  # data numbers from black to saturation
    auto_gain: float  # exposure that puts the typical pixel at SKY_TARGET
    info: dict = field(default_factory=dict)
    is_sky: np.ndarray | None = None  # uint8, 255 where a site is plain open sky
    flow: np.ndarray | None = None  # which way the stars move, as (cos 2a, sin 2a) on a coarse grid
    pole: tuple = (0.0, 0.0)  # the point the trails circle, (x, y) in pixels
    origin: tuple = (0, 0)  # where this piece sits in the whole picture (y, x), for a cut-out window

    @property
    def shape(self):
        return self.mu.shape


GLOW_SHIFT = 7  # the sky's glow is mapped on blocks of 128 pixels


def sky_glow(mu: np.ndarray, cfa: np.ndarray) -> np.ndarray:
    """The brightness of the open sky itself across the picture, per colour, on a coarse grid.

    Open sky is smooth in the average; trees, roofs and hills are not. Blocks
    that are smooth give the sky's level directly, and the rest is filled in
    from the sky around it, so the result never goes beyond what was seen.
    """
    H, W = mu.shape
    size = 1 << GLOW_SHIFT
    nby, nbx = max(1, H // size), max(1, W // size)
    half = size // 2
    lev, cnt = np.zeros((nby, nbx, 3), np.float32), np.zeros(3, np.float32)
    rough = np.zeros((nby, nbx), np.float32)
    for a in range(2):
        for b in range(2):
            c = int(cfa[a, b])
            pl = mu[a::2, b::2][: nby * half, : nbx * half].reshape(nby, half, nbx, half)[:, ::2, :, ::2]
            pl = pl.transpose(0, 2, 1, 3).reshape(nby, nbx, -1)
            q = np.percentile(pl, [16, 50, 84], axis=2)
            lev[..., c] += q[1]
            cnt[c] += 1
            if c == 1:
                rough += 0.25 * (q[2] - q[0]) / np.maximum(q[1], 1.0)
    lev /= cnt
    # Smooth blocks are sky. "Smooth" is judged against the smoothest fifth of the picture.
    calm = float(np.percentile(rough, 20))
    is_sky = rough <= max(2.5 * calm, 0.01)
    if is_sky.mean() < 0.05:
        is_sky[:] = True
    m = is_sky.astype(np.float32)
    grid = np.empty_like(lev)
    for c in range(3):
        fill = np.full((nby, nbx), float(np.median(lev[..., c][is_sky])), np.float32)
        for sigma in (24.0, 8.0, 3.0, 1.5):  # coarse first, then finer wherever there is sky close by
            wsum = cv2.GaussianBlur(m, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
            vsum = cv2.GaussianBlur(lev[..., c] * m, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
            trust = np.clip(wsum / 0.3, 0, 1)
            fill = fill * (1 - trust) + (vsum / np.maximum(wsum, 1e-6)) * trust
        # Where the sky itself was seen, that is the answer; the fill only stands in where it was not.
        grid[..., c] = cv2.GaussianBlur(np.where(is_sky, lev[..., c], fill), (0, 0), 0.8, borderType=cv2.BORDER_REPLICATE)
    return np.maximum(grid, 0)


STREAK_BIN = 4  # streaks are looked for on a map reduced this many times
STREAK_HALF_WIDTH = 24  # pixels either side of a streak's line that are cleared


FLOW_SHIFT = 6  # the direction of the trails is mapped on blocks of 64 pixels
SMOOTH_REACH = 8.0  # how far, in pixels, a trail is averaged along itself either way


def trail_flow(eq: np.ndarray, shape) -> tuple[np.ndarray, tuple[float, float]]:
    """Which way the trails run across the picture, and the point they circle.

    `eq` is the reduced map of trail brightness (see find_streaks). Its
    brightness changes fastest across the trails, so the local direction of
    least change is the direction of travel. Where the picture has no clear
    direction (inside a tree), the direction a circle about the pole would
    have is used instead.
    """
    q = STREAK_BIN
    H, W = shape
    g = np.sqrt(np.clip(eq, 0, max(float(np.percentile(eq[::4, ::4], 99.5)), 1e-3)))
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    sig = 24.0
    jxx, jyy, jxy = (cv2.GaussianBlur(v, (0, 0), sig) for v in (gx * gx, gy * gy, gx * gy))
    step = (1 << FLOW_SHIFT) // q
    gh, gw = max(1, H >> FLOW_SHIFT), max(1, W >> FLOW_SHIFT)
    ys = np.minimum((np.arange(gh) * step + step // 2), eq.shape[0] - 1)
    xs = np.minimum((np.arange(gw) * step + step // 2), eq.shape[1] - 1)
    jxx, jyy, jxy = jxx[np.ix_(ys, xs)], jyy[np.ix_(ys, xs)], jxy[np.ix_(ys, xs)]
    norm = np.sqrt((jxx - jyy) ** 2 + 4 * jxy**2)
    coherence = norm / (jxx + jyy + 1e-9)
    # The gradient points across the trail; the trail runs at right angles to it, which flips the sign of the double angle.
    c2, s2 = -(jxx - jyy) / (norm + 1e-12), -2 * jxy / (norm + 1e-12)
    ang = 0.5 * np.arctan2(s2, c2)
    tx, ty = np.cos(ang).ravel(), np.sin(ang).ravel()
    px, py = np.meshgrid((xs * q + q / 2).astype(np.float64), (ys * q + q / 2).astype(np.float64))
    px, py = px.ravel(), py.ravel()
    w = (coherence * (jxx + jyy)).ravel().astype(np.float64)
    w /= max(float(w.max()), 1e-12)
    # Every tangent is at right angles to the line from its point to the pole: t . (pole - p) = 0.
    pole = np.array([W / 2.0, H / 2.0])
    keep = w > 0
    for _ in range(4):
        if keep.sum() < 8:
            break
        sw = np.sqrt(w[keep])
        Amat = np.stack([tx[keep], ty[keep]], 1) * sw[:, None]
        rhs = (tx[keep] * px[keep] + ty[keep] * py[keep]) * sw
        pole, *_ = np.linalg.lstsq(Amat, rhs, rcond=1e-6)
        miss = np.abs(tx * (pole[0] - px) + ty * (pole[1] - py)) / np.maximum(np.hypot(pole[0] - px, pole[1] - py), 1.0)
        keep = (w > 0) & (miss < max(2.0 * float(np.median(miss[keep])), 0.02))
    # A lens draws the trails far from the pole as stretched curves, not circles, which pulls that estimate off.
    # Close to the pole they are circles: settle the position from directions measured finely in its neighbourhood.
    if -W < pole[0] < 2 * W and -H < pole[1] < 2 * H:
        fxx, fyy, fxy = (cv2.GaussianBlur(v, (0, 0), 5.0) for v in (gx * gx, gy * gy, gx * gy))
        yy, xx = np.mgrid[0 : eq.shape[0] : 3, 0 : eq.shape[1] : 3]
        fxx, fyy, fxy = fxx[::3, ::3].ravel(), fyy[::3, ::3].ravel(), fxy[::3, ::3].ravel()
        fnorm = np.sqrt((fxx - fyy) ** 2 + 4 * fxy**2)
        fang = 0.5 * np.arctan2(-2 * fxy, -(fxx - fyy))
        ftx, fty = np.cos(fang), np.sin(fang)
        fpx, fpy = xx.ravel() * q + q / 2.0, yy.ravel() * q + q / 2.0
        fw = fnorm * (fnorm / (fxx + fyy + 1e-9)) ** 2
        for reach in (0.2, 0.12, 0.08, 0.06, 0.06):
            d = np.hypot(fpx - pole[0], fpy - pole[1])
            ok = (d < reach * max(H, W)) & (d > 40.0) & (fw > 0)
            if ok.sum() < 200:
                break
            sw = np.sqrt(fw[ok])
            for _ in range(2):
                fit, *_ = np.linalg.lstsq(np.stack([ftx[ok], fty[ok]], 1) * sw[:, None], (ftx[ok] * fpx[ok] + fty[ok] * fpy[ok]) * sw,
                                          rcond=1e-6)  # fmt: skip
                miss = np.abs(ftx[ok] * (fit[0] - fpx[ok]) + fty[ok] * (fit[1] - fpy[ok])) / np.maximum(d[ok], 1.0)
                sw = np.sqrt(fw[ok]) * (miss < 2.5 * np.median(miss) + 1e-6)
            if not np.all(np.isfinite(fit)):
                break
            pole = fit
    rho = np.arctan2(py - pole[1], px - pole[0]).reshape(gh, gw)
    trust = np.clip((coherence - 0.15) / 0.3, 0, 1)
    # Near the pole the direction turns too quickly to be measured over a neighbourhood, and the circle is exact.
    radius = np.hypot(px - pole[0], py - pole[1]).reshape(gh, gw)
    trust = trust * np.clip((radius - 450.0) / 1500.0, 0, 1)
    flow = np.stack([trust * c2 - (1 - trust) * np.cos(2 * rho), trust * s2 - (1 - trust) * np.sin(2 * rho)], 2)
    return np.ascontiguousarray(flow, np.float32), (float(pole[0]), float(pole[1]))


def find_streaks(fq: np.ndarray, eq: np.ndarray, sd: float) -> list[list[int]]:
    """Long straight streaks that a single frame put into the picture: aeroplanes, satellites, meteors.

    A star draws a short arc in each frame. Something that crosses a large
    part of the picture in a straight line within one exposure is not a
    star. Looking only at what each frame contributed as "brightest", such a
    line stands alone among short scattered arcs and a line detector finds
    it. Returns [frame, x1, y1, x2, y2] in full-size pixels.
    """
    q = STREAK_BIN
    bright = eq > 5.0 * sd
    present = np.unique(fq[bright])
    out = []
    for f in present:
        mask = (bright & (fq == f)).astype(np.uint8) * 255
        if mask.mean() > 0.05 * 255:  # a frame that owns much of the picture is not one with a streak in it
            continue
        lines = cv2.HoughLinesP(mask, 1, np.pi / 360, threshold=30, minLineLength=70, maxLineGap=8)
        if lines is None:
            continue
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            out.append([int(f), int(x1) * q, int(y1) * q, int(x2) * q, int(y2) * q])
    return out


def _clear_streaks(stack, mx: np.ndarray, streaks, black, dark, has_dark) -> int:
    """Along each streak, take the second brightest value wherever the streak's frame gave the brightest."""
    H, W = mx.shape
    cleared = 0
    for f, x1, y1, x2, y2 in streaks:
        # Go a little past both ends: the detector stops where the streak fades.
        dx, dy = x2 - x1, y2 - y1
        length = max(float(np.hypot(dx, dy)), 1.0)
        grow = 0.1 * length + 80.0
        ax, ay = x1 - dx / length * grow, y1 - dy / length * grow
        bx, by = x2 + dx / length * grow, y2 + dy / length * grow
        pad = STREAK_HALF_WIDTH + 2
        xa, xb = int(max(min(ax, bx) - pad, 0)), int(min(max(ax, bx) + pad, W))
        ya, yb = int(max(min(ay, by) - pad, 0)), int(min(max(ay, by) + pad, H))
        if xb <= xa or yb <= ya:
            continue
        mask = np.zeros((yb - ya, xb - xa), np.uint8)
        cv2.line(mask, (int(round(ax)) - xa, int(round(ay)) - ya), (int(round(bx)) - xa, int(round(by)) - ya), 1,
                 thickness=2 * STREAK_HALF_WIDTH + 1)  # fmt: skip
        cleared += kernels.take_second(mx, stack.second, stack.which, mask, f, ya, xa, black, dark, has_dark)
    return cleared


def prepare(stack, hot: bool = True, use_dark: bool = True, streaks: bool = True) -> Prepared:
    """Everything about a stack that does not depend on the look."""
    c = stack.colour
    cfa = np.asarray(c["cfa"], np.int64)
    black = np.asarray(c["black"], np.float32)
    H, W = stack.top.shape
    mu, mx = np.empty((H, W), np.float32), np.empty((H, W), np.float32)
    has_dark = bool(use_dark and stack.dark is not None)
    dark = stack.dark if has_dark else np.zeros((1, 1), np.float32)
    kernels.mean_and_max(stack.total, stack.top, max(1, stack.n_mean), black, dark, has_dark, mu, mx)
    info = {"dark_subtracted": has_dark}

    n_hot = 0
    if hot:
        mask = np.zeros((H, W), np.uint8)
        # The mean is so clean that even faintly warm pixels stand out. Scale the threshold by its grain.
        sample = mu[H // 4 : 3 * H // 4 : 3, W // 4 : 3 * W // 4 : 3]
        diff = sample[:, 2:] - sample[:, :-2]
        grain = 1.4826 * float(np.median(np.abs(diff - np.median(diff)))) / np.sqrt(2) + 1e-3
        kernels.find_spikes(mu, np.float32(0.03), np.float32(6.0 * grain), mask)
        if has_dark:  # a dark frame shows hot pixels directly
            d = stack.dark
            dsd = 1.4826 * float(np.median(np.abs(d[::7, ::7] - np.median(d[::7, ::7])))) + 1e-3
            mask |= (d > float(np.median(d[::7, ::7])) + 8.0 * dsd).astype(np.uint8)
        ys, xs = np.nonzero(mask)
        n_hot = int(len(ys))
        if n_hot and n_hot < 0.01 * H * W:
            kernels.repair_sites(mu, ys, xs)
            kernels.repair_sites(mx, ys, xs)
        elif n_hot:
            info["hot_pixel_note"] = "implausibly many hot pixels found; none were repaired"
            n_hot = 0
    info["hot_pixels"] = n_hot

    sky_grid = sky_glow(mu, cfa)
    typical_dn = float(np.median(sky_grid[..., 1]))
    sky = np.empty((H, W), np.float32)
    kernels.spread_grid(sky_grid, cfa, GLOW_SHIFT, sky)

    n = max(1, stack.n_frames)
    pair = stack.info.get("noise_pair") if isinstance(stack.info, dict) else None
    if n >= 8 and pair:
        # Noise measured directly from two frames (see pipeline). The stack cannot tell it apart from faint trails:
        # under a dark sky with a fast lens nearly every pixel has a star cross it at some point.
        _, z50, spread = max_of_normals(n)
        fit = {"A": np.asarray(pair["A"], np.float32)[cfa], "B": np.asarray(pair["B"], np.float32)[cfa], "k_mid": z50,
               "k_spread": spread, "fits": {"RGB"[k]: {"per_dn": pair["A"][k], "floor": pair["B"][k]} for k in range(3)}}  # fmt: skip
    elif n >= 8:
        fit = fit_noise(mu, mx, cfa, n)
    else:  # too few frames for the statistics: everything above the mean counts as trail
        fit = {"A": np.zeros((2, 2), np.float32), "B": np.ones((2, 2), np.float32), "k_mid": 0.0, "k_spread": 1.0, "fits": {}}
        info["cleanup_note"] = "fewer than 8 frames: noise cleanup is off"
    excess, score = np.empty((H, W), np.float32), np.empty((H, W), np.float32)
    kernels.trail_excess(mu, mx, sky, fit["A"], fit["B"], np.float32(fit["k_mid"]), np.float32(fit["k_spread"]), excess, score)
    if streaks and n >= 8 and stack.second is not None and stack.which is not None:
        found = stack.info.get("streaks") if isinstance(stack.info, dict) else None
        if found is None:
            level = float(np.sqrt(max(float(np.median(fit["A"])) * typical_dn + float(np.median(fit["B"])), 1e-6)))
            q = STREAK_BIN
            fq, eq = np.empty((H // q, W // q), np.uint16), np.empty((H // q, W // q), np.float32)
            kernels.brightest_per_block(excess, stack.which, q, fq, eq)
            found = find_streaks(fq, eq, level)
            if isinstance(stack.info, dict):
                stack.info["streaks"] = found  # saved with the stack, so it is only searched for once
        if found:
            info["streak_pixels"] = _clear_streaks(stack, mx, found, black, dark, has_dark)
            if hot and n_hot:
                kernels.repair_sites(mx, ys, xs)
            kernels.trail_excess(mu, mx, sky, fit["A"], fit["B"], np.float32(fit["k_mid"]), np.float32(fit["k_spread"]), excess, score)
        info["streaks"] = len({s[0] for s in found})
    del mx
    # A trail is a line a few pixels wide, noise is not: averaging over a small window separates them.
    score = cv2.blur(score, (5, 5), borderType=cv2.BORDER_REFLECT)
    if pair:
        # With the noise known, so is the score of plain noise: zero, give or take 0.4 (25 sites are about six cells).
        score *= np.float32(2.5)
    else:
        sub = score[::5, ::5]
        centre = float(np.median(sub))
        sd = 1.4826 * float(np.median(np.abs(sub - centre))) + 1e-6
        score -= np.float32(centre)
        score *= np.float32(1.0 / sd)
    if n < 8:
        score[:] = 99.0

    g = [mu[a::2, b::2][::4, ::4] for a in range(2) for b in range(2) if cfa[a, b] == 1]
    span = float(c["white"]) - float(black.mean())
    typical = max(float(np.median(np.concatenate([v.ravel() for v in g]))) / span, 1e-6)
    # Exposure: the picture is about the trails, so they set it. A typical trail lands at a set brightness; with
    # too few trails to say what is typical, the scene as a whole does.
    gs = [(excess[a::2, b::2][::3, ::3], score[a::2, b::2][::3, ::3]) for a in range(2) for b in range(2) if cfa[a, b] == 1]
    ev = np.concatenate([e[(s > 4.0) & (e > 0)] for e, s in gs])
    covered = len(ev) / max(1, sum(e.size for e, _ in gs))
    gain = SKY_TARGET / typical
    if covered > 0.002:
        trail = float(np.percentile(ev, 75)) / span
        gain = min(TRAIL_TARGET / max(trail, 1e-6), 8.0 * gain)
        info["trail_level"] = round(trail, 5)
    info.update(noise=fit["fits"], typical_level=round(typical, 5), trail_coverage=round(covered, 4))
    prep = Prepared(mu, excess, score, sky, sky_grid, fit["A"], fit["B"], float(fit["k_mid"]), cfa, span,
                    float(np.clip(gain, 0.25, 2000.0)), info)  # fmt: skip
    # For smoothing trails along themselves: which way they run, how far a star gets in one frame, and what is sky.
    if covered > 0.002 and n >= 8 and min(H, W) >= 256 and stack.which is not None:
        q = STREAK_BIN
        fq, eq = np.empty((H // q, W // q), np.uint16), np.empty((H // q, W // q), np.float32)
        kernels.brightest_per_block(excess, stack.which, q, fq, eq)
        prep.flow, prep.pole = trail_flow(eq, (H, W))
        prep.is_sky = np.empty((H, W), np.uint8)
        kernels.open_sky(mu, sky, np.float32(0.08), np.float32(0.16), prep.is_sky)
        info["pole"] = [round(prep.pole[0]), round(prep.pole[1])]
    return prep


@dataclass
class Look:
    """Everything that can be changed after stacking."""

    view: str = "trails"  # trails | classic | clean
    wb: str = "as-shot"  # as-shot | daylight
    warmth: float = 0.0  # -1 cooler .. +1 warmer
    exposure: float = 0.0  # stops, relative to automatic
    trails: float = 1.0  # trail brightness
    cleanup: float = 3.0  # how sure a pixel must be a trail before the brightest value is used; 0 = always
    black: float = 0.85  # how much of the sky's own glow is taken off, 0..1
    foreground: float = 1.0  # foreground brightness against the sky: 0 = black cut-out, 1 = as in the photos, more = lifted
    contrast: float = 1.3
    saturation: float = 1.7
    smooth: float = 1.0  # how far trails are averaged along themselves (1 = 8 pixels either way); 0 = off


def _tone_curve(contrast: float) -> np.ndarray:
    """Displayed brightness for each input brightness: contrast about a dark pivot, then a soft shoulder to white."""
    n = 4096
    Y = (np.arange(n + 1) / n) ** 2 * CURVE_TOP
    pivot = 0.12
    Y = pivot * np.power(Y / pivot, contrast)
    knee = 0.55
    over = np.maximum(Y - knee, 0) / (1 - knee)
    return np.where(Y <= knee, Y, knee + (1 - knee) * (1 - np.exp(-over))).astype(np.float32)


def colour_setup(colour: dict, look: Look) -> tuple[np.ndarray, np.ndarray, str]:
    """White balance multipliers (plus the clip level) and the camera -> sRGB matrix for a look."""
    daylight, as_shot = colour.get("wb_daylight"), colour.get("wb_as_shot")
    wb, used = (daylight, "daylight") if look.wb == "daylight" else (as_shot, "as-shot")
    if wb is None:
        wb, used = (as_shot, "as-shot") if as_shot is not None else (daylight, "daylight")
    if wb is None:
        wb, used = [1.0, 1.0, 1.0], "none"
    wb = np.asarray(wb, np.float64)[:3].copy()
    wb[0] *= 2.0 ** (0.6 * look.warmth)
    wb[2] *= 2.0 ** (-0.6 * look.warmth)
    matrix = colour.get("cam_srgb")
    matrix = np.asarray(matrix, np.float32) if matrix is not None else camera_to_srgb(colour.get("cam_xyz"))
    return np.append(wb, HEADROOM * wb.min()).astype(np.float32), matrix, used


def _weights(look: Look) -> tuple[int, np.float32, np.float32, np.float32]:
    mode = VIEWS.get(look.view, 1)
    if look.cleanup <= 0:  # no cleanup: every site takes its full excess
        return mode, np.float32(-1e9), np.float32(1.0), np.float32(look.trails)
    return mode, np.float32(look.cleanup), np.float32(max(0.8 * look.cleanup, 1.0)), np.float32(look.trails)


def _tone(cam: np.ndarray, prep: Prepared, colour: dict, look: Look, balanced: bool = False) -> np.ndarray:
    """Tone-map camera RGB. `balanced` says the white balance is already in the data, so only the clip remains."""
    wb, matrix, _ = colour_setup(colour, look)
    if balanced:
        wb = np.array([1.0, 1.0, 1.0, wb[3]], np.float32)
    gain = prep.auto_gain * 2.0**look.exposure
    black = 0.0  # the sky's glow has already come off, following its shape across the picture
    out = np.empty(cam.shape, np.uint16)
    kernels.tone(cam, wb, matrix, np.float32(1.0 / prep.white_span), np.float32(gain), np.float32(black),
                 np.float32(look.saturation), _tone_curve(look.contrast), np.float32(CURVE_TOP), _ENCODE, out)  # fmt: skip
    return out


def camera_rgb(prep: Prepared, look: Look, cells: int = 0, wb=None, cap_wb=None) -> np.ndarray:
    """The chosen picture as camera RGB above black: demosaiced at full size, or binned by `cells` Bayer cells.

    At full size, pass the white balance multipliers as `wb`: they are applied
    before the demosaic, where they belong, and the result is balanced RGB.
    """
    mode, lo, span, strength = _weights(look)
    H, W = prep.shape
    k_mid = np.float32(prep.k_mid)
    dark = np.float32(np.clip(look.black, 0.0, 1.0))
    fore = np.float32(max(look.foreground, 0.0))
    # A site is blown at HEADROOM of the sensor's range (frames have had a little taken off to level the sky). Each
    # colour is capped where, once balanced, it reaches the same level as the others, so blown stars come out white.
    balance = np.asarray(wb if wb is not None else cap_wb if cap_wb is not None else [1.0, 1.0, 1.0], np.float32)[:3]
    cap = np.ascontiguousarray((HEADROOM * prep.white_span * balance.min() / balance)[prep.cfa].astype(np.float32))
    if cells:
        out = np.empty((H // (2 * cells), W // (2 * cells), 3), np.float32)
        kernels.composite_binned(prep.mu, prep.excess, prep.score, prep.sky, prep.A, prep.B, k_mid, mode, lo, span, strength,
                                 dark, fore, cap, prep.cfa, cells, out)  # fmt: skip
        return out
    P = 4
    mosaic = np.empty((H + 2 * P, W + 2 * P), np.float32)
    gain = np.ones(3, np.float32) if wb is None else np.asarray(wb, np.float32)[:3]
    kernels.composite(prep.mu, prep.excess, prep.score, prep.sky, prep.A, prep.B, k_mid, mode, lo, span, strength,
                      dark, fore, np.ascontiguousarray(gain[prep.cfa]), cap, mosaic[P:-P, P:-P])  # fmt: skip
    # Mirror outwards about the edge samples, which keeps each colour on its own sites.
    mosaic[:P] = mosaic[2 * P : P : -1]
    mosaic[-P:] = mosaic[-P - 2 : -2 * P - 2 : -1]
    mosaic[:, :P] = mosaic[:, 2 * P : P : -1]
    mosaic[:, -P:] = mosaic[:, -P - 2 : -2 * P - 2 : -1]
    out = np.empty((H, W, 3), np.float32)
    kernels.demosaic(mosaic, prep.cfa, np.empty_like(mosaic), out)
    if look.smooth > 0 and mode != 0 and prep.flow is not None:
        smoothed = np.empty_like(out)
        kernels.smooth_along(out, prep.is_sky, prep.flow, FLOW_SHIFT, np.asarray(prep.pole, np.float64),
                             SMOOTH_REACH * look.smooth, prep.origin[0], prep.origin[1], smoothed)  # fmt: skip
        out = smoothed
    return out


def _shrink(cam: np.ndarray, long_edge: int | None) -> np.ndarray:
    """Linear RGB reduced so its longer side is `long_edge` pixels. Never enlarges.

    Done here, on linear data before the tone curve: a thin bright trail
    averaged with the dark sky beside it then keeps its light and its colour.
    """
    h, w = cam.shape[:2]
    if not long_edge or long_edge >= max(h, w):
        return cam
    k = long_edge / max(h, w)
    size = (max(1, round(w * k)), max(1, round(h * k)))
    return cv2.resize(cam, size, interpolation=cv2.INTER_AREA)


def render(prep: Prepared, colour: dict, look: Look, cells: int = 0, long_edge: int | None = None) -> np.ndarray:
    """A finished picture: 16-bit sRGB, upright. `cells` > 0 gives a reduced preview, `long_edge` a set size."""
    if cells:
        img = _tone(camera_rgb(prep, look, cells, cap_wb=colour_setup(colour, look)[0]), prep, colour, look)
    else:
        cam = _shrink(camera_rgb(prep, look, wb=colour_setup(colour, look)[0]), long_edge)
        img = _tone(cam, prep, colour, look, balanced=True)
    return apply_flip(img, int(colour.get("flip", 0)))


def render_linear(prep: Prepared, colour: dict, look: Look, long_edge: int | None = None) -> np.ndarray:
    """The chosen picture as linear sRGB float, 1.0 = sensor saturation, with no exposure or tone applied."""
    wb, matrix, _ = colour_setup(colour, look)
    cam = _shrink(camera_rgb(prep, look, wb=wb), long_edge)
    out = np.empty(cam.shape, np.float32)
    kernels.linear_srgb(cam, np.array([1.0, 1.0, 1.0, wb[3]], np.float32), matrix, np.float32(1.0 / prep.white_span), out)
    return apply_flip(out, int(colour.get("flip", 0)))


def render_frame(frame: np.ndarray, prep: Prepared, colour: dict, look: Look, cells: int) -> np.ndarray:
    """One original frame, reduced, with the same colour and exposure as the stack so they can be compared."""
    H, W = frame.shape
    cam = np.empty((H // (2 * cells), W // (2 * cells), 3), np.float32)
    kernels.frame_binned(frame, np.asarray(colour["black"], np.float32), prep.cfa, cells, cam)
    # The same share of the sky's glow comes off as in the stack, so the two can be compared.
    glow = cv2.resize(prep.sky_grid, (cam.shape[1], cam.shape[0]), interpolation=cv2.INTER_LINEAR)
    cam = np.maximum(cam - np.float32(np.clip(look.black, 0.0, 1.0)) * glow, 0)
    return apply_flip(_tone(cam, prep, colour, look), int(colour.get("flip", 0)))


def preview_cells(shape, long_edge: int = 2600) -> int:
    """Binning that brings the long edge of a preview to about `long_edge` pixels."""
    return max(1, int(np.ceil(max(shape) / 2 / long_edge)))
