"""Measuring camera movement on the parts of the scene that do not move.

The stars are supposed to move, so they cannot be used to tell whether the
tripod did. The foreground can. A few frames spread across the night are
compared patch by patch: patches that still match hours apart hold fixed
structure, and those become the places where every frame is measured.

All coordinates are full-resolution pixels of the working mosaic. A frame's
"shift" is how far its content sits from the reference frame's.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import fft as sfft

from .kernels import half_luma_patch

CELL = 256  # patch size in half-resolution pixels (one patch covers 512x512 sensor pixels)
SEARCH = 24  # largest shift looked for, in half-resolution pixels
MAX_CELLS = 28  # patches measured in every frame
GOOD_Z = 8.0  # how far the match must stand out from chance, in standard deviations
LEAD = 1.6  # and by what factor it must beat the best match found at shifts too large to be real


def _window() -> np.ndarray:
    w = np.hanning(CELL).astype(np.float32)
    return np.outer(w, w)


def _bandpass() -> np.ndarray:
    """Weight of each spatial frequency in the comparison: no slow gradients, less pixel noise."""
    fy = np.fft.fftfreq(CELL)[:, None]
    fx = np.fft.rfftfreq(CELL)[None, :]
    r2 = fx * fx + fy * fy
    lo = 1.0 - np.exp(-r2 / (2 * 0.012**2))  # drop structure broader than ~40 px
    hi = np.exp(-r2 / (2 * 0.16**2))  # fade out the finest detail, where noise dominates
    return (lo * hi).astype(np.float32)


def _detail() -> tuple[np.ndarray, np.ndarray]:
    """Weights that keep the finer half of the band, split by direction.

    A blurred frame loses fine structure across the direction it was smeared
    in, and keeps everything along it. A horizon is one long edge, so a smear
    along it would go unnoticed unless the two directions are looked at apart.
    """
    fy = np.fft.fftfreq(CELL)[:, None]
    fx = np.fft.rfftfreq(CELL)[None, :]
    fine = 1.0 - np.exp(-(fx * fx + fy * fy) / (2 * 0.11**2))
    across_x = np.abs(fx) > np.abs(fy)
    # A real transform stores half the spectrum; every stored term but the first and last column stands for two.
    twice = np.full((1, CELL // 2 + 1), 2.0)
    twice[0, 0] = twice[0, -1] = 1.0
    scale = twice / float(CELL * CELL)
    return (fine * across_x * scale).astype(np.float32), (fine * ~across_x * scale).astype(np.float32)


_WIN, _BAND, _DETAIL = _window(), _bandpass(), _detail()
_FY, _FX = np.fft.fftfreq(CELL), np.fft.rfftfreq(CELL)


def _spread(a: np.ndarray) -> tuple[float, float]:
    """Median and robust scatter of an array, from every third sample each way (plenty, and much faster)."""
    sub = a[::3, ::3]
    med = float(np.median(sub))
    return med, 1.4826 * float(np.median(np.abs(sub - med)))


def spectrum(patch: np.ndarray) -> np.ndarray:
    """Band-limited spectrum of a patch, ready to be compared.

    Two things in a patch must not take part. Stars and their short streaks
    move by design. Hot pixels never move, even when the camera does, so they
    would vote for "no movement". Both are thin, and a small median filter
    removes thin things while keeping edges and texture of the foreground.
    Whatever bright outliers remain are clipped.
    """
    patch = cv2.medianBlur(patch, 5)
    p = patch - cv2.blur(patch, (31, 31))
    med, mad = _spread(p)
    mad += 1e-6
    p = np.clip(p - med, -4 * mad, 4 * mad) * _WIN
    return (sfft.rfft2(p) * _BAND).astype(np.complex64)


def compare(F: np.ndarray, Fref: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    """Shift of a patch against the reference patch, from their spectra.

    Returns (dx, dy, z, detail) in half-resolution pixels: z says how far the
    best match stands above chance. detail is how much fine structure the two
    patches share at that match, across x and across y; it falls when this
    frame is blurred, and only means something relative to the same patch in
    other frames.
    """
    cross = F * np.conj(Fref)
    c = sfft.irfft2(cross, s=(CELL, CELL))
    c = np.fft.fftshift(c)
    mid = CELL // 2
    win = c[mid - SEARCH : mid + SEARCH + 1, mid - SEARCH : mid + SEARCH + 1]
    iy, ix = np.unravel_index(int(np.argmax(win)), win.shape)
    peak = float(win[iy, ix])
    # How far the match stands out. Against the surface's own scatter is not enough: among thousands of candidate
    # shifts one always looks good. A real match also beats every shift that was never a candidate, by a wide margin.
    sigma = _spread(c)[1] + 1e-12
    a, b = mid - SEARCH - 4, mid + SEARCH + 5
    rival = max(float(c[:a].max()), float(c[b:].max()), float(c[a:b, :a].max()), float(c[a:b, b:].max()), 1e-12)
    z = min(peak / sigma, GOOD_Z * peak / (LEAD * rival))
    dy, dx = float(iy - SEARCH), float(ix - SEARCH)
    if 0 < iy < 2 * SEARCH and 0 < ix < 2 * SEARCH:  # refine with a parabola through the peak and its neighbours
        cy0, cy1, cx0, cx1 = win[iy - 1, ix], win[iy + 1, ix], win[iy, ix - 1], win[iy, ix + 1]
        dn = cy0 - 2 * peak + cy1
        if dn < 0:
            dy += float(np.clip(0.5 * (cy0 - cy1) / dn, -0.5, 0.5))
        dn = cx0 - 2 * peak + cx1
        if dn < 0:
            dx += float(np.clip(0.5 * (cx0 - cx1) / dn, -0.5, 0.5))
    # Fine structure is judged relative to the coarse match, so that a change of light (moonrise, a passing car)
    # does not read as a change of sharpness.
    # Only the value at the match is needed, so it is summed directly instead of transforming the whole surface.
    ey = np.exp(2j * np.pi * _FY * (iy - SEARCH)).astype(np.complex64)
    ex = np.exp(2j * np.pi * _FX * (ix - SEARCH)).astype(np.complex64)
    detail = [float(np.real(ey @ ((cross * weight) @ ex))) for weight in _DETAIL]
    return dx, dy, z, np.array(detail) / max(peak, 1e-12)


@dataclass
class Motion:
    """How one frame sits relative to the reference frame."""

    dx: float = 0.0  # full-resolution pixels
    dy: float = 0.0
    theta: float = 0.0  # radians, about the image centre
    cells: int = 0  # patches that gave a trustworthy measurement
    strength: float | None = None  # shared fine detail relative to what is usual for these patches; low means blurred
    measured: bool = False
    error: float = 0.0  # how uncertain (dx, dy) is, in pixels, judged from how well the patches agree
    scatter: float = 0.0  # how far single patches sit from the common movement, in pixels (rms)
    field: np.ndarray | None = None  # (patches, 2) movement of every patch, NaN where it could not be measured

    def rigid(self) -> bool:
        """Whether the patches moved together, as they must if it was the camera that moved.

        Trees sway, droop and spring back; then every patch tells its own
        story and the "movement" is the scene's, not the camera's.
        """
        return self.measured and self.scatter <= max(0.6, 0.3 * float(np.hypot(self.dx, self.dy)))

    def reach(self, shape) -> float:
        """Largest displacement anywhere in the image, in pixels."""
        return float(np.hypot(self.dx, self.dy) + abs(self.theta) * 0.5 * np.hypot(*shape))


@dataclass
class Tracker:
    """The fixed patches of a scene and their reference spectra."""

    shape: tuple[int, int]
    black: np.ndarray
    origins: list[tuple[int, int]] = field(default_factory=list)  # (y0, x0) of each patch, full resolution, even
    refs: list[np.ndarray] = field(default_factory=list)
    usual: list[np.ndarray] = field(default_factory=list)  # typical shared fine detail of each patch, across x and y
    note: str = ""

    @property
    def active(self) -> bool:
        return len(self.origins) >= 3

    def _patch(self, frame: np.ndarray, y0: int, x0: int) -> np.ndarray:
        out = np.empty((CELL, CELL), np.float32)
        half_luma_patch(frame, y0, x0, CELL, self.black, out)
        return out

    def measure(self, frame: np.ndarray) -> Motion:
        """Shift (and, when it is clearly there, rotation) of a frame against the reference."""
        if not self.active:
            return Motion()
        rows = []
        for (y0, x0), ref, usual in zip(self.origins, self.refs, self.usual):
            dx, dy, z, strength = compare(spectrum(self._patch(frame, y0, x0)), ref)
            # The direction that lost more decides; a direction with hardly any structure in this patch has no say.
            has = usual >= 0.15 * usual.max()
            rows.append((x0 + CELL, y0 + CELL, 2 * dx, 2 * dy, z, float(np.min((strength / usual)[has]))))
        r = np.array(rows)
        field = np.where(r[:, 4:5] >= GOOD_Z, r[:, 2:4], np.nan)
        good = r[r[:, 4] >= GOOD_Z]
        if len(good) < 3:
            return Motion(cells=len(good), strength=float(np.median(r[:, 5])), field=field)
        tx, ty = float(np.median(good[:, 2])), float(np.median(good[:, 3]))
        # Drop patches that disagree with the rest (something moved in them), then average.
        resid = np.hypot(good[:, 2] - tx, good[:, 3] - ty)
        keep = good[resid <= max(0.5, 3 * 1.4826 * float(np.median(resid)))]
        # Real matches agree with each other; chance matches land anywhere. Without agreement there is no measurement.
        if len(keep) < max(3, 0.5 * len(good)):
            return Motion(cells=len(keep), strength=float(np.median(r[:, 5])), field=field)
        w = np.minimum(keep[:, 4], 40.0)
        tx, ty = float(np.average(keep[:, 2], weights=w)), float(np.average(keep[:, 3], weights=w))
        theta = 0.0
        H, W = self.shape
        px, py = keep[:, 0] - W / 2.0, keep[:, 1] - H / 2.0
        if len(keep) >= 6 and min(np.ptp(px), np.ptp(py)) > 0.2 * min(H, W):
            # dx = tx - theta*py, dy = ty + theta*px, least squares in (tx, ty, theta).
            A = np.zeros((2 * len(keep), 3))
            A[0::2, 0], A[0::2, 2] = 1, -py
            A[1::2, 1], A[1::2, 2] = 1, px
            b = np.empty(2 * len(keep))
            b[0::2], b[1::2] = keep[:, 2], keep[:, 3]
            sw = np.repeat(np.sqrt(w), 2)
            sol, *_ = np.linalg.lstsq(A * sw[:, None], b * sw, rcond=None)
            res = (A @ sol - b) * sw
            cov = np.linalg.inv((A * sw[:, None]).T @ (A * sw[:, None])) * float(res @ res) / max(1, len(b) - 3)
            reach = abs(sol[2]) * 0.5 * np.hypot(H, W)
            # Only believe a rotation that is both well determined and big enough to matter.
            if reach > 0.3 and abs(sol[2]) > 4 * np.sqrt(cov[2, 2]):
                tx, ty, theta = float(sol[0]), float(sol[1]), float(sol[2])
        miss = np.hypot(keep[:, 2] - (tx - theta * py), keep[:, 3] - (ty + theta * px))
        scatter = float(np.sqrt(np.mean(miss**2)))
        return Motion(tx, ty, theta, len(keep), float(np.median(keep[:, 5])), True, scatter / np.sqrt(len(keep)), scatter, field)


def build_tracker(probes: list[np.ndarray], black: np.ndarray, pool=None) -> Tracker:
    """Find the fixed patches of the scene from a few frames spread over the sequence.

    probes[0] is the reference frame. A patch qualifies when it matches the
    reference in the other probes, which are far enough apart in time for
    every star to have moved on.
    """
    H, W = probes[0].shape
    tr = Tracker((H, W), np.asarray(black, np.float32))
    if len(probes) < 2:
        tr.note = "too few frames to look for camera movement"
        return tr
    size = 2 * CELL
    ny, nx = max(1, round(H / size)), max(1, round(W / size))
    if ny * nx < 40:  # a small image: let the patches overlap by half so there are enough of them
        ny, nx = max(ny, int(np.ceil(2 * H / size)) - 1), max(nx, int(np.ceil(2 * W / size)) - 1)
    ys = [int(v) // 2 * 2 for v in np.linspace(0, H - size, ny)] if H >= size else []
    xs = [int(v) // 2 * 2 for v in np.linspace(0, W - size, nx)] if W >= size else []
    grid = [(y, x) for y in ys for x in xs]
    if len(grid) < 3:
        tr.note = "image too small to look for camera movement"
        return tr

    def survey(origin):
        y0, x0 = origin
        ref = spectrum(tr._patch(probes[0], y0, x0))
        zs, strengths = [], []
        for other in probes[1:]:
            _, _, z, strength = compare(spectrum(tr._patch(other, y0, x0)), ref)
            zs.append(z)
            strengths.append(strength)
        return ref, zs, strengths

    results = list(pool.map(survey, grid)) if pool is not None else [survey(g) for g in grid]
    scored = []
    for origin, (ref, zs, strengths) in zip(grid, results):
        zs = np.sort(zs)
        # Must hold in most of the other probes: the second weakest when there are three or more, else the weakest.
        score = float(zs[1] if len(zs) >= 3 else zs[0])
        if score >= GOOD_Z:
            scored.append((score, origin, ref, np.median(np.array(strengths), axis=0)))
    scored.sort(key=lambda s: -s[0])
    # Prefer patches spread over the frame (so a rotation can be seen) to the very strongest few.
    chosen, taken = [], set()
    for s in scored:
        region = (s[1][0] * 4 // max(H, 1), s[1][1] * 6 // max(W, 1))
        if region not in taken:
            taken.add(region)
            chosen.append(s)
    for s in scored:
        if len(chosen) >= MAX_CELLS:
            break
        if not any(s is c for c in chosen):
            chosen.append(s)
    chosen = chosen[:MAX_CELLS]
    if len(chosen) < 3:
        tr.note = "no fixed foreground found, so camera movement cannot be measured"
        return tr
    tr.origins = [c[1] for c in chosen]
    tr.refs = [c[2] for c in chosen]
    tr.usual = [np.maximum(c[3], 1e-9) for c in chosen]
    return tr


def warp_to_reference(frame: np.ndarray, motion: Motion, out: np.ndarray, cfa, black, wb, planes: np.ndarray) -> np.ndarray:
    """Resample a Bayer frame so its content lines up with the reference frame.

    A single Bayer colour plane has a sample only every second pixel, too
    coarse to interpolate a star between. So the frame is demosaiced first,
    each colour is resampled from its full plane at exactly the sites where
    the reference frame has that colour, and the result is raw data again.
    `planes` is (3, H, W) float32 scratch space.
    """
    from .kernels import demosaic_frame, remosaic_plane

    H, W = frame.shape
    cfa = np.asarray(cfa, np.int64)
    black = np.asarray(black, np.float32)
    gain = np.ascontiguousarray(np.asarray(wb, np.float32)[:3][cfa])
    demosaic_frame(frame, cfa, black, gain, planes)
    c, s = np.cos(motion.theta), np.sin(motion.theta)
    R = np.array([[c, -s], [s, c]])
    centre = np.array([W / 2.0 - 0.5, H / 2.0 - 0.5])
    t = np.array([motion.dx, motion.dy])
    for a in range(2):
        for b in range(2):
            o = np.array([b, a], np.float64)
            # Site P of this colour is sensor pixel p = 2P + o; it shows what this frame holds at R(p - centre) + centre + t.
            M = np.hstack([2.0 * R, (R @ (o - centre) + centre + t)[:, None]])
            plane = cv2.warpAffine(
                planes[cfa[a, b]], M, (W // 2, H // 2), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
            )
            remosaic_plane(plane, a, b, black[a, b], gain[a, b], out)
    return out
