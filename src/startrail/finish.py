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


def fit_noise(mu: np.ndarray, mx: np.ndarray, cfa: np.ndarray, n_frames: int) -> dict:
    """Per-frame noise as a function of brightness, read off the stack itself.

    In a patch of plain sky, how far the brightest value sits above the mean
    is set by the noise alone. Measuring that distance (its 30th percentile,
    so that trails crossing the patch do not count) over many small blocks of
    different brightness gives the noise model variance = A*mean + B for each
    colour, without ever having stored the individual frames.
    """
    z30, z50, spread = max_of_normals(n_frames)
    A, B = np.zeros((2, 2), np.float32), np.zeros((2, 2), np.float32)
    fits = {}
    for colour in range(3):
        ms, qs = [], []
        for a in range(2):
            for b in range(2):
                if cfa[a, b] != colour:
                    continue
                m, d = mu[a::2, b::2], mx[a::2, b::2]
                nb_y, nb_x = m.shape[0] // BLOCK, m.shape[1] // BLOCK
                if nb_y < 1 or nb_x < 1:
                    continue
                cut = lambda v: v[: nb_y * BLOCK, : nb_x * BLOCK].reshape(nb_y, BLOCK, nb_x, BLOCK)[:, ::2, :, ::2]  # noqa: E731
                mb = cut(m).transpose(0, 2, 1, 3).reshape(nb_y * nb_x, -1)
                db = cut(d - m).transpose(0, 2, 1, 3).reshape(nb_y * nb_x, -1)
                ms.append(np.median(mb, axis=1))
                qs.append(np.percentile(db, 30, axis=1))
        if not ms:
            continue
        m, q = np.concatenate(ms).astype(np.float64), np.concatenate(qs).astype(np.float64)
        var = (np.maximum(q, 0) / z30) ** 2  # per-frame variance each block implies
        keep = np.isfinite(var) & np.isfinite(m)
        a_fit, b_fit = 0.0, float(np.median(var[keep])) if keep.any() else 1.0
        for _ in range(8):
            mm, vv = m[keep], var[keep]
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
                a_fit, b_fit = float(np.sum(mm * vv) / max(np.sum(mm * mm), 1e-9)), 1e-3
            rel = (var - (a_fit * m + b_fit)) / np.maximum(a_fit * m + b_fit, 1e-6)
            centre = float(np.median(rel[keep]))
            sd = 1.4826 * float(np.median(np.abs(rel[keep] - centre))) + 1e-6
            # Blocks crossed by many trails, or with something moving in them, read high. Drop those.
            new = np.isfinite(rel) & (rel < centre + 2.0 * sd) & (rel > centre - 4.0 * sd)
            if np.array_equal(new, keep):
                break
            keep = new
        for a in range(2):
            for b in range(2):
                if cfa[a, b] == colour:
                    A[a, b], B[a, b] = a_fit, max(b_fit, 1e-3)
        fits["RGB"[colour]] = {"per_dn": round(a_fit, 5), "floor": round(max(b_fit, 1e-3), 3), "blocks": int(keep.sum())}
    return {"A": A, "B": B, "k_mid": z50, "k_spread": spread, "fits": fits}


@dataclass
class Prepared:
    """A stack reduced to what every picture is made from."""

    mu: np.ndarray  # mean above black, float32 mosaic
    excess: np.ndarray  # brightest value minus what noise alone would give
    score: np.ndarray  # how surely each site lies on a trail, in standard deviations
    A: np.ndarray
    B: np.ndarray
    k_mid: float
    cfa: np.ndarray
    white_span: float  # data numbers from black to saturation
    auto_gain: float  # exposure that puts the typical pixel at SKY_TARGET
    info: dict = field(default_factory=dict)

    @property
    def shape(self):
        return self.mu.shape


def prepare(stack, hot: bool = True, use_dark: bool = True) -> Prepared:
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

    n = max(1, stack.n_frames)
    if n >= 8:
        fit = fit_noise(mu, mx, cfa, n)
    else:  # too few frames for the statistics: everything above the mean counts as trail
        fit = {"A": np.zeros((2, 2), np.float32), "B": np.ones((2, 2), np.float32), "k_mid": 0.0, "k_spread": 1.0, "fits": {}}
        info["cleanup_note"] = "fewer than 8 frames: noise cleanup is off"
    excess, score = np.empty((H, W), np.float32), np.empty((H, W), np.float32)
    kernels.trail_excess(mu, mx, fit["A"], fit["B"], np.float32(fit["k_mid"]), np.float32(fit["k_spread"]), excess, score)
    del mx
    # A trail is a line a few pixels wide, noise is not: averaging over a small window separates them.
    score = cv2.blur(score, (5, 5), borderType=cv2.BORDER_REFLECT)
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
    info.update(noise=fit["fits"], typical_level=round(typical, 5))
    return Prepared(mu, excess, score, fit["A"], fit["B"], float(fit["k_mid"]), cfa, span,
                    float(np.clip(SKY_TARGET / typical, 0.25, 2000.0)), info)  # fmt: skip


@dataclass
class Look:
    """Everything that can be changed after stacking."""

    view: str = "trails"  # trails | classic | clean
    wb: str = "as-shot"  # as-shot | daylight
    warmth: float = 0.0  # -1 cooler .. +1 warmer
    exposure: float = 0.0  # stops, relative to automatic
    trails: float = 1.0  # trail brightness
    cleanup: float = 3.0  # how sure a pixel must be a trail before the brightest value is used; 0 = always
    black: float = 0.25  # how much of the sky's own level is taken off, 0..1
    contrast: float = 1.0
    saturation: float = 1.15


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
    return np.append(wb, wb.min()).astype(np.float32), matrix, used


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
    black = float(np.clip(look.black, 0, 0.95)) * SKY_TARGET * 2.0 ** min(look.exposure, 0.0)
    out = np.empty(cam.shape, np.uint16)
    kernels.tone(cam, wb, matrix, np.float32(1.0 / prep.white_span), np.float32(gain), np.float32(black),
                 np.float32(look.saturation), _tone_curve(look.contrast), np.float32(CURVE_TOP), _ENCODE, out)  # fmt: skip
    return out


def camera_rgb(prep: Prepared, look: Look, cells: int = 0, wb=None) -> np.ndarray:
    """The chosen picture as camera RGB above black: demosaiced at full size, or binned by `cells` Bayer cells.

    At full size, pass the white balance multipliers as `wb`: they are applied
    before the demosaic, where they belong, and the result is balanced RGB.
    """
    mode, lo, span, strength = _weights(look)
    H, W = prep.shape
    k_mid = np.float32(prep.k_mid)
    if cells:
        out = np.empty((H // (2 * cells), W // (2 * cells), 3), np.float32)
        kernels.composite_binned(prep.mu, prep.excess, prep.score, prep.A, prep.B, k_mid, mode, lo, span, strength,
                                 prep.cfa, cells, out)  # fmt: skip
        return out
    P = 4
    mosaic = np.empty((H + 2 * P, W + 2 * P), np.float32)
    gain = np.ones(3, np.float32) if wb is None else np.asarray(wb, np.float32)[:3]
    kernels.composite(prep.mu, prep.excess, prep.score, prep.A, prep.B, k_mid, mode, lo, span, strength,
                      np.ascontiguousarray(gain[prep.cfa]), mosaic[P:-P, P:-P])  # fmt: skip
    # Mirror outwards about the edge samples, which keeps each colour on its own sites.
    mosaic[:P] = mosaic[2 * P : P : -1]
    mosaic[-P:] = mosaic[-P - 2 : -2 * P - 2 : -1]
    mosaic[:, :P] = mosaic[:, 2 * P : P : -1]
    mosaic[:, -P:] = mosaic[:, -P - 2 : -2 * P - 2 : -1]
    out = np.empty((H, W, 3), np.float32)
    kernels.demosaic(mosaic, prep.cfa, np.empty_like(mosaic), out)
    return out


def render(prep: Prepared, colour: dict, look: Look, cells: int = 0) -> np.ndarray:
    """A finished picture: 16-bit sRGB, upright. `cells` > 0 gives a reduced preview."""
    if cells:
        img = _tone(camera_rgb(prep, look, cells), prep, colour, look)
    else:
        img = _tone(camera_rgb(prep, look, wb=colour_setup(colour, look)[0]), prep, colour, look, balanced=True)
    return apply_flip(img, int(colour.get("flip", 0)))


def render_linear(prep: Prepared, colour: dict, look: Look) -> np.ndarray:
    """The chosen picture as linear sRGB float, 1.0 = sensor saturation, with no exposure or tone applied."""
    wb, matrix, _ = colour_setup(colour, look)
    cam = camera_rgb(prep, look, wb=wb)
    out = np.empty(cam.shape, np.float32)
    kernels.linear_srgb(cam, np.array([1.0, 1.0, 1.0, wb[3]], np.float32), matrix, np.float32(1.0 / prep.white_span), out)
    return apply_flip(out, int(colour.get("flip", 0)))


def render_frame(frame: np.ndarray, prep: Prepared, colour: dict, look: Look, cells: int) -> np.ndarray:
    """One original frame, reduced, with the same colour and exposure as the stack so they can be compared."""
    H, W = frame.shape
    cam = np.empty((H // (2 * cells), W // (2 * cells), 3), np.float32)
    kernels.frame_binned(frame, np.asarray(colour["black"], np.float32), prep.cfa, cells, cam)
    return apply_flip(_tone(cam, prep, colour, look), int(colour.get("flip", 0)))


def preview_cells(shape, long_edge: int = 2600) -> int:
    """Binning that brings the long edge of a preview to about `long_edge` pixels."""
    return max(1, int(np.ceil(max(shape) / 2 / long_edge)))
