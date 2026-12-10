"""Compiled inner loops. Everything here releases the GIL.

The per-frame kernels (place_quads, accumulate) are deliberately serial: many
frames are in flight at once, one per thread. The per-image kernels used when
developing a finished stack are parallel.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(nogil=True, cache=True)
def place_quads(quads, out, oy, ox):
    """Write a decoded tile into the mosaic.

    `quads` is (h, w, 4): each element is one 2x2 Bayer cell. (oy, ox) is where
    the tile's top-left pixel falls in `out`; parts outside `out` are dropped.
    Both are even, so cells never straddle the edge.
    """
    h, w = quads.shape[0], quads.shape[1]
    H, W = out.shape
    cy0, cy1 = max(0, (-oy + 1) // 2), min(h, (H - oy) // 2)
    cx0, cx1 = max(0, (-ox + 1) // 2), min(w, (W - ox) // 2)
    for cy in range(cy0, cy1):
        y = oy + 2 * cy
        for cx in range(cx0, cx1):
            x = ox + 2 * cx
            out[y, x] = quads[cy, cx, 0]
            out[y, x + 1] = quads[cy, cx, 1]
            out[y + 1, x] = quads[cy, cx, 2]
            out[y + 1, x + 1] = quads[cy, cx, 3]


@njit(nogil=True, cache=True)
def accumulate(frame, y0, y1, index, in_mean, total, top, second, which):
    """Fold rows y0..y1 of one frame into the running sum, brightest, second brightest and "which frame"."""
    W = frame.shape[1]
    for y in range(y0, y1):
        f = frame[y]
        if in_mean:
            t = total[y]
            for x in range(W):
                t[x] += f[x]
        m, s, a = top[y], second[y], which[y]
        for x in range(W):
            v = f[x]
            if v > s[x]:
                if v > m[x]:
                    s[x] = m[x]
                    m[x] = v
                    a[x] = index
                else:
                    s[x] = v


@njit(nogil=True, cache=True)
def add_rows(frame, y0, y1, total):
    W = frame.shape[1]
    for y in range(y0, y1):
        f, t = frame[y], total[y]
        for x in range(W):
            t[x] += f[x]


@njit(nogil=True, cache=True)
def half_luma_patch(frame, y0, x0, size, black, out):
    """Half-resolution brightness of a (2*size)^2 patch: mean of each black-subtracted 2x2 cell."""
    b = black[0, 0] + black[0, 1] + black[1, 0] + black[1, 1]
    for j in range(size):
        y = y0 + 2 * j
        for i in range(size):
            x = x0 + 2 * i
            v = np.float32(frame[y, x]) + np.float32(frame[y, x + 1]) + np.float32(frame[y + 1, x]) + np.float32(frame[y + 1, x + 1])
            out[j, i] = 0.25 * (v - b)


@njit(nogil=True, cache=True)
def demosaic_frame(frame, cfa, black, gain, planes):
    """Demosaic one raw frame into three full planes of white-balanced signal above black. Serial: one per thread.

    Same method as `demosaic` below. Used only for frames that must be
    shifted: a Bayer colour plane on its own is sampled too coarsely to be
    resampled, a demosaiced one is not.
    """
    H, W = frame.shape
    green = planes[1]
    eps = np.float32(1e-3)
    for y in range(2, H - 2):
        for x in range(2, W - 2):
            v = (np.float32(frame[y, x]) - black[y & 1, x & 1]) * gain[y & 1, x & 1]
            if cfa[y & 1, x & 1] == 1:
                green[y, x] = v
                continue
            gg = gain[y & 1, (x + 1) & 1]  # both greens share one gain
            bh, bv = black[y & 1, (x + 1) & 1], black[(y + 1) & 1, x & 1]
            b0 = black[y & 1, x & 1]
            g0 = gain[y & 1, x & 1]
            l, r = (np.float32(frame[y, x - 1]) - bh) * gg, (np.float32(frame[y, x + 1]) - bh) * gg
            u, d = (np.float32(frame[y - 1, x]) - bv) * gg, (np.float32(frame[y + 1, x]) - bv) * gg
            lap_h = 2 * v - (np.float32(frame[y, x - 2]) - b0) * g0 - (np.float32(frame[y, x + 2]) - b0) * g0
            lap_v = 2 * v - (np.float32(frame[y - 2, x]) - b0) * g0 - (np.float32(frame[y + 2, x]) - b0) * g0
            gh = min(max(0.5 * (l + r) + 0.25 * lap_h, min(l, r)), max(l, r))
            gv = min(max(0.5 * (u + d) + 0.25 * lap_v, min(u, d)), max(u, d))
            dh = abs(l - r) + abs(lap_h)
            dv = abs(u - d) + abs(lap_v)
            wh, wv = dv * dv + eps, dh * dh + eps
            green[y, x] = (gh * wh + gv * wv) / (wh + wv)
    for y in range(3, H - 3):
        for x in range(3, W - 3):
            c = cfa[y & 1, x & 1]
            g = green[y, x]
            if c == 1:
                rc = cfa[y & 1, (x + 1) & 1]
                br, gr = black[y & 1, (x + 1) & 1], gain[y & 1, (x + 1) & 1]
                bc, gc = black[(y + 1) & 1, x & 1], gain[(y + 1) & 1, x & 1]
                planes[rc, y, x] = g + 0.5 * (
                    (np.float32(frame[y, x - 1]) - br) * gr - green[y, x - 1] + (np.float32(frame[y, x + 1]) - br) * gr - green[y, x + 1]
                )
                planes[2 - rc, y, x] = g + 0.5 * (
                    (np.float32(frame[y - 1, x]) - bc) * gc - green[y - 1, x] + (np.float32(frame[y + 1, x]) - bc) * gc - green[y + 1, x]
                )
            else:
                planes[c, y, x] = (np.float32(frame[y, x]) - black[y & 1, x & 1]) * gain[y & 1, x & 1]
                bd, gd = black[(y + 1) & 1, (x + 1) & 1], gain[(y + 1) & 1, (x + 1) & 1]
                planes[2 - c, y, x] = g + 0.25 * (
                    (np.float32(frame[y - 1, x - 1]) - bd) * gd - green[y - 1, x - 1]
                    + (np.float32(frame[y - 1, x + 1]) - bd) * gd - green[y - 1, x + 1]
                    + (np.float32(frame[y + 1, x - 1]) - bd) * gd - green[y + 1, x - 1]
                    + (np.float32(frame[y + 1, x + 1]) - bd) * gd - green[y + 1, x + 1]
                )
    # The outermost three rows and columns: repeat the nearest computed value.
    for c in range(3):
        pl = planes[c]
        for y in range(3, H - 3):
            for k in range(3):
                pl[y, k] = pl[y, 3]
                pl[y, W - 1 - k] = pl[y, W - 4]
        for k in range(3):
            for x in range(W):
                pl[k, x] = pl[3, x]
                pl[H - 1 - k, x] = pl[H - 4, x]


@njit(nogil=True, cache=True)
def remosaic_plane(plane, a, b, black, gain, out):
    """Write a resampled colour plane back to its sites (row parity a, column parity b) as raw data numbers."""
    h, w = plane.shape
    inv, bl = np.float32(1.0) / gain, black
    for j in range(h):
        for i in range(w):
            v = plane[j, i] * inv + bl + np.float32(0.5)
            out[2 * j + a, 2 * i + b] = np.uint16(min(max(v, np.float32(0.0)), np.float32(65535.0)))


# ---------------------------------------------------------------------------
# Developing a finished stack. These run once per image, across all cores.
# ---------------------------------------------------------------------------


@njit(parallel=True, nogil=True, cache=True)
def mean_and_max(total, top, count, black, dark, has_dark, mu, mx):
    """Running sum and brightest value -> mean and max above black (and above the dark frame, if any)."""
    H, W = total.shape
    inv = np.float32(1.0 / count)
    for y in prange(H):
        for x in range(W):
            b = black[y & 1, x & 1]
            if has_dark:
                b += dark[y, x]
            mu[y, x] = np.float32(total[y, x]) * inv - b
            mx[y, x] = np.float32(top[y, x]) - b


@njit(parallel=True, nogil=True, cache=True)
def find_spikes(img, rel, floor, out):
    """Mark single sites that stand above all four same-colour neighbours while their direct neighbours do not.

    That is what a hot pixel looks like. Anything the lens imaged (a star, a
    lamp) spills onto the adjacent sites as well, and is left alone.
    """
    H, W = img.shape
    for y in prange(H):
        for x in range(W):
            out[y, x] = 0
        if y < 3 or y >= H - 3:
            continue
        for x in range(3, W - 3):
            v = np.float32(img[y, x])
            a, b, c, d = np.float32(img[y, x - 2]), np.float32(img[y, x + 2]), np.float32(img[y - 2, x]), np.float32(img[y + 2, x])
            hi = max(max(a, b), max(c, d))
            base = 0.25 * (a + b + c + d)
            excess = v - hi
            if excess <= floor + rel * abs(base):
                continue
            # How much the four adjacent sites rise above their own same-colour surroundings.
            spill = np.float32(0.0)
            for dy, dx in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                yy, xx = y + dy, x + dx
                n = np.float32(img[yy, xx])
                # Same-colour neighbours of the adjacent site that are not themselves adjacent to the spike.
                if dy == 0:
                    ring = 0.5 * (np.float32(img[yy - 2, xx]) + np.float32(img[yy + 2, xx]))
                else:
                    ring = 0.5 * (np.float32(img[yy, xx - 2]) + np.float32(img[yy, xx + 2]))
                spill += n - ring
            if 0.25 * spill < 0.15 * (v - base):
                out[y, x] = 1


@njit(nogil=True, cache=True)
def repair_sites(img, ys, xs):
    """Replace listed sites by the median of their four same-colour neighbours, in place."""
    H, W = img.shape
    for k in range(ys.shape[0]):
        y, x = ys[k], xs[k]
        y0, y1 = (y - 2 if y >= 2 else y + 2), (y + 2 if y + 2 < H else y - 2)
        x0, x1 = (x - 2 if x >= 2 else x + 2), (x + 2 if x + 2 < W else x - 2)
        a, b, c, d = img[y, x0], img[y, x1], img[y0, x], img[y1, x]
        lo, hi = min(min(a, b), min(c, d)), max(max(a, b), max(c, d))
        # Median of four: the mean of the middle two. Computed in floating point so it works for any image type.
        img[y, x] = (np.float64(a) + np.float64(b) + np.float64(c) + np.float64(d) - np.float64(lo) - np.float64(hi)) / 2


@njit(parallel=True, nogil=True, cache=True)
def trail_excess(mu, mx, A, B, k_mid, k_spread, excess, score):
    """How far the brightest value stands above what noise alone would give.

    Per-frame noise variance is modelled as A*mean + B (per Bayer site). The
    brightest of many noisy samples sits a predictable distance above the
    mean; `excess` is what remains after taking that away, and `score` is the
    same in units of its own scatter, limited so one wild pixel cannot pass
    for a trail.
    """
    H, W = mu.shape
    for y in prange(H):
        for x in range(W):
            a, b = A[y & 1, x & 1], B[y & 1, x & 1]
            sd = np.sqrt(max(a * mu[y, x] + b, np.float32(1e-6)))
            e = mx[y, x] - mu[y, x] - k_mid * sd
            excess[y, x] = e
            score[y, x] = min(max(e / (k_spread * sd), np.float32(-3.0)), np.float32(6.0))


@njit(nogil=True, cache=True, inline="always")
def _weight(s, lo, span):
    t = (s - lo) / span
    if t <= 0:
        return np.float32(0.0)
    if t >= 1:
        return np.float32(1.0)
    return np.float32(t * t * (3 - 2 * t))


@njit(nogil=True, cache=True, inline="always")
def _site(mu, excess, score, A, B, k_mid, y, x, mode, lo, span, strength):
    """Value of one site in the chosen picture: 0 = mean only, 1 = mean plus trails, 2 = plain brightest value."""
    m = mu[y, x]
    if mode == 0:
        return m
    lift = k_mid * np.sqrt(max(A[y & 1, x & 1] * m + B[y & 1, x & 1], np.float32(1e-6)))  # what noise alone adds to the brightest value
    e = excess[y, x]
    if mode == 2:
        return m + e + lift
    w = _weight(score[y, x], lo, span)
    if w <= 0:
        return m
    # `excess` has the noise lift taken off, which is right where the brightest value was a noise peak. Where it
    # was a star, there was no such lift to take off: the further the value stands above it, the more is given back.
    if lift > 0:
        e += lift * _weight((e + lift) / lift, np.float32(1.15), np.float32(0.85))
    return m + strength * w * e


@njit(parallel=True, nogil=True, cache=True)
def composite(mu, excess, score, A, B, k_mid, mode, lo, span, strength, gain, out):
    """Full-resolution mosaic of the chosen picture, each site multiplied by its colour's gain (2x2).

    White-balancing here, before the demosaic, matters: the demosaic fills in
    red and blue as differences from green, and for a white star on a dark
    sky those differences are only small once the channels are balanced.
    """
    H, W = mu.shape
    for y in prange(H):
        for x in range(W):
            out[y, x] = gain[y & 1, x & 1] * _site(mu, excess, score, A, B, k_mid, y, x, mode, lo, span, strength)


@njit(parallel=True, nogil=True, cache=True)
def composite_binned(mu, excess, score, A, B, k_mid, mode, lo, span, strength, cfa, cells, out):
    """The chosen picture as camera RGB, averaged over blocks of `cells` x `cells` Bayer cells. No demosaic needed."""
    h, w = out.shape[0], out.shape[1]
    n = cells * cells
    for j in prange(h):
        for i in range(w):
            acc = np.zeros(3, np.float32)
            for cy in range(cells):
                for cx in range(cells):
                    y, x = 2 * (j * cells + cy), 2 * (i * cells + cx)
                    for a in range(2):
                        for b in range(2):
                            acc[cfa[a, b]] += _site(mu, excess, score, A, B, k_mid, y + a, x + b, mode, lo, span, strength)
            out[j, i, 0] = acc[0] / n
            out[j, i, 1] = acc[1] / (2 * n)
            out[j, i, 2] = acc[2] / n


@njit(parallel=True, nogil=True, cache=True)
def frame_binned(frame, black, cfa, cells, out):
    """One raw frame as camera RGB above black, averaged over blocks of Bayer cells."""
    h, w = out.shape[0], out.shape[1]
    n = cells * cells
    for j in prange(h):
        for i in range(w):
            acc = np.zeros(3, np.float32)
            for cy in range(cells):
                for cx in range(cells):
                    y, x = 2 * (j * cells + cy), 2 * (i * cells + cx)
                    for a in range(2):
                        for b in range(2):
                            acc[cfa[a, b]] += np.float32(frame[y + a, x + b]) - black[a, b]
            out[j, i, 0] = acc[0] / n
            out[j, i, 1] = acc[1] / (2 * n)
            out[j, i, 2] = acc[2] / n


@njit(parallel=True, nogil=True, cache=True)
def demosaic(p, cfa, green, out):
    """Edge-directed demosaic. `p` is the mosaic padded by 4 on every side (mirrored); out is (H, W, 3).

    Green is interpolated along whichever direction changes less (so a trail
    is followed along its length, not across it) and never beyond its two
    neighbours, which is what keeps bright thin lines free of dark halos.
    Red and blue are then filled in as differences from green. `green` is
    scratch space the size of `p`.
    """
    H, W = out.shape[0], out.shape[1]
    eps = np.float32(1e-3)
    for y in prange(2, H + 6):
        for x in range(2, W + 6):
            v = p[y, x]
            if cfa[y & 1, x & 1] == 1:
                green[y, x] = v
                continue
            l, r, u, d = p[y, x - 1], p[y, x + 1], p[y - 1, x], p[y + 1, x]
            lap_h = 2 * v - p[y, x - 2] - p[y, x + 2]
            lap_v = 2 * v - p[y - 2, x] - p[y + 2, x]
            gh = min(max(0.5 * (l + r) + 0.25 * lap_h, min(l, r)), max(l, r))
            gv = min(max(0.5 * (u + d) + 0.25 * lap_v, min(u, d)), max(u, d))
            dh = abs(l - r) + abs(lap_h)
            dv = abs(u - d) + abs(lap_v)
            wh, wv = dv * dv + eps, dh * dh + eps  # the smoother direction gets the say
            green[y, x] = (gh * wh + gv * wv) / (wh + wv)
    for y in prange(H):
        py = y + 4
        for x in range(W):
            px = x + 4
            c = cfa[y & 1, x & 1]
            g = green[py, px]
            out[y, x, 1] = g
            if c == 1:
                row_colour = cfa[y & 1, (x + 1) & 1]
                out[y, x, row_colour] = g + 0.5 * (p[py, px - 1] - green[py, px - 1] + p[py, px + 1] - green[py, px + 1])
                out[y, x, 2 - row_colour] = g + 0.5 * (p[py - 1, px] - green[py - 1, px] + p[py + 1, px] - green[py + 1, px])
            else:
                out[y, x, c] = p[py, px]
                out[y, x, 2 - c] = g + 0.25 * (
                    p[py - 1, px - 1] - green[py - 1, px - 1] + p[py - 1, px + 1] - green[py - 1, px + 1]
                    + p[py + 1, px - 1] - green[py + 1, px - 1] + p[py + 1, px + 1] - green[py + 1, px + 1]
                )


@njit(parallel=True, nogil=True, cache=True)
def tone(cam, wb, matrix, scale, gain, black, saturation, curve, curve_top, encode, out):
    """Camera RGB (data numbers above black) -> display-ready 16-bit sRGB.

    wb holds the three multipliers still to be applied and, fourth, the level at which to clip.

    scale turns data numbers into 0..1 of sensor range. gain and black set
    exposure and black point. `curve` maps brightness to displayed brightness
    (contrast and highlight roll-off), indexed by sqrt(brightness / curve_top);
    colour is carried through it unchanged. `encode` is the sRGB transfer
    curve as a 65536-entry table.
    """
    H, W = cam.shape[0], cam.shape[1]
    n = curve.shape[0] - 1
    inv_black = np.float32(1.0 / (1.0 - black))
    for y in prange(H):
        for x in range(W):
            # White balance, clipping at sensor saturation so blown areas turn white rather than magenta.
            r = min(max(cam[y, x, 0] * scale, np.float32(0.0)) * wb[0], wb[3])
            g = min(max(cam[y, x, 1] * scale, np.float32(0.0)) * wb[1], wb[3])
            b = min(max(cam[y, x, 2] * scale, np.float32(0.0)) * wb[2], wb[3])
            R = (matrix[0, 0] * r + matrix[0, 1] * g + matrix[0, 2] * b) * gain
            G = (matrix[1, 0] * r + matrix[1, 1] * g + matrix[1, 2] * b) * gain
            Bl = (matrix[2, 0] * r + matrix[2, 1] * g + matrix[2, 2] * b) * gain
            R, G, Bl = (R - black) * inv_black, (G - black) * inv_black, (Bl - black) * inv_black
            Y = np.float32(0.2126) * R + np.float32(0.7152) * G + np.float32(0.0722) * Bl
            if Y <= 0:
                out[y, x, 0] = out[y, x, 1] = out[y, x, 2] = encode[0]
                continue
            t = np.sqrt(min(Y / curve_top, np.float32(1.0))) * n
            k = min(int(t), n - 1)
            Yt = curve[k] + (curve[k + 1] - curve[k]) * (t - k)
            ratio = Yt / Y
            for ch, v in ((0, R), (1, G), (2, Bl)):
                d = Yt + saturation * (v * ratio - Yt)
                out[y, x, ch] = encode[int(min(max(d, np.float32(0.0)), np.float32(1.0)) * 65535 + 0.5)]


@njit(parallel=True, nogil=True, cache=True)
def linear_srgb(cam, wb, matrix, scale, out):
    """Camera RGB (data numbers above black) -> linear sRGB, 1.0 = sensor saturation. No tone curve."""
    H, W = cam.shape[0], cam.shape[1]
    for y in prange(H):
        for x in range(W):
            r = min(max(cam[y, x, 0] * scale, np.float32(0.0)) * wb[0], wb[3])
            g = min(max(cam[y, x, 1] * scale, np.float32(0.0)) * wb[1], wb[3])
            b = min(max(cam[y, x, 2] * scale, np.float32(0.0)) * wb[2], wb[3])
            for ch in range(3):
                out[y, x, ch] = matrix[ch, 0] * r + matrix[ch, 1] * g + matrix[ch, 2] * b
