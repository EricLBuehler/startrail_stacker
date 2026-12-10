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
def accumulate(frame, y0, y1, index, do_sum, do_max, total, top, second, which, cfa, offset, lit, shift):
    """Fold rows y0..y1 (even bounds) of one frame into the running sum, brightest, second brightest and "which frame".

    "Brightest" is decided per Bayer cell, not per site: the frame in which
    the cell's four sites together were brightest gives all four values. A
    star's red, green and blue then come from the same moment, the moment it
    was there. Decided site by site, a faint star would keep its green (two
    sites, most light) but lose red and blue to some other frame's noise
    peak, and faint trails would turn green.

    `offset` (blocks_y, blocks_x, 3) is how much brighter this frame's sky is
    than the reference sky, per colour, on a grid of blocks 2**shift pixels
    wide. It is interpolated smoothly and taken off, so that every frame
    enters with the same sky. In blocks marked `lit` (something lit up the
    scene there in this frame) nothing is taken for the brightest value.
    """
    W = frame.shape[1]
    nby, nbx = offset.shape[0], offset.shape[1]
    size = 1 << shift
    inv = np.float32(1.0 / size)
    line = np.empty((2, 2, nbx), np.float32)
    v = np.empty((2, 2), np.int32)
    for y in range(y0, y1, 2):
        # Offsets along these two rows for their colours, interpolated between block centres.
        for r in range(2):
            fy = (y + r + 0.5) * inv - 0.5
            j0 = min(max(int(np.floor(fy)), 0), max(nby - 2, 0))
            j1 = min(j0 + 1, nby - 1)
            ty = np.float32(min(max(fy - j0, 0.0), 1.0))
            for k in range(2):
                c = cfa[r, k]
                for i in range(nbx):
                    line[r, k, i] = offset[j0, i, c] + (offset[j1, i, c] - offset[j0, i, c]) * ty
        by = min(y >> shift, nby - 1)
        for x in range(0, W, 2):
            fx = (x + 1.0) * inv - 0.5
            i0 = min(max(int(np.floor(fx)), 0), max(nbx - 2, 0))
            i1 = min(i0 + 1, nbx - 1)
            tx = min(max(fx - i0, 0.0), 1.0)
            cell = 0
            for r in range(2):
                for k in range(2):
                    o = line[r, k, i0] + (line[r, k, i1] - line[r, k, i0]) * tx
                    u = np.int32(frame[y + r, x + k]) - np.int32(np.floor(o + 0.5))
                    if u < 0:
                        u = 0
                    elif u > 65535:
                        u = 65535
                    v[r, k] = u
                    cell += u
                    if do_sum:
                        total[y + r, x + k] += u
            if not do_max or lit[by, min(x >> shift, nbx - 1)] != 0:
                continue
            best = np.int32(top[y, x]) + np.int32(top[y, x + 1]) + np.int32(top[y + 1, x]) + np.int32(top[y + 1, x + 1])
            if cell > best:
                for r in range(2):
                    for k in range(2):
                        second[y + r, x + k] = top[y + r, x + k]
                        top[y + r, x + k] = v[r, k]
                        which[y + r, x + k] = index
            else:
                nxt = (np.int32(second[y, x]) + np.int32(second[y, x + 1]) + np.int32(second[y + 1, x])
                       + np.int32(second[y + 1, x + 1]))  # fmt: skip
                if cell > nxt:
                    for r in range(2):
                        for k in range(2):
                            second[y + r, x + k] = v[r, k]


@njit(nogil=True, cache=True)
def block_levels(frame, black, cfa, shift, step, levels, high, scratch):
    """Typical level of each block of a frame, per colour, above black: its median, robust to stars.

    Blocks are 2**shift pixels wide and every `step`-th Bayer cell is sampled.
    `high` gets the 90th percentile of green, which rises when thin bright
    structure (lit branches) appears even if most of the block is still sky.
    `scratch` is (3, enough) float32.
    """
    H, W = frame.shape
    nby, nbx = levels.shape[0], levels.shape[1]
    size = 1 << shift
    count = np.zeros(3, np.int64)
    for by in range(nby):
        ya, yb = by * size, min((by + 1) * size, H)
        if by == nby - 1:
            yb = H
        for bx in range(nbx):
            xa, xb = bx * size, min((bx + 1) * size, W)
            if bx == nbx - 1:
                xb = W
            count[:] = 0
            for y in range(ya, yb - 1, 2 * step):
                for x in range(xa, xb - 1, 2 * step):
                    for p in range(2):
                        for q in range(2):
                            c = cfa[p, q]
                            scratch[c, count[c]] = np.float32(frame[y + p, x + q]) - black[p, q]
                            count[c] += 1
            for c in range(3):
                vals = np.sort(scratch[c, : count[c]])
                levels[by, bx, c] = vals[count[c] // 2]
                if c == 1:
                    high[by, bx] = vals[(9 * count[c]) // 10]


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
def brightest_per_block(excess, which, q, frame_out, excess_out):
    """For each q x q block: the largest excess in it and the frame that gave it. A reduced map for finding streaks."""
    h, w = frame_out.shape
    for j in prange(h):
        for i in range(w):
            best = np.float32(-1e30)
            f = 0
            for a in range(q):
                for b in range(q):
                    e = excess[j * q + a, i * q + b]
                    if e > best:
                        best = e
                        f = which[j * q + a, i * q + b]
            frame_out[j, i] = f
            excess_out[j, i] = best


@njit(nogil=True, cache=True)
def take_second(mx, second, which, mask, frame, y0, x0, black, dark, has_dark):
    """Where `mask` is set and the brightest value came from `frame`, use the second brightest instead."""
    h, w = mask.shape
    n = 0
    for j in range(h):
        y = y0 + j
        for i in range(w):
            x = x0 + i
            if mask[j, i] and which[y, x] == frame:
                b = black[y & 1, x & 1]
                if has_dark:
                    b += dark[y, x]
                mx[y, x] = np.float32(second[y, x]) - b
                n += 1
    return n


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
def trail_excess(mu, mx, sky, A, B, k_mid, k_spread, excess, score):
    """How far the brightest moment of each Bayer cell stands above what noise alone would give.

    Per-frame noise variance is modelled as A*level + B (per Bayer site). The
    brightest of many noisy cell sums sits a predictable distance above the
    cell's level, and each site carries its share of that (in proportion to
    its variance). `excess` is what remains at each site after taking its
    share away; `score`, the same for all four sites of a cell, is the cell's
    excess in units of its scatter, limited so one wild cell cannot pass for
    a trail.

    The level is the mean, or the open sky's own brightness there (`sky`) if
    that is higher: a dark branch that swayed aside for a while shows plain
    sky as its brightest value, and that is not a trail.
    """
    H, W = mu.shape
    for cy in prange(H // 2):
        y = 2 * cy
        for x in range(0, W, 2):
            var_sum = np.float32(0.0)
            d_sum = np.float32(0.0)
            for r in range(2):
                for k in range(2):
                    base = max(mu[y + r, x + k], sky[y + r, x + k])
                    var_sum += max(A[r, k] * base + B[r, k], np.float32(1e-6))
                    d_sum += mx[y + r, x + k] - base
            sd = np.sqrt(var_sum)
            sc = min(max((d_sum - k_mid * sd) / (k_spread * sd), np.float32(-3.0)), np.float32(6.0))
            for r in range(2):
                for k in range(2):
                    base = max(mu[y + r, x + k], sky[y + r, x + k])
                    var = max(A[r, k] * base + B[r, k], np.float32(1e-6))
                    excess[y + r, x + k] = mx[y + r, x + k] - base - k_mid * var / sd
                    score[y + r, x + k] = sc


@njit(parallel=True, nogil=True, cache=True)
def spread_grid(grid, cfa, shift, out):
    """Lay a coarse per-colour grid (blocks of 2**shift pixels) out as a smooth full-size mosaic."""
    H, W = out.shape
    nby, nbx = grid.shape[0], grid.shape[1]
    inv = 1.0 / (1 << shift)
    for y in prange(H):
        fy = (y + 0.5) * inv - 0.5
        j0 = min(max(int(np.floor(fy)), 0), max(nby - 2, 0))
        j1 = min(j0 + 1, nby - 1)
        ty = np.float32(min(max(fy - j0, 0.0), 1.0))
        for x in range(W):
            fx = (x + 0.5) * inv - 0.5
            i0 = min(max(int(np.floor(fx)), 0), max(nbx - 2, 0))
            i1 = min(i0 + 1, nbx - 1)
            tx = np.float32(min(max(fx - i0, 0.0), 1.0))
            c = cfa[y & 1, x & 1]
            top = grid[j0, i0, c] + (grid[j0, i1, c] - grid[j0, i0, c]) * tx
            bot = grid[j1, i0, c] + (grid[j1, i1, c] - grid[j1, i0, c]) * tx
            out[y, x] = top + (bot - top) * ty


@njit(nogil=True, cache=True, inline="always")
def _weight(s, lo, span):
    t = (s - lo) / span
    if t <= 0:
        return np.float32(0.0)
    if t >= 1:
        return np.float32(1.0)
    return np.float32(t * t * (3 - 2 * t))


@njit(nogil=True, cache=True, inline="always")
def _darken(m, glow, dark, fore, ratio):
    """A level with the share `dark` of the sky's glow taken off.

    Above the glow that is a plain subtraction. Below it (branches against
    the sky) a subtraction would hit zero and leave flat black with stray
    colour, so the level falls away as a power of how far below the glow the
    cell lies (`ratio`, from all four sites, so the colour stays what it was).
    Left to follow the subtraction that power is steep, and everything in
    front of the sky becomes a black cut-out. `fore` limits it: at 1 a tree is
    as much darker than the sky as it was in the photos, above 1 it is brought
    up towards the sky but never past it, at 0 it is the black cut-out.
    """
    if m >= glow or glow <= 0:
        return m - dark * glow
    if m <= 0 or ratio <= 0:
        return np.float32(0.0)
    if ratio >= 1:
        return (1 - dark) * m
    steep = np.float32(1000.0) if dark >= np.float32(0.999) else 1 / (1 - dark)
    if fore > 0:
        steep = min(steep, 1 / fore)
    return (1 - dark) * m * np.power(ratio, steep - 1)


@njit(nogil=True, cache=True, inline="always")
def _site(mu, excess, score, sky, A, B, k_mid, y, x, mode, lo, span, strength, dark, fore):
    """Value of one site in the chosen picture: 0 = mean only, 1 = mean plus trails, 2 = plain brightest value.

    `dark` is how much of the sky's own glow is taken off (0..1), `fore` how much
    of the foreground's brightness is kept (1 = as in the photos).
    """
    m = mu[y, x]
    glow = sky[y, x]
    yc, xc = y & ~1, x & ~1
    var_sum = np.float32(0.0)
    e_sum = np.float32(0.0)
    m_sum = np.float32(0.0)
    g_sum = np.float32(0.0)
    for r in range(2):
        for k in range(2):
            var_sum += max(A[r, k] * max(mu[yc + r, xc + k], sky[yc + r, xc + k]) + B[r, k], np.float32(1e-6))
            e_sum += excess[yc + r, xc + k]
            m_sum += mu[yc + r, xc + k]
            g_sum += sky[yc + r, xc + k]
    floor = _darken(m, glow, dark, fore, m_sum / g_sum if g_sum > 0 else np.float32(1.0))
    if mode == 0:
        return floor
    base = max(m, glow)
    # What noise alone adds: the brightest cell sum stands k_mid of its scatter above the cell's level, and this
    # site carries its share of that.
    sd = np.sqrt(var_sum)
    lift = k_mid * max(A[y & 1, x & 1] * base + B[y & 1, x & 1], np.float32(1e-6)) / sd
    e = excess[y, x]
    if mode == 2:
        return base - dark * glow + e + lift
    w = _weight(score[y, x], lo, span)
    if w <= 0:
        return floor
    # `excess` has the noise lift taken off, which is right where the brightest moment was a noise peak. Where it
    # was a star, there was no such lift to take off: the further the cell stands above it, the more is given back.
    whole = k_mid * sd
    if whole > 0:
        e += lift * _weight((e_sum + whole) / whole, np.float32(1.05), np.float32(0.45))
    if e_sum <= 0:
        return floor
    # The trail's own light goes on top of what is there.
    return floor + strength * w * e


@njit(parallel=True, nogil=True, cache=True)
def composite(mu, excess, score, sky, A, B, k_mid, mode, lo, span, strength, dark, fore, gain, cap, out):
    """Full-resolution mosaic of the chosen picture, each site multiplied by its colour's gain (2x2).

    White-balancing here, before the demosaic, matters: the demosaic fills in
    red and blue as differences from green, and for a white star on a dark
    sky those differences are only small once the channels are balanced.
    """
    H, W = mu.shape
    for y in prange(H):
        for x in range(W):
            v = _site(mu, excess, score, sky, A, B, k_mid, y, x, mode, lo, span, strength, dark, fore)
            out[y, x] = gain[y & 1, x & 1] * min(v, cap[y & 1, x & 1])


@njit(parallel=True, nogil=True, cache=True)
def composite_binned(mu, excess, score, sky, A, B, k_mid, mode, lo, span, strength, dark, fore, cap, cfa, cells, out):
    """The chosen picture as camera RGB, averaged over blocks of `cells` x `cells` Bayer cells. No demosaic needed.

    `cap` (2x2) is the level at which each site counts as blown. Capping
    before averaging keeps a blown star white: averaged first, its clipped
    green would no longer be recognisable as clipped and it would turn pink.
    """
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
                            v = _site(mu, excess, score, sky, A, B, k_mid, y + a, x + b, mode, lo, span, strength, dark, fore)
                            acc[cfa[a, b]] += min(v, cap[a, b])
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
def open_sky(mu, sky, lo, hi, out):
    """Mark the sites whose mean is within a few percent of the open sky's level: 255 = plain sky, 0 = something else."""
    H, W = mu.shape
    for y in prange(H):
        for x in range(W):
            g = sky[y, x]
            if g <= 0:
                out[y, x] = 0
                continue
            t = (abs(mu[y, x] / g - 1) - lo) / (hi - lo)
            t = min(max(t, np.float32(0.0)), np.float32(1.0))
            out[y, x] = np.uint8(255 * (1 - t * t * (3 - 2 * t)) + 0.5)


@njit(parallel=True, nogil=True, cache=True)
def smooth_along(img, is_sky, flow, shift, pole, reach, y_off, x_off, out):
    """Average each pixel of open sky with its neighbours along the direction the stars move there.

    A star is equally bright all along its trail, so averaging along the
    trail changes nothing but the noise, and closes the short gap between
    one exposure and the next. It reaches `reach` pixels either way, less
    close to `pole` where the trails curve too tightly for a straight
    stretch of that length. `flow` holds the direction as (cos 2a, sin 2a)
    on a grid of blocks 2**shift pixels wide; `is_sky` keeps branches and
    anything else that is not sky out of it, both as a source and as a
    target.
    """
    H, W = img.shape[0], img.shape[1]
    nby, nbx = flow.shape[0], flow.shape[1]
    inv = 1.0 / (1 << shift)
    RUN = 16
    for y in prange(H):
        fy = (y + y_off + 0.5) * inv - 0.5
        j0 = min(max(int(np.floor(fy)), 0), max(nby - 2, 0))
        j1 = min(j0 + 1, nby - 1)
        wy = min(max(fy - j0, 0.0), 1.0)
        for xa in range(-(x_off % RUN), W, RUN):  # runs are laid out on the whole picture, so a cut-out window agrees with it
            xm = xa + RUN // 2
            fx = (xm + x_off + 0.5) * inv - 0.5
            i0 = min(max(int(np.floor(fx)), 0), max(nbx - 2, 0))
            i1 = min(i0 + 1, nbx - 1)
            wx = min(max(fx - i0, 0.0), 1.0)
            c2 = (flow[j0, i0, 0] * (1 - wx) + flow[j0, i1, 0] * wx) * (1 - wy) + (flow[j1, i0, 0] * (1 - wx) + flow[j1, i1, 0] * wx) * wy
            s2 = (flow[j0, i0, 1] * (1 - wx) + flow[j0, i1, 1] * wx) * (1 - wy) + (flow[j1, i0, 1] * (1 - wx) + flow[j1, i1, 1] * wx) * wy
            a = 0.5 * np.arctan2(s2, c2)
            tx, ty = np.cos(a), np.sin(a)
            r = np.hypot(xm + x_off - pole[0], y + y_off - pole[1])
            K = int(min(reach, np.sqrt(0.6 * r)) + 0.5)  # a chord this long strays under a third of a pixel from the arc
            for x in range(max(xa, 0), min(xa + RUN, W)):
                m = is_sky[y, x]
                if K == 0 or m == 0:
                    out[y, x, 0], out[y, x, 1], out[y, x, 2] = img[y, x, 0], img[y, x, 1], img[y, x, 2]
                    continue
                a0 = np.float32(0.0)
                a1 = np.float32(0.0)
                a2 = np.float32(0.0)
                ws = np.float32(0.0)
                for k in range(-K, K + 1):
                    xx = int(np.floor(x + k * tx + 0.5))
                    yy = int(np.floor(y + k * ty + 0.5))
                    if xx < 0 or yy < 0 or xx >= W or yy >= H:
                        continue
                    w = np.float32(is_sky[yy, xx])
                    a0 += w * img[yy, xx, 0]
                    a1 += w * img[yy, xx, 1]
                    a2 += w * img[yy, xx, 2]
                    ws += w
                f = np.float32(m) / np.float32(255.0)
                out[y, x, 0] = img[y, x, 0] + f * (a0 / ws - img[y, x, 0])
                out[y, x, 1] = img[y, x, 1] + f * (a1 / ws - img[y, x, 1])
                out[y, x, 2] = img[y, x, 2] + f * (a2 / ws - img[y, x, 2])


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
            # Colour is strongest where there is light to carry it; the faintest tones stay closer to neutral.
            sat = 1 + (saturation - 1) * min(Yt * np.float32(8.0), np.float32(1.0))
            for ch, v in ((0, R), (1, G), (2, Bl)):
                d = Yt + sat * (v * ratio - Yt)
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
