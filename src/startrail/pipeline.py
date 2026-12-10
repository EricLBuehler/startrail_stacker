"""End-to-end pipeline: folder of RAW files -> star trail pictures."""

from __future__ import annotations

import collections
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
from tqdm import tqdm

from . import finish, kernels, shake
from .finish import Look
from .ingest import RAW_EXTS, SYNTH_EXT, Decoder, exif_info, with_camera_colour

STACK_FILE = "startrail_stack.npz"
BANDS = 64  # the image is folded in horizontal bands so many frames can be added at once
HOLD = 24  # frames that might be blurred are kept in memory until the whole sequence can judge them
SUSPECT = 0.985  # a frame is held when its foreground detail is below this fraction of its neighbours'
LEVEL_SHIFT = 7  # the sky's brightness is followed on blocks of 2**7 = 128 pixels
LEVEL_STEP = 3  # sampling every third Bayer cell of a block
SKY_PROBES = 9  # frames, spread over the sequence, that define the reference sky



@dataclass
class Config:
    # Stacking. Changing these needs a full run.
    shake: bool = True  # measure camera movement on the foreground and correct it
    shake_tolerance: float = 0.2  # movements smaller than this many pixels are left alone
    drop_blurred: bool = True  # keep frames blurred by vibration out of the mean (they stay in the trails)
    darks: Path | None = None  # folder of dark frames (lens cap on, same settings)
    first: int | None = None  # use only frames first..last (1-based, inclusive)
    last: int | None = None
    long_edge: int | None = None  # longer side of every picture written, in pixels; None = full size
    percent: float | None = None  # use only this share of them, counted from the first one used
    level_sky: bool = True  # bring every frame to the same sky brightness, and leave out what a passing light lit up
    mean_first: int | None = None  # average only frames mean_first..mean_last of those stacked (default: chosen automatically)
    mean_last: int | None = None
    fast_decode: bool = True  # decode Sony tiled RAWs tile by tile
    jobs: int = 0  # 0 = all cores
    quiet: bool = False
    # Look. A re-render may change these.
    look: Look = field(default_factory=Look)
    hot: bool = True  # repair hot pixels
    streaks: bool = True  # take out aeroplane and satellite streaks
    extras: bool = False  # also write the classic and the trail-free pictures
    linear: bool = False  # also write a 32-bit linear TIFF


@dataclass
class Stack:
    """What a run keeps of the frames: enough to make every picture, and to remove single frames' marks later."""

    total: np.ndarray  # uint32 sum of the frames that went into the mean
    top: np.ndarray  # uint16 brightest value each site ever had
    second: np.ndarray  # uint16 second brightest
    which: np.ndarray  # uint16 index of the frame that gave the brightest value
    n_frames: int  # frames stacked
    n_mean: int  # frames in the mean
    colour: dict  # cfa, black, white, white balances, matrices, flip
    dark: np.ndarray | None = None  # float32 mean dark frame above black
    frames: list[dict] = field(default_factory=list)  # per-frame report
    info: dict = field(default_factory=dict)


def list_inputs(folder: Path) -> list[Path]:
    exts = RAW_EXTS | {SYNTH_EXT}
    return sorted(
        p for p in Path(folder).iterdir()
        if p.is_file() and p.suffix.lower() in exts and not p.name.startswith((".", "truth", "startrail_"))
    )  # fmt: skip


def _colour_dict(meta) -> dict:
    lst = lambda v: None if v is None else np.asarray(v, np.float64).tolist()  # noqa: E731
    return {
        "cfa": meta.cfa.tolist(), "black": lst(meta.black), "white": float(meta.white), "flip": int(meta.flip),
        "wb_as_shot": lst(meta.wb_as_shot), "wb_daylight": lst(meta.wb_daylight),
        "cam_xyz": lst(meta.cam_xyz), "cam_srgb": lst(meta.cam_srgb),
    }  # fmt: skip


def _shooting_order(paths: list[Path], exif: list[dict]) -> tuple[list[Path], list[dict]]:
    """Order by capture time when every file has one (file counters wrap around), else by name."""
    if paths and all("taken" in e for e in exif):
        order = sorted(range(len(paths)), key=lambda i: (exif[i]["taken"], paths[i].name))
        return [paths[i] for i in order], [exif[i] for i in order]
    return paths, exif


def _timing(exif: list[dict]) -> dict:
    """Exposure, gaps and span of the sequence, from the files' own clocks."""
    out = {}
    exp = [e["exposure_s"] for e in exif if "exposure_s" in e]
    if exp:
        out["exposure_s"] = float(np.median(exp))
        if max(exp) > 1.05 * min(exp):
            out["exposure_note"] = f"exposure time varies between frames ({min(exp):g} s to {max(exp):g} s)"
    iso = sorted({e["iso"] for e in exif if "iso" in e})
    if iso:
        out["iso"] = iso[0] if len(iso) == 1 else iso
    for key in ("f_number", "focal_mm"):
        vals = [e[key] for e in exif if key in e]
        if vals:
            out[key] = float(np.median(vals))
    t = [e["taken"] for e in exif if "taken" in e]
    if len(t) == len(exif) and len(t) > 1 and exp:
        step = np.diff(t)
        out["interval_s"] = round(float(np.median(step)), 2)
        out["gap_s"] = round(max(0.0, out["interval_s"] - out["exposure_s"]), 2)
        out["span_minutes"] = round((t[-1] - t[0] + out["exposure_s"]) / 60.0, 1)
        late = int(np.sum(step > 1.5 * np.median(step) + 1.0))
        if late:
            out["missing_note"] = f"{late} longer pause(s) between frames: the trails will have gaps there"
    return out


def _probe_indices(n: int) -> list[int]:
    return sorted({0, n // 3, (2 * n) // 3, n - 1})


def _sky_probe_indices(n: int) -> list[int]:
    return sorted({int(round(v)) for v in np.linspace(0, n - 1, min(n, SKY_PROBES))} | set(_probe_indices(n)))


def _levels(frame, meta, scratch=None):
    """Typical level of every block of a frame per colour, and the 90th percentile of green."""
    H, W = frame.shape
    size = 1 << LEVEL_SHIFT
    nby, nbx = max(1, H // size), max(1, W // size)
    levels, high = np.empty((nby, nbx, 3), np.float32), np.empty((nby, nbx), np.float32)
    if scratch is None:
        scratch = np.empty((3, 4 * size * size), np.float32)
    kernels.block_levels(frame, np.asarray(meta.black, np.float32), meta.cfa, LEVEL_SHIFT, LEVEL_STEP, levels, high, scratch)
    return levels, high


def _sky_factor(green, ref_green) -> float:
    """How bright a frame's sky is as a whole, relative to the reference, judged on the blocks that have light in them."""
    ok = ref_green > max(8.0, 0.25 * float(np.median(ref_green)))
    return float(np.median(green[ok] / ref_green[ok])) if ok.sum() >= 4 else 1.0


def _sky_offsets(levels, high, ref, ref_high, slack, slack_high):
    """What to take off a frame so its sky matches the reference, and where the frame was lit by something.

    A frame's sky differs from the reference smoothly: haze, the moon, the
    glow of a town. That difference is the offset. A passing light is
    different: it makes parts of the scene jump far above what the rest of
    the frame's sky did. Those blocks are marked, with a margin.
    """
    import cv2

    g_ref = np.maximum(ref[..., 1], 1.0)
    factor = _sky_factor(levels[..., 1], g_ref)
    expect, expect_high = factor * g_ref, factor * np.maximum(ref_high, 1.0)
    # `slack` is how much each block varies from frame to frame anyway (a block half sky, half tree is never steady).
    lit = (levels[..., 1] - expect > 0.08 * expect + 3.0 + 6.0 * slack) | (high - expect_high > 0.12 * expect_high + 6.0 + 6.0 * slack_high)
    fraction = float(lit.mean())
    offset = levels - ref
    if fraction < 0.004:  # a block or two: not a light, just the scatter of the measurement
        lit[:] = False
        fraction = 0.0
    else:
        lit = cv2.dilate(lit.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        offset[lit] = ((factor - 1.0) * ref)[lit]  # what the rest of the frame did, so the edges blend
    offset = cv2.blur(offset, (3, 3), borderType=cv2.BORDER_REPLICATE)
    return np.ascontiguousarray(offset, np.float32), lit.astype(np.uint8), fraction, factor


def _steady_span(order: list[int], fields: list[np.ndarray | None], n: int) -> tuple[int, int] | None:
    """The longest stretch of the sequence over which the foreground kept its shape.

    `fields` holds, for each probe frame in `order`, how far every patch of
    foreground sat from where it was in the reference frame (None if that
    could not be measured). Returns first and last frame index of the stretch.
    """
    known = [(i, f) for i, f in zip(order, fields) if f is not None]
    best = None
    for a in range(len(known)):
        for b in range(a + 1, len(known)):
            stack = np.stack([f for _, f in known[a : b + 1]])
            centre = np.nanmedian(stack, axis=0)
            spread = np.sqrt(np.nanmean(np.sum((stack - centre) ** 2, axis=2), axis=1))  # rms over patches, per probe
            if np.all(spread <= 1.0):
                lo = 0 if a == 0 else known[a][0]
                hi = n - 1 if b == len(known) - 1 else known[b][0]
                if best is None or hi - lo > best[1] - best[0]:
                    best = (lo, hi)
    return best


def _average_darks(folder: Path, dec: Decoder, pool, jobs: int, say) -> np.ndarray | None:
    paths = list_inputs(folder)
    if not paths:
        say(f"no dark frames found in {folder}")
        return None
    H, W = dec.meta.shape
    total = np.zeros((H, W), np.uint32)
    locks = [threading.Lock() for _ in range(BANDS)]
    edges = (np.linspace(0, H, BANDS + 1).astype(int) // 2) * 2
    edges[-1] = H
    local = threading.local()

    def one(item):
        i, path = item
        buf = getattr(local, "buf", None)
        if buf is None:
            buf = local.buf = dec.new_buffer()
        try:
            dec.decode(path, buf)
        except Exception:
            return 0
        for k in range(BANDS):
            j = (k + 7 * i) % BANDS
            with locks[j]:
                kernels.add_rows(buf, edges[j], edges[j + 1], total)
        return 1

    used = sum(pool.map(one, enumerate(paths)))
    if not used:
        say("none of the dark frames could be read")
        return None
    black = np.tile(np.asarray(dec.meta.black, np.float32), (H // 2, W // 2))
    say(f"averaged {used} dark frames")
    return total.astype(np.float32) / np.float32(used) - black


def run(folder: Path, cfg: Config, paths: list[Path] | None = None) -> Stack:
    """Stack the RAW files in `folder` (or just `paths`)."""
    say = (lambda *_a, **_k: None) if cfg.quiet else print
    jobs = cfg.jobs or os.cpu_count() or 4
    t_start = time.time()

    paths = list_inputs(folder) if paths is None else list(paths)
    if not paths:
        raise RuntimeError(f"no RAW files found in {folder}")
    # Cloud folders (Dropbox, iCloud) can list files whose contents are not on this computer.
    absent = [p for p in paths if p.stat().st_size == 0]
    if absent:
        raise RuntimeError(
            f"{len(absent)} of {len(paths)} files are empty on this computer (first: {absent[0].name}). If the folder is "
            "in Dropbox or iCloud, make it available offline first, then run again."
        )
    with ThreadPoolExecutor(jobs) as pool:
        exif = list(pool.map(exif_info, paths))
        paths, exif = _shooting_order(paths, exif)
        lo, hi = (cfg.first or 1) - 1, cfg.last or len(paths)
        if cfg.percent is not None:
            hi = min(hi, lo + max(1, round((min(hi, len(paths)) - lo) * cfg.percent / 100.0)))
        paths, exif = paths[max(lo, 0) : hi], exif[max(lo, 0) : hi]
        n = len(paths)
        if n < 2:
            raise RuntimeError(f"need at least 2 frames to stack, got {n}")
        if n > 65535:
            raise RuntimeError("more than 65535 frames in one stack is not supported")
        timing = _timing(exif)
        line = f"{n} frames in {folder}"
        if "exposure_s" in timing:
            line += f": {timing['exposure_s']:g} s each"
            if "span_minutes" in timing:
                line += f", {timing['gap_s']:g} s apart, {timing['span_minutes']:g} minutes in all"
        say(line)
        for key in ("exposure_note", "missing_note"):
            if key in timing:
                say("note: " + timing[key])

        dec = Decoder(paths[0], allow_tiles=cfg.fast_decode, pool=pool)
        meta_future = pool.submit(with_camera_colour, dec.meta, paths[0])
        H, W = dec.meta.shape
        say(f"{W}x{H} px, decoding with {'the fast tile decoder' if dec.kind == 'tiles' else dec.kind}")

        # A few frames spread over the night show which parts of the scene stand still.
        probe_ids = _probe_indices(n)
        sky_ids = _sky_probe_indices(n) if cfg.level_sky else probe_ids
        probes = {0: dec.first_frame}
        failed: dict[int, str] = {}
        for i in sky_ids[1:]:
            buf = dec.new_buffer()
            try:
                dec.decode(paths[i], buf, pool)
                probes[i] = buf
            except Exception as e:
                failed[i] = f"{type(e).__name__}: {e}"
        ref_index = 0
        tracker = shake.Tracker((H, W), np.asarray(dec.meta.black, np.float32))
        if cfg.shake:
            order = [i for i in probe_ids if i in probes]
            tracker = shake.build_tracker([probes[i] for i in order], dec.meta.black, pool)
            if tracker.active and len(order) > 2:
                # If the first frame is the odd one out (the tripod settled after it), line up on the majority instead.
                moves = [shake.Motion()] + [tracker.measure(probes[i]) for i in order[1:]]
                pos = np.array([[m.dx, m.dy] for m in moves])
                near = (np.hypot(*(pos[:, None, :] - pos[None, :, :]).transpose(2, 0, 1)) <= cfg.shake_tolerance).sum(1)
                best = int(np.argmax(near))
                if best != 0 and near[best] > near[0] and all(m.measured for m in moves[1:]):
                    ref_index = order[best]
                    order = [ref_index] + [i for i in order if i != ref_index]
                    tracker = shake.build_tracker([probes[i] for i in order], dec.meta.black, pool)
            if tracker.active:
                say(f"watching {len(tracker.origins)} fixed patches of foreground for camera movement")
            else:
                say("note: " + (tracker.note or "camera movement cannot be measured"))

        # Was it the camera that moved, or the scene? A camera moves every patch alike. If the probe frames show the
        # patches going their own ways (trees do, over a night), nothing is corrected, and the average is taken over
        # the stretch where the foreground held still, so that it stays sharp.
        correct = tracker.active
        mean_lo, mean_hi = (cfg.mean_first or 1) - 1, (cfg.mean_last or n) - 1
        loose = None
        if tracker.active:
            order = [i for i in sky_ids if i in probes]
            moves = {i: (shake.Motion(measured=True, field=np.zeros((len(tracker.origins), 2))) if i == ref_index else tracker.measure(probes[i]))
                     for i in order}  # fmt: skip
            worst = max((m.scatter for m in moves.values() if m.measured and not m.rigid()), default=0.0)
            if worst > 0:
                correct = False
                loose = round(float(worst), 2)
                say(f"note: the foreground shifts on its own during the sequence (patches disagree by up to {worst:.1f} px), "
                    "so this is not treated as camera movement and nothing is shifted")  # fmt: skip
                if cfg.mean_first is None and cfg.mean_last is None:
                    span = _steady_span(order, [moves[i].field if moves[i].cells >= 3 or i == ref_index else None for i in order], n)
                    if span is not None and span[1] - span[0] + 1 >= 0.25 * n and span != (0, n - 1):
                        mean_lo, mean_hi = span
                        say(f"      averaging frames {mean_lo + 1}-{mean_hi + 1}, where it held still, so the foreground stays sharp")

        ref_levels = ref_high = None
        if cfg.level_sky:
            lv = [_levels(probes[i], dec.meta) for i in sky_ids if i in probes]
            ref_levels = np.median(np.stack([a for a, _ in lv]), axis=0).astype(np.float32)
            ref_high = np.median(np.stack([b for _, b in lv]), axis=0).astype(np.float32)
            fs = [_sky_factor(a[..., 1], np.maximum(ref_levels[..., 1], 1.0)) for a, _ in lv]
            g = np.stack([a[..., 1] / f for (a, _), f in zip(lv, fs)])
            h = np.stack([b / f for (_, b), f in zip(lv, fs)])
            slack = (1.4826 * np.median(np.abs(g - np.median(g, axis=0)), axis=0)).astype(np.float32)
            slack_high = (1.4826 * np.median(np.abs(h - np.median(h, axis=0)), axis=0)).astype(np.float32)
        # Noise, measured from two neighbouring frames in the middle of the sequence (see finish.noise_from_pair).
        noise_future = None
        mid = sky_ids[len(sky_ids) // 2]
        if mid in probes and mid + 1 < n and (mid + 1) not in failed:
            try:
                mate = probes.get(mid + 1)
                if mate is None:
                    mate = dec.new_buffer()
                    dec.decode(paths[mid + 1], mate, pool)
                noise_future = pool.submit(finish.noise_from_pair, probes[mid], mate, dec.meta.black, dec.meta.cfa)
            except Exception:
                noise_future = None
        size = 1 << LEVEL_SHIFT
        no_offset = np.zeros((max(1, H // size), max(1, W // size), 3), np.float32)
        no_lit = np.zeros(no_offset.shape[:2], np.uint8)

        total = np.zeros((H, W), np.uint32)
        top = np.zeros((H, W), np.uint16)
        second = np.zeros((H, W), np.uint16)
        which = np.zeros((H, W), np.uint16)
        locks = [threading.Lock() for _ in range(BANDS)]
        edges = (np.linspace(0, H, BANDS + 1).astype(int) // 2) * 2
        edges[-1] = H
        local = threading.local()
        held: dict[int, np.ndarray | None] = {}  # frames whose place in the mean is decided at the end
        held_offsets: dict[int, np.ndarray] = {}
        recent: collections.deque = collections.deque(maxlen=21)
        held_lock = threading.Lock()
        hot_lock = threading.Lock()
        # Correcting a frame needs three full float planes of scratch per thread. Allow as many at once as memory affords.
        try:
            ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (ValueError, OSError, AttributeError):
            ram = 16 << 30
        correcting = threading.Semaphore(int(np.clip(0.35 * ram / (12.0 * H * W + 1), 1, jobs)))
        balance = dec.meta.wb_as_shot if dec.meta.wb_as_shot is not None else np.ones(3, np.float32)
        hot_sites: list = []  # filled the first time a frame has to be resampled

        def strong_hot_pixels():
            """Sites that spike in every probe frame. Stars have moved between probes; hot pixels have not."""
            with hot_lock:
                if not hot_sites:
                    mask = None
                    for frame in probes.values():
                        m = np.empty((H, W), np.uint8)
                        sub = frame[H // 4 : 3 * H // 4 : 3, W // 4 : 3 * W // 4 : 3].astype(np.float32)
                        d = sub[:, 2:] - sub[:, :-2]
                        grain = 1.4826 * float(np.median(np.abs(d - np.median(d)))) / np.sqrt(2) + 1.0
                        kernels.find_spikes(frame, np.float32(0.1), np.float32(6.0 * grain), m)
                        mask = m if mask is None else mask & m
                    ys, xs = np.nonzero(mask)
                    hot_sites.append((ys.astype(np.int64), xs.astype(np.int64)))
            return hot_sites[0]

        def one(i: int) -> dict:
            rec = {"index": i, "file": paths[i].name, **{k: v for k, v in exif[i].items() if k in ("taken_text", "exposure_s", "iso")}}
            if i in failed:
                return {**rec, "stacked": False, "error": failed[i]}
            frame = probes.get(i)
            if frame is None:
                frame = getattr(local, "buf", None)
                if frame is None:
                    frame = local.buf = dec.new_buffer()
                try:
                    rec["decoder"] = dec.decode(paths[i], frame)
                except Exception as e:
                    return {**rec, "stacked": False, "error": f"{type(e).__name__}: {e}"}
            else:
                rec["decoder"] = dec.kind
            in_mean, mine = mean_lo <= i <= mean_hi, i not in probes  # mine: the frame lives in this thread's own buffer
            in_window = in_mean
            if tracker.active:
                m = shake.Motion(cells=len(tracker.origins), strength=1.0, measured=True) if i == ref_index else tracker.measure(frame)
                rec.update(dx=round(m.dx, 3), dy=round(m.dy, 3), rotation_deg=round(float(np.degrees(m.theta)), 5),
                           uncertainty=round(m.error, 3), patches=m.cells,
                           sharpness=None if m.strength is None else round(m.strength, 3), measured=m.measured)  # fmt: skip
                rec["together"] = bool(m.rigid())
                # Correct only what is both big enough to matter and clearly more than the measurement's own uncertainty.
                if correct and m.rigid() and m.reach((H, W)) > max(cfg.shake_tolerance, 3.0 * m.error):
                    ys, xs = strong_hot_pixels()
                    if i in probes:  # probe frames are shared; work on a copy
                        frame = frame.copy()
                    if len(ys):
                        kernels.repair_sites(frame, ys, xs)
                    out = getattr(local, "warped", None)
                    if out is None:
                        out = local.warped = dec.new_buffer()
                    with correcting:  # the scratch space is large, so only so many at once
                        planes = getattr(local, "planes", None)
                        if planes is None:
                            planes = local.planes = np.empty((3, H, W), np.float32)
                        frame = shake.warp_to_reference(frame, m, out, dec.meta.cfa, dec.meta.black, balance, planes)
                    rec["corrected"] = True
                    mine = True
            offset, lit = no_offset, no_lit
            if ref_levels is not None:
                scratch = getattr(local, "scratch", None)
                if scratch is None:
                    scratch = local.scratch = np.empty((3, 4 * size * size), np.float32)
                offset, lit, fraction, factor = _sky_offsets(*_levels(frame, dec.meta, scratch), ref_levels, ref_high, slack, slack_high)
                rec["sky"] = round(factor, 4)
                if fraction > 0:  # a light came on: keep this frame out of the average, and its lit parts out of the trails
                    rec["lit"] = round(fraction, 3)
                    in_mean = False
            # A frame whose foreground detail dips may have shaken during its exposure. Whether the dip is real is
            # only known once the whole sequence is measured, so the frame is kept until then.
            if in_mean and tracker.active and cfg.drop_blurred and m.strength is not None and i != ref_index:
                with held_lock:
                    usual = float(np.median(recent)) if len(recent) >= 5 else 1.0
                    recent.append(m.strength)
                    if m.strength < SUSPECT * usual and len(held) < HOLD:
                        held[i] = None
                        held_offsets[i] = offset
                        in_mean = False
            for k in range(BANDS):
                j = (k + 7 * i) % BANDS
                with locks[j]:
                    kernels.accumulate(frame, edges[j], edges[j + 1], i, in_mean, True, total, top, second, which,
                                       dec.meta.cfa, offset, lit, LEVEL_SHIFT)  # fmt: skip
            rec["in_window"] = in_window
            if i in held:
                # Keep the pixels; this thread gets a fresh buffer next time.
                held[i] = frame
                if mine:
                    if frame is getattr(local, "warped", None):
                        local.warped = None
                    else:
                        local.buf = None
            return {**rec, "stacked": True, "in_mean": in_mean}

        def add_to_mean(i: int):
            for k in range(BANDS):
                j = (k + 7 * i) % BANDS
                with locks[j]:
                    kernels.accumulate(held[i], edges[j], edges[j + 1], i, True, False, total, top, second, which,
                                       dec.meta.cfa, held_offsets[i], no_lit, LEVEL_SHIFT)  # fmt: skip

        recs = list(tqdm(pool.map(one, range(n)), total=n, desc="stack", unit="frame", disable=cfg.quiet))
        good = [r for r in recs if r["stacked"]]
        # Blurred frames are the ones whose foreground detail falls clearly below that of the frames around them.
        # Only now, with the whole sequence measured, is "clearly" known.
        sharp = np.array([r.get("sharpness") if r.get("sharpness") is not None else np.nan for r in recs], np.float64)
        if cfg.drop_blurred and np.isfinite(sharp).sum() >= 8:
            near = np.array([np.nanmedian(sharp[max(0, k - 10) : k + 11]) for k in range(n)])
            resid = sharp - near
            scatter = 1.4826 * float(np.nanmedian(np.abs(resid - np.nanmedian(resid))))
            for k in np.nonzero(resid < -np.maximum(6.0 * scatter, 0.03 * near))[0]:
                if not recs[int(k)].get("lit"):  # a lit frame looks different for a reason already known
                    recs[int(k)]["blurred"] = True
        keep = [i for i in held if not recs[i].get("blurred")]
        list(pool.map(add_to_mean, keep))
        for i in keep:
            recs[i]["in_mean"] = True
        held.clear()
        if len(good) < 2:
            reasons = "; ".join(sorted({r.get("error", "?") for r in recs if not r["stacked"]}))
            raise RuntimeError(f"need at least 2 usable frames, got {len(good)} ({reasons})")
        n_mean = sum(r["in_mean"] for r in good)
        if n_mean == 0:  # every frame was called blurred, so the test was wrong, not the frames
            raise RuntimeError("every frame was judged blurred; run again with --keep-blurred")
        noise_pair = noise_future.result() if noise_future is not None else None
        t_stacked = time.time()

        dark = _average_darks(Path(cfg.darks), dec, pool, jobs, say) if cfg.darks else None
        meta = meta_future.result()

    info = {
        "frames": n, "stacked": len(good), "in_mean": n_mean, "size": [W, H], "decoder": dec.kind,
        "reference": paths[ref_index].name, **timing,
        "seconds_stacking": round(t_stacked - t_start, 1),
        "frames_per_second": round(n / max(t_stacked - t_start, 1e-6), 1),
    }  # fmt: skip
    if tracker.active:
        ms = [r for r in good if r.get("measured")]
        if ms:
            d = np.array([[r["dx"], r["dy"]] for r in ms])
            info["shake"] = {
                "patches": len(tracker.origins), "measured": len(ms), "corrected": sum(bool(r.get("corrected")) for r in good),
                "blurred": sum(bool(r.get("blurred")) for r in good),
                "largest_px": round(float(np.hypot(d[:, 0], d[:, 1]).max()), 2),
                "typical_px": round(float(np.median(np.hypot(d[:, 0], d[:, 1]))), 3),
            }  # fmt: skip
            s = info["shake"]
            if loose is not None:
                s["foreground_moves_on_its_own_px"] = loose
            say(f"{'foreground' if loose is not None else 'camera'} movement: typically {s['typical_px']:.2f} px, at most "
                f"{s['largest_px']:.2f} px; {s['corrected']} frames corrected, {s['blurred']} blurred")  # fmt: skip
    else:
        info["shake"] = {"note": tracker.note or "not measured"}
    info["mean_frames"] = [mean_lo + 1, mean_hi + 1]
    if noise_pair:
        info["noise_pair"] = noise_pair
    lit_frames = [r for r in good if r.get("lit")]
    if ref_levels is not None:
        sky = np.array([r["sky"] for r in good if "sky" in r])
        info["sky"] = {"brightest": round(float(sky.max()), 3), "dimmest": round(float(sky.min()), 3), "lit_frames": len(lit_frames)}
        say(f"sky brightness ran from {sky.max():.2f} to {sky.min():.2f} of typical and was evened out"
            + (f"; {len(lit_frames)} frames had the scene lit by a light and were kept out of the average" if lit_frames else ""))
    dropped = [r for r in recs if not r["stacked"]]
    if dropped:
        say(f"note: {len(dropped)} file(s) could not be read and were skipped")
    say(f"stacked {len(good)} frames in {info['seconds_stacking']} s ({info['frames_per_second']} frames/s)")
    look = asdict(cfg.look)
    info["config"] = {**{f.name: getattr(cfg, f.name) for f in fields(cfg) if f.name not in ("look", "darks")},
                      "darks": str(cfg.darks) if cfg.darks else None, "look": look}  # fmt: skip
    return Stack(total, top, second, which, len(good), n_mean, _colour_dict(meta), dark, recs, info)


def save_stack(stack: Stack, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / STACK_FILE
    meta = json.dumps({"colour": stack.colour, "frames": stack.frames, "info": stack.info,
                       "n_frames": stack.n_frames, "n_mean": stack.n_mean})  # fmt: skip
    arrays = {"total": stack.total, "top": stack.top, "second": stack.second, "which": stack.which}
    if stack.dark is not None:
        arrays["dark"] = stack.dark
    np.savez(path, meta=np.array(meta), **arrays)
    return path


def load_stack(out: Path) -> Stack:
    """The stack a previous run saved in `out`."""
    path = Path(out) / STACK_FILE
    if not path.exists():
        raise RuntimeError(f"no saved stack at {path}; run startrail on the RAW folder once first")
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    return Stack(z["total"], z["top"], z["second"], z["which"], meta["n_frames"], meta["n_mean"], meta["colour"],
                 z["dark"] if "dark" in z.files else None, meta["frames"], meta["info"])  # fmt: skip


def write_outputs(stack: Stack, prep: finish.Prepared, out: Path, cfg: Config, save: bool = True) -> dict[str, Path]:
    """Render and write the pictures, the report, and (after a full run) the stack itself."""
    import tifffile
    from PIL import Image, ImageCms

    out.mkdir(parents=True, exist_ok=True)
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    jobs = cfg.jobs or os.cpu_count() or 4
    files: dict[str, Path] = {}

    def tiff(name, arr, **kw):
        p = out / name
        try:
            tifffile.imwrite(p, arr, photometric="rgb", compression="zlib", compressionargs={"level": 3},
                             predictor=True, tile=(512, 512), maxworkers=jobs, **kw)  # fmt: skip
        except Exception:
            tifffile.imwrite(p, arr, photometric="rgb", **kw)
        files[name] = p

    def jpeg(name, img16):
        p = out / name
        Image.fromarray((img16 >> 8).astype(np.uint8)).save(p, quality=95, subsampling=0, icc_profile=icc)
        files[name] = p

    look = cfg.look
    pictures = [("startrails", look)]
    if cfg.extras:
        from dataclasses import replace

        pictures += [("startrails_classic", replace(look, view="classic")), ("startrails_no_trails", replace(look, view="clean"))]
    with ThreadPoolExecutor(4) as pool:
        jobs_out = []
        for name, lk in pictures:
            img = finish.render(prep, stack.colour, lk, long_edge=cfg.long_edge)
            jobs_out.append(pool.submit(jpeg, name + ".jpg", img))
            if name == "startrails":
                jobs_out.append(pool.submit(tiff, name + ".tif", img, iccprofile=icc))
        if cfg.linear:
            jobs_out.append(pool.submit(tiff, "startrails_linear.tif", finish.render_linear(prep, stack.colour, look, cfg.long_edge)))
        if save:  # lets --rerender and --ui work without stacking again
            jobs_out.append(pool.submit(lambda: files.__setitem__(STACK_FILE, save_stack(stack, out))))
        for j in jobs_out:
            j.result()
    p = out / "report.json"
    summary = {**stack.info, **prep.info, "look": asdict(look), "long_edge": cfg.long_edge}
    p.write_text(json.dumps({"summary": summary, "frames": stack.frames}, indent=2, default=str))
    files["report.json"] = p
    return files
