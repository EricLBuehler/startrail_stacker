"""Command line: startrail FOLDER [options]."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="startrail",
        description="Stack a sequence of RAW photos from a fixed camera into one star trail picture.",
    )
    ap.add_argument("folder", type=Path, help="folder containing the RAW files")
    ap.add_argument("-o", "--out", type=Path, help="output folder (default: FOLDER/startrail_out)")
    ap.add_argument("--rerender", action="store_true",
                    help="reuse the stack saved by a previous run and only redo the look (the options under 'look')")  # fmt: skip
    ap.add_argument("--ui", action="store_true",
                    help="open a page in the browser with sliders for the look, working from the stack saved by a previous run")  # fmt: skip

    g = ap.add_argument_group("look (can be changed later with --rerender or --ui)")
    g.add_argument("--view", choices=["trails", "classic", "clean"], default="trails",
                   help="trails: clean background plus trails (default). classic: plain brightest-pixel stack. "
                        "clean: the average, with no trails")  # fmt: skip
    g.add_argument("--exposure", type=float, default=0.0, help="brightness in stops, relative to automatic (default 0)")
    g.add_argument("--trails", type=float, default=1.0, help="trail brightness; 1 is as recorded (default 1)")
    g.add_argument("--cleanup", type=float, default=3.0,
                   help="how clearly a pixel must stand out before it counts as trail, in standard deviations "
                        "(default 3). Lower keeps fainter trails and more grain; 0 turns cleanup off")  # fmt: skip
    g.add_argument("--black", type=float, default=0.85, help="how much of the sky's glow to take off, 0-1 (default 0.85)")
    g.add_argument("--foreground", type=float, default=1.0,
                   help="brightness of trees and ground against the sky: 0 black cut-outs, 1 as in the photos, "
                        "more lifts them towards the sky (default 1)")
    g.add_argument("--contrast", type=float, default=1.3, help="contrast (default 1.3)")
    g.add_argument("--saturation", type=float, default=1.7, help="colour strength (default 1.7)")
    g.add_argument("--wb", choices=["as-shot", "daylight"], default="as-shot", help="white balance (default as-shot)")
    g.add_argument("--warmth", type=float, default=0.0, help="shift the white balance: -1 cooler to +1 warmer (default 0)")
    g.add_argument("--smooth", type=float, default=1.0,
                   help="how far each trail is averaged along itself: less grain, no gaps between exposures; "
                   "0 turns it off (default 1)")  # fmt: skip
    g.add_argument("--no-hot-pixels", action="store_true", help="do not repair hot pixels")
    g.add_argument("--keep-streaks", action="store_true", help="leave aeroplane, satellite and meteor streaks in")
    g.add_argument("--long-edge", type=int, metavar="PIXELS",
                   help="longer side of every picture written, in pixels; the shorter side follows from the photo's "
                        "shape. Only ever makes them smaller (default: full size)")
    g.add_argument("--extras", action="store_true",
                   help="also write startrails_classic.jpg (plain stack) and startrails_no_trails.jpg (the average)")  # fmt: skip
    g.add_argument("--linear", action="store_true", help="also write startrails_linear.tif: 32-bit float, linear, no tone curve")

    s = ap.add_argument_group("stacking (needs a full run)")
    s.add_argument("--darks", type=Path, help="folder of dark frames (lens cap on, same exposure and ISO)")
    s.add_argument("--first", type=int, help="first frame to use, counting from 1 in shooting order")
    s.add_argument("--last", type=int, help="last frame to use")
    s.add_argument("--percent", type=float, metavar="P",
                   help="use only the first P percent of the frames (of those left by --first/--last): shorter trails")
    s.add_argument("--no-shake", action="store_true", help="do not measure or correct camera movement")
    s.add_argument("--shake-tolerance", type=float, default=0.2,
                   help="camera movement below this many pixels is left uncorrected (default 0.2)")  # fmt: skip
    s.add_argument("--keep-blurred", action="store_true", help="include frames blurred by vibration in the average")
    s.add_argument("--no-level-sky", action="store_true",
                   help="do not even out the sky's brightness between frames or set aside frames lit by a passing light")  # fmt: skip
    s.add_argument("--mean-frames", type=int, nargs=2, metavar=("FIRST", "LAST"),
                   help="average only these frames (the trails still use all); default: chosen automatically")  # fmt: skip
    s.add_argument("--no-fast-decode", action="store_true", help="always decode with LibRaw (slower; for troubleshooting)")
    s.add_argument("-j", "--jobs", type=int, default=0, help="worker count (default: all cores)")
    ap.add_argument("-q", "--quiet", action="store_true")
    a = ap.parse_args(argv)

    if not a.folder.is_dir():
        ap.error(f"{a.folder} is not a folder")
    if a.darks is not None and not a.darks.is_dir():
        ap.error(f"{a.darks} is not a folder")
    if a.first is not None and a.first < 1:
        ap.error("--first counts from 1")
    if a.long_edge is not None and a.long_edge < 16:
        ap.error("--long-edge must be at least 16 pixels")
    if a.percent is not None and not 0 < a.percent <= 100:
        ap.error("--percent must be above 0 and at most 100")
    if a.last is not None and a.last < (a.first or 1):
        ap.error("--last must not be before --first")

    from . import finish
    from .pipeline import Config, load_stack, run, write_outputs

    look = finish.Look(view=a.view, wb=a.wb, warmth=a.warmth, exposure=a.exposure, trails=a.trails, cleanup=a.cleanup,
                       black=a.black, foreground=a.foreground, contrast=a.contrast, saturation=a.saturation, smooth=a.smooth)  # fmt: skip
    cfg = Config(
        shake=not a.no_shake, shake_tolerance=a.shake_tolerance, drop_blurred=not a.keep_blurred, darks=a.darks,
        level_sky=not a.no_level_sky, mean_first=a.mean_frames[0] if a.mean_frames else None,
        mean_last=a.mean_frames[1] if a.mean_frames else None,
        first=a.first, last=a.last, percent=a.percent, fast_decode=not a.no_fast_decode, jobs=a.jobs, quiet=a.quiet, look=look,
        hot=not a.no_hot_pixels, streaks=not a.keep_streaks, extras=a.extras, linear=a.linear, long_edge=a.long_edge,
    )  # fmt: skip
    out = a.out or a.folder / "startrail_out"
    say = (lambda *_a, **_k: None) if a.quiet else print
    if a.ui:
        from .ui import serve

        try:
            return serve(out, cfg, a.folder)
        except RuntimeError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
    try:
        t0 = time.time()
        stack = load_stack(out) if a.rerender else run(a.folder, cfg)
        t1 = time.time()
        prep = finish.prepare(stack, hot=cfg.hot, streaks=cfg.streaks)
        files = write_outputs(stack, prep, out, cfg, save=not a.rerender)
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if prep.info.get("hot_pixels"):
        say(f"repaired {prep.info['hot_pixels']} hot pixels")
    if prep.info.get("streaks"):
        say(f"took out streaks (aeroplanes, satellites) from {prep.info['streaks']} frames")
    say(f"wrote {len(files)} files to {out} ({time.time() - t1:.1f} s to develop and save, {time.time() - t0:.1f} s in all)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
