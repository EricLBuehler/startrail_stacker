# startrail

Stacks a sequence of RAW photos from a camera on a tripod into one star trail picture.

```
uv run startrail /path/to/folder/of/raws
```

Results go to `startrail_out/` inside that folder (or `-o DIR`):

| File | What it is |
| --- | --- |
| `startrails.jpg` / `.tif` | The picture: dark sky, full-strength trails, sharp foreground. 16-bit sRGB TIFF for editing. |
| `report.json` | Per-frame movement, sky brightness, sharpness, and what was done with each frame. |
| `startrail_stack.npz` | The saved stack, so `--rerender` and `--ui` can redo the look without stacking again. |

With `--extras` it also writes `startrails_classic.jpg` (the plain brightest-pixel stack) and
`startrails_no_trails.jpg` (the average: foreground and sky with no trails). `--linear` adds
`startrails_linear.tif`, 32-bit float with no tone curve.

## Tuning the look quickly

A full run saves the stack. After that, sliders in the browser:

```
uv run startrail /path/to/folder/of/raws --ui
```

Every slider re-renders in a few hundredths of a second. Click the picture for a full-resolution
window (drag to move, click to go back). "Compare with classic stack" puts a draggable split
through the picture. Shift-click a streak to see which photo it came from; the Originals tab steps
through the photos themselves.

Or from the command line, about a second per try:

```
uv run startrail /path/to/folder/of/raws --rerender --exposure 0.5 --trails 1.5
```

`--rerender` honours everything under "look" in `--help`: `--view`, `--exposure`, `--trails`,
`--cleanup`, `--black`, `--foreground`, `--contrast`, `--saturation`, `--smooth`, `--wb`, `--warmth`,
`--no-hot-pixels`, `--keep-streaks`, `--long-edge`, `--extras`, `--linear`. Stacking options need a full run.

## How it works

1. **Decode** every RAW to its undemosaiced Bayer mosaic, many frames at once. Sony tiled lossless
   ARW files are decoded tile by tile with a lossless-JPEG codec, which runs on every core; this is
   checked bit-for-bit against LibRaw on the first file of every run, and anything else falls back
   to LibRaw. `--no-fast-decode` forces LibRaw.
2. **Watch the foreground for movement.** A few frames spread over the night show which patches
   of the scene stand still; every frame is then measured against those. If the patches all moved
   together, the camera moved: such frames are demosaiced, shifted back into place and returned
   to raw. If they went their own ways (trees droop and sway over a night, a lens changes its
   magnification slightly as it cools), nothing is shifted; instead the average is taken over the
   longest stretch in which the foreground held still, so it stays sharp. Frames blurred by
   vibration stay in the trails but are kept out of the average.
3. **Even out the sky.** Each frame's sky brightness is measured on a coarse grid and brought to a
   common level, so that haze or a setting moon does not decide which frame is "brightest". A frame
   in which parts of the scene suddenly stand far above that (headlights on the trees) is kept out
   of the average, and its lit parts out of the trails.
4. **Stack in one pass**, on raw data. Each frame is folded into a running sum, the brightest
   moment of every 2x2 Bayer cell, the second brightest, and which frame gave the brightest.
   Choosing per cell rather than per pixel means a star's red, green and blue come from the same
   frame; chosen pixel by pixel, faint trails turn green. Memory use does not grow with the number
   of frames.
5. **Separate trails from noise.** The noise is measured from two neighbouring frames. The
   brightest moment of a cell stands a predictable distance above its average if it was only
   noise; what is left after taking that away, where a small neighbourhood agrees, is trail.
   Against a dark branch the comparison is with the open sky's level, so a branch that swayed
   aside does not count as a trail.
6. **Take out aeroplanes and satellites.** A star draws a short arc per frame. A long straight
   line that a single frame contributed is something else; along it, the second brightest value
   is used. `--keep-streaks` leaves them in.
7. **Take off the sky's glow.** The open sky's own brightness is mapped across the picture and
   `--black` of it removed (default 0.85), following its shape, so a bright horizon comes off as
   well as a dark zenith. This is what turns a grey, washed-out sky black.
8. **Repair hot pixels**: single sites that stand above their same-colour neighbours while the
   adjacent sites do not. `--darks FOLDER` uses dark frames instead of guessing.
9. **Develop once**: white balance, an edge-directed demosaic, then each trail is averaged along
   its own direction (`--smooth`), which removes grain and closes the gap between one exposure and
   the next; then the camera's colour matrix, exposure set from the trails, and a tone curve that
   rolls bright trails off to white without losing their colour.

## Colour

For Sony ARW files the daylight white balance and colour matrix are read from the camera's own
metadata via `exiftool` (`brew install exiftool`). Without it, colour falls back to LibRaw's
tables. The default white balance is the one the camera was set to (`--wb as-shot`); `--warmth`
shifts it cooler or warmer.

## Options worth knowing

- `--view trails|classic|clean` which picture `startrails.jpg` is. `classic` is the usual
  brightest-pixel stack, `clean` the average with no trails.
- `--exposure 0` brightness in stops. `--black 0.85` how much of the sky's glow comes off.
  `--contrast 1.3`, `--saturation 1.7`. `--trails 1` trail brightness on its own.
- `--foreground 1` how bright trees and ground are against the sky: `0` makes black cut-outs, above `1`
  lifts them towards the sky's level (never past it). They only show colour if some sky glow is left,
  so pair it with a lower `--black`.
- `--cleanup 3` how clearly a spot must stand out before it counts as trail; `0` turns it off.
- `--smooth 1` how far trails are averaged along themselves; `0` turns it off.
- `--long-edge 3840` the longer side of every picture written, in pixels; the shorter side follows
  from the photo's shape. It only ever makes them smaller.
- `--first N --last M` use only part of the sequence; `--percent 50` only the first half of it, for
  shorter trails. `--mean-frames A B` average only those
  frames (the trails still use all); by default this is chosen automatically.
- `--darks FOLDER` dark frames: lens cap on, same exposure time and ISO, ideally shot right after.
- `--no-shake`, `--keep-blurred`, `--no-level-sky`, `--keep-streaks` switch single steps off.

Not done yet: fading "comet" trails and a timelapse of the stack building up.

## Testing

```
uv run pytest                                             # end-to-end on synthetic sequences
STARTRAIL_SONY_SAMPLE=/path/to/file.ARW uv run pytest     # also check the Sony tile decoder against LibRaw
```

`startrail-synth DIR` writes a synthetic sequence (stars turning about a pole over a dark
foreground, with sensor noise and hot pixels) that `startrail` can process like real files.
`--bump FRAME DX DY`, `--creep DX DY` and `--shaken FRAME ...` move the camera; `--darks N` adds
dark frames.
