# startrail

Stacks a sequence of RAW photos from a camera on a tripod into one star trail picture.

```
uv run startrail /path/to/folder/of/raws
```

Results go to `startrail_out/` inside that folder (or `-o DIR`):

| File | What it is |
| --- | --- |
| `startrails.jpg` / `.tif` | The picture: clean background, full-strength trails. 16-bit sRGB TIFF for editing. |
| `report.json` | Per-frame camera movement, sharpness, and what was done with each frame. |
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
`--cleanup`, `--black`, `--contrast`, `--saturation`, `--wb`, `--warmth`, `--no-hot-pixels`,
`--extras`, `--linear`. Stacking options need a full run.

## How it works

1. **Decode** every RAW to its undemosaiced Bayer mosaic, many frames at once. Sony tiled lossless
   ARW files are decoded tile by tile with a lossless-JPEG codec, which runs on every core; this is
   checked bit-for-bit against LibRaw on the first file of every run, and anything else falls back
   to LibRaw. `--no-fast-decode` forces LibRaw.
2. **Watch the foreground for camera movement.** The stars are supposed to move, so they cannot
   tell whether the tripod did. A few frames spread over the night show which patches of the scene
   stand still; every frame is then measured against those. Frames that moved more than
   `--shake-tolerance` pixels are demosaiced, shifted (and rotated, if needed) back into place, and
   returned to raw. Frames blurred by vibration during the exposure are found by comparing each
   frame's foreground detail with its neighbours'; they stay in the trails (dropping one leaves a
   gap in every arc) but are kept out of the average.
3. **Stack in one pass**, on raw data. Because the camera is fixed, every pixel is the same colour
   in every frame, so nothing needs demosaicing yet. Each frame is folded into a running sum, the
   brightest value per pixel, the second brightest, and which frame gave the brightest. Memory use
   does not grow with the number of frames.
4. **Separate trails from noise.** The brightest value per pixel has the trails, but it also has
   the worst noise every pixel ever saw: that is why a classic stack is grainy and its sky lifted.
   The average is nearly noise-free but has no trails. How far the brightest value sits above the
   average in plain sky is set by noise alone, and measuring that across the picture gives the
   noise model. The picture is then the average, plus the part of the brightest value that noise
   cannot explain, wherever a small neighbourhood agrees that a trail is there.
5. **Repair hot pixels**: single sites that stand above their same-colour neighbours while the
   adjacent sites do not (anything the lens imaged spills onto its neighbours). `--darks FOLDER`
   uses dark frames instead of guessing: they are averaged, subtracted, and their hot pixels used.
6. **Develop once**: white balance, an edge-directed demosaic that follows trails along their
   length, the camera's colour matrix, exposure and a tone curve that rolls bright trails off to
   white without losing their colour.

## Colour

For Sony ARW files the daylight white balance and colour matrix are read from the camera's own
metadata via `exiftool` (`brew install exiftool`). Without it, colour falls back to LibRaw's
tables. The default white balance is the one the camera was set to (`--wb as-shot`); `--warmth`
shifts it cooler or warmer.

## Options worth knowing

- `--view trails|classic|clean` which picture `startrails.jpg` is. `classic` is the usual
  brightest-pixel stack, `clean` the average with no trails.
- `--cleanup 3` how clearly a pixel must stand out before it counts as trail. Lower keeps slightly
  fainter trails and a little more grain; `0` turns the cleanup off.
- `--trails 1` trail brightness. `--exposure 0` overall brightness in stops. `--black 0.25` how
  much of the sky's own glow to take off.
- `--first N --last M` use only part of the sequence, e.g. to cut the frames where a torch was on.
- `--darks FOLDER` dark frames: lens cap on, same exposure time and ISO, ideally shot right after.
- `--no-shake` skip the movement measurement; `--keep-blurred` keep shaken frames in the average.

Not done yet: removing aeroplane and satellite streaks (the stack already records which frame
made each pixel's brightest value and what the second brightest was, which is what that needs),
filling gaps between exposures, and fading "comet" trails.

## Testing

```
uv run pytest                                             # end-to-end on synthetic sequences
STARTRAIL_SONY_SAMPLE=/path/to/file.ARW uv run pytest     # also check the Sony tile decoder against LibRaw
```

`startrail-synth DIR` writes a synthetic sequence (stars turning about a pole over a dark
foreground, with sensor noise and hot pixels) that `startrail` can process like real files.
`--bump FRAME DX DY`, `--creep DX DY` and `--shaken FRAME ...` move the camera; `--darks N` adds
dark frames.
