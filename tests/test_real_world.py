"""Things real nights do: the sky changes brightness, a light comes on, an aeroplane crosses, trails have gaps."""
import numpy as np
import pytest

from startrail import finish, kernels, synth
from startrail.pipeline import Config, run

FRAMES = 40
LIT, PLANE = 17, 25


@pytest.fixture(scope="module")
def night(tmp_path_factory):
    d = tmp_path_factory.mktemp("night")
    truth = synth.generate(d, frames=FRAMES, sensor=(800, 1200), seed=1)
    ground = truth["ground"] > 0.5
    for i, p in enumerate(sorted(d.glob("synth_*.npz"))):
        z = dict(np.load(p))
        b = z["bayer"].astype(np.float64) - synth.BLACK
        b[~ground] *= 1.25 - 0.5 * i / (FRAMES - 1)  # the sky dims by a third over the night
        if i == LIT:  # a car goes by: the ground lights up
            b[ground] += 400.0
        if i == PLANE:  # an aeroplane crosses the sky in a straight line
            xs = np.arange(100, 900)
            ys = (60 + 0.3 * (xs - 100)).astype(int)
            for dy in range(-1, 2):
                b[ys + dy, xs] += 3000.0
        z["bayer"] = np.clip(np.round(b + synth.BLACK), 0, synth.WHITE).astype(np.uint16)
        np.savez(p, **z)
    return d, truth, run(d, Config(quiet=True))


def test_sky_is_levelled_and_lit_frames_set_aside(night):
    _, _, stack = night
    sky = [r["sky"] for r in stack.frames]
    assert sky[0] > 1.15 and sky[-1] < 0.85 and stack.info["sky"]["lit_frames"] == 1
    assert [r["index"] for r in stack.frames if r.get("lit")] == [LIT]
    assert not stack.frames[LIT]["in_mean"] and stack.n_mean == FRAMES - 1


def test_bright_early_frames_do_not_own_the_brightest_value(night):
    d, truth, stack = night
    # Unlevelled, the brightest value of empty sky nearly always comes from the first, brightest frames.
    empty = (truth["ground"] < 0.01) & ((truth["max"] - truth["mean"]).max(axis=2) < 1.0)
    plain = run(d, Config(quiet=True, level_sky=False))
    assert plain.which[empty].mean() < 0.12 * FRAMES
    assert stack.which[empty].mean() > 0.22 * FRAMES  # brighter frames are also noisier, so not quite the middle


def test_aeroplane_is_taken_out(night):
    _, _, stack = night
    stack.info.pop("streaks", None)
    with_plane = finish.prepare(stack, streaks=False)
    without = finish.prepare(stack)
    assert without.info["streaks"] == 1
    xs = np.arange(200, 800)
    ys = (60 + 0.3 * (xs - 100)).astype(int)
    assert np.median(with_plane.excess[ys, xs]) > 1000
    assert np.median(without.excess[ys, xs]) < 100


def test_smoothing_along_a_trail_fills_gaps_and_spares_what_is_not_sky():
    img = np.zeros((64, 256, 3), np.float32)
    img[32, :, :] = 100.0
    img[32, ::10, :] = 0.0  # a gap every ten pixels
    is_sky = np.full((64, 256), 255, np.uint8)
    is_sky[:, 128:136] = 0  # a branch
    img[:, 128:136] = 7.0
    flow = np.zeros((1, 4, 2), np.float32)
    flow[..., 0] = 1.0  # trails run along x
    out = np.empty_like(img)
    kernels.smooth_along(img, is_sky, flow, 6, np.array([128.0, 1e6]), 8.0, 0, 0, out)
    row = out[32, 20:110, 0]
    assert row.min() > 80 and abs(row.mean() - 90) < 3  # gaps closed, light conserved
    assert np.all(out[:, 128:136] == 7.0)  # the branch is untouched
    assert out[32, 120, 0] > 80 and out[30, 60, 0] == 0  # no branch bled into the trail, nothing spread sideways


def test_sky_glow_is_taken_off_following_its_shape(night):
    _, truth, stack = night
    prep = finish.prepare(stack)
    empty = (truth["ground"] < 0.01) & ((truth["max"] - truth["mean"]).max(axis=2) < 1.0)
    full = finish.camera_rgb(prep, finish.Look(view="clean", black=0.0), wb=synth.WB)[..., 1]
    dark = finish.camera_rgb(prep, finish.Look(view="clean", black=0.9), wb=synth.WB)[..., 1]
    rows = np.arange(800)[:, None]
    top, bottom = empty & (rows < 120), empty & (rows > 260) & (rows < 380)  # clear of the tree line
    assert full[bottom].mean() > 1.25 * full[top].mean()  # the synthetic sky brightens towards the horizon
    for part in (top, bottom):  # about a tenth is left, top and bottom alike
        assert 0.04 * full[part].mean() < dark[part].mean() < 0.16 * full[part].mean()
