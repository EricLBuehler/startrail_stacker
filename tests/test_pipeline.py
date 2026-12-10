"""End-to-end checks on synthetic sequences with known ground truth."""
import json
from dataclasses import replace

import numpy as np
import pytest

from startrail import cli, finish, synth
from startrail.pipeline import STACK_FILE, Config, load_stack, run, write_outputs

SENSOR = (800, 1200)
FRAMES = 48


def camera_view(prep, view):
    """The picture as camera RGB above black, comparable with the truth divided by the white balance."""
    return finish.camera_rgb(prep, finish.Look(view=view, black=0.0, smooth=0.0), wb=synth.WB) / synth.WB


def regions(truth):
    mean, top = truth["mean"] / synth.WB, truth["max"] / synth.WB
    sky = truth["ground"] < 0.01
    lift = (top - mean).max(axis=2)
    return mean, top, sky & (lift < 1.0), sky & (lift > 150), truth["ground"] > 0.99


@pytest.fixture(scope="module")
def steady(tmp_path_factory):
    d = tmp_path_factory.mktemp("steady")
    truth = synth.generate(d, frames=FRAMES, sensor=SENSOR, seed=1, darks=6)
    stack = run(d, Config(quiet=True))
    return d, truth, stack


@pytest.fixture(scope="module")
def bumped(tmp_path_factory):
    d = tmp_path_factory.mktemp("bumped")
    # Larger than the other scenes: movement is measured on 512 px patches of foreground, and a real frame has
    # room for many of them.
    truth = synth.generate(d, frames=FRAMES, sensor=(1200, 1800), seed=2, bump=(20, 3.4, -1.7), creep=(0.01, 0.0), shaken=(33,))
    stack = run(d, Config(quiet=True))
    return d, truth, stack


def test_background_is_clean_and_trails_are_kept(steady):
    _, truth, stack = steady
    assert stack.n_frames == FRAMES and stack.n_mean == FRAMES
    prep = finish.prepare(stack)
    mean, top, empty, on_trail, _ = regions(truth)
    ours, classic, clean = (camera_view(prep, v) for v in ("trails", "classic", "clean"))

    # Classic stacking lifts the whole sky by the noise it collects, and stays noisy. Ours does neither.
    assert (classic - mean)[empty].mean() > 10
    assert abs((ours - mean)[empty].mean()) < 0.5
    assert (ours - mean)[empty].std() < 0.4 * (classic - mean)[empty].std()
    assert (ours - mean)[empty].std() < 1.5 * (clean - mean)[empty].std()

    # The trails themselves come through at full strength.
    kept = (ours - mean)[on_trail].mean() / (top - mean)[on_trail].mean()
    assert 0.9 < kept < 1.08
    # And the picture without trails really has none.
    assert (clean - mean)[on_trail].mean() < 0.1 * (top - mean)[on_trail].mean()


def test_trail_strength_and_cleanup_controls(steady):
    _, truth, stack = steady
    prep = finish.prepare(stack)
    mean, top, empty, on_trail, _ = regions(truth)
    look = finish.Look(black=0.0, smooth=0.0)
    one = finish.camera_rgb(prep, look, wb=synth.WB)
    double = finish.camera_rgb(prep, replace(look, trails=2.0), wb=synth.WB)
    off = finish.camera_rgb(prep, replace(look, cleanup=0.0), wb=synth.WB)
    classic = finish.camera_rgb(prep, replace(look, view="classic"), wb=synth.WB)
    lift = lambda img: (img / synth.WB - mean)[on_trail].mean()  # noqa: E731
    assert 1.8 < lift(double) / lift(one) < 2.2
    # With cleanup off every pixel takes what is left of its brightest value once the expected noise is removed:
    # as noisy as the classic stack, but without its lift.
    noise = lambda img: (img / synth.WB - mean)[empty].std()  # noqa: E731
    assert noise(off) > 2 * noise(one)
    assert abs((off / synth.WB - mean)[empty].mean()) < 0.3 * (classic / synth.WB - mean)[empty].mean()


def test_hot_pixels_are_repaired(steady):
    _, truth, stack = steady
    mean, _, empty, _, _ = regions(truth)
    ys, xs = truth["hot_yx"][:, 0], truth["hot_yx"][:, 1]
    inside = (ys > 4) & (ys < SENSOR[0] - 4) & (xs > 4) & (xs < SENSOR[1] - 4) & empty[ys, xs]
    ys, xs = ys[inside], xs[inside]
    assert len(ys) > 20
    site = synth.CFA[ys % 2, xs % 2]

    def error(hot):
        prep = finish.prepare(stack, hot=hot, use_dark=False)
        out = camera_view(prep, "trails")
        return np.abs(out[ys, xs, site] - mean[ys, xs, site]), prep

    raw, _ = error(False)
    fixed, prep = error(True)
    assert np.median(raw) > 20
    assert np.mean(fixed < 6) > 0.9
    assert prep.info["hot_pixels"] >= 0.9 * len(truth["hot_yx"]) * 0.8


def test_dark_frames_are_averaged_and_used(steady):
    d, truth, _ = steady
    stack = run(d, Config(quiet=True, darks=d / "darks", shake=False))
    assert stack.dark is not None and stack.dark.shape == SENSOR
    ys, xs = truth["hot_yx"][:, 0], truth["hot_yx"][:, 1]
    assert np.median(stack.dark[ys, xs] / truth["hot_dn"]) == pytest.approx(1.0, abs=0.15)
    assert abs(float(np.median(stack.dark))) < 1.0
    prep = finish.prepare(stack)
    assert prep.info["dark_subtracted"] and prep.info["hot_pixels"] >= 0.8 * len(ys)


def test_camera_movement_is_measured_and_corrected(bumped):
    d, truth, stack = bumped
    rows = [r for r in stack.frames if r["stacked"]]
    got = np.array([[r["dx"], r["dy"]] for r in rows])
    want = truth["shifts"] - truth["shifts"][0]
    assert all(r["measured"] for r in rows)
    assert np.abs(got - want).max() < 0.15
    corrected = np.array([bool(r.get("corrected")) for r in rows])
    moved = np.hypot(want[:, 0], want[:, 1])
    assert corrected[moved > 0.4].all() and not corrected[moved < 0.1].any()

    # The frame that shook during its exposure is found and kept out of the average, and only that one.
    assert [r["index"] for r in rows if r.get("blurred")] == [33]
    assert stack.n_mean == FRAMES - 1

    # With the correction the foreground stays sharp; without it the two camera positions blur together.
    mean, _, _, _, ground = regions(truth)
    edge = np.zeros_like(ground)
    edge[:, 1:] = np.abs(np.diff(truth["ground"], axis=1)) > 0.2  # the outlines of the trees against the sky
    edge = np.maximum.reduce([np.roll(edge, k, axis=1) for k in range(-3, 4)])
    loose = run(d, Config(quiet=True, shake=False))
    err = lambda s: np.abs(camera_view(finish.prepare(s), "clean") - mean)[edge].mean()  # noqa: E731
    assert err(stack) < 0.5 * err(loose)


def test_no_foreground_means_no_measurement(tmp_path):
    truth = synth.generate(tmp_path, frames=16, sensor=(600, 1100), seed=3)
    # Blank out the ground: only sky and stars remain, and nothing in the picture stands still.
    for p in sorted(tmp_path.glob("synth_*.npz")):
        z = dict(np.load(p))
        z["bayer"][int(0.45 * 600) :] = 512
        np.savez(p, **z)
    stack = run(tmp_path, Config(quiet=True))
    assert "note" in stack.info["shake"]
    assert not any(r.get("corrected") for r in stack.frames)
    assert truth["shifts"].shape == (16, 2)


def test_outputs_rerender_and_frame_range(steady, tmp_path):
    d, _, _ = steady
    out = tmp_path / "out"
    assert cli.main([str(d), "-o", str(out), "-q", "--extras", "--linear", "--first", "5", "--last", "40"]) == 0
    for name in ("startrails.jpg", "startrails.tif", "startrails_classic.jpg", "startrails_no_trails.jpg",
                 "startrails_linear.tif", "report.json", STACK_FILE):  # fmt: skip
        assert (out / name).stat().st_size > 0, name
    report = json.loads((out / "report.json").read_text())
    assert report["summary"]["stacked"] == 36 and len(report["frames"]) == 36
    assert report["frames"][0]["file"] == "synth_0004.npz"

    import tifffile

    before = tifffile.imread(out / "startrails.tif")
    assert before.shape == (*SENSOR, 3) and before.dtype == np.uint16
    stamp = (out / STACK_FILE).stat().st_mtime_ns
    assert cli.main([str(d), "-o", str(out), "-q", "--rerender", "--exposure", "1"]) == 0
    after = tifffile.imread(out / "startrails.tif")
    assert after.mean() > 1.2 * before.mean()
    assert (out / STACK_FILE).stat().st_mtime_ns == stamp  # a re-render leaves the stack alone

    # The saved stack gives back exactly what was stacked.
    saved = load_stack(out)
    assert saved.n_frames == 36 and saved.total.dtype == np.uint32 and saved.which.max() <= 35
    linear = tifffile.imread(out / "startrails_linear.tif")
    assert linear.dtype == np.float32 and 0 < linear.mean() < 0.2


def test_percent_uses_the_first_part_of_the_sequence(steady):
    d, _, _ = steady
    assert run(d, Config(quiet=True, percent=50)).n_frames == FRAMES // 2
    part = run(d, Config(quiet=True, first=9, percent=25))
    assert part.n_frames == 10 and part.frames[0]["file"] == "synth_0008.npz"


def test_long_edge_sets_the_size_of_every_picture(steady, tmp_path):
    import tifffile
    from PIL import Image

    d, _, _ = steady
    out = tmp_path / "out"
    assert cli.main([str(d), "-o", str(out), "-q", "--extras", "--linear", "--long-edge", "600"]) == 0
    for name in ("startrails.jpg", "startrails_classic.jpg", "startrails_no_trails.jpg"):
        assert Image.open(out / name).size == (600, 400), name
    assert tifffile.imread(out / "startrails.tif").shape == (400, 600, 3)
    assert tifffile.imread(out / "startrails_linear.tif").shape == (400, 600, 3)
    # Larger than the photo: it is left at full size. And the saved stack is unaffected either way.
    assert cli.main([str(d), "-o", str(out), "-q", "--rerender", "--long-edge", "5000"]) == 0
    assert Image.open(out / "startrails.jpg").size == (SENSOR[1], SENSOR[0])


def test_missing_stack_and_empty_folder_are_reported(tmp_path, capsys):
    assert cli.main([str(tmp_path), "--rerender"]) == 1
    assert "no saved stack" in capsys.readouterr().err
    assert cli.main([str(tmp_path)]) == 1
    assert "no RAW files" in capsys.readouterr().err


@pytest.mark.parametrize("flip", [0, 3, 5, 6])
def test_full_size_window_matches_the_full_picture(steady, tmp_path, flip):
    from startrail.ui import Session

    _, _, stack = steady
    stack = replace(stack, colour={**stack.colour, "flip": flip})
    prep = finish.prepare(stack)
    write_outputs(stack, prep, tmp_path, Config(quiet=True))
    session = Session(tmp_path, Config(quiet=True))
    full = finish.render(session.prep, stack.colour, finish.Look())
    assert full.shape[:2] == (session.full[1], session.full[0])
    for cx, cy, w, h in ((300, 250, 200, 160), (0, 0, 180, 140), (session.full[0], session.full[1], 220, 100)):
        got = session._window(session.prep, finish.Look(), {"cx": cx, "cy": cy, "w": w, "h": h})
        x0 = int(np.clip(round(cx - w / 2), 0, session.full[0] - w))
        y0 = int(np.clip(round(cy - h / 2), 0, session.full[1] - h))
        assert np.array_equal(got, full[y0 : y0 + h, x0 : x0 + w])


def test_ui_session_pictures_and_lookup(steady, tmp_path):
    from startrail.ui import Session

    d, truth, stack = steady
    write_outputs(stack, finish.prepare(stack), tmp_path, Config(quiet=True))
    session = Session(tmp_path, Config(quiet=True), d)
    body, meta = session.image({"view": "trails", "exposure": 0.5})
    assert body[:2] == b"\xff\xd8" and meta["size"] == [SENSOR[1] // (2 * session.cells), SENSOR[0] // (2 * session.cells)]
    body, meta = session.image({"view": "classic", "zoom": {"cx": 600, "cy": 300, "w": 320, "h": 200}})
    assert body[:2] == b"\xff\xd8" and meta["size"] == [320, 200]
    assert session.photo(3, "k")[:2] == b"\xff\xd8"
    assert len(session.photos()) == FRAMES

    # Asking about a point on a trail names the frame in which the star was there.
    _, top, _, on_trail, _ = regions(truth)
    ys, xs = np.nonzero(on_trail)
    k = len(ys) // 2
    hit = session.which(float(xs[k]), float(ys[k]))
    assert 0 <= hit["index"] < FRAMES and hit["file"].startswith("synth_")
    saved = session.save({"view": "trails", "extras": True})
    assert "startrails_classic.jpg" in saved["files"]
