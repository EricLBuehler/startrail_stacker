"""The fast Sony tile decoder must refuse anything it does not fully understand, and match LibRaw when it accepts.

The bit-exact comparison needs a real camera file. Point STARTRAIL_SONY_SAMPLE
at a Sony "Lossless Compressed" ARW to run it.
"""
import io
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import tifffile

from startrail import ingest, kernels, sonytiles


def _tiff(**kw) -> io.BytesIO:
    buf = io.BytesIO()
    tifffile.imwrite(buf, np.zeros((1024, 1024), np.uint16), tile=(512, 512), **kw)
    return buf


def test_rejects_files_that_are_not_sony_tiled_raws():
    assert sonytiles.read_layout(io.BytesIO(b"")) is None
    assert sonytiles.read_layout(io.BytesIO(b"not a tiff at all, just some bytes")) is None
    assert sonytiles.read_layout(io.BytesIO(b"II*\0" + b"\xff" * 64)) is None  # points nowhere
    assert sonytiles.read_layout(_tiff()) is None  # no camera maker
    assert sonytiles.read_layout(_tiff(extratags=[(0x010F, "s", 0, "Canon", True)])) is None
    assert sonytiles.read_layout(_tiff(extratags=[(0x010F, "s", 0, "SONY", True)])) is None  # no raw sub-image


def test_tiles_land_in_the_right_place_when_cropped():
    # A tile is delivered as 2x2 cells; placing it must respect a crop that cuts through it.
    quads = np.arange(4 * 4 * 4, dtype=np.uint16).reshape(4, 4, 4)
    whole = np.zeros((8, 8), np.uint16)
    kernels.place_quads(quads, whole, 0, 0)
    assert whole[0, 0] == quads[0, 0, 0] and whole[0, 1] == quads[0, 0, 1]
    assert whole[1, 0] == quads[0, 0, 2] and whole[1, 1] == quads[0, 0, 3]
    assert whole[6, 6] == quads[3, 3, 0]
    cut = np.full((4, 6), 9999, np.uint16)
    kernels.place_quads(quads, cut, -2, -4)  # the tile starts above and left of the crop
    assert np.array_equal(cut[:, :4], whole[2:6, 4:8])
    assert np.all(cut[:, 4:] == 9999)  # nothing written where the tile does not reach


def test_exif_reader_is_quiet_on_junk(tmp_path):
    p = tmp_path / "x.arw"
    p.write_bytes(b"II*\0garbage")
    assert ingest.exif_info(p) == {}
    assert ingest.exif_info(tmp_path / "missing.arw") == {}


@pytest.mark.skipif("STARTRAIL_SONY_SAMPLE" not in os.environ, reason="needs a real Sony ARW")
def test_tiles_match_libraw_exactly():
    path = Path(os.environ["STARTRAIL_SONY_SAMPLE"])
    with ThreadPoolExecutor(8) as pool:
        dec = ingest.Decoder(path, pool=pool)
        assert dec.kind == "tiles", "file was not accepted by the tile decoder"
        slow, meta = ingest.load_raw(path)
        assert meta.shape == dec.meta.shape and meta.shape[0] % 2 == 0 and meta.shape[1] % 2 == 0
        for use_pool in (pool, None):
            fast = dec.new_buffer()
            fast[:] = 12345
            assert dec.decode(path, fast, use_pool) == "tiles"
            assert np.array_equal(fast, slow)
    info = ingest.exif_info(path)
    assert info["exposure_s"] > 0 and info["iso"] > 0 and "taken" in info
