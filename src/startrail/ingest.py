"""RAW decoding: whole frames, as fast as the file format allows.

Star trails need every pixel of every frame, so the unit of work here is a
full Bayer mosaic written into a caller-owned buffer. Sony tiled lossless ARW
files are decoded tile by tile (each tile is independent and the codec
releases the GIL, so this scales across threads); everything else goes
through LibRaw.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from . import sonytiles

RAW_EXTS = {".arw", ".dng", ".nef", ".cr2", ".cr3", ".rw2", ".orf", ".pef", ".srw", ".raw"}
SYNTH_EXT = ".npz"  # synthetic frames written by startrail.synth


@dataclass
class RawMeta:
    """What is needed to interpret a Bayer mosaic. Shared by every frame of a run."""

    shape: tuple[int, int]  # (H, W) of the working mosaic (the camera's default crop), both even
    crop: tuple[int, int]  # (x0, y0) of that crop inside the file's full raw image, both even
    cfa: np.ndarray  # (2, 2) int64: 0=R, 1=G, 2=B at each position of the 2x2 tile
    black: np.ndarray  # (2, 2) float32 black level at each position of the tile
    white: float  # saturation level
    wb_as_shot: np.ndarray | None  # (3,) multipliers, G = 1
    wb_daylight: np.ndarray | None
    cam_xyz: np.ndarray | None  # (3, 3) XYZ(D65) -> camera RGB
    cam_srgb: np.ndarray | None = None  # (3, 3) white-balanced camera RGB -> linear sRGB, from the camera itself
    flip: int = 0  # LibRaw orientation code (0, 3, 5, 6)


class UnsupportedRaw(RuntimeError):
    pass


def _norm_wb(wb) -> np.ndarray | None:
    if wb is None:
        return None
    wb = np.asarray(wb, dtype=np.float64)[:3]
    if not np.all(np.isfinite(wb)) or np.any(wb <= 0):
        return None
    return (wb / wb[1]).astype(np.float32)


def _even_crop(x0: int, y0: int, w: int, h: int, W: int, H: int) -> tuple[int, int, int, int]:
    """Clamp a crop to the image and to even coordinates, so the Bayer phase is kept."""
    if w <= 0 or h <= 0 or x0 < 0 or y0 < 0 or x0 + w > W or y0 + h > H:
        x0, y0, w, h = 0, 0, W, H
    x0, y0 = x0 + x0 % 2, y0 + y0 % 2
    w, h = min(w, W - x0), min(h, H - y0)
    return x0, y0, w - w % 2, h - h % 2


def load_raw(path: Path, out: np.ndarray | None = None) -> tuple[np.ndarray, RawMeta]:
    """Decode one file with LibRaw (or read a synthetic frame). Returns (mosaic, meta).

    The mosaic is the camera's default crop. With `out`, the pixels are written
    there instead of into a new array.
    """
    path = Path(path)
    if path.suffix.lower() == SYNTH_EXT:
        z = np.load(path)
        bayer = z["bayer"]
        meta = RawMeta(
            shape=bayer.shape, crop=(0, 0), cfa=z["cfa"].astype(np.int64), black=z["black"].astype(np.float32),
            white=float(z["white"]), wb_as_shot=_norm_wb(z["wb"]), wb_daylight=_norm_wb(z["wb"]), cam_xyz=None,
        )  # fmt: skip
        if out is not None:
            out[...] = bayer
            bayer = out
        return bayer, meta

    import rawpy

    with rawpy.imread(str(path)) as raw:
        if raw.raw_pattern is None or raw.raw_pattern.shape != (2, 2):
            raise UnsupportedRaw(f"{path.name}: not a 2x2 Bayer sensor")
        img = raw.raw_image
        if img.ndim != 2:
            raise UnsupportedRaw(f"{path.name}: raw data is not a single mosaic plane")
        s = raw.sizes
        if s.crop_width > 0 and s.crop_height > 0:
            rect = (s.left_margin + s.crop_left_margin, s.top_margin + s.crop_top_margin, s.crop_width, s.crop_height)
        else:
            rect = (s.left_margin, s.top_margin, s.width, s.height)
        x0, y0, w, h = _even_crop(*rect, img.shape[1], img.shape[0])
        # The colour of a site is a property of the full raw image, so look it up at the crop origin.
        colors = np.asarray(raw.raw_colors[y0 : y0 + 2, x0 : x0 + 2]).astype(np.int64)
        desc = raw.color_desc.decode()
        cfa = np.array([["RGB".index(desc[i]) for i in row] for row in colors], dtype=np.int64)
        black = np.asarray(raw.black_level_per_channel, dtype=np.float32)[colors]
        cam_xyz = np.asarray(raw.rgb_xyz_matrix, dtype=np.float64)[:3]
        if not np.any(cam_xyz):
            cam_xyz = None
        try:
            daylight = _norm_wb(raw.daylight_whitebalance)
        except Exception:
            daylight = None
        meta = RawMeta(
            shape=(h, w), crop=(x0, y0), cfa=cfa, black=black, white=float(raw.white_level),
            wb_as_shot=_norm_wb(raw.camera_whitebalance), wb_daylight=daylight, cam_xyz=cam_xyz, flip=int(s.flip),
        )  # fmt: skip
        view = img[y0 : y0 + h, x0 : x0 + w]
        if out is None:
            return np.ascontiguousarray(view), meta
        if out.shape != view.shape:
            raise UnsupportedRaw(f"{path.name}: image is {view.shape[1]}x{view.shape[0]}, expected {out.shape[1]}x{out.shape[0]}")
        out[...] = view
        return out, meta


def _decode_tile(buf, lay: sonytiles.TileLayout, tx: int, ty: int, out: np.ndarray, crop: tuple[int, int]):
    """Decode one tile and write the part of it that lies inside the crop into `out`."""
    import imagecodecs

    from .kernels import place_quads

    o, c = int(lay.offsets[ty, tx]), int(lay.counts[ty, tx])
    quads = imagecodecs.ljpeg_decode(buf[o : o + c])
    if quads.shape != (lay.tile_h // 2, lay.tile_w // 2, 4) or quads.dtype != np.uint16:
        raise ValueError(f"unexpected tile layout {quads.shape} {quads.dtype}")
    place_quads(quads, out, ty * lay.tile_h - crop[1], tx * lay.tile_w - crop[0])


def _tiles_in_crop(lay: sonytiles.TileLayout, crop: tuple[int, int], shape: tuple[int, int]) -> list[tuple[int, int]]:
    x0, y0 = crop
    h, w = shape
    return [
        (tx, ty)
        for ty in range(y0 // lay.tile_h, -(-(y0 + h) // lay.tile_h))
        for tx in range(x0 // lay.tile_w, -(-(x0 + w) // lay.tile_w))
    ]


class Decoder:
    """Decodes every file of a run into buffers of one fixed shape.

    Built from the first file, which is decoded with LibRaw to get the
    metadata. If that file is a Sony tiled lossless RAW, it is also decoded
    tile by tile and must match LibRaw bit for bit; then the tile decoder is
    used for every file with the same layout. Anything else uses LibRaw.
    """

    def __init__(self, first: Path, allow_tiles: bool = True, pool=None):
        self.first = Path(first)
        self.first_frame, self.meta = load_raw(self.first)
        self.signature = None
        self.kind = "synthetic" if self.first.suffix.lower() == SYNTH_EXT else "libraw"
        if allow_tiles and self.first.suffix.lower() == ".arw":
            try:
                with open(self.first, "rb") as f:
                    lay = sonytiles.read_layout(f)
                if lay is not None:
                    got = np.empty(self.meta.shape, np.uint16)
                    self._decode_tiles(self.first, got, pool, lay.signature)
                    if np.array_equal(got, self.first_frame):
                        self.signature, self.kind = lay.signature, "tiles"
            except Exception:
                self.signature = None

    def new_buffer(self) -> np.ndarray:
        return np.empty(self.meta.shape, np.uint16)

    def _decode_tiles(self, path, out, pool, signature) -> bool:
        with open(path, "rb") as f:
            lay = sonytiles.read_layout(f)
            if lay is None or lay.signature != signature:
                return False
            f.seek(0)
            buf = memoryview(f.read())
        tiles = _tiles_in_crop(lay, self.meta.crop, out.shape)
        if pool is None:
            for tx, ty in tiles:
                _decode_tile(buf, lay, tx, ty, out, self.meta.crop)
        else:
            list(pool.map(lambda t: _decode_tile(buf, lay, t[0], t[1], out, self.meta.crop), tiles))
        return True

    def decode(self, path, out: np.ndarray, pool=None) -> str:
        """Fill `out` with the mosaic of `path`. Returns which decoder did it.

        `pool` (a thread pool) spreads the tiles of this one file over threads;
        leave it out when many files are already being decoded in parallel.
        """
        path = Path(path)
        if self.signature is not None and path.suffix.lower() == ".arw":
            try:
                if self._decode_tiles(path, out, pool, self.signature):
                    return "tiles"
            except Exception:
                pass
        _, meta = load_raw(path, out)
        if meta.shape != self.meta.shape or not np.array_equal(meta.cfa, self.meta.cfa):
            raise UnsupportedRaw(f"{path.name}: sensor layout differs from the first frame")
        return self.kind if self.kind == "synthetic" else "libraw"


# EXIF tags read straight from the TIFF structure, so a whole folder costs milliseconds.
_EXIF_IFD = 0x8769
_EXPOSURE, _FNUMBER, _ISO, _DATETIME, _SUBSEC, _FOCAL = 0x829A, 0x829D, 0x8827, 0x9003, 0x9291, 0x920A


def _ifd_values(f, bo: str, offset: int, wanted: set[int]) -> dict:
    f.seek(offset)
    (n,) = struct.unpack(bo + "H", f.read(2))
    if n > 4096:
        raise ValueError("implausible IFD")
    raw = f.read(12 * n)
    out = {}
    for i in range(n):
        tag, typ, count = struct.unpack(bo + "HHI", raw[12 * i : 12 * i + 8])
        if tag not in wanted or count > 64:
            continue
        size = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 10: 8}.get(typ)
        if size is None:
            continue
        data = raw[12 * i + 8 : 12 * i + 12]
        if size * count > 4:
            f.seek(struct.unpack(bo + "I", data)[0])
            data = f.read(size * count)
        if typ == 2:
            out[tag] = data[:count].split(b"\0")[0].decode("ascii", "replace")
        elif typ in (5, 10):
            num, den = struct.unpack(bo + ("II" if typ == 5 else "ii"), data[:8])
            out[tag] = num / den if den else None
        else:
            out[tag] = struct.unpack(bo + {1: "B", 3: "H", 4: "I", 7: "B"}[typ], data[:size])[0]
    return out


def exif_info(path) -> dict:
    """Exposure time, ISO, aperture, focal length and capture time of a TIFF-based RAW. Empty if unreadable."""
    import datetime

    try:
        with open(path, "rb") as f:
            head = f.read(8)
            bo = {b"II": "<", b"MM": ">"}.get(head[:2])
            if bo is None or struct.unpack(bo + "H", head[2:4])[0] != 42:
                return {}
            ifd0 = _ifd_values(f, bo, struct.unpack(bo + "I", head[4:8])[0], {_EXIF_IFD})
            if _EXIF_IFD not in ifd0:
                return {}
            t = _ifd_values(f, bo, ifd0[_EXIF_IFD], {_EXPOSURE, _FNUMBER, _ISO, _DATETIME, _SUBSEC, _FOCAL})
        info = {"exposure_s": t.get(_EXPOSURE), "iso": t.get(_ISO), "f_number": t.get(_FNUMBER), "focal_mm": t.get(_FOCAL)}
        if _DATETIME in t:
            when = datetime.datetime.strptime(t[_DATETIME].strip(), "%Y:%m:%d %H:%M:%S")
            sub = str(t.get(_SUBSEC, "")).strip()
            info["taken"] = when.timestamp() + (float("0." + sub) if sub.isdigit() else 0.0)
            info["taken_text"] = when.strftime("%Y-%m-%d %H:%M:%S")
        return {k: v for k, v in info.items() if v is not None}
    except Exception:
        return {}


def sony_colour(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """The camera's own daylight white balance and colour matrix from a Sony ARW.

    Sony stores both in an encrypted metadata block that LibRaw does not expose,
    so this asks exiftool (if installed). For bodies newer than LibRaw's colour
    tables this is the only trustworthy source. Returns (wb, matrix) or None.
    """
    import json
    import shutil
    import subprocess

    exe = shutil.which("exiftool")
    if exe is None or Path(path).suffix.lower() != ".arw":
        return None
    try:
        out = subprocess.run(
            [exe, "-j", "-n", "-SR2SubIFD:WB_RGBLevelsDaylight", "-SR2SubIFD:ColorMatrix", str(path)],
            capture_output=True, text=True, timeout=30, check=True,
        ).stdout  # fmt: skip
        tags = json.loads(out)[0]
        wb = np.array([float(v) for v in str(tags["WB_RGBLevelsDaylight"]).split()])
        m = np.array([float(v) for v in str(tags["ColorMatrix"]).split()]).reshape(3, 3)
    except Exception:
        return None
    if wb.shape != (3,) or np.any(wb <= 0) or not np.allclose(m.sum(axis=1), m.sum(axis=1)[0], rtol=0.02):
        return None
    return (wb / wb[1]).astype(np.float32), (m / m.sum(axis=1, keepdims=True)).astype(np.float32)


def with_camera_colour(meta: RawMeta, path: Path) -> RawMeta:
    """Meta with the camera's own daylight white balance and matrix filled in, when they can be read."""
    cam = sony_colour(path)
    if cam is None:
        return meta
    return replace(meta, wb_daylight=cam[0], cam_srgb=cam[1])
