"""A small local page with sliders for the look (startrail FOLDER --ui).

Works from the stack a previous run saved, like --rerender. Every slider
re-renders a reduced preview in well under a second; clicking the picture
switches to a full-resolution window that can be dragged around, rendered
from just that part of the stack. The server only listens on this computer.
"""

from __future__ import annotations

import io
import json
import threading
import time
import urllib.parse
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from . import finish
from .finish import Look
from .pipeline import Config, load_stack, write_outputs

PHOTOS_AHEAD = 6  # original photos prepared beyond the one on screen
PHOTOS_KEPT = 64


def _jpeg(img16: np.ndarray, quality: int = 88) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray((img16 >> 8).astype(np.uint8)).save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def upright_to_sensor(rect, shape, flip: int):
    """A rectangle (x0, y0, x1, y1) of the upright picture, as a rectangle of the sensor mosaic."""
    H, W = shape
    x0, y0, x1, y1 = rect
    if flip == 3:
        return W - x1, H - y1, W - x0, H - y0
    if flip == 5:  # upright = rot90(sensor, 1): upright (row i, col j) is sensor (row j, col W-1-i)
        return W - y1, x0, W - y0, x1
    if flip == 6:  # upright = rot90(sensor, -1): upright (row i, col j) is sensor (row H-1-j, col i)
        return y0, H - x1, y1, H - x0
    return x0, y0, x1, y1


class Session:
    """The saved stack, prepared once, and the pictures made from it."""

    def __init__(self, out: Path, cfg: Config, folder: Path | None = None):
        self.out, self.cfg, self.folder = Path(out), cfg, folder
        self.stack = load_stack(out)
        self.lock = threading.Lock()  # one compiled parallel loop at a time
        self._hot = cfg.hot
        self.prep = finish.prepare(self.stack, hot=self._hot, streaks=cfg.streaks)
        self.flip = int(self.stack.colour.get("flip", 0))
        H, W = self.prep.shape
        self.full = (H, W) if self.flip in (5, 6) else (W, H)  # upright (width, height)
        self.cells = finish.preview_cells(self.prep.shape)
        self.rows = [r for r in self.stack.frames if r.get("stacked")]
        self.look = cfg.look
        self._photos: dict[int, bytes] = {}
        self._photo_lock = threading.Lock()
        self._pending: set[int] = set()
        self._pool = ThreadPoolExecutor(PHOTOS_AHEAD)
        self._tiles = ThreadPoolExecutor(8)
        self._decoder = None

    # -- looks ---------------------------------------------------------------

    def _look(self, p: dict) -> Look:
        base = self.cfg.look
        num = lambda k, lo, hi: float(np.clip(float(p.get(k, getattr(base, k))), lo, hi))  # noqa: E731
        return Look(
            view=p.get("view") if p.get("view") in finish.VIEWS else base.view,
            wb=p.get("wb") if p.get("wb") in ("as-shot", "daylight") else base.wb,
            warmth=num("warmth", -2, 2), exposure=num("exposure", -6, 6), trails=num("trails", 0, 8),
            cleanup=num("cleanup", 0, 20), black=num("black", 0, 1), foreground=num("foreground", 0, 4), contrast=num("contrast", 0.3, 3),
            saturation=num("saturation", 0, 4), smooth=base.smooth,
        )  # fmt: skip

    def _prepared(self, p: dict) -> finish.Prepared:
        hot = bool(p.get("hot", True))
        if hot != self._hot:
            self.prep, self._hot = finish.prepare(self.stack, hot=hot, streaks=self.cfg.streaks), hot
        return self.prep

    def image(self, p: dict) -> tuple[bytes, dict]:
        """The picture for these settings: the reduced preview, or a full-resolution window if `zoom` is given."""
        t0 = time.time()
        look = self._look(p)
        zoom = p.get("zoom")
        with self.lock:
            prep = self._prepared(p)
            self.look = look
            if not zoom:
                img = finish.render(prep, self.stack.colour, look, self.cells)
            else:
                img = self._window(prep, look, zoom)
        return _jpeg(img, 90 if zoom else 88), {"seconds": round(time.time() - t0, 3), "size": [int(img.shape[1]), int(img.shape[0])]}

    def _window(self, prep: finish.Prepared, look: Look, zoom: dict) -> np.ndarray:
        """Full-resolution rendering of a window of the upright picture, centred on (cx, cy)."""
        fw, fh = self.full
        w, h = int(np.clip(zoom.get("w", 1600), 64, fw)), int(np.clip(zoom.get("h", 1000), 64, fh))
        x0 = int(np.clip(round(float(zoom.get("cx", fw / 2)) - w / 2), 0, fw - w))
        y0 = int(np.clip(round(float(zoom.get("cy", fh / 2)) - h / 2), 0, fh - h))
        H, W = prep.shape
        sx0, sy0, sx1, sy1 = upright_to_sensor((x0, y0, x0 + w, y0 + h), (H, W), self.flip)
        # A margin so the demosaic and the edges of the window see their real neighbours; even, to keep the Bayer phase.
        m = 8 + int(np.ceil(finish.SMOOTH_REACH * max(look.smooth, 0.0)))
        ax0, ay0 = max(0, (sx0 - m) // 2 * 2), max(0, (sy0 - m) // 2 * 2)
        ax1, ay1 = min(W, (sx1 + m + 1) // 2 * 2), min(H, (sy1 + m + 1) // 2 * 2)
        cut = lambda a: np.ascontiguousarray(a[ay0:ay1, ax0:ax1])  # noqa: E731
        part = replace(prep, mu=cut(prep.mu), excess=cut(prep.excess), score=cut(prep.score), sky=cut(prep.sky),
                       is_sky=None if prep.is_sky is None else cut(prep.is_sky), origin=(ay0, ax0))
        colour = {**self.stack.colour, "flip": 0}
        img = finish.render(part, colour, look)[sy0 - ay0 : sy1 - ay0, sx0 - ax0 : sx1 - ax0]
        return finish.apply_flip(img, self.flip)

    def which(self, x: float, y: float) -> dict:
        """Which frame gave the brightest value at a point of the upright picture."""
        fw, fh = self.full
        x, y = int(np.clip(x, 0, fw - 1)), int(np.clip(y, 0, fh - 1))
        sx, sy, _, _ = upright_to_sensor((x, y, x + 1, y + 1), self.prep.shape, self.flip)
        H, W = self.prep.shape
        y0, y1, x0, x1 = max(0, sy - 3), min(H, sy + 4), max(0, sx - 3), min(W, sx + 4)
        top = self.stack.top[y0:y1, x0:x1]
        iy, ix = np.unravel_index(int(np.argmax(top)), top.shape)  # the brightest site near the click
        index = int(self.stack.which[y0 + iy, x0 + ix])
        files = {r["index"]: r["file"] for r in self.stack.frames}
        position = next((k for k, r in enumerate(self.rows) if r["index"] == index), None)
        return {"index": index, "file": files.get(index, "?"), "position": position}

    def save(self, p: dict) -> dict:
        with self.lock:
            cfg = replace(self.cfg, look=self._look(p), extras=bool(p.get("extras", False)), quiet=True)
            files = write_outputs(self.stack, self._prepared(p), self.out, cfg, save=False)
        return {"folder": str(self.out), "files": sorted(files)}

    # -- original photos -----------------------------------------------------

    def photos(self) -> list[dict]:
        keys = ("file", "dx", "dy", "blurred", "corrected", "in_mean", "taken_text")
        return [{k: r.get(k) for k in keys} for r in self.rows]

    def _decode(self, i: int) -> np.ndarray:
        from .ingest import Decoder

        if self.folder is None:
            raise RuntimeError("the folder of original photos is not known")
        with self._photo_lock:
            if self._decoder is None:
                first = Path(self.folder) / self.rows[0]["file"]
                if not first.exists():
                    raise RuntimeError(f"{first.name} is not in {self.folder}")
                self._decoder = Decoder(first, pool=self._tiles)
        dec = self._decoder
        buf = dec.new_buffer()
        dec.decode(Path(self.folder) / self.rows[i]["file"], buf, self._tiles)
        return buf

    def _develop_photo(self, i: int) -> bytes:
        frame = self._decode(i)
        with self.lock:
            img = finish.render_frame(frame, self.prep, self.stack.colour, replace(self.look, view="clean"), self.cells)
        return _jpeg(img, 85)

    def photo(self, i: int, key: str) -> bytes:
        """One original photo as a JPEG, developed like the stack. Nearby photos are prepared ahead."""
        if not 0 <= i < len(self.rows):
            raise RuntimeError("no such photo")
        with self._photo_lock:
            if self._photos.get("key") != key:  # the look changed: everything prepared so far is stale
                self._photos = {"key": key}
            cached = self._photos.get(i)
        if cached is None:
            cached = self._develop_photo(i)
            with self._photo_lock:
                self._photos[i] = cached
                while len(self._photos) > PHOTOS_KEPT:
                    self._photos.pop(next(k for k in self._photos if k != "key" and k != i))
        for j in range(i + 1, min(i + 1 + PHOTOS_AHEAD, len(self.rows))):
            with self._photo_lock:
                if j in self._photos or j in self._pending:
                    continue
                self._pending.add(j)
            self._pool.submit(self._ahead, j, key)
        return cached

    def _ahead(self, j: int, key: str):
        try:
            data = self._develop_photo(j)
            with self._photo_lock:
                if self._photos.get("key") == key:
                    self._photos[j] = data
        except Exception:
            pass
        finally:
            with self._photo_lock:
                self._pending.discard(j)


def serve(out: Path, cfg: Config, folder: Path | None = None, port: int = 0, open_browser: bool = True) -> int:
    session = Session(out, cfg, folder)
    info = session.stack.info
    start = {
        **asdict(cfg.look), "hot": cfg.hot, "extras": cfg.extras, "folder": str(out), "full": list(session.full),
        "photos": session.photos() if folder is not None else [],
        "summary": {k: info.get(k) for k in ("stacked", "in_mean", "exposure_s", "span_minutes", "shake")},
        "hot_pixels": session.prep.info.get("hot_pixels"),
    }  # fmt: skip
    page = _PAGE.replace("__START__", json.dumps(start)).encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_a):
            pass

        def _send(self, body: bytes, kind: str, code: int = 200, keep: bool = False, extra: dict | None = None):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=3600" if keep else "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urllib.parse.urlparse(self.path)
            q = urllib.parse.parse_qs(url.query)
            try:
                if url.path == "/":
                    self._send(page, "text/html; charset=utf-8")
                elif url.path == "/img":
                    body, meta = session.image(json.loads(q.get("q", ["{}"])[0]))
                    self._send(body, "image/jpeg", extra={"X-Info": json.dumps(meta)})
                elif url.path == "/which":
                    self._send(json.dumps(session.which(float(q["x"][0]), float(q["y"][0]))).encode(), "application/json")
                elif url.path.startswith("/photo/"):
                    self._send(session.photo(int(url.path.split("/")[2]), q.get("k", [""])[0]), "image/jpeg", keep=True)
                else:
                    self._send(b"not found", "text/plain", 404)
            except Exception as e:  # show the problem in the page rather than a broken picture
                self._send(str(e).encode(), "text/plain; charset=utf-8", 500)

        def do_POST(self):
            if self.path != "/save":
                return self._send(b"not found", "text/plain", 404)
            try:
                params = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                self._send(json.dumps(session.save(params)).encode(), "application/json")
            except Exception as e:
                self._send(json.dumps({"error": str(e)}).encode(), "application/json", 500)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"startrail UI for {out}\n  {url}\n  Ctrl-C here to quit")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
    return 0


_PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>startrail</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root { --bg:#0b0c10; --panel:#15171c; --line:#2a2d35; --text:#e6e7ea; --dim:#9498a3; --accent:#8fb8ff; --ink:#06101f; }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; background: var(--bg); color: var(--text);
    font: 14px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
  body { display: flex; }
  aside { width: 320px; flex: none; background: var(--panel); border-right: 1px solid var(--line);
    padding: 18px; overflow-y: auto; display: flex; flex-direction: column; gap: 16px; }
  h1 { font-size: 15px; margin: 0; letter-spacing: .02em; }
  .folder { color: var(--dim); font-size: 12px; word-break: break-all; margin-top: 4px; }
  .seg { display: flex; border: 1px solid var(--line); border-radius: 7px; overflow: hidden; }
  .seg button { flex: 1; background: none; border: 0; color: var(--dim); padding: 7px 0; font: inherit; cursor: pointer; }
  .seg button.on { background: var(--line); color: var(--text); }
  label.row { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 5px; }
  label.row output { color: var(--accent); font-variant-numeric: tabular-nums; }
  input[type=range] { width: 100%; accent-color: var(--accent); margin: 0; }
  .hint { color: var(--dim); font-size: 12px; margin-top: 4px; }
  .check { display: flex; gap: 8px; align-items: center; cursor: pointer; }
  .check input { accent-color: var(--accent); }
  select { width: 100%; background: var(--bg); color: var(--text); border: 1px solid var(--line);
    border-radius: 6px; padding: 6px; font: inherit; }
  .group { display: flex; flex-direction: column; gap: 14px; }
  .actions { margin-top: auto; display: flex; flex-direction: column; gap: 8px; }
  button.big { border: 1px solid var(--line); background: none; color: var(--text); padding: 9px;
    border-radius: 7px; font: inherit; cursor: pointer; }
  button.big.primary { background: var(--accent); border-color: var(--accent); color: var(--ink); font-weight: 600; }
  button.big:disabled { opacity: .5; cursor: default; }
  #status { color: var(--dim); font-size: 12px; min-height: 2.9em; }
  #status.err { color: #ff8a80; }
  main { flex: 1; min-width: 0; overflow: hidden; display: flex; position: relative; }
  #stage { position: relative; margin: auto; flex: none; line-height: 0; --split: 50%; overflow: hidden; touch-action: none; }
  #img { display: block; max-width: calc(100vw - 320px); max-height: 100vh; cursor: zoom-in; user-select: none; -webkit-user-drag: none; }
  main.zoom #stage { width: 100%; height: 100%; margin: 0; }
  main.zoom #img, main.zoom #before { width: 100%; height: 100%; max-width: none; max-height: none; cursor: grab; }
  main.zoom.drag #img { cursor: grabbing; }
  main.busy #img { opacity: .82; }
  #before { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none;
    clip-path: inset(0 calc(100% - var(--split)) 0 0); user-select: none; -webkit-user-drag: none; }
  #divider { position: absolute; top: 0; bottom: 0; left: var(--split); width: 2px; margin-left: -1px;
    background: var(--accent); cursor: ew-resize; touch-action: none; }
  #divider::before { content: ""; position: absolute; top: 0; bottom: 0; left: -14px; right: -14px; }
  #divider span { position: absolute; top: calc(50% - 17px); display: block; width: 34px; height: 34px; margin-left: -16px;
    border-radius: 50%; background: var(--accent); color: var(--ink); font: 600 15px/34px sans-serif; text-align: center; }
  .tag { position: absolute; top: 12px; padding: 3px 9px; border-radius: 5px; background: rgba(11,12,16,.72);
    color: var(--text); font-size: 12px; line-height: 1.5; pointer-events: none; }
  #tag_l { left: 12px; } #tag_r { right: 12px; }
  #zoomtag { position: absolute; left: 12px; bottom: 12px; top: auto; }
  [hidden] { display: none !important; }
  @media (max-width: 760px) { body { flex-direction: column; } aside { width: auto; border-right: 0; } main { min-height: 70vh; }
    #img { max-width: 100vw; } }
</style></head>
<body>
<aside>
  <div><h1>startrail</h1><div class="folder" id="folder"></div><div class="hint" id="summary"></div></div>
  <div class="seg" id="tab"><button data-v="originals">Originals</button><button data-v="stack" class="on">Star trails</button></div>

  <div id="originals" hidden>
    <label class="row" for="photo"><span>Original photo</span><output id="photo_o"></output></label>
    <input type="range" id="photo" min="0" max="0" step="1" value="0">
    <div class="hint" id="photo_hint"></div>
    <button class="big" id="play" style="margin-top:10px; width:100%">Play</button>
  </div>

  <div id="stack" class="group">
    <div>
      <div class="seg" id="view"><button data-v="trails" class="on">Clean</button><button data-v="classic">Classic</button><button data-v="clean">No trails</button></div>
      <div class="hint" id="view_hint"></div>
    </div>
    <div>
      <label class="row" for="exposure"><span>Exposure</span><output id="exposure_o"></output></label>
      <input type="range" id="exposure" min="-3" max="3" step="0.05">
    </div>
    <div>
      <label class="row" for="trails"><span>Trail brightness</span><output id="trails_o"></output></label>
      <input type="range" id="trails" min="0" max="3" step="0.05">
    </div>
    <div>
      <label class="row" for="cleanup"><span>Noise cleanup</span><output id="cleanup_o"></output></label>
      <input type="range" id="cleanup" min="0" max="8" step="0.25">
      <div class="hint">Higher is cleaner but drops the faintest trails. 0 is off.</div>
    </div>
    <div>
      <label class="row" for="black"><span>Sky darkness</span><output id="black_o"></output></label>
      <input type="range" id="black" min="0" max="1" step="0.01">
      <label class="row" for="foreground"><span>Foreground</span><output id="foreground_o"></output></label>
      <input type="range" id="foreground" min="0" max="4" step="0.05">
    </div>
    <div>
      <label class="row" for="contrast"><span>Contrast</span><output id="contrast_o"></output></label>
      <input type="range" id="contrast" min="0.6" max="1.8" step="0.01">
    </div>
    <div>
      <label class="row" for="saturation"><span>Colour</span><output id="saturation_o"></output></label>
      <input type="range" id="saturation" min="0" max="2.5" step="0.01">
    </div>
    <div>
      <label class="row" for="wb"><span>White balance</span></label>
      <select id="wb"><option value="as-shot">As shot</option><option value="daylight">Daylight</option></select>
      <label class="row" for="warmth" style="margin-top:10px"><span>Cooler / warmer</span><output id="warmth_o"></output></label>
      <input type="range" id="warmth" min="-1" max="1" step="0.01">
    </div>
    <label class="check"><input type="checkbox" id="hot"> Repair hot pixels<span class="hint" id="hot_n" style="margin:0"></span></label>
    <label class="check"><input type="checkbox" id="compare"> Compare with classic stack</label>
  </div>

  <div class="actions">
    <div id="status"></div>
    <div id="saving" class="group" style="gap:8px">
      <label class="check"><input type="checkbox" id="extras"> Also save classic and no-trails versions</label>
      <button class="big" id="reset">Reset</button>
      <button class="big primary" id="save">Save images</button>
    </div>
  </div>
</aside>
<main id="main"><div id="stage">
  <img id="img" alt="Star trail picture" draggable="false">
  <img id="before" alt="Classic stack, for comparison" hidden draggable="false">
  <div id="divider" hidden><span>&harr;</span></div>
  <div class="tag" id="tag_l" hidden>Classic</div><div class="tag" id="tag_r" hidden>Clean</div>
  <div class="tag" id="zoomtag" hidden>Full size. Drag to move, click to go back.</div>
</div></main>
<script>
const START = __START__;
const $ = id => document.getElementById(id);
const SLIDERS = ["exposure", "trails", "cleanup", "black", "foreground", "contrast", "saturation", "warmth"];
const HINTS = {
  trails: "The average of every photo, plus only what is really trail. Shift-click a streak to see which photo it came from.",
  classic: "The brightest value each pixel ever had: the usual way to stack trails. Noise piles up.",
  clean: "The average of every photo. No trails, very little noise.",
};
const state = {tab: "stack", view: "trails", zoom: null};
let running = false, pending = false, timer = null, urls = {};

function apply(s) {
  for (const id of SLIDERS) $(id).value = s[id];
  $("wb").value = s.wb; $("hot").checked = s.hot; $("extras").checked = s.extras;
  state.view = s.view; labels();
}
function labels() {
  const v = id => +$(id).value;
  $("exposure_o").textContent = (v("exposure") > 0 ? "+" : "") + v("exposure").toFixed(2) + " EV";
  $("trails_o").textContent = v("trails").toFixed(2) + "×";
  $("cleanup_o").textContent = v("cleanup") === 0 ? "off" : v("cleanup").toFixed(2);
  $("black_o").textContent = Math.round(v("black") * 100) + "%";
  $("foreground_o").textContent = v("foreground").toFixed(2);
  $("contrast_o").textContent = v("contrast").toFixed(2);
  $("saturation_o").textContent = v("saturation").toFixed(2);
  $("warmth_o").textContent = (v("warmth") > 0 ? "+" : "") + v("warmth").toFixed(2);
  for (const b of $("view").children) b.classList.toggle("on", b.dataset.v === state.view);
  $("view_hint").textContent = HINTS[state.view];
  const tr = state.view === "trails";
  $("trails").disabled = $("cleanup").disabled = !tr;
  $("compare").disabled = state.view === "classic";
}
function params(view) {
  const p = {view: view || state.view, wb: $("wb").value, hot: $("hot").checked, extras: $("extras").checked};
  for (const id of SLIDERS) p[id] = +$(id).value;
  return p;
}
function status(text, err) { $("status").textContent = text; $("status").className = err ? "err" : ""; }
function lookKey() { const p = params("clean"); delete p.extras; return JSON.stringify(p); }

function viewport() {  // size of the full-resolution window, in picture pixels
  const m = $("main"), d = Math.min(window.devicePixelRatio || 1, 2);
  return {w: Math.min(START.full[0], Math.round(m.clientWidth * d)), h: Math.min(START.full[1], Math.round(m.clientHeight * d)), d};
}
async function fetchImage(p) {
  const r = await fetch("/img?q=" + encodeURIComponent(JSON.stringify(p)));
  if (!r.ok) throw new Error(await r.text());
  return {url: URL.createObjectURL(await r.blob()), info: JSON.parse(r.headers.get("X-Info") || "{}")};
}
function show(id, url) {
  return new Promise(done => {
    const el = $(id), old = urls[id];
    el.onload = el.onerror = () => { if (old) URL.revokeObjectURL(old); done(); };
    urls[id] = url; el.src = url;
  });
}
const comparing = () => state.tab === "stack" && $("compare").checked && state.view !== "classic";
async function render() {
  if (state.tab !== "stack") return;
  if (running) { pending = true; return; }
  running = true; $("main").classList.add("busy");
  try {
    const zoom = state.zoom ? {cx: state.zoom.cx, cy: state.zoom.cy, ...(({w, h}) => ({w, h}))(viewport())} : null;
    const jobs = [fetchImage({...params(), zoom})];
    if (comparing()) jobs.push(fetchImage({...params("classic"), zoom}));
    const got = await Promise.all(jobs);
    await Promise.all([show("img", got[0].url), got[1] ? show("before", got[1].url) : null]);
    $("img").style.transform = $("before").style.transform = "";
    showCompare();
    const i = got[0].info;
    status(zoom ? "Full size, " + i.seconds + " s. Drag to move, click to go back."
                : START.full[0] + " × " + START.full[1] + " px, preview in " + i.seconds + " s. Click the picture to see it full size.");
  } catch (e) { status(String(e.message || e), true); }
  running = false; $("main").classList.remove("busy");
  if (pending) { pending = false; render(); }
}
function changed() { labels(); clearTimeout(timer); timer = setTimeout(render, 40); }
function showCompare() {
  const on = comparing() && !!$("before").getAttribute("src");
  $("tag_r").textContent = state.view === "clean" ? "No trails" : "Clean";
  for (const id of ["before", "divider", "tag_l", "tag_r"]) $(id).hidden = !on;
  $("zoomtag").hidden = !state.zoom;
}

// Split line between the classic stack and the current picture.
let splitting = false;
function moveSplit(e) {
  const r = $("stage").getBoundingClientRect();
  $("stage").style.setProperty("--split", Math.max(0, Math.min(100, 100 * (e.clientX - r.left) / r.width)) + "%");
}
$("divider").addEventListener("pointerdown", e => { splitting = true; $("divider").setPointerCapture(e.pointerId); e.preventDefault(); e.stopPropagation(); });
$("divider").addEventListener("pointermove", e => { if (splitting) moveSplit(e); });
for (const end of ["pointerup", "pointercancel", "lostpointercapture"]) $("divider").addEventListener(end, e => { splitting = false; e.stopPropagation(); });
$("divider").addEventListener("click", e => e.stopPropagation());

// Click for a full-size window, drag to move it, click again to go back. Shift-click asks which photo made a streak.
let drag = null;
function picturePoint(e) {  // where in the full picture the pointer is
  const r = $("img").getBoundingClientRect();
  const fx = (e.clientX - r.left) / r.width, fy = (e.clientY - r.top) / r.height;
  if (!state.zoom) return {x: fx * START.full[0], y: fy * START.full[1]};
  const v = viewport();
  const cx = Math.min(Math.max(state.zoom.cx, v.w / 2), START.full[0] - v.w / 2), cy = Math.min(Math.max(state.zoom.cy, v.h / 2), START.full[1] - v.h / 2);
  return {x: cx + (fx - 0.5) * v.w, y: cy + (fy - 0.5) * v.h};
}
$("stage").addEventListener("pointerdown", e => {
  if (state.tab !== "stack" || e.button !== 0) return;
  drag = {x: e.clientX, y: e.clientY, moved: false, shift: e.shiftKey, at: picturePoint(e)};
  $("stage").setPointerCapture(e.pointerId);
});
$("stage").addEventListener("pointermove", e => {
  if (!drag) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  if (Math.abs(dx) + Math.abs(dy) > 4) drag.moved = true;
  if (state.zoom && drag.moved) {
    $("main").classList.add("drag");
    $("img").style.transform = $("before").style.transform = "translate(" + dx + "px," + dy + "px)";
  }
});
$("stage").addEventListener("pointerup", async e => {
  if (!drag) return;
  const d = drag; drag = null; $("main").classList.remove("drag");
  if (d.shift && !d.moved) {
    try {
      const j = await (await fetch("/which?x=" + d.at.x + "&y=" + d.at.y)).json();
      status("Brightest there in " + j.file + (j.position != null ? " (photo " + (j.position + 1) + "). Open Originals to see it." : "."));
      if (j.position != null) $("photo").value = j.position;
    } catch (err) { status(String(err.message || err), true); }
    return;
  }
  if (state.zoom && d.moved) {
    const v = viewport(), k = v.w / $("main").clientWidth;
    state.zoom.cx = Math.min(Math.max(state.zoom.cx, v.w / 2), START.full[0] - v.w / 2) - (e.clientX - d.x) * k;
    state.zoom.cy = Math.min(Math.max(state.zoom.cy, v.h / 2), START.full[1] - v.h / 2) - (e.clientY - d.y) * k;
    render(); return;
  }
  if (d.moved) return;
  state.zoom = state.zoom ? null : {cx: d.at.x, cy: d.at.y};
  $("main").classList.toggle("zoom", !!state.zoom);
  if (state.zoom) $("stage").style.setProperty("--split", (100 * (e.clientX - $("main").getBoundingClientRect().left) / $("main").clientWidth) + "%");
  render();
});
$("stage").addEventListener("pointercancel", () => { drag = null; });
window.addEventListener("resize", () => { if (state.zoom) changed(); });

// Originals: the photos as the camera took them, developed like the stack, one at a time.
let playing = false, playTimer = null, busy = false, again = false;
function showPhoto() {
  const i = +$("photo").value, p = START.photos[i];
  if (!p) { status("No original photos to show for this folder.", true); return; }
  $("photo_o").textContent = (i + 1) + " of " + START.photos.length;
  const notes = [p.file];
  if (p.taken_text) notes.push(p.taken_text.slice(11));
  if (p.dx != null) notes.push("moved " + Math.hypot(p.dx, p.dy).toFixed(2) + " px" + (p.corrected ? ", corrected" : ""));
  if (p.blurred) notes.push(p.in_mean ? "blurred" : "blurred, left out of the average");
  $("photo_hint").textContent = notes.join(" · ");
  if (busy) { again = true; return; }
  busy = true;
  const im = new Image();
  const done = ok => {
    busy = false;
    if (state.tab !== "originals") return;
    if (ok) { $("img").src = im.src; status("One photo, developed like the stack."); }
    else status("Could not show " + p.file + ". Are the original photos on this computer?", true);
    if (again) { again = false; showPhoto(); } else step();
  };
  im.onload = () => done(true); im.onerror = () => done(false);
  im.src = "/photo/" + i + "?k=" + encodeURIComponent(lookKey());
}
function step() {
  if (!playing) return;
  clearTimeout(playTimer);
  playTimer = setTimeout(() => { $("photo").value = (+$("photo").value + 1) % START.photos.length; showPhoto(); }, 90);
}
function stop() { clearTimeout(playTimer); playing = false; $("play").textContent = "Play"; }
$("photo").addEventListener("input", () => { stop(); showPhoto(); });
$("play").addEventListener("click", () => { if (playing) return stop(); $("play").textContent = "Pause"; playing = true; step(); });

function setTab(v) {
  state.tab = v; stop();
  for (const o of $("tab").children) o.classList.toggle("on", o.dataset.v === v);
  $("originals").hidden = v !== "originals";
  $("stack").hidden = $("saving").hidden = v !== "stack";
  if (v === "originals") {
    state.zoom = null; $("main").classList.remove("zoom"); showCompare();
    for (const id of ["before", "divider", "tag_l", "tag_r", "zoomtag"]) $(id).hidden = true;
    $("photo").max = Math.max(0, START.photos.length - 1); showPhoto();
  } else changed();
}

for (const id of SLIDERS) $(id).addEventListener("input", changed);
for (const id of ["wb", "hot", "compare"]) $(id).addEventListener("change", changed);
for (const b of $("view").children) b.addEventListener("click", () => { state.view = b.dataset.v; changed(); });
for (const b of $("tab").children) b.addEventListener("click", () => setTab(b.dataset.v));
$("reset").addEventListener("click", () => { apply(START); changed(); });
$("save").addEventListener("click", async () => {
  $("save").disabled = true; status("Saving at full size…");
  try {
    const r = await fetch("/save", {method: "POST", body: JSON.stringify(params())});
    const j = await r.json(); if (j.error) throw new Error(j.error);
    status("Saved " + j.files.length + " files to " + j.folder);
  } catch (e) { status(String(e.message || e), true); }
  $("save").disabled = false;
});

$("folder").textContent = START.folder;
const s = START.summary, bits = [];
if (s.stacked) bits.push(s.stacked + " photos");
if (s.exposure_s) bits.push(s.exposure_s + " s each");
if (s.span_minutes) bits.push(s.span_minutes + " min");
if (s.shake && s.shake.largest_px != null) bits.push("camera moved up to " + s.shake.largest_px + " px" + (s.shake.corrected ? " (" + s.shake.corrected + " corrected)" : ""));
$("summary").textContent = bits.join(" · ");
if (START.hot_pixels != null) $("hot_n").textContent = "(" + START.hot_pixels + " found)";
if (!START.photos.length) $("tab").children[0].disabled = true;
apply(START);
// A link can open a particular state: #view=classic&compare=1&zoom=5000,3000
const open = new URLSearchParams(location.hash.slice(1));
if (open.get("view")) state.view = open.get("view");
if (open.get("compare")) $("compare").checked = true;
if (open.get("zoom")) { const [cx, cy] = open.get("zoom").split(",").map(Number); state.zoom = {cx, cy}; $("main").classList.add("zoom"); }
if (open.get("tab") === "originals" && START.photos.length) setTab("originals"); else changed();
</script>
</body></html>
"""
