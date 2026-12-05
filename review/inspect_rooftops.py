"""Capture a 2x3 close-up structural inspection sheet of EVERY building rooftop, core, rear wall, and overpass soffit."""
import functools
import http.server
import threading
from pathlib import Path
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

SCENE_DIR = Path(__file__).resolve().parent.parent
DIST_DIR = SCENE_DIR / "web" / "dist"
OUT_DIR = SCENE_DIR / "review" / "browser_qa"


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "application/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".glb": "model/gltf-binary",
        ".ktx2": "image/ktx2",
        ".wasm": "application/wasm",
        ".json": "application/json; charset=utf-8",
    }

    def log_message(self, *args):
        return


class Server(http.server.ThreadingHTTPServer):
    request_queue_size = 128
    allow_reuse_address = True


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    httpd = Server(("127.0.0.1", 0), functools.partial(QuietHandler, directory=str(DIST_DIR)))
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    # Exact Three.js camera poses inspecting every rooftop & upper structure (Blender y -> Three.js -z)
    poses = [
        ("NorthTowerL Roof & Core",    (-4.5, 29.5, -14.0, -18.5, 27.5, -33.5)),
        ("NorthTowerR Roof & Core",    (3.5,  33.5, -20.0,  16.5, 31.5, -39.0)),
        ("FarBackdrop Roof & Core",    (-1.5, 21.5, -36.0,  -2.5, 18.5, -58.5)),
        ("WestOffice Roof & HVAC",     (-2.0, 25.0,  14.0, -16.5, 20.5,   4.0)),
        ("EastCollapse Roof & Talus",  (3.5,  20.5,  14.0,  17.5, 15.8,   5.5)),
        ("Overpass Underside & Annex", (0.5,   3.2,  -4.5,   7.5,  6.2, -16.5)),
    ]

    shots = []
    try:
        with sync_playwright() as pw:
            b = pw.chromium.launch(headless=True, args=["--use-gl=angle", "--enable-webgl", "--ignore-gpu-blocklist"])
            p = b.new_page(viewport={"width": 960, "height": 540}, device_scale_factor=1)
            p.goto(f"http://127.0.0.1:{port}/", wait_until="domcontentloaded")
            p.wait_for_selector('html[data-ready="true"]', state="attached", timeout=45000)
            p.wait_for_timeout(200)
            for idx, (label, (px, py, pz, tx, ty, tz)) in enumerate(poses):
                p.evaluate(f"window.__reclaimedScene.setPose({px}, {py}, {pz}, {tx}, {ty}, {tz}, 48, 2.0)")
                p.wait_for_timeout(120)
                out_p = OUT_DIR / f"_roof_{idx}.png"
                p.screenshot(path=str(out_p))
                shots.append((label, out_p))
            b.close()
    finally:
        httpd.shutdown()

    tw, th = 640, 360
    sheet = Image.new("RGB", (tw * 3, th * 2), (16, 16, 16))
    draw = ImageDraw.Draw(sheet)
    for idx, (label, path) in enumerate(shots):
        im = Image.open(path).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        x = (idx % 3) * tw
        y = (idx // 3) * th
        sheet.paste(im, (x, y))
        draw.rectangle([x, y, x + tw, y + 24], fill=(10, 12, 11))
        draw.text((x + 8, y + 6), label, fill=(238, 224, 192))
        path.unlink(missing_ok=True)
    out_sheet = OUT_DIR / "rooftops_audit_sheet.png"
    sheet.save(out_sheet, optimize=True)
    print("Saved 360 rooftop structural audit ->", out_sheet)


if __name__ == "__main__":
    main()
