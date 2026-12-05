"""Run controlled A/B rendering prototypes (Experiments 1-5) over local HTTP against Cycles ground truth.

Measures 1080p FPS/P95, draw calls, cold startup latency, Cycles luminance histogram distance,
and builds side-by-side visual comparison contact sheets under review/proto_qa/.
"""
import functools
import http.server
import json
import socketserver
import threading
import time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

SCENE_DIR = Path(__file__).resolve().parent.parent
DIST_DIR = SCENE_DIR / "web" / "dist"
GT_DIR = SCENE_DIR / "review" / "ground_truth"
OUT_DIR = SCENE_DIR / "review" / "proto_qa"


class QuietStaticHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "application/javascript; charset=utf-8",
        ".mjs": "application/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".glb": "model/gltf-binary",
        ".ktx2": "image/ktx2",
        ".webp": "image/webp",
        ".wasm": "application/wasm",
        ".json": "application/json; charset=utf-8",
    }

    def log_message(self, format, *args):
        return


class HighBacklogThreadingServer(http.server.ThreadingHTTPServer):
    request_queue_size = 128
    allow_reuse_address = True


def start_static_server(root: Path):
    handler = functools.partial(QuietStaticHandler, directory=str(root))
    httpd = HighBacklogThreadingServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, port


def measure_frames(page, count: int = 36, warmup: int = 6) -> dict:
    return page.evaluate(f"""() => new Promise(resolve => {{
      const times = [];
      let last = performance.now();
      function tick(now) {{
        times.push(now - last);
        last = now;
        if (times.length >= {count + warmup}) {{
          const s = times.slice({warmup}).sort((a, b) => a - b);
          const avg = s.reduce((a, b) => a + b, 0) / s.length;
          const p95 = s[Math.min(s.length - 1, Math.floor(s.length * 0.95))];
          resolve({{
            avgMs: Number(avg.toFixed(2)),
            p95Ms: Number(p95.toFixed(2)),
            fps: Number((1000 / avg).toFixed(1)),
          }});
          return;
        }}
        requestAnimationFrame(tick);
      }}
      requestAnimationFrame(tick);
    }})""")


def luminance_diff_vs_gt(shot_path: Path, gt_path: Path) -> dict:
    im_s = np.asarray(Image.open(shot_path).convert("RGB"), dtype=np.float32) / 255.0
    im_g = np.asarray(Image.open(gt_path).convert("RGB").resize((im_s.shape[1], im_s.shape[0])), dtype=np.float32) / 255.0
    lum_s = 0.2126 * im_s[:, :, 0] + 0.7152 * im_s[:, :, 1] + 0.0722 * im_s[:, :, 2]
    lum_g = 0.2126 * im_g[:, :, 0] + 0.7152 * im_g[:, :, 1] + 0.0722 * im_g[:, :, 2]
    hist_s, _ = np.histogram(lum_s, bins=32, range=(0.0, 1.0), density=True)
    hist_g, _ = np.histogram(lum_g, bins=32, range=(0.0, 1.0), density=True)
    hist_l1 = float(np.sum(np.abs(hist_s - hist_g)) / 32.0)
    return {
        "mean_luma": round(float(lum_s.mean()), 4),
        "gt_mean_luma": round(float(lum_g.mean()), 4),
        "std_luma": round(float(lum_s.std()), 4),
        "gt_std_luma": round(float(lum_g.std()), 4),
        "hist_l1_vs_gt": round(hist_l1, 4),
    }


def dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    return round(sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024 * 1024), 2)


def run_case(browser, base_url: str, name: str, query_str: str) -> dict:
    errors = []
    page = browser.new_page(viewport={"width": 1280, "height": 720}, device_scale_factor=1)
    page.on("pageerror", lambda e: errors.append(f"PAGEERROR: {e}"))
    page.on("console", lambda m: errors.append(f"CONSOLE_ERR: {m.text}") if m.type == "error" else None)

    t0 = time.perf_counter()
    page.goto(f"{base_url}/?{query_str}", wait_until="domcontentloaded")
    page.wait_for_selector('html[data-ready="true"]', state="attached", timeout=45000)
    startup_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    page.wait_for_timeout(200)

    # Capture 720p matched shots for exact comparison vs Cycles gt_v1_street & gt_v1_puddle
    page.evaluate("window.__reclaimedScene.setPreset('street', 2.0)")
    page.wait_for_timeout(80)
    shot_street = OUT_DIR / f"{name}_street.png"
    page.screenshot(path=str(shot_street))

    page.evaluate("window.__reclaimedScene.setPreset('puddle', 2.0)")
    page.wait_for_timeout(80)
    shot_puddle = OUT_DIR / f"{name}_puddle.png"
    page.screenshot(path=str(shot_puddle))

    # Measure 1080p performance (street & puddle)
    page.set_viewport_size({"width": 1920, "height": 1080})
    page.wait_for_timeout(160)
    page.evaluate("window.__reclaimedScene.setPreset('street', 2.0)")
    page.wait_for_timeout(80)
    perf_street = measure_frames(page)
    stats_street = page.evaluate("window.__reclaimedScene.stats()")

    page.evaluate("window.__reclaimedScene.setPreset('puddle', 2.0)")
    page.wait_for_timeout(80)
    perf_puddle = measure_frames(page)
    page.close()

    gt_diff_street = luminance_diff_vs_gt(shot_street, GT_DIR / "gt_v1_street.png")
    gt_diff_puddle = luminance_diff_vs_gt(shot_puddle, GT_DIR / "gt_v1_puddle.png")

    return {
        "name": name,
        "query": query_str,
        "errors": errors,
        "startup_ms": startup_ms,
        "load_ms": stats_street.get("loadMs"),
        "calls": stats_street.get("calls"),
        "mirrorCalls": stats_street.get("mirrorCalls"),
        "triangles": stats_street.get("triangles"),
        "textures": stats_street.get("textures"),
        "programs": stats_street.get("programs"),
        "fps_1080_street": perf_street,
        "fps_1080_puddle": perf_puddle,
        "gt_diff_street": gt_diff_street,
        "gt_diff_puddle": gt_diff_puddle,
    }


def build_ab_sheet() -> None:
    tiles = [
        ("Cycles GT v1 (Reference)", GT_DIR / "gt_v1_street.png"),
        ("Exp1A: Hemi Only", OUT_DIR / "exp1_hemi_street.png"),
        ("Exp1B: Baked GI + SH", OUT_DIR / "exp1_baked_street.png"),
        ("Exp2B: 3-Cascade CSM", OUT_DIR / "exp2_csm_street.png"),
        ("Exp3B: GTAO Half-Res", OUT_DIR / "exp3_gtao_half_street.png"),
        ("Exp5B: 2K KTX2 UASTC", OUT_DIR / "exp5_ktx2_street.png"),
        ("Cycles GT Puddle", GT_DIR / "gt_v1_puddle.png"),
        ("Exp4A: Linear Wet Rim", OUT_DIR / "exp4_linear_puddle.png"),
        ("Exp4B: Porosity + Height", OUT_DIR / "exp4_porosity_puddle.png"),
    ]
    tw, th = 480, 270
    sheet = Image.new("RGB", (tw * 3, th * 3), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)
    for idx, (label, path) in enumerate(tiles):
        if not path.exists():
            continue
        im = Image.open(path).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        x = (idx % 3) * tw
        y = (idx // 3) * th
        sheet.paste(im, (x, y))
        draw.rectangle([x, y, x + tw, y + 24], fill=(10, 12, 11))
        draw.text((x + 8, y + 6), label, fill=(238, 224, 192))
    sheet.save(OUT_DIR / "prototypes_ab_sheet.png", optimize=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    httpd, port = start_static_server(DIST_DIR)
    base_url = f"http://127.0.0.1:{port}"

    cases = [
        # Exp 1: Indirect GI
        ("exp1_hemi",      "gi=hemi&shadow=single&ao=none&wet=linear&tex=webp"),
        ("exp1_baked",     "gi=baked&shadow=single&ao=none&wet=linear&tex=webp"),
        # Exp 2: Shadows (Single vs CSM vs CSM + Near Grass Shadows)
        ("exp2_csm",       "gi=baked&shadow=csm&ao=none&wet=porosity&tex=webp"),
        ("exp2_csm_grass", "gi=baked&shadow=csm&grassShadow=1&ao=none&wet=porosity&tex=webp"),
        # Exp 3: Contact AO (GTAO Half vs Full vs None)
        ("exp3_gtao_half", "gi=baked&shadow=csm&ao=gtao_half&wet=porosity&tex=webp"),
        ("exp3_gtao_full", "gi=baked&shadow=csm&ao=gtao_full&wet=porosity&tex=webp"),
        # Exp 4: Porosity Wet Rim + Height-Lerp vs Linear
        ("exp4_linear",    "gi=baked&shadow=csm&ao=none&wet=linear&tex=webp"),
        ("exp4_porosity",  "gi=baked&shadow=csm&ao=none&wet=porosity&tex=webp"),
        # Exp 5: Texture Streaming (WebP vs Basis UASTC KTX2)
        ("exp5_ktx2",      "gi=baked&shadow=csm&ao=none&wet=porosity&tex=ktx2"),
    ]

    results = []
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                headless=True,
                args=["--use-gl=angle", "--enable-webgl", "--ignore-gpu-blocklist"],
            )
            for name, qs in cases:
                print(f"Running {name} ({qs})...", flush=True)
                res = run_case(browser, base_url, name, qs)
                print(
                    f"  -> startup={res['startup_ms']}ms | 1080p street={res['fps_1080_street']['fps']}fps "
                    f"(p95={res['fps_1080_street']['p95Ms']}ms) | puddle={res['fps_1080_puddle']['fps']}fps | "
                    f"histL1={res['gt_diff_street']['hist_l1_vs_gt']} | errs={len(res['errors'])}",
                    flush=True,
                )
                results.append(res)
            browser.close()
    finally:
        httpd.shutdown()

    build_ab_sheet()
    report = {
        "disk_mb": {
            "textures_webp": dir_size_mb(DIST_DIR / "assets" / "textures_webp"),
            "textures_ktx2": dir_size_mb(DIST_DIR / "assets" / "textures_ktx2"),
            "glbs": round((DIST_DIR / "assets" / "architecture.glb").stat().st_size / (1024 * 1024)
                          + (DIST_DIR / "assets" / "organic.glb").stat().st_size / (1024 * 1024), 2),
        },
        "cases": results,
    }
    (OUT_DIR / "prototypes_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nSaved prototypes report ->", OUT_DIR / "prototypes_report.json")


if __name__ == "__main__":
    main()
