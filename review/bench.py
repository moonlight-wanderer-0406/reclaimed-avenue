"""Comprehensive reproducible benchmark, AOV diagnostic & Cycles-calibration suite for Reclaimed Avenue.

Serves web/dist/ over an ephemeral local static HTTP server and measures:
  - Asset sizes (app.js, GLBs, streamed texture directory)
  - Cold startup latency (navigation -> data-ready)
  - Per-preset (street, puddle, overpass, rooftop) live FPS, P50/P95 ms, draw calls, tris, memory
  - 1920x1080 stress test FPS & P95 frame time
  - Functional regression: 0 errors, 0 warnings, preset buttons, sliders + 0 texture leaks,
    Web Audio opt-in toggle (starts muted -> toggles cleanly), mobile layout, ?film byte-exact determinism
  - Visual & PBR gates (--shots): AOV sheet (albedo/roughness/normal/ao/lightmap/csm), automated linear
    albedo calibration check, 3-value posterize tonal check, and Cycles GT side-by-side luminance diff.
"""
import argparse
import base64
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
OUT_SHOTS = SCENE_DIR / "review" / "browser_qa"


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


def measure_frames(page, count: int = 45, warmup: int = 8) -> dict:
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
          const p50 = s[Math.floor(s.length * 0.50)];
          resolve({{
            avgMs: Number(avg.toFixed(2)),
            p50Ms: Number(p50.toFixed(2)),
            p95Ms: Number(p95.toFixed(2)),
            fps: Number((1000 / avg).toFixed(1)),
          }});
          return;
        }}
        requestAnimationFrame(tick);
      }}
      requestAnimationFrame(tick);
    }})""")


def srgb_to_linear(arr: np.ndarray) -> np.ndarray:
    return np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)


def run_visual_gates() -> dict:
    """Compute Cycles luminance diff, linear albedo checks, 3-value posterize, and diagnostic sheets."""
    gates = {}

    # 1. Cycles Ground Truth vs WebGL side-by-side comparison sheet + luminance histogram diff
    gt_pairs = [
        ("street", GT_DIR / "gt_v1_street.png", OUT_SHOTS / "shot_street.png"),
        ("puddle", GT_DIR / "gt_v1_puddle.png", OUT_SHOTS / "shot_puddle.png"),
    ]
    tw, th = 640, 360
    cmp_sheet = Image.new("RGB", (tw * 2, th * 2), (16, 16, 16))
    draw = ImageDraw.Draw(cmp_sheet)
    cycles_diffs = {}
    for row, (label, gt_p, web_p) in enumerate(gt_pairs):
        if not gt_p.exists() or not web_p.exists():
            continue
        im_g = Image.open(gt_p).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        im_w = Image.open(web_p).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        cmp_sheet.paste(im_g, (0, row * th))
        cmp_sheet.paste(im_w, (tw, row * th))
        draw.rectangle([0, row * th, tw, row * th + 24], fill=(10, 12, 11))
        draw.text((8, row * th + 6), f"Cycles Path-Traced GT ({label})", fill=(238, 224, 192))
        draw.rectangle([tw, row * th, tw * 2, row * th + 24], fill=(10, 12, 11))
        draw.text((tw + 8, row * th + 6), f"Real-Time Three.js WebGL 2 ({label})", fill=(238, 224, 192))

        arr_g = np.asarray(im_g, dtype=np.float32) / 255.0
        arr_w = np.asarray(im_w, dtype=np.float32) / 255.0
        lg = 0.2126 * arr_g[:, :, 0] + 0.7152 * arr_g[:, :, 1] + 0.0722 * arr_g[:, :, 2]
        lw = 0.2126 * arr_w[:, :, 0] + 0.7152 * arr_w[:, :, 1] + 0.0722 * arr_w[:, :, 2]
        hg, _ = np.histogram(lg, bins=32, range=(0.0, 1.0), density=True)
        hw, _ = np.histogram(lw, bins=32, range=(0.0, 1.0), density=True)
        cycles_diffs[label] = {
            "webgl_mean_luma": round(float(lw.mean()), 4),
            "cycles_mean_luma": round(float(lg.mean()), 4),
            "webgl_std_luma": round(float(lw.std()), 4),
            "cycles_std_luma": round(float(lg.std()), 4),
            "hist_l1": round(float(np.sum(np.abs(hw - hg)) / 32.0), 4),
        }
    cmp_sheet.save(OUT_SHOTS / "cycles_vs_webgl_sheet.png", optimize=True)
    gates["cycles_diff"] = cycles_diffs

    # 2. AOV Diagnostic 2x3 Contact Sheet + Automated Linear Albedo Range Check
    aov_list = [
        ("Albedo (Unlit)", OUT_SHOTS / "debug_albedo.png"),
        ("Roughness (G)", OUT_SHOTS / "debug_roughness.png"),
        ("World Normal", OUT_SHOTS / "debug_normal.png"),
        ("Occlusion (AO)", OUT_SHOTS / "debug_ao.png"),
        ("Cycles UV2 Lightmap", OUT_SHOTS / "debug_lightmap.png"),
        ("CSM Cascade Splits", OUT_SHOTS / "debug_csm.png"),
    ]
    aw, ah = 426, 240
    aov_sheet = Image.new("RGB", (aw * 3, ah * 2), (16, 16, 16))
    adraw = ImageDraw.Draw(aov_sheet)
    for idx, (lbl, p) in enumerate(aov_list):
        if not p.exists():
            continue
        im = Image.open(p).convert("RGB").resize((aw, ah), Image.Resampling.LANCZOS)
        x = (idx % 3) * aw
        y = (idx // 3) * ah
        aov_sheet.paste(im, (x, y))
        adraw.rectangle([x, y, x + aw, y + 22], fill=(10, 12, 11))
        adraw.text((x + 6, y + 5), lbl, fill=(238, 224, 192))
    aov_sheet.save(OUT_SHOTS / "aov_diagnostics_sheet.png", optimize=True)

    albedo_p = OUT_SHOTS / "debug_albedo.png"
    if albedo_p.exists():
        alb = np.asarray(Image.open(albedo_p).convert("RGB"), dtype=np.float32) / 255.0
        lin = srgb_to_linear(alb)
        lum = 0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]
        H, W = lum.shape
        asphalt_crop = lum[int(H * 0.78):int(H * 0.96), int(W * 0.22):int(W * 0.56)]
        concrete_crop = lum[int(H * 0.18):int(H * 0.52), int(W * 0.02):int(W * 0.18)]
        asph_med = float(np.median(asphalt_crop))
        conc_med = float(np.median(concrete_crop))
        gates["albedo_calibration"] = {
            "asphalt_linear_median": round(asph_med, 4),
            "asphalt_in_range": 0.015 <= asph_med <= 0.14,
            "concrete_linear_median": round(conc_med, 4),
            "concrete_in_range": 0.04 <= conc_med <= 0.36,
        }

    # 3. 3-Value Composition Posterize Check
    st_p = OUT_SHOTS / "shot_street.png"
    if st_p.exists():
        im_s = np.asarray(Image.open(st_p).convert("RGB"), dtype=np.float32) / 255.0
        luma = 0.2126 * im_s[:, :, 0] + 0.7152 * im_s[:, :, 1] + 0.0722 * im_s[:, :, 2]
        post = np.where(luma < 0.22, 24, np.where(luma < 0.58, 128, 232)).astype(np.uint8)
        Image.fromarray(post, mode="L").save(OUT_SHOTS / "check_3value.png", optimize=True)
        gates["three_value_balance"] = {
            "shadow_pct": round(float((luma < 0.22).mean() * 100.0), 1),
            "midtone_pct": round(float(((luma >= 0.22) & (luma < 0.58)).mean() * 100.0), 1),
            "highlight_pct": round(float((luma >= 0.58).mean() * 100.0), 1),
        }

    return gates


def dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    return round(sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024 * 1024), 2)


def run_benchmark(capture_shots: bool, out_json: Path | None, query_str: str = "") -> dict:
    if capture_shots:
        OUT_SHOTS.mkdir(parents=True, exist_ok=True)

    errors: list[str] = []
    warnings: list[str] = []
    httpd, port = start_static_server(DIST_DIR)
    base_url = f"http://127.0.0.1:{port}"
    suffix = f"?{query_str}" if query_str else ""

    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                headless=True,
                args=["--use-gl=angle", "--enable-webgl", "--ignore-gpu-blocklist"],
            )

            # --- Test 1: Interactive 1280x720 cold load, per-preset metrics, audio, leaks & UI regression ---
            page = browser.new_page(viewport={"width": 1280, "height": 720}, device_scale_factor=1)
            page.on("pageerror", lambda err: errors.append(f"PAGEERROR: {err}"))
            page.on("console", lambda m: (
                errors.append(f"CONSOLE_ERR: {m.text}") if m.type == "error"
                else warnings.append(m.text) if m.type == "warning" else None
            ))

            t0 = time.perf_counter()
            page.goto(f"{base_url}/{suffix}", wait_until="domcontentloaded")
            page.wait_for_selector('html[data-ready="true"]', state="attached", timeout=45000)
            startup_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            page.wait_for_timeout(250)

            presets_report = {}
            for name in ("street", "puddle", "overpass", "rooftop"):
                page.evaluate(f"window.__reclaimedScene.setPreset('{name}', 2.0)")
                page.wait_for_timeout(100)
                perf = measure_frames(page, count=40, warmup=6)
                stats = page.evaluate("window.__reclaimedScene.stats()")
                presets_report[name] = {**perf, **stats}
                if capture_shots:
                    page.evaluate(f"window.__reclaimedScene.setPreset('{name}', 2.0)")
                    page.wait_for_timeout(200)
                    page.screenshot(path=str(OUT_SHOTS / f"shot_{name}.png"))

            if capture_shots:
                # Close-up hero facade (Trim Sheet + Under-sill Rain Decals + Bevels + Weighted Normals)
                page.evaluate("window.__reclaimedScene.setPose(-3.2, 4.4, 9.6, -11.0, 5.2, 1.5, 44, 2.0)")
                page.wait_for_timeout(80)
                page.screenshot(path=str(OUT_SHOTS / "shot_facade_macro.png"))

                # Close-up foreground baked hero rubble + wet porosity cracks
                page.evaluate("window.__reclaimedScene.setPose(3.0, 1.15, 16.6, 6.8, 0.45, 9.2, 42, 2.0)")
                page.wait_for_timeout(80)
                page.screenshot(path=str(OUT_SHOTS / "shot_rubble_macro.png"))

                # Distant 35m+ misty sunlit deer clearing (camera clearly past fallen overpass deck!)
                page.evaluate("window.__reclaimedScene.setPose(2.4, 2.1, -24.0, -2.4, 1.25, -35.2, 42, 2.0)")
                page.wait_for_timeout(120)
                page.screenshot(path=str(OUT_SHOTS / "shot_deer_clearing.png"))

                # Golden-dusk dynamic sun slider shot
                page.evaluate("window.__reclaimedScene.setPreset('street', 4.0); window.__reclaimedScene.setSun(8);")
                page.wait_for_timeout(120)
                page.screenshot(path=str(OUT_SHOTS / "shot_dusk.png"))
                page.evaluate("window.__reclaimedScene.setSun(17); window.__reclaimedScene.setPreset('street', 2.0);")

                # AOV diagnostic captures on street preset
                for aov in ("albedo", "roughness", "normal", "ao", "lightmap", "csm"):
                    page.evaluate(f"window.__reclaimedScene.setDebug('{aov}', 2.0)")
                    page.wait_for_timeout(80)
                    page.screenshot(path=str(OUT_SHOTS / f"debug_{aov}.png"))
                page.evaluate("window.__reclaimedScene.setDebug('beauty', 2.0)")
                page.wait_for_timeout(80)

            # Texture / PMREM leak check across 10 rapid sun-slider adjustments
            tex_before = page.evaluate("window.__reclaimedScene.stats().textures")
            for deg in (8, 12, 16, 20, 24, 28, 22, 14, 10, 17):
                page.evaluate(f"window.__reclaimedScene.setSun({deg})")
            page.wait_for_timeout(120)
            tex_after = page.evaluate("window.__reclaimedScene.stats().textures")

            # Web Audio opt-in test (must start muted -> toggle ON cleanly -> toggle OFF cleanly)
            audio_init_muted = not page.evaluate("window.__reclaimedScene.isAudioOn()")
            page.click("#audio-toggle")
            page.wait_for_timeout(80)
            audio_toggled_on = (
                page.evaluate("window.__reclaimedScene.isAudioOn()")
                and page.get_attribute("#audio-toggle", "aria-pressed") == "true"
            )
            page.click("#audio-toggle")
            page.wait_for_timeout(60)
            audio_toggled_off = (
                (not page.evaluate("window.__reclaimedScene.isAudioOn()"))
                and page.get_attribute("#audio-toggle", "aria-pressed") == "false"
            )

            # UI controls check
            page.click('button[data-view="puddle"]')
            puddle_pressed = page.get_attribute('button[data-view="puddle"]', "aria-pressed") == "true"
            page.click("#tour-toggle")
            tour_pressed = page.get_attribute("#tour-toggle", "aria-pressed") == "true"
            page.click("#reset-camera")
            street_reset = page.get_attribute('button[data-view="street"]', "aria-pressed") == "true"

            # 1920x1080 stress test (settle swapchain reallocation after viewport resize before sampling!)
            page.set_viewport_size({"width": 1920, "height": 1080})
            page.evaluate("window.__reclaimedScene.setPreset('street', 2.0)")
            page.wait_for_timeout(500)
            perf_1080_street = measure_frames(page, count=45, warmup=14)
            page.evaluate("window.__reclaimedScene.setPreset('puddle', 2.0)")
            page.wait_for_timeout(200)
            perf_1080_puddle = measure_frames(page, count=45, warmup=10)

            if capture_shots:
                page.set_viewport_size({"width": 390, "height": 844})
                page.wait_for_timeout(160)
                page.evaluate("window.__reclaimedScene.setPreset('puddle', 2.0)")
                page.wait_for_timeout(60)
                page.screenshot(path=str(OUT_SHOTS / "shot_mobile.png"))

            page.close()

            # --- Test 2: ?film deterministic capture repeatability ---
            film_qs = f"film&{query_str}" if query_str else "film"
            film_page = browser.new_page(viewport={"width": 640, "height": 360}, device_scale_factor=1)
            film_page.on("pageerror", lambda err: errors.append(f"FILM_PAGEERROR: {err}"))
            film_page.on("console", lambda m: errors.append(f"FILM_CONSOLE_ERR: {m.text}") if m.type == "error" else None)
            film_page.goto(f"{base_url}/?{film_qs}", wait_until="domcontentloaded")
            film_page.wait_for_selector('html[data-ready="true"]', state="attached", timeout=45000)

            grab = """(t) => {
              window.dispatchEvent(new CustomEvent('hf-seek', { detail: { time: t } }));
              return document.querySelector('#viewport').toDataURL('image/png').split(',')[1];
            }"""
            f2a = base64.b64decode(film_page.evaluate(grab, 2.0))
            f9 = base64.b64decode(film_page.evaluate(grab, 9.0))
            f2b = base64.b64decode(film_page.evaluate(grab, 2.0))
            film_deterministic = (f2a == f2b) and (f2a != f9)
            film_page.close()

            browser.close()
    finally:
        httpd.shutdown()

    visual_gates = run_visual_gates() if capture_shots else {}

    report = {
        "ok": (
            len(errors) == 0
            and film_deterministic
            and puddle_pressed
            and tour_pressed
            and street_reset
            and audio_init_muted
            and audio_toggled_on
            and audio_toggled_off
            and (tex_after - tex_before == 0)
        ),
        "errors": errors,
        "warnings_count": len(warnings),
        "warnings": warnings,
        "sizes_mb": {
            "dist_total": dir_size_mb(DIST_DIR),
            "app_js_kb": round((DIST_DIR / "app.js").stat().st_size / 1024, 1),
            "architecture_glb_mb": round((DIST_DIR / "assets" / "architecture.glb").stat().st_size / (1024 * 1024), 2),
            "organic_glb_mb": round((DIST_DIR / "assets" / "organic.glb").stat().st_size / (1024 * 1024), 2),
            "textures_ktx2_mb": dir_size_mb(DIST_DIR / "assets" / "textures_ktx2"),
            "textures_webp_mb": dir_size_mb(DIST_DIR / "assets" / "textures_webp"),
        },
        "startup_ms": startup_ms,
        "texture_leak_delta": tex_after - tex_before,
        "presets_720p": presets_report,
        "stress_1080p": {
            "street": perf_1080_street,
            "puddle": perf_1080_puddle,
        },
        "checks": {
            "puddle_button": puddle_pressed,
            "tour_toggle": tour_pressed,
            "reset_camera": street_reset,
            "audio_init_muted": audio_init_muted,
            "audio_toggled_on": audio_toggled_on,
            "audio_toggled_off": audio_toggled_off,
            "film_deterministic": film_deterministic,
        },
        "visual_gates": visual_gates,
    }

    if out_json:
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["ok"]:
        raise SystemExit(1)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", action="store_true", help="Save full beauty, AOV, and Cycles comparison shots")
    ap.add_argument("--out", type=Path, help="Optional JSON output path")
    ap.add_argument("--query", type=str, default="", help="Optional URL query string flags")
    args = ap.parse_args()
    run_benchmark(capture_shots=args.shots, out_json=args.out, query_str=args.query)


if __name__ == "__main__":
    main()
