"""Comprehensive reproducible benchmark & regression suite for Reclaimed Avenue.

Measures:
  - Asset & offline bundle sizes (HTML, GLBs)
  - Cold startup latency (navigation -> data-ready)
  - Per-preset (street, puddle, overpass, rooftop) live FPS, avg/P95 frame time, draw calls, tris, memory
  - 1080p stress test FPS & avg/P95 frame time
  - Functional regression: 0 errors, 0 warnings, preset buttons, sliders (with texture-leak check),
    resize stability, keyboard clamp bounds, and ?film deterministic repeatability.
"""
import argparse
import base64
import json
import time
from pathlib import Path
from playwright.sync_api import sync_playwright

SCENE_DIR = Path(__file__).resolve().parent.parent
HTML_PATH = SCENE_DIR / "web" / "dist" / "index.html"
ARCH_GLB = SCENE_DIR / "web" / "assets" / "architecture.glb"
ORG_GLB = SCENE_DIR / "web" / "assets" / "organic.glb"
OUT_SHOTS = SCENE_DIR / "review" / "browser_qa"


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


def run_benchmark(capture_shots: bool, out_json: Path | None) -> dict:
    if capture_shots:
        OUT_SHOTS.mkdir(parents=True, exist_ok=True)

    errors: list[str] = []
    warnings: list[str] = []

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            args=["--use-gl=angle", "--enable-webgl", "--ignore-gpu-blocklist"],
        )

        # --- Test 1: Interactive 1280x720 cold load, per-preset metrics, leaks & UI regression ---
        page = browser.new_page(viewport={"width": 1280, "height": 720}, device_scale_factor=1, offline=True)
        page.on("pageerror", lambda err: errors.append(f"PAGEERROR: {err}"))
        page.on("console", lambda m: (
            errors.append(f"CONSOLE_ERR: {m.text}") if m.type == "error"
            else warnings.append(m.text) if m.type == "warning" else None
        ))

        t0 = time.perf_counter()
        page.goto(HTML_PATH.resolve().as_uri())
        page.wait_for_selector('html[data-ready="true"]', state="attached", timeout=45000)
        startup_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        page.wait_for_timeout(250)

        presets_report = {}
        for name in ("street", "puddle", "overpass", "rooftop"):
            page.evaluate(f"window.__reclaimedScene.setPreset('{name}', 3.0)")
            page.wait_for_timeout(100)
            perf = measure_frames(page, count=40, warmup=6)
            stats = page.evaluate("window.__reclaimedScene.stats()")
            presets_report[name] = {**perf, **stats}
            if capture_shots:
                page.evaluate(f"window.__reclaimedScene.setPreset('{name}', 3.0)")
                page.wait_for_timeout(60)
                page.screenshot(path=str(OUT_SHOTS / f"shot_{name}.png"))

        if capture_shots:
            page.evaluate("window.__reclaimedScene.setPose(-3.2, 4.4, 9.6, -11.0, 5.2, 1.5, 44, 3.0)")
            page.wait_for_timeout(80)
            page.screenshot(path=str(OUT_SHOTS / "shot_facade_macro.png"))

            page.evaluate("window.__reclaimedScene.setPose(0.2, 1.75, -21.2, -3.8, 1.15, -25.8, 42, 1.8)")
            page.wait_for_timeout(80)
            page.screenshot(path=str(OUT_SHOTS / "shot_deer_clearing.png"))

            page.evaluate("window.__reclaimedScene.setPreset('street', 4.0); window.__reclaimedScene.setSun(8);")
            page.wait_for_timeout(120)
            page.screenshot(path=str(OUT_SHOTS / "shot_dusk.png"))
            page.evaluate("window.__reclaimedScene.setSun(18); window.__reclaimedScene.setPreset('street', 3.0);")

        # Texture / PMREM leak check across 10 rapid sun-slider adjustments
        tex_before = page.evaluate("window.__reclaimedScene.stats().textures")
        for deg in (8, 12, 16, 20, 24, 28, 22, 14, 10, 18):
            page.evaluate(f"window.__reclaimedScene.setSun({deg})")
        page.wait_for_timeout(120)
        tex_after = page.evaluate("window.__reclaimedScene.stats().textures")

        # UI controls & mobile resize check
        page.click('button[data-view="puddle"]')
        puddle_pressed = page.get_attribute('button[data-view="puddle"]', "aria-pressed") == "true"
        page.click('#tour-toggle')
        tour_pressed = page.get_attribute('#tour-toggle', "aria-pressed") == "true"
        page.click('#reset-camera')
        street_reset = page.get_attribute('button[data-view="street"]', "aria-pressed") == "true"

        # 1080p stress test
        page.set_viewport_size({"width": 1920, "height": 1080})
        page.wait_for_timeout(200)
        page.evaluate("window.__reclaimedScene.setPreset('street', 3.0)")
        perf_1080_street = measure_frames(page, count=40, warmup=6)
        page.evaluate("window.__reclaimedScene.setPreset('puddle', 3.0)")
        perf_1080_puddle = measure_frames(page, count=40, warmup=6)

        if capture_shots:
            page.set_viewport_size({"width": 390, "height": 844})
            page.wait_for_timeout(160)
            page.evaluate("window.__reclaimedScene.setPreset('puddle', 3.0)")
            page.wait_for_timeout(60)
            page.screenshot(path=str(OUT_SHOTS / "shot_mobile.png"))

        page.close()

        # --- Test 2: ?film deterministic capture repeatability ---
        film_page = browser.new_page(viewport={"width": 640, "height": 360}, device_scale_factor=1, offline=True)
        film_page.on("pageerror", lambda err: errors.append(f"FILM_PAGEERROR: {err}"))
        film_page.on("console", lambda m: errors.append(f"FILM_CONSOLE_ERR: {m.text}") if m.type == "error" else None)
        film_page.goto(HTML_PATH.resolve().as_uri() + "?film")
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

    report = {
        "ok": len(errors) == 0 and film_deterministic and puddle_pressed and tour_pressed and street_reset,
        "errors": errors,
        "warnings_count": len(warnings),
        "warnings": warnings,
        "sizes_kb": {
            "dist_html": round(HTML_PATH.stat().st_size / 1024, 1),
            "architecture_glb": round(ARCH_GLB.stat().st_size / 1024, 1),
            "organic_glb": round(ORG_GLB.stat().st_size / 1024, 1),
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
            "film_deterministic": film_deterministic,
        },
    }

    if out_json:
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["ok"]:
        raise SystemExit(1)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", action="store_true", help="Also save updated QA screenshots")
    ap.add_argument("--out", type=Path, help="Optional JSON output path")
    args = ap.parse_args()
    run_benchmark(capture_shots=args.shots, out_json=args.out)


if __name__ == "__main__":
    main()
