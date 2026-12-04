"""Offline Playwright visual QA, interaction verification, and frame-time benchmark."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

SCENE_DIR = Path(__file__).resolve().parent.parent
HTML_PATH = SCENE_DIR / "web" / "dist" / "index.html"
OUT_DIR = SCENE_DIR / "review" / "browser_qa"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    errors = []
    console_warns = []

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            args=["--use-gl=angle", "--enable-webgl", "--ignore-gpu-blocklist"],
        )
        page = browser.new_page(viewport={"width": 1280, "height": 720}, device_scale_factor=1, offline=True)
        page.on("pageerror", lambda err: errors.append(f"PAGEERROR: {err}"))
        page.on("console", lambda msg: (
            errors.append(f"CONSOLE_ERR: {msg.text}") if msg.type == "error"
            else console_warns.append(msg.text) if msg.type == "warning" else None
        ))

        page.goto(HTML_PATH.resolve().as_uri())
        page.wait_for_selector('html[data-ready="true"]', state="attached", timeout=45000)
        page.wait_for_timeout(450)

        # 1. Capture all 4 cinematic presets via UI / hook
        for preset in ("street", "puddle", "overpass", "rooftop"):
            page.evaluate(f"window.__reclaimedScene.setPreset('{preset}', 3.0)")
            page.wait_for_timeout(120)
            page.screenshot(path=str(OUT_DIR / f"shot_{preset}.png"))

        # 2. Additional macro/oblique QA angles: Facade recess + rebar, and Sunlit deer clearing
        page.evaluate("window.__reclaimedScene.setPose(-3.2, 4.4, 9.6, -11.0, 5.2, 1.5, 44, 3.0)")
        page.wait_for_timeout(100)
        page.screenshot(path=str(OUT_DIR / "shot_facade_macro.png"))

        # Clean unobstructed angle looking across the sunlit wild grove at the grazing stag deer
        page.evaluate("window.__reclaimedScene.setPose(0.2, 1.75, -21.2, -3.8, 1.15, -25.8, 42, 1.8)")
        page.wait_for_timeout(100)
        page.screenshot(path=str(OUT_DIR / "shot_deer_clearing.png"))

        # 3. Test sun slider interaction (golden dusk 8 deg)
        page.evaluate("window.__reclaimedScene.setPreset('street', 4.0); window.__reclaimedScene.setSun(8);")
        page.wait_for_timeout(200)
        page.screenshot(path=str(OUT_DIR / "shot_dusk.png"))
        page.evaluate("window.__reclaimedScene.setSun(18); window.__reclaimedScene.setPreset('street', 3.0);")
        page.wait_for_timeout(150)

        # 4. Measure live frame time & renderer stats on home view
        stats = page.evaluate("window.__reclaimedScene.stats()")
        perf = page.evaluate("""() => new Promise(resolve => {
          const times = [];
          let last = performance.now();
          function tick(now) {
            times.push(now - last);
            last = now;
            if (times.length >= 45) {
              const trimmed = times.slice(5);
              const avg = trimmed.reduce((a, b) => a + b, 0) / trimmed.length;
              resolve({ avgMs: Number(avg.toFixed(2)), fps: Number((1000 / avg).toFixed(1)), samples: trimmed.length });
              return;
            }
            requestAnimationFrame(tick);
          }
          requestAnimationFrame(tick);
        })""")

        # 5. Verify button interaction & narrow mobile layout
        page.click('button[data-view="puddle"]')
        pressed = page.get_attribute('button[data-view="puddle"]', "aria-pressed")
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_timeout(180)
        page.screenshot(path=str(OUT_DIR / "shot_mobile.png"))

        browser.close()

    report = {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings_count": len(console_warns),
        "puddle_button_pressed": pressed,
        "render_stats": stats,
        "perf": perf,
        "screenshots": sorted(p.name for p in OUT_DIR.glob("*.png")),
    }
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
