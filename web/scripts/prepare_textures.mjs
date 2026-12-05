/**
 * Transcode all procedural & baked PNG maps under ../../textures/ into BOTH:
 *   1) web/assets/textures_webp/*.webp (high-quality 2K/1K WebP)
 *   2) web/assets/textures_ktx2/*.ktx2 (Basis Universal UASTC + Zstd supercompression + mipmaps)
 *
 * Also copies Three.js local Basis transcoder WASM/JS into web/assets/libs/basis/ for 100% offline/local HTTP use.
 */
import { execFileSync } from 'node:child_process';
import { copyFile, mkdir, readdir, readFile, rm, stat, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { encodeToKTX2 } from 'ktx2-encoder';

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const WEB_DIR = path.resolve(SCRIPT_DIR, '..');
const SCENE_DIR = path.resolve(WEB_DIR, '..');
const SRC_TEX_DIR = path.join(SCENE_DIR, 'textures');
const OUT_WEBP = path.join(WEB_DIR, 'assets', 'textures_webp');
const OUT_KTX2 = path.join(WEB_DIR, 'assets', 'textures_ktx2');
const OUT_BASIS = path.join(WEB_DIR, 'assets', 'libs', 'basis');
const TMP_RGBA = path.join(SCENE_DIR, 'review', '_tmp_rgba');

// Only transcode maps actively consumed by the Three.js runtime (skip unused Height maps for non-blended mats)
const RUNTIME_MAPS = [
  'T_Concrete_Wall_Albedo.png',
  'T_Concrete_Wall_Normal.png',
  'T_Concrete_Wall_ORM.png',
  'T_Concrete_Broken_Albedo.png',
  'T_Concrete_Broken_Normal.png',
  'T_Concrete_Broken_ORM.png',
  'T_Concrete_Mossy_Albedo.png',
  'T_Concrete_Mossy_Normal.png',
  'T_Concrete_Mossy_ORM.png',
  'T_Concrete_Mossy_Height.png',
  'T_Arch_Trim_Albedo.png',
  'T_Arch_Trim_Normal.png',
  'T_Arch_Trim_ORM.png',
  'T_Decal_Atlas_RGBA.png',
  'T_Decal_Atlas_Normal.png',
  'T_Decal_Atlas_ORM.png',
  'T_HeroRubble_Albedo.png',
  'T_HeroRubble_Normal.png',
  'T_HeroRubble_ORM.png',
  'T_Rust_Metal_Albedo.png',
  'T_Rust_Metal_Normal.png',
  'T_Rust_Metal_ORM.png',
  'T_Asphalt_Road_Albedo.png',
  'T_Asphalt_Road_Normal.png',
  'T_Asphalt_Road_ORM.png',
  'T_Asphalt_Road_Height.png',
  'T_Moss_Earth_Albedo.png',
  'T_Moss_Earth_Normal.png',
  'T_Moss_Earth_ORM.png',
  'T_Moss_Earth_Height.png',
  'T_Tree_Bark_Albedo.png',
  'T_Tree_Bark_Normal.png',
  'T_Tree_Bark_ORM.png',
  'T_Leaf_Sprig_RGBA.png',
  'T_Fern_Frond_RGBA.png',
  'T_Vine_Curtain_RGBA.png',
  'T_Deer_Coat_Albedo.png',
  'T_Deer_Coat_Normal.png',
  'T_Deer_Coat_ORM.png',
  'T_Water_Ripple_A.png',
  'T_Water_Ripple_B.png',
  'T_Scene_Lightmap.png',
];

function classifyMap(filename) {
  const isSRGB = filename.includes('_Albedo') || filename.includes('_RGBA') || filename.includes('_Lightmap');
  const isNormal = filename.includes('_Normal') || filename.includes('_Ripple_');
  const isLightmap = filename.includes('_Lightmap');
  const isAlpha = filename.includes('_RGBA');
  return { isSRGB, isNormal, isLightmap, isAlpha };
}

async function runPythonWebpAndRgba(maps) {
  await mkdir(OUT_WEBP, { recursive: true });
  await mkdir(TMP_RGBA, { recursive: true });

  const pyCode = `
import json, sys
from pathlib import Path
from PIL import Image

src_dir = Path(sys.argv[1])
webp_dir = Path(sys.argv[2])
rgba_dir = Path(sys.argv[3])
files = json.loads(sys.argv[4])

meta = {}
for name in files:
    src = src_dir / name
    im = Image.open(src)
    w, h = im.size
    stem = src.stem
    is_rgba = "_RGBA" in name
    is_data = ("_Normal" in name) or ("_ORM" in name) or ("_Height" in name) or ("_Ripple_" in name) or ("_Lightmap" in name)
    q = 93 if is_data else 88
    webp_out = webp_dir / f"{stem}.webp"
    im.save(webp_out, "WEBP", quality=q, method=4)

    rgba = im.convert("RGBA")
    (rgba_dir / f"{stem}.rgba").write_bytes(rgba.tobytes())
    meta[name] = {"width": w, "height": h, "webp_kb": round(webp_out.stat().st_size / 1024, 1)}

print(json.dumps(meta))
`;
  const stdout = execFileSync(
    'python',
    ['-c', pyCode, SRC_TEX_DIR, OUT_WEBP, TMP_RGBA, JSON.stringify(maps)],
    { encoding: 'utf8', maxBuffer: 8 * 1024 * 1024 }
  );
  return JSON.parse(stdout.trim());
}

async function copyBasisTranscoder() {
  await mkdir(OUT_BASIS, { recursive: true });
  const basisSrc = path.join(WEB_DIR, 'node_modules', 'three', 'examples', 'jsm', 'libs', 'basis');
  for (const fn of ['basis_transcoder.js', 'basis_transcoder.wasm']) {
    await copyFile(path.join(basisSrc, fn), path.join(OUT_BASIS, fn));
  }
}

async function main() {
  const t0 = performance.now();
  const onlyIdx = process.argv.indexOf('--only');
  const maps = onlyIdx >= 0 && process.argv[onlyIdx + 1]
    ? process.argv[onlyIdx + 1].split(',').map((s) => s.trim()).filter(Boolean)
    : RUNTIME_MAPS;

  await mkdir(OUT_KTX2, { recursive: true });
  await copyBasisTranscoder();

  console.log(`Preparing ${maps.length} textures (WebP + KTX2 UASTC)...`);
  const meta = await runPythonWebpAndRgba(maps);

  let totalWebpKB = 0;
  let totalKtx2KB = 0;

  for (let i = 0; i < maps.length; i++) {
    const name = maps[i];
    const stem = path.parse(name).name;
    const { width, height, webp_kb } = meta[name];
    const { isSRGB, isNormal, isLightmap } = classifyMap(name);

    const rawBytes = new Uint8Array(await readFile(path.join(TMP_RGBA, `${stem}.rgba`)));
    const ktxBytes = await encodeToKTX2(rawBytes, {
      isKTX2File: true,
      isUASTC: true,
      needSupercompression: true,
      generateMipmap: true,
      isYFlip: false,
      isPerceptual: isSRGB,
      isSetKTX2SRGBTransferFunc: isSRGB,
      isNormalMap: false, // Keep raw RGB OpenGL normals cleanly without BC5 XY swizzle mismatch
      uastcLDRQualityLevel: isLightmap || isNormal ? 2 : 1,
      enableRDO: true,
      rdoQualityLevel: isLightmap ? 0.5 : (isNormal ? 0.8 : 1.25),
      imageDecoder: async () => ({ width, height, data: rawBytes }),
    });

    const ktxOut = path.join(OUT_KTX2, `${stem}.ktx2`);
    await writeFile(ktxOut, ktxBytes);
    const ktxKB = +(ktxBytes.byteLength / 1024).toFixed(1);
    totalWebpKB += webp_kb;
    totalKtx2KB += ktxKB;
    if ((i + 1) % 7 === 0 || i === maps.length - 1) {
      console.log(`  [${i + 1}/${maps.length}] ${stem} (${width}x${height}): WebP ${webp_kb} KB | KTX2 ${ktxKB} KB`);
    }
  }

  await rm(TMP_RGBA, { recursive: true, force: true });

  const report = {
    count: maps.length,
    elapsed_s: +((performance.now() - t0) / 1000).toFixed(1),
    total_webp_mb: +(totalWebpKB / 1024).toFixed(2),
    total_ktx2_mb: +(totalKtx2KB / 1024).toFixed(2),
  };
  console.log('@@JSON@@' + JSON.stringify(report));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
