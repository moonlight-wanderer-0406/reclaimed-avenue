/**
 * Standard static web directory builder for Reclaimed Avenue -> web/dist/.
 * Outputs index.html, style.css, minified app.js, and streams GLB + 2K KTX2/WebP textures over HTTP.
 */
import { cp, mkdir, readFile, rm, stat, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { build } from 'esbuild';

const DIST = path.resolve('dist');
const ASSETS = path.resolve('assets');

async function exists(p) {
  try {
    await stat(p);
    return true;
  } catch {
    return false;
  }
}

async function main() {
  const onlyTex = process.env.ONLY_TEX || 'ktx2'; // Production default: winning Basis UASTC 2K KTX2 (override ONLY_TEX=all for A/B)
  await rm(DIST, { recursive: true, force: true });
  await mkdir(path.join(DIST, 'assets'), { recursive: true });

  const [html, css, license] = await Promise.all([
    readFile('index.html', 'utf8'),
    readFile('style.css', 'utf8'),
    readFile('node_modules/three/LICENSE', 'utf8'),
    build({
      entryPoints: ['scene.js'],
      bundle: true,
      minify: true,
      sourcemap: false,
      format: 'esm',
      target: ['chrome112', 'firefox115', 'safari16.4'],
      outfile: path.join(DIST, 'app.js'),
    }),
  ]);

  await writeFile(path.join(DIST, 'index.html'), '<!--\nThree.js\n' + license.trim() + '\n-->\n' + html);
  await writeFile(path.join(DIST, 'style.css'), css);

  // Copy geometry GLBs, Cycles SH lightprobe, and Basis transcoder WASM
  for (const rel of ['architecture.glb', 'organic.glb', 'lightprobe.json', 'libs']) {
    const src = path.join(ASSETS, rel);
    if (await exists(src)) {
      await cp(src, path.join(DIST, 'assets', rel), { recursive: true });
    }
  }

  // Copy streamed texture directories (winning KTX2 by default; 'all' includes both for A/B experiments)
  for (const kind of ['ktx2', 'webp']) {
    if (onlyTex !== 'all' && onlyTex !== kind) continue;
    const src = path.join(ASSETS, `textures_${kind}`);
    if (await exists(src)) {
      await cp(src, path.join(DIST, 'assets', `textures_${kind}`), { recursive: true });
    }
  }

  const appKB = ((await stat(path.join(DIST, 'app.js'))).size / 1024).toFixed(1);
  console.log(`Built static web directory -> ${DIST} (app.js: ${appKB} KB${onlyTex ? `, textures: ${onlyTex}` : ', textures: ktx2+webp'})`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
