import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { gzipSync } from 'node:zlib';
import { build } from 'esbuild';

// Compress embedded GLB payloads with standard gzip (level 9), decompressed natively
// in modern browsers via DecompressionStream('gzip') with zero external WASM/JS decoder.
const gzipGlbPlugin = {
  name: 'gzip-glb',
  setup(b) {
    b.onLoad({ filter: /\.glb$/ }, async (args) => {
      const raw = await readFile(args.path);
      return { contents: gzipSync(raw, { level: 9 }), loader: 'binary' };
    });
  },
};

const [html, css, license, bundle] = await Promise.all([
  readFile('index.html', 'utf8'),
  readFile('style.css', 'utf8'),
  readFile('node_modules/three/LICENSE', 'utf8'),
  build({
    entryPoints: ['scene.js'],
    bundle: true,
    minify: true,
    write: false,
    format: 'iife',
    target: ['chrome112', 'firefox115', 'safari16.4'],
    plugins: [gzipGlbPlugin],
    loader: {
      '.glsl': 'text',
      '.png': 'dataurl',
      '.webp': 'dataurl',
      '.jpg': 'dataurl',
    },
  }),
]);

const page = html
  .replace('<!-- STYLE -->', () => '<style>\n' + css + '\n</style>')
  .replace('<!-- SCRIPT -->', () => '<script>\n' + bundle.outputFiles[0].text + '\n</script>');

await mkdir('dist', { recursive: true });
await writeFile('dist/index.html', '<!--\nThree.js\n' + license.trim() + '\n-->\n' + page);
console.log('Built dist/index.html:', (Buffer.byteLength(page) / (1024 * 1024)).toFixed(2), 'MB');
