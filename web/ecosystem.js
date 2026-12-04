import {
  AdditiveBlending, BufferAttribute, BufferGeometry, Color, DoubleSide,
  InstancedMesh, Matrix4, MeshDepthMaterial, MeshStandardMaterial, Object3D,
  Points, RGBADepthPacking, ShaderMaterial, Vector3,
} from 'three';
import { groundHeightThree, isInsideBuilding, mulberry32, WATER_LEVEL } from './terrain.js';
import { upgradeFoliageMaterial } from './materials.js';

/**
 * Create a curved 5-blade natural wild grass tuft BufferGeometry (15 triangles per tuft,
 * tapered arched blades with bottom-to-top root-to-tip UV/color gradient).
 */
function createGrassTuftGeometry() {
  const positions = [];
  const normals = [];
  const uvs = [];
  const indices = [];
  const blades = 5;
  const segs = 3;

  for (let b = 0; b < blades; b++) {
    const yaw = (b / blades) * Math.PI * 2 + (b % 2) * 0.35;
    const lean = 0.24 + (b % 3) * 0.14;
    const height = 0.36 + ((b * 37) % 10) * 0.032;
    const baseW = 0.026 + (b % 2) * 0.008;
    const offR = b === 0 ? 0 : 0.045 + (b % 2) * 0.028;
    const ox = Math.cos(yaw) * offR;
    const oz = Math.sin(yaw) * offR;
    const ca = Math.cos(yaw);
    const sa = Math.sin(yaw);
    const rx = -sa;
    const rz = ca;

    const baseVertex = positions.length / 3;
    for (let s = 0; s <= segs; s++) {
      const t = s / segs;
      const w = baseW * (1 - t * 0.94);
      const bend = t * t * lean * height;
      const py = height * t - bend * 0.28;
      const px = ox + ca * bend;
      const pz = oz + sa * bend;
      const nx = -ca * 0.25;
      const nz = -sa * 0.25;

      if (s === segs) {
        positions.push(px, py, pz);
        normals.push(nx, 0.96, nz);
        uvs.push(0.5, 1.0);
        continue;
      }
      positions.push(px - rx * w, py, pz - rz * w);
      normals.push(nx, 0.92, nz);
      uvs.push(0.0, t);

      positions.push(px + rx * w, py, pz + rz * w);
      normals.push(nx, 0.92, nz);
      uvs.push(1.0, t);
    }

    for (let s = 0; s < segs - 1; s++) {
      const i0 = baseVertex + s * 2;
      indices.push(i0, i0 + 1, i0 + 2, i0 + 1, i0 + 3, i0 + 2);
    }
    const lastPair = baseVertex + (segs - 1) * 2;
    const tipIdx = lastPair + 2;
    indices.push(lastPair, lastPair + 1, tipIdx);
  }

  const geo = new BufferGeometry();
  geo.setAttribute('position', new BufferAttribute(new Float32Array(positions), 3));
  geo.setAttribute('normal', new BufferAttribute(new Float32Array(normals), 3));
  geo.setAttribute('uv', new BufferAttribute(new Float32Array(uvs), 2));
  geo.setIndex(indices);
  return geo;
}

function createGrassMaterial(sharedUniforms) {
  const mat = new MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.78,
    metalness: 0.0,
    side: DoubleSide,
  });

  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uTime = sharedUniforms.uTime;
    shader.uniforms.uWind = sharedUniforms.uWind;
    shader.uniforms.uSunDir = sharedUniforms.uSunDir;
    shader.uniforms.uSunColor = sharedUniforms.uSunColor;

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
uniform float uTime;
uniform float uWind;
varying float vGrassH;
varying vec3 vGrassWP;`
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
vGrassH = uv.y;
vec4 instOrigin = modelMatrix * instanceMatrix * vec4(0.0, 0.0, 0.0, 1.0);
float ph = instOrigin.x * 0.55 + instOrigin.z * 0.42;
float wave = sin(uTime * 1.9 + ph) * 0.65 + sin(uTime * 3.7 + ph * 1.8) * 0.35;
float sway = (uv.y * uv.y) * 0.14 * uWind;
transformed.x += wave * sway;
transformed.z += cos(uTime * 1.4 + ph * 1.1) * sway * 0.6;
vGrassWP = (modelMatrix * instanceMatrix * vec4(transformed, 1.0)).xyz;`
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
uniform vec3 uSunDir;
uniform vec3 uSunColor;
varying float vGrassH;
varying vec3 vGrassWP;`
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
// Root ambient darkening + sunlit warm dry tips
diffuseColor.rgb *= mix(0.32, 1.15, smoothstep(0.0, 0.9, vGrassH));`
      )
      .replace(
        '#include <lights_fragment_end>',
        `#include <lights_fragment_end>
vec3 vDir = normalize(cameraPosition - vGrassWP);
float sss = pow(clamp(dot(vDir, -normalize(uSunDir)), 0.0, 1.0), 3.0) * vGrassH;
reflectedLight.directDiffuse += diffuseColor.rgb * uSunColor * sss * 0.55;`
      );
  };
  mat.customProgramCacheKey = () => 'wild_grass_v1';
  return mat;
}

function createRubblePebbleGeometry() {
  // Cracked angular concrete/gravel chunk (12 tris, organic irregular dodecahedron-like)
  const pts = [
    [0.0, 0.045, 0.0],
    [0.065, 0.015, 0.02],
    [0.02, 0.018, 0.068],
    [-0.06, 0.012, 0.035],
    [-0.045, 0.016, -0.055],
    [0.042, 0.014, -0.052],
    [0.0, -0.025, 0.0],
  ];
  const idx = [
    0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 5, 0, 5, 1,
    6, 2, 1, 6, 3, 2, 6, 4, 3, 6, 5, 4, 6, 1, 5,
  ];
  const pos = new Float32Array(pts.flat());
  const geo = new BufferGeometry();
  geo.setAttribute('position', new BufferAttribute(pos, 3));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  return geo;
}

function createFallenLeafGeometry() {
  // Slightly curled diamond-ovate dead leaf resting naturally on tarmac/soil
  const pos = new Float32Array([
    0.0, 0.008, -0.055,
    -0.034, 0.003, 0.0,
    0.034, 0.003, 0.0,
    0.0, 0.014, 0.062,
  ]);
  const geo = new BufferGeometry();
  geo.setAttribute('position', new BufferAttribute(pos, 3));
  geo.setIndex([0, 1, 2, 1, 3, 2]);
  geo.computeVertexNormals();
  return geo;
}

function createDustMotes(sharedUniforms) {
  const count = 460;
  const rng = mulberry32(99101);
  const pos = new Float32Array(count * 3);
  const phase = new Float32Array(count * 3);

  for (let i = 0; i < count; i++) {
    pos[i * 3 + 0] = (rng() - 0.5) * 26;
    pos[i * 3 + 1] = 0.5 + rng() * 11.5;
    pos[i * 3 + 2] = -28 + rng() * 52;
    phase[i * 3 + 0] = rng() * Math.PI * 2;
    phase[i * 3 + 1] = 0.4 + rng() * 0.9;
    phase[i * 3 + 2] = 0.6 + rng() * 1.4;
  }

  const geo = new BufferGeometry();
  geo.setAttribute('position', new BufferAttribute(pos, 3));
  geo.setAttribute('aSeed', new BufferAttribute(phase, 3));

  const mat = new ShaderMaterial({
    uniforms: {
      uTime: sharedUniforms.uTime,
      uWind: sharedUniforms.uWind,
      uSunDir: sharedUniforms.uSunDir,
      uSunColor: sharedUniforms.uSunColor,
    },
    vertexShader: /* glsl */ `
attribute vec3 aSeed;
uniform float uTime;
uniform float uWind;
varying float vAlpha;
void main() {
  vec3 p = position;
  float t = uTime * (0.28 + 0.22 * uWind) * aSeed.y + aSeed.x;
  p.x += sin(t * 0.7) * 0.85 + uTime * 0.06 * uWind;
  p.y += sin(t * 0.5 + aSeed.z) * 0.45;
  p.z += cos(t * 0.6) * 0.75;
  // Seamless wrap around street volume
  p.x = mod(p.x + 13.0, 26.0) - 13.0;
  vec4 mv = modelViewMatrix * vec4(p, 1.0);
  float dist = -mv.z;
  vAlpha = smoothstep(2.0, 5.5, dist) * (1.0 - smoothstep(26.0, 48.0, dist)) * (0.35 + 0.45 * sin(t * 1.4));
  gl_PointSize = clamp((18.0 * aSeed.z) / max(dist, 1.0), 1.5, 6.5);
  gl_Position = projectionMatrix * mv;
}
`,
    fragmentShader: /* glsl */ `
uniform vec3 uSunColor;
varying float vAlpha;
void main() {
  float d = length(gl_PointCoord - vec2(0.5));
  if (d > 0.5) discard;
  float soft = pow(1.0 - d * 2.0, 2.2);
  gl_FragColor = vec4(uSunColor * 1.15, soft * vAlpha * 0.42);
}
`,
    transparent: true,
    depthWrite: false,
    blending: AdditiveBlending,
  });

  const points = new Points(geo, mat);
  points.frustumCulled = false;
  return points;
}

export function buildEcosystem(organicGltf, scene, sharedUniforms) {
  const rng = mulberry32(20261204);

  // 1. Extract & upgrade Blender organic assets (trees, ferns, vines)
  const treeA = organicGltf.scene.getObjectByName('Tree_Wild_A');
  const treeB = organicGltf.scene.getObjectByName('Tree_Wild_B');
  const treeC = organicGltf.scene.getObjectByName('Tree_Sapling_C');
  const fernA = organicGltf.scene.getObjectByName('Prop_Fern_A');
  const fernB = organicGltf.scene.getObjectByName('Prop_Fern_B');
  const vines = organicGltf.scene.getObjectByName('Vines_Placed');

  // Upgrade foliage materials cleanly (alphaTest cutout, wind sway + backlit translucency + synced shadow depth!)
  const upgradeTreeMesh = (obj) => {
    if (!obj) return;
    obj.traverse((child) => {
      if (!child.isMesh) return;
      child.castShadow = true;
      child.receiveShadow = true;
      const mats = Array.isArray(child.material) ? child.material : [child.material];
      for (const m of mats) {
        if (m && m.name === 'M_Leaf_Canopy') {
          child.customDepthMaterial = upgradeFoliageMaterial(m, sharedUniforms, {
            swayAmp: 0.14,
            swayFreq: 1.35,
            isVine: false,
            transStrength: 0.48,
          });
        }
      }
    });
  };
  upgradeTreeMesh(treeA);
  upgradeTreeMesh(treeB);
  upgradeTreeMesh(treeC);

  // Place world-anchored hanging vines directly (they were authored in world coordinates!)
  if (vines) {
    vines.traverse((child) => {
      if (!child.isMesh) return;
      child.castShadow = true;
      child.receiveShadow = true;
      const mats = Array.isArray(child.material) ? child.material : [child.material];
      for (const m of mats) {
        if (m && m.name === 'M_Vine_Curtain') {
          child.customDepthMaterial = upgradeFoliageMaterial(m, sharedUniforms, {
            swayAmp: 0.18,
            swayFreq: 1.25,
            isVine: true,
            transStrength: 0.52,
          });
        }
      }
    });
    scene.add(vines);
  }

  // 2. Strategic Botanical Tree Placement (Three.js X, Z coordinates; clear sightline over puddle & snapped bridge!)
  // Format: [prototype, x, z, scale, rotY, yOverride]
  const treeSpecs = [
    // Left midground hero sidewalk tree framing West Office & dappling the street!
    [treeA, -8.3, 4.6, 0.92, 0.8, null],
    // Right collapsed building courtyard wild tree bursting through broken corner!
    [treeB, 11.4, 9.2, 0.96, 2.1, null],
    // Left foreground curb sapling framing far left edge without blocking road
    [treeC, -8.8, 17.5, 0.78, 1.4, null],
    // Right foreground sidewalk sapling
    [treeC, 9.2, 18.2, 0.72, 4.1, null],
    // Mid-far wild woodland reclaiming the avenue behind the snapped overpass!
    [treeA, -8.4, -19.8, 1.08, 1.9, null],
    [treeB, 7.6, -21.2, 1.05, 0.4, null],
    [treeA, -12.6, -15.5, 0.95, 3.6, null],
    [treeB, 13.2, -16.8, 1.02, 5.1, null],
    [treeA, -0.6, -32.0, 1.18, 2.7, null],
    [treeB, -9.8, -34.2, 1.15, 0.9, null],
    [treeA, 7.8, -36.5, 1.12, 4.4, null],
    [treeC, 4.6, -24.5, 0.84, 1.1, null],
    [treeC, -7.2, -27.5, 0.88, 3.2, null],
    [treeB, -7.2, -45.5, 1.25, 1.7, null],
    [treeA, 6.2, -46.8, 1.22, 5.4, null],
    // Extra wild forest trees closing the far-left & far-right flanks behind overpass piers
    [treeA, -17.8, -21.5, 1.15, 1.2, null],
    [treeB, -21.2, -16.8, 1.05, 3.8, null],
    [treeA, -15.5, -27.2, 1.22, 0.6, null],
    [treeB, 17.5, -22.8, 1.12, 2.5, null],
    // Wild rooftop & broken-slab saplings (signature TLOU silhouette!)
    [treeC, -13.2, 3.5, 0.62, 0.5, 19.3],   // West Office rooftop
    [treeC, 15.8, 2.5, 0.58, 2.8, 15.4],    // East Collapse broken roof
    [treeC, -11.5, -14.2, 0.54, 1.9, 7.45], // Growing right out of cracked overpass deck!
    [treeC, 12.2, -13.8, 0.56, 4.2, 7.45],  // Growing on right overpass deck!
  ];

  for (const [proto, x, z, sc, ry, yOv] of treeSpecs) {
    if (!proto) continue;
    const inst = proto.clone();
    const y = yOv !== null ? yOv : groundHeightThree(x, z) - 0.08;
    inst.position.set(x, y, z);
    inst.rotation.set(0, ry, 0);
    inst.scale.setScalar(sc);
    scene.add(inst);
  }

  // 3. Instanced Woodland Ferns in damp shaded bases, curbs & tree roots (~150 rosettes)
  const addInstancedFerns = (proto, count, seedOffset) => {
    if (!proto) return;
    let fernMesh = null;
    proto.traverse((c) => { if (c.isMesh && !fernMesh) fernMesh = c; });
    if (!fernMesh) return;

    const depthMat = upgradeFoliageMaterial(fernMesh.material, sharedUniforms, {
      swayAmp: 0.06,
      swayFreq: 1.8,
      isVine: false,
      transStrength: 0.40,
    });

    const im = new InstancedMesh(fernMesh.geometry, fernMesh.material, count);
    im.castShadow = true;
    im.receiveShadow = true;
    im.customDepthMaterial = depthMat;

    const dummy = new Object3D();
    const frng = mulberry32(8800 + seedOffset);
    let placed = 0;
    let attempts = 0;
    while (placed < count && attempts < count * 8) {
      attempts++;
      // Bias toward damp curbs (|x| ~ 5.5..9.8), rubble edges, overpass pier bases & background grove
      const zone = frng();
      let x, z;
      if (zone < 0.45) {
        const side = frng() < 0.5 ? -1 : 1;
        x = side * (5.2 + frng() * 4.4);
        z = -18 + frng() * 40;
      } else if (zone < 0.72) {
        // Under overpass shade & pier footings
        x = (frng() - 0.5) * 20;
        z = -18.5 + (frng() - 0.5) * 9.5;
      } else {
        // Shaded wild grove beyond overpass
        x = (frng() - 0.5) * 20;
        z = -38 + frng() * 19;
      }
      if (isInsideBuilding(x, z, 0.35)) continue;
      const y = groundHeightThree(x, z);
      if (y < WATER_LEVEL + 0.04) continue;

      dummy.position.set(x, y - 0.03, z);
      dummy.rotation.set((frng() - 0.5) * 0.16, frng() * Math.PI * 2, (frng() - 0.5) * 0.16);
      const s = 0.55 + frng() * 0.72;
      dummy.scale.set(s, s * (0.85 + frng() * 0.35), s);
      dummy.updateMatrix();
      im.setMatrixAt(placed, dummy.matrix);
      placed++;
    }
    im.count = placed;
    im.instanceMatrix.needsUpdate = true;
    scene.add(im);
  };
  addInstancedFerns(fernA, 85, 1);
  addInstancedFerns(fernB, 75, 2);

  // 4. Instanced Wild Grass & Dry Weeds (~7,800 tufts rooted in cracks, curbs, rubble & grove!)
  const grassCount = 7800;
  const grassGeo = createGrassTuftGeometry();
  const grassMat = createGrassMaterial(sharedUniforms);
  const grassIM = new InstancedMesh(grassGeo, grassMat, grassCount);
  grassIM.castShadow = false; // Grass receives crisp building/tree shadows for huge FPS win!
  grassIM.receiveShadow = true;

  // Low-saturation realistic natural grass palette (zero neon green!)
  const grassPalette = [
    new Color('#4f5e35'), // muted olive
    new Color('#3c4c29'), // deep shaded moss green
    new Color('#776b43'), // dry straw yellow-brown
    new Color('#61663c'), // weathered meadow sage
    new Color('#8a794c'), // sun-bleached dry grass
    new Color('#454e2e'), // damp gutter grass
  ];

  const dummy = new Object3D();
  const col = new Color();
  let gPlaced = 0;
  let gTries = 0;

  while (gPlaced < grassCount && gTries < grassCount * 6) {
    gTries++;
    const rZone = rng();
    let x, z, scaleBias;

    if (rZone < 0.24) {
      // Foreground framing grass & curb weeds right in front of street camera (Z = +12..+24)
      const side = rng() < 0.5 ? -1 : 1;
      x = side * (2.6 + rng() * 6.8);
      z = 11.5 + rng() * 13.0;
      scaleBias = 0.95;
    } else if (rZone < 0.54) {
      // Curbs, sidewalk seams & building plinth edges along entire avenue
      const side = rng() < 0.5 ? -1 : 1;
      x = side * (4.6 + rng() * 5.2);
      z = -24 + rng() * 48;
      scaleBias = 1.05;
    } else if (rZone < 0.72) {
      // Sparse organic crack-tufts poking right out of fractured road asphalt (avoiding puddle!)
      x = (rng() - 0.5) * 11.2;
      z = -16 + rng() * 38;
      // Cluster along natural crack bands using trig mask so tufts look crack-rooted, not uniform carpet
      const crackBand = Math.sin(x * 1.45 + Math.sin(z * 0.65) * 1.6) * Math.cos(z * 0.92 - x * 0.4);
      if (Math.abs(crackBand) > 0.26) continue;
      scaleBias = 0.72;
    } else {
      // Dense reclaimed wild meadow & grove beyond the snapped overpass (Z = -18..-46)
      x = (rng() - 0.5) * 24;
      z = -46 + rng() * 29;
      scaleBias = 1.25;
    }

    if (isInsideBuilding(x, z, 0.25)) continue;
    const y = groundHeightThree(x, z);
    // Keep grass strictly out of the reflective puddle mirror center, framing its wet banks naturally!
    if (y < WATER_LEVEL + 0.048) continue;

    dummy.position.set(x, y - 0.02, z);
    dummy.rotation.set((rng() - 0.5) * 0.14, rng() * Math.PI * 2, (rng() - 0.5) * 0.14);
    const sXZ = (0.70 + rng() * 0.85) * scaleBias;
    const sY = (0.65 + rng() * 1.15) * scaleBias;
    dummy.scale.set(sXZ, sY, sXZ);
    dummy.updateMatrix();
    grassIM.setMatrixAt(gPlaced, dummy.matrix);

    // Damp curbs lean deeper moss; open sunlit road cracks lean drier straw/olive
    const baseCol = grassPalette[Math.floor(rng() * grassPalette.length)];
    col.copy(baseCol).offsetHSL((rng() - 0.5) * 0.03, (rng() - 0.5) * 0.05, (rng() - 0.5) * 0.06);
    grassIM.setColorAt(gPlaced, col);
    gPlaced++;
  }
  grassIM.count = gPlaced;
  grassIM.instanceMatrix.needsUpdate = true;
  if (grassIM.instanceColor) grassIM.instanceColor.needsUpdate = true;
  scene.add(grassIM);

  // 5. Instanced Concrete Gravel Pebbles & Cracked Debris (~1,500 stones)
  const pebbleCount = 1500;
  const pebbleMat = new MeshStandardMaterial({ color: 0x7a766d, roughness: 0.92, metalness: 0.0 });
  const pebbleIM = new InstancedMesh(createRubblePebbleGeometry(), pebbleMat, pebbleCount);
  pebbleIM.receiveShadow = true;
  let pPlaced = 0;
  for (let i = 0; i < pebbleCount * 3 && pPlaced < pebbleCount; i++) {
    const x = (rng() - 0.5) * 18.5;
    const z = -22 + rng() * 46;
    if (isInsideBuilding(x, z, 0.2)) continue;
    const y = groundHeightThree(x, z);
    if (y < WATER_LEVEL + 0.015) continue;
    dummy.position.set(x, y + 0.004, z);
    dummy.rotation.set(rng() * 3, rng() * 6, rng() * 3);
    const sc = 0.42 + rng() * 1.35;
    dummy.scale.set(sc * (0.8 + rng() * 0.5), sc * (0.55 + rng() * 0.5), sc * (0.8 + rng() * 0.5));
    dummy.updateMatrix();
    pebbleIM.setMatrixAt(pPlaced, dummy.matrix);
    const shade = 0.58 + rng() * 0.42;
    col.setRGB(shade * 0.95, shade * 0.93, shade * 0.87);
    pebbleIM.setColorAt(pPlaced, col);
    pPlaced++;
  }
  pebbleIM.count = pPlaced;
  pebbleIM.instanceMatrix.needsUpdate = true;
  if (pebbleIM.instanceColor) pebbleIM.instanceColor.needsUpdate = true;
  scene.add(pebbleIM);

  // 6. Instanced Fallen Dry Leaves along curbs, rubble & damp puddle edges (~2,200 leaves)
  const leafCount = 2200;
  const leafMat = new MeshStandardMaterial({ color: 0xffffff, roughness: 0.74, metalness: 0.0, side: DoubleSide });
  const leafIM = new InstancedMesh(createFallenLeafGeometry(), leafMat, leafCount);
  leafIM.receiveShadow = true;
  const leafCols = [new Color('#6d4d2c'), new Color('#583d24'), new Color('#7e6237'), new Color('#4d4628'), new Color('#3f2f1e')];
  let lPlaced = 0;
  for (let i = 0; i < leafCount * 3 && lPlaced < leafCount; i++) {
    const x = (rng() - 0.5) * 19;
    const z = -24 + rng() * 48;
    if (isInsideBuilding(x, z, 0.2)) continue;
    const y = groundHeightThree(x, z);
    if (y < WATER_LEVEL + 0.012) continue;
    dummy.position.set(x, y + 0.007, z);
    dummy.rotation.set((rng() - 0.5) * 0.22, rng() * Math.PI * 2, (rng() - 0.5) * 0.22);
    const sc = 0.48 + rng() * 0.62;
    dummy.scale.setScalar(sc);
    dummy.updateMatrix();
    leafIM.setMatrixAt(lPlaced, dummy.matrix);
    col.copy(leafCols[Math.floor(rng() * leafCols.length)]);
    if (y < WATER_LEVEL + 0.14) col.multiplyScalar(0.55); // Damp darkened leaves right around puddle rim!
    leafIM.setColorAt(lPlaced, col);
    lPlaced++;
  }
  leafIM.count = lPlaced;
  leafIM.instanceMatrix.needsUpdate = true;
  if (leafIM.instanceColor) leafIM.instanceColor.needsUpdate = true;
  scene.add(leafIM);

  // 7. Sunlit Floating Dust Motes & Plant Fluff
  scene.add(createDustMotes(sharedUniforms));

  return { grassCount: gPlaced, pebbleCount: pPlaced, leafCount: lPlaced, mirrorSkip: [pebbleIM, leafIM] };
}
