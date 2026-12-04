import {
  AdditiveBlending, BufferAttribute, BufferGeometry, DoubleSide,
  Mesh, ShaderMaterial, Vector3,
} from 'three';

const BEAM_VERT = /* glsl */ `
attribute vec3 aAnchor;
attribute vec3 aParams; // width, length, seed
varying vec2 vUv;
varying float vFade;
varying float vSeed;

uniform vec3 uSunDir;

void main() {
  vUv = uv;
  vSeed = aParams.z;

  // Ray points opposite uSunDir (streaming downward from the sun through building/bridge gaps)
  vec3 rayDir = -normalize(uSunDir);
  vec3 toCam = normalize(cameraPosition - aAnchor);
  vec3 side = normalize(cross(rayDir, toCam) + vec3(1e-4, 0.0, 0.0));

  float along = uv.y;                // 0 at upper aperture -> 1 down into street canyon
  float across = (uv.x - 0.5) * 2.0; // -1 .. +1 across beam width
  float spread = mix(0.65, 1.45, along);
  vec3 worldPos = aAnchor + rayDir * (along * aParams.y) + side * (across * aParams.x * 0.5 * spread);

  // Fade gently when camera is nearly parallel to beam or too close (prevents harsh card edges)
  float camDist = length(cameraPosition - worldPos);
  float viewFade = 1.0 - pow(abs(dot(rayDir, toCam)), 3.0);
  vFade = smoothstep(3.5, 11.0, camDist) * clamp(viewFade, 0.15, 1.0);

  gl_Position = projectionMatrix * viewMatrix * vec4(worldPos, 1.0);
}
`;

const BEAM_FRAG = /* glsl */ `
uniform float uTime;
uniform vec3 uSunColor;
uniform float uHaze;

varying vec2 vUv;
varying float vFade;
varying float vSeed;

void main() {
  // Soft gaussian cross-section and smooth entry/exit fade along ray length
  float radial = exp(-pow((vUv.x - 0.5) * 2.55, 2.0));
  float lengthEnv = smoothstep(0.0, 0.22, vUv.y) * pow(1.0 - vUv.y, 1.65);

  // Subtle internal dust-mote atmospheric shimmer along the shaft
  float motes = 0.84 + 0.16 * sin(vUv.x * 9.0 + vUv.y * 5.0 - uTime * 0.28 + vSeed * 6.28);
  float alpha = radial * lengthEnv * vFade * motes * (0.048 + 0.030 * clamp(uHaze, 0.4, 1.8));
  if (alpha < 0.002) discard;

  gl_FragColor = vec4(uSunColor * 1.1, alpha);
}
`;

/**
 * Single-draw-call subtle volumetric afternoon sun-shafts cutting through the broken overpass
 * and upper ruined building gaps, dynamically aligned with uSunDir.
 */
export function createSunBeams(sharedUniforms) {
  // Upper-aperture anchor points (Three.js world space) + [width, length, seed]
  const beams = [
    { anchor: [-2.8, 12.2, -13.5], width: 5.8, length: 24.0, seed: 0.12 }, // Through snapped overpass gap!
    { anchor: [2.4, 11.4, -12.0],  width: 4.8, length: 22.0, seed: 0.41 }, // Across collapsed overpass ramp
    { anchor: [-6.5, 13.8, 1.5],   width: 5.2, length: 25.0, seed: 0.68 }, // Past West Office broken corner
    { anchor: [-1.5, 14.5, -25.5], width: 6.4, length: 26.0, seed: 0.91 }, // Illuminating the wild deer clearing!
  ];

  const pos = [];
  const uvs = [];
  const anchors = [];
  const params = [];
  const idx = [];

  for (let i = 0; i < beams.length; i++) {
    const b = beams[i];
    const base = i * 4;
    const quadUV = [[0, 0], [1, 0], [1, 1], [0, 1]];
    for (const [u, v] of quadUV) {
      pos.push(b.anchor[0], b.anchor[1], b.anchor[2]);
      uvs.push(u, v);
      anchors.push(b.anchor[0], b.anchor[1], b.anchor[2]);
      params.push(b.width, b.length, b.seed);
    }
    idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }

  const geo = new BufferGeometry();
  geo.setAttribute('position', new BufferAttribute(new Float32Array(pos), 3));
  geo.setAttribute('uv', new BufferAttribute(new Float32Array(uvs), 2));
  geo.setAttribute('aAnchor', new BufferAttribute(new Float32Array(anchors), 3));
  geo.setAttribute('aParams', new BufferAttribute(new Float32Array(params), 3));
  geo.setIndex(idx);

  const mat = new ShaderMaterial({
    uniforms: {
      uTime: sharedUniforms.uTime,
      uSunDir: sharedUniforms.uSunDir,
      uSunColor: sharedUniforms.uSunColor,
      uHaze: { value: 1.0 },
    },
    vertexShader: BEAM_VERT,
    fragmentShader: BEAM_FRAG,
    transparent: true,
    depthWrite: false,
    blending: AdditiveBlending,
    side: DoubleSide,
  });

  const mesh = new Mesh(geo, mat);
  mesh.frustumCulled = false;
  mesh.renderOrder = 5;
  return mesh;
}
