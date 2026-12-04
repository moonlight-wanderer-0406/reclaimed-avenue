import { BackSide, Mesh, ShaderMaterial, SphereGeometry, Vector3 } from 'three';

const SKY_VERT = /* glsl */ `
varying vec3 vWorldDir;
void main() {
  vWorldDir = position;
  vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
  gl_Position = projectionMatrix * mvPosition;
}
`;

const SKY_FRAG = /* glsl */ `
uniform vec3 uSunDir;
uniform float uTime;
uniform float uHaze;
varying vec3 vWorldDir;

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float noise2(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  float a = hash21(i);
  float b = hash21(i + vec2(1.0, 0.0));
  float c = hash21(i + vec2(0.0, 1.0));
  float d = hash21(i + vec2(1.0, 1.0));
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float fbm(vec2 p) {
  float v = 0.0;
  float a = 0.52;
  mat2 rot = mat2(0.80, 0.60, -0.60, 0.80);
  for (int i = 0; i < 5; i++) {
    v += a * noise2(p);
    p = rot * p * 2.04 + vec2(13.1, 7.7);
    a *= 0.48;
  }
  return v;
}

void main() {
  vec3 dir = normalize(vWorldDir);
  vec3 sun = normalize(uSunDir);
  float elev = clamp(dir.y, -0.25, 1.0);
  float sunY = clamp(sun.y, 0.06, 0.65);
  float golden = 1.0 - smoothstep(0.09, 0.40, sunY);

  // Rich post-rain sky: deep cool cerulean-slate zenith -> crisp blue-grey mid sky -> golden horizon
  vec3 zenithCol = mix(vec3(0.06, 0.18, 0.38), vec3(0.05, 0.11, 0.24), golden);
  vec3 midSkyCol = mix(vec3(0.20, 0.36, 0.52), vec3(0.23, 0.28, 0.39), golden);
  vec3 horizCol = mix(vec3(0.54, 0.58, 0.56), vec3(0.76, 0.53, 0.34), golden);
  vec3 groundCol = vec3(0.06, 0.08, 0.06);

  float hT = pow(1.0 - max(elev, 0.0), 5.8);
  vec3 sky = mix(zenithCol, midSkyCol, smoothstep(0.52, 0.04, max(elev, 0.0)));
  sky = mix(sky, horizCol, clamp(hT * (0.64 + 0.18 * uHaze), 0.0, 0.86));

  // Physically restrained Mie solar scattering & warm golden horizon band near sun
  float mu = max(dot(dir, sun), 0.0);
  vec3 mieCol = mix(vec3(0.96, 0.78, 0.52), vec3(1.0, 0.54, 0.22), golden);
  sky += mieCol * pow(mu, 5.5) * (0.28 + 0.24 * golden);
  sky += mieCol * pow(mu, 44.0) * 0.45;
  float sunDisc = smoothstep(0.9990, 0.9997, mu);
  sky += vec3(2.2, 1.55, 0.95) * sunDisc;

  // Sculptural post-rain broken cumulus clouds with crisp blue-slate windows visible in sky & puddle mirror!
  if (elev > 0.01) {
    vec2 cloudUV = dir.xz / (elev + 0.15) * 1.15 + vec2(uTime * 0.004, -uTime * 0.002);
    float c1 = fbm(cloudUV);
    float c2 = fbm(cloudUV * 2.4 + vec2(4.1, -2.3));
    float density = smoothstep(0.45, 0.74, c1 * 0.64 + c2 * 0.42);
    density *= smoothstep(0.012, 0.075, elev) * (1.0 - smoothstep(0.80, 0.99, elev) * 0.18);

    vec2 sunOff = sun.xz / max(sun.y + 0.20, 0.20) * 0.19;
    float cSun = fbm(cloudUV + sunOff);
    float lit = clamp(0.42 + (c1 - cSun) * 3.8, 0.08, 1.0);

    vec3 cloudShadow = mix(vec3(0.09, 0.14, 0.22), vec3(0.13, 0.12, 0.17), golden);
    vec3 cloudLight = mix(vec3(0.95, 0.87, 0.72), vec3(1.0, 0.68, 0.36), golden);
    vec3 cloudCol = mix(cloudShadow, cloudLight, lit);
    cloudCol += mieCol * pow(mu, 4.0) * (1.0 - density * 0.45) * 0.62;
    sky = mix(sky, cloudCol, density * 0.94);
  }

  // Subtle horizon aerial blend & below-horizon earth bounce for IBL
  sky = mix(sky, horizCol * 0.84, smoothstep(0.04, -0.02, elev) * clamp(0.45 * uHaze, 0.18, 0.75));
  if (elev < 0.0) {
    sky = mix(horizCol * 0.35, groundCol, smoothstep(0.0, -0.25, elev));
  }

  gl_FragColor = vec4(sky, 1.0);
}
`;

export function createAtmosphericSky() {
  const material = new ShaderMaterial({
    uniforms: {
      uSunDir: { value: new Vector3(-0.39, 0.31, -0.87).normalize() },
      uTime: { value: 0 },
      uHaze: { value: 1.0 },
    },
    vertexShader: SKY_VERT,
    fragmentShader: SKY_FRAG,
    side: BackSide,
    depthWrite: false,
    fog: false,
  });
  const mesh = new Mesh(new SphereGeometry(220, 40, 20), material);
  mesh.frustumCulled = false;
  mesh.renderOrder = -20;
  return mesh;
}
