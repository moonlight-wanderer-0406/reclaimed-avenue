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

  // Rich post-rain sky: deep cool cerulean-slate zenith -> misty teal-blue -> warm golden-amber horizon
  vec3 zenithCol = mix(vec3(0.08, 0.21, 0.39), vec3(0.06, 0.13, 0.25), golden);
  vec3 midSkyCol = mix(vec3(0.24, 0.39, 0.52), vec3(0.26, 0.31, 0.40), golden);
  vec3 horizCol = mix(vec3(0.56, 0.60, 0.58), vec3(0.76, 0.54, 0.36), golden);
  vec3 groundCol = vec3(0.07, 0.09, 0.07);

  float hT = pow(1.0 - max(elev, 0.0), 5.2);
  vec3 sky = mix(zenithCol, midSkyCol, smoothstep(0.55, 0.05, max(elev, 0.0)));
  sky = mix(sky, horizCol, clamp(hT * (0.68 + 0.18 * uHaze), 0.0, 0.88));

  // Physically restrained Mie solar scattering & warm golden horizon band near sun
  float mu = max(dot(dir, sun), 0.0);
  vec3 mieCol = mix(vec3(0.95, 0.78, 0.54), vec3(1.0, 0.56, 0.24), golden);
  sky += mieCol * pow(mu, 5.0) * (0.30 + 0.24 * golden);
  sky += mieCol * pow(mu, 42.0) * 0.48;
  float sunDisc = smoothstep(0.9990, 0.9997, mu);
  sky += vec3(2.2, 1.6, 1.0) * sunDisc;

  // Sculptural post-rain broken cumulus clouds visible cleanly down to street-canyon gap!
  if (elev > 0.01) {
    vec2 cloudUV = dir.xz / (elev + 0.18) * 1.05 + vec2(uTime * 0.004, -uTime * 0.002);
    float c1 = fbm(cloudUV);
    float c2 = fbm(cloudUV * 2.3 + vec2(4.1, -2.3));
    float density = smoothstep(0.40, 0.72, c1 * 0.65 + c2 * 0.40);
    density *= smoothstep(0.015, 0.085, elev) * (1.0 - smoothstep(0.78, 0.99, elev) * 0.2);

    vec2 sunOff = sun.xz / max(sun.y + 0.22, 0.22) * 0.18;
    float cSun = fbm(cloudUV + sunOff);
    float lit = clamp(0.48 + (c1 - cSun) * 3.2, 0.10, 1.0);

    vec3 cloudShadow = mix(vec3(0.11, 0.16, 0.24), vec3(0.14, 0.13, 0.18), golden);
    vec3 cloudLight = mix(vec3(0.92, 0.85, 0.72), vec3(1.0, 0.70, 0.40), golden);
    vec3 cloudCol = mix(cloudShadow, cloudLight, lit);
    cloudCol += mieCol * pow(mu, 4.0) * (1.0 - density * 0.45) * 0.58;
    sky = mix(sky, cloudCol, density * 0.92);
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
