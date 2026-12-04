import { DoubleSide, Matrix4, RepeatWrapping, ShaderMaterial, TextureLoader, Vector3 } from 'three';
import rippleUrlA from '../textures/T_Water_Ripple_A.png';
import rippleUrlB from '../textures/T_Water_Ripple_B.png';
import { WATER_LEVEL } from './terrain.js';

const PUDDLE_VERT = /* glsl */ `
varying vec3 vWorldPos;
varying vec4 vMirrorCoord;

uniform mat4 uMirrorMatrix;

void main() {
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorldPos = wp.xyz;
  vMirrorCoord = uMirrorMatrix * wp;
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

const PUDDLE_FRAG = /* glsl */ `
uniform sampler2D uReflection;
uniform sampler2D uRippleA;
uniform sampler2D uRippleB;
uniform float uTime;
uniform float uWind;
uniform vec3 uSunDir;
uniform vec3 uSunColor;
uniform vec3 uFogColor;
uniform float uFogDensity;

varying vec3 vWorldPos;
varying vec4 vMirrorCoord;

float puddleDepth(vec2 xz) {
  float x = xz.x;
  float y = -xz.y;
  float dx1 = (x + 0.75) / 3.75;
  float dy1 = (y + 8.4) / 6.15;
  float ang1 = atan(dy1, dx1);
  float warp1 = 1.0 + 0.18 * sin(ang1 * 2.0 + 0.7) + 0.11 * cos(ang1 * 3.0 - 1.1) + 0.07 * sin(ang1 * 5.0);
  float r1 = length(vec2(dx1, dy1)) / warp1;
  float b1 = r1 < 1.0 ? 0.255 * pow(max(0.0, 1.0 - r1 * r1), 1.45) : 0.0;

  float r2 = length(vec2((x - 2.35) / 1.85, (y + 3.4) / 2.65));
  float b2 = r2 < 1.0 ? 0.175 * pow(max(0.0, 1.0 - r2 * r2), 1.4) : 0.0;

  float undul = 0.055 * sin(y * 0.14 + 0.4) + 0.035 * cos(x * 0.28 - y * 0.09);
  float crown = 0.04 * (1.0 - clamp((x / 6.2) * (x / 6.2), 0.0, 1.0));
  float gH = crown + undul - b1 - b2;
  return max(0.0, ${WATER_LEVEL.toFixed(4)} - gH);
}

void main() {
  float depth = puddleDepth(vWorldPos.xz);
  float edgeAlpha = smoothstep(0.002, 0.026, depth);
  if (edgeAlpha < 0.01) discard;

  vec3 viewVec = cameraPosition - vWorldPos;
  float dist = length(viewVec);
  vec3 V = viewVec / max(dist, 0.001);

  // Subtle realistic wind-driven capillary ripples (kept calm enough for crisp building & cloud reflections!)
  float rippleScale = (0.010 + 0.014 * clamp(uWind, 0.0, 2.2)) * smoothstep(0.004, 0.055, depth);
  float distFade = 1.0 - smoothstep(14.0, 42.0, dist) * 0.65;
  vec2 uvA = vWorldPos.xz * 0.48 + vec2(uTime * 0.038, uTime * 0.022) * (0.35 + 0.65 * uWind);
  vec2 uvB = vWorldPos.xz * 0.88 + vec2(-uTime * 0.026, uTime * 0.044) * (0.35 + 0.65 * uWind);
  vec3 nA = texture2D(uRippleA, uvA).xyz * 2.0 - 1.0;
  vec3 nB = texture2D(uRippleB, uvB).xyz * 2.0 - 1.0;
  vec2 slope = (nA.xy + nB.xy * 0.65) * rippleScale * distFade;
  vec3 N = normalize(vec3(slope.x, 1.0, slope.y));

  // Project onto mirrored planar reflection texture (linear HDR render target!)
  vec2 reflUV = vMirrorCoord.xy / max(vMirrorCoord.w, 0.0001) * 0.5 + 0.5;
  reflUV += N.xz * (0.08 + 0.05 * clamp(uWind, 0.0, 2.0));
  reflUV = clamp(reflUV, vec2(0.003), vec2(0.997));
  vec3 reflColor = texture2D(uReflection, reflUV).rgb;

  // Murky rainwater absorption over dark wet sunken asphalt bed (linear values!)
  vec3 shallowBed = vec3(0.026, 0.028, 0.022);
  vec3 murkyWater = vec3(0.014, 0.019, 0.015);
  float absorb = 1.0 - exp(-depth * 18.0);
  vec3 bodyCol = mix(shallowBed, murkyWater, absorb);

  // Physical Schlick Fresnel: murky dark water straight down, vivid building & cloud mirror at street angles!
  float NdotV = clamp(dot(N, V), 0.0, 1.0);
  float fresnel = 0.06 + 0.94 * pow(1.0 - NdotV, 3.6);
  float reflStrength = clamp(fresnel * 0.94 + 0.10, 0.12, 0.96);

  // Crisp golden afternoon sun specular shimmer on ripples
  vec3 L = normalize(uSunDir);
  vec3 H = normalize(L + V);
  float spec = pow(max(dot(N, H), 0.0), 260.0) * 1.15 + pow(max(dot(N, H), 0.0), 42.0) * 0.08;
  vec3 col = mix(bodyCol, reflColor * 0.94, reflStrength) + uSunColor * spec * (0.4 + 0.6 * fresnel);

  // Linear exponential distance fog matching scene.fog
  float fogF = 1.0 - exp(-pow(dist * uFogDensity, 2.0));
  col = mix(col, uFogColor, clamp(fogF, 0.0, 1.0));

  gl_FragColor = vec4(col, edgeAlpha * 0.98);
}
`;

export function createPuddleMaterial(reflectionTexture) {
  const loader = new TextureLoader();
  const ripA = loader.load(rippleUrlA);
  const ripB = loader.load(rippleUrlB);
  ripA.wrapS = ripA.wrapT = RepeatWrapping;
  ripB.wrapS = ripB.wrapT = RepeatWrapping;

  return new ShaderMaterial({
    uniforms: {
      uReflection: { value: reflectionTexture },
      uRippleA: { value: ripA },
      uRippleB: { value: ripB },
      uMirrorMatrix: { value: new Matrix4() },
      uTime: { value: 0 },
      uWind: { value: 1.0 },
      uSunDir: { value: new Vector3(-0.39, 0.31, -0.87).normalize() },
      uSunColor: { value: new Vector3(1.0, 0.78, 0.52) },
      uFogColor: { value: new Vector3(0.24, 0.27, 0.27) },
      uFogDensity: { value: 0.0102 },
    },
    vertexShader: PUDDLE_VERT,
    fragmentShader: PUDDLE_FRAG,
    transparent: true,
    depthWrite: false,
    side: DoubleSide,
  });
}
