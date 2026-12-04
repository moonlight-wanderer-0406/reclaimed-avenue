import { DoubleSide, FrontSide, MeshDepthMaterial, RGBADepthPacking } from 'three';
import { WATER_LEVEL } from './terrain.js';

/**
 * Inject physically-grounded world-space wetness rim around puddles and damp shaded areas
 * on asphalt & mossy concrete surfaces, plus asynchronous wind sway & backlit translucency on foliage.
 */
export function upgradeArchitectureMaterials(root, sharedUniforms, maxAniso = 8) {
  root.traverse((obj) => {
    if (!obj.isMesh) return;
    obj.castShadow = obj.name !== 'Terrain_Street' && obj.name !== 'Water_Puddle';
    obj.receiveShadow = true;

    const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
    for (const mat of mats) {
      if (!mat) continue;
      for (const tex of [mat.map, mat.normalMap, mat.roughnessMap, mat.metalnessMap, mat.aoMap]) {
        if (tex) tex.anisotropy = maxAniso;
      }

      if (mat.name === 'M_Broken_Glass') {
        mat.transparent = true;
        mat.opacity = 0.44;
        mat.roughness = 0.16;
        mat.metalness = 0.12;
        mat.side = DoubleSide;
        mat.depthWrite = false;
        continue;
      }

      // Enforce FrontSide on solid architecture & terrain so underwater mirrorCamera is NEVER blocked by terrain underside!
      mat.side = FrontSide;

      if (mat.name === 'M_Asphalt_Road' || mat.name === 'M_Concrete_Mossy') {
        injectWetnessShader(mat);
      }
    }
  });
}

function injectWetnessShader(mat) {
  mat.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', `#include <common>\nvarying vec3 vWorldPosWet;`)
      .replace(
        '#include <worldpos_vertex>',
        `#include <worldpos_vertex>\nvWorldPosWet = (modelMatrix * vec4(transformed, 1.0)).xyz;`
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
varying vec3 vWorldPosWet;
float wetHash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float wetNoise(vec2 p) {
  vec2 i = floor(p); vec2 f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(wetHash(i), wetHash(i + vec2(1.0, 0.0)), f.x),
             mix(wetHash(i + vec2(0.0, 1.0)), wetHash(i + vec2(1.0, 1.0)), f.x), f.y);
}
float computeWetness(vec3 wp) {
  float hAbove = wp.y - ${WATER_LEVEL.toFixed(4)};
  float n = wetNoise(wp.xz * 0.55) * 0.65 + wetNoise(wp.xz * 1.85) * 0.35;
  float inPuddleZone = smoothstep(14.5, 4.5, length(wp.xz - vec2(-0.5, 7.2)));
  float shoreWet = (1.0 - smoothstep(-0.01, 0.14 + n * 0.08, hAbove)) * inPuddleZone;
  float dampPatch = smoothstep(0.60, 0.82, n) * (1.0 - smoothstep(0.02, 0.22, hAbove)) * 0.45;
  return clamp(max(shoreWet, dampPatch), 0.0, 1.0);
}`
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
float wetFactor = computeWetness(vWorldPosWet);
float siltRim = (1.0 - smoothstep(0.0, 0.075, vWorldPosWet.y - ${WATER_LEVEL.toFixed(4)})) * wetFactor;
// Rain-soaked porous asphalt & dark silt rim turn rich dark charcoal-umber (zero pale grazing smear!)
diffuseColor.rgb *= mix(1.0, 0.22, wetFactor);
diffuseColor.rgb = mix(diffuseColor.rgb, diffuseColor.rgb * vec3(0.68, 0.66, 0.58), siltRim * 0.55);`
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
float wetR = computeWetness(vWorldPosWet);
float microGrit = wetNoise(vWorldPosWet.xz * 8.5);
// Keep damp asphalt textured & dark (roughness ~0.48-0.62) so only the actual puddle mirror reflects cleanly!
roughnessFactor = mix(roughnessFactor, 0.48 + microGrit * 0.16, wetR * 0.80);`
      );
  };
  mat.customProgramCacheKey = () => 'wetness_puddle_v1';
}

export function upgradeFoliageMaterial(mat, sharedUniforms, options = {}) {
  const { swayAmp = 0.09, swayFreq = 1.6, isVine = false, transStrength = 0.42 } = options;

  // Enforce MASK (cutout) over BLEND & RepeatWrapping for metric-tiled hanging vines!
  mat.transparent = false;
  mat.depthWrite = true;
  mat.alphaTest = 0.36;
  mat.side = DoubleSide;
  if (mat.map && isVine) {
    mat.map.wrapS = mat.map.wrapT = 1000; // THREE.RepeatWrapping
    mat.map.needsUpdate = true;
  }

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
varying vec3 vFolWorldPos;`
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
vec4 wpPre = modelMatrix * vec4(transformed, 1.0);
#ifdef USE_INSTANCING
  wpPre = modelMatrix * instanceMatrix * vec4(transformed, 1.0);
#endif
float phase = wpPre.x * 0.47 + wpPre.z * 0.39 + wpPre.y * 0.23;
float gust = sin(uTime * ${swayFreq.toFixed(2)} + phase) * 0.68 + sin(uTime * ${(swayFreq * 2.17).toFixed(2)} + phase * 1.9) * 0.32;
float swayWeight = ${isVine ? 'pow(clamp(1.0 - uv.y * 0.25, 0.0, 1.0), 1.45)' : 'clamp((position.y - 0.15) * 0.32, 0.0, 1.0)'};
float amp = ${swayAmp.toFixed(3)} * uWind * swayWeight;
transformed.x += gust * amp;
transformed.z += cos(uTime * ${(swayFreq * 0.85).toFixed(2)} + phase * 1.3) * amp * 0.65;
vec4 folWpOut = modelMatrix * vec4(transformed, 1.0);
#ifdef USE_INSTANCING
  folWpOut = modelMatrix * instanceMatrix * vec4(transformed, 1.0);
#endif
vFolWorldPos = folWpOut.xyz;`
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
uniform vec3 uSunDir;
uniform vec3 uSunColor;
varying vec3 vFolWorldPos;`
      )
      .replace(
        '#include <lights_fragment_end>',
        `#include <lights_fragment_end>
// Subtle physically-inspired foliage backlit translucency toward afternoon sun
vec3 viewDirW = normalize(cameraPosition - vFolWorldPos);
float backLit = pow(clamp(dot(viewDirW, -normalize(uSunDir)), 0.0, 1.0), 3.2);
float sunLift = smoothstep(0.05, 0.25, uSunDir.y);
reflectedLight.directDiffuse += diffuseColor.rgb * uSunColor * backLit * ${transStrength.toFixed(2)} * sunLift;`
      );
  };
  mat.customProgramCacheKey = () => `foliage_sway_${isVine ? 'vine' : 'tree'}_${swayAmp}`;

  // Matching animated depth material so canopy & vine shadows move identically with wind!
  const depthMat = new MeshDepthMaterial({
    depthPacking: RGBADepthPacking,
    alphaMap: mat.map,
    map: mat.map,
    alphaTest: 0.38,
    side: DoubleSide,
  });
  depthMat.onBeforeCompile = (shader) => {
    shader.uniforms.uTime = sharedUniforms.uTime;
    shader.uniforms.uWind = sharedUniforms.uWind;
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', `#include <common>\nuniform float uTime;\nuniform float uWind;`)
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
vec4 wpPre = modelMatrix * vec4(transformed, 1.0);
#ifdef USE_INSTANCING
  wpPre = modelMatrix * instanceMatrix * vec4(transformed, 1.0);
#endif
float phase = wpPre.x * 0.47 + wpPre.z * 0.39 + wpPre.y * 0.23;
float gust = sin(uTime * ${swayFreq.toFixed(2)} + phase) * 0.68 + sin(uTime * ${(swayFreq * 2.17).toFixed(2)} + phase * 1.9) * 0.32;
float swayWeight = ${isVine ? 'pow(clamp(1.0 - uv.y * 0.25, 0.0, 1.0), 1.45)' : 'clamp((position.y - 0.15) * 0.32, 0.0, 1.0)'};
float amp = ${swayAmp.toFixed(3)} * uWind * swayWeight;
transformed.x += gust * amp;
transformed.z += cos(uTime * ${(swayFreq * 0.85).toFixed(2)} + phase * 1.3) * amp * 0.65;`
      );
  };
  return depthMat;
}
