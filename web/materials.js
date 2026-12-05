import { Color, DoubleSide, FrontSide, MeshDepthMaterial, RGBADepthPacking } from 'three';
import { WATER_LEVEL } from './terrain.js';
import { MATERIAL_TEXTURE_SPEC } from './textures.js';

export const LIGHTMAPPED_MESHES = new Set([
  'Terrain_Street',
  'Bldg_WestOffice',
  'Bldg_EastCollapse',
  'Struct_Overpass',
  'Bldg_EastAnnexWall',
  'Bldg_NorthTowerL',
  'Bldg_NorthTowerR',
  'Bldg_FarBackdrop',
  'Street_Curbs',
  'Props_Street',
  'Hero_Rubble_Baked',
]);

/**
 * Safely chain multiple onBeforeCompile hooks (e.g. CSM + wetness or CSM + foliage wind)
 * without clobbering either hook or shader cache key.
 */
export function chainOnBeforeCompile(mat, hookFn, keySuffix) {
  const prev = mat.onBeforeCompile;
  const prevKey = mat.customProgramCacheKey;
  mat.onBeforeCompile = (shader, renderer) => {
    if (prev) prev.call(mat, shader, renderer);
    hookFn(shader, renderer);
  };
  if (keySuffix) {
    mat.customProgramCacheKey = () => `${prevKey ? prevKey.call(mat) : ''}_${keySuffix}`;
  }
}

export function attachCsmToMaterial(csm, mat) {
  if (!csm || !mat || mat.userData.__csmBound) return;
  const prev = mat.onBeforeCompile;
  const prevKey = mat.customProgramCacheKey;
  csm.setupMaterial(mat);
  const csmHook = mat.onBeforeCompile;
  mat.onBeforeCompile = (shader, renderer) => {
    csmHook.call(mat, shader, renderer);
    if (prev) prev.call(mat, shader, renderer);
  };
  mat.customProgramCacheKey = () => `csm_${prevKey ? prevKey.call(mat) : ''}`;
  mat.userData.__csmBound = true;
}

/**
 * Bind streamed 2K/1K KTX2 or WebP textures onto any glTF material using MATERIAL_TEXTURE_SPEC.
 * Enforces explicit UV channel separation: UV0 (TEXCOORD_0) for ORM/AO/Albedo/Normal,
 * UV1 (TEXCOORD_1) strictly for Cycles Baked Lightmap!
 */
export async function bindStreamedMaterialTextures(mat, texBank, hasVertexColor = false) {
  if (!mat || mat.userData.__texBound) return;
  const spec = MATERIAL_TEXTURE_SPEC[mat.name];
  if (!spec) return;

  const rep = Boolean(spec.repeat);
  const uvr = spec.uvRepeat || 1.0;

  const jobs = [
    spec.map ? texBank.loadMap(spec.map, { isSRGB: true, repeat: rep, uvRepeat: uvr }) : Promise.resolve(null),
    spec.normalMap ? texBank.loadMap(spec.normalMap, { isSRGB: false, repeat: rep, uvRepeat: uvr }) : Promise.resolve(null),
    spec.ormMap ? texBank.loadMap(spec.ormMap, { isSRGB: false, repeat: rep, uvRepeat: uvr }) : Promise.resolve(null),
    spec.heightMap ? texBank.loadMap(spec.heightMap, { isSRGB: false, repeat: rep, uvRepeat: uvr }) : Promise.resolve(null),
  ];

  const [mapTex, nrmTex, ormTex, heightTex] = await Promise.all(jobs);

  if (mapTex) {
    mapTex.channel = 0;
    mat.map = mapTex;
  }
  if (nrmTex) {
    nrmTex.channel = 0;
    mat.normalMap = nrmTex;
    if (spec.normalScale) mat.normalScale.set(spec.normalScale, spec.normalScale);
  }
  if (ormTex) {
    // CRITICAL: ORM R=AO lives on TEXCOORD_0 (channel 0), NOT UV1 Lightmap!
    ormTex.channel = 0;
    mat.aoMap = ormTex;
    mat.aoMapIntensity = 0.85;
    mat.roughnessMap = ormTex;
    mat.metalnessMap = ormTex;
    mat.roughness = spec.roughMult ?? 1.0;
    mat.metalness = 1.0;
  } else if (spec.roughness !== undefined) {
    mat.roughness = spec.roughness;
    mat.metalness = 0.0;
  }

  if (spec.tint) {
    mat.color = new Color().setRGB(spec.tint[0], spec.tint[1], spec.tint[2]);
  } else {
    mat.color = new Color(0xffffff);
  }

  // Only enable vertexColors if the mesh geometry ACTUALLY carries a COLOR_0 attribute!
  mat.vertexColors = Boolean(spec.vcol && hasVertexColor);

  if (heightTex) {
    heightTex.channel = 0;
    mat.userData.heightMap = heightTex;
  }

  if (spec.isDecal) {
    mat.transparent = true;
    mat.depthWrite = false;
    mat.polygonOffset = true;
    mat.polygonOffsetFactor = -2;
    mat.polygonOffsetUnits = -2;
    mat.side = FrontSide;
  }

  mat.userData.__texBound = true;
  mat.needsUpdate = true;
}

/**
 * Bind external 2K textures, Cycles UV2 Indirect Lightmap, and Experiment #4 Wetness/Height-Lerp
 * across all architectural, decal, rubble, and terrain meshes.
 */
export async function upgradeArchitectureMaterials(root, texBank, options = {}) {
  const { giMode = 'baked', wetMode = 'porosity', lightmapTex = null, lmIntensity = 1.25 } = options;
  const lightmappedMats = new Set();
  const bindPromises = [];

  root.traverse((obj) => {
    if (!obj.isMesh) return;
    const grpName = obj.parent?.name || obj.name;
    const isTerrain = obj.name.startsWith('Terrain_Street') || grpName === 'Terrain_Street';
    const isWater = obj.name.startsWith('Water_Puddle') || grpName === 'Water_Puddle';
    const isDecalObj = obj.name.startsWith('Mesh_Decals') || grpName === 'Mesh_Decals';
    obj.castShadow = !isTerrain && !isWater && !isDecalObj;
    obj.receiveShadow = !isWater;
    if (isDecalObj) obj.renderOrder = 1;

    const hasUv1 = Boolean(obj.geometry.attributes.uv1);
    const hasVcol = Boolean(obj.geometry.attributes.color);
    const wantsLM = giMode === 'baked' && lightmapTex && hasUv1;
    const mats = Array.isArray(obj.material) ? obj.material : [obj.material];

    for (const mat of mats) {
      if (!mat) continue;
      bindPromises.push(bindStreamedMaterialTextures(mat, texBank, hasVcol));

      if (mat.name === 'M_Broken_Glass') {
        mat.transparent = true;
        mat.opacity = 0.44;
        mat.roughness = 0.14;
        mat.metalness = 0.14;
        mat.side = DoubleSide;
        mat.depthWrite = false;
        continue;
      }

      // Solid opaque geometry stays strictly FrontSide so underwater planar mirrorCamera is never blocked
      mat.side = FrontSide;

      if (wantsLM && mat.name !== 'M_Decal_Atlas') {
        lightmapTex.channel = 1;
        mat.lightMap = lightmapTex;
        mat.lightMapIntensity = lmIntensity;
        lightmappedMats.add(mat);
      }

      if (mat.name === 'M_Hero_Rubble') {
        // Warm subtle tone calibration so sculpted concrete boulders sit organically inside the asphalt
        mat.color = new Color().setRGB(0.84, 0.82, 0.78);
      }
    }
  });

  await Promise.all(bindPromises);

  // Inject Wetness Shader AFTER height maps are bound
  const wetBound = new Set();
  root.traverse((obj) => {
    if (!obj.isMesh) return;
    const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
    for (const mat of mats) {
      if (!mat || wetBound.has(mat)) continue;
      if (mat.name === 'M_Asphalt_Road' || mat.name === 'M_Concrete_Mossy') {
        wetBound.add(mat);
        injectWetnessShader(mat, wetMode);
      }
    }
  });

  return { lightmappedMats: [...lightmappedMats] };
}

function injectWetnessShader(mat, wetMode = 'porosity') {
  const usePorosity = wetMode === 'porosity' && Boolean(mat.userData.heightMap);
  const heightTex = mat.userData.heightMap || null;

  chainOnBeforeCompile(mat, (shader) => {
    if (usePorosity) {
      shader.uniforms.uHeightMap = { value: heightTex };
    }

    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', `#include <common>\nvarying vec3 vWorldPosWet;\nvarying vec2 vWetUv;`)
      .replace(
        '#include <worldpos_vertex>',
        `#include <worldpos_vertex>\nvWorldPosWet = (modelMatrix * vec4(transformed, 1.0)).xyz;\nvWetUv = uv;`
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
varying vec3 vWorldPosWet;
varying vec2 vWetUv;
${usePorosity ? 'uniform sampler2D uHeightMap;' : ''}
float wetHash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float wetNoise(vec2 p) {
  vec2 i = floor(p); vec2 f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(wetHash(i), wetHash(i + vec2(1.0, 0.0)), f.x),
             mix(wetHash(i + vec2(0.0, 1.0)), wetHash(i + vec2(1.0, 1.0)), f.x), f.y);
}
vec2 computeWetStages(vec3 wp, float microH) {
  float hAbove = wp.y - ${WATER_LEVEL.toFixed(4)};
  float n = wetNoise(wp.xz * 0.52) * 0.62 + wetNoise(wp.xz * 1.85) * 0.38;
  float inPuddleZone = smoothstep(13.5, 4.2, length(wp.xz - vec2(-0.6, 7.6)));
  // Stage 1: Capillary porous absorption band extending ~16cm above waterline
  float porosity = (1.0 - smoothstep(-0.01, 0.13 + n * 0.08, hAbove)) * inPuddleZone;
  float dampPatch = smoothstep(0.62, 0.84, n) * (1.0 - smoothstep(0.02, 0.20, hAbove)) * 0.42;
  porosity = clamp(max(porosity, dampPatch), 0.0, 1.0);
  // Stage 2: Height-Lerp capillary water film STRICTLY inside deep cracks/troughs (microH < 0.34), never flat bright rings!
  float poolZone = (1.0 - smoothstep(-0.005, 0.095 + n * 0.04, hAbove)) * inPuddleZone;
  float inCrack = smoothstep(0.36, 0.12, microH);
  float waterFilm = clamp(inCrack * poolZone * 0.95, 0.0, 1.0);
  return vec2(porosity, waterFilm);
}`
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
float wetMicroH = ${usePorosity ? 'texture2D(uHeightMap, vWetUv).r' : '0.5'};
vec2 wetSt = computeWetStages(vWorldPosWet, wetMicroH);
float wetPorosity = wetSt.x;
float wetFilm = ${usePorosity ? 'wetSt.y' : '0.0'};
float siltRim = (1.0 - smoothstep(0.0, 0.065, vWorldPosWet.y - ${WATER_LEVEL.toFixed(4)})) * wetPorosity;
${usePorosity
    ? `// Lagarde 2-stage porosity darkening: wet pores deepen internal absorption into dark charcoal-umber
diffuseColor.rgb = mix(diffuseColor.rgb, pow(max(diffuseColor.rgb, vec3(0.001)), vec3(1.42)) * 0.48, wetPorosity * 0.85);
diffuseColor.rgb *= mix(1.0, 0.55, wetFilm);
diffuseColor.rgb = mix(diffuseColor.rgb, diffuseColor.rgb * vec3(0.72, 0.70, 0.62), siltRim * 0.42);`
    : `diffuseColor.rgb *= mix(1.0, 0.28, wetPorosity);
diffuseColor.rgb = mix(diffuseColor.rgb, diffuseColor.rgb * vec3(0.72, 0.70, 0.62), siltRim * 0.48);`}`
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
float wetMicroHR = ${usePorosity ? 'texture2D(uHeightMap, vWetUv).r' : '0.5'};
vec2 wetStR = computeWetStages(vWorldPosWet, wetMicroHR);
float microGrit = wetNoise(vWorldPosWet.xz * 8.5);
${usePorosity
    ? `// Stage 1 damp raised grit stays textured (0.46-0.62, zero milky PMREM ring); Stage 2 deep cracks glint wet (0.20-0.26)!
float dampR = mix(roughnessFactor, 0.46 + microGrit * 0.16, wetStR.x * 0.76);
roughnessFactor = mix(dampR, 0.20 + microGrit * 0.06, wetStR.y * 0.85);`
    : `roughnessFactor = mix(roughnessFactor, 0.50 + microGrit * 0.16, wetStR.x * 0.78);`}`
      );

    if (usePorosity) {
      shader.fragmentShader = shader.fragmentShader.replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
float wetMicroHN = texture2D(uHeightMap, vWetUv).r;
vec2 wetStN = computeWetStages(vWorldPosWet, wetMicroHN);
// Capillary water pooling strictly inside deep asphalt cracks softens micro-roughness gently
normal = normalize(mix(normal, nonPerturbedNormal, wetStN.y * 0.65));`
      );
    }
  }, `wet_${usePorosity ? 'porosity_v2' : 'linear_v1'}`);
}

export function upgradeFoliageMaterial(mat, sharedUniforms, options = {}) {
  if (mat.userData.__foliageDepthMat) return mat.userData.__foliageDepthMat;
  const { swayAmp = 0.09, swayFreq = 1.6, isVine = false, transStrength = 0.42 } = options;

  mat.transparent = false;
  mat.depthWrite = true;
  mat.alphaTest = 0.36;
  mat.side = DoubleSide;

  chainOnBeforeCompile(mat, (shader) => {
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
vec3 viewDirW = normalize(cameraPosition - vFolWorldPos);
float backLit = pow(clamp(dot(viewDirW, -normalize(uSunDir)), 0.0, 1.0), 3.2);
float sunLift = smoothstep(0.05, 0.25, uSunDir.y);
reflectedLight.directDiffuse += diffuseColor.rgb * uSunColor * backLit * ${transStrength.toFixed(2)} * sunLift;`
      );
  }, `foliage_sway_${isVine ? 'vine' : 'tree'}_${swayAmp}`);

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
  mat.userData.__foliageDepthMat = depthMat;
  return depthMat;
}
