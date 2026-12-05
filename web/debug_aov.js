import {
  Color, DoubleSide, FrontSide, MeshBasicMaterial, ShaderMaterial, Vector2, Vector3,
} from 'three';

/**
 * Non-destructive AOV Diagnostic Renderer (`?debug=beauty|albedo|roughness|normal|ao|lightmap|csm`).
 * Swaps mesh materials temporarily to inspect every PBR buffer and CSM cascade boundary cleanly.
 */
export function createAovDebugger(scene, options = {}) {
  const { getCsmBreaks = () => [12, 36, 95] } = options;
  const savedMaterials = new Map();
  const proxyCache = new Map();
  let activeMode = 'beauty';

  function makeAovMaterial(origMat, mode) {
    const cacheKey = `${origMat.uuid}|${mode}`;
    if (proxyCache.has(cacheKey)) return proxyCache.get(cacheKey);

    const side = origMat.side ?? FrontSide;
    const isCutout = (origMat.alphaTest || 0) > 0.01;
    const alphaTex = origMat.map || null;
    const alphaTest = isCutout ? origMat.alphaTest : 0.0;

    let mat;
    if (mode === 'albedo') {
      mat = new MeshBasicMaterial({
        color: origMat.color ? origMat.color.clone() : new Color(0xffffff),
        map: origMat.map || null,
        vertexColors: Boolean(origMat.vertexColors),
        alphaTest,
        transparent: Boolean(origMat.transparent && !isCutout),
        opacity: origMat.opacity ?? 1.0,
        side,
        fog: false,
        toneMapped: false,
      });
    } else if (mode === 'roughness') {
      const hasR = Boolean(origMat.roughnessMap);
      mat = new ShaderMaterial({
        uniforms: {
          uRMap: { value: origMat.roughnessMap || null },
          uAlphaMap: { value: alphaTex },
          uRough: { value: origMat.roughness ?? 0.8 },
          uRepeat: { value: origMat.roughnessMap ? origMat.roughnessMap.repeat.clone() : new Vector2(1, 1) },
        },
        vertexShader: `varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }`,
        fragmentShader: `
uniform sampler2D uRMap; uniform sampler2D uAlphaMap; uniform float uRough; uniform vec2 uRepeat; varying vec2 vUv;
void main(){
  ${isCutout ? `if (texture2D(uAlphaMap, vUv * uRepeat).a < ${alphaTest.toFixed(2)}) discard;` : ''}
  float r = ${hasR ? 'texture2D(uRMap, vUv * uRepeat).g * uRough' : 'uRough'};
  gl_FragColor = vec4(vec3(r), 1.0);
}`,
        side,
        toneMapped: false,
      });
    } else if (mode === 'normal') {
      mat = new ShaderMaterial({
        uniforms: { uAlphaMap: { value: alphaTex } },
        vertexShader: `
varying vec3 vWorldN; varying vec2 vUv;
void main(){
  vUv = uv;
  mat3 nm = mat3(modelMatrix);
  #ifdef USE_INSTANCING
    nm = mat3(modelMatrix * instanceMatrix);
  #endif
  vWorldN = normalize(nm * normal);
  vec4 wp = vec4(position, 1.0);
  #ifdef USE_INSTANCING
    wp = instanceMatrix * wp;
  #endif
  gl_Position = projectionMatrix * viewMatrix * modelMatrix * wp;
}`,
        fragmentShader: `
uniform sampler2D uAlphaMap; varying vec3 vWorldN; varying vec2 vUv;
void main(){
  ${isCutout ? `if (texture2D(uAlphaMap, vUv).a < ${alphaTest.toFixed(2)}) discard;` : ''}
  vec3 n = normalize(vWorldN) * 0.5 + 0.5;
  gl_FragColor = vec4(n, 1.0);
}`,
        side,
        toneMapped: false,
      });
    } else if (mode === 'ao') {
      const hasAo = Boolean(origMat.aoMap);
      mat = new ShaderMaterial({
        uniforms: {
          uAoMap: { value: origMat.aoMap || null },
          uAlphaMap: { value: alphaTex },
          uRepeat: { value: origMat.aoMap ? origMat.aoMap.repeat.clone() : new Vector2(1, 1) },
        },
        vertexShader: `varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }`,
        fragmentShader: `
uniform sampler2D uAoMap; uniform sampler2D uAlphaMap; uniform vec2 uRepeat; varying vec2 vUv;
void main(){
  ${isCutout ? `if (texture2D(uAlphaMap, vUv * uRepeat).a < ${alphaTest.toFixed(2)}) discard;` : ''}
  float ao = ${hasAo ? 'texture2D(uAoMap, vUv * uRepeat).r' : '1.0'};
  gl_FragColor = vec4(vec3(ao), 1.0);
}`,
        side,
        toneMapped: false,
      });
    } else if (mode === 'lightmap') {
      const hasLm = Boolean(origMat.lightMap);
      mat = new ShaderMaterial({
        uniforms: {
          uLmMap: { value: origMat.lightMap || null },
          uAlphaMap: { value: alphaTex },
        },
        vertexShader: `
attribute vec2 uv1;
varying vec2 vUv0; varying vec2 vUv1;
void main(){
  vUv0 = uv;
  vUv1 = ${hasLm ? 'uv1' : 'uv'};
  vec4 wp = vec4(position, 1.0);
  #ifdef USE_INSTANCING
    wp = instanceMatrix * wp;
  #endif
  gl_Position = projectionMatrix * viewMatrix * modelMatrix * wp;
}`,
        fragmentShader: `
uniform sampler2D uLmMap; uniform sampler2D uAlphaMap; varying vec2 vUv0; varying vec2 vUv1;
void main(){
  ${isCutout ? `if (texture2D(uAlphaMap, vUv0).a < ${alphaTest.toFixed(2)}) discard;` : ''}
  vec3 lm = ${hasLm ? 'texture2D(uLmMap, vUv1).rgb' : 'vec3(0.08, 0.09, 0.11)'};
  gl_FragColor = vec4(lm, 1.0);
}`,
        side,
        toneMapped: false,
      });
    } else {
      // 'csm' false-color cascade distance bands
      const breaks = getCsmBreaks();
      mat = new ShaderMaterial({
        uniforms: {
          uAlphaMap: { value: alphaTex },
          uBreaks: { value: new Vector3(breaks[0] || 12, breaks[1] || 36, breaks[2] || 95) },
        },
        vertexShader: `
varying float vViewZ; varying vec2 vUv;
void main(){
  vUv = uv;
  vec4 wp = vec4(position, 1.0);
  #ifdef USE_INSTANCING
    wp = instanceMatrix * wp;
  #endif
  vec4 mv = viewMatrix * modelMatrix * wp;
  vViewZ = -mv.z;
  gl_Position = projectionMatrix * mv;
}`,
        fragmentShader: `
uniform sampler2D uAlphaMap; uniform vec3 uBreaks; varying float vViewZ; varying vec2 vUv;
void main(){
  ${isCutout ? `if (texture2D(uAlphaMap, vUv).a < ${alphaTest.toFixed(2)}) discard;` : ''}
  vec3 c = vec3(0.45, 0.16, 0.55);
  if (vViewZ < uBreaks.x) c = vec3(0.18, 0.72, 0.34);
  else if (vViewZ < uBreaks.y) c = vec3(0.86, 0.68, 0.18);
  else if (vViewZ < uBreaks.z) c = vec3(0.20, 0.52, 0.88);
  float bandEdge = min(abs(vViewZ - uBreaks.x), min(abs(vViewZ - uBreaks.y), abs(vViewZ - uBreaks.z)));
  c = mix(vec3(1.0), c, smoothstep(0.0, 0.25, bandEdge));
  gl_FragColor = vec4(c, 1.0);
}`,
        side,
        toneMapped: false,
      });
    }

    proxyCache.set(cacheKey, mat);
    return mat;
  }

  function restoreBeauty() {
    for (const [mesh, orig] of savedMaterials.entries()) {
      mesh.material = orig;
    }
    savedMaterials.clear();
  }

  function setMode(mode) {
    const valid = ['beauty', 'albedo', 'roughness', 'normal', 'ao', 'lightmap', 'csm'];
    const target = valid.includes(mode) ? mode : 'beauty';
    if (target === activeMode) return activeMode;

    restoreBeauty();
    activeMode = target;
    if (target === 'beauty') return activeMode;

    scene.traverse((obj) => {
      if (!obj.isMesh || obj.name === 'Water_Puddle' || obj.renderOrder === -20 || obj.userData.isSunBeams) return;
      savedMaterials.set(obj, obj.material);
      if (Array.isArray(obj.material)) {
        obj.material = obj.material.map((m) => (m ? makeAovMaterial(m, target) : m));
        return;
      }
      if (obj.material) obj.material = makeAovMaterial(obj.material, target);
    });
    return activeMode;
  }

  function dispose() {
    restoreBeauty();
    for (const m of proxyCache.values()) m.dispose();
    proxyCache.clear();
  }

  return { setMode, getMode: () => activeMode, dispose };
}
