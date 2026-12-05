import {
  ACESFilmicToneMapping, Box3, Color, DirectionalLight, FogExp2, Frustum, HalfFloatType,
  HemisphereLight, LightProbe, LinearSRGBColorSpace, MathUtils, Matrix4, PCFShadowMap,
  PerspectiveCamera, PMREMGenerator, Scene, SphericalHarmonics3, SRGBColorSpace,
  Vector2, Vector3, WebGLRenderer, WebGLRenderTarget,
} from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { CSM } from 'three/addons/csm/CSM.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { GTAOPass } from 'three/addons/postprocessing/GTAOPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

import { clampCameraToWorld, WATER_LEVEL } from './terrain.js';
import { createAtmosphericSky } from './sky.js';
import { createPuddleMaterial } from './water.js';
import { createTextureBank } from './textures.js';
import { attachCsmToMaterial, upgradeArchitectureMaterials } from './materials.js';
import { buildEcosystem } from './ecosystem.js';
import { buildWildlife } from './wildlife.js';
import { createSunBeams } from './sunbeams.js';
import { createAovDebugger } from './debug_aov.js';
import { createAmbientAudio } from './audio.js';

const PRESETS = {
  street: {
    pos: new Vector3(1.55, 1.72, 22.4),
    target: new Vector3(-0.75, 3.65, -12.5),
    fov: 48,
  },
  puddle: {
    pos: new Vector3(-1.15, 0.82, 14.4),
    target: new Vector3(-0.35, 2.15, -13.5),
    fov: 50,
  },
  overpass: {
    pos: new Vector3(6.4, 5.1, 4.4),
    target: new Vector3(-6.8, 5.6, -11.5),
    fov: 46,
  },
  rooftop: {
    pos: new Vector3(-11.4, 22.8, 25.4),
    target: new Vector3(0.8, 4.2, -14.0),
    fov: 48,
  },
};

const PRESET_KEYS = { '1': 'street', '2': 'puddle', '3': 'overpass', '4': 'rooftop', r: 'street', R: 'street' };

const query = new URLSearchParams(location.search);
const filming = document.documentElement.hasAttribute('data-film') || query.has('film');

// Controlled experiment & diagnostic parameters (defaults will be locked to winning config after Exp 1-5)
const CONFIG = {
  tex: query.get('tex') || 'ktx2',           // 'ktx2' | 'webp'
  gi: query.get('gi') || 'baked',            // 'baked' | 'hemi'
  shadow: query.get('shadow') || 'csm',      // 'csm' | 'single'
  ao: query.get('ao') || 'none',             // 'none' | 'gtao_half' | 'gtao_full'
  wet: query.get('wet') || 'porosity',       // 'porosity' | 'linear'
  debug: query.get('debug') || 'beauty',     // 'beauty' | 'albedo' | 'roughness' | 'normal' | 'ao' | 'lightmap' | 'csm'
  grassShadow: query.get('grassShadow') === '1',
};

const canvas = document.querySelector('#viewport');
const statusEl = document.querySelector('#status');
const viewsNav = document.querySelector('#views');
const controlsEl = document.querySelector('#controls');
const sunSlider = document.querySelector('#sun-elev');
const sunOut = document.querySelector('#sun-value');
const fogSlider = document.querySelector('#fog-density');
const fogOut = document.querySelector('#fog-value');
const windSlider = document.querySelector('#wind-strength');
const windOut = document.querySelector('#wind-value');
const tourBtn = document.querySelector('#tour-toggle');
const audioBtn = document.querySelector('#audio-toggle');
const debugSelect = document.querySelector('#debug-view');

function writeSunDirection(elevDeg, outVec) {
  const elev = MathUtils.degToRad(elevDeg);
  const azim = MathUtils.degToRad(-114);
  return outVec.set(
    Math.cos(elev) * Math.cos(azim),
    Math.sin(elev),
    Math.cos(elev) * Math.sin(azim)
  ).normalize();
}

function buildLightProbeFromJson(probeData) {
  const sh = new SphericalHarmonics3();
  const coeffs = probeData?.sh_coefficients || [];
  for (let i = 0; i < 9 && i < coeffs.length; i++) {
    sh.coefficients[i].set(coeffs[i][0], coeffs[i][1], coeffs[i][2]);
  }
  // Calibrated directional Cycles sky+ground bounce for dynamic foliage & wildlife
  return new LightProbe(sh, 0.36);
}

async function start() {
  const tLoadStart = performance.now();

  const renderer = new WebGLRenderer({
    canvas,
    antialias: true,
    powerPreference: 'high-performance',
    preserveDrawingBuffer: filming,
  });
  renderer.outputColorSpace = SRGBColorSpace;
  renderer.toneMapping = ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.12;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = PCFShadowMap;
  renderer.shadowMap.autoUpdate = false;
  renderer.shadowMap.needsUpdate = true;

  const scene = new Scene();
  const fog = new FogExp2(0x6d746e, 0.0082);
  scene.fog = fog;

  const camera = new PerspectiveCamera(PRESETS.street.fov, 1, 0.14, 240);
  camera.position.copy(PRESETS.street.pos);

  const controls = new OrbitControls(camera, canvas);
  controls.target.copy(PRESETS.street.target);
  controls.enableDamping = true;
  controls.dampingFactor = 0.068;
  controls.rotateSpeed = 0.52;
  controls.zoomSpeed = 0.78;
  controls.panSpeed = 0.65;
  controls.minDistance = 2.0;
  controls.maxDistance = 48.0;
  controls.minPolarAngle = 0.16;
  controls.maxPolarAngle = Math.PI * 0.54;

  const scratchSunDir = writeSunDirection(17, new Vector3());
  const scratchSunCol = new Color();
  const scratchFogCol = new Color();
  const scratchFwd = new Vector3();
  const scratchRight = new Vector3();
  const worldUp = new Vector3(0, 1, 0);

  const sharedUniforms = {
    uTime: { value: 0 },
    uWind: { value: 1.0 },
    uSunDir: { value: scratchSunDir.clone() },
    uSunColor: { value: new Vector3(1.0, 0.80, 0.56) },
  };

  // Physical Sky + PMREM Environment Lighting (IBL)
  const sky = createAtmosphericSky();
  const skyDomeScene = new Scene();
  const skyForIBL = createAtmosphericSky();
  skyDomeScene.add(skyForIBL);
  const pmrem = new PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();
  let envRT = null;
  let pmremDirty = true;
  scene.add(sky);

  // Direct Sun: Experiment #2 (3-cascade CSM vs single 2048 DirectionalLight)
  let csm = null;
  let sunLight = null;
  if (CONFIG.shadow === 'csm') {
    csm = new CSM({
      maxFar: 95,
      cascades: 3,
      mode: 'practical',
      parent: scene,
      shadowMapSize: 2048,
      shadowBias: -0.00038,
      lightMargin: 45,
      lightIntensity: 3.65,
      lightDirection: scratchSunDir.clone().negate(),
      camera,
    });
    csm.fade = true;
    for (const l of csm.lights) {
      l.shadow.normalBias = 0.042;
      l.shadow.radius = 2.2;
    }
  } else {
    sunLight = new DirectionalLight(0xffcb8c, 3.65);
    sunLight.castShadow = true;
    sunLight.shadow.mapSize.set(2048, 2048);
    sunLight.shadow.camera.left = -30;
    sunLight.shadow.camera.right = 30;
    sunLight.shadow.camera.top = 32;
    sunLight.shadow.camera.bottom = -32;
    sunLight.shadow.camera.near = 4;
    sunLight.shadow.camera.far = 120;
    sunLight.shadow.bias = -0.00085;
    sunLight.shadow.normalBias = 0.055;
    sunLight.shadow.radius = 2.4;
    sunLight.target.position.set(0, 2.5, -10);
    scene.add(sunLight, sunLight.target);
  }

  const hemiFill = new HemisphereLight(0x7d9ec0, 0x35372b, CONFIG.gi === 'baked' ? 0.14 : 0.82);
  scene.add(hemiFill);

  const mirrorRT = new WebGLRenderTarget(448, 252, { type: HalfFloatType });
  const mirrorCamera = new PerspectiveCamera();
  const mirrorAim = new Vector3();

  const maxAniso = Math.min(8, renderer.capabilities.getMaxAnisotropy());
  const texBank = createTextureBank(renderer, CONFIG.tex, maxAniso);
  const gltfLoader = new GLTFLoader();

  // Stream GLBs, SH LightProbe, and 2K/1K KTX2 or WebP textures concurrently over HTTP!
  const [archGltf, organicGltf, probeData] = await Promise.all([
    gltfLoader.loadAsync('./assets/architecture.glb'),
    gltfLoader.loadAsync('./assets/organic.glb'),
    fetch('./assets/lightprobe.json').then((r) => r.json()),
    texBank.preloadAll(),
  ]);

  const lightmapTex = CONFIG.gi === 'baked'
    ? await texBank.loadMap('T_Scene_Lightmap', { isSRGB: true, repeat: false })
    : null;

  let lightProbe = null;
  if (CONFIG.gi === 'baked') {
    lightProbe = buildLightProbeFromJson(probeData);
    scene.add(lightProbe);
  }

  const puddleMat = await createPuddleMaterial(mirrorRT.texture, texBank);
  const { lightmappedMats } = await upgradeArchitectureMaterials(archGltf.scene, texBank, {
    giMode: CONFIG.gi,
    wetMode: CONFIG.wet,
    lightmapTex,
    lmIntensity: 3.25,
  });
  scene.add(archGltf.scene);

  const waterMesh = archGltf.scene.getObjectByName('Water_Puddle');
  let waterWorldBox = null;
  if (waterMesh) {
    waterMesh.material = puddleMat;
    waterMesh.castShadow = false;
    waterMesh.receiveShadow = false;
    waterMesh.renderOrder = 2;
    waterMesh.updateMatrixWorld(true);
    waterWorldBox = new Box3().setFromObject(waterMesh).expandByScalar(0.15);
  }
  const cameraFrustum = new Frustum();
  const projScreenMatrix = new Matrix4();

  const [eco, wildlife] = await Promise.all([
    buildEcosystem(organicGltf, scene, sharedUniforms, texBank, {
      castNearGrassShadow: CONFIG.grassShadow,
    }),
    buildWildlife(organicGltf, scene, sharedUniforms, texBank),
  ]);

  const sunBeams = createSunBeams(sharedUniforms);
  sunBeams.userData.isSunBeams = true;
  scene.add(sunBeams);
  eco.mirrorSkip.push(sunBeams);

  // Attach CSM to every PBR material in the scene cleanly without overwriting wetness/foliage hooks!
  if (csm) {
    scene.traverse((obj) => {
      if (!obj.isMesh || obj.name === 'Water_Puddle' || obj.renderOrder === -20 || obj.userData.isSunBeams) return;
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      for (const m of mats) {
        if (m && (m.isMeshStandardMaterial || m.isMeshPhysicalMaterial)) {
          attachCsmToMaterial(csm, m);
        }
      }
    });
  }

  // Lower static matte envMapIntensity in baked GI mode so shadowed street canyon never gets milky PMREM glare
  if (CONFIG.gi === 'baked') {
    for (const mat of lightmappedMats) {
      mat.envMapIntensity = mat.name === 'M_Rust_Metal' ? 0.65 : (mat.name === 'M_Asphalt_Road' ? 0.38 : 0.32);
    }
  }

  // Post-processing Composer + Experiment #3 (Optional GTAOPass) + Restrained Bloom + ACES OutputPass
  const composerRT = new WebGLRenderTarget(1280, 720, { samples: 4 });
  const composer = new EffectComposer(renderer, composerRT);
  const renderPass = new RenderPass(scene, camera);
  composer.addPass(renderPass);

  let gtaoPass = null;
  if (CONFIG.ao === 'gtao_half' || CONFIG.ao === 'gtao_full') {
    const aoScale = CONFIG.ao === 'gtao_half' ? 0.5 : 1.0;
    gtaoPass = new GTAOPass(scene, camera, Math.round(1280 * aoScale), Math.round(720 * aoScale));
    gtaoPass.output = GTAOPass.OUTPUT.Default;
    gtaoPass.blendIntensity = 0.52;
    gtaoPass.updateGtaoMaterial({
      radius: 0.46,
      distanceExponent: 1.8,
      thickness: 1.4,
      scale: 1.0,
      samples: 12,
      distanceFallOff: 0.9,
    });
    gtaoPass.updatePdMaterial({
      lumaPhi: 10,
      depthPhi: 2,
      normalPhi: 3,
      radius: 4,
      samples: 8,
    });
    composer.addPass(gtaoPass);
  }

  const bloomPass = new UnrealBloomPass(new Vector2(1280, 720), 0.10, 0.28, 1.04);
  const outputPass = new OutputPass();
  composer.addPass(bloomPass);
  composer.addPass(outputPass);

  // AOV Debugger & Web Audio Spatial Soundscape
  const aovDebugger = createAovDebugger(scene, {
    getCsmBreaks: () => {
      if (!csm || !csm.breaks || csm.breaks.length < 3) return [15, 38, 95];
      const far = Math.min(camera.far, csm.maxFar);
      return csm.breaks.map((b) => b * far);
    },
  });
  const audio = createAmbientAudio();

  function applyDebugMode(mode) {
    const active = aovDebugger.setMode(mode);
    if (debugSelect) debugSelect.value = active;
    const isDebug = active !== 'beauty';
    bloomPass.enabled = !isDebug;
    if (gtaoPass) {
      if (active === 'ao') gtaoPass.output = GTAOPass.OUTPUT.Denoise;
      else if (isDebug) gtaoPass.output = GTAOPass.OUTPUT.Off;
      else gtaoPass.output = GTAOPass.OUTPUT.Default;
    }
    outputPass.enabled = !isDebug;
    // In raw AOV debug modes, disable scene fog & tone mapping so linear/sRGB buffers read verbatim
    scene.fog = isDebug ? null : fog;
    if (waterMesh) waterMesh.visible = !isDebug;
    sunBeams.visible = !isDebug;
    sky.visible = !isDebug;
  }

  let lastSunDeg = -1;
  let lastEnvIntensity = 0.65;

  function flushPMREM() {
    if (!pmremDirty) return;
    pmremDirty = false;
    if (envRT) envRT.dispose();
    envRT = pmrem.fromScene(skyDomeScene, 0.04, 0.1, 260);
    scene.environment = envRT.texture;
    scene.environmentIntensity = lastEnvIntensity;
  }

  function updateAtmosphere(immediatePMREM = false) {
    const elevDeg = sunSlider.valueAsNumber;
    const fogScale = fogSlider.valueAsNumber;
    const windVal = windSlider.valueAsNumber;

    sunOut.value = `${elevDeg}°`;
    fogOut.value = fogScale < 0.75 ? '清澈' : (fogScale > 1.35 ? '浓雾' : '中度');
    windOut.value = `${windVal.toFixed(1)}×`;
    audio.setWind(windVal);

    writeSunDirection(elevDeg, scratchSunDir);
    sharedUniforms.uSunDir.value.copy(scratchSunDir);
    sharedUniforms.uWind.value = windVal;
    sky.material.uniforms.uSunDir.value.copy(scratchSunDir);
    sky.material.uniforms.uHaze.value = fogScale;
    skyForIBL.material.uniforms.uSunDir.value.copy(scratchSunDir);
    skyForIBL.material.uniforms.uHaze.value = fogScale;
    sunBeams.material.uniforms.uHaze.value = fogScale;

    const golden = 1.0 - MathUtils.smoothstep(elevDeg, 7, 26);
    scratchSunCol.setRGB(
      1.0,
      MathUtils.lerp(0.89, 0.68, golden),
      MathUtils.lerp(0.74, 0.42, golden),
      LinearSRGBColorSpace
    );
    const sunInt = MathUtils.lerp(4.25, 3.25, golden);

    if (csm) {
      csm.lightDirection.copy(scratchSunDir).negate();
      for (const l of csm.lights) {
        l.color.copy(scratchSunCol);
        l.intensity = sunInt;
      }
      csm.update();
    } else if (sunLight) {
      sunLight.color.copy(scratchSunCol);
      sunLight.intensity = sunInt;
      sunLight.position.copy(scratchSunDir).multiplyScalar(56).add(sunLight.target.position);
    }
    renderer.shadowMap.needsUpdate = true;

    scratchFogCol.setRGB(
      MathUtils.lerp(0.36, 0.50, golden),
      MathUtils.lerp(0.41, 0.43, golden),
      MathUtils.lerp(0.44, 0.35, golden),
      SRGBColorSpace
    );
    fog.color.copy(scratchFogCol);
    fog.density = 0.0082 * fogScale;

    if (CONFIG.gi === 'baked') {
      // Modulate baked Cycles Sky+GI smoothly when sun slider moves away from baked 17°
      const elevMod = MathUtils.lerp(0.68, 1.18, MathUtils.clamp((elevDeg - 6) / 26, 0, 1));
      const lmInt = 3.25 * elevMod;
      for (const m of lightmappedMats) m.lightMapIntensity = lmInt;
      if (lightProbe) lightProbe.intensity = 0.36 * elevMod;
      hemiFill.intensity = 0.18 * elevMod;
    } else {
      hemiFill.color.setRGB(
        MathUtils.lerp(0.46, 0.44, golden),
        MathUtils.lerp(0.60, 0.50, golden),
        MathUtils.lerp(0.76, 0.62, golden),
        SRGBColorSpace
      );
      hemiFill.intensity = MathUtils.lerp(0.86, 0.68, golden);
    }

    sharedUniforms.uSunColor.value.set(scratchSunCol.r, scratchSunCol.g, scratchSunCol.b);
    puddleMat.uniforms.uSunDir.value.copy(scratchSunDir);
    puddleMat.uniforms.uSunColor.value.set(scratchSunCol.r, scratchSunCol.g, scratchSunCol.b);
    puddleMat.uniforms.uFogColor.value.set(scratchFogCol.r, scratchFogCol.g, scratchFogCol.b);
    puddleMat.uniforms.uFogDensity.value = fog.density;
    lastEnvIntensity = CONFIG.gi === 'baked'
      ? MathUtils.lerp(0.62, 0.52, golden)
      : MathUtils.lerp(0.76, 0.64, golden);

    if (Math.abs(elevDeg - lastSunDeg) >= 1) {
      lastSunDeg = elevDeg;
      pmremDirty = true;
    }
    if (immediatePMREM) flushPMREM();
  }

  let transition = null;
  let touring = false;
  let tourTime = 0;

  function setActivePresetButton(name) {
    for (const btn of viewsNav.querySelectorAll('button[data-view]')) {
      btn.setAttribute('aria-pressed', String(btn.dataset.view === name));
    }
  }

  function jumpToPreset(name, instant = false) {
    const preset = PRESETS[name] || PRESETS.street;
    touring = false;
    tourBtn.setAttribute('aria-pressed', 'false');
    setActivePresetButton(name);

    if (instant) {
      transition = null;
      controls.enableDamping = false;
      camera.fov = preset.fov;
      camera.updateProjectionMatrix();
      camera.position.copy(preset.pos);
      controls.target.copy(preset.target);
      controls.update();
      controls.enableDamping = true;
      if (csm) csm.updateFrustums();
      return;
    }

    transition = {
      t: 0,
      dur: 1.2,
      fromPos: camera.position.clone(),
      toPos: preset.pos.clone(),
      fromTarget: controls.target.clone(),
      toTarget: preset.target.clone(),
      fromFov: camera.fov,
      toFov: preset.fov,
    };
  }

  function placeTourCamera(tSec) {
    const s = ((tSec % 18) + 18) % 18;
    const smooth = (u) => u * u * (3 - 2 * u);
    const segments = [
      [0, 5.5, PRESETS.street, PRESETS.puddle],
      [5.5, 11.5, PRESETS.puddle, PRESETS.overpass],
      [11.5, 15.5, PRESETS.overpass, PRESETS.rooftop],
      [15.5, 18.0, PRESETS.rooftop, PRESETS.street],
    ];
    for (const [a, b, fromP, toP] of segments) {
      if (s > b) continue;
      const u = smooth((s - a) / (b - a));
      camera.position.lerpVectors(fromP.pos, toP.pos, u);
      controls.target.lerpVectors(fromP.target, toP.target, u);
      camera.fov = MathUtils.lerp(fromP.fov, toP.fov, u);
      camera.updateProjectionMatrix();
      break;
    }
    camera.lookAt(controls.target);
  }

  function resize() {
    const w = canvas.clientWidth || window.innerWidth;
    const h = canvas.clientHeight || window.innerHeight;
    if (!w || !h) return;
    const aspect = w / h;
    camera.aspect = aspect;
    camera.updateProjectionMatrix();

    const pixelBudget = Math.sqrt(2560000 / (w * h));
    const dpr = Math.min(window.devicePixelRatio || 1, 1.75, pixelBudget);
    renderer.setPixelRatio(dpr);
    renderer.setSize(w, h, false);
    composer.setPixelRatio(dpr);
    composer.setSize(w, h);
    if (gtaoPass) {
      const aoScale = CONFIG.ao === 'gtao_half' ? 0.5 : 1.0;
      gtaoPass.setSize(Math.max(64, Math.round(w * aoScale)), Math.max(64, Math.round(h * aoScale)));
    }
    bloomPass.resolution.set(Math.round(w * 0.5), Math.round(h * 0.5));

    const reflW = Math.min(448, Math.round(w * 0.38));
    const reflH = Math.min(300, Math.max(160, Math.round(reflW / aspect)));
    mirrorRT.setSize(reflW, reflH);
    if (csm) csm.updateFrustums();
  }

  let scenePassStats = { calls: 0, mirrorCalls: 0, triangles: 0, mirrorSkipped: false };
  let frameCounter = 0;

  function renderFrame(timeSec, forceShadow = false) {
    flushPMREM();
    sharedUniforms.uTime.value = timeSec;
    sky.material.uniforms.uTime.value = timeSec;
    puddleMat.uniforms.uTime.value = timeSec;
    puddleMat.uniforms.uWind.value = sharedUniforms.uWind.value;
    wildlife.update(timeSec);

    sky.position.copy(camera.position);
    camera.updateMatrixWorld();

    if (csm) csm.update();
    if (forceShadow || (frameCounter % 3 === 0)) {
      renderer.shadowMap.needsUpdate = true;
    }
    frameCounter++;

    const isDebug = aovDebugger.getMode() !== 'beauty';
    projScreenMatrix.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    cameraFrustum.setFromProjectionMatrix(projScreenMatrix);
    const needMirror = Boolean(
      !isDebug
      && waterMesh && waterWorldBox
      && camera.position.y > WATER_LEVEL + 0.02
      && cameraFrustum.intersectsBox(waterWorldBox)
    );

    let mirrorCalls = 0;
    if (needMirror) {
      mirrorCamera.copy(camera, false);
      mirrorCamera.position.y = 2 * WATER_LEVEL - camera.position.y;
      camera.getWorldDirection(mirrorAim);
      mirrorAim.y *= -1;
      mirrorAim.add(mirrorCamera.position);
      mirrorCamera.up.set(0, 1, 0);
      mirrorCamera.lookAt(mirrorAim);
      mirrorCamera.updateMatrixWorld(true);
      puddleMat.uniforms.uMirrorMatrix.value.multiplyMatrices(
        mirrorCamera.projectionMatrix,
        mirrorCamera.matrixWorldInverse
      );

      const savedShadowUpdate = renderer.shadowMap.needsUpdate;
      renderer.shadowMap.needsUpdate = false;
      waterMesh.visible = false;
      for (const obj of eco.mirrorSkip) obj.visible = false;
      sky.position.copy(mirrorCamera.position);
      renderer.setRenderTarget(mirrorRT);
      renderer.render(scene, mirrorCamera);
      mirrorCalls = renderer.info.render.calls;
      renderer.setRenderTarget(null);
      for (const obj of eco.mirrorSkip) obj.visible = true;
      waterMesh.visible = true;
      sky.position.copy(camera.position);
      renderer.shadowMap.needsUpdate = savedShadowUpdate;
    }

    const origAutoReset = renderer.info.autoReset;
    renderer.info.autoReset = false;
    renderer.info.reset();
    if (isDebug && aovDebugger.getMode() !== 'ao') {
      // Render raw un-tonemapped AOV buffer straight to screen so pixel readings match physical values verbatim
      renderer.toneMapping = 0; // NoToneMapping
      renderer.setRenderTarget(null);
      renderer.render(scene, camera);
      renderer.toneMapping = ACESFilmicToneMapping;
    } else {
      composer.render();
    }
    scenePassStats = {
      calls: renderer.info.render.calls,
      mirrorCalls,
      triangles: renderer.info.render.triangles,
      mirrorSkipped: !needMirror,
    };
    renderer.info.autoReset = origAutoReset;
  }

  for (const btn of viewsNav.querySelectorAll('button[data-view]')) {
    btn.addEventListener('click', () => jumpToPreset(btn.dataset.view, false));
  }
  tourBtn.addEventListener('click', () => {
    touring = !touring;
    transition = null;
    tourBtn.setAttribute('aria-pressed', String(touring));
    if (touring) setActivePresetButton('');
  });
  document.querySelector('#reset-camera').addEventListener('click', () => jumpToPreset('street', false));

  if (audioBtn) {
    audioBtn.addEventListener('click', async () => {
      const on = await audio.toggle();
      audioBtn.setAttribute('aria-pressed', String(on));
    });
  }
  if (debugSelect) {
    debugSelect.addEventListener('change', () => {
      applyDebugMode(debugSelect.value);
      renderFrame(simTime, true);
    });
  }

  sunSlider.addEventListener('input', () => updateAtmosphere(false));
  fogSlider.addEventListener('input', () => updateAtmosphere(false));
  windSlider.addEventListener('input', () => updateAtmosphere(false));

  controls.addEventListener('start', () => {
    transition = null;
    if (touring) {
      touring = false;
      tourBtn.setAttribute('aria-pressed', 'false');
    }
    setActivePresetButton('');
  });

  window.addEventListener('keydown', (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' || e.target.tagName === 'SELECT')) return;
    const presetKey = PRESET_KEYS[e.key];
    if (presetKey) {
      e.preventDefault();
      jumpToPreset(presetKey, false);
      return;
    }
    const move = {
      ArrowLeft: [-1.0, 0], ArrowRight: [1.0, 0],
      ArrowUp: [0, 1.0], ArrowDown: [0, -1.0],
    }[e.key];
    if (!move) return;
    e.preventDefault();
    transition = null;
    touring = false;
    camera.getWorldDirection(scratchFwd);
    scratchFwd.y = 0;
    if (scratchFwd.lengthSq() > 1e-4) scratchFwd.normalize();
    scratchRight.crossVectors(scratchFwd, worldUp).normalize();
    const dx = scratchRight.x * move[0] + scratchFwd.x * move[1];
    const dz = scratchRight.z * move[0] + scratchFwd.z * move[1];
    camera.position.x += dx;
    camera.position.z += dz;
    controls.target.x += dx;
    controls.target.z += dz;
    clampCameraToWorld(camera.position);
    controls.update();
  });

  let contextLost = false;
  canvas.addEventListener('webglcontextlost', (e) => {
    e.preventDefault();
    contextLost = true;
    renderer.setAnimationLoop(null);
    statusEl.textContent = 'WebGL 渲染上下文已暂停，等待显卡恢复…';
    statusEl.hidden = false;
  });

  canvas.addEventListener('webglcontextrestored', () => {
    contextLost = false;
    statusEl.hidden = true;
    pmremDirty = true;
    updateAtmosphere(true);
    if (!filming) renderer.setAnimationLoop(tick);
  });

  window.addEventListener('resize', resize);
  window.addEventListener('pagehide', () => {
    renderer.setAnimationLoop(null);
    audio.dispose();
    aovDebugger.dispose();
    texBank.dispose();
    if (csm) csm.dispose();
    if (envRT) envRT.dispose();
    mirrorRT.dispose();
    composerRT.dispose();
    composer.dispose();
    pmrem.dispose();
    controls.dispose();
    renderer.dispose();
  });

  const loadMs = Math.round(performance.now() - tLoadStart);

  let simTime = 2.0;

  window.__reclaimedScene = {
    config: CONFIG,
    loadMs,
    setPreset: (name, t = 2.0) => {
      jumpToPreset(name, true);
      renderFrame(t, true);
    },
    setSun: (deg) => {
      sunSlider.value = String(deg);
      updateAtmosphere(true);
    },
    setDebug: (mode, t = 2.0) => {
      applyDebugMode(mode);
      renderFrame(t, true);
    },
    setAudio: (on) => audio.setEnabled(on),
    isAudioOn: () => audio.isEnabled(),
    setPose: (px, py, pz, tx, ty, tz, fov = 48, t = 2.0) => {
      transition = null;
      touring = false;
      controls.enableDamping = false;
      camera.fov = fov;
      camera.updateProjectionMatrix();
      camera.position.set(px, py, pz);
      controls.target.set(tx, ty, tz);
      controls.update();
      controls.enableDamping = true;
      if (csm) csm.updateFrustums();
      renderFrame(t, true);
    },
    stats: () => ({
      calls: scenePassStats.calls,
      mirrorCalls: scenePassStats.mirrorCalls,
      mirrorSkipped: scenePassStats.mirrorSkipped,
      triangles: scenePassStats.triangles,
      geometries: renderer.info.memory.geometries,
      textures: renderer.info.memory.textures,
      programs: renderer.info.programs ? renderer.info.programs.length : 0,
      loadMs,
      config: CONFIG,
    }),
  };

  updateAtmosphere(true);
  resize();
  jumpToPreset('street', true);
  if (CONFIG.debug !== 'beauty') applyDebugMode(CONFIG.debug);
  wildlife.update(2.0);
  statusEl.hidden = true;
  document.documentElement.dataset.ready = 'true';

  if (filming) {
    window.addEventListener('hf-seek', (ev) => {
      const t = ev.detail.time || 0;
      placeTourCamera(t);
      renderFrame(t + 1.5, true);
    });
    placeTourCamera(0);
    renderFrame(1.5, true);
    return;
  }

  viewsNav.hidden = false;
  controlsEl.hidden = false;

  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  let prevMs;

  function tick(nowMs) {
    if (contextLost) return;
    const dt = prevMs === undefined ? 0 : Math.min((nowMs - prevMs) / 1000, 0.06);
    prevMs = nowMs;
    simTime += dt * (reducedMotion.matches ? 0.25 : 1.0);

    if (transition) {
      transition.t = Math.min(1, transition.t + dt / transition.dur);
      const ease = 1 - Math.pow(1 - transition.t, 3);
      camera.position.lerpVectors(transition.fromPos, transition.toPos, ease);
      controls.target.lerpVectors(transition.fromTarget, transition.toTarget, ease);
      camera.fov = MathUtils.lerp(transition.fromFov, transition.toFov, ease);
      camera.updateProjectionMatrix();
      controls.update();
      if (transition.t >= 1) transition = null;
    } else if (touring) {
      tourTime += dt * 0.72;
      placeTourCamera(tourTime);
    } else {
      controls.update();
      clampCameraToWorld(camera.position);
    }

    renderFrame(simTime, false);
  }

  renderer.setAnimationLoop(tick);
}

start().catch((err) => {
  console.error(err);
  statusEl.textContent = 'WebGL 2 初始化失败，请检查浏览器显卡加速设置。';
  statusEl.hidden = false;
});
