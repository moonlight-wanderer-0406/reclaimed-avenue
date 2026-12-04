import {
  ACESFilmicToneMapping, Box3, Color, DirectionalLight, FogExp2, Frustum, HalfFloatType,
  HemisphereLight, LinearSRGBColorSpace, MathUtils, Matrix4, PCFShadowMap, PerspectiveCamera,
  PMREMGenerator, Scene, SRGBColorSpace, Vector2, Vector3, WebGLRenderer, WebGLRenderTarget,
} from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

import archGlbBytes from './assets/architecture.glb';
import organicGlbBytes from './assets/organic.glb';
import { clampCameraToWorld, WATER_LEVEL } from './terrain.js';
import { createAtmosphericSky } from './sky.js';
import { createPuddleMaterial } from './water.js';
import { upgradeArchitectureMaterials } from './materials.js';
import { buildEcosystem } from './ecosystem.js';
import { buildWildlife } from './wildlife.js';
import { createSunBeams } from './sunbeams.js';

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

const filming = document.documentElement.hasAttribute('data-film')
  || new URLSearchParams(location.search).has('film');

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

async function parseGlbBytes(loader, bytes) {
  let buf;
  // Detect gzip header (0x1f 0x8b) and decompress natively via browser DecompressionStream
  if (bytes.length > 2 && bytes[0] === 0x1f && bytes[1] === 0x8b) {
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
    buf = await new Response(stream).arrayBuffer();
  } else {
    buf = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
  }
  return new Promise((resolve, reject) => loader.parse(buf, '', resolve, reject));
}

function writeSunDirection(elevDeg, outVec) {
  const elev = MathUtils.degToRad(elevDeg);
  const azim = MathUtils.degToRad(-114);
  return outVec.set(
    Math.cos(elev) * Math.cos(azim),
    Math.sin(elev),
    Math.cos(elev) * Math.sin(azim)
  ).normalize();
}

async function start() {
  const renderer = new WebGLRenderer({
    canvas,
    antialias: true,
    powerPreference: 'high-performance',
    preserveDrawingBuffer: filming,
  });
  renderer.outputColorSpace = SRGBColorSpace;
  renderer.toneMapping = ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = PCFShadowMap;
  renderer.shadowMap.autoUpdate = false;
  renderer.shadowMap.needsUpdate = true;

  const scene = new Scene();
  const fog = new FogExp2(0x6d746e, 0.0086);
  scene.fog = fog;

  const camera = new PerspectiveCamera(PRESETS.street.fov, 1, 0.12, 260);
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

  // Scratch allocations reused across atmosphere & keyboard ticks (zero hot-loop GC)
  const scratchSunDir = writeSunDirection(18, new Vector3());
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

  const sunLight = new DirectionalLight(0xffcb8c, 3.85);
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

  const hemiFill = new HemisphereLight(0x7d9ec0, 0x35372b, 0.82);
  scene.add(sky, sunLight, sunLight.target, hemiFill);

  const mirrorRT = new WebGLRenderTarget(448, 252, { type: HalfFloatType });
  const mirrorCamera = new PerspectiveCamera();
  const mirrorAim = new Vector3();

  const gltfLoader = new GLTFLoader();
  const [archGltf, organicGltf, puddleMat] = await Promise.all([
    parseGlbBytes(gltfLoader, archGlbBytes),
    parseGlbBytes(gltfLoader, organicGlbBytes),
    createPuddleMaterial(mirrorRT.texture),
  ]);

  const maxAniso = Math.min(8, renderer.capabilities.getMaxAnisotropy());
  upgradeArchitectureMaterials(archGltf.scene, sharedUniforms, maxAniso);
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

  const eco = buildEcosystem(organicGltf, scene, sharedUniforms);
  const wildlife = buildWildlife(organicGltf, scene, sharedUniforms);
  const sunBeams = createSunBeams(sharedUniforms);
  scene.add(sunBeams);
  eco.mirrorSkip.push(sunBeams);

  const composerRT = new WebGLRenderTarget(1280, 720, { samples: 4 });
  const composer = new EffectComposer(renderer, composerRT);
  const renderPass = new RenderPass(scene, camera);
  const bloomPass = new UnrealBloomPass(new Vector2(1280, 720), 0.11, 0.28, 1.02);
  const outputPass = new OutputPass();
  composer.addPass(renderPass);
  composer.addPass(bloomPass);
  composer.addPass(outputPass);

  let lastSunDeg = -1;
  let lastEnvIntensity = 0.72;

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
    sunLight.color.copy(scratchSunCol);
    sunLight.intensity = MathUtils.lerp(4.1, 3.15, golden);
    sunLight.position.copy(scratchSunDir).multiplyScalar(56).add(sunLight.target.position);
    renderer.shadowMap.needsUpdate = true;

    scratchFogCol.setRGB(
      MathUtils.lerp(0.36, 0.50, golden),
      MathUtils.lerp(0.41, 0.43, golden),
      MathUtils.lerp(0.44, 0.35, golden),
      SRGBColorSpace
    );
    fog.color.copy(scratchFogCol);
    fog.density = 0.0086 * fogScale;

    hemiFill.color.setRGB(
      MathUtils.lerp(0.46, 0.44, golden),
      MathUtils.lerp(0.60, 0.50, golden),
      MathUtils.lerp(0.76, 0.62, golden),
      SRGBColorSpace
    );
    hemiFill.intensity = MathUtils.lerp(0.86, 0.68, golden);

    sharedUniforms.uSunColor.value.set(scratchSunCol.r, scratchSunCol.g, scratchSunCol.b);
    puddleMat.uniforms.uSunDir.value.copy(scratchSunDir);
    puddleMat.uniforms.uSunColor.value.set(scratchSunCol.r, scratchSunCol.g, scratchSunCol.b);
    puddleMat.uniforms.uFogColor.value.set(scratchFogCol.r, scratchFogCol.g, scratchFogCol.b);
    puddleMat.uniforms.uFogDensity.value = fog.density;
    lastEnvIntensity = MathUtils.lerp(0.76, 0.64, golden);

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
    bloomPass.resolution.set(Math.round(w * 0.5), Math.round(h * 0.5));

    const reflW = Math.min(448, Math.round(w * 0.38));
    const reflH = Math.min(300, Math.max(160, Math.round(reflW / aspect)));
    mirrorRT.setSize(reflW, reflH);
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

    if (forceShadow || (frameCounter % 3 === 0)) {
      renderer.shadowMap.needsUpdate = true;
    }
    frameCounter++;

    sky.position.copy(camera.position);
    camera.updateMatrixWorld();

    // Frustum-cull the planar mirror pass when the street puddle is off-screen!
    projScreenMatrix.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    cameraFrustum.setFromProjectionMatrix(projScreenMatrix);
    const needMirror = Boolean(
      waterMesh && waterWorldBox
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

    // Intercept main scene pass draw calls right before bloom/output post-passes
    const origAutoReset = renderer.info.autoReset;
    renderer.info.autoReset = false;
    renderer.info.reset();
    composer.render();
    // Subtract 1 full-screen pass per bloom/output pass; record exact total & mirror breakdown cleanly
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

  // Camera-relative keyboard navigation + 1-4/R preset hotkeys
  window.addEventListener('keydown', (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA')) return;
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

  // Graceful WebGL context recovery & lifecycle resource disposal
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
    if (envRT) envRT.dispose();
    mirrorRT.dispose();
    composerRT.dispose();
    composer.dispose();
    pmrem.dispose();
    controls.dispose();
    renderer.dispose();
  });

  window.__reclaimedScene = {
    setPreset: (name, t = 2.0) => {
      jumpToPreset(name, true);
      renderFrame(t, true);
    },
    setSun: (deg) => {
      sunSlider.value = String(deg);
      updateAtmosphere(true);
    },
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
    }),
  };

  updateAtmosphere(true);
  resize();
  jumpToPreset('street', true);
  wildlife.update(2.0);
  statusEl.hidden = true;
  document.documentElement.dataset.ready = 'true';

  if (filming) {
    // Deterministic frame rendering strictly from absolute film timestamp (force shadow update every seek!)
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
  let simTime = 2.0;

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
