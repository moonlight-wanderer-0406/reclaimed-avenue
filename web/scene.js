import {
  ACESFilmicToneMapping, Color, DirectionalLight, FogExp2, HalfFloatType, HemisphereLight,
  LinearSRGBColorSpace, MathUtils, PCFShadowMap, PerspectiveCamera,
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

function parseGlbBytes(loader, bytes) {
  const buf = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
  return new Promise((resolve, reject) => loader.parse(buf, '', resolve, reject));
}

function sunDirectionFromElevation(elevDeg) {
  // Warm low golden sun raking diagonally from upper-left-back across the collapsed right facade & street!
  const elev = MathUtils.degToRad(elevDeg);
  const azim = MathUtils.degToRad(-114);
  return new Vector3(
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
  const fog = new FogExp2(0x6d746e, 0.0112);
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

  // Shared live shader uniforms across sky, puddle, foliage, grass & dust
  const sharedUniforms = {
    uTime: { value: 0 },
    uWind: { value: 1.0 },
    uSunDir: { value: sunDirectionFromElevation(15) },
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

  // Coherent Warm Sun + Cool Sky Hemisphere Fill + Warm Bounced Street Fill
  const sunLight = new DirectionalLight(0xffcb8c, 3.85);
  sunLight.castShadow = true;
  sunLight.shadow.mapSize.set(2048, 2048);
  sunLight.shadow.camera.left = -28;
  sunLight.shadow.camera.right = 28;
  sunLight.shadow.camera.top = 28;
  sunLight.shadow.camera.bottom = -28;
  sunLight.shadow.camera.near = 4;
  sunLight.shadow.camera.far = 115;
  sunLight.shadow.bias = -0.00085;
  sunLight.shadow.normalBias = 0.055;
  sunLight.target.position.set(0, 2.5, -6);

  const hemiFill = new HemisphereLight(0x7d9ec0, 0x35372b, 0.82);
  scene.add(sky, sunLight, sunLight.target, hemiFill);

  // Load Blender-authored GLBs (bundled offline as binary Uint8Arrays by esbuild)
  const gltfLoader = new GLTFLoader();
  const [archGltf, organicGltf] = await Promise.all([
    parseGlbBytes(gltfLoader, archGlbBytes),
    parseGlbBytes(gltfLoader, organicGlbBytes),
  ]);

  // Upgrade architecture PBR materials (puddle wetness rim, glass, shadows, crisp anisotropy)
  const maxAniso = Math.min(8, renderer.capabilities.getMaxAnisotropy());
  upgradeArchitectureMaterials(archGltf.scene, sharedUniforms, maxAniso);
  scene.add(archGltf.scene);

  // Linear HDR Planar Mirror Reflection Target for the murky street puddle (compact & crisp 60 FPS!)
  const mirrorRT = new WebGLRenderTarget(480, 270, { type: HalfFloatType });
  const mirrorCamera = new PerspectiveCamera();
  const mirrorAim = new Vector3();
  const puddleMat = createPuddleMaterial(mirrorRT.texture);

  const waterMesh = archGltf.scene.getObjectByName('Water_Puddle');
  if (waterMesh) {
    waterMesh.material = puddleMat;
    waterMesh.castShadow = false;
    waterMesh.receiveShadow = false;
    waterMesh.renderOrder = 2;
  }

  // Build GPU-instanced ecosystem (trees, hanging vines, ferns, 7800 grass tufts, gravel, fallen leaves, dust)
  const eco = buildEcosystem(organicGltf, scene, sharedUniforms);

  // Build animated soaring/perched birds & wild deer in sunlit mid-far grove
  const wildlife = buildWildlife(organicGltf, scene, sharedUniforms);

  // Restrained Cinema Post-Processing (4x MSAA + subtle high-threshold specular bloom + ACES output)
  const composerRT = new WebGLRenderTarget(1280, 720, { samples: 4 });
  const composer = new EffectComposer(renderer, composerRT);
  const renderPass = new RenderPass(scene, camera);
  const bloomPass = new UnrealBloomPass(new Vector2(1280, 720), 0.11, 0.28, 1.02);
  const outputPass = new OutputPass();
  composer.addPass(renderPass);
  composer.addPass(bloomPass);
  composer.addPass(outputPass);

  // Synchronize sun elevation, sky/IBL environment, shadows, fog, and water tint from one source
  let lastSunDeg = -1;
  function updateAtmosphere(forcePMREM = false) {
    const elevDeg = sunSlider.valueAsNumber;
    const fogScale = fogSlider.valueAsNumber;
    const windVal = windSlider.valueAsNumber;

    sunOut.value = `${elevDeg}°`;
    fogOut.value = fogScale < 0.75 ? '清澈' : (fogScale > 1.35 ? '浓雾' : '中度');
    windOut.value = `${windVal.toFixed(1)}×`;

    const sunDir = sunDirectionFromElevation(elevDeg);
    sharedUniforms.uSunDir.value.copy(sunDir);
    sharedUniforms.uWind.value = windVal;
    sky.material.uniforms.uSunDir.value.copy(sunDir);
    sky.material.uniforms.uHaze.value = fogScale;
    skyForIBL.material.uniforms.uSunDir.value.copy(sunDir);
    skyForIBL.material.uniforms.uHaze.value = fogScale;

    // Color temperature shifts smoothly from crisp afternoon to warm hazy dusk as sun lowers
    const golden = 1.0 - MathUtils.smoothstep(elevDeg, 7, 26);
    const sunCol = new Color().setRGB(
      1.0,
      MathUtils.lerp(0.89, 0.68, golden),
      MathUtils.lerp(0.74, 0.42, golden),
      LinearSRGBColorSpace
    );
    sunLight.color.copy(sunCol);
    sunLight.intensity = MathUtils.lerp(4.1, 3.15, golden);
    sunLight.position.copy(sunDir).multiplyScalar(56).add(sunLight.target.position);
    renderer.shadowMap.needsUpdate = true;

    const fogCol = new Color().setRGB(
      MathUtils.lerp(0.36, 0.50, golden),
      MathUtils.lerp(0.41, 0.43, golden),
      MathUtils.lerp(0.44, 0.35, golden),
      SRGBColorSpace
    );
    fog.color.copy(fogCol);
    fog.density = 0.0086 * fogScale;

    hemiFill.color.setRGB(
      MathUtils.lerp(0.46, 0.44, golden),
      MathUtils.lerp(0.60, 0.50, golden),
      MathUtils.lerp(0.76, 0.62, golden),
      SRGBColorSpace
    );
    hemiFill.intensity = MathUtils.lerp(0.86, 0.68, golden);

    sharedUniforms.uSunColor.value.set(sunCol.r, sunCol.g, sunCol.b);
    puddleMat.uniforms.uSunDir.value.copy(sunDir);
    puddleMat.uniforms.uSunColor.value.set(sunCol.r, sunCol.g, sunCol.b);
    puddleMat.uniforms.uFogColor.value.set(fogCol.r, fogCol.g, fogCol.b);
    puddleMat.uniforms.uFogDensity.value = fog.density;

    if (forcePMREM || Math.abs(elevDeg - lastSunDeg) >= 1) {
      lastSunDeg = elevDeg;
      if (envRT) envRT.dispose();
      envRT = pmrem.fromScene(skyDomeScene, 0.04, 0.1, 260);
      scene.environment = envRT.texture;
      scene.environmentIntensity = MathUtils.lerp(0.76, 0.64, golden);
    }
  }

  // Smooth camera preset transitions & guided tour state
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
      dur: 1.25,
      fromPos: camera.position.clone(),
      toPos: preset.pos.clone(),
      fromTarget: controls.target.clone(),
      toTarget: preset.target.clone(),
      fromFov: camera.fov,
      toFov: preset.fov,
    };
  }

  function placeTourCamera(tSec) {
    // 18-second smooth cinematic tour: Establishing street -> Low puddle skim -> Overpass rise -> Rooftop reveal
    const s = ((tSec % 18) + 18) % 18;
    const smooth = (u) => u * u * (3 - 2 * u);
    const lerpVec = (a, b, u) => camera.position.lerpVectors(a, b, smooth(u));
    const lerpTgt = (a, b, u) => controls.target.lerpVectors(a, b, smooth(u));

    if (s < 5.5) {
      const u = s / 5.5;
      lerpVec(PRESETS.street.pos, PRESETS.puddle.pos, u);
      lerpTgt(PRESETS.street.target, PRESETS.puddle.target, u);
    } else if (s < 11.5) {
      const u = (s - 5.5) / 6.0;
      lerpVec(PRESETS.puddle.pos, PRESETS.overpass.pos, u);
      lerpTgt(PRESETS.puddle.target, PRESETS.overpass.target, u);
    } else if (s < 15.5) {
      const u = (s - 11.5) / 4.0;
      lerpVec(PRESETS.overpass.pos, PRESETS.rooftop.pos, u);
      lerpTgt(PRESETS.overpass.target, PRESETS.rooftop.target, u);
    } else {
      const u = (s - 15.5) / 2.5;
      lerpVec(PRESETS.rooftop.pos, PRESETS.street.pos, u);
      lerpTgt(PRESETS.rooftop.target, PRESETS.street.target, u);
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

    const reflW = Math.min(512, Math.round(w * 0.42));
    const reflH = Math.min(360, Math.max(180, Math.round(reflW / aspect)));
    mirrorRT.setSize(reflW, reflH);
  }

  let scenePassStats = { calls: 0, triangles: 0 };
  let frameCounter = 0;

  function renderFrame(timeSec, forceShadow = false) {
    sharedUniforms.uTime.value = timeSec;
    sky.material.uniforms.uTime.value = timeSec;
    puddleMat.uniforms.uTime.value = timeSec;
    puddleMat.uniforms.uWind.value = sharedUniforms.uWind.value;
    wildlife.update(timeSec);

    // Refresh soft shadows every 3rd frame (20Hz shadow sway -> huge FPS win while foliage shadows stay smoothly alive!)
    if (forceShadow || (frameCounter % 3 === 0)) {
      renderer.shadowMap.needsUpdate = true;
    }
    frameCounter++;

    sky.position.copy(camera.position);
    camera.updateMatrixWorld();

    // Planar mirror reflection pass across WATER_LEVEL (Terrain_Street is FrontSide -> unobstructed mirror!)
    if (waterMesh) {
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
      scenePassStats = {
        calls: renderer.info.render.calls,
        triangles: renderer.info.render.triangles,
      };
      renderer.setRenderTarget(null);
      for (const obj of eco.mirrorSkip) obj.visible = true;
      waterMesh.visible = true;
      sky.position.copy(camera.position);
      renderer.shadowMap.needsUpdate = savedShadowUpdate;
    }

    composer.render();
  }

  // Event listeners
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

  canvas.addEventListener('keydown', (e) => {
    const move = {
      ArrowLeft: [-0.8, 0], ArrowRight: [0.8, 0],
      ArrowUp: [0, -0.8], ArrowDown: [0, 0.8],
    }[e.key];
    if (!move || e.ctrlKey || e.metaKey || e.altKey) return;
    e.preventDefault();
    transition = null;
    touring = false;
    camera.position.x += move[0];
    camera.position.z += move[1];
    clampCameraToWorld(camera.position);
    controls.update();
  });

  window.addEventListener('resize', resize);

  // Expose deterministic QA/capture hook (`?film` or programmatic preset inspection)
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
      triangles: scenePassStats.triangles,
      geometries: renderer.info.memory.geometries,
      textures: renderer.info.memory.textures,
    }),
  };

  updateAtmosphere(true);
  resize();
  jumpToPreset('street', true);
  statusEl.hidden = true;
  document.documentElement.dataset.ready = 'true';

  if (filming) {
    window.addEventListener('hf-seek', (ev) => {
      const t = ev.detail.time || 0;
      placeTourCamera(t);
      renderFrame(t + 1.5);
    });
    renderFrame(2.0);
    return;
  }

  viewsNav.hidden = false;
  controlsEl.hidden = false;

  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  let prevMs;
  let simTime = 2.0;

  renderer.setAnimationLoop((nowMs) => {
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

    renderFrame(simTime);
  });
}

start().catch((err) => {
  console.error(err);
  statusEl.textContent = 'WebGL 2 初始化失败，请检查浏览器显卡加速设置。';
  statusEl.hidden = false;
});
