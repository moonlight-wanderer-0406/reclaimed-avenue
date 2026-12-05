import { Group, InstancedBufferAttribute, InstancedMesh, Object3D } from 'three';
import { groundHeightThree, mulberry32 } from './terrain.js';
import { bindStreamedMaterialTextures, chainOnBeforeCompile } from './materials.js';

function firstMesh(obj) {
  let found = null;
  if (!obj) return null;
  obj.traverse((c) => { if (c.isMesh && !found) found = c; });
  return found;
}

/**
 * 100% GPU-driven static InstancedMesh wildlife (zero per-frame instanceMatrix uploads / D3D11 stalls!):
 * - 11 soaring birds in 1 draw call + 1 shared shader (elliptical thermals, banking & wingbeats on GPU)
 * - 3 perched birds in 1 draw call + 1 shared shader (subtle glances & breathing on GPU)
 * - 1 articulated wild stag deer grazing & scanning in the sunlit mid-far grove
 */
export async function buildWildlife(organicGltf, scene, sharedUniforms, texBank) {
  const birdFlyMesh = firstMesh(organicGltf.scene.getObjectByName('Wildlife_Bird_Fly'));
  const birdPerchMesh = firstMesh(organicGltf.scene.getObjectByName('Wildlife_Bird_Perch'));
  const deerBody = organicGltf.scene.getObjectByName('Wildlife_Deer_Body');
  const deerNeck = organicGltf.scene.getObjectByName('Wildlife_Deer_NeckHead');

  if (deerBody && texBank) {
    const jobs = [];
    deerBody.traverse((c) => {
      if (!c.isMesh) return;
      const mats = Array.isArray(c.material) ? c.material : [c.material];
      for (const m of mats) if (m) jobs.push(bindStreamedMaterialTextures(m, texBank));
    });
    await Promise.all(jobs);
  }

  const dummy = new Object3D();

  // 1. Static GPU-driven Soaring Bird Flock (11 birds -> 1 InstancedMesh, 0 CPU uploads/frame!)
  const flockCount = 11;
  if (birdFlyMesh) {
    const rng = mulberry32(55101);
    const geo = birdFlyMesh.geometry.clone();
    const orbitA = new Float32Array(flockCount * 4); // cx, cz, rx, rz
    const orbitB = new Float32Array(flockCount * 4); // alt, speed, phase, scale
    const flapAttr = new Float32Array(flockCount * 2); // flapFreq, bankSign

    for (let i = 0; i < flockCount; i++) {
      const speed = (0.14 + rng() * 0.10) * (rng() < 0.5 ? 1 : -1);
      orbitA[i * 4 + 0] = -2 + (rng() - 0.5) * 14;
      orbitA[i * 4 + 1] = -18 + (rng() - 0.5) * 26;
      orbitA[i * 4 + 2] = 9 + rng() * 10;
      orbitA[i * 4 + 3] = 11 + rng() * 12;

      orbitB[i * 4 + 0] = 12.5 + rng() * 13.5;
      orbitB[i * 4 + 1] = speed;
      orbitB[i * 4 + 2] = rng() * Math.PI * 2;
      orbitB[i * 4 + 3] = 0.85 + rng() * 0.42;

      flapAttr[i * 2 + 0] = 3.8 + rng() * 1.4;
      flapAttr[i * 2 + 1] = speed > 0 ? 0.28 : -0.28;
    }

    geo.setAttribute('aOrbitA', new InstancedBufferAttribute(orbitA, 4));
    geo.setAttribute('aOrbitB', new InstancedBufferAttribute(orbitB, 4));
    geo.setAttribute('aFlap', new InstancedBufferAttribute(flapAttr, 2));

    const mat = birdFlyMesh.material.clone();
    chainOnBeforeCompile(mat, (shader) => {
      shader.uniforms.uTime = sharedUniforms.uTime;
      shader.vertexShader = shader.vertexShader
        .replace(
          '#include <common>',
          `#include <common>
attribute vec4 aOrbitA;
attribute vec4 aOrbitB;
attribute vec2 aFlap;
uniform float uTime;`
        )
        .replace(
          '#include <begin_vertex>',
          `#include <begin_vertex>
float span = abs(position.x);
float wingMask = smoothstep(0.045, 0.42, span);
float bPhase = aOrbitB.z;
float glideEnv = smoothstep(-0.15, 0.55, sin(uTime * 0.42 + bPhase));
float beat = sin(uTime * aFlap.x - span * 3.2 + bPhase);
transformed.y += (beat * 0.16 * glideEnv + 0.035 * wingMask) * wingMask;
transformed *= aOrbitB.w;

// Analytical elliptical thermal flight path + banking + heading in GPU vertex shader
float ang = bPhase + uTime * aOrbitB.y;
float ca = cos(ang);
float sa = sin(ang);
vec3 posW = vec3(
  aOrbitA.x + ca * aOrbitA.z,
  aOrbitB.x + sin(ang * 2.0 + bPhase) * 1.15,
  aOrbitA.y + sa * aOrbitA.w
);
vec3 vel = vec3(
  -sa * aOrbitA.z * aOrbitB.y,
  cos(ang * 2.0 + bPhase) * 2.30 * aOrbitB.y,
  ca * aOrbitA.w * aOrbitB.y
);
vec3 fwd = normalize(vel + vec3(0.0, 0.0, 1e-4));
vec3 right0 = normalize(cross(vec3(0.0, 1.0, 0.0), fwd));
vec3 up0 = cross(fwd, right0);
float bank = aFlap.y + sin(ang * 2.0) * 0.08;
float cb = cos(bank);
float sb = sin(bank);
vec3 rightB = right0 * cb + up0 * sb;
vec3 upB = up0 * cb - right0 * sb;
transformed = posW + rightB * transformed.x + upB * transformed.y + fwd * transformed.z;`
        );
    }, 'bird_gpu_flight_v1');

    const flyerIM = new InstancedMesh(geo, mat, flockCount);
    flyerIM.castShadow = false;
    flyerIM.receiveShadow = false;
    flyerIM.frustumCulled = false;
    dummy.position.set(0, 0, 0);
    dummy.rotation.set(0, 0, 0);
    dummy.scale.setScalar(1);
    dummy.updateMatrix();
    for (let i = 0; i < flockCount; i++) flyerIM.setMatrixAt(i, dummy.matrix);
    flyerIM.instanceMatrix.needsUpdate = true;
    scene.add(flyerIM);
  }

  // 2. Static GPU-driven Perched Birds (3 birds -> 1 InstancedMesh, 0 CPU uploads/frame!)
  const perchSpots = [
    { pos: [-5.1, 8.38, -9.85], yaw: 0.65, phase: 0.4 },
    { pos: [-4.4, 8.38, -9.82], yaw: -0.35, phase: 2.3 },
    { pos: [-5.35, 7.65, 1.85], yaw: 1.15, phase: 4.1 },
  ];
  if (birdPerchMesh) {
    const pGeo = birdPerchMesh.geometry.clone();
    const pPhases = new Float32Array(perchSpots.map((s) => s.phase));
    pGeo.setAttribute('aPerchPhase', new InstancedBufferAttribute(pPhases, 1));

    const pMat = birdPerchMesh.material.clone();
    chainOnBeforeCompile(pMat, (shader) => {
      shader.uniforms.uTime = sharedUniforms.uTime;
      shader.vertexShader = shader.vertexShader
        .replace('#include <common>', `#include <common>\nattribute float aPerchPhase;\nuniform float uTime;`)
        .replace(
          '#include <begin_vertex>',
          `#include <begin_vertex>
float cyc = sin(uTime * 0.75 + aPerchPhase);
float glance = pow(max(0.0, cyc), 5.0) * 0.45 * sign(sin(uTime * 0.23 + aPerchPhase));
float cg = cos(glance);
float sg = sin(glance);
float rx = transformed.x * cg - transformed.z * sg;
float rz = transformed.x * sg + transformed.z * cg;
transformed.x = rx;
transformed.z = rz;
transformed.y += sin(uTime * 2.2 + aPerchPhase) * 0.005 * smoothstep(0.06, 0.16, position.y);`
        );
    }, 'bird_gpu_perch_v1');

    const percherIM = new InstancedMesh(pGeo, pMat, perchSpots.length);
    percherIM.castShadow = false;
    percherIM.receiveShadow = true;
    for (let i = 0; i < perchSpots.length; i++) {
      const s = perchSpots[i];
      dummy.position.set(s.pos[0], s.pos[1], s.pos[2]);
      dummy.rotation.set(0, s.yaw, 0);
      dummy.scale.setScalar(1.08);
      dummy.updateMatrix();
      percherIM.setMatrixAt(i, dummy.matrix);
    }
    percherIM.instanceMatrix.needsUpdate = true;
    percherIM.computeBoundingSphere();
    scene.add(percherIM);
  }

  // 3. Articulated Wild Stag Deer grazing & scanning in the sunlit mid-far grove
  let deerGroup = null;
  let deerNeckPivot = null;
  if (deerBody) {
    deerGroup = new Group();
    deerBody.position.set(0, 0, 0);
    deerBody.traverse((c) => {
      if (!c.isMesh) return;
      c.castShadow = true;
      c.receiveShadow = true;
      // Authentic matte velvety deer fur (eliminates smooth plastic spine highlight!)
      const mats = Array.isArray(c.material) ? c.material : [c.material];
      for (const m of mats) {
        if (m && m.name === 'M_Deer_Coat') {
          m.roughness = 0.95;
          m.metalness = 0.0;
          m.envMapIntensity = 0.35;
        }
      }
    });
    deerGroup.add(deerBody);
    deerNeckPivot = deerBody.getObjectByName('Wildlife_Deer_NeckHead') || deerNeck;
    if (deerNeckPivot && deerNeckPivot.parent !== deerBody) {
      deerBody.add(deerNeckPivot);
    }

    // Placed cleanly in 35m+ misty sunlit grove beyond overpass as a natural silhouette (never close-up!)
    const dx = -2.4;
    const dz = -35.2;
    const dy = groundHeightThree(dx, dz) - 0.02;
    deerGroup.position.set(dx, dy, dz);
    deerGroup.rotation.y = 1.85;
    deerGroup.scale.setScalar(1.16);
    scene.add(deerGroup);
  }

  function update(time) {
    if (!deerGroup || !deerNeckPivot) return;
    const breath = 1.0 + Math.sin(time * 1.65) * 0.008;
    deerBody.scale.set(breath, 1.0, 1.0);

    const cyc = (time * 0.055) % 1.0;
    let grazePitch = 0;
    if (cyc > 0.25 && cyc < 0.78) {
      const u = (cyc - 0.25) / 0.53;
      const env = Math.sin(u * Math.PI);
      grazePitch = Math.pow(env, 0.7) * 0.78 + Math.sin(time * 2.8) * 0.04 * env;
    }
    const alertYaw = Math.sin(time * 0.38) * 0.22 * (1.0 - Math.min(1.0, grazePitch * 1.4));
    deerNeckPivot.rotation.order = 'YXZ';
    deerNeckPivot.rotation.set(grazePitch, alertYaw, 0);
  }

  return { update, birdCount: flockCount + perchSpots.length, hasDeer: Boolean(deerGroup) };
}
