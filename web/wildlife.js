import { Group, Object3D } from 'three';
import { groundHeightThree, mulberry32 } from './terrain.js';

/**
 * Animate realistic Blender-sculpted soaring birds, perched birds, and a peaceful wild deer
 * foraging in the sunlit dappled grove clearing behind the snapped overpass.
 */
export function buildWildlife(organicGltf, scene, sharedUniforms) {
  const birdFlyProto = organicGltf.scene.getObjectByName('Wildlife_Bird_Fly');
  const birdPerchProto = organicGltf.scene.getObjectByName('Wildlife_Bird_Perch');
  const deerBody = organicGltf.scene.getObjectByName('Wildlife_Deer_Body');
  const deerNeck = organicGltf.scene.getObjectByName('Wildlife_Deer_NeckHead');

  // 1. Soaring Bird Flock circling lazily on thermals high above the broken towers & snapped overpass
  const flyers = [];
  if (birdFlyProto) {
    const rng = mulberry32(55101);
    const flockCount = 11;
    for (let i = 0; i < flockCount; i++) {
      const bird = birdFlyProto.clone();
      const phase = rng() * Math.PI * 2;
      const flapFreq = 3.8 + rng() * 1.4;

      // Inject smooth aerodynamic wing-hinge flap shader (alternating beats & lazy glides!)
      bird.traverse((c) => {
        if (!c.isMesh) return;
        c.castShadow = false;
        const m = c.material.clone();
        m.onBeforeCompile = (shader) => {
          shader.uniforms.uTime = sharedUniforms.uTime;
          shader.vertexShader = shader.vertexShader
            .replace('#include <common>', `#include <common>\nuniform float uTime;`)
            .replace(
              '#include <begin_vertex>',
              `#include <begin_vertex>
float span = abs(position.x);
float wingMask = smoothstep(0.045, 0.42, span);
// Periodic glide-flap cycle: flap for ~40% of cycle, glide smoothly for ~60%
float glideEnv = smoothstep(-0.15, 0.55, sin(uTime * 0.42 + ${phase.toFixed(2)}));
float beat = sin(uTime * ${flapFreq.toFixed(2)} - span * 3.2 + ${phase.toFixed(2)});
float dihedral = 0.035 * wingMask;
transformed.y += (beat * 0.16 * glideEnv + dihedral) * wingMask;`
            );
        };
        m.customProgramCacheKey = () => `bird_flap_${i}`;
        c.material = m;
      });

      const scale = 0.85 + rng() * 0.42;
      bird.scale.setScalar(scale);
      scene.add(bird);
      flyers.push({
        mesh: bird,
        cx: -2 + (rng() - 0.5) * 14,
        cz: -18 + (rng() - 0.5) * 26,
        rx: 9 + rng() * 10,
        rz: 11 + rng() * 12,
        alt: 12.5 + rng() * 13.5,
        speed: (0.14 + rng() * 0.10) * (rng() < 0.5 ? 1 : -1),
        phase,
      });
    }
  }

  // 2. Perched Birds resting quietly on the snapped overpass beam & leaning streetlight arm
  const perchers = [];
  if (birdPerchProto) {
    // Three.js coords: Blender (x, y, z) -> Three.js (x, z, -y)
    const perchSpots = [
      // On left snapped overpass concrete barrier overlooking the sunlit gap!
      { pos: [-5.1, 8.38, -9.85], yaw: 0.65, phase: 0.4 },
      { pos: [-4.4, 8.38, -9.82], yaw: -0.35, phase: 2.3 },
      // On leaning midground left streetlight arm
      { pos: [-5.35, 7.65, 1.85], yaw: 1.15, phase: 4.1 },
    ];
    for (const sp of perchSpots) {
      const b = birdPerchProto.clone();
      b.position.set(sp.pos[0], sp.pos[1], sp.pos[2]);
      b.rotation.y = sp.yaw;
      b.scale.setScalar(1.08);
      scene.add(b);
      perchers.push({ mesh: b, baseYaw: sp.yaw, phase: sp.phase });
    }
  }

  // 3. Wild Stag Deer grazing/looking peacefully in the dappled grove clearing beyond the snapped overpass!
  // Positioned at Three.js (-2.4, ground, -23.8) — visible in golden light through the broken overpass gap!
  let deerGroup = null;
  let deerNeckPivot = null;
  if (deerBody) {
    deerGroup = new Group();
    deerBody.position.set(0, 0, 0);
    deerBody.traverse((c) => {
      if (!c.isMesh) return;
      c.castShadow = true;
      c.receiveShadow = true;
    });
    deerGroup.add(deerBody);
    deerNeckPivot = deerBody.getObjectByName('Wildlife_Deer_NeckHead') || deerNeck;
    if (deerNeckPivot && deerNeckPivot.parent !== deerBody) {
      deerBody.add(deerNeckPivot);
    }

    const dx = -3.8;
    const dz = -25.8;
    const dy = groundHeightThree(dx, dz) - 0.02;
    deerGroup.position.set(dx, dy, dz);
    // Broadside three-quarter silhouette catching warm golden sun across the open wild grove clearing
    deerGroup.rotation.y = 1.95;
    deerGroup.scale.setScalar(1.14);
    scene.add(deerGroup);
  }

  function update(time) {
    // Update soaring birds along smooth banking elliptical thermals
    for (const f of flyers) {
      const a = f.phase + time * f.speed;
      const x = f.cx + Math.cos(a) * f.rx;
      const z = f.cz + Math.sin(a) * f.rz;
      const y = f.alt + Math.sin(a * 2.0 + f.phase) * 1.15;
      const vx = -Math.sin(a) * f.rx * f.speed;
      const vz = Math.cos(a) * f.rz * f.speed;
      const vy = Math.cos(a * 2.0 + f.phase) * 1.15 * 2.0 * f.speed;

      f.mesh.position.set(x, y, z);
      // Local forward is +Z (exported from Blender -Y)
      const yaw = Math.atan2(vx, vz);
      const speedXZ = Math.hypot(vx, vz);
      const pitch = -Math.atan2(vy, Math.max(speedXZ, 0.01));
      const bank = (f.speed > 0 ? 0.28 : -0.28) + Math.sin(a * 2.0) * 0.08;
      f.mesh.rotation.order = 'YXZ';
      f.mesh.rotation.set(pitch, yaw, bank);
    }

    // Subtle perched bird head glances & breathing bob
    for (const p of perchers) {
      const cycle = Math.sin(time * 0.75 + p.phase);
      const glance = Math.pow(Math.max(0, cycle), 5.0) * 0.48 * Math.sign(Math.sin(time * 0.23 + p.phase));
      p.mesh.rotation.y = p.baseYaw + glance;
      p.mesh.rotation.x = Math.sin(time * 2.2 + p.phase) * 0.03;
    }

    // Peaceful wild deer breathing + slow graze-and-alert cycle
    if (deerGroup && deerNeckPivot) {
      // Gentle chest breathing pulse
      const breath = 1.0 + Math.sin(time * 1.65) * 0.008;
      deerBody.scale.set(breath, 1.0, 1.0);

      // Smooth 18-second behavioral loop: head up alert -> smoothly bow to graze/drink -> pause -> lift alert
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
  }

  return { update, birdCount: flyers.length + perchers.length, hasDeer: Boolean(deerGroup) };
}
