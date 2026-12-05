/**
 * Shared analytical terrain heightfield & collision helpers matching Blender build_architecture.py.
 * Coordinate conversion: Blender (x, y, z) -> Three.js (x, z, -y), so Blender y = -Three.js z.
 */
export const WATER_LEVEL = -0.085;

export function groundHeightThree(x, z) {
  const y = -z;
  const undul = 0.055 * Math.sin(y * 0.14 + 0.4) + 0.035 * Math.cos(x * 0.28 - y * 0.09);
  const ax = Math.abs(x);

  let roadBase;
  if (ax <= 6.2) {
    roadBase = 0.04 * (1 - (ax / 6.2) ** 2) + undul;
  } else if (ax < 6.65) {
    const t = (ax - 6.2) / 0.45;
    const s = t * t * (3 - 2 * t);
    roadBase = s * 0.19 + undul * 0.8;
  } else {
    roadBase = 0.19 + undul * 0.7 + Math.max(0, ax - 10.5) * 0.035;
  }

  // Primary irregular puddle basin centered at Blender (-0.75, -8.4) -> Three.js (-0.75, +8.4)
  const dx1 = (x + 0.75) / 3.75;
  const dy1 = (y + 8.4) / 6.15;
  const ang1 = Math.atan2(dy1, dx1);
  const warp1 = 1 + 0.18 * Math.sin(ang1 * 2 + 0.7) + 0.11 * Math.cos(ang1 * 3 - 1.1) + 0.07 * Math.sin(ang1 * 5);
  const r1 = Math.hypot(dx1, dy1) / warp1;
  const basin1 = r1 < 1 ? -0.255 * Math.pow(Math.max(0, 1 - r1 * r1), 1.45) : 0;

  // Secondary pothole puddle
  const r2 = Math.hypot((x - 2.35) / 1.85, (y + 3.4) / 2.65);
  const basin2 = r2 < 1 ? -0.175 * Math.pow(Math.max(0, 1 - r2 * r2), 1.4) : 0;

  // Foreground right dip (kept cleanly above WATER_LEVEL so puddle contours close naturally)
  const r3 = Math.hypot((x - 2.8) / 2.2, (y + 15.2) / 2.4);
  const dip3 = r3 < 1 ? -0.035 * Math.max(0, 1 - r3 * r3) : 0;

  // Collapsed East building rubble mound
  const rr1 = Math.hypot((x - 9.8) / 5.0, (y + 9.2) / 6.2);
  const mound1 = rr1 < 1 ? 1.65 * Math.pow(Math.max(0, 1 - rr1 * rr1), 1.75) : 0;

  // Collapsed overpass span rubble mound
  const rr2 = Math.hypot((x - 0.4) / 6.2, (y - 18.2) / 5.4);
  const mound2 = rr2 < 1 ? 1.25 * Math.pow(Math.max(0, 1 - rr2 * rr2), 1.65) : 0;

  let grove = 0;
  if (y > 18) {
    const gt = Math.min(1, (y - 18) / 16);
    grove = gt * (0.28 + 0.25 * Math.sin(x * 0.22) * Math.cos(y * 0.17));
  }

  return roadBase + basin1 + basin2 + dip3 + mound1 + mound2 + grove;
}

// Building footprints in Three.js (minX, maxX, minZ, maxZ, maxY) for camera & foliage bounds
const BUILDING_BOXES = [
  [-23.8, -9.6, -4.8, 15.2, 21.0],  // Bldg_WestOffice
  [9.6, 24.4, -2.6, 16.4, 17.5],    // Bldg_EastCollapse
  [-26.2, -10.0, -39.2, -24.1, 30], // Bldg_NorthTowerL
  [8.4, 24.8, -46.2, -30.1, 35],    // Bldg_NorthTowerR
  [12.2, 28.4, -26.8, -20.2, 7.5],  // Bldg_EastAnnexWall (seals far-right overpass horizon)
  [-10.0, 8.0, -64.0, -51.6, 26],   // Bldg_FarBackdrop
];

export function isInsideBuilding(x, z, pad = 0.4) {
  for (const [x0, x1, z0, z1] of BUILDING_BOXES) {
    if (x > x0 - pad && x < x1 + pad && z > z0 - pad && z < z1 + pad) return true;
  }
  return false;
}

export function clampCameraToWorld(pos) {
  pos.x = Math.max(-24, Math.min(24, pos.x));
  pos.z = Math.max(-34, Math.min(28.5, pos.z));
  const floorY = Math.max(WATER_LEVEL + 0.24, groundHeightThree(pos.x, pos.z) + 0.34);
  if (pos.y < floorY) pos.y = floorY;
  if (pos.y > 26) pos.y = 26;

  // Gently push camera out of solid lower building shells
  for (const [x0, x1, z0, z1, yTop] of BUILDING_BOXES) {
    if (pos.y > yTop + 0.8) continue;
    const pad = 0.75;
    if (pos.x <= x0 - pad || pos.x >= x1 + pad || pos.z <= z0 - pad || pos.z >= z1 + pad) continue;
    const dxL = Math.abs(pos.x - (x0 - pad));
    const dxR = Math.abs((x1 + pad) - pos.x);
    const dzN = Math.abs(pos.z - (z0 - pad));
    const dzF = Math.abs((z1 + pad) - pos.z);
    const m = Math.min(dxL, dxR, dzN, dzF);
    if (m === dxL) pos.x = x0 - pad;
    else if (m === dxR) pos.x = x1 + pad;
    else if (m === dzN) pos.z = z0 - pad;
    else pos.z = z1 + pad;
  }
}

export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
