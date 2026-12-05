import {
  ClampToEdgeWrapping, NoColorSpace, RepeatWrapping, SRGBColorSpace, TextureLoader,
} from 'three';
import { KTX2Loader } from 'three/addons/loaders/KTX2Loader.js';

/**
 * Unified external texture streamer supporting both hardware-compressed Basis KTX2
 * (`?tex=ktx2`) and high-res WebP (`?tex=webp`) over static HTTP with identical glTF UV orientation (`flipY=false`).
 */
export const MATERIAL_TEXTURE_SPEC = {
  M_Concrete_Wall: {
    map: 'T_Concrete_Wall_Albedo',
    normalMap: 'T_Concrete_Wall_Normal',
    ormMap: 'T_Concrete_Wall_ORM',
    normalScale: 1.15,
    repeat: true,
    vcol: true,
  },
  M_Concrete_Broken: {
    map: 'T_Concrete_Broken_Albedo',
    normalMap: 'T_Concrete_Broken_Normal',
    ormMap: 'T_Concrete_Broken_ORM',
    normalScale: 1.35,
    uvRepeat: 1.8,
    repeat: true,
    vcol: true,
  },
  M_Concrete_Mossy: {
    map: 'T_Concrete_Mossy_Albedo',
    normalMap: 'T_Concrete_Mossy_Normal',
    ormMap: 'T_Concrete_Mossy_ORM',
    heightMap: 'T_Concrete_Mossy_Height',
    normalScale: 1.20,
    repeat: true,
    vcol: true,
  },
  M_Arch_Trim: {
    map: 'T_Arch_Trim_Albedo',
    normalMap: 'T_Arch_Trim_Normal',
    ormMap: 'T_Arch_Trim_ORM',
    normalScale: 1.25,
    repeat: true,
    vcol: true,
  },
  M_Decal_Atlas: {
    map: 'T_Decal_Atlas_RGBA',
    normalMap: 'T_Decal_Atlas_Normal',
    ormMap: 'T_Decal_Atlas_ORM',
    normalScale: 1.15,
    repeat: false,
    isDecal: true,
  },
  M_Hero_Rubble: {
    map: 'T_HeroRubble_Albedo',
    normalMap: 'T_HeroRubble_Normal',
    ormMap: 'T_HeroRubble_ORM',
    normalScale: 1.20,
    repeat: false,
  },
  M_Rust_Metal: {
    map: 'T_Rust_Metal_Albedo',
    normalMap: 'T_Rust_Metal_Normal',
    ormMap: 'T_Rust_Metal_ORM',
    normalScale: 1.25,
    uvRepeat: 1.6,
    repeat: true,
  },
  M_Asphalt_Road: {
    map: 'T_Asphalt_Road_Albedo',
    normalMap: 'T_Asphalt_Road_Normal',
    ormMap: 'T_Asphalt_Road_ORM',
    heightMap: 'T_Asphalt_Road_Height',
    normalScale: 1.30,
    repeat: true,
    vcol: true,
  },
  M_Moss_Earth: {
    map: 'T_Moss_Earth_Albedo',
    normalMap: 'T_Moss_Earth_Normal',
    ormMap: 'T_Moss_Earth_ORM',
    heightMap: 'T_Moss_Earth_Height',
    normalScale: 1.15,
    repeat: true,
    vcol: true,
  },
  M_Interior_Dark: {
    map: 'T_Concrete_Wall_Albedo',
    normalMap: 'T_Concrete_Wall_Normal',
    ormMap: 'T_Concrete_Wall_ORM',
    normalScale: 0.65,
    uvRepeat: 0.35,
    tint: [0.30, 0.30, 0.29],
    roughMult: 1.15,
    repeat: true,
  },
  M_Tree_Bark: {
    map: 'T_Tree_Bark_Albedo',
    normalMap: 'T_Tree_Bark_Normal',
    ormMap: 'T_Tree_Bark_ORM',
    normalScale: 1.15,
    repeat: true,
  },
  M_Leaf_Canopy: {
    map: 'T_Leaf_Sprig_RGBA',
    repeat: false,
    roughness: 0.58,
    vcol: true,
  },
  M_Fern_Frond: {
    map: 'T_Fern_Frond_RGBA',
    repeat: false,
    roughness: 0.62,
    vcol: true,
  },
  M_Vine_Curtain: {
    map: 'T_Vine_Curtain_RGBA',
    repeat: true,
    roughness: 0.60,
    vcol: true,
  },
  M_Deer_Coat: {
    map: 'T_Deer_Coat_Albedo',
    normalMap: 'T_Deer_Coat_Normal',
    ormMap: 'T_Deer_Coat_ORM',
    normalScale: 0.65,
    repeat: false,
    roughness: 0.95,
  },
};

export function createTextureBank(renderer, format = 'ktx2', maxAniso = 8) {
  const useKtx2 = format === 'ktx2';
  const dir = useKtx2 ? './assets/textures_ktx2' : './assets/textures_webp';
  const ext = useKtx2 ? 'ktx2' : 'webp';

  const texLoader = new TextureLoader();
  let ktx2Loader = null;
  if (useKtx2) {
    ktx2Loader = new KTX2Loader();
    ktx2Loader.setTranscoderPath('./assets/libs/basis/');
    ktx2Loader.detectSupport(renderer);
  }

  const cache = new Map();

  function loadMap(stem, { isSRGB = false, repeat = true, uvRepeat = 1.0 } = {}) {
    const key = `${stem}|${repeat ? 1 : 0}|${uvRepeat}`;
    if (cache.has(key)) return cache.get(key);

    const url = `${dir}/${stem}.${ext}`;
    const promise = (useKtx2 ? ktx2Loader.loadAsync(url) : texLoader.loadAsync(url)).then((tex) => {
      // glTF UV0 & UV1 are authored top-down (V=0 top) -> flipY MUST be false for both KTX2 and WebP!
      if (!useKtx2) tex.flipY = false;
      tex.colorSpace = isSRGB ? SRGBColorSpace : NoColorSpace;
      tex.wrapS = repeat ? RepeatWrapping : ClampToEdgeWrapping;
      tex.wrapT = repeat ? RepeatWrapping : ClampToEdgeWrapping;
      if (uvRepeat !== 1.0) {
        tex.repeat.set(uvRepeat, uvRepeat);
      }
      tex.anisotropy = maxAniso;
      tex.needsUpdate = true;
      return tex;
    });

    cache.set(key, promise);
    return promise;
  }

  async function preloadAll() {
    const queue = [];
    for (const spec of Object.values(MATERIAL_TEXTURE_SPEC)) {
      const rep = Boolean(spec.repeat);
      const uvr = spec.uvRepeat || 1.0;
      if (spec.map) queue.push(() => loadMap(spec.map, { isSRGB: true, repeat: rep, uvRepeat: uvr }));
      if (spec.normalMap) queue.push(() => loadMap(spec.normalMap, { isSRGB: false, repeat: rep, uvRepeat: uvr }));
      if (spec.ormMap) queue.push(() => loadMap(spec.ormMap, { isSRGB: false, repeat: rep, uvRepeat: uvr }));
      if (spec.heightMap) queue.push(() => loadMap(spec.heightMap, { isSRGB: false, repeat: rep, uvRepeat: uvr }));
    }
    queue.push(() => loadMap('T_Scene_Lightmap', { isSRGB: true, repeat: false }));
    queue.push(() => loadMap('T_Water_Ripple_A', { isSRGB: false, repeat: true }));
    queue.push(() => loadMap('T_Water_Ripple_B', { isSRGB: false, repeat: true }));

    // Bounded 8-way concurrency pool prevents socket backlog overflow on HTTP/1.1 static servers
    const workers = Array.from({ length: 8 }, async () => {
      while (queue.length > 0) {
        const job = queue.shift();
        if (job) await job();
      }
    });
    await Promise.all(workers);
  }

  function dispose() {
    for (const p of cache.values()) {
      p.then((t) => t && t.dispose()).catch(() => {});
    }
    cache.clear();
    if (ktx2Loader) ktx2Loader.dispose();
  }

  return { loadMap, preloadAll, dispose, format };
}
