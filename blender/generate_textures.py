"""Generate calibrated 2K PBR, Height, Architectural Trim Sheet, and Mesh Decal textures for Reclaimed Avenue.

Outputs under textures/:
  - sRGB Albedo (`T_*_Albedo.png`) calibrated to realistic linear reflectance ranges
  - OpenGL Y+ Normal (`T_*_Normal.png`)
  - glTF ORM (`T_*_ORM.png`: R=AO, G=Roughness, B=Metallic)
  - Linear Height (`T_*_Height.png`) for GLSL Height-Lerp & porosity wetness
  - 2K Architectural Trim Sheet (`T_Arch_Trim_*`) with 8 horizontal structural bands
  - 2K 2x2 Weathering Mesh Decal Atlas (`T_Decal_Atlas_*`)
  - 1K crisp alpha-masked botanical sheets (`T_*_RGBA.png`)
"""
from pathlib import Path
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SCENE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = SCENE_DIR / "textures"
REVIEW_DIR = SCENE_DIR / "review"


def tileable_noise(size: int, grid: int, seed: int) -> np.ndarray:
    """Periodic value noise with quintic interpolation on [0, 1]."""
    rng = np.random.default_rng(seed)
    lattice = rng.random((grid, grid), dtype=np.float32)
    coords = np.linspace(0.0, grid, size, endpoint=False, dtype=np.float32)
    ix = np.floor(coords).astype(np.int32)
    fx = coords - ix
    u = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
    ix0 = ix % grid
    ix1 = (ix + 1) % grid

    v00 = lattice[ix0[:, None], ix0[None, :]]
    v10 = lattice[ix1[:, None], ix0[None, :]]
    v01 = lattice[ix0[:, None], ix1[None, :]]
    v11 = lattice[ix1[:, None], ix1[None, :]]
    uy = u[:, None]
    ux = u[None, :]
    top = v00 * (1.0 - ux) + v01 * ux
    bot = v10 * (1.0 - ux) + v11 * ux
    return top * (1.0 - uy) + bot * uy


def fbm(size: int, octaves: list[tuple[int, float]], seed: int) -> np.ndarray:
    acc = np.zeros((size, size), dtype=np.float32)
    total = 0.0
    for idx, (grid, weight) in enumerate(octaves):
        acc += tileable_noise(size, grid, seed + idx * 37) * weight
        total += weight
    return acc / max(total, 1e-6)


def tileable_noise_aniso(size: int, grid_x: int, grid_y: int, seed: int) -> np.ndarray:
    """Periodic anisotropic value noise with independent X/Y lattice counts."""
    rng = np.random.default_rng(seed)
    lattice = rng.random((grid_y, grid_x), dtype=np.float32)
    cy = np.linspace(0.0, grid_y, size, endpoint=False, dtype=np.float32)
    cx = np.linspace(0.0, grid_x, size, endpoint=False, dtype=np.float32)
    iy = np.floor(cy).astype(np.int32)
    ix = np.floor(cx).astype(np.int32)
    fy = cy - iy
    fx = cx - ix
    uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)
    ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
    iy0, iy1 = iy % grid_y, (iy + 1) % grid_y
    ix0, ix1 = ix % grid_x, (ix + 1) % grid_x

    v00 = lattice[iy0[:, None], ix0[None, :]]
    v10 = lattice[iy1[:, None], ix0[None, :]]
    v01 = lattice[iy0[:, None], ix1[None, :]]
    v11 = lattice[iy1[:, None], ix1[None, :]]
    top = v00 * (1.0 - ux[None, :]) + v01 * ux[None, :]
    bot = v10 * (1.0 - ux[None, :]) + v11 * ux[None, :]
    return top * (1.0 - uy[:, None]) + bot * uy[:, None]


def voronoi_cracks_warped(size: int, cells: int, seed: int, warp_amp: float = 0.045) -> tuple[np.ndarray, np.ndarray]:
    """Domain-warped periodic Worley F2-F1 cracks that meander like real fractured asphalt/concrete."""
    rng = np.random.default_rng(seed)
    pts_y = (np.arange(cells, dtype=np.float32)[:, None] + rng.uniform(0.10, 0.90, (cells, cells)).astype(np.float32)) / cells
    pts_x = (np.arange(cells, dtype=np.float32)[None, :] + rng.uniform(0.10, 0.90, (cells, cells)).astype(np.float32)) / cells
    cell_val = rng.random((cells, cells)).astype(np.float32)

    lin = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)
    gy, gx = np.meshgrid(lin, lin, indexing="ij")
    if warp_amp > 0.0:
        wx = (fbm(size, [(6, 0.50), (16, 0.30), (42, 0.20)], seed + 701) - 0.5) * warp_amp
        wy = (fbm(size, [(6, 0.50), (16, 0.30), (42, 0.20)], seed + 709) - 0.5) * warp_amp
        gy = (gy + wy) % 1.0
        gx = (gx + wx) % 1.0

    cy = np.floor(gy * cells).astype(np.int32)
    cx = np.floor(gx * cells).astype(np.int32)

    d1 = np.full((size, size), 10.0, dtype=np.float32)
    d2 = np.full((size, size), 10.0, dtype=np.float32)
    cid = np.zeros((size, size), dtype=np.float32)

    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            ny = (cy + dy) % cells
            nx = (cx + dx) % cells
            diff_y = gy - pts_y[ny, nx]
            diff_y -= np.round(diff_y)
            diff_x = gx - pts_x[ny, nx]
            diff_x -= np.round(diff_x)
            dist = np.sqrt(diff_x * diff_x + diff_y * diff_y)
            closer = dist < d1
            d2 = np.where(closer, d1, np.minimum(d2, dist))
            d1 = np.where(closer, dist, d1)
            cid = np.where(closer, cell_val[ny, nx], cid)

    edge = np.clip((d2 - d1) * cells, 0.0, 1.0)
    return edge, cid


def normalize01(arr: np.ndarray) -> np.ndarray:
    lo = float(np.percentile(arr, 1.0))
    hi = float(np.percentile(arr, 99.0))
    if hi - lo < 1e-6:
        return np.full_like(arr, 0.5, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def height_to_normal(height: np.ndarray, strength: float = 3.0) -> np.ndarray:
    """Convert periodic height field to OpenGL Y+ tangent-space normal RGB uint8."""
    # Scale gradient with resolution relative to 1024 so 2K normals preserve crisp micro-slopes without softening
    res_scale = height.shape[0] / 1024.0
    s = strength * (0.5 * res_scale)
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * s
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * s
    nx = -dx
    ny = dy
    nz = np.ones_like(height, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    rgb = np.stack([(nx * inv_len) * 0.5 + 0.5, (ny * inv_len) * 0.5 + 0.5, (nz * inv_len) * 0.5 + 0.5], axis=-1)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def save_rgb(arr: np.ndarray, path: Path) -> None:
    arr_u8 = np.clip(arr, 0, 255).astype(np.uint8) if arr.dtype != np.uint8 else arr
    Image.fromarray(arr_u8, mode="RGB").save(path, optimize=True)


def save_rgba(arr: np.ndarray, path: Path) -> None:
    arr_u8 = np.clip(arr, 0, 255).astype(np.uint8) if arr.dtype != np.uint8 else arr
    Image.fromarray(arr_u8, mode="RGBA").save(path, optimize=True)


def save_gray(arr: np.ndarray, path: Path) -> None:
    arr_u8 = np.clip(arr * 255.0, 0, 255).astype(np.uint8) if arr.dtype != np.uint8 else arr
    Image.fromarray(arr_u8, mode="L").save(path, optimize=True)


def save_pbr_set(name: str, albedo: np.ndarray, height: np.ndarray, ao: np.ndarray,
                 rough: np.ndarray, metal: np.ndarray, normal_strength: float,
                 export_height: bool = True) -> None:
    save_rgb(np.clip(albedo * 255.0, 0, 255).astype(np.uint8), OUT_DIR / f"T_{name}_Albedo.png")
    save_rgb(height_to_normal(height, normal_strength), OUT_DIR / f"T_{name}_Normal.png")
    orm = np.stack([np.clip(ao, 0.0, 1.0), np.clip(rough, 0.04, 1.0), np.clip(metal, 0.0, 1.0)], axis=-1)
    save_rgb(np.clip(orm * 255.0, 0, 255).astype(np.uint8), OUT_DIR / f"T_{name}_ORM.png")
    if export_height:
        save_gray(normalize01(height), OUT_DIR / f"T_{name}_Height.png")


def make_weathered_concrete(size: int = 2048) -> None:
    """2K cast architectural concrete: formwork panels, recessed tie-cones, rain staining, alkali & spalls."""
    base_n = fbm(size, [(4, 0.36), (8, 0.26), (18, 0.18), (40, 0.11), (96, 0.06), (220, 0.03)], seed=101)
    fine_n = fbm(size, [(48, 0.42), (112, 0.34), (256, 0.24)], seed=107)
    pores = tileable_noise(size, 320, seed=109)
    pinholes = np.clip((0.14 - pores) * 9.0, 0.0, 1.0)

    # Anisotropic vertical rain streaks concentrated below formwork joints
    streak_a = tileable_noise_aniso(size, 42, 3, seed=113)
    streak_b = tileable_noise_aniso(size, 118, 6, seed=119)
    streak_c = tileable_noise_aniso(size, 22, 2, seed=127)
    rain_streak = np.clip(streak_a * 0.45 + streak_b * 0.32 + streak_c * 0.23, 0.0, 1.0)
    rain_mask = np.clip((rain_streak - 0.44) * 2.7, 0.0, 1.0) ** 1.4

    lin = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)
    gy, gx = np.meshgrid(lin, lin, indexing="ij")
    hy = np.minimum((gy * 4.0) % 1.0, 1.0 - ((gy * 4.0) % 1.0))
    hx = np.minimum((gx * 2.0) % 1.0, 1.0 - ((gx * 2.0) % 1.0))
    seam = np.clip(1.0 - np.minimum(hy * 210.0, hx * 140.0), 0.0, 1.0) * 0.78
    below_joint = np.exp(-((gy * 4.0) % 1.0) * 6.8) * np.clip((streak_b - 0.36) * 2.4, 0.0, 1.0)
    rain_mask = np.clip(rain_mask + below_joint * 0.52, 0.0, 1.0)

    # Subtle panel-to-panel pour tone variation (each 2x4 concrete pour differs slightly)
    panel_rng = np.random.default_rng(143).uniform(0.94, 1.06, (4, 2)).astype(np.float32)
    panel_tone = panel_rng[np.floor(gy * 4.0).astype(np.int32) % 4, np.floor(gx * 2.0).astype(np.int32) % 2]

    # Recessed circular form-tie pockets
    ty = ((gy * 4.0) % 1.0) - 0.5
    tx = ((gx * 4.0) % 1.0) - 0.5
    tie_dist = np.sqrt(tx * tx + ty * ty)
    tie_hole = np.clip(1.0 - tie_dist * 28.0, 0.0, 1.0)

    # Chalky alkali efflorescence, spalled concrete patches & fine hairline crazing
    effl = np.clip((fbm(size, [(6, 0.5), (16, 0.3), (40, 0.2)], seed=131) - 0.61) * 3.1, 0.0, 1.0)
    spall_raw = fbm(size, [(10, 0.52), (28, 0.30), (72, 0.18)], seed=139)
    spall = np.clip((spall_raw - 0.68) * 5.2, 0.0, 1.0)
    crack_edge, _ = voronoi_cracks_warped(size, 8, seed=149, warp_amp=0.055)
    hairline = np.clip(1.0 - crack_edge * 34.0, 0.0, 1.0) * np.clip((base_n - 0.36) * 2.2, 0.0, 1.0)

    moss_n = fbm(size, [(6, 0.45), (18, 0.35), (56, 0.20)], seed=157)
    moss_mask = np.clip((moss_n - 0.64) * 3.8, 0.0, 1.0) * (0.35 + 0.65 * rain_mask)

    # Physically calibrated concrete sRGB (~0.42-0.56 -> linear 0.15-0.28)
    col_base = np.array([0.47, 0.455, 0.425], dtype=np.float32)
    col_dark = np.array([0.22, 0.21, 0.195], dtype=np.float32)
    col_effl = np.array([0.62, 0.605, 0.57], dtype=np.float32)
    col_spall = np.array([0.32, 0.305, 0.28], dtype=np.float32)
    col_moss = np.array([0.16, 0.22, 0.12], dtype=np.float32)

    albedo = col_base[None, None, :] * panel_tone[:, :, None] * (0.82 + 0.32 * base_n[:, :, None]) + (fine_n[:, :, None] - 0.5) * 0.06
    albedo = albedo * (1.0 - rain_mask[:, :, None] * 0.42) + col_dark[None, None, :] * (rain_mask[:, :, None] * 0.42)
    albedo = albedo * (1.0 - effl[:, :, None] * 0.44) + col_effl[None, None, :] * (effl[:, :, None] * 0.44)
    albedo = albedo * (1.0 - spall[:, :, None] * 0.55) + col_spall[None, None, :] * (spall[:, :, None] * 0.55)
    albedo = albedo * (1.0 - moss_mask[:, :, None] * 0.72) + col_moss[None, None, :] * (moss_mask[:, :, None] * 0.72)
    albedo *= 1.0 - seam[:, :, None] * 0.38 - tie_hole[:, :, None] * 0.44 - hairline[:, :, None] * 0.48 - pinholes[:, :, None] * 0.16

    height = (
        base_n * 0.34
        + fine_n * 0.26
        - seam * 0.38
        - tie_hole * 0.44
        - spall * 0.42
        - hairline * 0.34
        - pinholes * 0.18
        + moss_mask * 0.20
    )
    ao = np.clip(1.0 - seam * 0.48 - tie_hole * 0.52 - spall * 0.30 - hairline * 0.40 - pinholes * 0.18 - rain_mask * 0.10, 0.22, 1.0)
    rough = np.clip(0.75 + fine_n * 0.16 + spall * 0.12 + effl * 0.08 - rain_mask * 0.14 + moss_mask * 0.12, 0.50, 0.98)
    metal = np.zeros_like(rough)

    save_pbr_set("Concrete_Wall", albedo, height, ao, rough, metal, normal_strength=4.4, export_height=True)


def make_broken_concrete(size: int = 1024) -> None:
    """1K fractured reinforced concrete cross-section: jagged cement matrix + fine crushed aggregate (no cobblestones!)."""
    # Multi-scale fracture terraces + sharp high-frequency gravel chips (48 & 96 cells, NOT coarse 26-cell blobs)
    macro_frac = fbm(size, [(5, 0.42), (12, 0.30), (28, 0.18), (64, 0.10)], seed=211)
    ridge = 1.0 - np.abs(fbm(size, [(10, 0.45), (26, 0.35), (64, 0.20)], seed=217) * 2.0 - 1.0)
    grit_fine = fbm(size, [(64, 0.45), (144, 0.35), (288, 0.20)], seed=223)

    chip_e1, chip_id1 = voronoi_cracks_warped(size, 42, seed=229, warp_amp=0.025)
    chip_e2, chip_id2 = voronoi_cracks_warped(size, 84, seed=233, warp_amp=0.015)
    # Only scattered angular crushed-stone pockets peek out of the dusty cement fracture surface (~30%)
    chip_mask1 = np.clip((chip_e1 - 0.12) * 4.0, 0.0, 1.0) * (chip_id1 > 0.62).astype(np.float32)
    chip_mask2 = np.clip((chip_e2 - 0.15) * 4.5, 0.0, 1.0) * (chip_id2 > 0.58).astype(np.float32)
    agg_mask = np.clip(chip_mask1 * 0.65 + chip_mask2 * 0.45, 0.0, 1.0)

    crevice = np.clip((0.36 - macro_frac) * 3.6, 0.0, 1.0) * (1.0 - agg_mask * 0.6)
    dust = np.clip((ridge - 0.56) * 2.8, 0.0, 1.0)

    c_mortar = np.array([0.43, 0.415, 0.385], dtype=np.float32)
    c_dust = np.array([0.55, 0.53, 0.485], dtype=np.float32)
    c_crev = np.array([0.21, 0.20, 0.185], dtype=np.float32)
    c_stone_d = np.array([0.25, 0.245, 0.235], dtype=np.float32)
    c_stone_l = np.array([0.52, 0.50, 0.46], dtype=np.float32)
    stone_col = c_stone_d[None, None, :] * (1.0 - chip_id1[:, :, None]) + c_stone_l[None, None, :] * chip_id1[:, :, None]

    albedo = c_mortar[None, None, :] * (0.76 + 0.34 * macro_frac[:, :, None] + 0.14 * grit_fine[:, :, None])
    albedo = albedo * (1.0 - dust[:, :, None] * 0.38) + c_dust[None, None, :] * (dust[:, :, None] * 0.38)
    albedo = albedo * (1.0 - agg_mask[:, :, None] * 0.58) + stone_col * (agg_mask[:, :, None] * 0.58)
    albedo = albedo * (1.0 - crevice[:, :, None] * 0.62) + c_crev[None, None, :] * (crevice[:, :, None] * 0.62)

    height = macro_frac * 0.42 + ridge * 0.24 + grit_fine * 0.18 + agg_mask * 0.22 - crevice * 0.38
    ao = np.clip(0.86 - crevice * 0.52 + ridge * 0.14 - (1.0 - grit_fine) * 0.12, 0.24, 1.0)
    rough = np.clip(0.86 + (1.0 - agg_mask) * 0.10 + dust * 0.04, 0.78, 0.99)
    metal = np.zeros_like(rough)
    save_pbr_set("Concrete_Broken", albedo, height, ao, rough, metal, normal_strength=6.0, export_height=True)


def make_damp_plinth_concrete(size: int = 2048) -> None:
    """2K dark wet mossy lower concrete foundation & curb base."""
    base_n = fbm(size, [(5, 0.35), (14, 0.28), (38, 0.20), (104, 0.12), (240, 0.05)], seed=263)
    moss_n = fbm(size, [(6, 0.42), (18, 0.34), (56, 0.24)], seed=269)
    moss_fine = fbm(size, [(48, 0.5), (128, 0.5)], seed=271)
    moss = np.clip((moss_n - 0.44) * 3.1, 0.0, 1.0)
    wet = np.clip((fbm(size, [(4, 0.6), (12, 0.4)], seed=277) - 0.36) * 2.2, 0.0, 1.0)

    c_dark = np.array([0.26, 0.25, 0.23], dtype=np.float32)
    c_moss1 = np.array([0.12, 0.19, 0.085], dtype=np.float32)
    c_moss2 = np.array([0.21, 0.27, 0.125], dtype=np.float32)
    moss_col = c_moss1[None, None, :] * (1.0 - moss_fine[:, :, None]) + c_moss2[None, None, :] * moss_fine[:, :, None]

    albedo = c_dark[None, None, :] * (0.76 + 0.42 * base_n[:, :, None])
    albedo = albedo * (1.0 - moss[:, :, None] * 0.82) + moss_col * (moss[:, :, None] * 0.82)
    albedo *= 1.0 - wet[:, :, None] * 0.26 * (1.0 - moss[:, :, None])

    height = base_n * 0.48 + moss * 0.40 + moss_fine * moss * 0.16
    ao = np.clip(0.62 + 0.38 * base_n - moss * 0.14, 0.30, 1.0)
    rough = np.clip(0.76 - wet * 0.32 + moss * 0.22, 0.34, 0.98)
    metal = np.zeros_like(rough)
    save_pbr_set("Concrete_Mossy", albedo, height, ao, rough, metal, normal_strength=5.4, export_height=True)


def make_rusted_metal(size: int = 1024) -> None:
    """1K corroded iron/rebar with matte flaky oxide and bare gunmetal specular contrast."""
    n1 = fbm(size, [(5, 0.40), (12, 0.28), (32, 0.18), (96, 0.14)], seed=307)
    n2 = fbm(size, [(10, 0.44), (28, 0.34), (80, 0.22)], seed=313)
    flake = fbm(size, [(24, 0.45), (68, 0.35), (160, 0.20)], seed=317)

    rust_mask = np.clip((n1 * 0.72 + n2 * 0.28 - 0.34) * 3.5, 0.0, 1.0)
    deep_rust = np.clip((n2 - 0.52) * 3.0, 0.0, 1.0)

    c_steel = np.array([0.23, 0.24, 0.26], dtype=np.float32)
    c_rust_dark = np.array([0.19, 0.085, 0.048], dtype=np.float32)
    c_rust_orange = np.array([0.37, 0.16, 0.068], dtype=np.float32)

    rust_col = c_rust_dark[None, None, :] * (1.0 - deep_rust[:, :, None]) + c_rust_orange[None, None, :] * deep_rust[:, :, None]
    rust_col *= 0.80 + 0.36 * flake[:, :, None]
    steel_col = c_steel[None, None, :] * (0.85 + 0.30 * flake[:, :, None])

    albedo = steel_col * (1.0 - rust_mask[:, :, None]) + rust_col * rust_mask[:, :, None]
    height = flake * 0.34 + rust_mask * 0.46 + deep_rust * 0.20
    ao = np.clip(0.66 + 0.34 * (1.0 - rust_mask * 0.40) - (1.0 - flake) * 0.16, 0.34, 1.0)
    rough = np.clip(0.28 * (1.0 - rust_mask) + (0.84 + 0.14 * flake) * rust_mask, 0.24, 0.98)
    metal = np.clip((1.0 - rust_mask) ** 1.6 * 0.95, 0.0, 0.96)
    save_pbr_set("Rust_Metal", albedo, height, ao, rough, metal, normal_strength=5.0, export_height=True)


def make_asphalt(size: int = 2048) -> None:
    """2K calibrated weathered tarmac: fine mineral aggregate, meandering cracks, silt dust & crevice moss."""
    fine_grain = fbm(size, [(84, 0.35), (180, 0.35), (360, 0.30)], seed=401)
    pebble_spec = tileable_noise(size, 300, seed=405)
    broad = fbm(size, [(4, 0.44), (10, 0.34), (24, 0.22)], seed=409)
    crack_gate = fbm(size, [(3, 0.55), (8, 0.45)], seed=415)

    edge1, _ = voronoi_cracks_warped(size, 4, seed=419, warp_amp=0.115)
    edge2, _ = voronoi_cracks_warped(size, 9, seed=421, warp_amp=0.078)
    crack_major = np.clip(1.0 - edge1 * 30.0, 0.0, 1.0) * np.clip((crack_gate - 0.30) * 2.5, 0.0, 1.0)
    crack_minor = np.clip(1.0 - edge2 * 38.0, 0.0, 1.0) * np.clip((crack_gate - 0.48) * 3.2, 0.0, 1.0) * 0.72
    crack = np.maximum(crack_major, crack_minor)

    moss_in_crack = np.clip(crack * (0.45 + 0.9 * np.clip((broad - 0.36) * 2.4, 0.0, 1.0)), 0.0, 1.0)
    dust = np.clip((broad - 0.54) * 2.3, 0.0, 1.0) * (1.0 - crack * 0.72)
    oil_dark = np.clip((0.40 - broad) * 2.5, 0.0, 1.0)

    # Calibrated weathered asphalt sRGB ~0.22-0.29 (linear ~0.04-0.07)
    c_asph = np.array([0.225, 0.222, 0.215], dtype=np.float32)
    c_dust = np.array([0.38, 0.35, 0.295], dtype=np.float32)
    c_crack = np.array([0.075, 0.072, 0.068], dtype=np.float32)
    c_moss = np.array([0.155, 0.215, 0.11], dtype=np.float32)

    albedo = c_asph[None, None, :] * (0.74 + 0.42 * fine_grain[:, :, None] + 0.16 * pebble_spec[:, :, None])
    albedo *= 1.0 - oil_dark[:, :, None] * 0.26
    albedo = albedo * (1.0 - dust[:, :, None] * 0.52) + c_dust[None, None, :] * (dust[:, :, None] * 0.52)
    albedo = albedo * (1.0 - crack[:, :, None] * 0.85) + c_crack[None, None, :] * (crack[:, :, None] * 0.85)
    albedo = albedo * (1.0 - moss_in_crack[:, :, None] * 0.74) + c_moss[None, None, :] * (moss_in_crack[:, :, None] * 0.74)

    # Rich high-contrast Height field: raised mineral stones vs deep sunken cracks for GLSL Height-Lerp!
    height = fine_grain * 0.36 + pebble_spec * 0.24 + broad * 0.14 - crack * 0.82
    ao = np.clip(0.94 - crack * 0.66 - (1.0 - fine_grain) * 0.14, 0.18, 1.0)
    rough = np.clip(0.79 + fine_grain * 0.13 + dust * 0.10 - oil_dark * 0.14, 0.54, 0.98)
    metal = np.zeros_like(rough)
    save_pbr_set("Asphalt_Road", albedo, height, ao, rough, metal, normal_strength=6.2, export_height=True)


def make_moss_earth(size: int = 2048) -> None:
    """2K damp forest loam, velvet moss cushions, grit & decomposed leaf mulch."""
    soil_n = fbm(size, [(6, 0.32), (18, 0.28), (54, 0.22), (160, 0.12), (320, 0.06)], seed=503)
    moss_n = fbm(size, [(5, 0.45), (14, 0.35), (42, 0.20)], seed=509)
    mulch_n = fbm(size, [(28, 0.42), (76, 0.36), (180, 0.22)], seed=521)

    moss = np.clip((moss_n - 0.38) * 2.9, 0.0, 1.0)
    leaves = np.clip((mulch_n - 0.56) * 3.4, 0.0, 1.0) * (1.0 - moss * 0.75)

    c_soil = np.array([0.155, 0.13, 0.105], dtype=np.float32)
    c_moss_d = np.array([0.11, 0.175, 0.08], dtype=np.float32)
    c_moss_l = np.array([0.215, 0.275, 0.12], dtype=np.float32)
    c_leaf = np.array([0.32, 0.23, 0.135], dtype=np.float32)

    moss_col = c_moss_d[None, None, :] * (1.0 - soil_n[:, :, None]) + c_moss_l[None, None, :] * soil_n[:, :, None]
    albedo = c_soil[None, None, :] * (0.72 + 0.54 * soil_n[:, :, None])
    albedo = albedo * (1.0 - moss[:, :, None] * 0.86) + moss_col * (moss[:, :, None] * 0.86)
    albedo = albedo * (1.0 - leaves[:, :, None] * 0.65) + c_leaf[None, None, :] * (leaves[:, :, None] * 0.65)

    height = soil_n * 0.46 + moss * 0.38 + mulch_n * 0.16
    ao = np.clip(0.56 + 0.40 * soil_n, 0.28, 1.0)
    rough = np.clip(0.84 + moss * 0.12 - (1.0 - soil_n) * 0.10, 0.65, 0.99)
    metal = np.zeros_like(rough)
    save_pbr_set("Moss_Earth", albedo, height, ao, rough, metal, normal_strength=5.6, export_height=True)


def make_arch_trim_sheet(size: int = 2048) -> None:
    """2K 8-band Horizontal Architectural Trim Sheet (V bands 0..7 from bottom to top in Blender UV).

    Note: PNG row 0 is top (Blender V=1.0), row size-1 is bottom (Blender V=0.0).
    We author in Blender UV coordinates (`v = 1.0 - y_norm`) so Band k lives cleanly at
    V in [k/8, (k+1)/8]:
      Band 0 (V 0.000-0.125): Beveled Window Sill with Drip Groove
      Band 1 (V 0.125-0.250): Precast Concrete Spandrel Fascia
      Band 2 (V 0.250-0.375): Floor Slab Edge & Cantilever Cornice
      Band 3 (V 0.375-0.500): Weathered Moss-Dusted Parapet Coping
      Band 4 (V 0.500-0.625): Fluted Structural Column Trim
      Band 5 (V 0.625-0.750): Chipped Curbstone & Jersey Barrier Face
      Band 6 (V 0.750-0.875): Corroded Steel Frame & Riveted Louver Strip
      Band 7 (V 0.875-1.000): Overpass Expansion Joint & Stained Bridge Coping
    """
    lin = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)
    y_img, u = np.meshgrid(lin, lin, indexing="ij")
    v = 1.0 - y_img  # Blender V: 0 at bottom, 1 at top

    band_f = np.clip(v * 8.0, 0.0, 7.9999)
    band_id = np.floor(band_f).astype(np.int32)
    lv = band_f - band_id  # local V inside each strip [0..1]

    grain = fbm(size, [(16, 0.36), (48, 0.32), (128, 0.20), (256, 0.12)], seed=961)
    wear_n = fbm(size, [(8, 0.48), (24, 0.32), (64, 0.20)], seed=967)
    drip_n = tileable_noise_aniso(size, 64, 4, seed=971)
    moss_n = fbm(size, [(10, 0.50), (32, 0.50)], seed=977)
    rust_n = fbm(size, [(12, 0.45), (36, 0.35), (96, 0.20)], seed=983)

    # Default weathered concrete baseline across all strips
    c_conc = np.array([0.46, 0.445, 0.415], dtype=np.float32)
    c_light = np.array([0.58, 0.56, 0.52], dtype=np.float32)
    c_dark = np.array([0.19, 0.185, 0.17], dtype=np.float32)
    c_moss = np.array([0.15, 0.22, 0.11], dtype=np.float32)
    c_steel = np.array([0.23, 0.24, 0.26], dtype=np.float32)
    c_rust = np.array([0.34, 0.145, 0.065], dtype=np.float32)

    albedo = c_conc[None, None, :] * (0.80 + 0.34 * grain[:, :, None])
    height = 0.50 + (grain - 0.5) * 0.16
    ao = np.full((size, size), 0.90, dtype=np.float32)
    rough = np.clip(0.76 + (grain - 0.5) * 0.18, 0.45, 0.97)
    metal = np.zeros((size, size), dtype=np.float32)

    # Helper for crisp beveled profile ridges along lv
    def smoothstep(a: float, b: float, x: np.ndarray) -> np.ndarray:
        t = np.clip((x - a) / max(b - a, 1e-6), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    # Vertical expansion/panel joints every 0.25 U (4 stones/panels per repeat)
    u_joint = np.minimum((u * 4.0) % 1.0, 1.0 - ((u * 4.0) % 1.0))
    v_seam = np.clip(1.0 - u_joint * 95.0, 0.0, 1.0)

    # Band 0: Beveled Window Sill + Underside Drip Groove
    m0 = band_id == 0
    sill_prof = smoothstep(0.05, 0.18, lv) * (1.0 - smoothstep(0.82, 0.95, lv))
    drip_slot = np.exp(-((lv - 0.20) / 0.045) ** 2)
    edge_chip0 = np.clip((wear_n - 0.56) * 3.0, 0.0, 1.0) * np.exp(-((lv - 0.80) / 0.08) ** 2)
    h0 = 0.35 + sill_prof * 0.52 - drip_slot * 0.42 - edge_chip0 * 0.22 - v_seam * 0.18 + (grain - 0.5) * 0.10
    drip_stain0 = smoothstep(0.55, 0.08, lv) * np.clip((drip_n - 0.32) * 2.4, 0.0, 1.0)
    height = np.where(m0, h0, height)
    ao = np.where(m0, np.clip(0.95 - drip_slot * 0.62 - v_seam * 0.32 - (1.0 - sill_prof) * 0.25, 0.22, 1.0), ao)
    albedo = np.where(m0[:, :, None],
                      albedo * (1.0 - drip_stain0[:, :, None] * 0.45) + c_light[None, None, :] * (edge_chip0[:, :, None] * 0.42),
                      albedo)

    # Band 1: Precast Concrete Spandrel Fascia with recessed shadow reveals
    m1 = band_id == 1
    reveal1 = np.exp(-((lv - 0.16) / 0.035) ** 2) + np.exp(-((lv - 0.84) / 0.035) ** 2)
    h1 = 0.58 - reveal1 * 0.36 - v_seam * 0.26 + (grain - 0.5) * 0.14
    stain1 = np.exp(-np.abs(lv - 0.84) * 9.0) * np.clip((drip_n - 0.30) * 2.3, 0.0, 1.0)
    height = np.where(m1, h1, height)
    ao = np.where(m1, np.clip(0.92 - reveal1 * 0.52 - v_seam * 0.38, 0.25, 1.0), ao)
    albedo = np.where(m1[:, :, None], albedo * (1.0 - stain1[:, :, None] * 0.42 - reveal1[:, :, None] * 0.28), albedo)

    # Band 2: Floor Slab Edge & Cantilever Cornice Lip
    m2 = band_id == 2
    bevel2 = smoothstep(0.04, 0.14, lv) * (1.0 - smoothstep(0.86, 0.96, lv))
    groove2 = np.exp(-((lv - 0.30) / 0.04) ** 2)
    h2 = 0.34 + bevel2 * 0.54 - groove2 * 0.32 - v_seam * 0.18 + (grain - 0.5) * 0.12
    soot2 = (1.0 - smoothstep(0.05, 0.55, lv)) * (0.35 + 0.65 * drip_n)
    height = np.where(m2, h2, height)
    ao = np.where(m2, np.clip(0.94 - groove2 * 0.48 - (1.0 - bevel2) * 0.30, 0.22, 1.0), ao)
    albedo = np.where(m2[:, :, None], albedo * (1.0 - soot2[:, :, None] * 0.46), albedo)

    # Band 3: Weathered Moss-Dusted Parapet Coping
    m3 = band_id == 3
    cap3 = smoothstep(0.08, 0.22, lv) * (1.0 - smoothstep(0.80, 0.94, lv))
    moss3 = np.clip((moss_n - 0.40) * 3.0, 0.0, 1.0) * smoothstep(0.35, 0.85, lv)
    h3 = 0.38 + cap3 * 0.46 - v_seam * 0.34 + moss3 * 0.16 + (grain - 0.5) * 0.14
    height = np.where(m3, h3, height)
    ao = np.where(m3, np.clip(0.90 - v_seam * 0.45 - (1.0 - cap3) * 0.26, 0.24, 1.0), ao)
    albedo = np.where(m3[:, :, None], albedo * (1.0 - moss3[:, :, None] * 0.78) + c_moss[None, None, :] * (moss3[:, :, None] * 0.78), albedo)
    rough = np.where(m3, np.clip(rough + moss3 * 0.18, 0.50, 0.99), rough)

    # Band 4: Fluted Structural Column Trim (vertical cast relief channels)
    m4 = band_id == 4
    flutes = 0.5 + 0.5 * np.cos(u * 16.0 * 2.0 * np.pi)
    flute_mask = smoothstep(0.10, 0.18, lv) * (1.0 - smoothstep(0.82, 0.90, lv))
    h4 = 0.48 + flutes * flute_mask * 0.34 + (grain - 0.5) * 0.10
    height = np.where(m4, h4, height)
    ao = np.where(m4, np.clip(0.68 + 0.28 * flutes * flute_mask + 0.22 * (1.0 - flute_mask), 0.28, 1.0), ao)

    # Band 5: Chipped Curbstone & Jersey Barrier Face
    m5 = band_id == 5
    curb_nose = smoothstep(0.04, 0.16, lv) * (1.0 - smoothstep(0.82, 0.96, lv))
    scuff5 = (1.0 - smoothstep(0.0, 0.45, lv)) * np.clip((wear_n - 0.35) * 2.5, 0.0, 1.0)
    chip5 = np.clip((wear_n - 0.62) * 4.0, 0.0, 1.0) * np.exp(-((lv - 0.84) / 0.09) ** 2)
    moss5 = np.clip((moss_n - 0.48) * 3.0, 0.0, 1.0) * (1.0 - smoothstep(0.0, 0.48, lv))
    h5 = 0.36 + curb_nose * 0.50 - v_seam * 0.38 - chip5 * 0.28 + (grain - 0.5) * 0.14
    height = np.where(m5, h5, height)
    ao = np.where(m5, np.clip(0.90 - v_seam * 0.52 - scuff5 * 0.25, 0.22, 1.0), ao)
    c5 = albedo * (1.0 - scuff5[:, :, None] * 0.45) + c_light[None, None, :] * (chip5[:, :, None] * 0.38)
    c5 = c5 * (1.0 - moss5[:, :, None] * 0.72) + c_moss[None, None, :] * (moss5[:, :, None] * 0.72)
    albedo = np.where(m5[:, :, None], c5, albedo)

    # Band 6: Corroded Galvanized Steel Frame & Riveted Strip
    m6 = band_id == 6
    frame_ridge = smoothstep(0.08, 0.18, lv) * (1.0 - smoothstep(0.82, 0.92, lv))
    center_rib = np.exp(-((lv - 0.50) / 0.07) ** 2)
    rivet_u = ((u * 24.0) % 1.0) - 0.5
    rivet_v = (lv - 0.26) * 4.5
    rivet = np.clip(1.0 - np.sqrt(rivet_u * rivet_u + rivet_v * rivet_v) * 4.2, 0.0, 1.0)
    rust6 = np.clip((rust_n - 0.36) * 3.0, 0.0, 1.0)
    h6 = 0.36 + frame_ridge * 0.36 + center_rib * 0.20 + rivet * 0.16 + rust6 * 0.08
    height = np.where(m6, h6, height)
    ao = np.where(m6, np.clip(0.88 - (1.0 - frame_ridge) * 0.36, 0.24, 1.0), ao)
    steel_mix = c_steel[None, None, :] * (1.0 - rust6[:, :, None]) + c_rust[None, None, :] * rust6[:, :, None]
    albedo = np.where(m6[:, :, None], steel_mix * (0.84 + 0.30 * grain[:, :, None]), albedo)
    rough = np.where(m6, np.clip(0.30 * (1.0 - rust6) + 0.86 * rust6, 0.24, 0.97), rough)
    metal = np.where(m6, np.clip((1.0 - rust6) ** 1.5 * 0.92, 0.0, 0.94), metal)

    # Band 7: Overpass Expansion Joint & Heavy Drainage Coping
    m7 = band_id == 7
    steel_plate = smoothstep(0.36, 0.42, lv) * (1.0 - smoothstep(0.58, 0.64, lv))
    teeth = (np.sin(u * 48.0 * 2.0 * np.pi) > 0.0).astype(np.float32) * np.exp(-((lv - 0.50) / 0.06) ** 2)
    rust7 = np.clip((rust_n - 0.32) * 3.0, 0.0, 1.0)
    stain7 = smoothstep(0.45, 0.04, lv) * np.clip((drip_n - 0.25) * 2.5, 0.0, 1.0)
    h7 = 0.48 + steel_plate * 0.24 - teeth * 0.30 - v_seam * 0.22 + (grain - 0.5) * 0.12
    height = np.where(m7, h7, height)
    ao = np.where(m7, np.clip(0.92 - teeth * 0.56 - v_seam * 0.35 - stain7 * 0.18, 0.20, 1.0), ao)
    plate_col = c_steel[None, None, :] * (1.0 - rust7[:, :, None]) + c_rust[None, None, :] * rust7[:, :, None]
    c7 = albedo * (1.0 - stain7[:, :, None] * 0.52)
    c7 = c7 * (1.0 - steel_plate[:, :, None]) + plate_col * steel_plate[:, :, None]
    albedo = np.where(m7[:, :, None], c7, albedo)
    rough = np.where(m7, np.clip(rough * (1.0 - steel_plate) + (0.34 * (1.0 - rust7) + 0.86 * rust7) * steel_plate, 0.28, 0.98), rough)
    metal = np.where(m7, np.clip(steel_plate * (1.0 - rust7) ** 1.5 * 0.88, 0.0, 0.92), metal)

    save_pbr_set("Arch_Trim", albedo, height, ao, rough, metal, normal_strength=5.2, export_height=True)


def make_decal_atlas(size: int = 2048) -> None:
    """2K 2x2 Weathering Mesh Decal Atlas (RGBA Albedo + Normal + ORM).

    Blender UV quadrant layout (V=1 top, V=0 bottom):
      Top-Left     U[0.0..0.5], V[0.5..1.0]: Under-sill dark gravity rain & soot streaks
      Top-Right    U[0.5..1.0], V[0.5..1.0]: Rebar rust bleed streaks
      Bottom-Left  U[0.0..0.5], V[0.0..0.5]: Spalled concrete cavity exposing rough aggregate
      Bottom-Right U[0.5..1.0], V[0.0..0.5]: Faded cracked weathered asphalt lane marking
    """
    half = size // 2
    lin = np.linspace(0.0, 1.0, half, endpoint=False, dtype=np.float32)
    ly, lx = np.meshgrid(lin, lin, indexing="ij")  # ly=0 top of quadrant, ly=1 bottom

    # Shared edge fade mask so no decal quad ever shows a hard rectangular border
    edge_x = np.sin(np.clip(lx, 0.0, 1.0) * np.pi) ** 0.7
    edge_y = np.sin(np.clip(ly, 0.0, 1.0) * np.pi) ** 0.7

    rgba = np.zeros((size, size, 4), dtype=np.float32)
    height = np.full((size, size), 0.5, dtype=np.float32)
    ao = np.ones((size, size), dtype=np.float32)
    rough = np.full((size, size), 0.82, dtype=np.float32)
    metal = np.zeros((size, size), dtype=np.float32)

    # --- Quadrant (0, 0): Under-sill dark rain & soot streaks ---
    st1 = tileable_noise_aniso(half, 36, 3, seed=1101)
    st2 = tileable_noise_aniso(half, 96, 6, seed=1103)
    gr = fbm(half, [(16, 0.5), (48, 0.5)], seed=1109)
    # Strongest right below window sill (ly near 0.04..0.20), tapering irregularly downward
    top_in = np.clip(ly / 0.06, 0.0, 1.0)
    drip_len = 0.25 + 0.68 * np.clip(st1 * 0.65 + st2 * 0.35, 0.0, 1.0)
    vert_env = np.clip(1.0 - (ly / np.maximum(drip_len, 0.05)) ** 1.35, 0.0, 1.0) * top_in
    streak_sig = np.clip((st1 * 0.55 + st2 * 0.45 - 0.28) * 2.4, 0.0, 1.0)
    a00 = np.clip(vert_env * (0.35 + 0.85 * streak_sig) * (edge_x ** 1.2) * 0.86, 0.0, 0.88)
    # Dark charcoal-olive rain grime
    c00 = np.stack([
        0.10 + 0.06 * gr,
        0.105 + 0.07 * gr,
        0.09 + 0.045 * gr,
    ], axis=-1)
    rgba[:half, :half, :3] = c00
    rgba[:half, :half, 3] = a00
    height[:half, :half] = 0.5 - a00 * 0.06
    ao[:half, :half] = 1.0 - a00 * 0.38
    rough[:half, :half] = 0.68 + gr * 0.18

    # --- Quadrant (0, 1) [Top-Right]: Rebar Rust Bleed Streaks ---
    rs1 = tileable_noise_aniso(half, 28, 3, seed=1117)
    rs2 = tileable_noise_aniso(half, 84, 7, seed=1123)
    rf = fbm(half, [(12, 0.45), (36, 0.35), (96, 0.20)], seed=1129)
    # Concentrated around 3 rebar exit points along top edge (lx ~ 0.26, 0.52, 0.76)
    src = (
        np.exp(-((lx - 0.26) / 0.14) ** 2)
        + np.exp(-((lx - 0.52) / 0.16) ** 2)
        + np.exp(-((lx - 0.76) / 0.13) ** 2)
    )
    src = np.clip(src, 0.0, 1.0)
    r_len = 0.22 + 0.72 * np.clip(rs1 * 0.6 + rs2 * 0.4, 0.0, 1.0)
    r_env = np.clip(1.0 - (ly / np.maximum(r_len, 0.05)) ** 1.25, 0.0, 1.0) * np.clip(ly / 0.05, 0.0, 1.0)
    a01 = np.clip(src * r_env * (0.40 + 0.90 * rs2) * (edge_x ** 1.1) * 0.92, 0.0, 0.92)
    c_rust_d = np.array([0.19, 0.075, 0.038], dtype=np.float32)
    c_rust_o = np.array([0.40, 0.155, 0.055], dtype=np.float32)
    c01 = c_rust_d[None, None, :] * (1.0 - rf[:, :, None]) + c_rust_o[None, None, :] * rf[:, :, None]
    rgba[:half, half:, :3] = c01
    rgba[:half, half:, 3] = a01
    height[:half, half:] = 0.5 + a01 * 0.08 * rf
    ao[:half, half:] = 1.0 - a01 * 0.28
    rough[:half, half:] = 0.88 + 0.08 * rf

    # --- Quadrant (1, 0) [Bottom-Left]: Spalled Concrete Cavity Patch ---
    sp_n = fbm(half, [(5, 0.45), (14, 0.30), (36, 0.15), (96, 0.10)], seed=1151)
    sp_fine = fbm(half, [(42, 0.5), (112, 0.5)], seed=1153)
    rad = np.sqrt(((lx - 0.5) * 2.15) ** 2 + ((ly - 0.5) * 2.25) ** 2) + (sp_n - 0.5) * 0.68
    cavity = np.clip((0.76 - rad) * 4.8, 0.0, 1.0)
    rim = np.clip((0.86 - rad) * 5.0, 0.0, 1.0) - cavity
    a10 = np.clip((cavity + rim * 0.65) * edge_x * edge_y, 0.0, 0.96)
    c_cav = np.array([0.24, 0.225, 0.205], dtype=np.float32) * (0.76 + 0.44 * sp_fine[:, :, None])
    c_rim = np.array([0.52, 0.50, 0.46], dtype=np.float32)
    c10 = c_cav * (1.0 - rim[:, :, None] * 0.7) + c_rim[None, None, :] * (rim[:, :, None] * 0.7)
    rgba[half:, :half, :3] = c10
    rgba[half:, :half, 3] = a10
    height[half:, :half] = 0.5 - cavity * 0.42 + rim * 0.12 + sp_fine * cavity * 0.14
    ao[half:, :half] = np.clip(1.0 - cavity * 0.55, 0.32, 1.0)
    rough[half:, :half] = 0.90 + 0.06 * sp_fine

    # --- Quadrant (1, 1) [Bottom-Right]: Faded Cracked Road Lane Marking ---
    wear_r = fbm(half, [(6, 0.40), (18, 0.32), (56, 0.28)], seed=1163)
    cr_e, _ = voronoi_cracks_warped(half, 7, seed=1171, warp_amp=0.06)
    cr_cut = np.clip(cr_e * 12.0, 0.0, 1.0)
    # Two thin weathered centerlines running vertically (along road length) with heavy decades-old abrasion
    stripe_l = np.exp(-((lx - 0.42) / 0.055) ** 4)
    stripe_r = np.exp(-((lx - 0.58) / 0.055) ** 4)
    stripes = np.clip(stripe_l + stripe_r, 0.0, 1.0)
    paint_survive = np.clip((wear_r - 0.34) * 2.6, 0.0, 1.0) * cr_cut * (edge_y ** 1.1)
    a11 = np.clip(stripes * paint_survive * 0.76, 0.0, 0.78)
    # Desaturated bleached yellow-ochre faded road paint (NEVER bright modern yellow!)
    c11 = np.array([0.48, 0.41, 0.24], dtype=np.float32)[None, None, :] * (0.82 + 0.32 * wear_r[:, :, None])
    rgba[half:, half:, :3] = c11
    rgba[half:, half:, 3] = a11
    height[half:, half:] = 0.5 + a11 * 0.05
    ao[half:, half:] = 0.94 - (1.0 - cr_cut) * 0.30
    rough[half:, half:] = 0.80 + 0.14 * (1.0 - wear_r)

    save_rgba(np.clip(rgba * 255.0, 0, 255).astype(np.uint8), OUT_DIR / "T_Decal_Atlas_RGBA.png")
    save_rgb(height_to_normal(height, strength=4.6), OUT_DIR / "T_Decal_Atlas_Normal.png")
    orm = np.stack([np.clip(ao, 0.0, 1.0), np.clip(rough, 0.04, 1.0), np.clip(metal, 0.0, 1.0)], axis=-1)
    save_rgb(np.clip(orm * 255.0, 0, 255).astype(np.uint8), OUT_DIR / "T_Decal_Atlas_ORM.png")


def make_bark(size: int = 1024) -> None:
    """1K deeply fissured deciduous urban-wild tree bark."""
    r1 = tileable_noise_aniso(size, 20, 3, seed=601)
    r2 = tileable_noise_aniso(size, 48, 8, seed=607)
    r3 = tileable_noise_aniso(size, 112, 20, seed=611)
    ridge_v = r1 * 0.50 + r2 * 0.30 + r3 * 0.20
    fissure = np.clip((0.46 - ridge_v) * 4.6, 0.0, 1.0)
    moss = np.clip((fbm(size, [(5, 0.55), (16, 0.45)], seed=613) - 0.56) * 3.0, 0.0, 1.0) * (0.35 + 0.65 * fissure)

    c_bark = np.array([0.24, 0.205, 0.165], dtype=np.float32)
    c_fiss = np.array([0.085, 0.075, 0.06], dtype=np.float32)
    c_moss = np.array([0.155, 0.225, 0.105], dtype=np.float32)

    albedo = c_bark[None, None, :] * (0.76 + 0.44 * ridge_v[:, :, None])
    albedo = albedo * (1.0 - fissure[:, :, None] * 0.76) + c_fiss[None, None, :] * (fissure[:, :, None] * 0.76)
    albedo = albedo * (1.0 - moss[:, :, None] * 0.72) + c_moss[None, None, :] * (moss[:, :, None] * 0.72)

    height = ridge_v * 0.68 - fissure * 0.48 + moss * 0.14
    ao = np.clip(0.88 - fissure * 0.56, 0.24, 1.0)
    rough = np.clip(0.82 + fissure * 0.14, 0.72, 0.99)
    metal = np.zeros_like(rough)
    save_pbr_set("Tree_Bark", albedo, height, ao, rough, metal, normal_strength=6.2, export_height=False)


def make_water_normal(size: int = 512) -> None:
    """Tileable multi-octave capillary ripple normal map for rain-puddle wind animation."""
    h1 = fbm(size, [(6, 0.45), (12, 0.30), (24, 0.16), (48, 0.09)], seed=701)
    h2 = fbm(size, [(8, 0.40), (18, 0.35), (36, 0.25)], seed=709)
    save_rgb(height_to_normal(h1, strength=3.6), OUT_DIR / "T_Water_Ripple_A.png")
    save_rgb(height_to_normal(h2, strength=2.8), OUT_DIR / "T_Water_Ripple_B.png")


def make_leaf_sprig_atlas(size: int = 1024) -> None:
    """1K crisp botanical twig-and-leaf sprig alpha sheet (low-saturation olive/moss/ochre)."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    rng = np.random.default_rng(809)
    sc = size / 512.0

    stem_pts = []
    for i in range(20):
        t = i / 19.0
        x = size * (0.50 + 0.03 * np.sin(t * 4.2))
        y = size * (0.97 - t * 0.88)
        stem_pts.append((x, y))
    for i in range(len(stem_pts) - 1):
        w = max(2, int((6 - i * 0.22) * sc))
        draw.line([stem_pts[i], stem_pts[i + 1]], fill=(66, 54, 38, 255), width=w)

    def paint_leaf(cx: float, cy: float, angle: float, length: float, width: float, tone: tuple[int, int, int]) -> None:
        ca, sa = np.cos(angle), np.sin(angle)
        pts = []
        steps = 24
        for s in range(steps):
            u = s / (steps - 1)
            profile = np.sin(u * np.pi) ** 0.78 * (1.0 - 0.25 * u)
            serr = 1.0 + 0.065 * np.sin(u * 28.0)
            lx = u * length
            ly = profile * width * 0.5 * serr
            pts.append((cx + lx * ca - ly * sa, cy + lx * sa + ly * ca))
        for s in range(steps - 1, -1, -1):
            u = s / (steps - 1)
            profile = np.sin(u * np.pi) ** 0.78 * (1.0 - 0.25 * u)
            serr = 1.0 + 0.065 * np.sin(u * 28.0)
            lx = u * length
            ly = -profile * width * 0.5 * serr
            pts.append((cx + lx * ca - ly * sa, cy + lx * sa + ly * ca))
        draw.polygon(pts, fill=(*tone, 255))
        tip_x = cx + length * 0.94 * ca
        tip_y = cy + length * 0.94 * sa
        vein_col = (min(255, tone[0] + 22), min(255, tone[1] + 24), min(255, tone[2] + 10), 255)
        draw.line([(cx, cy), (tip_x, tip_y)], fill=vein_col, width=max(2, int(1.6 * sc)))
        for v in (0.22, 0.40, 0.58, 0.74, 0.86):
            vx = cx + length * v * ca
            vy = cy + length * v * sa
            for side in (-1, 1):
                ang_v = angle + side * 0.68
                vl = width * 0.44 * np.sin(v * np.pi)
                draw.line([(vx, vy), (vx + vl * np.cos(ang_v), vy + vl * np.sin(ang_v))], fill=vein_col, width=max(1, int(sc)))

    palette = [
        (70, 90, 50),
        (56, 77, 42),
        (84, 98, 54),
        (100, 92, 54),
        (48, 66, 38),
    ]
    specs = [
        (0.18, -0.78, 128, 62), (0.20, 0.75, 124, 60),
        (0.36, -0.68, 152, 72), (0.38, 0.66, 148, 70),
        (0.54, -0.60, 146, 68), (0.56, 0.58, 142, 66),
        (0.71, -0.50, 126, 58), (0.73, 0.48, 120, 56),
        (0.84, -0.36, 98, 46),  (0.85, 0.34, 96, 46),
        (0.90, 0.0, 114, 52),
    ]
    for t, side_ang, length, width in specs:
        idx = min(len(stem_pts) - 1, int(t * (len(stem_pts) - 1)))
        bx, by = stem_pts[idx]
        angle = -np.pi * 0.5 + side_ang + float(rng.uniform(-0.07, 0.07))
        tone = palette[int(rng.integers(0, len(palette)))]
        paint_leaf(bx, by, angle, length * sc, width * sc, tone)

    arr = np.array(img, dtype=np.float32)
    grain = (fbm(size, [(24, 0.5), (72, 0.5)], seed=821) - 0.5) * 24.0
    mask = arr[:, :, 3] > 20
    for c in range(3):
        arr[:, :, c] = np.where(mask, np.clip(arr[:, :, c] + grain, 18, 215), 0)
    rgb_dil = np.array(Image.fromarray(arr[:, :, :3].astype(np.uint8), mode="RGB").filter(ImageFilter.MaxFilter(7)))
    final = np.zeros((size, size, 4), dtype=np.uint8)
    for c in range(3):
        final[:, :, c] = np.where(mask, arr[:, :, c].astype(np.uint8), rgb_dil[:, :, c])
    final[:, :, 3] = arr[:, :, 3].astype(np.uint8)
    save_rgba(final, OUT_DIR / "T_Leaf_Sprig_RGBA.png")


def make_fern_frond_atlas(size: int = 1024) -> None:
    """1K woodland fern frond alpha texture with crisp pinnate leaflets."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    sc = size / 512.0

    draw.line([(size * 0.5, size * 0.98), (size * 0.5, size * 0.06)], fill=(54, 72, 38, 255), width=max(4, int(4 * sc)))
    pairs = 24
    for i in range(pairs):
        t = i / (pairs - 1)
        y = size * (0.90 - t * 0.80)
        env = np.sin(np.clip(t * 0.92 + 0.08, 0.0, 1.0) * np.pi) ** 0.72
        pinna_len = size * 0.40 * env
        pinna_w = max(5.0, 17.0 * (1.0 - 0.55 * t)) * sc
        for side in (-1, 1):
            ang = (-0.28 - 0.24 * t) if side > 0 else (np.pi + 0.28 + 0.24 * t)
            ca, sa = np.cos(ang), np.sin(ang)
            pts = []
            for k in range(12):
                u = k / 11.0
                w = np.sin(u * np.pi) ** 0.65 * pinna_w * (1.0 - 0.4 * u)
                lx = u * pinna_len
                pts.append((size * 0.5 + lx * ca - w * sa, y + lx * sa + w * ca))
            for k in range(11, -1, -1):
                u = k / 11.0
                w = np.sin(u * np.pi) ** 0.65 * pinna_w * (1.0 - 0.4 * u)
                lx = u * pinna_len
                pts.append((size * 0.5 + lx * ca + w * sa, y + lx * sa - w * ca))
            g_shift = int(t * 18)
            col = (50 + g_shift // 2, 72 + g_shift, 36 + g_shift // 3, 255)
            draw.polygon(pts, fill=col)

    arr = np.array(img, dtype=np.float32)
    mask = arr[:, :, 3] > 20
    grain = (fbm(size, [(32, 0.6), (96, 0.4)], seed=853) - 0.5) * 20.0
    for c in range(3):
        arr[:, :, c] = np.where(mask, np.clip(arr[:, :, c] + grain, 15, 198), 0)
    rgb_dil = np.array(Image.fromarray(arr[:, :, :3].astype(np.uint8)).filter(ImageFilter.MaxFilter(7)))
    out = np.zeros((size, size, 4), dtype=np.uint8)
    for c in range(3):
        out[:, :, c] = np.where(mask, arr[:, :, c].astype(np.uint8), rgb_dil[:, :, c])
    out[:, :, 3] = arr[:, :, 3].astype(np.uint8)
    save_rgba(out, OUT_DIR / "T_Fern_Frond_RGBA.png")


def make_vine_leaf_atlas(size: int = 1024) -> None:
    """1K hanging ivy / Virginia creeper curtain sheet with layered 3-lobed leaves."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    rng = np.random.default_rng(907)
    sc = size / 512.0

    for sx_base in (0.24, 0.52, 0.78):
        pts = []
        for i in range(26):
            t = i / 25.0
            x = size * (sx_base + 0.05 * np.sin(t * 7.0 + sx_base * 9.0))
            y = size * (0.02 + t * 0.94)
            pts.append((x, y))
        draw.line(pts, fill=(56, 50, 35, 255), width=max(3, int(3 * sc)))

        for i in range(2, 24):
            bx, by = pts[i]
            for side in (-1, 1):
                if rng.random() < 0.24:
                    continue
                ang = np.pi * 0.5 + side * float(rng.uniform(0.35, 1.05))
                rad = float(rng.uniform(22.0, 44.0)) * sc
                ca, sa = np.cos(ang), np.sin(ang)
                poly = []
                for k in range(20):
                    th = (k / 20.0) * 2.0 * np.pi
                    r = rad * (0.62 + 0.34 * np.cos(th) + 0.22 * np.cos(3.0 * th))
                    lx = r * np.cos(th) + rad * 0.55
                    ly = r * np.sin(th) * 0.82
                    poly.append((bx + lx * ca - ly * sa, by + lx * sa + ly * ca))
                tones = [(50, 70, 39), (66, 82, 44), (42, 60, 34), (84, 80, 46)]
                col = tones[int(rng.integers(0, len(tones)))]
                draw.polygon(poly, fill=(*col, 255))
                draw.line([(bx, by), (bx + rad * 1.15 * ca, by + rad * 1.15 * sa)],
                          fill=(col[0] + 18, col[1] + 20, col[2] + 10, 255), width=max(1, int(sc)))

    arr = np.array(img, dtype=np.float32)
    mask = arr[:, :, 3] > 20
    rgb_dil = np.array(Image.fromarray(arr[:, :, :3].astype(np.uint8)).filter(ImageFilter.MaxFilter(7)))
    out = np.zeros((size, size, 4), dtype=np.uint8)
    for c in range(3):
        out[:, :, c] = np.where(mask, arr[:, :, c].astype(np.uint8), rgb_dil[:, :, c])
    out[:, :, 3] = arr[:, :, 3].astype(np.uint8)
    save_rgba(out, OUT_DIR / "T_Vine_Curtain_RGBA.png")


def make_deer_coat(size: int = 512) -> None:
    """Natural matte warm-taupe deer coat with lighter belly/rump."""
    n = fbm(size, [(8, 0.5), (24, 0.3), (64, 0.2)], seed=941)
    gy, _ = np.meshgrid(np.linspace(0, 1, size, endpoint=False), np.linspace(0, 1, size, endpoint=False), indexing="ij")
    c_back = np.array([0.34, 0.24, 0.16], dtype=np.float32)
    c_belly = np.array([0.58, 0.52, 0.44], dtype=np.float32)
    belly_mix = np.clip((gy - 0.62) * 3.2, 0.0, 1.0)
    albedo = c_back[None, None, :] * (1.0 - belly_mix[:, :, None]) + c_belly[None, None, :] * belly_mix[:, :, None]
    albedo *= 0.85 + 0.28 * n[:, :, None]
    rough = np.clip(0.84 + 0.14 * n, 0.78, 0.98)
    ao = np.clip(0.78 + 0.22 * n, 0.5, 1.0)
    metal = np.zeros_like(rough)
    save_pbr_set("Deer_Coat", albedo, n, ao, rough, metal, normal_strength=2.0, export_height=False)


def save_preview_sheet() -> None:
    """Build a 2x4 visual audit contact sheet of the newly authored 2K maps."""
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    tiles = [
        ("Concrete_Wall 2K", OUT_DIR / "T_Concrete_Wall_Albedo.png"),
        ("Concrete_Broken 1K (Fixed)", OUT_DIR / "T_Concrete_Broken_Albedo.png"),
        ("Asphalt_Road 2K", OUT_DIR / "T_Asphalt_Road_Albedo.png"),
        ("Asphalt Height 2K", OUT_DIR / "T_Asphalt_Road_Height.png"),
        ("Arch_Trim 2K Albedo", OUT_DIR / "T_Arch_Trim_Albedo.png"),
        ("Arch_Trim 2K Normal", OUT_DIR / "T_Arch_Trim_Normal.png"),
        ("Decal_Atlas 2K (on concrete)", OUT_DIR / "T_Decal_Atlas_RGBA.png"),
        ("Decal_Atlas 2K Normal", OUT_DIR / "T_Decal_Atlas_Normal.png"),
    ]
    tw, th = 360, 360
    sheet = Image.new("RGB", (tw * 4, th * 2), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    for idx, (label, path) in enumerate(tiles):
        im = Image.open(path).resize((tw, th), Image.Resampling.LANCZOS)
        if im.mode == "RGBA":
            bg = Image.new("RGB", (tw, th), (118, 114, 106))
            bg.paste(im, mask=im.split()[3])
            im = bg
        else:
            im = im.convert("RGB")
        x = (idx % 4) * tw
        y = (idx // 4) * th
        sheet.paste(im, (x, y))
        draw.rectangle([x, y, x + tw, y + 24], fill=(12, 12, 12))
        draw.text((x + 8, y + 6), label, fill=(235, 228, 210))
    sheet.save(REVIEW_DIR / "textures_v2_sheet.png", optimize=True)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_weathered_concrete(2048)
    make_broken_concrete(1024)
    make_damp_plinth_concrete(2048)
    make_rusted_metal(1024)
    make_asphalt(2048)
    make_moss_earth(2048)
    make_arch_trim_sheet(2048)
    make_decal_atlas(2048)
    make_bark(1024)
    make_water_normal(512)
    make_leaf_sprig_atlas(1024)
    make_fern_frond_atlas(1024)
    make_vine_leaf_atlas(1024)
    make_deer_coat(512)
    save_preview_sheet()
    files = sorted(OUT_DIR.glob("*.png"))
    print(f"Generated {len(files)} texture maps in {time.perf_counter() - t0:.1f}s -> {OUT_DIR}")
    for f in files:
        print(f"  {f.name}: {f.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
