"""Generate physically-based procedural texture sets for Reclaimed Avenue.

Outputs sRGB Albedo, OpenGL Y+ Normal, and glTF ORM (R=AO, G=Roughness, B=Metallic)
plus crisp alpha-masked botanical sheets under textures/.
"""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OUT_DIR = Path(__file__).resolve().parent.parent / "textures"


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
    """Domain-warped periodic Worley cracks that wiggle organically like fractured asphalt."""
    rng = np.random.default_rng(seed)
    pts_y = (np.arange(cells)[:, None] + rng.uniform(0.10, 0.90, (cells, cells))) / cells
    pts_x = (np.arange(cells)[None, :] + rng.uniform(0.10, 0.90, (cells, cells))) / cells
    cell_val = rng.random((cells, cells)).astype(np.float32)

    gy, gx = np.meshgrid(
        np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32),
        np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32),
        indexing="ij",
    )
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
            py = pts_y[ny, nx]
            px = pts_x[ny, nx]
            diff_y = gy - py
            diff_y -= np.round(diff_y)
            diff_x = gx - px
            diff_x -= np.round(diff_x)
            dist = np.sqrt(diff_x * diff_x + diff_y * diff_y)
            closer = dist < d1
            d2 = np.where(closer, d1, np.minimum(d2, dist))
            d1 = np.where(closer, dist, d1)
            cid = np.where(closer, cell_val[ny, nx], cid)

    edge = np.clip((d2 - d1) * cells, 0.0, 1.0)
    return edge, cid


def voronoi_cracks(size: int, cells: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Periodic Worley F2-F1 edge distance (0 at crack) and cell ID hash."""
    rng = np.random.default_rng(seed)
    pts_y = (np.arange(cells)[:, None] + rng.uniform(0.12, 0.88, (cells, cells))) / cells
    pts_x = (np.arange(cells)[None, :] + rng.uniform(0.12, 0.88, (cells, cells))) / cells
    cell_val = rng.random((cells, cells)).astype(np.float32)

    gy, gx = np.meshgrid(
        np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32),
        np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32),
        indexing="ij",
    )
    cy = np.floor(gy * cells).astype(np.int32)
    cx = np.floor(gx * cells).astype(np.int32)

    d1 = np.full((size, size), 10.0, dtype=np.float32)
    d2 = np.full((size, size), 10.0, dtype=np.float32)
    cid = np.zeros((size, size), dtype=np.float32)

    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            ny = (cy + dy) % cells
            nx = (cx + dx) % cells
            py = pts_y[ny, nx]
            px = pts_x[ny, nx]
            diff_y = gy - py
            diff_y -= np.round(diff_y)
            diff_x = gx - px
            diff_x -= np.round(diff_x)
            dist = np.sqrt(diff_x * diff_x + diff_y * diff_y)
            closer = dist < d1
            d2 = np.where(closer, d1, np.minimum(d2, dist))
            d1 = np.where(closer, dist, d1)
            cid = np.where(closer, cell_val[ny, nx], cid)

    edge = np.clip((d2 - d1) * cells, 0.0, 1.0)
    return edge, cid


def height_to_normal(height: np.ndarray, strength: float = 3.0) -> np.ndarray:
    """Convert periodic height field to OpenGL Y+ tangent-space normal RGB uint8."""
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5 * strength
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5 * strength
    # Image row increases downward; OpenGL tangent +Y points upward -> flip dy sign
    nx = -dx
    ny = dy
    nz = np.ones_like(height)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    rgb = np.stack([(nx * inv_len) * 0.5 + 0.5, (ny * inv_len) * 0.5 + 0.5, (nz * inv_len) * 0.5 + 0.5], axis=-1)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def save_rgb(arr: np.ndarray, path: Path) -> None:
    arr_u8 = np.clip(arr, 0, 255).astype(np.uint8) if arr.dtype != np.uint8 else arr
    Image.fromarray(arr_u8, mode="RGB").save(path, optimize=True)


def save_rgba(arr: np.ndarray, path: Path) -> None:
    arr_u8 = np.clip(arr, 0, 255).astype(np.uint8) if arr.dtype != np.uint8 else arr
    Image.fromarray(arr_u8, mode="RGBA").save(path, optimize=True)


def save_pbr_set(name: str, albedo: np.ndarray, height: np.ndarray, ao: np.ndarray,
                 rough: np.ndarray, metal: np.ndarray, normal_strength: float) -> None:
    save_rgb(np.clip(albedo * 255.0, 0, 255).astype(np.uint8), OUT_DIR / f"T_{name}_Albedo.png")
    save_rgb(height_to_normal(height, normal_strength), OUT_DIR / f"T_{name}_Normal.png")
    orm = np.stack([np.clip(ao, 0.0, 1.0), np.clip(rough, 0.04, 1.0), np.clip(metal, 0.0, 1.0)], axis=-1)
    save_rgb(np.clip(orm * 255.0, 0, 255).astype(np.uint8), OUT_DIR / f"T_{name}_ORM.png")


def make_weathered_concrete(size: int = 1024) -> None:
    """Architectural concrete with formwork seams, rain streaks, efflorescence, spalling, and lower moss."""
    base_n = fbm(size, [(4, 0.40), (8, 0.28), (16, 0.18), (32, 0.10), (64, 0.05), (128, 0.03)], seed=101)
    fine_n = fbm(size, [(32, 0.45), (64, 0.35), (128, 0.20)], seed=107)
    # True anisotropic vertical rain streaks (high X freq, low Y freq -> realistic gravity staining)
    streak_a = tileable_noise_aniso(size, 36, 3, seed=113)
    streak_b = tileable_noise_aniso(size, 96, 6, seed=119)
    streak_c = tileable_noise_aniso(size, 18, 2, seed=127)
    rain_streak = np.clip(streak_a * 0.45 + streak_b * 0.30 + streak_c * 0.25, 0.0, 1.0)
    rain_mask = np.clip((rain_streak - 0.42) * 2.8, 0.0, 1.0) ** 1.35

    # Formwork horizontal & vertical panel joints + tie holes
    gy, gx = np.meshgrid(np.linspace(0, 1, size, endpoint=False), np.linspace(0, 1, size, endpoint=False), indexing="ij")
    hy = np.minimum((gy * 4.0) % 1.0, 1.0 - ((gy * 4.0) % 1.0))
    hx = np.minimum((gx * 2.0) % 1.0, 1.0 - ((gx * 2.0) % 1.0))
    seam = np.clip(1.0 - np.minimum(hy * 170.0, hx * 120.0), 0.0, 1.0) * 0.72
    # Rain drips intensify right below each horizontal formwork joint
    below_joint = np.exp(-((gy * 4.0) % 1.0) * 6.5) * np.clip((streak_b - 0.35) * 2.4, 0.0, 1.0)
    rain_mask = np.clip(rain_mask + below_joint * 0.55, 0.0, 1.0)

    # Tie-rod circular pockets
    ty = ((gy * 4.0) % 1.0) - 0.5
    tx = ((gx * 4.0) % 1.0) - 0.5
    tie_dist = np.sqrt(tx * tx + ty * ty)
    tie_hole = np.clip(1.0 - tie_dist * 24.0, 0.0, 1.0)

    # Efflorescence (pale chalky alkali blooms) & spalling cavities
    effl = np.clip((fbm(size, [(6, 0.5), (14, 0.3), (32, 0.2)], seed=131) - 0.60) * 3.2, 0.0, 1.0)
    spall_raw = fbm(size, [(10, 0.55), (24, 0.3), (64, 0.15)], seed=139)
    spall = np.clip((spall_raw - 0.67) * 5.0, 0.0, 1.0)
    crack_edge, _ = voronoi_cracks(size, 9, seed=149)
    hairline = np.clip(1.0 - crack_edge * 28.0, 0.0, 1.0) * np.clip((base_n - 0.35) * 2.0, 0.0, 1.0)

    # Moss blotches scattered softly (non-directional so tileable walls look organic)
    moss_n = fbm(size, [(6, 0.45), (16, 0.35), (48, 0.20)], seed=157)
    moss_mask = np.clip((moss_n - 0.62) * 3.8, 0.0, 1.0) * (0.35 + 0.65 * rain_mask)

    # Color composition (low-saturation concrete browns & greys)
    col_base = np.array([0.46, 0.45, 0.42], dtype=np.float32)
    col_dark = np.array([0.23, 0.22, 0.20], dtype=np.float32)
    col_effl = np.array([0.64, 0.63, 0.59], dtype=np.float32)
    col_spall = np.array([0.33, 0.31, 0.28], dtype=np.float32)
    col_moss = np.array([0.16, 0.22, 0.12], dtype=np.float32)

    albedo = col_base[None, None, :] * (0.78 + 0.36 * base_n[:, :, None]) + (fine_n[:, :, None] - 0.5) * 0.07
    albedo = albedo * (1.0 - rain_mask[:, :, None] * 0.42) + col_dark[None, None, :] * (rain_mask[:, :, None] * 0.42)
    albedo = albedo * (1.0 - effl[:, :, None] * 0.48) + col_effl[None, None, :] * (effl[:, :, None] * 0.48)
    albedo = albedo * (1.0 - spall[:, :, None] * 0.55) + col_spall[None, None, :] * (spall[:, :, None] * 0.55)
    albedo = albedo * (1.0 - moss_mask[:, :, None] * 0.72) + col_moss[None, None, :] * (moss_mask[:, :, None] * 0.72)
    albedo *= (1.0 - seam[:, :, None] * 0.36 - tie_hole[:, :, None] * 0.42 - hairline[:, :, None] * 0.45)

    height = (
        base_n * 0.35
        + fine_n * 0.28
        - seam * 0.35
        - tie_hole * 0.42
        - spall * 0.38
        - hairline * 0.30
        + moss_mask * 0.22
    )
    ao = np.clip(1.0 - seam * 0.45 - tie_hole * 0.50 - spall * 0.28 - hairline * 0.35 - rain_mask * 0.12, 0.25, 1.0)
    rough = np.clip(0.74 + fine_n * 0.18 + spall * 0.12 + effl * 0.08 - rain_mask * 0.16 + moss_mask * 0.12, 0.48, 0.98)
    metal = np.zeros_like(rough)

    save_pbr_set("Concrete_Wall", albedo, height, ao, rough, metal, normal_strength=4.2)


def make_broken_concrete(size: int = 512) -> None:
    """Coarse fractured concrete cross-section with exposed gravel aggregate."""
    agg_edge, agg_id = voronoi_cracks(size, 26, seed=211)
    base_n = fbm(size, [(6, 0.45), (16, 0.30), (48, 0.25)], seed=223)
    pebble = np.clip(agg_edge * 3.0, 0.0, 1.0)
    mortar = np.array([0.44, 0.42, 0.38], dtype=np.float32)
    stone_dark = np.array([0.28, 0.27, 0.25], dtype=np.float32)
    stone_light = np.array([0.56, 0.54, 0.49], dtype=np.float32)
    stone_col = stone_dark[None, None, :] * (1.0 - agg_id[:, :, None]) + stone_light[None, None, :] * agg_id[:, :, None]
    mix = pebble[:, :, None] * 0.58
    albedo = mortar[None, None, :] * (1.0 - mix) + stone_col * mix
    albedo *= 0.80 + 0.35 * base_n[:, :, None]
    height = base_n * 0.45 + pebble * 0.55
    ao = np.clip(0.55 + pebble * 0.45, 0.35, 1.0)
    rough = np.clip(0.84 + (1.0 - pebble) * 0.12, 0.78, 0.99)
    metal = np.zeros_like(rough)
    save_pbr_set("Concrete_Broken", albedo, height, ao, rough, metal, normal_strength=6.5)


def make_damp_plinth_concrete(size: int = 1024) -> None:
    """Dark wet mossy lower concrete foundation & curb base."""
    base_n = fbm(size, [(5, 0.38), (12, 0.30), (32, 0.20), (96, 0.12)], seed=263)
    moss_n = fbm(size, [(6, 0.42), (18, 0.34), (56, 0.24)], seed=269)
    moss = np.clip((moss_n - 0.44) * 3.0, 0.0, 1.0)
    wet = np.clip((fbm(size, [(4, 0.6), (12, 0.4)], seed=277) - 0.35) * 2.2, 0.0, 1.0)

    c_dark = np.array([0.25, 0.24, 0.22], dtype=np.float32)
    c_moss1 = np.array([0.13, 0.20, 0.09], dtype=np.float32)
    c_moss2 = np.array([0.22, 0.28, 0.13], dtype=np.float32)
    moss_col = c_moss1[None, None, :] * (1.0 - base_n[:, :, None]) + c_moss2[None, None, :] * base_n[:, :, None]

    albedo = c_dark[None, None, :] * (0.75 + 0.45 * base_n[:, :, None])
    albedo = albedo * (1.0 - moss[:, :, None] * 0.82) + moss_col * (moss[:, :, None] * 0.82)
    albedo *= 1.0 - wet[:, :, None] * 0.26 * (1.0 - moss[:, :, None])

    height = base_n * 0.55 + moss * 0.45
    ao = np.clip(0.60 + 0.40 * base_n - moss * 0.15, 0.32, 1.0)
    rough = np.clip(0.76 - wet * 0.34 + moss * 0.22, 0.32, 0.98)
    metal = np.zeros_like(rough)
    save_pbr_set("Concrete_Mossy", albedo, height, ao, rough, metal, normal_strength=5.2)


def make_rusted_metal(size: int = 1024) -> None:
    """High-roughness corroded iron/rebar with localized bare steel specular contrast."""
    n1 = fbm(size, [(5, 0.42), (12, 0.28), (32, 0.18), (96, 0.12)], seed=307)
    n2 = fbm(size, [(10, 0.45), (28, 0.35), (80, 0.20)], seed=313)
    flake = fbm(size, [(24, 0.5), (64, 0.3), (128, 0.2)], seed=317)

    # Rust coverage ~75%, bare dark gunmetal patches ~25%
    rust_mask = np.clip((n1 * 0.72 + n2 * 0.28 - 0.34) * 3.4, 0.0, 1.0)
    deep_rust = np.clip((n2 - 0.52) * 3.0, 0.0, 1.0)

    c_steel = np.array([0.24, 0.25, 0.27], dtype=np.float32)
    c_rust_dark = np.array([0.20, 0.09, 0.05], dtype=np.float32)
    c_rust_orange = np.array([0.39, 0.17, 0.07], dtype=np.float32)

    rust_col = c_rust_dark[None, None, :] * (1.0 - deep_rust[:, :, None]) + c_rust_orange[None, None, :] * deep_rust[:, :, None]
    rust_col *= 0.80 + 0.36 * flake[:, :, None]
    steel_col = c_steel[None, None, :] * (0.85 + 0.30 * flake[:, :, None])

    albedo = steel_col * (1.0 - rust_mask[:, :, None]) + rust_col * rust_mask[:, :, None]
    height = flake * 0.35 + rust_mask * 0.45 + deep_rust * 0.20
    ao = np.clip(0.65 + 0.35 * (1.0 - rust_mask * 0.4) - (1.0 - flake) * 0.15, 0.35, 1.0)
    rough = np.clip(0.32 * (1.0 - rust_mask) + (0.82 + 0.15 * flake) * rust_mask, 0.26, 0.98)
    metal = np.clip((1.0 - rust_mask) ** 1.6 * 0.94, 0.0, 0.96)
    save_pbr_set("Rust_Metal", albedo, height, ao, rough, metal, normal_strength=4.8)


def make_asphalt(size: int = 1024) -> None:
    """Realistic weathered asphalt with fine mineral aggregate, organic domain-warped cracks, dust & crevice moss."""
    fine_grain = fbm(size, [(64, 0.35), (128, 0.35), (256, 0.30)], seed=401)
    pebble_spec = tileable_noise(size, 192, seed=405)
    broad = fbm(size, [(4, 0.46), (10, 0.34), (24, 0.20)], seed=409)
    crack_gate = fbm(size, [(3, 0.55), (8, 0.45)], seed=415)

    # Organic domain-warped fractures (sparse jagged asphalt cracks, NOT regular flagstones!)
    edge1, _ = voronoi_cracks_warped(size, 4, seed=419, warp_amp=0.11)
    edge2, _ = voronoi_cracks_warped(size, 9, seed=421, warp_amp=0.075)
    crack_major = np.clip(1.0 - edge1 * 28.0, 0.0, 1.0) * np.clip((crack_gate - 0.30) * 2.5, 0.0, 1.0)
    crack_minor = np.clip(1.0 - edge2 * 36.0, 0.0, 1.0) * np.clip((crack_gate - 0.48) * 3.2, 0.0, 1.0) * 0.72
    crack = np.maximum(crack_major, crack_minor)

    moss_in_crack = np.clip(crack * (0.45 + 0.9 * np.clip((broad - 0.36) * 2.4, 0.0, 1.0)), 0.0, 1.0)
    dust = np.clip((broad - 0.52) * 2.4, 0.0, 1.0) * (1.0 - crack * 0.7)
    oil_dark = np.clip((0.40 - broad) * 2.5, 0.0, 1.0)

    c_asph = np.array([0.21, 0.21, 0.205], dtype=np.float32)
    c_dust = np.array([0.39, 0.36, 0.30], dtype=np.float32)
    c_crack = np.array([0.07, 0.07, 0.065], dtype=np.float32)
    c_moss = np.array([0.16, 0.22, 0.11], dtype=np.float32)

    albedo = c_asph[None, None, :] * (0.72 + 0.44 * fine_grain[:, :, None] + 0.14 * pebble_spec[:, :, None])
    albedo *= 1.0 - oil_dark[:, :, None] * 0.25
    albedo = albedo * (1.0 - dust[:, :, None] * 0.58) + c_dust[None, None, :] * (dust[:, :, None] * 0.58)
    albedo = albedo * (1.0 - crack[:, :, None] * 0.84) + c_crack[None, None, :] * (crack[:, :, None] * 0.84)
    albedo = albedo * (1.0 - moss_in_crack[:, :, None] * 0.72) + c_moss[None, None, :] * (moss_in_crack[:, :, None] * 0.72)

    height = fine_grain * 0.38 + pebble_spec * 0.18 + broad * 0.16 - crack * 0.72
    ao = np.clip(0.94 - crack * 0.62 - (1.0 - fine_grain) * 0.12, 0.20, 1.0)
    rough = np.clip(0.78 + fine_grain * 0.14 + dust * 0.11 - oil_dark * 0.14, 0.54, 0.98)
    metal = np.zeros_like(rough)
    save_pbr_set("Asphalt_Road", albedo, height, ao, rough, metal, normal_strength=5.8)


def make_moss_earth(size: int = 1024) -> None:
    """Forest floor with dark damp loam, velvety moss cushions, grit & organic decomposed leaf mulch."""
    soil_n = fbm(size, [(6, 0.35), (18, 0.30), (54, 0.22), (160, 0.13)], seed=503)
    moss_n = fbm(size, [(5, 0.45), (14, 0.35), (42, 0.20)], seed=509)
    mulch_n = fbm(size, [(24, 0.45), (64, 0.35), (140, 0.20)], seed=521)

    moss = np.clip((moss_n - 0.38) * 2.9, 0.0, 1.0)
    leaves = np.clip((mulch_n - 0.56) * 3.4, 0.0, 1.0) * (1.0 - moss * 0.75)

    c_soil = np.array([0.15, 0.125, 0.10], dtype=np.float32)
    c_moss_d = np.array([0.11, 0.18, 0.08], dtype=np.float32)
    c_moss_l = np.array([0.22, 0.28, 0.12], dtype=np.float32)
    c_leaf = np.array([0.33, 0.24, 0.14], dtype=np.float32)

    moss_col = c_moss_d[None, None, :] * (1.0 - soil_n[:, :, None]) + c_moss_l[None, None, :] * soil_n[:, :, None]
    albedo = c_soil[None, None, :] * (0.72 + 0.54 * soil_n[:, :, None])
    albedo = albedo * (1.0 - moss[:, :, None] * 0.86) + moss_col * (moss[:, :, None] * 0.86)
    albedo = albedo * (1.0 - leaves[:, :, None] * 0.65) + c_leaf[None, None, :] * (leaves[:, :, None] * 0.65)

    height = soil_n * 0.48 + moss * 0.36 + mulch_n * 0.16
    ao = np.clip(0.56 + 0.40 * soil_n, 0.30, 1.0)
    rough = np.clip(0.84 + moss * 0.12 - (1.0 - soil_n) * 0.10, 0.65, 0.99)
    metal = np.zeros_like(rough)
    save_pbr_set("Moss_Earth", albedo, height, ao, rough, metal, normal_strength=5.4)


def make_bark(size: int = 512) -> None:
    """Deeply fissured deciduous urban-wild tree bark using smooth anisotropic longitudinal ridges."""
    r1 = tileable_noise_aniso(size, 18, 3, seed=601)
    r2 = tileable_noise_aniso(size, 42, 7, seed=607)
    r3 = tileable_noise_aniso(size, 96, 18, seed=611)
    ridge_v = r1 * 0.52 + r2 * 0.30 + r3 * 0.18
    fissure = np.clip((0.46 - ridge_v) * 4.6, 0.0, 1.0)
    moss = np.clip((fbm(size, [(5, 0.55), (16, 0.45)], seed=613) - 0.56) * 3.0, 0.0, 1.0) * (0.35 + 0.65 * fissure)

    c_bark = np.array([0.25, 0.21, 0.17], dtype=np.float32)
    c_fiss = np.array([0.09, 0.08, 0.06], dtype=np.float32)
    c_moss = np.array([0.16, 0.23, 0.11], dtype=np.float32)

    albedo = c_bark[None, None, :] * (0.76 + 0.44 * ridge_v[:, :, None])
    albedo = albedo * (1.0 - fissure[:, :, None] * 0.76) + c_fiss[None, None, :] * (fissure[:, :, None] * 0.76)
    albedo = albedo * (1.0 - moss[:, :, None] * 0.72) + c_moss[None, None, :] * (moss[:, :, None] * 0.72)

    height = ridge_v * 0.68 - fissure * 0.48 + moss * 0.14
    ao = np.clip(0.88 - fissure * 0.54, 0.26, 1.0)
    rough = np.clip(0.82 + fissure * 0.14, 0.72, 0.99)
    metal = np.zeros_like(rough)
    save_pbr_set("Tree_Bark", albedo, height, ao, rough, metal, normal_strength=6.5)


def make_water_normal(size: int = 512) -> None:
    """Tileable multi-octave capillary ripple normal map for rain-puddle wind animation."""
    h1 = fbm(size, [(6, 0.45), (12, 0.30), (24, 0.16), (48, 0.09)], seed=701)
    h2 = fbm(size, [(8, 0.40), (18, 0.35), (36, 0.25)], seed=709)
    n1 = height_to_normal(h1, strength=3.6)
    n2 = height_to_normal(h2, strength=2.8)
    save_rgb(n1, OUT_DIR / "T_Water_Ripple_A.png")
    save_rgb(n2, OUT_DIR / "T_Water_Ripple_B.png")


def make_leaf_sprig_atlas(size: int = 512) -> None:
    """Crisp botanical twig-and-leaf sprig alpha sheet (low-saturation olive/moss/ochre)."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    rng = np.random.default_rng(809)

    # Central woody stem curving slightly upward from bottom center
    stem_pts = []
    for i in range(18):
        t = i / 17.0
        x = size * (0.50 + 0.03 * np.sin(t * 4.2))
        y = size * (0.97 - t * 0.88)
        stem_pts.append((x, y))
    for i in range(len(stem_pts) - 1):
        w = max(2, int(6 - i * 0.25))
        draw.line([stem_pts[i], stem_pts[i + 1]], fill=(68, 56, 40, 255), width=w)

    def paint_leaf(cx: float, cy: float, angle: float, length: float, width: float, tone: tuple[int, int, int]) -> None:
        ca, sa = np.cos(angle), np.sin(angle)
        pts = []
        steps = 20
        for s in range(steps):
            u = s / (steps - 1)
            # Pointed ovate silhouette with subtle serration
            profile = np.sin(u * np.pi) ** 0.78 * (1.0 - 0.25 * u)
            serr = 1.0 + 0.06 * np.sin(u * 26.0)
            lx = u * length
            ly = profile * width * 0.5 * serr
            pts.append((cx + lx * ca - ly * sa, cy + lx * sa + ly * ca))
        for s in range(steps - 1, -1, -1):
            u = s / (steps - 1)
            profile = np.sin(u * np.pi) ** 0.78 * (1.0 - 0.25 * u)
            serr = 1.0 + 0.06 * np.sin(u * 26.0)
            lx = u * length
            ly = -profile * width * 0.5 * serr
            pts.append((cx + lx * ca - ly * sa, cy + lx * sa + ly * ca))
        draw.polygon(pts, fill=(*tone, 255))
        # Midrib and lateral veins
        tip_x = cx + length * 0.94 * ca
        tip_y = cy + length * 0.94 * sa
        vein_col = (min(255, tone[0] + 22), min(255, tone[1] + 24), min(255, tone[2] + 10), 255)
        draw.line([(cx, cy), (tip_x, tip_y)], fill=vein_col, width=2)
        for v in (0.25, 0.45, 0.65, 0.80):
            vx = cx + length * v * ca
            vy = cy + length * v * sa
            for side in (-1, 1):
                ang_v = angle + side * 0.68
                vl = width * 0.44 * np.sin(v * np.pi)
                draw.line([(vx, vy), (vx + vl * np.cos(ang_v), vy + vl * np.sin(ang_v))], fill=vein_col, width=1)

    palette = [
        (72, 92, 52),   # olive green
        (58, 79, 44),   # muted forest green
        (86, 100, 56),  # sunlit sage-olive
        (104, 96, 56),  # autumn-touched olive ochre
        (50, 68, 39),   # deep moss green
    ]

    # Paired leaflets along the stem + terminal leaflet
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
        paint_leaf(bx, by, angle, length, width, tone)

    # Add subtle organic leaf-grain noise inside alpha mask
    arr = np.array(img, dtype=np.float32)
    grain = (fbm(size, [(16, 0.5), (48, 0.5)], seed=821) - 0.5) * 26.0
    mask = arr[:, :, 3] > 20
    for c in range(3):
        arr[:, :, c] = np.where(mask, np.clip(arr[:, :, c] + grain, 18, 220), 0)
    # Dilate RGB color into transparent edge pixels to eliminate dark halos on mipmaps
    rgb_img = Image.fromarray(arr[:, :, :3].astype(np.uint8), mode="RGB").filter(ImageFilter.MaxFilter(5))
    rgb_dil = np.array(rgb_img, dtype=np.uint8)
    final = np.zeros((size, size, 4), dtype=np.uint8)
    for c in range(3):
        final[:, :, c] = np.where(mask, arr[:, :, c].astype(np.uint8), rgb_dil[:, :, c])
    final[:, :, 3] = arr[:, :, 3].astype(np.uint8)
    save_rgba(final, OUT_DIR / "T_Leaf_Sprig_RGBA.png")


def make_fern_frond_atlas(size: int = 512) -> None:
    """Realistic woodland fern frond alpha texture with pinnate leaflets."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Central rachis from bottom to top
    draw.line([(size * 0.5, size * 0.98), (size * 0.5, size * 0.06)], fill=(54, 72, 38, 255), width=4)
    pairs = 22
    for i in range(pairs):
        t = i / (pairs - 1)
        y = size * (0.90 - t * 0.80)
        env = np.sin(np.clip(t * 0.92 + 0.08, 0.0, 1.0) * np.pi) ** 0.72
        pinna_len = size * 0.40 * env
        pinna_w = max(5.0, 17.0 * (1.0 - 0.55 * t))
        for side in (-1, 1):
            ang = (-0.28 - 0.24 * t) if side > 0 else (np.pi + 0.28 + 0.24 * t)
            ca, sa = np.cos(ang), np.sin(ang)
            pts = []
            for k in range(10):
                u = k / 9.0
                w = np.sin(u * np.pi) ** 0.65 * pinna_w * (1.0 - 0.4 * u)
                lx = u * pinna_len
                pts.append((size * 0.5 + lx * ca - w * sa, y + lx * sa + w * ca))
            for k in range(9, -1, -1):
                u = k / 9.0
                w = np.sin(u * np.pi) ** 0.65 * pinna_w * (1.0 - 0.4 * u)
                lx = u * pinna_len
                pts.append((size * 0.5 + lx * ca + w * sa, y + lx * sa - w * ca))
            g_shift = int(t * 18)
            col = (52 + g_shift // 2, 74 + g_shift, 38 + g_shift // 3, 255)
            draw.polygon(pts, fill=col)

    arr = np.array(img, dtype=np.float32)
    mask = arr[:, :, 3] > 20
    grain = (fbm(size, [(24, 0.6), (64, 0.4)], seed=853) - 0.5) * 20.0
    for c in range(3):
        arr[:, :, c] = np.where(mask, np.clip(arr[:, :, c] + grain, 15, 200), 0)
    rgb_dil = np.array(Image.fromarray(arr[:, :, :3].astype(np.uint8)).filter(ImageFilter.MaxFilter(5)))
    out = np.zeros((size, size, 4), dtype=np.uint8)
    for c in range(3):
        out[:, :, c] = np.where(mask, arr[:, :, c].astype(np.uint8), rgb_dil[:, :, c])
    out[:, :, 3] = arr[:, :, 3].astype(np.uint8)
    save_rgba(out, OUT_DIR / "T_Fern_Frond_RGBA.png")


def make_vine_leaf_atlas(size: int = 512) -> None:
    """Hanging ivy / Virginia creeper curtain sheet with layered heart-shaped leaves."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    rng = np.random.default_rng(907)

    # Three organic trailing vine stems running top -> bottom
    for sx_base in (0.24, 0.52, 0.78):
        pts = []
        for i in range(24):
            t = i / 23.0
            x = size * (sx_base + 0.05 * np.sin(t * 7.0 + sx_base * 9.0))
            y = size * (0.02 + t * 0.94)
            pts.append((x, y))
        draw.line(pts, fill=(58, 52, 36, 255), width=3)

        # Attach lobed ivy leaves along stem
        for i in range(2, 22):
            bx, by = pts[i]
            for side in (-1, 1):
                if rng.random() < 0.25:
                    continue
                ang = np.pi * 0.5 + side * float(rng.uniform(0.35, 1.05))
                rad = float(rng.uniform(22.0, 44.0))
                ca, sa = np.cos(ang), np.sin(ang)
                poly = []
                for k in range(16):
                    th = (k / 16.0) * 2.0 * np.pi
                    # 3-lobed ivy silhouette
                    r = rad * (0.62 + 0.34 * np.cos(th) + 0.22 * np.cos(3.0 * th))
                    lx = (r * np.cos(th) + rad * 0.55)
                    ly = r * np.sin(th) * 0.82
                    poly.append((bx + lx * ca - ly * sa, by + lx * sa + ly * ca))
                tone_idx = int(rng.integers(0, 4))
                tones = [(52, 72, 40), (68, 84, 46), (44, 62, 35), (86, 82, 48)]
                col = tones[tone_idx]
                draw.polygon(poly, fill=(*col, 255))
                draw.line([(bx, by), (bx + rad * 1.15 * ca, by + rad * 1.15 * sa)],
                          fill=(col[0] + 18, col[1] + 20, col[2] + 10, 255), width=1)

    arr = np.array(img, dtype=np.float32)
    mask = arr[:, :, 3] > 20
    rgb_dil = np.array(Image.fromarray(arr[:, :, :3].astype(np.uint8)).filter(ImageFilter.MaxFilter(5)))
    out = np.zeros((size, size, 4), dtype=np.uint8)
    for c in range(3):
        out[:, :, c] = np.where(mask, arr[:, :, c].astype(np.uint8), rgb_dil[:, :, c])
    out[:, :, 3] = arr[:, :, 3].astype(np.uint8)
    save_rgba(out, OUT_DIR / "T_Vine_Curtain_RGBA.png")


def make_deer_coat(size: int = 512) -> None:
    """Natural warm-taupe deer coat with lighter belly/rump and subtle dappled spots."""
    n = fbm(size, [(8, 0.5), (24, 0.3), (64, 0.2)], seed=941)
    gy, _ = np.meshgrid(np.linspace(0, 1, size, endpoint=False), np.linspace(0, 1, size, endpoint=False), indexing="ij")
    c_back = np.array([0.36, 0.26, 0.17], dtype=np.float32)
    c_belly = np.array([0.62, 0.56, 0.47], dtype=np.float32)
    belly_mix = np.clip((gy - 0.62) * 3.2, 0.0, 1.0)
    albedo = c_back[None, None, :] * (1.0 - belly_mix[:, :, None]) + c_belly[None, None, :] * belly_mix[:, :, None]
    albedo *= 0.85 + 0.28 * n[:, :, None]
    rough = np.clip(0.78 + 0.16 * n, 0.72, 0.96)
    ao = np.clip(0.78 + 0.22 * n, 0.5, 1.0)
    metal = np.zeros_like(rough)
    save_pbr_set("Deer_Coat", albedo, n, ao, rough, metal, normal_strength=2.2)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_weathered_concrete(1024)
    make_broken_concrete(512)
    make_damp_plinth_concrete(1024)
    make_rusted_metal(1024)
    make_asphalt(1024)
    make_moss_earth(1024)
    make_bark(512)
    make_water_normal(512)
    make_leaf_sprig_atlas(512)
    make_fern_frond_atlas(512)
    make_vine_leaf_atlas(512)
    make_deer_coat(512)
    files = sorted(OUT_DIR.glob("*.png"))
    print(f"Generated {len(files)} texture maps in {OUT_DIR}")
    for f in files:
        print(f"  {f.name}: {f.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
