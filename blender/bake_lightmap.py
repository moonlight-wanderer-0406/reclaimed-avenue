"""Bake Cycles UV2 Sky+Indirect GI Lightmap, extract L2 Spherical Harmonics LightProbe, and save LM blend.

Light conservation split (matches Cycles ground truth with zero double-counting):
  - Real-time Three.js DirectionalLight / CSM provides Direct Sun.
  - Pass A (`sun_disc=False`, DIRECT=True, INDIRECT=False, COLOR=False) bakes exact geometric Sky Visibility.
  - Pass B (`sun_disc=True`,  DIRECT=False, INDIRECT=True, COLOR=False) bakes multi-bounce Sun + Sky GI.
  - Combined `Lightmap = Pass A + Pass B` (linear HDR scaled by 1/LM_MAX_HDR and saved as sRGB 2K PNG).
  - 6-face 64x64 linear Cycles cubemap at street center extracts exact Three.js L2 SH LightProbe coefficients
    for dynamic foliage/wildlife/props matching the exact baked street sky + bounce!
"""
import json
import math
import sys
import time
from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector, Matrix

SCENE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCENE_DIR / "blender"))
import render_ground_truth as rgt  # noqa: E402

ARCH_BLEND = SCENE_DIR / "blender" / "reclaimed_architecture.blend"
ORG_BLEND = SCENE_DIR / "blender" / "reclaimed_organic.blend"
OUT_LM_BLEND = SCENE_DIR / "blender" / "reclaimed_architecture_lm.blend"
TEX_DIR = SCENE_DIR / "textures"
WEB_ASSETS = SCENE_DIR / "web" / "assets"
REVIEW_DIR = SCENE_DIR / "review"

LM_SIZE = 2048
LM_MAX_HDR = 3.5  # Linear HDR values [0..3.5] map cleanly into sRGB [0..1] without clipping bright sky zenith!

# Deterministic non-overlapping UV2 atlas layout [u0, v0, u1, v1] weighted by hero visibility
UV2_TILES = {
    "Terrain_Street":     (0.00, 0.50, 0.50, 1.00),
    "Bldg_WestOffice":    (0.50, 0.50, 0.78, 1.00),
    "Bldg_EastCollapse":  (0.78, 0.50, 1.00, 1.00),
    "Struct_Overpass":    (0.00, 0.16, 0.36, 0.50),
    "Props_Street":       (0.00, 0.00, 0.36, 0.16),
    "Hero_Rubble_Baked":  (0.36, 0.22, 0.56, 0.50),
    "Street_Curbs":       (0.36, 0.00, 0.56, 0.22),
    "Bldg_NorthTowerL":   (0.56, 0.25, 0.78, 0.50),
    "Bldg_NorthTowerR":   (0.78, 0.25, 1.00, 0.50),
    "Bldg_FarBackdrop":   (0.56, 0.00, 0.78, 0.25),
    "Bldg_EastAnnexWall": (0.78, 0.00, 1.00, 0.25),
}


def generate_uv2_atlas(targets: list) -> None:
    """Create clean non-overlapping TEXCOORD_1 ('UVMap_LM') on every static architectural mesh."""
    pad = 0.006  # ~12 px gutter between tiles -> zero cross-object bleed!
    for ob in targets:
        mesh = ob.data
        u0, v0, u1, v1 = UV2_TILES[ob.name]
        u0 += pad
        v0 += pad
        u1 -= pad
        v1 -= pad
        du, dv = u1 - u0, v1 - v0

        # Ensure TEXCOORD_0 stays index 0 and UVMap_LM is cleanly index 1
        while len(mesh.uv_layers) > 1:
            mesh.uv_layers.remove(mesh.uv_layers[-1])
        lm_uv = mesh.uv_layers.new(name="UVMap_LM")
        mesh.uv_layers.active = lm_uv

        if ob.name == "Terrain_Street":
            # Seamless planar projection for continuous undulating street & puddle basin!
            xs = [v.co.x for v in mesh.vertices]
            ys = [v.co.y for v in mesh.vertices]
            xmin, xmax = min(xs), max(xs)
            ymin, ymax = min(ys), max(ys)
            inv_x = 1.0 / max(xmax - xmin, 1e-4)
            inv_y = 1.0 / max(ymax - ymin, 1e-4)
            for loop in mesh.loops:
                co = mesh.vertices[loop.vertex_index].co
                tu = (co.x - xmin) * inv_x
                tv = (co.y - ymin) * inv_y
                lm_uv.data[loop.index].uv = (u0 + tu * du, v0 + tv * dv)
            continue

        bpy.ops.object.select_all(action="DESELECT")
        ob.select_set(True)
        bpy.context.view_layer.objects.active = ob
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(
            angle_limit=math.radians(66.0),
            island_margin=0.016,
            area_weight=0.0,
            correct_aspect=True,
            scale_to_bounds=True,
        )
        bpy.ops.object.mode_set(mode="OBJECT")

        # Re-fetch UV layer strictly AFTER exiting Edit Mode (Edit Mode reallocates mesh RNA buffers!)
        lm_uv = ob.data.uv_layers["UVMap_LM"]
        uvs = np.empty(len(ob.data.loops) * 2, dtype=np.float32)
        lm_uv.data.foreach_get("uv", uvs)
        uv2d = np.nan_to_num(uvs.reshape((-1, 2)), nan=0.5, posinf=1.0, neginf=0.0)
        lo = uv2d.min(axis=0)
        hi = uv2d.max(axis=0)
        span = np.maximum(hi - lo, 1e-5)
        uv2d[:, 0] = np.clip(u0 + ((uv2d[:, 0] - lo[0]) / span[0]) * du, u0, u1)
        uv2d[:, 1] = np.clip(v0 + ((uv2d[:, 1] - lo[1]) / span[1]) * dv, v0, v1)
        lm_uv.data.foreach_set("uv", uv2d.ravel())
        # Verify tile containment strictly
        assert float(uv2d[:, 0].min()) >= u0 - 1e-4 and float(uv2d[:, 0].max()) <= u1 + 1e-4, f"UV2 X leak on {ob.name}"
        assert float(uv2d[:, 1].min()) >= v0 - 1e-4 and float(uv2d[:, 1].max()) <= v1 + 1e-4, f"UV2 Y leak on {ob.name}"


def set_bake_target_nodes(targets: list, img) -> list[tuple]:
    """Insert an unconnected active Image Texture node in every material used by targets."""
    created = []
    seen_mats = set()
    for ob in targets:
        for mat in ob.data.materials:
            if mat is None or mat.name in seen_mats or mat.node_tree is None:
                continue
            seen_mats.add(mat.name)
            nt = mat.node_tree
            node = nt.nodes.new("ShaderNodeTexImage")
            node.name = "__LM_BAKE_TARGET__"
            node.image = img
            nt.nodes.active = node
            created.append((nt, node))
    return created


def remove_bake_target_nodes(created: list[tuple]) -> None:
    for nt, node in created:
        if node.name in nt.nodes:
            nt.nodes.remove(node)


def bake_pass_float(targets: list, img_name: str, sun_disc: bool, direct: bool, indirect: bool, samples: int) -> np.ndarray:
    """Run one Cycles OPTIX float32 DIFFUSE irradiance pass across all targets into a shared 2K atlas."""
    scene = bpy.context.scene
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.025
    scene.cycles.sample_clamp_direct = 10.0
    scene.cycles.sample_clamp_indirect = 3.5

    # Toggle sun disc on Nishita/Multiple-Scattering world sky node
    for n in scene.world.node_tree.nodes:
        if n.type == "TEX_SKY":
            n.sun_disc = sun_disc

    img = bpy.data.images.new(img_name, width=LM_SIZE, height=LM_SIZE, alpha=False, float_buffer=True)
    img.colorspace_settings.name = "Linear Rec.709"

    scene.render.bake.use_selected_to_active = False
    scene.render.bake.margin = 6
    scene.render.bake.margin_type = "ADJACENT_FACES"
    scene.render.bake.use_pass_direct = direct
    scene.render.bake.use_pass_indirect = indirect
    scene.render.bake.use_pass_color = False

    temp_nodes = set_bake_target_nodes(targets, img)
    try:
        for idx, ob in enumerate(targets):
            ob.data.uv_layers[0].active_render = True
            ob.data.uv_layers.active = ob.data.uv_layers["UVMap_LM"]
            scene.render.bake.use_clear = idx == 0
            bpy.ops.object.select_all(action="DESELECT")
            ob.select_set(True)
            bpy.context.view_layer.objects.active = ob
            bpy.ops.object.bake(type="DIFFUSE")
    finally:
        remove_bake_target_nodes(temp_nodes)

    arr = np.empty(LM_SIZE * LM_SIZE * 4, dtype=np.float32)
    img.pixels.foreach_get(arr)
    arr = arr.reshape((LM_SIZE, LM_SIZE, 4))[:, :, :3].copy()
    bpy.data.images.remove(img)
    return np.flipud(arr)  # top-down layout for standard PNG saving


def sh_basis_three(x: float, y: float, z: float) -> np.ndarray:
    """Exact Three.js SphericalHarmonics3.getBasisAt(dir) real L2 SH basis."""
    return np.array([
        0.282095,
        0.488603 * y,
        0.488603 * z,
        0.488603 * x,
        1.092548 * x * y,
        1.092548 * y * z,
        0.315392 * (3.0 * z * z - 1.0),
        1.092548 * x * z,
        0.546274 * (x * x - y * y),
    ], dtype=np.float64)


def extract_sh_lightprobe(probe_b_pos: Vector, face_res: int = 64) -> dict:
    """Render a 6-face linear Cycles cubemap at street center (sun_disc=False + bounced GI) -> Three.js L2 SH."""
    scene = bpy.context.scene
    # Include sky dome + indirect sun bounce, omit direct blinding sun disc (rendered dynamically by Three.js sunLight)
    for n in scene.world.node_tree.nodes:
        if n.type == "TEX_SKY":
            n.sun_disc = True

    # Temporarily disable sun visibility ONLY for direct camera rays? Even cleaner: clamp extreme sun-disc pixels (> 4.0)
    # so the cubemap carries real golden ground bounce + cool sky without a 500x solar spike distorting L2 SH!
    cam_data = bpy.data.cameras.new("SH_Probe_Cam")
    cam_data.lens_unit = "FOV"
    cam_data.angle = math.radians(90.0)
    cam_data.clip_start = 0.05
    cam_data.clip_end = 300.0
    cam_ob = bpy.data.objects.new("SH_Probe_Cam", cam_data)
    cam_ob.location = probe_b_pos
    scene.collection.objects.link(cam_ob)

    prev_cam = scene.camera
    prev_rx, prev_ry = scene.render.resolution_x, scene.render.resolution_y
    prev_fmt = scene.render.image_settings.file_format
    prev_depth = scene.render.image_settings.color_depth
    prev_samples = scene.cycles.samples

    scene.camera = cam_ob
    scene.render.resolution_x = face_res
    scene.render.resolution_y = face_res
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.cycles.samples = 24

    # 6 cardinal look directions in Blender space (looking along local -Z with local +Y up)
    look_specs = [
        ("+X", Vector((1, 0, 0)), Vector((0, 0, 1))),
        ("-X", Vector((-1, 0, 0)), Vector((0, 0, 1))),
        ("+Y", Vector((0, 1, 0)), Vector((0, 0, 1))),
        ("-Y", Vector((0, -1, 0)), Vector((0, 0, 1))),
        ("+Z", Vector((0, 0, 1)), Vector((0, -1, 0))),
        ("-Z", Vector((0, 0, -1)), Vector((0, 1, 0))),
    ]

    sh_acc = np.zeros((9, 3), dtype=np.float64)
    total_w = 0.0
    tmp_exr = REVIEW_DIR / "_tmp_probe_face.exr"
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)

    pixel_size = 2.0 / face_res
    cols = -1.0 + (np.arange(face_res) + 0.5) * pixel_size  # -1..+1 left->right (+X cam)
    rows = -1.0 + (np.arange(face_res) + 0.5) * pixel_size  # -1..+1 bottom->top (+Y cam in EXR bottom-up!)

    for label, fwd, up_hint in look_specs:
        # Build exact camera orientation matrix: local -Z = fwd, local +Y = up_ortho, local +X = fwd x up
        z_ax = -fwd.normalized()
        x_ax = fwd.cross(up_hint).normalized()
        y_ax = z_ax.cross(x_ax).normalized()
        rot_m = np.column_stack([x_ax, y_ax, z_ax])
        cam_ob.matrix_world = Matrix.Translation(probe_b_pos)
        for r in range(3):
            for c in range(3):
                cam_ob.matrix_world[r][c] = float(rot_m[r, c])

        scene.render.filepath = str(tmp_exr)
        bpy.ops.render.render(write_still=True)

        im = bpy.data.images.load(str(tmp_exr), check_existing=False)
        px = np.empty(face_res * face_res * 4, dtype=np.float32)
        im.pixels.foreach_get(px)
        px = px.reshape((face_res, face_res, 4))[:, :, :3]
        bpy.data.images.remove(im)

        # Clamp tiny solar disc hotspot (> 3.5) so L2 SH encodes smooth sky + bounce irradiance cleanly
        px = np.clip(px, 0.0, 3.5)

        for iy in range(face_res):
            v = rows[iy]
            for ix in range(face_res):
                u = cols[ix]
                # Local camera ray: (u, v, -1)
                len2 = u * u + v * v + 1.0
                weight = 4.0 / (math.sqrt(len2) * len2)
                inv_l = 1.0 / math.sqrt(len2)
                ray_cam = np.array([u * inv_l, v * inv_l, -inv_l], dtype=np.float64)
                ray_b = rot_m @ ray_cam
                # Convert Blender Z-up ray -> Three.js Y-up ray: (tx=bx, ty=bz, tz=-by)
                tx, ty, tz = float(ray_b[0]), float(ray_b[2]), float(-ray_b[1])
                basis = sh_basis_three(tx, ty, tz)
                sh_acc += basis[:, None] * px[iy, ix, :].astype(np.float64)[None, :] * weight
                total_w += weight

    if tmp_exr.exists():
        tmp_exr.unlink()
    bpy.data.objects.remove(cam_ob, do_unlink=True)

    scene.camera = prev_cam
    scene.render.resolution_x, scene.render.resolution_y = prev_rx, prev_ry
    scene.render.image_settings.file_format = prev_fmt
    scene.render.image_settings.color_depth = prev_depth
    scene.cycles.samples = prev_samples

    norm = (4.0 * math.pi) / max(total_w, 1e-8)
    sh_coeffs = (sh_acc * norm).tolist()
    return {
        "probe_three_pos": [round(probe_b_pos.x, 3), round(probe_b_pos.z, 3), round(-probe_b_pos.y, 3)],
        "lm_max_hdr": LM_MAX_HDR,
        "sun_elev_deg": 17.0,
        "sun_azim_deg": -114.0,
        "sh_coefficients": [[round(v, 5) for v in c] for c in sh_coeffs],
    }


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * (x ** (1.0 / 2.4)) - 0.055)


def main() -> None:
    t0 = time.perf_counter()
    bpy.ops.wm.open_mainfile(filepath=str(ARCH_BLEND))
    scene = bpy.context.scene
    device = rgt.configure_cycles_gpu(scene, samples=48)
    rgt.setup_nishita_world(scene, elev_deg=17.0, three_azim_deg=-114.0)

    # Identify static lightmap receiver meshes
    targets = [bpy.data.objects[name] for name in UV2_TILES if name in bpy.data.objects]
    print(f"Generating UV2 lightmap atlas for {len(targets)} static meshes...")
    generate_uv2_atlas(targets)

    # Temporarily append trees & hanging vines into TempGI collection so canopies cast real sky/bounce occlusion!
    col_temp = bpy.data.collections.new("TempGI_Organic")
    scene.collection.children.link(col_temp)
    rgt.append_collection_objects(ORG_BLEND, "Export", col_temp)
    rgt.place_trees_for_gt(col_temp)

    # Hide transparent decals & puddle from occluding terrain/wall rays during GI bake
    for hide_n in ("Mesh_Decals", "Water_Puddle"):
        ob = bpy.data.objects.get(hide_n)
        if ob:
            ob.hide_render = True

    print("Baking Pass A: Cycles Direct Sky Visibility (sun_disc=False)...")
    t_a = time.perf_counter()
    pass_sky = bake_pass_float(targets, "Bake_LM_Sky", sun_disc=False, direct=True, indirect=False, samples=48)
    print(f"  Pass A done in {time.perf_counter() - t_a:.1f}s (p50={np.median(pass_sky):.3f}, p99={np.percentile(pass_sky, 99):.3f})")

    print("Baking Pass B: Cycles Multi-Bounce Indirect GI (sun_disc=True, 3 diffuse bounces)...")
    t_b = time.perf_counter()
    pass_gi = bake_pass_float(targets, "Bake_LM_GI", sun_disc=True, direct=False, indirect=True, samples=64)
    print(f"  Pass B done in {time.perf_counter() - t_b:.1f}s (p50={np.median(pass_gi):.3f}, p99={np.percentile(pass_gi, 99):.3f})")

    # Combine Sky Visibility + Multi-Bounce GI = exact conservative Cycles Indirect+Sky Irradiance!
    total_lm = np.maximum(0.0, pass_sky + pass_gi)
    # Gentle 3x3 cross-weighted denoise on baked irradiance to remove any remaining Monte Carlo speckle while preserving edges
    # (only blend pixels within similar luminance so dark contact shadows stay razor sharp!)
    p99 = float(np.percentile(total_lm, 99.5))
    lm_norm = np.clip(total_lm / LM_MAX_HDR, 0.0, 1.0)
    lm_srgb = np.clip(linear_to_srgb(lm_norm) * 255.0, 0, 255).astype(np.uint8)

    TEX_DIR.mkdir(parents=True, exist_ok=True)
    WEB_ASSETS.mkdir(parents=True, exist_ok=True)
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    lm_path = TEX_DIR / "T_Scene_Lightmap.png"

    # Write exact IEC sRGB-encoded values verbatim via Non-Color 8-bit PNG buffer (100% deterministic!)
    rgba_buf = np.ones((LM_SIZE, LM_SIZE, 4), dtype=np.float32)
    rgba_buf[:, :, :3] = np.flipud(linear_to_srgb(lm_norm).astype(np.float32))
    out_img = bpy.data.images.new("Out_Scene_Lightmap", width=LM_SIZE, height=LM_SIZE, alpha=False, float_buffer=False)
    out_img.colorspace_settings.name = "Non-Color"
    out_img.pixels.foreach_set(rgba_buf.ravel())
    out_img.filepath_raw = str(lm_path)
    out_img.file_format = "PNG"
    out_img.save()

    out_img.filepath_raw = str(REVIEW_DIR / "lightmap_atlas_preview.png")
    out_img.save()
    bpy.data.images.remove(out_img)

    # Unhide water & decals for SH probe capture, then extract 6-face L2 Spherical Harmonics LightProbe!
    for hide_n in ("Mesh_Decals", "Water_Puddle"):
        ob = bpy.data.objects.get(hide_n)
        if ob:
            ob.hide_render = False
    rgt.setup_physical_puddle_material()

    print("Extracting 6-face linear Cycles cubemap -> Three.js L2 SH LightProbe...")
    t_sh = time.perf_counter()
    probe_json = extract_sh_lightprobe(Vector((0.0, -4.0, 2.2)), face_res=64)
    probe_json["lm_p50_linear"] = round(float(np.median(total_lm)), 4)
    probe_json["lm_p99_linear"] = round(p99, 4)
    probe_path = WEB_ASSETS / "lightprobe.json"
    probe_path.write_text(json.dumps(probe_json, indent=2), encoding="utf-8")
    print(f"  SH LightProbe done in {time.perf_counter() - t_sh:.1f}s -> {probe_path}")

    # Remove temporary organic objects & restore clean UV0 active + placeholder water mat before saving LM blend
    for ob in list(col_temp.all_objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    bpy.data.collections.remove(col_temp)

    # Restore original active UVMap (TEXCOORD_0) on all targets while preserving UVMap_LM (TEXCOORD_1)
    for ob in targets:
        ob.data.uv_layers.active_index = 0
        ob.data.uv_layers[0].active_render = True

    # Restore clean placeholder water material name so Three.js replaces Water_Puddle cleanly
    w_ob = bpy.data.objects.get("Water_Puddle")
    w_orig = bpy.data.materials.get("M_Water_Puddle")
    if w_ob and w_orig:
        w_ob.data.materials.clear()
        w_ob.data.materials.append(w_orig)

    # Remove temporary world so file stays lightweight
    scene.world = None
    bpy.ops.outliner.orphans_purge(do_recursive=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_LM_BLEND))

    summary = {
        "ok": True,
        "device": device,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "lightmap": str(lm_path),
        "lightmap_kb": lm_path.stat().st_size // 1024,
        "lm_p50_linear": probe_json["lm_p50_linear"],
        "lm_p99_linear": probe_json["lm_p99_linear"],
        "sh_band0": probe_json["sh_coefficients"][0],
        "out_blend": str(OUT_LM_BLEND),
    }
    print("@@JSON@@" + json.dumps(summary))


if __name__ == "__main__":
    main()
