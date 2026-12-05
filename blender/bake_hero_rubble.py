"""Sculpt & Cycles-OPTIX cage-bake 4 hero fractured concrete rubble archetypes in Blender 5.2+.

Pipeline per archetype:
  1. Procedural angular concrete block -> Voxel Remesh (1.6 cm) -> 2-layer Voronoi/Clouds Displace -> ~35K tri HP mesh
  2. Procedural Cycles shader on HP: multi-scale concrete grain + Pointiness chipped edge wear + upward moss
  3. Decimate HP to ~500-700 tri LP mesh -> Smart UV Project mapped into dedicated 1024x1024 quadrant of 2K atlas
  4. Cycles OPTIX GPU Selected-to-Active Cage Bake: Albedo (DIFFUSE color), Tangent Normal, Raytraced AO, Roughness
  5. Pack ORM (`T_HeroRubble_ORM.png`), save clean LP meshes in `blender/hero_rubble_baked.blend` + preview sheet.
"""
import json
import math
import random
import time
from pathlib import Path
import bpy
import bmesh
import numpy as np
from mathutils import Vector, Matrix, Euler

SCENE_DIR = Path(__file__).resolve().parent.parent
TEX_DIR = SCENE_DIR / "textures"
OUT_BLEND = SCENE_DIR / "blender" / "hero_rubble_baked.blend"
PREVIEW_PNG = SCENE_DIR / "review" / "hero_rubble_bake_preview.png"
ATLAS_SIZE = 2048


def setup_cycles_gpu(samples: int = 32) -> str:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.use_adaptive_sampling = False

    prefs = bpy.context.preferences.addons["cycles"].preferences
    device_used = "CPU"
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == backend]
            if gpus:
                for d in prefs.devices:
                    d.use = d.type == backend
                scene.cycles.device = "GPU"
                device_used = f"{backend}:{gpus[0].name}"
                break
        except Exception:
            continue
    return device_used


def build_hp_concrete_material():
    """Procedural Cycles concrete + chipped Pointiness edge-wear + upward moss material for HP baking."""
    mat = bpy.data.materials.new("M_HP_ConcreteSculpt")
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.0
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    geom = nt.nodes.new("ShaderNodeNewGeometry")

    # Multi-scale 3D noise for concrete mineral grain & staining
    n_macro = nt.nodes.new("ShaderNodeTexNoise")
    n_macro.inputs["Scale"].default_value = 4.5
    n_macro.inputs["Detail"].default_value = 8.0
    n_macro.inputs["Roughness"].default_value = 0.62
    nt.links.new(tex_coord.outputs["Object"], n_macro.inputs["Vector"])

    n_micro = nt.nodes.new("ShaderNodeTexNoise")
    n_micro.inputs["Scale"].default_value = 34.0
    n_micro.inputs["Detail"].default_value = 10.0
    n_micro.inputs["Roughness"].default_value = 0.72
    nt.links.new(tex_coord.outputs["Object"], n_micro.inputs["Vector"])

    # Concrete base color ramp (linear dark damp -> weathered warm grey)
    ramp_base = nt.nodes.new("ShaderNodeValToRGB")
    ramp_base.color_ramp.elements[0].position = 0.25
    ramp_base.color_ramp.elements[0].color = (0.065, 0.062, 0.055, 1.0)
    ramp_base.color_ramp.elements[1].position = 0.78
    ramp_base.color_ramp.elements[1].color = (0.21, 0.20, 0.175, 1.0)
    nt.links.new(n_macro.outputs["Fac"], ramp_base.inputs["Fac"])

    # Mix micro mineral speckle
    mix_micro = nt.nodes.new("ShaderNodeMix")
    mix_micro.data_type = "RGBA"
    mix_micro.blend_type = "MULTIPLY"
    mix_micro.inputs["Factor"].default_value = 0.42
    nt.links.new(ramp_base.outputs["Color"], mix_micro.inputs["A"])
    nt.links.new(n_micro.outputs["Fac"], mix_micro.inputs["B"])

    # Pointiness -> bright dusty chipped concrete ridges & dark sharp cavities
    ramp_edge = nt.nodes.new("ShaderNodeValToRGB")
    ramp_edge.color_ramp.elements[0].position = 0.505
    ramp_edge.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    ramp_edge.color_ramp.elements[1].position = 0.565
    ramp_edge.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(geom.outputs["Pointiness"], ramp_edge.inputs["Fac"])

    mix_edge = nt.nodes.new("ShaderNodeMix")
    mix_edge.data_type = "RGBA"
    mix_edge.inputs["B"].default_value = (0.31, 0.295, 0.26, 1.0)
    nt.links.new(ramp_edge.outputs["Color"], mix_edge.inputs["Factor"])
    nt.links.new(mix_micro.outputs["Result"], mix_edge.inputs["A"])

    # Crevice darkening via Pointiness < 0.49
    ramp_cav = nt.nodes.new("ShaderNodeValToRGB")
    ramp_cav.color_ramp.elements[0].position = 0.435
    ramp_cav.color_ramp.elements[0].color = (0.45, 0.43, 0.39, 1.0)
    ramp_cav.color_ramp.elements[1].position = 0.495
    ramp_cav.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(geom.outputs["Pointiness"], ramp_cav.inputs["Fac"])

    mix_cav = nt.nodes.new("ShaderNodeMix")
    mix_cav.data_type = "RGBA"
    mix_cav.blend_type = "MULTIPLY"
    mix_cav.inputs["Factor"].default_value = 0.72
    nt.links.new(mix_edge.outputs["Result"], mix_cav.inputs["A"])
    nt.links.new(ramp_cav.outputs["Color"], mix_cav.inputs["B"])

    # Upward-facing moss patches (Normal.Z + macro noise)
    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Normal"], sep_n.inputs["Vector"])
    add_moss = nt.nodes.new("ShaderNodeMath")
    add_moss.operation = "MULTIPLY"
    nt.links.new(sep_n.outputs["Z"], add_moss.inputs[0])
    nt.links.new(n_macro.outputs["Fac"], add_moss.inputs[1])

    ramp_moss = nt.nodes.new("ShaderNodeValToRGB")
    ramp_moss.color_ramp.elements[0].position = 0.36
    ramp_moss.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    ramp_moss.color_ramp.elements[1].position = 0.56
    ramp_moss.color_ramp.elements[1].color = (0.78, 0.78, 0.78, 1.0)
    nt.links.new(add_moss.outputs["Value"], ramp_moss.inputs["Fac"])

    mix_moss = nt.nodes.new("ShaderNodeMix")
    mix_moss.data_type = "RGBA"
    mix_moss.inputs["B"].default_value = (0.032, 0.056, 0.018, 1.0)
    nt.links.new(ramp_moss.outputs["Color"], mix_moss.inputs["Factor"])
    nt.links.new(mix_cav.outputs["Result"], mix_moss.inputs["A"])
    nt.links.new(mix_moss.outputs["Result"], bsdf.inputs["Base Color"])

    # Roughness: concrete 0.78..0.94, moss 0.96
    map_r = nt.nodes.new("ShaderNodeMapRange")
    map_r.inputs["To Min"].default_value = 0.76
    map_r.inputs["To Max"].default_value = 0.96
    nt.links.new(n_micro.outputs["Fac"], map_r.inputs["Value"])
    nt.links.new(map_r.outputs["Result"], bsdf.inputs["Roughness"])

    # Fine procedural bump so baked Tangent Normal carries crisp micro concrete pits & aggregate
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.72
    bump.inputs["Distance"].default_value = 0.018
    nt.links.new(n_micro.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def make_fractured_block_hp(name: str, dims: tuple[float, float, float], seed: int, hp_mat):
    """Create a sculpted high-poly fractured concrete chunk using Voxel Remesh + 2-stage Displace."""
    rng = random.Random(seed)
    bm = bmesh.new()
    sx, sy, sz = dims
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((sx, sy, sz, 1.0)))
    bmesh.ops.subdivide_edges(bm, edges=bm.edges, cuts=4, use_grid_fill=True)

    # Shear & cleave 3 oblique fracture planes across corners so silhouette reads broken concrete, not a box
    for _ in range(3):
        nrm = Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-0.4, 1.0))).normalized()
        offset = min(sx, sy, sz) * rng.uniform(0.30, 0.46)
        for v in bm.verts:
            d = v.co.dot(nrm) - offset
            if d > 0.0:
                v.co -= nrm * (d * rng.uniform(0.50, 0.78))

    # Add broad irregular rock fracture lumpiness before voxel remesh
    for v in bm.verts:
        p = v.co
        w = (
            0.055 * math.sin(p.x * 5.2 + seed) * math.cos(p.y * 4.7 - seed)
            + 0.035 * math.sin(p.z * 7.8 + p.x * 3.1)
        )
        v.co += v.co.normalized() * w

    # Flatten bottom slightly so rubble seats solidly into asphalt/earth
    for v in bm.verts:
        if v.co.z < -sz * 0.34:
            v.co.z = -sz * 0.34 + (v.co.z + sz * 0.34) * 0.25

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(f"{name}_HP")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(hp_mat)
    ob = bpy.data.objects.new(f"{name}_HP", mesh)
    bpy.context.scene.collection.objects.link(ob)

    # 1. Voxel Remesh for uniform watertight sculpt topology (~30-45K tris)
    m_rem = ob.modifiers.new("VoxelRemesh", "REMESH")
    m_rem.mode = "VOXEL"
    m_rem.voxel_size = 0.017
    m_rem.use_smooth_shade = True

    # 2. Angular Voronoi chip displacement
    tex_v = bpy.data.textures.new(f"TexV_{seed}", type="VORONOI")
    tex_v.distance_metric = "DISTANCE"
    tex_v.noise_scale = 0.36
    m_d1 = ob.modifiers.new("DispVoronoi", "DISPLACE")
    m_d1.texture = tex_v
    m_d1.texture_coords = "OBJECT"
    m_d1.strength = 0.052
    m_d1.mid_level = 0.5

    # 3. Medium concrete fracture roughness
    tex_c = bpy.data.textures.new(f"TexC_{seed}", type="CLOUDS")
    tex_c.noise_scale = 0.14
    tex_c.noise_depth = 4
    m_d2 = ob.modifiers.new("DispClouds", "DISPLACE")
    m_d2.texture = tex_c
    m_d2.texture_coords = "OBJECT"
    m_d2.strength = 0.024
    m_d2.mid_level = 0.5

    # 4. Slight smoothing pass to kill any single-voxel spikes while keeping sharp fracture ridges
    m_sm = ob.modifiers.new("Smooth", "SMOOTH")
    m_sm.factor = 0.30
    m_sm.iterations = 1

    bpy.context.view_layer.objects.active = ob
    for mod in list(ob.modifiers):
        bpy.ops.object.modifier_apply(modifier=mod.name)

    ob.data.polygons.foreach_set("use_smooth", [True] * len(ob.data.polygons))
    return ob


def make_lp_from_hp(hp_ob, lp_name: str, quadrant_idx: int, target_tris: int = 580):
    """Decimate HP sculpt to clean LP game mesh and map Smart UVs into one dedicated 2K atlas quadrant."""
    lp_mesh = hp_ob.data.copy()
    lp_mesh.name = lp_name
    lp_mesh.materials.clear()
    lp_ob = bpy.data.objects.new(lp_name, lp_mesh)
    bpy.context.scene.collection.objects.link(lp_ob)

    hp_tris = sum(len(p.vertices) - 2 for p in lp_mesh.polygons)
    ratio = max(0.005, min(0.25, target_tris / max(hp_tris, 1)))

    mod = lp_ob.modifiers.new("Decimate", "DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.ratio = ratio
    bpy.context.view_layer.objects.active = lp_ob
    bpy.ops.object.modifier_apply(modifier=mod.name)

    # Clean topology + smooth shading + Smart UV Project packed cleanly into quadrant
    bm = bmesh.new()
    bm.from_mesh(lp_ob.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
    bmesh.ops.dissolve_degenerate(bm, dist=1e-4, edges=bm.edges)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(lp_ob.data)
    bm.free()
    lp_ob.data.polygons.foreach_set("use_smooth", [True] * len(lp_ob.data.polygons))

    bpy.ops.object.select_all(action="DESELECT")
    lp_ob.select_set(True)
    bpy.context.view_layer.objects.active = lp_ob
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(62.0), island_margin=0.025, area_weight=0.0, correct_aspect=True, scale_to_bounds=True)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Remap [0, 1] UVs into dedicated quadrant with 0.015 inner gutter so bake margin never bleeds across quadrants
    qx = quadrant_idx % 2
    qy = quadrant_idx // 2
    pad = 0.014
    span = 0.5 - pad * 2.0
    u0 = qx * 0.5 + pad
    v0 = qy * 0.5 + pad
    uv_layer = lp_ob.data.uv_layers.active
    for loop in lp_ob.data.loops:
        u, v = uv_layer.data[loop.index].uv
        uv_layer.data[loop.index].uv = (u0 + u * span, v0 + v * span)

    return lp_ob


def new_bake_image(name: str, is_data: bool = False):
    img = bpy.data.images.new(name, width=ATLAS_SIZE, height=ATLAS_SIZE, alpha=False, float_buffer=False)
    img.colorspace_settings.name = "Non-Color" if is_data else "sRGB"
    return img


def bake_pass(pairs: list, img, bake_type: str, pass_filter: set | None = None,
              cage_extrusion: float = 0.16, max_ray_dist: float = 0.42) -> None:
    """Cage-bake all 4 HP->LP pairs sequentially into their isolated quadrants of `img`."""
    scene = bpy.context.scene
    scene.render.bake.use_selected_to_active = True
    scene.render.bake.cage_extrusion = cage_extrusion
    scene.render.bake.max_ray_distance = max_ray_dist
    scene.render.bake.margin = 10
    scene.render.bake.margin_type = "ADJACENT_FACES"
    if bake_type == "NORMAL":
        scene.render.bake.normal_space = "TANGENT"
        scene.render.bake.normal_r = "POS_X"
        scene.render.bake.normal_g = "POS_Y"
        scene.render.bake.normal_b = "POS_Z"
    if bake_type == "DIFFUSE" and pass_filter is not None:
        scene.render.bake.use_pass_direct = "DIRECT" in pass_filter
        scene.render.bake.use_pass_indirect = "INDIRECT" in pass_filter
        scene.render.bake.use_pass_color = "COLOR" in pass_filter

    # Shared dummy target material carrying active Image Texture node for bake output
    bake_mat = bpy.data.materials.get("M_BakeTarget") or bpy.data.materials.new("M_BakeTarget")
    nt = bake_mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    t_node = nt.nodes.new("ShaderNodeTexImage")
    t_node.image = img
    nt.nodes.active = t_node

    for idx, (hp_ob, lp_ob) in enumerate(pairs):
        lp_ob.data.materials.clear()
        lp_ob.data.materials.append(bake_mat)
        scene.render.bake.use_clear = idx == 0

        bpy.ops.object.select_all(action="DESELECT")
        hp_ob.hide_render = False
        hp_ob.hide_viewport = False
        lp_ob.hide_render = False
        lp_ob.hide_viewport = False
        hp_ob.select_set(True)
        lp_ob.select_set(True)
        bpy.context.view_layer.objects.active = lp_ob
        bpy.ops.object.bake(type=bake_type)


def img_to_numpy(img) -> np.ndarray:
    w, h = img.size
    arr = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(arr)
    arr = arr.reshape((h, w, 4))
    # Flip vertically from Blender bottom-up pixels to standard top-down image layout
    return np.flipud(arr)


def build_final_baked_material():
    """Wire the freshly cage-baked 2K Albedo, Normal & ORM maps into a clean glTF-ready PBR material."""
    mat = bpy.data.materials.new("M_Hero_Rubble")
    mat.use_backface_culling = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    def ld(fn: str, is_data: bool):
        im = bpy.data.images.load(str(TEX_DIR / fn), check_existing=False)
        im.colorspace_settings.name = "Non-Color" if is_data else "sRGB"
        return im

    t_alb = nt.nodes.new("ShaderNodeTexImage")
    t_alb.image = ld("T_HeroRubble_Albedo.png", False)
    nt.links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])

    t_orm = nt.nodes.new("ShaderNodeTexImage")
    t_orm.image = ld("T_HeroRubble_ORM.png", True)
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(t_orm.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

    grp = bpy.data.node_groups.get("glTF Material Output")
    if grp is None:
        grp = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
        grp.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    gltf_out = nt.nodes.new("ShaderNodeGroup")
    gltf_out.node_tree = grp
    nt.links.new(sep.outputs["Red"], gltf_out.inputs["Occlusion"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.image = ld("T_HeroRubble_Normal.png", True)
    nrm = nt.nodes.new("ShaderNodeNormalMap")
    nrm.inputs["Strength"].default_value = 1.15
    nt.links.new(t_nrm.outputs["Color"], nrm.inputs["Color"])
    nt.links.new(nrm.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def main() -> None:
    t0 = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = "METRIC"
    device = setup_cycles_gpu(samples=32)

    TEX_DIR.mkdir(parents=True, exist_ok=True)
    hp_mat = build_hp_concrete_material()

    specs = [
        ("Hero_Rubble_ColumnDrum", (1.05, 0.88, 0.68), 9101, 720),
        ("Hero_Rubble_SlabShard", (1.42, 0.98, 0.48), 9202, 720),
        ("Hero_Rubble_CurbBlock", (1.16, 0.62, 0.54), 9303, 660),
        ("Hero_Rubble_MasonryChunk", (0.88, 0.80, 0.62), 9404, 660),
    ]

    pairs = []
    stats = {}
    for q_idx, (name, dims, seed, target_tris) in enumerate(specs):
        hp_ob = make_fractured_block_hp(name, dims, seed, hp_mat)
        lp_ob = make_lp_from_hp(hp_ob, name, q_idx, target_tris=target_tris)
        hp_t = sum(len(p.vertices) - 2 for p in hp_ob.data.polygons)
        lp_t = sum(len(p.vertices) - 2 for p in lp_ob.data.polygons)
        stats[name] = {"hp_tris": hp_t, "lp_tris": lp_t, "quadrant": q_idx}
        pairs.append((hp_ob, lp_ob))

    img_alb = new_bake_image("Bake_Albedo", is_data=False)
    img_nrm = new_bake_image("Bake_Normal", is_data=True)
    img_ao = new_bake_image("Bake_AO", is_data=True)
    img_rgh = new_bake_image("Bake_Rough", is_data=True)

    # Bake 4 passes into shared 2K atlas
    bake_pass(pairs, img_alb, "DIFFUSE", pass_filter={"COLOR"})
    bake_pass(pairs, img_nrm, "NORMAL")
    bpy.context.scene.cycles.samples = 24
    bake_pass(pairs, img_ao, "AO")
    bpy.context.scene.cycles.samples = 8
    bake_pass(pairs, img_rgh, "ROUGHNESS")

    # Save Albedo and Normal directly via Blender (respecting sRGB/Non-Color cleanly)
    img_alb.filepath_raw = str(TEX_DIR / "T_HeroRubble_Albedo.png")
    img_alb.file_format = "PNG"
    img_alb.save()

    img_nrm.filepath_raw = str(TEX_DIR / "T_HeroRubble_Normal.png")
    img_nrm.file_format = "PNG"
    img_nrm.save()

    # Pack ORM (R=AO, G=Roughness, B=0) cleanly in numpy and save via Blender image buffer
    ao_np = img_to_numpy(img_ao)[:, :, 0]
    rgh_np = img_to_numpy(img_rgh)[:, :, 0]
    orm = np.zeros((ATLAS_SIZE, ATLAS_SIZE, 4), dtype=np.float32)
    orm[:, :, 0] = np.clip(ao_np, 0.15, 1.0)
    orm[:, :, 1] = np.clip(rgh_np, 0.45, 0.99)
    orm[:, :, 2] = 0.0
    orm[:, :, 3] = 1.0
    orm_img = new_bake_image("Bake_ORM", is_data=True)
    orm_img.pixels.foreach_set(np.flipud(orm).ravel())
    orm_img.filepath_raw = str(TEX_DIR / "T_HeroRubble_ORM.png")
    orm_img.file_format = "PNG"
    orm_img.save()

    # Remove HP sculpts, assign final baked PBR material to clean LP meshes, and save .blend
    final_mat = build_final_baked_material()
    col_rubble = bpy.data.collections.new("HeroRubble")
    bpy.context.scene.collection.children.link(col_rubble)
    for hp_ob, lp_ob in pairs:
        bpy.data.objects.remove(hp_ob, do_unlink=True)
        lp_ob.data.materials.clear()
        lp_ob.data.materials.append(final_mat)
        for c in list(lp_ob.users_collection):
            c.objects.unlink(lp_ob)
        col_rubble.objects.link(lp_ob)

    # Render a quick 2x2 Cycles turntable/lineup preview so we can inspect the cage bakes visually
    for idx, (_, lp_ob) in enumerate(pairs):
        lp_ob.location = ((idx - 1.5) * 1.45, 0.0, 0.35)
    # World + golden key sun
    world = bpy.data.worlds.new("PreviewWorld")
    bpy.context.scene.world = world
    wnt = world.node_tree
    wnt.nodes.clear()
    wout = wnt.nodes.new("ShaderNodeOutputWorld")
    wbg = wnt.nodes.new("ShaderNodeBackground")
    wbg.inputs["Color"].default_value = (0.35, 0.44, 0.56, 1.0)
    wbg.inputs["Strength"].default_value = 0.9
    wnt.links.new(wbg.outputs["Background"], wout.inputs["Surface"])

    sun_d = bpy.data.lights.new("KeySun", type="SUN")
    sun_d.energy = 3.8
    sun_d.color = (1.0, 0.82, 0.60)
    sun_o = bpy.data.objects.new("KeySun", sun_d)
    sun_o.rotation_euler = Euler((math.radians(66), 0.0, math.radians(-38)), "XYZ")
    bpy.context.scene.collection.objects.link(sun_o)

    cam_d = bpy.data.cameras.new("PreviewCam")
    cam_d.lens = 45.0
    cam_o = bpy.data.objects.new("PreviewCam", cam_d)
    cam_o.location = (0.0, -5.2, 2.2)
    cam_o.rotation_euler = (Vector((0.0, 0.0, 0.35)) - cam_o.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(cam_o)
    bpy.context.scene.camera = cam_o
    bpy.context.scene.render.resolution_x = 1280
    bpy.context.scene.render.resolution_y = 480
    bpy.context.scene.cycles.samples = 24
    bpy.context.scene.view_settings.view_transform = "AgX"
    PREVIEW_PNG.parent.mkdir(parents=True, exist_ok=True)
    bpy.context.scene.render.filepath = str(PREVIEW_PNG)
    bpy.ops.render.render(write_still=True)

    # Reset LP objects cleanly back to world origin and remove preview camera/light before saving library blend
    for _, lp_ob in pairs:
        lp_ob.location = (0.0, 0.0, 0.0)
    bpy.data.objects.remove(cam_o, do_unlink=True)
    bpy.data.objects.remove(sun_o, do_unlink=True)

    bpy.ops.file.pack_all()
    OUT_BLEND.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))

    summary = {
        "device": device,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "archetypes": stats,
        "preview": str(PREVIEW_PNG),
    }
    print("@@JSON@@" + json.dumps(summary))


if __name__ == "__main__":
    main()
