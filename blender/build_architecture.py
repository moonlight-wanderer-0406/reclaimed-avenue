"""Build Reclaimed Avenue architecture, snapped overpass, terrain, puddle, and props in Blender 5.2+.

Coordinate contract:
  Blender metric (1 unit = 1 m), Z-up, camera-facing avenue opens toward -Y.
  glTF export (export_yup=True) maps Blender (x, y, z) -> Three.js (x, z, -y).
"""
import json
import math
import random
from pathlib import Path
import bpy
import bmesh
from mathutils import Vector, Matrix, Euler

SCENE_DIR = Path(__file__).resolve().parent.parent
TEX_DIR = SCENE_DIR / "textures"
OUT_BLEND = SCENE_DIR / "blender" / "reclaimed_architecture.blend"
HERO_RUBBLE_BLEND = SCENE_DIR / "blender" / "hero_rubble_baked.blend"
OUT_META = SCENE_DIR / "blender" / "scene_meta.json"

WATER_LEVEL = -0.085


def ground_height(x: float, y: float) -> float:
    """Shared deterministic terrain & street height in Blender (x, y) coordinates."""
    # Gentle longitudinal street undulation + crown
    undul = 0.055 * math.sin(y * 0.14 + 0.4) + 0.035 * math.cos(x * 0.28 - y * 0.09)
    # Street crown vs raised cracked sidewalks (road width |x| < 6.4)
    ax = abs(x)
    if ax <= 6.2:
        road_base = 0.04 * (1.0 - (ax / 6.2) ** 2) + undul
    elif ax < 6.65:
        t = (ax - 6.2) / 0.45
        s = t * t * (3.0 - 2.0 * t)
        road_base = s * 0.19 + undul * 0.8
    else:
        road_base = 0.19 + undul * 0.7 + max(0.0, ax - 10.5) * 0.035

    # Primary irregular puddle basin centered at Blender (x=-0.75, y=-8.4) -> Three.js (x=-0.75, z=+8.4)
    dx1 = (x + 0.75) / 3.75
    dy1 = (y + 8.4) / 6.15
    ang1 = math.atan2(dy1, dx1)
    warp1 = 1.0 + 0.18 * math.sin(ang1 * 2.0 + 0.7) + 0.11 * math.cos(ang1 * 3.0 - 1.1) + 0.07 * math.sin(ang1 * 5.0)
    r1 = math.sqrt(dx1 * dx1 + dy1 * dy1) / warp1
    basin1 = -0.255 * max(0.0, 1.0 - r1 * r1) ** 1.45 if r1 < 1.0 else 0.0

    # Secondary smaller pothole puddle at (x=2.35, y=-3.4)
    dx2 = (x - 2.35) / 1.85
    dy2 = (y + 3.4) / 2.65
    r2 = math.sqrt(dx2 * dx2 + dy2 * dy2)
    basin2 = -0.175 * max(0.0, 1.0 - r2 * r2) ** 1.4 if r2 < 1.0 else 0.0

    # Cracked sunken dip near foreground right (kept cleanly above WATER_LEVEL so puddle closes naturally!)
    dx3 = (x - 2.8) / 2.2
    dy3 = (y + 15.2) / 2.4
    r3 = math.sqrt(dx3 * dx3 + dy3 * dy3)
    dip3 = -0.035 * max(0.0, 1.0 - r3 * r3) if r3 < 1.0 else 0.0

    # Rubble mound rise under collapsed East corner (x=9.5, y=-9.2)
    rx1 = (x - 9.8) / 5.0
    ry1 = (y + 9.2) / 6.2
    rr1 = math.sqrt(rx1 * rx1 + ry1 * ry1)
    mound1 = 1.65 * max(0.0, 1.0 - rr1 * rr1) ** 1.75 if rr1 < 1.0 else 0.0

    # Rubble mound under collapsed overpass span (x=0.4, y=18.2)
    rx2 = (x - 0.4) / 6.2
    ry2 = (y - 18.2) / 5.4
    rr2 = math.sqrt(rx2 * rx2 + ry2 * ry2)
    mound2 = 1.25 * max(0.0, 1.0 - rr2 * rr2) ** 1.65 if rr2 < 1.0 else 0.0

    # Overgrown wild grove earth rise beyond overpass (y > 20)
    grove = 0.0
    if y > 18.0:
        gt = min(1.0, (y - 18.0) / 16.0)
        grove = gt * (0.28 + 0.25 * math.sin(x * 0.22) * math.cos(y * 0.17))

    return road_base + basin1 + basin2 + dip3 + mound1 + mound2 + grove


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0


def get_or_create_collection(name: str, parent=None):
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        (parent or bpy.context.scene.collection).children.link(col)
    return col


def load_image(filename: str, is_data: bool = False):
    path = TEX_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing texture: {path}")
    img = bpy.data.images.load(str(path), check_existing=True)
    img.colorspace_settings.name = "Non-Color" if is_data else "sRGB"
    return img


def ensure_gltf_ao_group():
    grp = bpy.data.node_groups.get("glTF Material Output")
    if grp is not None:
        return grp
    grp = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
    grp.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    return grp


def build_pbr_material(name: str, prefix: str, uv_scale: float = 1.0,
                       normal_strength: float = 1.0, tint: tuple[float, float, float] | None = None,
                       rough_mult: float = 1.0, use_vcol: bool = False):
    """Build standard glTF-ready PBR material using Albedo + Normal + ORM textures."""
    mat = bpy.data.materials.new(name)
    mat.use_backface_culling = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (uv_scale, uv_scale, uv_scale)
    nt.links.new(tex_coord.outputs["UV"], mapping.inputs["Vector"])

    # Albedo
    t_alb = nt.nodes.new("ShaderNodeTexImage")
    t_alb.image = load_image(f"T_{prefix}_Albedo.png", is_data=False)
    nt.links.new(mapping.outputs["Vector"], t_alb.inputs["Vector"])

    color_out = t_alb.outputs["Color"]
    if tint is not None:
        mix_t = nt.nodes.new("ShaderNodeMix")
        mix_t.data_type = "RGBA"
        mix_t.blend_type = "MULTIPLY"
        mix_t.inputs["Factor"].default_value = 1.0
        mix_t.inputs["B"].default_value = (*tint, 1.0)
        nt.links.new(color_out, mix_t.inputs["A"])
        color_out = mix_t.outputs["Result"]

    if use_vcol:
        vcol = nt.nodes.new("ShaderNodeVertexColor")
        vcol.layer_name = "Col"
        mix_v = nt.nodes.new("ShaderNodeMix")
        mix_v.data_type = "RGBA"
        mix_v.blend_type = "MULTIPLY"
        mix_v.inputs["Factor"].default_value = 0.85
        nt.links.new(color_out, mix_v.inputs["A"])
        nt.links.new(vcol.outputs["Color"], mix_v.inputs["B"])
        color_out = mix_v.outputs["Result"]

    nt.links.new(color_out, bsdf.inputs["Base Color"])

    # ORM (R=AO, G=Roughness, B=Metallic)
    t_orm = nt.nodes.new("ShaderNodeTexImage")
    t_orm.image = load_image(f"T_{prefix}_ORM.png", is_data=True)
    nt.links.new(mapping.outputs["Vector"], t_orm.inputs["Vector"])

    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(t_orm.outputs["Color"], sep.inputs["Color"])

    if abs(rough_mult - 1.0) > 1e-3:
        rmul = nt.nodes.new("ShaderNodeMath")
        rmul.operation = "MULTIPLY"
        rmul.use_clamp = True
        rmul.inputs[1].default_value = rough_mult
        nt.links.new(sep.outputs["Green"], rmul.inputs[0])
        nt.links.new(rmul.outputs["Value"], bsdf.inputs["Roughness"])
    else:
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])

    nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

    gltf_out = nt.nodes.new("ShaderNodeGroup")
    gltf_out.node_tree = ensure_gltf_ao_group()
    nt.links.new(sep.outputs["Red"], gltf_out.inputs["Occlusion"])

    # Normal
    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.image = load_image(f"T_{prefix}_Normal.png", is_data=True)
    nt.links.new(mapping.outputs["Vector"], t_nrm.inputs["Vector"])
    nrm_node = nt.nodes.new("ShaderNodeNormalMap")
    nrm_node.inputs["Strength"].default_value = normal_strength
    nt.links.new(t_nrm.outputs["Color"], nrm_node.inputs["Color"])
    nt.links.new(nrm_node.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def build_glass_material(name: str):
    """Dark weathered broken architectural glass."""
    mat = bpy.data.materials.new(name)
    mat.blend_method = "BLEND" if hasattr(mat, "blend_method") else "HASHED"
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (0.14, 0.18, 0.17, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.22
    bsdf.inputs["Metallic"].default_value = 0.08
    bsdf.inputs["Alpha"].default_value = 0.42
    return mat


def build_dark_interior_material(name: str):
    """Deep dusty shadowed building interior concrete."""
    return build_pbr_material(name, "Concrete_Wall", uv_scale=0.35, normal_strength=0.65, tint=(0.30, 0.30, 0.29), rough_mult=1.15)


def build_decal_material(name: str):
    """Alpha-blended weathering Mesh Decal material (rain streaks, rust bleeds, spalls, faded lane lines)."""
    mat = bpy.data.materials.new(name)
    mat.use_backface_culling = True
    if hasattr(mat, "blend_method"):
        mat.blend_method = "BLEND"
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    t_rgba = nt.nodes.new("ShaderNodeTexImage")
    t_rgba.image = load_image("T_Decal_Atlas_RGBA.png", is_data=False)
    nt.links.new(t_rgba.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(t_rgba.outputs["Alpha"], bsdf.inputs["Alpha"])

    t_orm = nt.nodes.new("ShaderNodeTexImage")
    t_orm.image = load_image("T_Decal_Atlas_ORM.png", is_data=True)
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(t_orm.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.image = load_image("T_Decal_Atlas_Normal.png", is_data=True)
    nrm = nt.nodes.new("ShaderNodeNormalMap")
    nrm.inputs["Strength"].default_value = 1.15
    nt.links.new(t_nrm.outputs["Color"], nrm.inputs["Color"])
    nt.links.new(nrm.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def build_water_placeholder_material(name: str):
    """Placeholder water material replaced with planar-mirror shader in Three.js."""
    mat = bpy.data.materials.new(name)
    mat.use_backface_culling = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (0.06, 0.08, 0.07, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.06
    bsdf.inputs["Metallic"].default_value = 0.0
    return mat


def box_uv_bmesh(bm: bmesh.types.BMesh, scale: float = 0.25) -> None:
    """Clean metric tri-planar box UVs per face loop, preserving pre-mapped Architectural Trim Sheet faces."""
    uv_layer = bm.loops.layers.uv.verify()
    trim_layer = bm.faces.layers.int.get("trim_mapped")
    for face in bm.faces:
        if trim_layer is not None and face[trim_layer] > 0:
            continue
        n = face.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in face.loops:
            co = loop.vert.co
            if az >= ax and az >= ay:
                loop[uv_layer].uv = (co.x * scale, co.y * scale)
            elif ax >= ay:
                loop[uv_layer].uv = (co.y * scale, co.z * scale)
            else:
                loop[uv_layer].uv = (co.x * scale, co.z * scale)


def apply_height_weathering_vcol(bm: bmesh.types.BMesh, z_damp_top: float = 2.6,
                                 base_z: float = 0.0) -> None:
    """Bake subtle vertical moss/damp plinth gradient & underside darkening into a single 'Col' layer."""
    # Remove any default extra color layers so glTF exports ONLY COLOR_0 (no duplicate COLOR_1 bloat!)
    for existing in list(bm.loops.layers.color):
        bm.loops.layers.color.remove(existing)
    col_layer = bm.loops.layers.color.new("Col")
    for face in bm.faces:
        nz = face.normal.z
        under = 0.68 if nz < -0.5 else (0.94 if nz > 0.5 else 0.88)
        for loop in face.loops:
            co = loop.vert.co
            h = max(0.0, co.z - base_z)
            damp = max(0.0, 1.0 - h / max(z_damp_top, 0.1)) ** 1.4
            noise_v = 0.5 + 0.5 * math.sin(co.x * 1.13 + co.y * 0.87) * math.cos(co.z * 0.72)
            damp_eff = damp * (0.65 + 0.35 * noise_v)
            r = under * (1.0 - 0.34 * damp_eff)
            g = under * (1.0 - 0.20 * damp_eff)
            b = under * (1.0 - 0.38 * damp_eff)
            loop[col_layer] = (max(0.18, r), max(0.20, g), max(0.16, b), 1.0)


def finalize_bmesh_object(name: str, bm: bmesh.types.BMesh, materials: list, col,
                          uv_scale: float = 0.22, smooth_angle_deg: float = 34.0,
                          weather_vcol: bool = True, base_z: float = 0.0,
                          bevel_width: float = 0.0, bevel_mat_indices: set[int] | None = None):
    """Clean, UV, optionally bevel concrete corners + Weighted Normals, and link mesh object."""
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
    bmesh.ops.dissolve_degenerate(bm, dist=1e-4, edges=bm.edges)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    box_uv_bmesh(bm, scale=uv_scale)
    if weather_vcol:
        apply_height_weathering_vcol(bm, base_z=base_z)

    # Tag sharp architectural concrete edges for selective Bevel modifier (keeps thin rebar/glass untouched!)
    bevel_edge_weights = []
    if bevel_width > 0.0:
        bm.edges.ensure_lookup_table()
        ang_thresh = math.radians(42.0)
        for e in bm.edges:
            w = 0.0
            if len(e.link_faces) == 2 and e.calc_length() > bevel_width * 3.0:
                f0, f1 = e.link_faces[0], e.link_faces[1]
                mats_ok = bevel_mat_indices is None or (f0.material_index in bevel_mat_indices and f1.material_index in bevel_mat_indices)
                if mats_ok and e.calc_face_angle(0.0) > ang_thresh:
                    w = 1.0
            bevel_edge_weights.append(w)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    for m in materials:
        mesh.materials.append(m)

    if bevel_width > 0.0 and bevel_edge_weights:
        attr = mesh.attributes.new(name="bevel_weight_edge", type="FLOAT", domain="EDGE")
        attr.data.foreach_set("value", bevel_edge_weights)

    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    if bevel_width <= 0.0:
        rad = math.radians(smooth_angle_deg)
        bm_s = bmesh.new()
        bm_s.from_mesh(mesh)
        bm_s.edges.ensure_lookup_table()
        for e in bm_s.edges:
            e.smooth = (len(e.link_faces) == 2) and (e.calc_face_angle(0.0) < rad)
        bm_s.to_mesh(mesh)
        bm_s.free()

    ob = bpy.data.objects.new(name, mesh)
    col.objects.link(ob)

    if bevel_width > 0.0:
        bpy.ops.object.select_all(action="DESELECT")
        ob.select_set(True)
        bpy.context.view_layer.objects.active = ob

        m_bev = ob.modifiers.new("ArchBevel", "BEVEL")
        m_bev.affect = "EDGES"
        m_bev.limit_method = "WEIGHT"
        m_bev.edge_weight = "bevel_weight_edge"
        m_bev.offset_type = "OFFSET"
        m_bev.width = bevel_width
        m_bev.segments = 1
        m_bev.use_clamp_overlap = True
        m_bev.harden_normals = False

        m_wn = ob.modifiers.new("FaceWeightedNormals", "WEIGHTED_NORMAL")
        m_wn.mode = "FACE_AREA"
        m_wn.weight = 60
        m_wn.keep_sharp = True

        bpy.ops.object.modifier_apply(modifier=m_bev.name)
        bpy.ops.object.modifier_apply(modifier=m_wn.name)

    return ob


def add_trim_box(bm: bmesh.types.BMesh, center: Vector, size: Vector, mat_idx: int,
                 band: int, u_per_meter: float = 0.35, rot: Euler | None = None,
                 jitter: float = 0.0, rng: random.Random | None = None):
    """Create an architectural trim box UV-mapped strictly to Band `band` (0..7) of T_Arch_Trim."""
    verts = add_box(bm, center, size, mat_idx=mat_idx, rot=rot, jitter=jitter, rng=rng)
    uv_layer = bm.loops.layers.uv.verify()
    trim_layer = bm.faces.layers.int.get("trim_mapped") or bm.faces.layers.int.new("trim_mapped")
    v_lo = band / 8.0 + 0.008
    v_hi = (band + 1) / 8.0 - 0.008
    v_span = v_hi - v_lo

    # Inverse transform to compute clean local [-0.5..+0.5] coordinates for exact band alignment
    inv_m = Matrix.Translation(center)
    if rot is not None:
        inv_m = inv_m @ rot.to_matrix().to_4x4()
    inv_m.invert()

    vset = set(verts)
    for f in bm.faces:
        if not all(v in vset for v in f.verts):
            continue
        f[trim_layer] = band + 1
        f.normal_update()
        # Local face normal tells whether this is top/bottom or vertical trim side
        ln = (inv_m.to_3x3() @ f.normal).normalized()
        ax, ay, az = abs(ln.x), abs(ln.y), abs(ln.z)
        for loop in f.loops:
            lco = inv_m @ loop.vert.co
            if az >= ax and az >= ay:
                # Top/bottom cap: run U along longest horizontal axis, V across thickness inside band
                if size.x >= size.y:
                    u = (lco.x + size.x * 0.5) * u_per_meter
                    t_v = max(0.0, min(1.0, (lco.y + size.y * 0.5) / max(size.y, 1e-4)))
                else:
                    u = (lco.y + size.y * 0.5) * u_per_meter
                    t_v = max(0.0, min(1.0, (lco.x + size.x * 0.5) / max(size.x, 1e-4)))
            elif ax >= ay:
                u = (lco.y + size.y * 0.5) * u_per_meter
                t_v = max(0.0, min(1.0, (lco.z + size.z * 0.5) / max(size.z, 1e-4)))
            else:
                u = (lco.x + size.x * 0.5) * u_per_meter
                t_v = max(0.0, min(1.0, (lco.z + size.z * 0.5) / max(size.z, 1e-4)))
            loop[uv_layer].uv = (u, v_lo + t_v * v_span)
    return verts


def add_box(bm: bmesh.types.BMesh, center: Vector, size: Vector, mat_idx: int = 0,
            rot: Euler | None = None, jitter: float = 0.0, rng: random.Random | None = None):
    """Create a box with optional rotation and broken-vertex jitter."""
    mat = Matrix.Translation(center)
    if rot is not None:
        mat = mat @ rot.to_matrix().to_4x4()
    mat = mat @ Matrix.Diagonal((size.x, size.y, size.z, 1.0))
    res = bmesh.ops.create_cube(bm, size=1.0, matrix=mat)
    verts = res["verts"]
    if jitter > 0.0 and rng is not None:
        for v in verts:
            v.co.x += rng.uniform(-jitter, jitter)
            v.co.y += rng.uniform(-jitter, jitter)
            v.co.z += rng.uniform(-jitter * 0.6, jitter * 0.6)
    vset = set(verts)
    for f in bm.faces:
        if all(v in vset for v in f.verts):
            f.material_index = mat_idx
    return verts


def add_jagged_slab(bm: bmesh.types.BMesh, x0: float, x1: float, y0: float, y1: float,
                    z0: float, z1: float, break_side: str, rng: random.Random,
                    mat_top: int = 0, mat_broken: int = 1, segs: int = 10, amp: float = 0.65):
    """Build a concrete floor/deck slab with one realistically fractured jagged edge."""
    # Construct polygon footprint in XY with jagged edge along break_side ('+x', '-x', '+y', '-y')
    pts = []
    if break_side == "-y":
        pts.append((x0, y1))
        pts.append((x1, y1))
        for i in range(segs + 1):
            t = i / segs
            px = x1 + (x0 - x1) * t
            edge_w = math.sin(t * math.pi)
            py = y0 + rng.uniform(-amp, amp) * (0.35 + 0.65 * edge_w)
            pts.append((px, py))
    elif break_side == "+x":
        pts.append((x0, y0))
        for i in range(segs + 1):
            t = i / segs
            py = y0 + (y1 - y0) * t
            px = x1 + rng.uniform(-amp, amp) * (0.35 + 0.65 * math.sin(t * math.pi))
            pts.append((px, py))
        pts.append((x0, y1))
    elif break_side == "-x":
        pts.append((x1, y1))
        for i in range(segs + 1):
            t = i / segs
            py = y1 + (y0 - y1) * t
            px = x0 + rng.uniform(-amp, amp) * (0.35 + 0.65 * math.sin(t * math.pi))
            pts.append((px, py))
        pts.append((x1, y0))
    else:  # '+y'
        pts.append((x1, y0))
        pts.append((x0, y0))
        for i in range(segs + 1):
            t = i / segs
            px = x0 + (x1 - x0) * t
            py = y1 + rng.uniform(-amp, amp) * (0.35 + 0.65 * math.sin(t * math.pi))
            pts.append((px, py))

    # Guarantee counter-clockwise XY winding so top/bottom/side normals are 100% outward manifold
    area2 = sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1] for i in range(len(pts)))
    if area2 < 0:
        pts.reverse()

    # Build top & bottom rings and side quads
    bot_v = [bm.verts.new((px, py, z0)) for px, py in pts]
    top_v = [bm.verts.new((px, py, z1)) for px, py in pts]
    n = len(pts)

    f_top = bm.faces.new(top_v)
    f_top.material_index = mat_top
    f_bot = bm.faces.new(list(reversed(bot_v)))
    f_bot.material_index = mat_top

    broken_pts = []
    for i in range(n):
        j = (i + 1) % n
        qf = bm.faces.new((bot_v[i], bot_v[j], top_v[j], top_v[i]))
        p0, p1 = pts[i], pts[j]
        # Detect jagged fracture side by proximity to break_side boundary
        if break_side == "-y":
            is_jagged = max(p0[1], p1[1]) < y0 + amp * 1.15
        elif break_side == "+y":
            is_jagged = min(p0[1], p1[1]) > y1 - amp * 1.15
        elif break_side == "+x":
            is_jagged = min(p0[0], p1[0]) > x1 - amp * 1.15
        else:
            is_jagged = max(p0[0], p1[0]) < x0 + amp * 1.15
        qf.material_index = mat_broken if is_jagged else mat_top
        if is_jagged:
            mid = (bot_v[i].co + top_v[i].co) * 0.5
            broken_pts.append(mid.copy())

    bmesh.ops.triangulate(bm, faces=[f_top, f_bot])
    return broken_pts


def add_bent_rebar(bm: bmesh.types.BMesh, origin: Vector, direction: Vector, length: float,
                   radius: float, rng: random.Random, mat_idx: int = 2, droop: float = 0.45):
    """Add a realistic curved, bent rusted reinforcing steel rod (multi-segment tube)."""
    segs = 6
    sides = 5
    d = direction.normalized()
    # Embed rebar root 0.32m inside parent concrete so it never detaches/floats
    root = origin - d * 0.32
    pts = [root]
    lateral = Vector((rng.uniform(-0.25, 0.25), rng.uniform(-0.25, 0.25), 0.0))
    for i in range(segs + 1):
        t = i / segs
        bend_z = -droop * (t ** 1.8) * length
        p = origin + d * (t * length) + lateral * (t * t * length * 0.4) + Vector((0, 0, bend_z))
        if 2 <= i <= segs - 1:
            p.x += rng.uniform(-0.04, 0.04)
            p.y += rng.uniform(-0.04, 0.04)
        pts.append(p)

    n_pts = len(pts)
    rings = []
    for i, p in enumerate(pts):
        tang = (pts[min(i + 1, n_pts - 1)] - pts[max(i - 1, 0)]).normalized()
        ref = Vector((0, 0, 1)) if abs(tang.z) < 0.9 else Vector((1, 0, 0))
        u = tang.cross(ref).normalized()
        v = tang.cross(u).normalized()
        ring = []
        for s in range(sides):
            th = (s / sides) * 2.0 * math.pi
            ring.append(bm.verts.new(p + (u * math.cos(th) + v * math.sin(th)) * radius))
        rings.append(ring)

    for i in range(n_pts - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(sides):
            sn = (s + 1) % sides
            f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
            f.material_index = mat_idx
    # Cap both ends so mesh is clean & manifold
    f_start = bm.faces.new(list(reversed(rings[0])))
    f_end = bm.faces.new(rings[-1])
    f_start.material_index = mat_idx
    f_end.material_index = mat_idx


def add_cylinder_tube(bm: bmesh.types.BMesh, p0: Vector, p1: Vector, r0: float, r1: float,
                      sides: int = 8, mat_idx: int = 0):
    """Closed tapered cylinder between p0 and p1."""
    axis = p1 - p0
    if axis.length < 1e-5:
        return
    tang = axis.normalized()
    ref = Vector((0, 0, 1)) if abs(tang.z) < 0.9 else Vector((1, 0, 0))
    u = tang.cross(ref).normalized()
    v = tang.cross(u).normalized()
    ring0, ring1 = [], []
    for s in range(sides):
        th = (s / sides) * 2.0 * math.pi
        d = u * math.cos(th) + v * math.sin(th)
        ring0.append(bm.verts.new(p0 + d * r0))
        ring1.append(bm.verts.new(p1 + d * r1))
    for s in range(sides):
        sn = (s + 1) % sides
        f = bm.faces.new((ring0[s], ring0[sn], ring1[sn], ring1[s]))
        f.material_index = mat_idx
    f0 = bm.faces.new(list(reversed(ring0)))
    f1 = bm.faces.new(ring1)
    f0.material_index = mat_idx
    f1.material_index = mat_idx


def add_broken_window_bay(bm: bmesh.types.BMesh, center: Vector, width: float, height: float,
                          facing: str, rng: random.Random, mat_rust: int, mat_glass: int):
    """Add recessed twisted metal window frame mullions and jagged residual glass shards."""
    # facing: '+x', '-x', '-y', '+y' determines frame plane orientation
    frame_t = 0.055
    frame_d = 0.09
    if facing in ("+x", "-x"):
        # Frame lies in YZ plane
        add_box(bm, center + Vector((0, 0, height * 0.5 - frame_t * 0.5)), Vector((frame_d, width, frame_t)), mat_rust)
        add_box(bm, center + Vector((0, 0, -height * 0.5 + frame_t * 0.5)), Vector((frame_d, width, frame_t)), mat_rust)
        add_box(bm, center + Vector((0, -width * 0.5 + frame_t * 0.5, 0)), Vector((frame_d, frame_t, height)), mat_rust)
        add_box(bm, center + Vector((0, width * 0.5 - frame_t * 0.5, 0)), Vector((frame_d, frame_t, height)), mat_rust)
        # Central vertical mullion (sometimes bent/broken)
        if rng.random() > 0.25:
            bend = Euler((rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08), 0))
            mull_h = height * rng.uniform(0.55, 1.0)
            add_box(bm, center + Vector((0, 0, (height - mull_h) * 0.5)), Vector((frame_d * 0.8, 0.045, mull_h)), mat_rust, rot=bend)
        # Transom bar
        if rng.random() > 0.35:
            add_box(bm, center + Vector((0, 0, height * 0.18)), Vector((frame_d * 0.7, width * 0.96, 0.04)), mat_rust)
        # Jagged corner glass shards (never full clean windows)
        for corner in (-1, 1):
            if rng.random() < 0.55:
                sw = width * rng.uniform(0.18, 0.42)
                sh = height * rng.uniform(0.22, 0.52)
                y_corner = center.y + corner * (width * 0.5 - frame_t)
                z_corner = center.z + (height * 0.5 - frame_t) if rng.random() > 0.45 else center.z - (height * 0.5 - frame_t)
                z_dir = -1.0 if z_corner > center.z else 1.0
                v0 = bm.verts.new((center.x, y_corner, z_corner))
                v1 = bm.verts.new((center.x, y_corner - corner * sw, z_corner))
                v2 = bm.verts.new((center.x, y_corner - corner * sw * 0.45, z_corner + z_dir * sh * 0.55))
                v3 = bm.verts.new((center.x, y_corner, z_corner + z_dir * sh))
                fg = bm.faces.new((v0, v1, v2, v3))
                fg.material_index = mat_glass
                bmesh.ops.triangulate(bm, faces=[fg])
    else:
        # Frame lies in XZ plane
        add_box(bm, center + Vector((0, 0, height * 0.5 - frame_t * 0.5)), Vector((width, frame_d, frame_t)), mat_rust)
        add_box(bm, center + Vector((0, 0, -height * 0.5 + frame_t * 0.5)), Vector((width, frame_d, frame_t)), mat_rust)
        add_box(bm, center + Vector((-width * 0.5 + frame_t * 0.5, 0, 0)), Vector((frame_t, frame_d, height)), mat_rust)
        add_box(bm, center + Vector((width * 0.5 - frame_t * 0.5, 0, 0)), Vector((frame_t, frame_d, height)), mat_rust)
        if rng.random() > 0.25:
            bend = Euler((rng.uniform(-0.07, 0.07), rng.uniform(-0.07, 0.07), 0))
            mull_h = height * rng.uniform(0.55, 1.0)
            add_box(bm, center + Vector((0, 0, (height - mull_h) * 0.5)), Vector((0.045, frame_d * 0.8, mull_h)), mat_rust, rot=bend)
        for corner in (-1, 1):
            if rng.random() < 0.50:
                sw = width * rng.uniform(0.18, 0.40)
                sh = height * rng.uniform(0.22, 0.52)
                x_corner = center.x + corner * (width * 0.5 - frame_t)
                z_corner = center.z + (height * 0.5 - frame_t) if rng.random() > 0.45 else center.z - (height * 0.5 - frame_t)
                z_dir = -1.0 if z_corner > center.z else 1.0
                v0 = bm.verts.new((x_corner, center.y, z_corner))
                v1 = bm.verts.new((x_corner - corner * sw, center.y, z_corner))
                v2 = bm.verts.new((x_corner - corner * sw * 0.42, center.y, z_corner + z_dir * sh * 0.55))
                v3 = bm.verts.new((x_corner, center.y, z_corner + z_dir * sh))
                fg = bm.faces.new((v0, v1, v2, v3))
                fg.material_index = mat_glass
                bmesh.ops.triangulate(bm, faces=[fg])


def build_west_office(mats: dict, col) -> None:
    """5-story modernist abandoned concrete office on the left side of the avenue."""
    rng = random.Random(1001)
    bm = bmesh.new()
    # Material slots: 0=ConcreteWall, 1=Broken, 2=Rust, 3=MossPlinth, 4=Interior, 5=Glass, 6=ArchTrim
    mat_list = [mats["concrete"], mats["broken"], mats["rust"], mats["moss_conc"], mats["interior"], mats["glass"], mats["arch_trim"]]

    x0, x1 = -23.2, -10.0  # +x face (+10.0 side) faces the street!
    y0, y1 = -14.8, 4.4    # -y face faces camera!
    floor_h = [4.1, 3.65, 3.65, 3.65, 3.65]
    z_levels = [0.25]
    for h in floor_h:
        z_levels.append(z_levels[-1] + h)
    top_z = z_levels[-1]

    # Grounded mossy concrete plinth cleanly seated below terrain and stepping above it (no coplanar z-fight)
    add_box(bm, Vector(((x0 + x1) * 0.5, (y0 + y1) * 0.5, -0.45)), Vector((x1 - x0 + 0.52, y1 - y0 + 0.52, 1.85)), mat_idx=3)

    nx_bays, ny_bays = 3, 5
    xs = [x0 + (x1 - x0) * i / nx_bays for i in range(nx_bays + 1)]
    ys = [y0 + (y1 - y0) * j / ny_bays for j in range(ny_bays + 1)]

    # Build floor slabs (inset 0.04m inside facade plane -> zero coplanar z-fighting!), columns, spandrels & deep windows
    for fl in range(len(floor_h)):
        zb = z_levels[fl]
        zt = z_levels[fl + 1]
        fh = zt - zb
        slab_t = 0.30
        spandrel_h = 0.86 if fl > 0 else 0.42
        col_h = fh + 0.04  # overlap 2cm into floor slabs so zero horizontal sky cracks appear between stories

        if fl == 4:
            add_box(bm, Vector(((x0 + x1) * 0.5, (ys[2] + y1 - 0.04) * 0.5, zb + slab_t * 0.5)),
                    Vector((x1 - x0 - 0.08, y1 - ys[2] - 0.04, slab_t)), mat_idx=0)
            bpts = add_jagged_slab(bm, x0 + 0.04, x1 - 0.8, y0 + 1.8, ys[2] + 0.08, zb, zb + slab_t, "-y", rng, 0, 1, segs=9, amp=0.85)
            for bp in bpts:
                if rng.random() < 0.72:
                    add_bent_rebar(bm, bp, Vector((rng.uniform(-0.15, 0.2), -1.0, 0.0)),
                                   rng.uniform(0.85, 1.95), 0.024, rng, mat_idx=2, droop=0.52)
        else:
            add_box(bm, Vector(((x0 + x1) * 0.5, (y0 + y1) * 0.5, zb + slab_t * 0.5)),
                    Vector((x1 - x0 - 0.12, y1 - y0 - 0.12, slab_t)), mat_idx=0)

        # Interior dark partition walls cleanly trimmed under intact roof zone + grounded interior spine column
        y_int_start = ys[3] if fl == 4 else (y0 + 1.3)
        y_int_len = max(1.2, (y1 - 1.3) - y_int_start)
        add_box(bm, Vector((x1 - 3.6, y_int_start + y_int_len * 0.5, zb + slab_t + (fh - slab_t) * 0.5)),
                Vector((0.35, y_int_len, fh - slab_t + 0.02)), mat_idx=4)
        # Continuous concrete structural interior columns supporting the 5th-floor roof slab cleanly
        for col_y in (ys[2], ys[3]):
            add_box(bm, Vector((x1 - 3.6, col_y, zb + fh * 0.5)), Vector((0.56, 0.56, col_h)), mat_idx=0)
        if fl < 4:
            add_box(bm, Vector(((x0 + x1) * 0.5, y0 + 3.6, zb + slab_t + (fh - slab_t) * 0.5)),
                    Vector((x1 - x0 - 2.6, 0.35, fh - slab_t + 0.02)), mat_idx=4)
        for jy in (1, 3):
            if fl == 4 and jy == 1:
                continue
            add_box(bm, Vector((x1 - 2.0, ys[jy], zb + slab_t + (fh - slab_t) * 0.5)),
                    Vector((2.8, 0.22, fh - slab_t + 0.02)), mat_idx=4)

        # Street-facing (+X) structural facade
        for j in range(ny_bays + 1):
            if fl == 4 and j == 0:
                stump_h = 1.45
                add_box(bm, Vector((x1 - 0.12, ys[j], zb + stump_h * 0.5)), Vector((0.62, 0.62, stump_h)), mat_idx=1)
                for _ in range(4):
                    off = Vector((rng.uniform(-0.16, 0.16), rng.uniform(-0.16, 0.16), stump_h))
                    add_bent_rebar(bm, Vector((x1 - 0.12, ys[j], zb)) + off, Vector((0.18, -0.25, 1.0)),
                                   rng.uniform(0.9, 1.5), 0.025, rng, mat_idx=2, droop=0.32)
                continue
            col_mat = 3 if fl == 0 else 0
            add_box(bm, Vector((x1 - 0.12, ys[j], zb + fh * 0.5)), Vector((0.66, 0.58, col_h)), mat_idx=col_mat)

        for j in range(ny_bays):
            if fl == 4 and j == 0:
                continue
            yc = 0.5 * (ys[j] + ys[j + 1])
            bw = (ys[j + 1] - ys[j]) - 0.64
            if fl > 0:
                add_trim_box(bm, Vector((x1 - 0.38, yc, zb + slab_t + spandrel_h * 0.5 + 0.02)), Vector((0.30, bw, spandrel_h)), mat_idx=6, band=1, u_per_meter=0.32)
            add_trim_box(bm, Vector((x1 - 0.28, yc, zt - 0.23)), Vector((0.50, bw, 0.42)), mat_idx=6, band=1, u_per_meter=0.35)
            add_trim_box(bm, Vector((x1 + 0.18, yc, zt - 0.12)), Vector((0.42, bw + 0.18, 0.14)), mat_idx=6, band=2, u_per_meter=0.38)
            win_b = zb + slab_t + (spandrel_h + 0.04 if fl > 0 else 0.04)
            win_t = zt - 0.46
            if fl > 0:
                add_trim_box(bm, Vector((x1 - 0.24, yc, win_b + 0.04)), Vector((0.46, bw - 0.02, 0.09)), mat_idx=6, band=0, u_per_meter=0.45)
            add_broken_window_bay(bm, Vector((x1 - 0.46, yc, 0.5 * (win_b + win_t))), bw - 0.04, win_t - win_b - 0.04, "+x", rng, 2, 5)

        # Camera-facing (-Y) facade
        for i in range(nx_bays + 1):
            if fl == 4 and i >= nx_bays - 1:
                continue
            if i == nx_bays:  # Corner column already built on +X run!
                continue
            col_mat = 3 if fl == 0 else 0
            add_box(bm, Vector((xs[i], y0 + 0.12, zb + fh * 0.5)), Vector((0.58, 0.66, col_h)), mat_idx=col_mat)

        for i in range(nx_bays):
            if fl == 4 and i >= nx_bays - 1:
                continue
            xc = 0.5 * (xs[i] + xs[i + 1])
            bw = (xs[i + 1] - xs[i]) - 0.64
            if fl > 0:
                add_trim_box(bm, Vector((xc, y0 + 0.38, zb + slab_t + spandrel_h * 0.5 + 0.02)), Vector((bw, 0.30, spandrel_h)), mat_idx=6, band=1, u_per_meter=0.32)
            add_trim_box(bm, Vector((xc, y0 + 0.28, zt - 0.23)), Vector((bw, 0.50, 0.42)), mat_idx=6, band=1, u_per_meter=0.35)
            add_trim_box(bm, Vector((xc, y0 - 0.18, zt - 0.12)), Vector((bw + 0.18, 0.40, 0.14)), mat_idx=6, band=2, u_per_meter=0.38)
            win_b = zb + slab_t + (spandrel_h + 0.04 if fl > 0 else 0.04)
            win_t = zt - 0.46
            if fl > 0:
                add_trim_box(bm, Vector((xc, y0 + 0.24, win_b + 0.04)), Vector((bw - 0.02, 0.46, 0.09)), mat_idx=6, band=0, u_per_meter=0.45)
            add_broken_window_bay(bm, Vector((xc, y0 + 0.46, 0.5 * (win_b + win_t))), bw - 0.04, win_t - win_b - 0.04, "-y", rng, 2, 5)

    # Continuous full-height Rear (+Y) and Outer (-X) structural shear walls + pilasters (zero inter-floor daylight cracks!)
    total_h = top_z - z_levels[0] + 0.32
    wall_mid_z = z_levels[0] + total_h * 0.5
    add_box(bm, Vector(((x0 + x1) * 0.5 - 0.04, y1 - 0.24, wall_mid_z)), Vector((x1 - x0 - 0.45, 0.44, total_h)), mat_idx=0)
    add_box(bm, Vector((x0 + 0.24, (y0 + y1) * 0.5 + 0.04, wall_mid_z)), Vector((0.44, y1 - y0 - 0.45, total_h)), mat_idx=0)
    for px in xs[1:-1]:
        add_box(bm, Vector((px, y1 - 0.12, wall_mid_z)), Vector((0.52, 0.42, total_h)), mat_idx=0)
    for py in ys[1:-1]:
        add_box(bm, Vector((x0 + 0.12, py, wall_mid_z)), Vector((0.42, 0.52, total_h)), mat_idx=0)

    # Partial roof slab + parapets + detailed rooftop elevator core & corroded HVAC chillers
    roof_bpts = add_jagged_slab(bm, x0, x1, y0 + 4.4, y1, top_z, top_z + 0.34, "-y", rng, 0, 1, segs=11, amp=0.95)
    for bp in roof_bpts:
        if rng.random() < 0.78:
            add_bent_rebar(bm, bp, Vector((rng.uniform(-0.15, 0.25), -1.0, 0.05)),
                           rng.uniform(0.9, 2.2), 0.025, rng, mat_idx=2, droop=0.58)
    # Parapets along intact edges mapped to Band 3 coping trim (seated 4cm into roof slab!)
    add_trim_box(bm, Vector(((x0 + x1) * 0.5, y1 - 0.20, top_z + 0.78)), Vector((x1 - x0, 0.38, 0.96)), mat_idx=6, band=3, u_per_meter=0.30)
    add_trim_box(bm, Vector((x0 + 0.20, (y0 + 4.4 + y1) * 0.5, top_z + 0.78)), Vector((0.38, y1 - y0 - 4.4, 0.96)), mat_idx=6, band=3, u_per_meter=0.30)
    add_trim_box(bm, Vector((x1 - 0.20, (ys[2] + y1) * 0.5, top_z + 0.78)), Vector((0.38, y1 - ys[2], 0.96)), mat_idx=6, band=3, u_per_meter=0.30)
    # Rooftop elevator bulkhead seated cleanly into roof slab + recessed rusted service door + overhang + HVAC pads
    add_box(bm, Vector((x0 + 4.5, y1 - 4.6, top_z + 1.80)), Vector((4.6, 5.2, 3.24)), mat_idx=0)
    add_trim_box(bm, Vector((x0 + 4.5, y1 - 4.6, top_z + 3.46)), Vector((5.0, 5.6, 0.26)), mat_idx=6, band=2, u_per_meter=0.32)
    add_box(bm, Vector((x0 + 6.82, y1 - 4.6, top_z + 1.38)), Vector((0.14, 1.12, 2.15)), mat_idx=2)
    add_trim_box(bm, Vector((x0 + 7.12, y1 - 4.6, top_z + 2.54)), Vector((0.68, 1.48, 0.14)), mat_idx=6, band=2, u_per_meter=0.45)
    # Corroded HVAC chillers seated on concrete housekeeping plinths with top fan housings
    add_box(bm, Vector((x1 - 3.6, y1 - 4.0, top_z + 0.42)), Vector((2.9, 2.3, 0.24)), mat_idx=3)
    add_box(bm, Vector((x1 - 3.6, y1 - 4.0, top_z + 1.18)), Vector((2.5, 1.9, 1.32)), mat_idx=2)
    add_cylinder_tube(bm, Vector((x1 - 4.1, y1 - 4.0, top_z + 1.80)), Vector((x1 - 4.1, y1 - 4.0, top_z + 2.02)), 0.42, 0.40, 10, 2)
    add_cylinder_tube(bm, Vector((x1 - 3.1, y1 - 4.0, top_z + 1.80)), Vector((x1 - 3.1, y1 - 4.0, top_z + 2.02)), 0.42, 0.40, 10, 2)
    add_box(bm, Vector((x1 - 3.6, y1 - 6.6, top_z + 0.40)), Vector((2.1, 1.8, 0.22)), mat_idx=3)
    add_box(bm, Vector((x1 - 3.6, y1 - 6.6, top_z + 0.96)), Vector((1.7, 1.5, 0.96)), mat_idx=2)

    finalize_bmesh_object("Bldg_WestOffice", bm, mat_list, col, uv_scale=0.22, base_z=0.25,
                          bevel_width=0.024, bevel_mat_indices={0, 3, 6})


def build_east_collapse(mats: dict, col) -> None:
    """4-story collapsed corner commercial building on the right side of the avenue."""
    rng = random.Random(2002)
    bm = bmesh.new()
    mat_list = [mats["concrete"], mats["broken"], mats["rust"], mats["moss_conc"], mats["interior"], mats["glass"], mats["arch_trim"]]

    x0, x1 = 10.0, 23.8    # -x face faces the street!
    y0, y1 = -16.0, 2.2    # -y faces camera!
    floor_h = [4.4, 3.6, 3.6, 3.6]
    z_levels = [0.22]
    for h in floor_h:
        z_levels.append(z_levels[-1] + h)
    top_z = z_levels[-1]

    # Grounded mossy plinth cleanly extending well below terrain and above sidewalk
    add_box(bm, Vector(((x0 + x1) * 0.5, (y0 + y1) * 0.5, -0.45)), Vector((x1 - x0 + 0.52, y1 - y0 + 0.52, 1.85)), mat_idx=3)

    nx_bays, ny_bays = 3, 4
    xs = [x0 + (x1 - x0) * i / nx_bays for i in range(nx_bays + 1)]
    ys = [y0 + (y1 - y0) * j / ny_bays for j in range(ny_bays + 1)]

    collapse_y_cut = [ys[1] - 0.5, ys[1] + 1.4, ys[2] + 0.6, ys[2] + 2.2]
    collapse_x_cut = [xs[0] + 1.0, xs[1] - 0.4, xs[1] + 1.2, xs[1] + 2.6]

    for fl in range(len(floor_h)):
        zb = z_levels[fl]
        zt = z_levels[fl + 1]
        fh = zt - zb
        slab_t = 0.30
        col_h = fh + 0.04  # overlap 2cm into slabs so zero horizontal cracks appear between floors
        cy = collapse_y_cut[fl]
        cx = collapse_x_cut[fl]

        # Rear intact slab portion inset clear of outer facade walls
        bpts_y = add_jagged_slab(bm, x0 + 0.08, x1 - 0.08, cy, y1 - 0.08, zb, zb + slab_t, "-y", rng, 0, 1, segs=10, amp=0.75)
        for bp in bpts_y:
            if rng.random() < 0.72:
                add_bent_rebar(bm, bp, Vector((-0.25, -1.0, -0.05)), rng.uniform(0.9, 2.3), 0.025, rng, mat_idx=2, droop=0.58)

        # East intact side wing offset cleanly by 0.02m in Z where it meets rear slab
        bpts_x = add_jagged_slab(bm, cx, x1 - 0.12, y0 + 0.08, cy + 0.2, zb + 0.02, zb + slab_t + 0.02, "-x", rng, 0, 1, segs=8, amp=0.70)
        for bp in bpts_x:
            if rng.random() < 0.75:
                add_bent_rebar(bm, bp, Vector((-1.0, -0.20, -0.05)), rng.uniform(0.95, 2.15), 0.025, rng, mat_idx=2, droop=0.55)

        # Continuous concrete interior columns supporting the surviving NE roof slab cleanly on every floor!
        add_box(bm, Vector((xs[2], ys[3], zb + fh * 0.5)), Vector((0.58, 0.58, col_h)), mat_idx=0)
        add_box(bm, Vector((xs[1] + 1.8, ys[3], zb + fh * 0.5)), Vector((0.56, 0.56, col_h)), mat_idx=0)
        # Interior dark partition walls strictly tucked under surviving slab (never sticking out naked into open sky on fl==3!)
        y_part_start = ys[3] if fl == 3 else cy
        if y1 - y_part_start > 1.0:
            add_box(bm, Vector((xs[2], (y_part_start + y1 - 0.4) * 0.5, zb + slab_t + (fh - slab_t) * 0.5)),
                    Vector((0.32, max(0.5, y1 - y_part_start - 0.5), fh - slab_t + 0.02)), mat_idx=4)
        if fl < 3:
            add_box(bm, Vector(((cx + x1 - 0.5) * 0.5, ys[2], zb + slab_t + (fh - slab_t) * 0.5)),
                    Vector((max(0.5, x1 - cx - 0.6), 0.30, fh - slab_t + 0.02)), mat_idx=4)
        else:
            add_box(bm, Vector(((xs[1] + 1.8 + x1 - 0.4) * 0.5, ys[3], zb + slab_t + (fh - slab_t) * 0.5)),
                    Vector((max(0.5, x1 - xs[1] - 2.2), 0.30, fh - slab_t + 0.02)), mat_idx=4)

        for j in range(ny_bays + 1):
            if ys[j] < cy - 0.3:
                if fl == 0 and j == 1:
                    add_box(bm, Vector((x0 + 0.25, ys[j], zb + 1.3)), Vector((0.64, 0.64, 2.6)), mat_idx=1)
                    for _ in range(4):
                        add_bent_rebar(bm, Vector((x0 + 0.25 + rng.uniform(-0.14, 0.14), ys[j] + rng.uniform(-0.14, 0.14), zb + 2.55)),
                                       Vector((-0.3, -0.2, 1.0)), rng.uniform(0.8, 1.4), 0.024, rng, mat_idx=2, droop=0.35)
                continue
            add_box(bm, Vector((x0 + 0.25, ys[j], zb + fh * 0.5)), Vector((0.64, 0.60, col_h)), mat_idx=3 if fl == 0 else 0)

        for j in range(ny_bays):
            if ys[j] < cy - 0.2:
                continue
            yc = 0.5 * (ys[j] + ys[j + 1])
            bw = (ys[j + 1] - ys[j]) - 0.66
            if fl > 0:
                add_trim_box(bm, Vector((x0 + 0.42, yc, zb + slab_t + 0.44)), Vector((0.30, bw, 0.82)), mat_idx=6, band=1, u_per_meter=0.32)
            add_trim_box(bm, Vector((x0 + 0.32, yc, zt - 0.24)), Vector((0.50, bw, 0.42)), mat_idx=6, band=1, u_per_meter=0.35)
            add_trim_box(bm, Vector((x0 - 0.14, yc, zt - 0.11)), Vector((0.38, bw + 0.16, 0.14)), mat_idx=6, band=2, u_per_meter=0.38)
            win_b = zb + slab_t + (0.88 if fl > 0 else 0.04)
            win_t = zt - 0.46
            if fl > 0:
                add_trim_box(bm, Vector((x0 + 0.24, yc, win_b + 0.04)), Vector((0.46, bw - 0.02, 0.09)), mat_idx=6, band=0, u_per_meter=0.45)
            add_broken_window_bay(bm, Vector((x0 + 0.50, yc, 0.5 * (win_b + win_t))), bw - 0.04, win_t - win_b - 0.04, "-x", rng, 2, 5)

        for i in range(nx_bays + 1):
            if xs[i] < cx - 0.2:
                continue
            add_box(bm, Vector((xs[i], y0 + 0.22, zb + fh * 0.5)), Vector((0.60, 0.64, col_h)), mat_idx=3 if fl == 0 else 0)
        for i in range(nx_bays):
            if xs[i] < cx - 0.2:
                continue
            xc = 0.5 * (xs[i] + xs[i + 1])
            bw = (xs[i + 1] - xs[i]) - 0.66
            if fl > 0:
                add_trim_box(bm, Vector((xc, y0 + 0.42, zb + slab_t + 0.44)), Vector((bw, 0.30, 0.82)), mat_idx=6, band=1, u_per_meter=0.32)
            add_trim_box(bm, Vector((xc, y0 + 0.32, zt - 0.24)), Vector((bw, 0.50, 0.42)), mat_idx=6, band=1, u_per_meter=0.35)
            win_b = zb + slab_t + (0.88 if fl > 0 else 0.04)
            win_t = zt - 0.46
            if fl > 0:
                add_trim_box(bm, Vector((xc, y0 + 0.24, win_b + 0.04)), Vector((bw - 0.02, 0.46, 0.09)), mat_idx=6, band=0, u_per_meter=0.45)
            add_broken_window_bay(bm, Vector((xc, y0 + 0.50, 0.5 * (win_b + win_t))), bw - 0.04, win_t - win_b - 0.04, "-y", rng, 2, 5)

    # Continuous full-height outer (+X) and rear (+Y) shear walls + pilasters (zero inter-floor daylight cracks!)
    east_total_h = top_z - z_levels[0] + 0.32
    east_mid_z = z_levels[0] + east_total_h * 0.5
    add_box(bm, Vector((x1 - 0.24, (y0 + y1) * 0.5, east_mid_z)), Vector((0.44, y1 - y0 - 0.45, east_total_h)), mat_idx=0)
    add_box(bm, Vector(((x0 + x1) * 0.5, y1 - 0.24, east_mid_z)), Vector((x1 - x0 - 0.45, 0.44, east_total_h)), mat_idx=0)
    for py in ys[1:-1]:
        add_box(bm, Vector((x1 - 0.12, py, east_mid_z)), Vector((0.42, 0.52, east_total_h)), mat_idx=0)

    # Partial broken roof & parapet on surviving north/east wing + drop beams + grounded rooftop mechanical housing
    roof_e_x0 = xs[1] + 1.4
    roof_e_y0 = ys[2] + 1.8
    roof_e_bpts = add_jagged_slab(bm, roof_e_x0, x1, roof_e_y0, y1, top_z, top_z + 0.34, "-y", rng, 0, 1, segs=9, amp=0.68)
    for bp in roof_e_bpts[::2]:
        add_bent_rebar(bm, bp, Vector((-0.25, -1.0, 0.0)), rng.uniform(0.8, 1.7), 0.024, rng, mat_idx=2, droop=0.52)
    # Concrete roof transfer drop-beams tying the surviving NE roof slab directly onto the interior columns
    add_box(bm, Vector(((roof_e_x0 + x1) * 0.5, ys[3], top_z - 0.22)), Vector((x1 - roof_e_x0 - 0.12, 0.48, 0.48)), mat_idx=0)
    add_box(bm, Vector((xs[1] + 1.8, (ys[3] + y1) * 0.5, top_z - 0.22)), Vector((0.48, y1 - ys[3] - 0.12, 0.48)), mat_idx=0)
    add_trim_box(bm, Vector(((roof_e_x0 + x1) * 0.5, y1 - 0.20, top_z + 0.78)), Vector((x1 - roof_e_x0, 0.38, 0.94)), mat_idx=6, band=3, u_per_meter=0.30)
    add_trim_box(bm, Vector((x1 - 0.20, (roof_e_y0 + y1) * 0.5, top_z + 0.78)), Vector((0.38, y1 - roof_e_y0, 0.94)), mat_idx=6, band=3, u_per_meter=0.30)
    # Grounded concrete exhaust bulkhead & rusted chiller box on concrete housekeeping plinth
    add_box(bm, Vector((x1 - 3.2, y1 - 2.6, top_z + 1.35)), Vector((3.2, 3.0, 2.2)), mat_idx=0)
    add_trim_box(bm, Vector((x1 - 3.2, y1 - 2.6, top_z + 2.50)), Vector((3.5, 3.3, 0.22)), mat_idx=6, band=2, u_per_meter=0.36)
    add_box(bm, Vector((x1 - 6.0, y1 - 2.4, top_z + 0.42)), Vector((2.1, 1.9, 0.24)), mat_idx=3)
    add_box(bm, Vector((x1 - 6.0, y1 - 2.4, top_z + 1.02)), Vector((1.8, 1.6, 1.08)), mat_idx=2)

    # Dramatic tilted fallen concrete floor slab resting on the corner rubble talus!
    tilt_slab = bmesh.new()
    add_jagged_slab(tilt_slab, -2.6, 2.6, -2.2, 2.2, -0.15, 0.15, "-x", rng, 0, 1, segs=8, amp=0.45)
    m_tilt = Matrix.Translation(Vector((9.6, -9.8, 2.25))) @ Euler((0.24, -0.46, 0.18)).to_matrix().to_4x4()
    bmesh.ops.transform(tilt_slab, matrix=m_tilt, verts=tilt_slab.verts)
    # Copy tilted slab geometry into main bm
    vmap = {v: bm.verts.new(v.co) for v in tilt_slab.verts}
    for f in tilt_slab.faces:
        nf = bm.faces.new([vmap[v] for v in f.verts])
        nf.material_index = f.material_index
    tilt_slab.free()

    # Protruding bent steel I-beams seated solidly inside the collapse rubble cone (zero floating beams!)
    for _ in range(5):
        bx = rng.uniform(7.8, 12.2)
        by = rng.uniform(-13.2, -6.4)
        bz = ground_height(bx, by) + rng.uniform(-0.04, 0.24)
        add_box(bm, Vector((bx, by, bz)), Vector((rng.uniform(2.2, 4.0), 0.18, 0.22)), mat_idx=2,
                rot=Euler((rng.uniform(-0.32, 0.32), rng.uniform(-0.32, 0.32), rng.uniform(0, math.pi))))

    for _ in range(18):
        bx = rng.uniform(7.6, 13.8)
        by = rng.uniform(-14.2, -4.8)
        bz = ground_height(bx, by)
        sz = Vector((rng.uniform(0.35, 1.15), rng.uniform(0.30, 1.05), rng.uniform(0.22, 0.64)))
        add_box(bm, Vector((bx, by, bz + sz.z * 0.26)), sz, mat_idx=1 if rng.random() < 0.65 else 3,
                rot=Euler((rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4), rng.uniform(0, math.pi))),
                jitter=0.06, rng=rng)

    finalize_bmesh_object("Bldg_EastCollapse", bm, mat_list, col, uv_scale=0.22, base_z=0.22,
                          bevel_width=0.024, bevel_mat_indices={0, 3, 6})


def build_snapped_overpass(mats: dict, col) -> None:
    """Hero snapped elevated concrete highway viaduct crossing the avenue at y=+14.0."""
    rng = random.Random(3003)
    bm = bmesh.new()
    mat_list = [mats["concrete"], mats["broken"], mats["rust"], mats["moss_conc"], mats["asphalt"], mats["arch_trim"]]

    deck_z = 7.45
    deck_w = 9.4   # Y width
    y_center = 14.2
    y_min = y_center - deck_w * 0.5
    y_max = y_center + deck_w * 0.5

    # Twin heavy chamfered piers on left (x=-9.4) and right (x=+9.4) + outer abutment piers
    for px in (-20.5, -9.4, 9.4, 20.5):
        for py in (y_center - 2.35, y_center + 2.35):
            gz = ground_height(px, py)
            # Mossy foundation footing embedded 1.4m deep
            add_box(bm, Vector((px, py, gz - 0.15)), Vector((2.2, 2.2, 2.3)), mat_idx=3)
            # Chamfered octagonal-like shaft (1.35m diameter)
            add_cylinder_tube(bm, Vector((px, py, gz + 0.6)), Vector((px, py, deck_z - 1.75)), 0.74, 0.68, sides=8, mat_idx=0)
        # Heavy hammerhead pier cap connecting the twin columns
        add_box(bm, Vector((px, y_center, deck_z - 1.42)), Vector((1.75, deck_w - 0.9, 0.92)), mat_idx=0)
        # Flared haunch underside brackets
        add_box(bm, Vector((px, y_center - 3.6, deck_z - 1.65)), Vector((1.55, 1.5, 0.48)), mat_idx=0, rot=Euler((0.26, 0, 0)))
        add_box(bm, Vector((px, y_center + 3.6, deck_z - 1.65)), Vector((1.55, 1.5, 0.48)), mat_idx=0, rot=Euler((-0.26, 0, 0)))

    # Left intact cantilevered box-girder span: x from -27.0 to -3.6 (snapped ragged at +X!)
    def build_span_segment(xa: float, xb: float, break_side: str):
        # Upper road deck slab (jagged break on break_side)
        bpts = add_jagged_slab(bm, xa, xb, y_min, y_max, deck_z - 0.36, deck_z, break_side, rng, 0, 1, segs=12, amp=0.95)
        # Asphalt road surface ribbon embedded cleanly into top slab (no floating gap!)
        add_jagged_slab(bm, xa + 0.05, xb - 0.05, y_min + 0.65, y_max - 0.65, deck_z - 0.04, deck_z + 0.06, break_side, rng, 4, 1, segs=10, amp=0.75)
        # Structural box-girder spine underneath overlapping cleanly by 0.04m into deck soffit
        x_spine_b = xb - 0.45 if break_side == "+x" else xb - 0.05
        x_spine_a = xa + 0.45 if break_side == "-x" else xa + 0.05
        add_jagged_slab(bm, x_spine_a, x_spine_b, y_center - 2.95, y_center + 2.95, deck_z - 1.18, deck_z - 0.32,
                        break_side, rng, 0, 1, segs=8, amp=0.75)
        # Transverse underside ribs every 3.2m (embedded 3cm into deck slab soffit -> zero floating gap!)
        n_ribs = max(2, int(abs(xb - xa) / 3.2))
        for k in range(1, n_ribs):
            rx = xa + (xb - xa) * k / n_ribs
            add_box(bm, Vector((rx, y_center, deck_z - 0.62)), Vector((0.34, deck_w - 0.6, 0.58)), mat_idx=0)
        # Concrete Jersey barriers along both edges mapped to Band 7 bridge coping trim!
        bx_a = xa + 0.08 if break_side == "+x" else xa + 0.75
        bx_b = xb - 0.75 if break_side == "+x" else xb - 0.08
        for y_bar in (y_min + 0.32, y_max - 0.32):
            add_trim_box(bm, Vector(((bx_a + bx_b) * 0.5, y_bar, deck_z + 0.42)), Vector((bx_b - bx_a, 0.42, 0.96)), mat_idx=5, band=7, u_per_meter=0.26)
            add_cylinder_tube(bm, Vector((bx_a, y_bar, deck_z + 1.18)), Vector((bx_b, y_bar, deck_z + 1.18)), 0.045, 0.045, 6, 2)
            n_p = max(2, int((bx_b - bx_a) / 2.6))
            for k in range(n_p + 1):
                px_p = bx_a + (bx_b - bx_a) * k / n_p
                add_box(bm, Vector((px_p, y_bar, deck_z + 1.04)), Vector((0.08, 0.08, 0.44)), mat_idx=2)

        # Dense drooping bent rusted rebar curtains embedded directly inside the broken deck slab!
        dir_x = 1.0 if break_side == "+x" else -1.0
        for bp in bpts:
            for _ in range(2):
                off_z = rng.uniform(-0.12, 0.08)
                add_bent_rebar(bm, bp + Vector((0, rng.uniform(-0.16, 0.16), off_z)),
                               Vector((dir_x, rng.uniform(-0.16, 0.16), -0.15)),
                               rng.uniform(1.3, 3.0), 0.028, rng, mat_idx=2, droop=0.66)

    build_span_segment(-27.0, -3.4, "+x")
    build_span_segment(4.2, 27.0, "-x")

    # Collapsed central deck section tilted diagonally into rubble behind the overpass gap!
    fall_bm = bmesh.new()
    add_jagged_slab(fall_bm, -4.4, 4.4, -3.8, 3.8, -0.45, 0.0, "-x", rng, 0, 1, segs=9, amp=0.6)
    add_jagged_slab(fall_bm, -4.0, 4.0, -3.1, 3.1, 0.01, 0.07, "-x", rng, 4, 1, segs=8, amp=0.5)
    # Broken concrete barrier still clinging to one side of the fallen span
    add_box(fall_bm, Vector((0.4, -3.45, 0.42)), Vector((6.8, 0.40, 0.85)), mat_idx=0)
    # Rebar protruding from high broken end
    for k in range(8):
        ry = -3.0 + k * 0.85
        add_bent_rebar(fall_bm, Vector((4.2, ry, -0.18)), Vector((1.0, rng.uniform(-0.15, 0.15), 0.15)),
                       rng.uniform(1.1, 2.2), 0.026, rng, mat_idx=2, droop=0.42)
    m_fall = Matrix.Translation(Vector((1.2, 16.4, 2.55))) @ Euler((-0.34, -0.42, 0.22)).to_matrix().to_4x4()
    bmesh.ops.transform(fall_bm, matrix=m_fall, verts=fall_bm.verts)
    vmap = {v: bm.verts.new(v.co) for v in fall_bm.verts}
    for f in fall_bm.faces:
        nf = bm.faces.new([vmap[v] for v in f.verts])
        nf.material_index = f.material_index
    fall_bm.free()

    # Large concrete rubble chunks beneath the snapped viaduct
    for _ in range(16):
        rx = rng.uniform(-6.2, 7.2)
        ry = rng.uniform(11.5, 21.5)
        rz = ground_height(rx, ry)
        sz = Vector((rng.uniform(0.4, 1.4), rng.uniform(0.35, 1.2), rng.uniform(0.25, 0.72)))
        add_box(bm, Vector((rx, ry, rz + sz.z * 0.22)), sz, mat_idx=1 if rng.random() < 0.6 else 3,
                rot=Euler((rng.uniform(-0.35, 0.35), rng.uniform(-0.35, 0.35), rng.uniform(0, math.pi))),
                jitter=0.06, rng=rng)

    finalize_bmesh_object("Struct_Overpass", bm, mat_list, col, uv_scale=0.20, base_z=0.0,
                          bevel_width=0.026, bevel_mat_indices={0, 3, 5})


def build_east_annex_wall(mats: dict, col) -> None:
    """Weathered ruined concrete retaining annex sealing the far-right horizon behind the overpass pier."""
    rng = random.Random(3505)
    bm = bmesh.new()
    mat_list = [mats["concrete"], mats["broken"], mats["rust"], mats["moss_conc"], mats["interior"], mats["arch_trim"]]
    x0, x1 = 12.4, 28.0
    y0, y1 = 20.6, 26.4
    gz = ground_height(19.0, 23.0)

    # Mossy plinth, recessed dark interior backing (strictly below lowest bay height 5.4m), and weathered roof slab
    add_box(bm, Vector(((x0 + x1) * 0.5, (y0 + y1) * 0.5, gz - 0.35)), Vector((x1 - x0 + 0.4, y1 - y0 + 0.4, 2.2)), mat_idx=3)
    add_box(bm, Vector(((x0 + x1) * 0.5, (y0 + y1) * 0.5 + 0.6, gz + 2.55)), Vector((x1 - x0 - 1.6, y1 - y0 - 2.0, 4.8)), mat_idx=4)
    add_box(bm, Vector(((x0 + x1) * 0.5, (y0 + y1) * 0.5, gz + 5.15)), Vector((x1 - x0 - 0.25, y1 - y0 - 0.25, 0.32)), mat_idx=0)

    # Structural bays along front (-Y) face (stepped broken roofline from 5.6m to 7.2m)
    nx = 4
    xs = [x0 + (x1 - x0) * i / nx for i in range(nx + 1)]
    bay_heights = [5.4, 6.2, 6.9, 6.1]
    for i in range(nx + 1):
        ch = bay_heights[min(i, nx - 1)]
        add_box(bm, Vector((xs[i], y0 + 0.25, gz + ch * 0.5)), Vector((0.62, 0.66, ch)), mat_idx=0)
    for i in range(nx):
        xc = 0.5 * (xs[i] + xs[i + 1])
        bw = (xs[i + 1] - xs[i]) - 0.64
        bh = bay_heights[i]
        add_trim_box(bm, Vector((xc, y0 + 0.42, gz + 1.15)), Vector((bw, 0.34, 1.35)), mat_idx=5, band=1, u_per_meter=0.32)
        add_trim_box(bm, Vector((xc, y0 + 0.32, gz + bh - 0.55)), Vector((bw, 0.48, 0.95)), mat_idx=5, band=1, u_per_meter=0.34)
        add_trim_box(bm, Vector((xc, y0 + 0.22, gz + bh + 0.08)), Vector((bw + 0.16, 0.56, 0.26)), mat_idx=5, band=3, u_per_meter=0.30)
        if i % 2 == 0:
            add_bent_rebar(bm, Vector((xc + 0.4, y0 + 0.25, gz + bh + 0.15)), Vector((-0.2, -0.4, 1.0)),
                           rng.uniform(0.65, 1.15), 0.022, rng, mat_idx=2, droop=0.30)

    # Solid rear/side enclosure walls
    add_box(bm, Vector(((x0 + x1) * 0.5, y1 - 0.25, gz + 3.4)), Vector((x1 - x0 - 0.4, 0.45, 6.6)), mat_idx=0)
    add_box(bm, Vector((x0 + 0.25, (y0 + y1) * 0.5, gz + 2.8)), Vector((0.45, y1 - y0 - 0.6, 5.4)), mat_idx=0)

    finalize_bmesh_object("Bldg_EastAnnexWall", bm, mat_list, col, uv_scale=0.22, base_z=gz,
                          bevel_width=0.024, bevel_mat_indices={0, 3, 5})


def build_background_tower(name: str, x0: float, x1: float, y0: float, y1: float,
                           floors: int, floor_h: float, seed: int, mats: dict, col,
                           shear_corner: str = "front_right") -> None:
    """Weathered mid/far modernist ruined high-rise with structural roof slab, grounded elevator core, trim & bevels."""
    rng = random.Random(seed)
    bm = bmesh.new()
    mat_list = [mats["concrete"], mats["broken"], mats["rust"], mats["moss_conc"], mats["interior"], mats["arch_trim"]]

    gz_base = ground_height((x0 + x1) * 0.5, (y0 + y1) * 0.5)
    z0 = gz_base - 0.1
    top_z = z0 + floors * floor_h

    # Grounded plinth seated solidly below terrain and stepping clearly above
    add_box(bm, Vector(((x0 + x1) * 0.5, (y0 + y1) * 0.5, z0 - 0.65)), Vector((x1 - x0 + 0.55, y1 - y0 + 0.55, 2.25)), mat_idx=3)

    nx = max(3, int((x1 - x0) / 3.6))
    ny = max(3, int((y1 - y0) / 3.8))
    xs = [x0 + (x1 - x0) * i / nx for i in range(nx + 1)]
    ys = [y0 + (y1 - y0) * j / ny for j in range(ny + 1)]

    # Intact surviving rear-half X/Y bounds for sheared top floors & roof slab (guarantees 100% solid support under roof & core!)
    roof_x0 = x0 + 0.08 if shear_corner == "front_right" else (x0 + (x1 - x0) * 0.36)
    roof_x1 = (x1 - (x1 - x0) * 0.36) if shear_corner == "front_right" else (x1 - 0.08)
    roof_y0 = y0 + (y1 - y0) * 0.34
    roof_y1 = y1 - 0.08

    for fl in range(floors):
        zb = z0 + fl * floor_h
        zt = zb + floor_h
        slab_t = 0.30
        col_h = floor_h + 0.04  # overlap 2cm into slabs -> zero horizontal air cracks between floors!
        is_top_damage = fl >= floors - 2

        # Floor slab inset slightly inside outer wall plane
        if is_top_damage and shear_corner == "front_right":
            sx1 = max(roof_x1 + 0.25, x1 - 3.2 * (fl - floors + 3))
            sy0 = min(roof_y0 - 0.15, y0 + 2.0 * (fl - floors + 3))
            bpts = add_jagged_slab(bm, x0 + 0.10, sx1, sy0, y1 - 0.10, zb, zb + slab_t, "-y", rng, 0, 1, segs=8, amp=0.65)
            for bp in bpts[::2]:
                add_bent_rebar(bm, bp, Vector((0.15, -1.0, 0.0)), rng.uniform(1.0, 2.1), 0.03, rng, mat_idx=2, droop=0.52)
            # Clean per-floor recessed interior shear partitions ONLY beneath surviving floor zone (never a raw floating cube!)
            add_box(bm, Vector(((x0 + sx1) * 0.5, (sy0 + y1) * 0.5 + 0.6, zb + slab_t + (floor_h - slab_t) * 0.5)),
                    Vector((max(1.0, sx1 - x0 - 2.6), 0.34, floor_h - slab_t + 0.02)), mat_idx=4)
            add_box(bm, Vector((x0 + (sx1 - x0) * 0.45, (sy0 + y1) * 0.5 + 0.8, zb + slab_t + (floor_h - slab_t) * 0.5)),
                    Vector((0.32, max(1.0, y1 - sy0 - 2.8), floor_h - slab_t + 0.02)), mat_idx=4)
        elif is_top_damage and shear_corner == "front_left":
            sx0 = min(roof_x0 - 0.25, x0 + 3.0 * (fl - floors + 3))
            sy0 = min(roof_y0 - 0.15, y0 + 2.0 * (fl - floors + 3))
            bpts = add_jagged_slab(bm, sx0, x1 - 0.10, sy0, y1 - 0.10, zb, zb + slab_t, "-y", rng, 0, 1, segs=8, amp=0.65)
            for bp in bpts[::2]:
                add_bent_rebar(bm, bp, Vector((-0.15, -1.0, 0.0)), rng.uniform(1.0, 2.1), 0.03, rng, mat_idx=2, droop=0.52)
            add_box(bm, Vector(((sx0 + x1) * 0.5, (sy0 + y1) * 0.5 + 0.6, zb + slab_t + (floor_h - slab_t) * 0.5)),
                    Vector((max(1.0, x1 - sx0 - 2.6), 0.34, floor_h - slab_t + 0.02)), mat_idx=4)
            add_box(bm, Vector((x1 - (x1 - sx0) * 0.45, (sy0 + y1) * 0.5 + 0.8, zb + slab_t + (floor_h - slab_t) * 0.5)),
                    Vector((0.32, max(1.0, y1 - sy0 - 2.8), floor_h - slab_t + 0.02)), mat_idx=4)
        else:
            add_box(bm, Vector(((x0 + x1) * 0.5, (y0 + y1) * 0.5, zb + slab_t * 0.5)),
                    Vector((x1 - x0 - 0.20, y1 - y0 - 0.20, slab_t)), mat_idx=0)
            # Recessed dark room backing walls per intact lower story
            add_box(bm, Vector(((x0 + x1) * 0.5, y0 + 2.6, zb + slab_t + (floor_h - slab_t) * 0.5)),
                    Vector((x1 - x0 - 2.2, 0.34, floor_h - slab_t + 0.02)), mat_idx=4)
            add_box(bm, Vector((x0 + 2.4, (y0 + y1) * 0.5, zb + slab_t + (floor_h - slab_t) * 0.5)),
                    Vector((0.34, y1 - y0 - 2.4, floor_h - slab_t + 0.02)), mat_idx=4)
            add_box(bm, Vector((x1 - 2.4, (y0 + y1) * 0.5, zb + slab_t + (floor_h - slab_t) * 0.5)),
                    Vector((0.34, y1 - y0 - 2.4, floor_h - slab_t + 0.02)), mat_idx=4)

        for i in range(nx + 1):
            if is_top_damage and shear_corner == "front_right" and i >= nx - (fl - floors + 2):
                continue
            if is_top_damage and shear_corner == "front_left" and i <= (fl - floors + 2):
                continue
            add_box(bm, Vector((xs[i], y0 + 0.28, zb + floor_h * 0.5)), Vector((0.54, 0.78, col_h)), mat_idx=3 if fl == 0 else 0)
        for i in range(nx):
            if is_top_damage and shear_corner == "front_right" and i >= nx - 1 - (fl - floors + 2):
                continue
            if is_top_damage and shear_corner == "front_left" and i <= (fl - floors + 2):
                continue
            xc = 0.5 * (xs[i] + xs[i + 1])
            bw = (xs[i + 1] - xs[i]) - 0.56
            add_trim_box(bm, Vector((xc, y0 + 0.44, zb + 0.68)), Vector((bw, 0.32, 0.88)), mat_idx=5, band=1, u_per_meter=0.30)
            add_trim_box(bm, Vector((xc, y0 + 0.26, zt - 0.24)), Vector((bw, 0.56, 0.42)), mat_idx=5, band=1, u_per_meter=0.32)
            if rng.random() > 0.3:
                add_box(bm, Vector((xc, y0 + 0.55, zb + floor_h * 0.58)), Vector((0.06, 0.08, floor_h - 1.45)), mat_idx=2)

        for sx in (x0 + 0.28, x1 - 0.28):
            if is_top_damage and shear_corner == "front_right" and sx > x0 + 1.0:
                continue
            if is_top_damage and shear_corner == "front_left" and sx < x1 - 1.0:
                continue
            for j in range(1, ny):  # skip corner indices 0 and ny to avoid overlapping front/rear corner columns!
                add_box(bm, Vector((sx, ys[j], zb + floor_h * 0.5)), Vector((0.76, 0.54, col_h)), mat_idx=3 if fl == 0 else 0)
            for j in range(ny):
                yc = 0.5 * (ys[j] + ys[j + 1])
                bw = (ys[j + 1] - ys[j]) - 0.56
                add_trim_box(bm, Vector((sx + (0.14 if sx < x0 + 1.0 else -0.14), yc, zb + 0.68)), Vector((0.32, bw, 0.88)), mat_idx=5, band=1, u_per_meter=0.30)
                add_trim_box(bm, Vector((sx, yc, zt - 0.24)), Vector((0.56, bw, 0.42)), mat_idx=5, band=1, u_per_meter=0.32)

    # Continuous monolithic Rear (+Y) shear wall: full height behind intact roof wing, stepped down on sheared corner!
    intact_rear_h = top_z - z0 + 0.34
    intact_mid_z = z0 + intact_rear_h * 0.5
    sheared_top_z = z0 + (floors - 2) * floor_h + 0.36
    sheared_rear_h = sheared_top_z - z0
    sheared_mid_z = z0 + sheared_rear_h * 0.5

    # Full-height intact rear wall directly supporting the roof slab (overlapped slightly past roof inner edge)
    int_w_x0 = x0 + 0.14 if shear_corner == "front_right" else (roof_x0 - 0.18)
    int_w_x1 = (roof_x1 + 0.18) if shear_corner == "front_right" else (x1 - 0.14)
    add_box(bm, Vector(((int_w_x0 + int_w_x1) * 0.5, y1 - 0.25, intact_mid_z)),
            Vector((int_w_x1 - int_w_x0, 0.50, intact_rear_h)), mat_idx=0)

    # Lower sheared-wing rear wall cleanly stepped down to the intact lower floors + fractured top cap & protruding rebar
    sh_w_x0 = int_w_x1 - 0.08 if shear_corner == "front_right" else (x0 + 0.14)
    sh_w_x1 = (x1 - 0.14) if shear_corner == "front_right" else (int_w_x0 + 0.08)
    if sh_w_x1 - sh_w_x0 > 0.6:
        add_box(bm, Vector(((sh_w_x0 + sh_w_x1) * 0.5, y1 - 0.25, sheared_mid_z)),
                Vector((sh_w_x1 - sh_w_x0, 0.50, sheared_rear_h)), mat_idx=0)
        # Broken jagged shoulder stepping down from intact rear wall to sheared corner (avoids flat-billboard cut!)
        step_w = min(2.4, (sh_w_x1 - sh_w_x0) * 0.45)
        step_cx = (int_w_x1 + step_w * 0.45) if shear_corner == "front_right" else (int_w_x0 - step_w * 0.45)
        add_box(bm, Vector((step_cx, y1 - 0.25, sheared_top_z + floor_h * 0.48)),
                Vector((step_w, 0.50, floor_h * 0.96)), mat_idx=1, jitter=0.08, rng=rng)
        add_box(bm, Vector(((sh_w_x0 + sh_w_x1) * 0.5, y1 - 0.25, sheared_top_z + 0.14)),
                Vector((sh_w_x1 - sh_w_x0, 0.54, 0.28)), mat_idx=1, jitter=0.05, rng=rng)
        for rk in range(4):
            rx = sh_w_x0 + (sh_w_x1 - sh_w_x0) * (rk + 0.5) / 4.0
            add_bent_rebar(bm, Vector((rx, y1 - 0.25, sheared_top_z + 0.22)),
                           Vector((0.2 if shear_corner == "front_right" else -0.2, -0.3, 1.0)),
                           rng.uniform(0.75, 1.45), 0.024, rng, mat_idx=2, droop=0.35)

    for px in xs:
        is_intact_px = (px <= int_w_x1 + 0.15) if shear_corner == "front_right" else (px >= int_w_x0 - 0.15)
        ph = intact_rear_h if is_intact_px else sheared_rear_h
        add_box(bm, Vector((px, y1 - 0.14, z0 + ph * 0.5)), Vector((0.54, 0.48, ph)), mat_idx=0)

    # Dedicated concrete support columns + transfer beams directly under the fractured roof slab on top 2 floors!
    inner_edge_x = (roof_x1 - 0.30) if shear_corner == "front_right" else (roof_x0 + 0.30)
    sup_z0 = z0 + (floors - 2) * floor_h
    sup_h = top_z - sup_z0 + 0.06
    for sup_y in (roof_y0 + 0.55, (roof_y0 + roof_y1) * 0.55):
        add_box(bm, Vector((inner_edge_x, sup_y, sup_z0 + sup_h * 0.5)), Vector((0.56, 0.56, sup_h)), mat_idx=0)
    mid_roof_x = 0.5 * (roof_x0 + roof_x1)
    add_box(bm, Vector((mid_roof_x, roof_y0 + 0.55, sup_z0 + sup_h * 0.5)), Vector((0.56, 0.56, sup_h)), mat_idx=0)
    # Concrete transfer beams underneath roof slab edges
    add_box(bm, Vector((inner_edge_x, (roof_y0 + 0.55 + roof_y1) * 0.5, top_z - 0.22)),
            Vector((0.46, roof_y1 - roof_y0 - 0.55, 0.46)), mat_idx=0)
    add_box(bm, Vector(((roof_x0 + roof_x1) * 0.5, roof_y0 + 0.55, top_z - 0.22)),
            Vector((roof_x1 - roof_x0 - 0.20, 0.46, 0.46)), mat_idx=0)

    # Real fractured concrete Roof Slab at top_z spanning intact rear wing + drooping snapped rebar!
    roof_bpts = add_jagged_slab(bm, roof_x0, roof_x1, roof_y0, roof_y1, top_z, top_z + 0.34, "-y", rng, 0, 1, segs=9, amp=0.65)
    for bp in roof_bpts[::2]:
        add_bent_rebar(bm, bp, Vector((0.0, -1.0, 0.0)), rng.uniform(0.9, 1.8), 0.028, rng, mat_idx=2, droop=0.55)

    # Weathered mossy parapet walls (Band 3 coping) seated solidly onto the surviving roof slab perimeter!
    add_trim_box(bm, Vector(((roof_x0 + roof_x1) * 0.5, roof_y1 - 0.18, top_z + 0.78)), Vector((roof_x1 - roof_x0, 0.38, 0.94)), mat_idx=5, band=3, u_per_meter=0.28)
    intact_side_x = roof_x0 + 0.18 if shear_corner == "front_right" else (roof_x1 - 0.18)
    add_trim_box(bm, Vector((intact_side_x, (roof_y0 + roof_y1) * 0.5, top_z + 0.78)), Vector((0.38, roof_y1 - roof_y0, 0.94)), mat_idx=5, band=3, u_per_meter=0.28)

    # Structurally grounded Elevator/Stairwell Core Shaft extending CONTINUOUSLY from top-2 floor slab up through roof!
    core_w, core_d = 4.6, 4.4
    core_x = max(roof_x0 + core_w * 0.5 + 0.4, min(roof_x1 - core_w * 0.5 - 0.4, x0 + (x1 - x0) * (0.28 if shear_corner == "front_right" else 0.72)))
    core_y = y1 - 3.2
    shaft_z0 = z0 + (floors - 2) * floor_h  # anchored 2 full stories deep inside the building frame -> NEVER floats!
    shaft_z1 = top_z + 3.65
    add_box(bm, Vector((core_x, core_y, (shaft_z0 + shaft_z1) * 0.5)), Vector((core_w, core_d, shaft_z1 - shaft_z0)), mat_idx=0)
    add_trim_box(bm, Vector((core_x, core_y, shaft_z1 + 0.12)), Vector((core_w + 0.42, core_d + 0.42, 0.28)), mat_idx=5, band=2, u_per_meter=0.30)
    # Rooftop rusted steel access door, concrete awning & louvered exhaust unit on elevator core
    door_dir = 1.0 if shear_corner == "front_right" else -1.0
    add_box(bm, Vector((core_x + door_dir * (core_w * 0.5 + 0.05), core_y, top_z + 1.38)), Vector((0.14, 1.15, 2.15)), mat_idx=2)
    add_trim_box(bm, Vector((core_x + door_dir * (core_w * 0.5 + 0.34), core_y, top_z + 2.54)), Vector((0.66, 1.48, 0.14)), mat_idx=5, band=2, u_per_meter=0.45)
    add_box(bm, Vector((core_x, core_y - core_d * 0.5 - 0.06, top_z + 2.35)), Vector((1.65, 0.16, 0.85)), mat_idx=2)
    # Rusted rooftop HVAC unit seated cleanly onto roof slab beside the core
    hvac_x = core_x + door_dir * (core_w * 0.5 + 1.85)
    if roof_x0 + 1.2 < hvac_x < roof_x1 - 1.2:
        add_box(bm, Vector((hvac_x, y1 - 2.6, top_z + 0.42)), Vector((2.2, 1.9, 0.24)), mat_idx=3)
        add_box(bm, Vector((hvac_x, y1 - 2.6, top_z + 1.05)), Vector((1.9, 1.6, 1.08)), mat_idx=2)

    finalize_bmesh_object(name, bm, mat_list, col, uv_scale=0.18, base_z=z0,
                          bevel_width=0.024, bevel_mat_indices={0, 3, 5})


def build_terrain_and_puddle(mats: dict, col) -> None:
    """Build cracked undulating asphalt road with non-uniform distance density, curbs, and depth-baked puddle."""
    # Non-uniform X and Y spacing: dense near foreground street/puddle (|x|<10, y in [-22, 22]),
    # sparser in far backdrop — preserves millimeter puddle accuracy while cutting ~50% wasted tris!
    xs_pos = (
        [i * 0.42 for i in range(17)]              # 0 .. 6.72m (road & curb, 0.42m pitch!)
        + [7.5, 8.8, 10.4, 12.6, 16.0, 21.0, 27.0, 34.0]
    )
    xs = [-x for x in reversed(xs_pos[1:])] + xs_pos

    ys = (
        [-30.0, -26.5, -23.5, -21.0, -18.8]
        + [round(-16.8 + i * 0.58, 3) for i in range(44)]  # -16.8 .. +8.14m (puddle & mid-street, high res!)
        + [round(9.2 + i * 1.15, 3) for i in range(16)]    # +9.2 .. +26.45m (overpass & deer clearing)
        + [29.0, 32.5, 36.5, 41.0, 46.5, 53.0, 61.0, 72.0] # far backdrop
    )
    nx = len(xs) - 1
    ny = len(ys) - 1

    grid = [[(x, y, ground_height(x, y)) for x in xs] for y in ys]

    bm = bmesh.new()
    mat_list = [mats["asphalt"], mats["moss_conc"], mats["moss_earth"]]
    verts = [[bm.verts.new(pt) for pt in row] for row in grid]

    for iy in range(ny):
        for ix in range(nx):
            v00 = verts[iy][ix]
            v10 = verts[iy][ix + 1]
            v11 = verts[iy + 1][ix + 1]
            v01 = verts[iy + 1][ix]
            f = bm.faces.new((v00, v10, v11, v01))
            cx = 0.25 * (v00.co.x + v10.co.x + v11.co.x + v01.co.x)
            cy = 0.25 * (v00.co.y + v10.co.y + v11.co.y + v01.co.y)
            ax = abs(cx)
            overgrown = (cy > 21.0 + 3.2 * math.sin(cx * 0.45)) or (ax > 10.6)
            if overgrown:
                f.material_index = 2
            elif ax <= 6.45:
                f.material_index = 2 if ground_height(cx, cy) > 0.42 else 0
            else:
                f.material_index = 1 if ground_height(cx, cy) < 0.48 else 2

    uv_layer = bm.loops.layers.uv.verify()
    for f in bm.faces:
        for loop in f.loops:
            loop[uv_layer].uv = (loop.vert.co.x * 0.26, loop.vert.co.y * 0.26)

    for existing in list(bm.loops.layers.color):
        bm.loops.layers.color.remove(existing)
    col_layer = bm.loops.layers.color.new("Col")
    for f in bm.faces:
        for loop in f.loops:
            co = loop.vert.co
            depth = WATER_LEVEL - co.z
            if depth > -0.14:
                wet = min(1.0, max(0.0, (depth + 0.14) / 0.22))
                c = 1.0 - 0.36 * wet
                loop[col_layer] = (c, c * 0.99, c * 0.96, 1.0)
            else:
                var = 0.88 + 0.12 * math.sin(co.x * 0.37 + co.y * 0.23) * math.cos(co.y * 0.41)
                loop[col_layer] = (var, var, var * 0.98, 1.0)

    # Open terrain heightfield MUST point strictly +Z (Blender up -> Three.js +Y) so road lights accurately
    # from above and back-face culls cleanly from below for the planar puddle mirror!
    for f in bm.faces:
        f.normal_update()
        if f.normal.z < 0.0:
            f.normal_flip()
    mesh = bpy.data.meshes.new("Terrain_Street")
    bm.to_mesh(mesh)
    bm.free()
    for m in mat_list:
        mesh.materials.append(m)
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    ob_terrain = bpy.data.objects.new("Terrain_Street", mesh)
    col.objects.link(ob_terrain)

    # 2. Broken raised curbstone blocks along both road edges mapped to Band 5 chipped curb trim + bevels!
    rng = random.Random(4004)
    bm_curb = bmesh.new()
    for side in (-1.0, 1.0):
        y = -24.0
        while y < 22.0:
            seg_len = rng.uniform(1.3, 2.2)
            # Leave gaps where rubble buried the curb or curb crumbled away
            if rng.random() > 0.16 and not (side > 0 and -13.0 < y < -5.5):
                cx = side * 6.38
                gz = ground_height(cx, y + seg_len * 0.5)
                rot = Euler((rng.uniform(-0.07, 0.07), rng.uniform(-0.09, 0.09), rng.uniform(-0.05, 0.05)))
                add_trim_box(bm_curb, Vector((cx, y + seg_len * 0.5, gz + 0.04)), Vector((0.28, seg_len - 0.05, 0.28)),
                             mat_idx=0, band=5, u_per_meter=0.55, rot=rot, jitter=0.012, rng=rng)
            y += seg_len + rng.uniform(0.04, 0.18)
    finalize_bmesh_object("Street_Curbs", bm_curb, [mats["arch_trim"]], col, uv_scale=0.5, base_z=0.0,
                          bevel_width=0.018, bevel_mat_indices={0})

    # 3. Planar Puddle Water Mesh embedded cleanly inside both puddle basins (generous bounds -> zero straight clip!)
    bm_w = bmesh.new()
    wx0, wx1, wy0, wy1 = -5.8, 5.2, -16.8, 0.8
    wnx, wny = 44, 68
    wverts = []
    for iy in range(wny + 1):
        y = wy0 + (wy1 - wy0) * (iy / wny)
        row = []
        for ix in range(wnx + 1):
            x = wx0 + (wx1 - wx0) * (ix / wnx)
            row.append(bm_w.verts.new((x, y, WATER_LEVEL)))
        wverts.append(row)

    for iy in range(wny):
        for ix in range(wnx):
            v00, v10, v11, v01 = wverts[iy][ix], wverts[iy][ix + 1], wverts[iy + 1][ix + 1], wverts[iy + 1][ix]
            # Keep only quads inside submerged basins with tight clearance (zero coplanar terrain z-fight!)
            min_g = min(ground_height(v.co.x, v.co.y) for v in (v00, v10, v11, v01))
            if min_g < WATER_LEVEL - 0.008:
                bm_w.faces.new((v00, v10, v11, v01))

    # Remove unused vertices outside puddle mask and bake EXACT water depth directly into UV.x!
    # Single source of truth: water.js reads interpolated vDepth directly (ZERO duplicated trig per fragment!)
    loose = [v for v in bm_w.verts if not v.link_faces]
    bmesh.ops.delete(bm_w, geom=loose, context="VERTS")
    uv_w = bm_w.loops.layers.uv.verify()
    for f in bm_w.faces:
        for loop in f.loops:
            co = loop.vert.co
            exact_depth = max(0.0, WATER_LEVEL - ground_height(co.x, co.y))
            # Store exact depth (meters) in uv.x, normalized basin progress in uv.y
            loop[uv_w].uv = (exact_depth, (co.y - wy0) / (wy1 - wy0))
    # Guarantee every flat water quad normal points strictly +Z (Blender up -> Three.js +Y!)
    for f in bm_w.faces:
        f.normal_update()
        if f.normal.z < 0.0:
            f.normal_flip()

    wmesh = bpy.data.meshes.new("Water_Puddle")
    bm_w.to_mesh(wmesh)
    bm_w.free()
    wmesh.materials.append(mats["water"])
    wmesh.polygons.foreach_set("use_smooth", [True] * len(wmesh.polygons))
    ob_water = bpy.data.objects.new("Water_Puddle", wmesh)
    col.objects.link(ob_water)


def build_street_props(mats: dict, col) -> None:
    """Fallen & leaning rusted streetlights, twisted guardrails, concrete barriers, rusted wreckage."""
    rng = random.Random(5005)
    bm = bmesh.new()
    mat_list = [mats["rust"], mats["broken"], mats["moss_conc"], mats["arch_trim"]]

    def add_streetlamp(base_xy: tuple[float, float], yaw: float, tilt_pitch: float, tilt_roll: float, broken_top: bool = False):
        bx, by = base_xy
        bz = ground_height(bx, by)
        lamp_bm = bmesh.new()
        # Concrete base pedestal
        add_box(lamp_bm, Vector((0, 0, 0.22)), Vector((0.42, 0.42, 0.65)), mat_idx=2)
        # Flanged rusted steel base plate
        add_cylinder_tube(lamp_bm, Vector((0, 0, 0.54)), Vector((0, 0, 0.62)), 0.16, 0.14, 8, 0)
        # Tapered steel pole (height ~7.2m)
        pole_h = 5.4 if broken_top else 7.2
        add_cylinder_tube(lamp_bm, Vector((0, 0, 0.60)), Vector((0, 0, pole_h)), 0.105, 0.062, 8, 0)
        if not broken_top:
            # Curved gooseneck arm extending toward road (+X in local space)
            p_prev = Vector((0, 0, pole_h))
            arm_pts = [
                Vector((0.35, 0, pole_h + 0.42)),
                Vector((0.95, 0, pole_h + 0.68)),
                Vector((1.65, 0, pole_h + 0.72)),
                Vector((2.15, 0, pole_h + 0.60)),
            ]
            for pt in arm_pts:
                add_cylinder_tube(lamp_bm, p_prev, pt, 0.055, 0.045, 7, 0)
                p_prev = pt
            # Cobra-head rusted luminaire housing (empty shattered lens)
            add_box(lamp_bm, arm_pts[-1] + Vector((0.26, 0, -0.02)), Vector((0.68, 0.30, 0.16)), mat_idx=0, rot=Euler((0, 0.12, 0)))

        m_lamp = Matrix.Translation(Vector((bx, by, bz))) @ Euler((tilt_pitch, tilt_roll, yaw)).to_matrix().to_4x4()
        bmesh.ops.transform(lamp_bm, matrix=m_lamp, verts=lamp_bm.verts)
        vmap = {v: bm.verts.new(v.co) for v in lamp_bm.verts}
        for f in lamp_bm.faces:
            nf = bm.faces.new([vmap[v] for v in f.verts])
            nf.material_index = f.material_index
        lamp_bm.free()

    # 1. Foreground left fallen streetlight angled cleanly along left sidewalk curb (frames left edge without blocking puddle!)
    add_streetlamp((-8.0, -17.4), yaw=-0.55, tilt_pitch=0.22, tilt_roll=1.18, broken_top=False)
    # 2. Midground left leaning streetlight near West Office
    add_streetlamp((-6.9, -1.8), yaw=0.05, tilt_pitch=-0.12, tilt_roll=0.22, broken_top=False)
    # 3. Midground right snapped streetlight emerging near rubble
    add_streetlamp((7.1, 4.8), yaw=math.pi - 0.18, tilt_pitch=0.16, tilt_roll=-0.34, broken_top=False)
    # 4. Far left crooked broken pole near overpass
    add_streetlamp((-7.0, 9.6), yaw=0.15, tilt_pitch=-0.20, tilt_roll=0.14, broken_top=True)

    # 5. Twisted rusted W-beam roadside guardrails along sidewalk edges
    def add_guardrail_run(x_line: float, y_start: float, y_end: float, step: float = 2.4):
        pts = []
        y = y_start
        while y <= y_end + 0.01:
            bend_x = rng.uniform(-0.22, 0.22)
            gz = ground_height(x_line + bend_x, y)
            sag_z = rng.uniform(-0.18, 0.04)
            pts.append(Vector((x_line + bend_x, y, gz + 0.68 + sag_z)))
            # Vertical rusted steel I-post driven into ground
            post_rot = Euler((rng.uniform(-0.22, 0.22), rng.uniform(-0.28, 0.28), rng.uniform(-0.15, 0.15)))
            add_box(bm, Vector((x_line + bend_x, y, gz + 0.34 + sag_z * 0.5)), Vector((0.09, 0.11, 1.05)), mat_idx=0, rot=post_rot)
            y += step
        for i in range(len(pts) - 1):
            p0, p1 = pts[i], pts[i + 1]
            mid = (p0 + p1) * 0.5
            diff = p1 - p0
            seg_len = diff.length
            yaw_seg = math.atan2(diff.y, diff.x) - math.pi * 0.5
            pitch_seg = math.asin(max(-0.99, min(0.99, diff.z / max(seg_len, 1e-4))))
            # Corrugated W-beam (upper and lower flange rails for crisp shadow profile)
            rot = Euler((pitch_seg, rng.uniform(-0.12, 0.12), yaw_seg))
            add_box(bm, mid + Vector((0, 0, 0.08)), Vector((0.07, seg_len + 0.04, 0.14)), mat_idx=0, rot=rot)
            add_box(bm, mid + Vector((0, 0, -0.08)), Vector((0.07, seg_len + 0.04, 0.14)), mat_idx=0, rot=rot)

    add_guardrail_run(-6.6, -21.5, -13.5)
    add_guardrail_run(-6.6, -6.2, 7.5)
    add_guardrail_run(6.6, -21.0, -14.8)
    add_guardrail_run(6.6, 1.2, 9.2)

    # 6. Weathered jersey roadblock barriers mapped to Band 5 chipped barrier trim + bevels!
    for bx, by, byaw in [(4.2, -13.8, 0.32), (4.6, -10.8, 0.08), (-4.7, 5.2, -0.26), (-3.8, 8.4, 0.45)]:
        gz = ground_height(bx, by)
        rot = Euler((rng.uniform(-0.08, 0.08), rng.uniform(-0.10, 0.10), byaw))
        add_trim_box(bm, Vector((bx, by, gz + 0.16)), Vector((0.62, 2.35, 0.36)), mat_idx=3, band=5, u_per_meter=0.42, rot=rot, jitter=0.014, rng=rng)
        add_trim_box(bm, Vector((bx, by, gz + 0.56)), Vector((0.30, 2.30, 0.52)), mat_idx=3, band=5, u_per_meter=0.42, rot=rot, jitter=0.014, rng=rng)

    # 7. Heavily corroded, half-buried rusted metal structural wreckage / twisted sheet-metal frame near right gutter
    wx, wy = 5.4, -3.6
    wz = ground_height(wx, wy)
    for _ in range(9):
        off = Vector((rng.uniform(-1.2, 1.2), rng.uniform(-1.6, 1.6), rng.uniform(0.05, 0.42)))
        sz = Vector((rng.uniform(0.35, 1.45), rng.uniform(0.14, 0.75), rng.uniform(0.03, 0.12)))
        add_box(bm, Vector((wx, wy, wz)) + off, sz, mat_idx=0,
                rot=Euler((rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), rng.uniform(0, math.pi))))

    # 8. Secondary smaller fractured stones further back (foreground hero debris uses Cycles-baked Hero_Rubble_Baked!)
    for _ in range(18):
        rx = rng.choice([rng.uniform(-9.2, -5.2), rng.uniform(5.2, 9.5)])
        ry = rng.uniform(-8.0, 13.0)
        rz = ground_height(rx, ry)
        if rz < WATER_LEVEL + 0.05:
            continue
        sz = Vector((rng.uniform(0.16, 0.48), rng.uniform(0.14, 0.44), rng.uniform(0.10, 0.30)))
        add_box(bm, Vector((rx, ry, rz + sz.z * 0.24)), sz, mat_idx=1 if rng.random() < 0.6 else 2,
                rot=Euler((rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), rng.uniform(0, math.pi))),
                jitter=0.03, rng=rng)

    finalize_bmesh_object("Props_Street", bm, mat_list, col, uv_scale=0.65, base_z=0.0,
                          bevel_width=0.020, bevel_mat_indices={3})


def build_mesh_decals(mats: dict, col) -> None:
    """Non-coplanar weathering Mesh Decals (16 mm proud): under-sill drips, rust bleeds, spalls & faded lane stripes."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.verify()

    # Atlas UV bounds per quadrant (Blender V=1 top, V=0 bottom)
    QUADS = {
        "rain": (0.01, 0.49, 0.51, 0.99),   # Top-Left: under-sill rain streaks
        "rust": (0.51, 0.99, 0.51, 0.99),   # Top-Right: rebar rust bleeds
        "spall": (0.01, 0.49, 0.01, 0.49),  # Bottom-Left: concrete spall cavity
        "lane": (0.51, 0.99, 0.01, 0.49),   # Bottom-Right: faded road lane stripes
    }

    def add_wall_decal(center: Vector, right_axis: Vector, up_axis: Vector, width: float, height: float, kind: str) -> None:
        u0, u1, v0, v1 = QUADS[kind]
        r = right_axis.normalized() * (width * 0.5)
        u = up_axis.normalized() * (height * 0.5)
        p00 = bm.verts.new(center - r - u)
        p10 = bm.verts.new(center + r - u)
        p11 = bm.verts.new(center + r + u)
        p01 = bm.verts.new(center - r + u)
        f = bm.faces.new((p00, p10, p11, p01))
        f.material_index = 0
        for lp, uv in zip(f.loops, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]):
            lp[uv_layer].uv = uv

    # 1. Under-sill rain streaks on West Office (+X facade at x = -10.0, spandrel front at x = -10.23 -> place 16mm proud at -10.214)
    y0_w, y1_w = -14.8, 4.4
    ys_w = [y0_w + (y1_w - y0_w) * j / 5 for j in range(6)]
    z_w = [0.25, 4.35, 8.0, 11.65, 15.30]
    for fl in (1, 2, 3, 4):
        for j in range(5):
            if fl == 4 and j == 0:
                continue
            yc = 0.5 * (ys_w[j] + ys_w[j + 1])
            bw = (ys_w[j + 1] - ys_w[j]) - 0.72
            # Placed right beneath the window sill on spandrel face (spandrel +X face is at -10.0 - 0.38 + 0.15 = -10.23)
            add_wall_decal(Vector((-10.212, yc, z_w[fl] + 0.74)), Vector((0, 1, 0)), Vector((0, 0, 1)), bw, 0.88, "rain")
            if (fl + j) % 3 == 0:
                add_wall_decal(Vector((-9.77, ys_w[j], z_w[fl] + 1.85)), Vector((0, 1, 0)), Vector((0, 0, 1)), 0.54, 1.45, "spall")

    # 2. Under-sill rain streaks & rebar rust bleeds on East Collapse (-X facade spandrel at x = 10.27)
    y0_e, y1_e = -16.0, 2.2
    ys_e = [y0_e + (y1_e - y0_e) * j / 4 for j in range(5)]
    z_e = [0.22, 4.62, 8.22, 11.82]
    for fl in (1, 2, 3):
        for j in (2, 3):
            yc = 0.5 * (ys_e[j] + ys_e[j + 1])
            bw = (ys_e[j + 1] - ys_e[j]) - 0.74
            add_wall_decal(Vector((10.252, yc, z_e[fl] + 0.74)), Vector((0, -1, 0)), Vector((0, 0, 1)), bw, 0.84, "rain")
        # Rust bleed right beneath broken concrete fracture cut edge on surviving street columns
        add_wall_decal(Vector((9.91, ys_e[2], z_e[fl] + 1.45)), Vector((0, -1, 0)), Vector((0, 0, 1)), 0.60, 1.65, "rust")

    # 3. Overpass south face (-Y at y = 9.48) heavy rain & rebar rust bleed streaks + pier spall patches
    for ox, kind in [(-14.2, "rain"), (-9.4, "spall"), (-6.2, "rust"), (-4.2, "rust"), (5.0, "rust"), (9.4, "spall"), (13.8, "rain")]:
        h_d = 1.65 if kind != "spall" else 2.2
        z_d = 6.95 if kind != "spall" else 4.2
        y_d = 9.48 if kind != "spall" else 11.08
        add_wall_decal(Vector((ox, y_d, z_d)), Vector((1, 0, 0)), Vector((0, 0, 1)), 2.1 if kind != "spall" else 1.25, h_d, kind)

    # 4. Conforming faded cracked yellow-ochre road center lane stripes (hovering +16 mm above Terrain_Street)
    u0, u1, v0, v1 = QUADS["lane"]
    lane_runs = [(-22.5, -16.0), (-2.2, 4.5), (5.5, 11.2)]
    for ya, yb in lane_runs:
        segs = 8
        hw = 0.68
        rows = []
        for s in range(segs + 1):
            t = s / segs
            y = ya + (yb - ya) * t
            xc = -0.18 + 0.08 * math.sin(y * 0.12)
            zl = ground_height(xc - hw, y) + 0.018
            zr = ground_height(xc + hw, y) + 0.018
            rows.append((bm.verts.new((xc - hw, y, zl)), bm.verts.new((xc + hw, y, zr)), t))
        for s in range(segs):
            l0, r0, t0 = rows[s]
            l1, r1, t1 = rows[s + 1]
            # Skip any segment that dips below water surface
            if min(l0.co.z, r0.co.z, l1.co.z, r1.co.z) < WATER_LEVEL + 0.025:
                continue
            f = bm.faces.new((l0, r0, r1, l1))
            f.material_index = 0
            va = v0 + (v1 - v0) * t0
            vb = v0 + (v1 - v0) * t1
            for lp, uv in zip(f.loops, [(u0, va), (u1, va), (u1, vb), (u0, vb)]):
                lp[uv_layer].uv = uv

    mesh = bpy.data.meshes.new("Mesh_Decals")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mats["decal"])
    mesh.polygons.foreach_set("use_smooth", [False] * len(mesh.polygons))
    ob = bpy.data.objects.new("Mesh_Decals", mesh)
    col.objects.link(ob)


def build_baked_hero_rubble(col) -> None:
    """Append the 4 Cycles high-to-low cage-baked fractured concrete archetypes and scatter grounded hero debris."""
    if not HERO_RUBBLE_BLEND.is_file():
        print(f"WARN: {HERO_RUBBLE_BLEND} missing; skipping baked hero rubble")
        return

    archetype_names = [
        "Hero_Rubble_ColumnDrum",
        "Hero_Rubble_SlabShard",
        "Hero_Rubble_CurbBlock",
        "Hero_Rubble_MasonryChunk",
    ]
    with bpy.data.libraries.load(str(HERO_RUBBLE_BLEND), link=False) as (data_from, data_to):
        data_to.objects = [n for n in archetype_names if n in data_from.objects]

    sources = [ob for ob in data_to.objects if ob is not None]
    if not sources:
        return
    shared_mat = sources[0].data.materials[0]

    # Hand-curated foreground & midground placements (x, y, archetype_idx, scale, yaw, pitch, roll, z_sink)
    placements = [
        # Foreground left curb & near fallen streetlamp (sharp framing in street & puddle cams!)
        (-5.6, -16.8, 1, 0.85, 0.42, 0.08, -0.06, 0.14),
        (-6.2, -14.4, 3, 0.72, 1.35, -0.05, 0.10, 0.12),
        (-4.9, -12.6, 2, 0.65, -0.68, 0.04, 0.06, 0.12),
        (-5.9, -8.2,  0, 0.90, 2.15, 0.10, -0.08, 0.16),
        (-6.4, -3.5,  1, 0.95, 0.85, -0.06, 0.08, 0.15),
        # Foreground right near Jersey barrier & cracked sidewalk edge (never blocking puddle mirror!)
        (4.8, -16.2,  2, 0.78, -0.35, 0.06, 0.05, 0.12),
        (5.5, -14.8,  0, 0.92, 1.75, -0.08, 0.06, 0.16),
        (6.4, -12.6,  1, 1.15, 0.55, 0.12, -0.14, 0.18),
        # East collapse rubble talus toe (hero sculpted fractured blocks replacing coarse boxes!)
        (6.8, -10.8,  0, 1.25, 2.40, 0.15, -0.12, 0.22),
        (7.4, -8.6,   1, 1.35, -0.95, 0.22, 0.18, 0.24),
        (6.2, -7.2,   3, 0.95, 0.92, -0.10, 0.12, 0.18),
        (7.8, -5.8,   2, 1.15, 1.62, 0.14, -0.08, 0.20),
        (6.6, -4.4,   0, 1.05, -2.10, 0.08, 0.12, 0.18),
        (8.6, -12.2,  1, 1.30, 0.28, -0.18, 0.20, 0.26),
        (8.9, -7.4,   3, 1.20, 2.75, 0.16, -0.15, 0.24),
        # Mid-avenue & snapped overpass collapse debris field
        (-4.6, 3.2,   3, 0.78, 1.18, 0.06, -0.08, 0.14),
        (4.9,  2.4,   2, 0.82, -0.45, -0.05, 0.08, 0.14),
        (-3.2, 10.6,  1, 1.28, 0.74, 0.14, -0.10, 0.22),
        (-1.4, 12.2,  0, 1.18, 2.05, -0.10, 0.12, 0.20),
        (2.4,  11.8,  3, 1.10, -1.25, 0.12, 0.08, 0.18),
        (4.5,  13.2,  1, 1.32, 0.35, 0.18, -0.14, 0.24),
        (0.6,  14.8,  2, 1.22, 1.88, -0.14, 0.10, 0.22),
    ]

    bm_all = bmesh.new()
    uv_all = bm_all.loops.layers.uv.verify()

    for px, py, a_idx, sc, yaw, pitch, roll, sink in placements:
        src = sources[a_idx % len(sources)]
        gz = ground_height(px, py)
        # Skip if any coordinate accidentally falls inside deep water
        if gz < WATER_LEVEL + 0.02:
            continue
        half_z = src.dimensions.z * sc * 0.5
        mat_xform = (
            Matrix.Translation(Vector((px, py, gz + half_z - sink)))
            @ Euler((pitch, roll, yaw)).to_matrix().to_4x4()
            @ Matrix.Scale(sc, 4)
        )
        bm_tmp = bmesh.new()
        bm_tmp.from_mesh(src.data)
        bmesh.ops.transform(bm_tmp, matrix=mat_xform, verts=bm_tmp.verts)
        uv_src = bm_tmp.loops.layers.uv.active
        vmap = {v: bm_all.verts.new(v.co) for v in bm_tmp.verts}
        for f in bm_tmp.faces:
            nf = bm_all.faces.new([vmap[v] for v in f.verts])
            nf.material_index = 0
            if uv_src is not None:
                for lp_dst, lp_src in zip(nf.loops, f.loops):
                    lp_dst[uv_all].uv = lp_src[uv_src].uv
        bm_tmp.free()

    # Clean up appended template data blocks
    for src in sources:
        mesh_data = src.data
        bpy.data.objects.remove(src, do_unlink=True)
        if mesh_data.users == 0:
            bpy.data.meshes.remove(mesh_data)

    bmesh.ops.recalc_face_normals(bm_all, faces=bm_all.faces)
    mesh_out = bpy.data.meshes.new("Hero_Rubble_Baked")
    bm_all.to_mesh(mesh_out)
    bm_all.free()
    mesh_out.materials.append(shared_mat)
    mesh_out.polygons.foreach_set("use_smooth", [True] * len(mesh_out.polygons))
    ob_out = bpy.data.objects.new("Hero_Rubble_Baked", mesh_out)
    col.objects.link(ob_out)


def main() -> None:
    clear_scene()
    col_export = get_or_create_collection("Export")
    col_arch = get_or_create_collection("Architecture", col_export)
    col_env = get_or_create_collection("Environment", col_export)

    mats = {
        "concrete": build_pbr_material("M_Concrete_Wall", "Concrete_Wall", uv_scale=1.0, normal_strength=1.15, use_vcol=True),
        "broken": build_pbr_material("M_Concrete_Broken", "Concrete_Broken", uv_scale=1.8, normal_strength=1.35, use_vcol=True),
        "moss_conc": build_pbr_material("M_Concrete_Mossy", "Concrete_Mossy", uv_scale=1.0, normal_strength=1.2, use_vcol=True),
        "arch_trim": build_pbr_material("M_Arch_Trim", "Arch_Trim", uv_scale=1.0, normal_strength=1.25, use_vcol=True),
        "decal": build_decal_material("M_Decal_Atlas"),
        "rust": build_pbr_material("M_Rust_Metal", "Rust_Metal", uv_scale=1.6, normal_strength=1.25),
        "asphalt": build_pbr_material("M_Asphalt_Road", "Asphalt_Road", uv_scale=1.0, normal_strength=1.30, use_vcol=True),
        "moss_earth": build_pbr_material("M_Moss_Earth", "Moss_Earth", uv_scale=1.0, normal_strength=1.15, use_vcol=True),
        "interior": build_dark_interior_material("M_Interior_Dark"),
        "glass": build_glass_material("M_Broken_Glass"),
        "water": build_water_placeholder_material("M_Water_Puddle"),
    }

    build_terrain_and_puddle(mats, col_env)
    build_west_office(mats, col_arch)
    build_east_collapse(mats, col_arch)
    build_snapped_overpass(mats, col_arch)
    build_east_annex_wall(mats, col_arch)
    build_background_tower("Bldg_NorthTowerL", -25.8, -10.4, 24.5, 38.8, floors=8, floor_h=3.45,
                           seed=6006, mats=mats, col=col_arch, shear_corner="front_right")
    build_background_tower("Bldg_NorthTowerR", 8.8, 24.4, 30.5, 45.8, floors=9, floor_h=3.55,
                           seed=7007, mats=mats, col=col_arch, shear_corner="front_left")
    build_background_tower("Bldg_FarBackdrop", -13.5, 10.2, 53.0, 64.5, floors=5, floor_h=3.40,
                           seed=8008, mats=mats, col=col_arch, shear_corner="front_right")
    build_street_props(mats, col_env)
    build_mesh_decals(mats, col_arch)
    build_baked_hero_rubble(col_env)

    bpy.ops.file.pack_all()
    OUT_BLEND.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))

    summary = {"blend": str(OUT_BLEND), "water_level": WATER_LEVEL, "objects": {}}
    total_tris = 0
    for ob in bpy.data.objects:
        if ob.type == "MESH":
            tris = sum(len(p.vertices) - 2 for p in ob.data.polygons)
            total_tris += tris
            summary["objects"][ob.name] = {
                "tris": tris,
                "dims": [round(d, 2) for d in ob.dimensions],
                "materials": [m.name for m in ob.data.materials],
            }
    summary["total_tris"] = total_tris
    OUT_META.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("@@JSON@@" + json.dumps(summary))


if __name__ == "__main__":
    main()
