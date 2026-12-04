"""Build Blender 5.2+ botanical trees, hanging vines, woodland ferns, soaring birds, and sculpted wild deer.

Saves editable packed reclaimed_organic.blend and exports clean modular GLBs.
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
OUT_BLEND = SCENE_DIR / "blender" / "reclaimed_organic.blend"


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = "METRIC"
    bpy.context.scene.unit_settings.scale_length = 1.0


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


def build_pbr_material(name: str, prefix: str, uv_scale: float = 1.0, normal_strength: float = 1.0):
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (uv_scale, uv_scale, uv_scale)
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    t_alb = nt.nodes.new("ShaderNodeTexImage")
    t_alb.image = load_image(f"T_{prefix}_Albedo.png", is_data=False)
    nt.links.new(mp.outputs["Vector"], t_alb.inputs["Vector"])
    nt.links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])

    t_orm = nt.nodes.new("ShaderNodeTexImage")
    t_orm.image = load_image(f"T_{prefix}_ORM.png", is_data=True)
    nt.links.new(mp.outputs["Vector"], t_orm.inputs["Vector"])
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(t_orm.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

    gltf_out = nt.nodes.new("ShaderNodeGroup")
    gltf_out.node_tree = ensure_gltf_ao_group()
    nt.links.new(sep.outputs["Red"], gltf_out.inputs["Occlusion"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.image = load_image(f"T_{prefix}_Normal.png", is_data=True)
    nt.links.new(mp.outputs["Vector"], t_nrm.inputs["Vector"])
    nrm = nt.nodes.new("ShaderNodeNormalMap")
    nrm.inputs["Strength"].default_value = normal_strength
    nt.links.new(t_nrm.outputs["Color"], nrm.inputs["Color"])
    nt.links.new(nrm.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def build_foliage_alpha_material(name: str, rgba_file: str, roughness: float = 0.62, use_vcol: bool = True):
    """Alpha-clipped (MASK) botanical foliage material with double-sided rendering."""
    mat = bpy.data.materials.new(name)
    mat.use_backface_culling = False
    if hasattr(mat, "blend_method"):
        mat.blend_method = "CLIP"
    if hasattr(mat, "alpha_threshold"):
        mat.alpha_threshold = 0.36
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = 0.0
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    t_rgba = nt.nodes.new("ShaderNodeTexImage")
    t_rgba.image = load_image(rgba_file, is_data=False)
    nt.links.new(t_rgba.outputs["Alpha"], bsdf.inputs["Alpha"])

    if use_vcol:
        vcol = nt.nodes.new("ShaderNodeVertexColor")
        vcol.layer_name = "Col"
        mix_v = nt.nodes.new("ShaderNodeMix")
        mix_v.data_type = "RGBA"
        mix_v.blend_type = "MULTIPLY"
        mix_v.inputs["Factor"].default_value = 0.85
        nt.links.new(t_rgba.outputs["Color"], mix_v.inputs["A"])
        nt.links.new(vcol.outputs["Color"], mix_v.inputs["B"])
        nt.links.new(mix_v.outputs["Result"], bsdf.inputs["Base Color"])
    else:
        nt.links.new(t_rgba.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def build_plumage_material(name: str, base_col: tuple[float, float, float], rough: float = 0.68):
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (*base_col, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = 0.0
    return mat


def sweep_branch_tube(bm: bmesh.types.BMesh, pts: list[Vector], radii: list[float],
                      sides: int, mat_idx: int, uv_v_start: float = 0.0, root_flare: bool = False):
    """Sweep a smooth UV-mapped tapered organic branch tube along pts."""
    uv_layer = bm.loops.layers.uv.verify()
    # Keep a single 'Col' attribute cleanly (zero duplicate COLOR_1 bloat on glTF export!)
    col_layer = bm.loops.layers.color.get("Col") or bm.loops.layers.color.new("Col")

    rings = []
    v_coords = [uv_v_start]
    for i in range(1, len(pts)):
        v_coords.append(v_coords[-1] + (pts[i] - pts[i - 1]).length * 0.45)

    for i, p in enumerate(pts):
        tang = (pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]).normalized()
        ref = Vector((1, 0, 0)) if abs(tang.x) < 0.85 else Vector((0, 1, 0))
        u_ax = tang.cross(ref).normalized()
        v_ax = tang.cross(u_ax).normalized()
        r = radii[i]
        ring = []
        for s in range(sides):
            th = (s / sides) * 2.0 * math.pi
            # Root fluting near ground base
            flute = 1.0 + (0.24 * math.cos(th * 5.0) if (root_flare and i <= 1) else 0.0)
            off = (u_ax * math.cos(th) + v_ax * math.sin(th)) * (r * flute)
            ring.append(bm.verts.new(p + off))
        rings.append(ring)

    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(sides):
            sn = (s + 1) % sides
            f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
            f.material_index = mat_idx
            u0, u1 = s / sides, (s + 1) / sides
            v0, v1 = v_coords[i], v_coords[i + 1]
            f.loops[0][uv_layer].uv = (u0, v0)
            f.loops[1][uv_layer].uv = (u1, v0)
            f.loops[2][uv_layer].uv = (u1, v1)
            f.loops[3][uv_layer].uv = (u0, v1)
            for lp in f.loops:
                lp[col_layer] = (1.0, 1.0, 1.0, 1.0)

    # Cap branch tip cleanly
    f_cap = bm.faces.new(rings[-1])
    f_cap.material_index = mat_idx
    for lp in f_cap.loops:
        lp[uv_layer].uv = (0.5, v_coords[-1])
        lp[col_layer] = (1.0, 1.0, 1.0, 1.0)


def add_cupped_leaf_sprig(bm: bmesh.types.BMesh, center: Vector, direction: Vector,
                          size: float, rng: random.Random, mat_idx: int,
                          canopy_center: Vector, crown_rad: float):
    """Create a curved 3D cupped multi-quad botanical sprig card (not flat!), with volumetric depth vertex tint."""
    uv_layer = bm.loops.layers.uv.verify()
    # Keep a single 'Col' attribute cleanly (zero duplicate COLOR_1 bloat on glTF export!)
    col_layer = bm.loops.layers.color.get("Col") or bm.loops.layers.color.new("Col")

    fwd = direction.normalized()
    up_ref = Vector((0, 0, 1)) if abs(fwd.z) < 0.88 else Vector((1, 0, 0))
    right = fwd.cross(up_ref).normalized()
    up = right.cross(fwd).normalized()

    # Roll sprig randomly for natural organic botanical clustering
    roll = rng.uniform(-0.85, 0.85)
    cr, sr = math.cos(roll), math.sin(roll)
    r_ax = right * cr + up * sr
    u_ax = -right * sr + up * cr

    # 3x3 curved arched grid (8 triangles -> gently cupped along width & arched along stem!)
    grid = []
    w = size * 0.88
    length = size * 1.15
    arch = size * 0.20
    cup = size * 0.14
    for iv in range(3):
        v = iv / 2.0
        row = []
        for iu in range(3):
            u = iu / 2.0
            su = (u - 0.5) * 2.0  # -1..+1
            pos = (
                center
                + fwd * (v * length)
                + r_ax * (su * w * 0.5)
                + u_ax * (math.sin(v * math.pi) * arch - (su * su) * cup)
            )
            row.append((bm.verts.new(pos), u, v))
        grid.append(row)

    # Volumetric crown shading in vertex color: inner shaded olive vs sunlit warm outer tips
    rel = center - canopy_center
    radial_t = min(1.0, rel.length / max(crown_rad, 0.5))
    top_t = max(0.0, min(1.0, (rel.z / max(crown_rad, 0.5)) * 0.5 + 0.5))
    shade = 0.56 + 0.30 * radial_t + 0.22 * top_t
    warm_shift = rng.uniform(-0.08, 0.10)
    v_col = (
        max(0.35, min(1.12, shade * (1.0 + warm_shift))),
        max(0.38, min(1.10, shade * (1.0 + warm_shift * 0.4))),
        max(0.30, min(1.00, shade * (0.94 - warm_shift * 0.4))),
        1.0,
    )

    for iv in range(2):
        for iu in range(2):
            v00, u00, w00 = grid[iv][iu]
            v10, u10, w10 = grid[iv][iu + 1]
            v11, u11, w11 = grid[iv + 1][iu + 1]
            v01, u01, w01 = grid[iv + 1][iu]
            f = bm.faces.new((v00, v10, v11, v01))
            f.material_index = mat_idx
            uvs = [(u00, w00), (u10, w10), (u11, w11), (u01, w01)]
            for lp, uv in zip(f.loops, uvs):
                lp[uv_layer].uv = uv
                lp[col_layer] = v_col


def build_wild_tree(name: str, height: float, crown_rad: float, seed: int,
                    mat_bark, mat_leaf, col) -> None:
    """Multi-generation botanical tree with gnarled trunk, spreading limbs, airy gaps, and 3D cupped leaf sprigs."""
    rng = random.Random(seed)
    bm = bmesh.new()

    # 1. Main trunk with root flare (-0.4m buried -> ~42% height fork)
    trunk_h = height * 0.46
    trunk_pts = []
    trunk_r = []
    lean_x = rng.uniform(-0.35, 0.35)
    lean_y = rng.uniform(-0.35, 0.35)
    for i in range(7):
        t = i / 6.0
        z = -0.40 + (trunk_h + 0.40) * t
        wx = lean_x * t + 0.18 * math.sin(t * 3.4 + seed)
        wy = lean_y * t + 0.16 * math.cos(t * 2.9 + seed)
        trunk_pts.append(Vector((wx, wy, z)))
        r_base = height * 0.044
        r = r_base * (1.42 if i == 0 else (1.0 - 0.52 * t))
        trunk_r.append(max(0.08, r))
    sweep_branch_tube(bm, trunk_pts, trunk_r, sides=8, mat_idx=0, root_flare=True)

    # 2. Primary boughs branching radially with open vertical sky gaps
    crown_center = Vector((lean_x, lean_y, height * 0.72))
    twig_tips = []
    n_primary = 5 if height > 6.5 else 4

    for b in range(n_primary):
        ang = (b / n_primary) * 2.0 * math.pi + rng.uniform(-0.32, 0.32)
        start_idx = 4 if b % 2 == 0 else 5
        p0 = trunk_pts[start_idx].copy()
        r0 = trunk_r[start_idx] * 0.68
        b_len = crown_rad * rng.uniform(0.88, 1.25)
        pitch = rng.uniform(0.38, 0.82)
        b_dir = Vector((math.cos(ang) * math.cos(pitch), math.sin(ang) * math.cos(pitch), math.sin(pitch))).normalized()

        b_pts = [p0]
        b_rad = [r0]
        cur = p0.copy()
        for s in range(1, 6):
            t = s / 5.0
            # Arch outward then gently upward
            step_dir = (b_dir + Vector((0, 0, 0.25 * (1.0 - t) + rng.uniform(-0.15, 0.15)))).normalized()
            cur = cur + step_dir * (b_len / 5.0)
            b_pts.append(cur.copy())
            b_rad.append(max(0.032, r0 * (1.0 - 0.72 * t)))
        sweep_branch_tube(bm, b_pts, b_rad, sides=6, mat_idx=0, uv_v_start=1.2)
        twig_tips.append((b_pts[-1], b_dir))

        # Secondary forked limbs off each primary bough
        for sec in range(3):
            s_idx = 2 + sec
            sp0 = b_pts[min(s_idx, len(b_pts) - 1)].copy()
            s_ang = ang + rng.uniform(-0.85, 0.85)
            s_pitch = rng.uniform(0.18, 0.78)
            s_dir = Vector((math.cos(s_ang) * math.cos(s_pitch), math.sin(s_ang) * math.cos(s_pitch), math.sin(s_pitch))).normalized()
            s_len = b_len * rng.uniform(0.42, 0.68)
            s_pts = [sp0, sp0 + s_dir * (s_len * 0.5) + Vector((0, 0, 0.18)), sp0 + s_dir * s_len + Vector((0, 0, 0.12))]
            s_rad = [b_rad[min(s_idx, len(b_rad) - 1)] * 0.65, 0.04, 0.018]
            sweep_branch_tube(bm, s_pts, s_rad, sides=5, mat_idx=0, uv_v_start=2.4)
            twig_tips.append((s_pts[1], s_dir))
            twig_tips.append((s_pts[2], s_dir))

    # Spreading upper crown leader branches (3 natural forked upper boughs instead of a single straight stick!)
    top_p0 = trunk_pts[-1].copy()
    for top_k in range(3):
        t_ang = (top_k / 3.0) * 2.0 * math.pi + rng.uniform(-0.4, 0.4)
        l_pts = [top_p0]
        l_rad = [trunk_r[-1] * 0.56]
        cur = top_p0.copy()
        spread = crown_rad * rng.uniform(0.32, 0.52)
        for s in range(1, 5):
            t = s / 4.0
            cur = cur + Vector((
                math.cos(t_ang) * spread * 0.25 + rng.uniform(-0.22, 0.22),
                math.sin(t_ang) * spread * 0.25 + rng.uniform(-0.22, 0.22),
                (height - trunk_h) * rng.uniform(0.20, 0.27),
            ))
            l_pts.append(cur.copy())
            l_rad.append(max(0.020, trunk_r[-1] * 0.56 * (1.0 - 0.76 * t)))
        sweep_branch_tube(bm, l_pts, l_rad, sides=5, mat_idx=0, uv_v_start=1.5)
        twig_tips.append((l_pts[2], Vector((math.cos(t_ang), math.sin(t_ang), 0.7)).normalized()))
        twig_tips.append((l_pts[3], Vector((math.cos(t_ang), math.sin(t_ang), 0.8)).normalized()))
        twig_tips.append((l_pts[4], Vector((math.cos(t_ang) * 0.6, math.sin(t_ang) * 0.6, 0.9)).normalized()))

    # 3. Populate twig tips with lush yet airy 3D cupped botanical leaf sprigs (zero balloons!)
    sprigs_per_tip = 9 if height > 6.0 else 7
    for tip_pos, tip_dir in twig_tips:
        for _ in range(sprigs_per_tip):
            jitter = Vector((rng.uniform(-0.78, 0.78), rng.uniform(-0.78, 0.78), rng.uniform(-0.48, 0.55)))
            pos = tip_pos + jitter
            out_dir = (pos - crown_center + Vector((0, 0, 0.45))).normalized()
            sprig_dir = (out_dir * 0.58 + Vector((rng.uniform(-0.68, 0.68), rng.uniform(-0.68, 0.68), rng.uniform(-0.30, 0.60)))).normalized()
            sprig_sz = rng.uniform(0.76, 1.24) * (0.80 if height < 6.0 else 1.0)
            add_cupped_leaf_sprig(bm, pos, sprig_dir, sprig_sz, rng, mat_idx=1,
                                  canopy_center=crown_center, crown_rad=crown_rad)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat_bark)
    mesh.materials.append(mat_leaf)
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))

    # Blend leaf vertex normals toward outward canopy-cloud direction for soft realistic lighting
    nrm_data = []
    for poly in mesh.polygons:
        is_leaf = poly.material_index == 1
        for li in poly.loop_indices:
            v = mesh.vertices[mesh.loops[li].vertex_index]
            if is_leaf:
                out_n = (v.co - crown_center)
                if out_n.length > 1e-4:
                    out_n.normalize()
                else:
                    out_n = Vector((0, 0, 1))
                blended = (v.normal * 0.48 + out_n * 0.52).normalized()
                nrm_data.append(tuple(blended))
            else:
                nrm_data.append(tuple(v.normal))
    mesh.normals_split_custom_set(nrm_data)

    ob = bpy.data.objects.new(name, mesh)
    col.objects.link(ob)


def build_fern_rosette(name: str, seed: int, mat_fern, col) -> None:
    """3D arched radiating woodland fern rosette with curved multi-segment fronds."""
    rng = random.Random(seed)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.verify()
    col_layer = bm.loops.layers.color.new("Col")

    n_fronds = 11
    for i in range(n_fronds):
        ang = (i / n_fronds) * 2.0 * math.pi + rng.uniform(-0.22, 0.22)
        f_len = rng.uniform(0.68, 1.08)
        f_w = f_len * rng.uniform(0.32, 0.42)
        arch_h = f_len * rng.uniform(0.28, 0.48)
        ca, sa = math.cos(ang), math.sin(ang)
        fwd = Vector((ca, sa, 0.0))
        right = Vector((-sa, ca, 0.0))

        # 5 segments along frond length -> realistic natural parabolic droop!
        segs = 5
        rows = []
        for s in range(segs + 1):
            t = s / segs
            r_dist = t * f_len
            z = math.sin(t * math.pi * 0.82) * arch_h - (t ** 2.2) * arch_h * 0.35 + 0.04
            w_local = f_w * 0.5
            mid_v = bm.verts.new(fwd * r_dist + Vector((0, 0, z)))
            left_v = bm.verts.new(fwd * r_dist - right * w_local + Vector((0, 0, z - 0.03 * t)))
            right_v = bm.verts.new(fwd * r_dist + right * w_local + Vector((0, 0, z - 0.03 * t)))
            rows.append((left_v, mid_v, right_v, t))

        tone = rng.uniform(0.80, 1.05)
        for s in range(segs):
            l0, m0, r0, t0 = rows[s]
            l1, m1, r1, t1 = rows[s + 1]
            # UV V goes 0 (bottom) -> 1 (tip)
            c0 = 0.65 + 0.35 * t0
            c1 = 0.65 + 0.35 * t1
            for quad, uvs, cs in [
                ((l0, m0, m1, l1), [(0.0, t0), (0.5, t0), (0.5, t1), (0.0, t1)], [c0, c0, c1, c1]),
                ((m0, r0, r1, m1), [(0.5, t0), (1.0, t0), (1.0, t1), (0.5, t1)], [c0, c0, c1, c1]),
            ]:
                f = bm.faces.new(quad)
                f.material_index = 0
                for lp, uv, cc in zip(f.loops, uvs, cs):
                    lp[uv_layer].uv = uv
                    lp[col_layer] = (cc * tone, cc * tone, cc * tone * 0.92, 1.0)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat_fern)
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    ob = bpy.data.objects.new(name, mesh)
    col.objects.link(ob)


def build_hanging_vines(mat_bark, mat_vine, col) -> None:
    """World-anchored thick/thin cascading vines hanging naturally from ruins & snapped overpass."""
    rng = random.Random(6201)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.verify()
    col_layer = bm.loops.layers.color.new("Col")

    # Anchor specs: (start_xyz, outward_normal_xy, drop_length, width)
    anchors = [
        # West Office street facade (+X face at x=-10.0, y=-13..+3)
        (Vector((-9.82, -12.6, 15.6)), Vector((1, 0, 0)), 7.2, 1.35),
        (Vector((-9.82, -10.4, 19.2)), Vector((1, 0, 0)), 8.8, 1.55),
        (Vector((-9.82, -6.8, 11.8)), Vector((1, 0, 0)), 6.4, 1.40),
        (Vector((-9.82, -3.2, 15.6)), Vector((1, 0, 0)), 9.2, 1.65),
        (Vector((-9.82, 0.8, 11.8)), Vector((1, 0, 0)), 5.8, 1.30),
        (Vector((-9.82, 3.2, 19.0)), Vector((1, 0, 0)), 7.8, 1.45),
        # West Office front-facing ledges (-Y face at y=-14.8)
        (Vector((-12.4, -14.95, 11.8)), Vector((0, -1, 0)), 5.6, 1.35),
        (Vector((-16.2, -14.95, 15.6)), Vector((0, -1, 0)), 7.4, 1.50),
        # East Collapsed Building broken slabs & ledges (-X face at x=10.0 and cutaway)
        (Vector((9.85, -1.2, 11.6)), Vector((-1, 0, 0)), 6.6, 1.50),
        (Vector((9.85, -4.4, 8.2)), Vector((-1, 0, 0)), 4.8, 1.35),
        (Vector((11.6, -7.2, 11.6)), Vector((-0.7, -0.7, 0)), 6.2, 1.45),
        (Vector((13.4, -10.5, 8.2)), Vector((-0.7, -0.7, 0)), 4.6, 1.30),
        (Vector((9.85, 1.4, 15.2)), Vector((-1, 0, 0)), 8.4, 1.55),
        # Snapped Highway Overpass deck edges (y=9.5 and y=18.9, z=7.5, plus broken center ends!)
        (Vector((-13.5, 9.40, 7.55)), Vector((0, -1, 0)), 4.8, 1.55),
        (Vector((-8.2, 9.40, 7.55)), Vector((0, -1, 0)), 5.4, 1.40),
        (Vector((-4.6, 9.40, 7.55)), Vector((0, -1, 0)), 4.6, 1.35),
        (Vector((-3.4, 12.2, 7.40)), Vector((1, -0.2, 0)), 5.2, 1.45),
        (Vector((-3.4, 15.6, 7.40)), Vector((1, 0.1, 0)), 4.4, 1.30),
        (Vector((4.2, 11.8, 7.40)), Vector((-1, -0.2, 0)), 4.9, 1.45),
        (Vector((5.8, 9.40, 7.55)), Vector((0, -1, 0)), 5.1, 1.50),
        (Vector((11.2, 9.40, 7.55)), Vector((0, -1, 0)), 4.7, 1.45),
        (Vector((15.8, 9.40, 7.55)), Vector((0, -1, 0)), 5.5, 1.50),
        # Background towers cascading ivy drapes
        (Vector((-10.3, 27.5, 18.0)), Vector((1, -0.3, 0)), 9.5, 2.2),
        (Vector((-13.2, 24.4, 21.5)), Vector((0, -1, 0)), 10.5, 2.4),
        (Vector((8.7, 33.0, 22.0)), Vector((-1, -0.3, 0)), 11.0, 2.4),
        (Vector((12.4, 30.4, 18.5)), Vector((0, -1, 0)), 9.2, 2.2),
    ]

    for anchor, out_n, drop_len, width in anchors:
        nrm = out_n.normalized()
        tang = Vector((-nrm.y, nrm.x, 0.0)).normalized()

        # 1. Thick curved woody vine stem hanging down
        segs = 9
        stem_pts = []
        stem_r = []
        phase = rng.uniform(0.0, 6.28)
        for s in range(segs + 1):
            t = s / segs
            # Curves slightly outward from wall as it drapes down
            out_off = 0.08 + 0.34 * math.sin(t * math.pi * 0.72) + 0.10 * math.sin(t * 5.0 + phase)
            side_off = 0.22 * math.sin(t * 4.2 + phase)
            p = anchor + nrm * out_off + tang * side_off - Vector((0, 0, t * drop_len))
            stem_pts.append(p)
            stem_r.append(max(0.014, 0.042 * (1.0 - 0.65 * t)))
        sweep_branch_tube(bm, stem_pts, stem_r, sides=5, mat_idx=0)

        # 2. Curved ruffled foliage curtain ribbon (2 cross-angled ribbons so it reads volumetric from ALL angles!)
        for ribbon_k in range(2):
            yaw_off = -0.38 if ribbon_k == 0 else 0.42
            cy, sy = math.cos(yaw_off), math.sin(yaw_off)
            rib_t = (tang * cy + nrm * sy).normalized()
            rib_n = (nrm * cy - tang * sy).normalized()
            rows = []
            w_cur = width * (0.95 if ribbon_k == 0 else 0.78)
            for s in range(segs + 1):
                t = s / segs
                center_p = stem_pts[s] + rib_n * (0.06 if ribbon_k == 0 else -0.04)
                # Taper width organically near bottom tips
                hw = w_cur * 0.5 * (1.0 - 0.35 * (t ** 1.6))
                # Vertex color R,G=shading, B=sway weight (0 at top root, 1 at bottom tip -> wind sway!)
                ruffle = 0.14 * math.sin(t * 6.5 + ribbon_k * 2.1 + phase)
                vl = bm.verts.new(center_p - rib_t * hw + rib_n * ruffle)
                vm = bm.verts.new(center_p + rib_n * (0.12 - ruffle * 0.5))
                vr = bm.verts.new(center_p + rib_t * hw + rib_n * ruffle)
                rows.append((vl, vm, vr, t))
            for s in range(segs):
                l0, m0, r0, t0 = rows[s]
                l1, m1, r1, t1 = rows[s + 1]
                # Metric repeating V UV so ivy leaves keep true natural aspect ratio regardless of vine length!
                v_repeat = drop_len * 0.72
                v0, v1 = (1.0 - t0) * v_repeat, (1.0 - t1) * v_repeat
                for quad, uvs, ts in [
                    ((l0, m0, m1, l1), [(0.0, v0), (0.5, v0), (0.5, v1), (0.0, v1)], [t0, t0, t1, t1]),
                    ((m0, r0, r1, m1), [(0.5, v0), (1.0, v0), (1.0, v1), (0.5, v1)], [t0, t0, t1, t1]),
                ]:
                    f = bm.faces.new(quad)
                    f.material_index = 1
                    for lp, uv, sway_t in zip(f.loops, uvs, ts):
                        lp[uv_layer].uv = uv
                        # Encode sway weight (0 at top root -> 1 at hanging tip) smoothly into blue tint bias
                        sh = 0.78 + 0.22 * (1.0 - sway_t * 0.45)
                        lp[col_layer] = (sh, sh * 1.03, sh * 0.90, 1.0)

    mesh = bpy.data.meshes.new("Vines_Placed")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat_bark)
    mesh.materials.append(mat_vine)
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    ob = bpy.data.objects.new("Vines_Placed", mesh)
    col.objects.link(ob)


def build_lofted_tube(bm: bmesh.types.BMesh, stations: list[tuple[Vector, float, float]],
                      sides: int = 12, mat_idx: int = 0, axis_hint: Vector = Vector((0, 0, 1))):
    """Loft an organic closed elliptical skin along stations: [(center, radius_x, radius_z), ...]."""
    rings = []
    for i, (c, rx, rz) in enumerate(stations):
        tang = (stations[min(i + 1, len(stations) - 1)][0] - stations[max(i - 1, 0)][0])
        tang = tang.normalized() if tang.length > 1e-5 else Vector((0, 1, 0))
        right = tang.cross(axis_hint)
        if right.length < 1e-4:
            right = tang.cross(Vector((1, 0, 0)))
        right.normalize()
        up = right.cross(tang).normalized()
        ring = []
        for s in range(sides):
            th = (s / sides) * 2.0 * math.pi
            p = c + right * (math.cos(th) * rx) + up * (math.sin(th) * rz)
            ring.append(bm.verts.new(p))
        rings.append(ring)

    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(sides):
            sn = (s + 1) % sides
            f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
            f.material_index = mat_idx

    # Smooth closed nose/tail caps
    p_start = stations[0][0] - (stations[1][0] - stations[0][0]).normalized() * (min(stations[0][1], stations[0][2]) * 0.45)
    v_start = bm.verts.new(p_start)
    for s in range(sides):
        sn = (s + 1) % sides
        f = bm.faces.new((v_start, rings[0][sn], rings[0][s]))
        f.material_index = mat_idx

    p_end = stations[-1][0] + (stations[-1][0] - stations[-2][0]).normalized() * (min(stations[-1][1], stations[-1][2]) * 0.45)
    v_end = bm.verts.new(p_end)
    for s in range(sides):
        sn = (s + 1) % sides
        f = bm.faces.new((v_end, rings[-1][s], rings[-1][sn]))
        f.material_index = mat_idx


def build_wildlife_birds(mat_bird, col) -> None:
    """Sculpt realistic aerodynamic gliding bird and perched bird silhouettes (zero blocky primitives!)."""
    # 1. Gliding bird facing -Y (so Three.js forward is +Z), wings along +/- X (wingspan ~0.82m)
    bm = bmesh.new()
    # Streamlined body + neck + head + tapered beak along Y
    body_stations = [
        (Vector((0, -0.24, 0.025)), 0.006, 0.005),  # beak tip
        (Vector((0, -0.20, 0.028)), 0.016, 0.014),  # beak base
        (Vector((0, -0.16, 0.032)), 0.028, 0.026),  # head
        (Vector((0, -0.11, 0.020)), 0.024, 0.024),  # neck
        (Vector((0, -0.04, 0.006)), 0.048, 0.044),  # chest
        (Vector((0, 0.04, 0.002)), 0.046, 0.040),   # mid torso
        (Vector((0, 0.12, 0.004)), 0.028, 0.022),   # rump
        (Vector((0, 0.17, 0.006)), 0.016, 0.008),   # tail root
    ]
    build_lofted_tube(bm, body_stations, sides=10, mat_idx=0)

    # Fanned tail feathers
    tail_rows = []
    for i, (ty, hw, z) in enumerate([(0.16, 0.022, 0.006), (0.23, 0.056, 0.004), (0.28, 0.072, -0.002)]):
        v_l = bm.verts.new((-hw, ty, z))
        v_m = bm.verts.new((0.0, ty + 0.012 * i, z + 0.004))
        v_r = bm.verts.new((hw, ty, z))
        tail_rows.append((v_l, v_m, v_r))
    for i in range(2):
        for quad in [
            (tail_rows[i][0], tail_rows[i][1], tail_rows[i + 1][1], tail_rows[i + 1][0]),
            (tail_rows[i][1], tail_rows[i][2], tail_rows[i + 1][2], tail_rows[i + 1][1]),
        ]:
            bm.faces.new(quad).material_index = 0

    # Cambered swept soaring wings (symmetric left & right)
    # Stations along span x: (x, lead_y, trail_y, camber_z, thick)
    wing_profile = [
        (0.035, -0.065, 0.075, 0.018, 0.014),
        (0.120, -0.082, 0.078, 0.036, 0.011),
        (0.220, -0.076, 0.062, 0.044, 0.008),
        (0.320, -0.048, 0.050, 0.036, 0.005),
        (0.415, -0.005, 0.045, 0.048, 0.002),  # gently upturned primary wingtip!
    ]
    for side in (-1.0, 1.0):
        wing_rings = []
        for x, ly, ty, cz, thk in wing_profile:
            sx = side * x
            my = 0.5 * (ly + ty)
            # 4-point airfoil cross-section: lead, top camber, trail, bottom
            p_lead = bm.verts.new((sx, ly, cz - thk * 0.2))
            p_top = bm.verts.new((sx, my - 0.01, cz + thk))
            p_trail = bm.verts.new((sx, ty, cz - thk * 0.3))
            p_bot = bm.verts.new((sx, my, cz - thk * 0.5))
            ring = [p_lead, p_top, p_trail, p_bot] if side > 0 else [p_lead, p_bot, p_trail, p_top]
            wing_rings.append(ring)
        for i in range(len(wing_rings) - 1):
            r0, r1 = wing_rings[i], wing_rings[i + 1]
            for k in range(4):
                kn = (k + 1) % 4
                bm.faces.new((r0[k], r0[kn], r1[kn], r1[k])).material_index = 0
        bm.faces.new(wing_rings[-1]).material_index = 0

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    uv_f = bm.loops.layers.uv.verify()
    for f in bm.faces:
        for lp in f.loops:
            lp[uv_f].uv = (lp.vert.co.x + 0.5, lp.vert.co.y + 0.5)
    mesh = bpy.data.meshes.new("Wildlife_Bird_Fly")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat_bird)
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    ob_fly = bpy.data.objects.new("Wildlife_Bird_Fly", mesh)
    col.objects.link(ob_fly)

    # 2. Perched bird with folded wings (resting origin at feet z=0)
    bm_p = bmesh.new()
    perch_body = [
        (Vector((0, -0.15, 0.165)), 0.005, 0.005),  # beak
        (Vector((0, -0.11, 0.175)), 0.025, 0.024),  # head
        (Vector((0, -0.07, 0.145)), 0.026, 0.026),  # neck
        (Vector((0, -0.02, 0.105)), 0.048, 0.046),  # plump breast
        (Vector((0, 0.05, 0.088)), 0.044, 0.040),   # folded back/wings
        (Vector((0, 0.12, 0.068)), 0.026, 0.022),   # rump
        (Vector((0, 0.21, 0.032)), 0.018, 0.008),   # downward tail
    ]
    build_lofted_tube(bm_p, perch_body, sides=10, mat_idx=0)
    # Slender legs
    for sx in (-0.018, 0.018):
        build_lofted_tube(bm_p, [
            (Vector((sx, 0.01, 0.07)), 0.006, 0.006),
            (Vector((sx, -0.01, 0.005)), 0.005, 0.005),
        ], sides=6, mat_idx=0, axis_hint=Vector((1, 0, 0)))
    bmesh.ops.recalc_face_normals(bm_p, faces=bm_p.faces)
    uv_p = bm_p.loops.layers.uv.verify()
    for f in bm_p.faces:
        for lp in f.loops:
            lp[uv_p].uv = (lp.vert.co.y + 0.5, lp.vert.co.z + 0.5)
    mesh_p = bpy.data.meshes.new("Wildlife_Bird_Perch")
    bm_p.to_mesh(mesh_p)
    bm_p.free()
    mesh_p.materials.append(mat_bird)
    mesh_p.polygons.foreach_set("use_smooth", [True] * len(mesh_p.polygons))
    ob_p = bpy.data.objects.new("Wildlife_Bird_Perch", mesh_p)
    col.objects.link(ob_p)


def build_wild_deer(mat_coat, mat_antler, col) -> None:
    """Graceful Subdivision-Surface anatomically proportioned wild deer (facing -Y, feet at z=0).

    Split cleanly into Deer_Body and pivoted Deer_NeckHead so Three.js can gently animate grazing/looking.
    """
    # --- Part A: Body + Legs + Tail ---
    bm_body = bmesh.new()
    # Sculpted deer torso with anatomical withers ridge, deep brisket chest, tucked slender waist & rounded haunch
    torso = [
        (Vector((0, -0.58, 0.94)), 0.12, 0.16),  # brisket/front chest
        (Vector((0, -0.38, 0.99)), 0.16, 0.24),  # deep chest & high shoulder withers
        (Vector((0, -0.14, 0.97)), 0.17, 0.21),  # ribcage tapering toward back
        (Vector((0, 0.16, 1.01)), 0.145, 0.165), # slender tucked-up flank/waist!
        (Vector((0, 0.42, 1.04)), 0.17, 0.20),   # higher muscular croup/haunches
        (Vector((0, 0.58, 0.98)), 0.10, 0.12),   # sloped rump
    ]
    build_lofted_tube(bm_body, torso, sides=12, mat_idx=0)

    # Small tapered tail
    tail = [
        (Vector((0, 0.57, 0.96)), 0.036, 0.032),
        (Vector((0, 0.65, 0.86)), 0.032, 0.022),
        (Vector((0, 0.67, 0.76)), 0.014, 0.010),
    ]
    build_lofted_tube(bm_body, tail, sides=8, mat_idx=0, axis_hint=Vector((1, 0, 0)))

    # Slender anatomical forelegs & hindlegs seated cleanly inside torso contour (no stuck-on seams!)
    for sx in (-0.105, 0.105):
        step_y = -0.04 if sx > 0 else 0.03
        fore = [
            (Vector((sx * 0.95, -0.38, 0.92)), 0.072, 0.088),  # shoulder seated inside chest
            (Vector((sx * 1.02, -0.41 + step_y * 0.3, 0.68)), 0.042, 0.048),  # elbow
            (Vector((sx * 0.98, -0.43 + step_y * 0.6, 0.42)), 0.027, 0.029),  # knee
            (Vector((sx * 0.96, -0.42 + step_y, 0.12)), 0.020, 0.022),  # fetlock
            (Vector((sx * 0.96, -0.44 + step_y, 0.01)), 0.025, 0.027),  # hoof
        ]
        build_lofted_tube(bm_body, fore, sides=8, mat_idx=0, axis_hint=Vector((1, 0, 0)))

        h_step = 0.04 if sx > 0 else -0.05
        hind = [
            (Vector((sx * 0.98, 0.40, 0.95)), 0.088, 0.105),   # thigh seated inside haunch
            (Vector((sx * 1.02, 0.35, 0.67)), 0.052, 0.062),   # stifle
            (Vector((sx * 0.98, 0.50 + h_step * 0.5, 0.44)), 0.030, 0.034),  # hock
            (Vector((sx * 0.96, 0.45 + h_step, 0.12)), 0.020, 0.022),  # fetlock
            (Vector((sx * 0.96, 0.43 + h_step, 0.01)), 0.025, 0.027),  # hoof
        ]
        build_lofted_tube(bm_body, hind, sides=8, mat_idx=0, axis_hint=Vector((1, 0, 0)))

    bmesh.ops.recalc_face_normals(bm_body, faces=bm_body.faces)
    uv_b = bm_body.loops.layers.uv.verify()
    for f in bm_body.faces:
        for lp in f.loops:
            # Cylindrical side projection so deer coat belly gradient maps along Z!
            co = lp.vert.co
            lp[uv_b].uv = ((co.y + 0.8) * 0.6, max(0.0, min(1.0, 1.0 - (co.z - 0.65) / 0.55)))

    mesh_b = bpy.data.meshes.new("Wildlife_Deer_Body")
    bm_body.to_mesh(mesh_b)
    bm_body.free()
    mesh_b.materials.append(mat_coat)
    mesh_b.polygons.foreach_set("use_smooth", [True] * len(mesh_b.polygons))
    ob_body = bpy.data.objects.new("Wildlife_Deer_Body", mesh_b)
    col.objects.link(ob_body)

    # Apply Subdivision Surface level 1 for buttery-smooth organic anatomy!
    mod = ob_body.modifiers.new("Subsurf", "SUBSURF")
    mod.levels = 1
    mod.render_levels = 1

    # --- Part B: Pivoted Neck + Head + Ears + Forked Antlers (origin at chest-neck base) ---
    pivot = Vector((0.0, -0.45, 1.01))
    bm_head = bmesh.new()
    neck_head = [
        (Vector((0, 0.08, -0.07)), 0.128, 0.165),   # wide neck base embedded cleanly into shoulders
        (Vector((0, -0.08, 0.13)), 0.088, 0.105),   # lower neck
        (Vector((0, -0.22, 0.33)), 0.068, 0.078),   # slender upper neck
        (Vector((0, -0.29, 0.45)), 0.072, 0.076),   # cranium
        (Vector((0, -0.42, 0.42)), 0.048, 0.052),   # tapered snout bridge
        (Vector((0, -0.54, 0.38)), 0.028, 0.030),   # delicate muzzle
    ]
    build_lofted_tube(bm_head, neck_head, sides=10, mat_idx=0)

    # Alert leaf-shaped deer ears
    for sx in (-1.0, 1.0):
        ear = [
            (Vector((sx * 0.055, -0.25, 0.51)), 0.018, 0.024),
            (Vector((sx * 0.125, -0.22, 0.59)), 0.026, 0.036),
            (Vector((sx * 0.175, -0.20, 0.65)), 0.008, 0.012),
        ]
        build_lofted_tube(bm_head, ear, sides=8, mat_idx=0)

    # Graceful forked antlers (4-point natural stag rack)
    for sx in (-1.0, 1.0):
        main_beam = [
            Vector((sx * 0.042, -0.27, 0.52)),
            Vector((sx * 0.105, -0.24, 0.64)),
            Vector((sx * 0.190, -0.27, 0.77)),
            Vector((sx * 0.235, -0.35, 0.88)),
            Vector((sx * 0.210, -0.42, 0.97)),
        ]
        sweep_branch_tube(bm_head, main_beam, [0.015, 0.013, 0.011, 0.008, 0.003], sides=6, mat_idx=1)
        # Brow tine & royal tine
        tine1 = [main_beam[1], main_beam[1] + Vector((sx * 0.03, -0.09, 0.11)), main_beam[1] + Vector((sx * 0.04, -0.14, 0.19))]
        tine2 = [main_beam[2], main_beam[2] + Vector((sx * 0.05, -0.04, 0.12)), main_beam[2] + Vector((sx * 0.06, -0.06, 0.21))]
        sweep_branch_tube(bm_head, tine1, [0.009, 0.006, 0.002], sides=5, mat_idx=1)
        sweep_branch_tube(bm_head, tine2, [0.009, 0.006, 0.002], sides=5, mat_idx=1)

    bmesh.ops.recalc_face_normals(bm_head, faces=bm_head.faces)
    uv_h = bm_head.loops.layers.uv.verify()
    for f in bm_head.faces:
        for lp in f.loops:
            co = lp.vert.co
            lp[uv_h].uv = ((co.y + 0.6) * 0.8, max(0.0, min(1.0, 0.45 - co.z * 0.5)))

    mesh_h = bpy.data.meshes.new("Wildlife_Deer_NeckHead")
    bm_head.to_mesh(mesh_h)
    bm_head.free()
    mesh_h.materials.append(mat_coat)
    mesh_h.materials.append(mat_antler)
    mesh_h.polygons.foreach_set("use_smooth", [True] * len(mesh_h.polygons))
    ob_head = bpy.data.objects.new("Wildlife_Deer_NeckHead", mesh_h)
    ob_head.location = pivot
    ob_head.parent = ob_body
    col.objects.link(ob_head)

    mod_h = ob_head.modifiers.new("Subsurf", "SUBSURF")
    mod_h.levels = 1
    mod_h.render_levels = 1


def main() -> None:
    clear_scene()
    col_export = get_or_create_collection("Export")
    col_trees = get_or_create_collection("Trees", col_export)
    col_vines = get_or_create_collection("Vines", col_export)
    col_wild = get_or_create_collection("Wildlife", col_export)

    mat_bark = build_pbr_material("M_Tree_Bark", "Tree_Bark", uv_scale=1.0, normal_strength=1.15)
    mat_leaf = build_foliage_alpha_material("M_Leaf_Canopy", "T_Leaf_Sprig_RGBA.png", roughness=0.58)
    mat_fern = build_foliage_alpha_material("M_Fern_Frond", "T_Fern_Frond_RGBA.png", roughness=0.62)
    mat_vine = build_foliage_alpha_material("M_Vine_Curtain", "T_Vine_Curtain_RGBA.png", roughness=0.60)
    mat_bird = build_plumage_material("M_Bird_Plumage", (0.13, 0.14, 0.15), rough=0.72)
    mat_deer = build_pbr_material("M_Deer_Coat", "Deer_Coat", uv_scale=1.0, normal_strength=0.65)
    mat_antler = build_plumage_material("M_Deer_Antler", (0.46, 0.40, 0.31), rough=0.65)

    # 3 Distinct wild trees (tall broadleaf, asymmetric medium canopy, rooftop/crack sapling)
    build_wild_tree("Tree_Wild_A", height=10.6, crown_rad=4.4, seed=7101, mat_bark=mat_bark, mat_leaf=mat_leaf, col=col_trees)
    build_wild_tree("Tree_Wild_B", height=8.8, crown_rad=3.8, seed=7202, mat_bark=mat_bark, mat_leaf=mat_leaf, col=col_trees)
    build_wild_tree("Tree_Sapling_C", height=5.2, crown_rad=2.2, seed=7303, mat_bark=mat_bark, mat_leaf=mat_leaf, col=col_trees)

    # 2 Woodland fern rosette variants
    build_fern_rosette("Prop_Fern_A", seed=7401, mat_fern=mat_fern, col=col_trees)
    build_fern_rosette("Prop_Fern_B", seed=7402, mat_fern=mat_fern, col=col_trees)

    # World-anchored hanging vines draped over buildings & snapped overpass
    build_hanging_vines(mat_bark, mat_vine, col_vines)

    # Realistic sculpted soaring & perched birds + Subsurf wild deer
    build_wildlife_birds(mat_bird, col_wild)
    build_wild_deer(mat_deer, mat_antler, col_wild)

    bpy.ops.file.pack_all()
    OUT_BLEND.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))

    deps = bpy.context.evaluated_depsgraph_get()
    summary = {"blend": str(OUT_BLEND), "objects": {}}
    total_tris = 0
    for ob in bpy.data.objects:
        if ob.type == "MESH":
            ev = ob.evaluated_get(deps)
            me = ev.to_mesh()
            tris = sum(len(p.vertices) - 2 for p in me.polygons)
            dims = [round(d, 2) for d in ob.dimensions]
            ev.to_mesh_clear()
            total_tris += tris
            summary["objects"][ob.name] = {"tris": tris, "dims": dims}
    summary["total_tris"] = total_tris
    print("@@JSON@@" + json.dumps(summary))


if __name__ == "__main__":
    main()
