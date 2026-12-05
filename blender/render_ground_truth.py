"""Render Cycles Nishita path-traced optical ground-truth stills matching Three.js cameras.

Appends Export collections from reclaimed_architecture.blend and reclaimed_organic.blend,
places trees/vines/water with physical optical shaders, and renders exact 1280x720 PNGs
for side-by-side calibration against the real-time Three.js WebGL 2 renderer.
"""
import argparse
import json
import math
from pathlib import Path
import bpy
from mathutils import Vector

SCENE_DIR = Path(__file__).resolve().parent.parent
ARCH_BLEND = SCENE_DIR / "blender" / "reclaimed_architecture.blend"
ORG_BLEND = SCENE_DIR / "blender" / "reclaimed_organic.blend"
OUT_DIR = SCENE_DIR / "review" / "ground_truth"


def configure_cycles_gpu(scene, samples: int = 64) -> str:
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 4
    scene.cycles.transparent_max_bounces = 10

    prefs = bpy.context.preferences.addons["cycles"].preferences
    chosen = "CPU"
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            gpu_devs = [d for d in prefs.devices if d.type == backend]
            if gpu_devs:
                for d in prefs.devices:
                    d.use = (d.type == backend)
                scene.cycles.device = "GPU"
                chosen = f"{backend}:{gpu_devs[0].name}"
                break
        except Exception:
            continue
    if chosen == "CPU":
        scene.cycles.device = "CPU"
    return chosen


def append_collection_objects(blend_path: Path, col_name: str, target_col):
    with bpy.data.libraries.load(str(blend_path), link=False) as (data_from, data_to):
        if col_name in data_from.collections:
            data_to.collections = [col_name]
    objs = []
    for c in data_to.collections:
        if c is None:
            continue
        for ob in list(c.all_objects):
            if ob.name not in target_col.objects:
                target_col.objects.link(ob)
            objs.append(ob)
    return objs


def setup_nishita_world(scene, elev_deg: float = 17.0, three_azim_deg: float = -114.0):
    world = bpy.data.worlds.new("Nishita_GroundTruth")
    scene.world = world
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 0.62

    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "MULTIPLE_SCATTERING" if "MULTIPLE_SCATTERING" in [i.identifier for i in sky.bl_rna.properties["sky_type"].enum_items] else "NISHITA"
    sky.sun_disc = True
    sky.sun_size = math.radians(0.85)
    sky.sun_intensity = 1.0
    sky.sun_elevation = math.radians(elev_deg)
    # Map Three.js sun direction (tx, ty, tz) -> Blender (bx=tx, by=-tz, bz=ty).
    # Nishita sun_rotation=0 points sun at +Y in Blender; positive rotation goes CW around +Z -> atan2(bx, by)
    az = math.radians(three_azim_deg)
    el = math.radians(elev_deg)
    bx = math.cos(el) * math.cos(az)
    by = -math.cos(el) * math.sin(az)
    sky.sun_rotation = math.atan2(-bx, by)
    if hasattr(sky, "altitude"): sky.altitude = 80.0
    if hasattr(sky, "air_density"): sky.air_density = 1.25
    if hasattr(sky, "aerosol_density"): sky.aerosol_density = 1.5
    elif hasattr(sky, "dust_density"): sky.dust_density = 1.5
    if hasattr(sky, "ozone_density"): sky.ozone_density = 1.2

    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def setup_physical_puddle_material():
    ob = bpy.data.objects.get("Water_Puddle")
    if ob is None:
        return
    mat = bpy.data.materials.new("M_Water_Physical_GT")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.015, 0.020, 0.016, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.025
    bsdf.inputs["IOR"].default_value = 1.333
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.4
        bsdf.inputs["Coat Roughness"].default_value = 0.015
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    ob.data.materials.clear()
    ob.data.materials.append(mat)


def place_trees_for_gt(col):
    """Mirror key Three.js tree placements into Blender space (bx=tx, by=-tz, bz=ty)."""
    import sys
    sys.path.insert(0, str(SCENE_DIR / "blender"))
    import build_architecture as ba

    tree_a = bpy.data.objects.get("Tree_Wild_A")
    tree_b = bpy.data.objects.get("Tree_Wild_B")
    tree_c = bpy.data.objects.get("Tree_Sapling_C")
    for proto in (tree_a, tree_b, tree_c):
        if proto:
            proto.hide_render = True

    specs = [
        (tree_a, -8.3, 4.6, 0.92, 0.8, None),
        (tree_b, 11.4, 9.2, 0.96, 2.1, None),
        (tree_c, -8.8, 17.5, 0.78, 1.4, None),
        (tree_c, 9.2, 18.2, 0.72, 4.1, None),
        (tree_a, -8.4, -19.8, 1.08, 1.9, None),
        (tree_b, 7.6, -21.2, 1.05, 0.4, None),
        (tree_a, -12.6, -15.5, 0.95, 3.6, None),
        (tree_b, 13.2, -16.8, 1.02, 5.1, None),
        (tree_a, -0.6, -32.0, 1.18, 2.7, None),
        (tree_c, -13.2, 3.5, 0.62, 0.5, 19.3),
        (tree_c, 15.8, 2.5, 0.58, 2.8, 15.4),
        (tree_c, -11.5, -14.2, 0.54, 1.9, 7.45),
        (tree_c, 12.2, -13.8, 0.56, 4.2, 7.45),
    ]
    for idx, (proto, tx, tz, sc, ry, y_ov) in enumerate(specs):
        if proto is None:
            continue
        dup = proto.copy()
        dup.hide_render = False
        bx, by = tx, -tz
        bz = y_ov if y_ov is not None else (ba.ground_height(bx, by) - 0.08)
        dup.location = (bx, by, bz)
        dup.rotation_euler = (0.0, 0.0, ry)
        dup.scale = (sc, sc, sc)
        col.objects.link(dup)

    # Hide prototypes at origin (ferns, birds, deer prototypes) so nothing sits at (0,0,0) in street!
    for hide_name in ("Prop_Fern_A", "Prop_Fern_B", "Wildlife_Bird_Fly", "Wildlife_Bird_Perch",
                      "Wildlife_Deer_Body", "Wildlife_Deer_NeckHead"):
        ob = bpy.data.objects.get(hide_name)
        if ob:
            ob.hide_render = True


def create_matched_camera(name: str, t_pos: tuple, t_target: tuple, vfov_deg: float, width: int, height: int):
    cam_data = bpy.data.cameras.new(name)
    cam_data.sensor_fit = "VERTICAL"
    cam_data.sensor_height = 24.0
    cam_data.lens = 24.0 / (2.0 * math.tan(math.radians(vfov_deg) * 0.5))
    cam_data.clip_start = 0.1
    cam_data.clip_end = 400.0

    cam_ob = bpy.data.objects.new(name, cam_data)
    bpy.context.scene.collection.objects.link(cam_ob)
    b_pos = Vector((t_pos[0], -t_pos[2], t_pos[1]))
    b_tgt = Vector((t_target[0], -t_target[2], t_target[1]))
    cam_ob.location = b_pos
    direction = (b_tgt - b_pos).normalized()
    cam_ob.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    return cam_ob


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=48)
    ap.add_argument("--greybox", action="store_true", help="Render 18% neutral greybox value blockout")
    ap.add_argument("--suffix", type=str, default="gt")
    args, _ = ap.parse_known_args(bpy.app.argv if hasattr(bpy.app, "argv") else [])
    # Parse args after '--'
    import sys
    if "--" in sys.argv:
        args = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
    else:
        args = ap.parse_args([])

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    device = configure_cycles_gpu(scene, samples=args.samples)

    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = -0.35

    col_root = bpy.context.scene.collection
    append_collection_objects(ARCH_BLEND, "Export", col_root)
    append_collection_objects(ORG_BLEND, "Export", col_root)
    setup_nishita_world(scene, elev_deg=17.0, three_azim_deg=-114.0)
    setup_physical_puddle_material()
    place_trees_for_gt(col_root)

    if args.greybox:
        grey = bpy.data.materials.new("M_Greybox_18pct")
        bsdf = next(n for n in grey.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        bsdf.inputs["Base Color"].default_value = (0.18, 0.18, 0.18, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.78
        bpy.context.view_layer.material_override = grey

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shots = [
        ("street", (1.55, 1.72, 22.4), (-0.75, 3.65, -12.5), 48.0),
        ("puddle", (-1.15, 0.82, 14.4), (-0.35, 2.15, -13.5), 50.0),
    ]
    written = []
    for sname, pos, tgt, fov in shots:
        cam = create_matched_camera(f"Cam_{sname}", pos, tgt, fov, 1280, 720)
        scene.camera = cam
        out_path = OUT_DIR / f"{args.suffix}_{sname}.png"
        scene.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)
        written.append(str(out_path))

    print("@@JSON@@" + json.dumps({"ok": True, "device": device, "samples": args.samples, "files": written}))


if __name__ == "__main__":
    main()
