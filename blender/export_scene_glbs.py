"""Export clean geometry-only glTF 2.0 binaries (.glb) preserving UV0, UV1 (Lightmap), COLOR_0, and custom normals.

Textures are streamed externally as 2K KTX2 / WebP from web/dist/assets/textures/ (zero duplicate PNG bloat in GLB!).
"""
import json
import struct
from pathlib import Path
import bpy

SCENE_DIR = Path(__file__).resolve().parent.parent
ARCH_LM_BLEND = SCENE_DIR / "blender" / "reclaimed_architecture_lm.blend"
ORG_BLEND = SCENE_DIR / "blender" / "reclaimed_organic.blend"
WEB_ASSETS = SCENE_DIR / "web" / "assets"


def inspect_glb_attributes(glb_path: Path) -> dict:
    raw = glb_path.read_bytes()
    json_len = struct.unpack_from("<I", raw, 12)[0]
    gltf = json.loads(raw[20:20 + json_len].decode("utf-8"))
    uv1_meshes = []
    vcol_counts = {}
    for m in gltf.get("meshes", []):
        name = m.get("name", "?")
        has_uv1 = False
        max_col = 0
        for p in m.get("primitives", []):
            attrs = p.get("attributes", {})
            if "TEXCOORD_1" in attrs:
                has_uv1 = True
            cols = [k for k in attrs if k.startswith("COLOR_")]
            max_col = max(max_col, len(cols))
        if has_uv1:
            uv1_meshes.append(name)
        if max_col > 1:
            vcol_counts[name] = max_col
    return {
        "file": glb_path.name,
        "size_kb": round(glb_path.stat().st_size / 1024, 1),
        "meshes": len(gltf.get("meshes", [])),
        "materials": [m.get("name") for m in gltf.get("materials", [])],
        "images_embedded": len(gltf.get("images", [])),
        "uv1_lightmap_meshes": sorted(uv1_meshes),
        "duplicate_vcol_meshes": vcol_counts,
    }


def export_blend_collection(blend_path: Path, out_glb: Path) -> dict:
    bpy.ops.wm.open_mainfile(filepath=str(blend_path))

    # Select only Export collection objects cleanly
    bpy.ops.object.select_all(action="DESELECT")
    col_exp = bpy.data.collections.get("Export")
    if col_exp is not None:
        for ob in col_exp.all_objects:
            ob.select_set(True)
    else:
        for ob in bpy.context.scene.objects:
            ob.select_set(True)

    # Strip embedded images from materials only on export via export_image_format='NONE'
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_glb),
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_yup=True,
        export_texcoords=True,
        export_normals=True,
        export_tangents=False,
        export_attributes=False,
        export_vertex_color="ACTIVE",
        export_all_vertex_colors=False,
        export_materials="EXPORT",
        export_image_format="NONE",
        export_cameras=False,
        export_lights=False,
        export_animations=False,
    )
    return inspect_glb_attributes(out_glb)


def main() -> None:
    arch_info = export_blend_collection(ARCH_LM_BLEND, WEB_ASSETS / "architecture.glb")
    org_info = export_blend_collection(ORG_BLEND, WEB_ASSETS / "organic.glb")
    print("@@JSON@@" + json.dumps({"architecture": arch_info, "organic": org_info}, indent=2))


if __name__ == "__main__":
    main()
