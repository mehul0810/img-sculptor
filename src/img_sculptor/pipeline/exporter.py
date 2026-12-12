"""Standardized self-contained asset package exporter (GLB, OBJ, textures, rig)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import trimesh

from img_sculptor.anatomy import face_identity
from img_sculptor.anatomy.face_surface import FaceSurface
from img_sculptor.anatomy.materials import SkinTextureSet
from img_sculptor.pipeline.glb_skinner import attach_skin_and_animation_to_glb


def export_asset_package(
    output_dir: Path,
    skin_mesh: trimesh.Trimesh,
    eyes_mesh: trimesh.Trimesh,
    muscles_mesh: trimesh.Trimesh,
    skeleton_mesh: trimesh.Trimesh,
    textures: SkinTextureSet,
    rig_data: Dict,
    face_surface: FaceSurface | None = None,
) -> Dict[str, str]:
    """Export multi-layer GLB, individual OBJs, PBR texture maps, and rig JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    tex_dir = output_dir / "textures"
    tex_dir.mkdir(parents=True, exist_ok=True)

    albedo_path = tex_dir / "skin_albedo.png"
    normal_path = tex_dir / "skin_normal.png"
    rough_path = tex_dir / "skin_roughness.png"
    thick_path = tex_dir / "skin_thickness.png"

    textures.albedo.save(albedo_path)
    textures.normal.save(normal_path)
    textures.roughness.save(rough_path)
    textures.thickness.save(thick_path)
    material_maps = {}
    if textures.metallic is not None:
        metal_path = tex_dir / "surface_metallic.png"
        textures.metallic.save(metal_path)
        material_maps["surface_metallic"] = str(metal_path)

    # Assemble multi-layer glTF 2.0 Scene
    scene = trimesh.Scene()
    glb_skin = skin_mesh
    face_maps = {}
    if face_surface is not None:
        glb_skin = skin_mesh.copy()
        glb_skin.visual = trimesh.visual.TextureVisuals(uv=face_surface.uv, material=skin_mesh.visual.material)
        for key, image in {**face_surface.maps, "metallic_roughness": face_surface.material.metallicRoughnessTexture}.items():
            path = tex_dir / f"face_{key}.png"
            image.save(path, compress_level=2)
            face_maps[key] = path
            material_maps["face_" + key] = str(path)
        face_maps["resolution"] = face_surface.maps["albedo"].width
    scene.add_geometry(glb_skin, node_name="skin", geom_name="skin_envelope")
    scene.add_geometry(eyes_mesh, node_name="eyes", geom_name="human_eyes")
    scene.add_geometry(muscles_mesh, node_name="muscles", geom_name="musculature")
    scene.add_geometry(skeleton_mesh, node_name="skeleton", geom_name="skeleton")

    glb_path = output_dir / "model.glb"
    glb_bytes = scene.export(file_type="glb", include_normals=True)
    glb_path.write_bytes(glb_bytes)
    attach_skin_and_animation_to_glb(
        glb_path, rig_data, face_maps=face_maps,
        face_triangles=face_surface.triangles if face_surface is not None else None,
    )

    # Export individual editable OBJs
    skin_obj = output_dir / "skin.obj"
    skel_obj = output_dir / "skeleton.obj"
    musc_obj = output_dir / "muscles.obj"
    if rig_data.get("face_shape_model") == face_identity.MODEL:
        notice = face_identity.license_text()
        # Standalone OBJ copies must retain attribution without a sidecar.
        skin_mesh.export(skin_obj, header="\n# ".join(notice.splitlines()))
        path = output_dir / face_identity.NOTICE
        path.write_text(notice, encoding="utf-8")
        material_maps["face_shape_license"] = str(path)
    else:
        skin_mesh.export(skin_obj)
    headers = {}
    if rig_data.get("atlas_anatomy"):
        from img_sculptor.anatomy.atlas_bones import NOTICE, credits
        path = output_dir / NOTICE
        path.write_text(credits(), encoding="utf-8")
        material_maps["anatomy_license"] = str(path)
        headers["header"] = "\n# ".join(credits().splitlines())
    skeleton_mesh.export(skel_obj, **headers)
    muscles_mesh.export(musc_obj, **headers)

    rig_path = output_dir / "rig.json"
    rig_path.write_text(json.dumps(rig_data, indent=2), encoding="utf-8")

    return {
        **material_maps,
        "glb": str(glb_path),
        "skin_obj": str(skin_obj),
        "skeleton_obj": str(skel_obj),
        "muscles_obj": str(musc_obj),
        "rig_json": str(rig_path),
        "skin_albedo": str(albedo_path),
        "skin_normal": str(normal_path),
        "skin_roughness": str(rough_path),
        "skin_thickness": str(thick_path),
    }
