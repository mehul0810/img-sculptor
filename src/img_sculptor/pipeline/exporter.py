"""Standardized self-contained asset package exporter (GLB, OBJ, textures, rig)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import trimesh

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
    scene.add_geometry(skin_mesh, node_name="skin", geom_name="skin_envelope")
    scene.add_geometry(eyes_mesh, node_name="eyes", geom_name="human_eyes")
    scene.add_geometry(muscles_mesh, node_name="muscles", geom_name="musculature")
    scene.add_geometry(skeleton_mesh, node_name="skeleton", geom_name="skeleton")

    glb_path = output_dir / "model.glb"
    glb_bytes = scene.export(file_type="glb", include_normals=True)
    glb_path.write_bytes(glb_bytes)
    attach_skin_and_animation_to_glb(glb_path, rig_data)

    # Export individual editable OBJs
    skin_obj = output_dir / "skin.obj"
    skel_obj = output_dir / "skeleton.obj"
    musc_obj = output_dir / "muscles.obj"
    skin_mesh.export(skin_obj)
    skeleton_mesh.export(skel_obj)
    muscles_mesh.export(musc_obj)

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
