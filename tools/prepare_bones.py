"""Prepare the optional BoneHub CT mesh subset. See resources/anatomy.md for attribution."""
import hashlib
from pathlib import Path
import sys

import fast_simplification
import numpy as np
import trimesh


# BoneHub/visible-human-3d-models, revision 9cdfccfc74a42ea657c2adf055513e6371239f49
# visible_human_3d_models/CT/Mesh/02_Female, original STL names.
SOURCES = {
    "FEMUR_LEFT": "5881c6585151527f1d584ed705c0ebabe0117ff7edc79fbeecd80a036812cdbb",
    "FIBULA_LEFT": "12c091d23e0c17b36730112d14087e56f270d38b0d1c73b792b3622e2e6fc67b",
    "HIP_LEFT": "3cbe60c7f7e1c1ccfa4413a7961f77e18f0f387d1af677d75906fcb4d988155c",
    "HUMERUS_LEFT": "9431e76d848093fc3966e3b805d9a52ac13a349e8076811beac275f8f92432d5",
    "PATELLA_LEFT": "15289d078c8c9cd009cdcbcf8d38e99d8d5752d77710bfffeadbfe10ca0e7898",
    "RADIUS_LEFT": "5f8c1007fa5f431fd56fa95408646e76043f2ac94467cc5f8c7d127393ab6baf",
    "SACRUM": "0c6faeb1ded299835d8279714aa936e1b075c97bc38b2b6b03856a610ee83b2a",
    "SCAPULA_LEFT": "6a3808a243deca0c1dbca12775d8c41f33188f736d196efc138df86867bb6268",
    "SKULL_CRANIAL_MAXILLA": "45062e731484a25ce2811dc0a9dd54a7daf15af2a78d2e0573516b8d71d3d647",
    "SKULL_MANDIBLE": "97288a0372c82f3d88e417a31dbdf998265ca838924d7b5683e19bd7858e3bc4",
    "TIBIA_LEFT": "e9a1d2d03e38f243b02842dca44ae3262f05df8f263bbdb79f73210381adc8d6",
    "ULNA_LEFT": "f1ad7953a1e693d6a275bbf31b24cc7087085435d64de87edd4b336daffd09ae",
    "VERTEBRA_C4": "2bef47d456ed8b650acde6a3d95e3a819e4f01e50e73948f43e62c8c2b5754f2",
    "VERTEBRA_L3": "bac37952a1cd18e71e0bdf9a2ff3e468e1757665a851a251a276155921bbe4be",
    "VERTEBRA_T6": "a1483acf7dd6f9a05e63ff7be0476c94e8402af8e0641d09a394f82cc7826b66",
}


def prepare(root, destination):
    arrays = {}
    for stem, sha in SOURCES.items():
        source, = root.rglob(stem+".stl")
        if hashlib.sha256(source.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Unexpected source file: {stem}")
        original = trimesh.load(source, force="mesh")
        target = {"SKULL_MANDIBLE": 50000, "SKULL_CRANIAL_MAXILLA": 24000}.get(
            stem, 950 if stem.startswith("VERTEBRA_") else 2400)
        xyz, faces = fast_simplification.simplify(
            np.array(original.vertices), np.array(original.faces, dtype="i4"), target_count=target)
        mesh = trimesh.Trimesh(xyz, faces)
        if not mesh.is_volume:
            mesh.update_faces(mesh.unique_faces() & mesh.nondegenerate_faces())
            mesh = max(mesh.split(only_watertight=False, repair=False), key=lambda m: len(m.faces))
        if not mesh.is_volume:
            raise ValueError(f"Open mesh after simplification: {stem}")
        # Atlas millimetres, X left, Y posterior, Z superior. Store Y up and Z forward.
        arrays[stem] = (np.asarray(mesh.vertices)[:, [0, 2, 1]] * [1, 1, -1]).astype("<f4")
        arrays[stem+"_tri"] = np.asarray(mesh.faces, dtype="<i4")
        print(stem, len(mesh.faces), flush=True)
    np.savez_compressed(destination, **arrays)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
