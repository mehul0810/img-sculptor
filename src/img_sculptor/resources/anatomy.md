# Anatomical data sources

The static data in head.npz, hand.npz and pigments.npz derives from [MakeHuman core assets](https://github.com/makehumancommunity/makehuman/blob/master/LICENSE.md) under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The generator uses only data from those assets. No MakeHuman software is included or required.

* [hm08 base mesh](https://github.com/makehumancommunity/makehuman/blob/a8bc2d54ff0ac92e78ff71431b1023eda42bf482/makehuman/data/3dobjs/base.obj) by the MakeHuman team, Data Collection AB, Joel Palmius and Jonas Hauquier. Source SHA-256 is 8e761e6624b8f54536409135d1636da63b32486a90d4897f84e121d144f6fb4c.
* [System asset pack](https://www.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html) by makehuman_system. The source file is skins/young_caucasian_female/young_lightskinned_female_diffuse.png in makehuman_system_assets_cc0.zip. Source SHA-256 is b2a6ac8cd4f9febdb447368e29c76cd68410bb66e46d9dcfa2d5f75126eea8fc.

To rebuild the packaged extracts from these files using the project's Python dependencies, run the following from the repository root.

```sh
python tools/prepare_head.py /path/to/base.obj /path/to/young_lightskinned_female_diffuse.png
python tools/prepare_hand.py /path/to/base.obj src/img_sculptor/resources/hand.npz
```

The head extract contains a capped head and neck at two densities, remapped UVs, scalp support planes and the facial albedo region. The hand is a closed wrist-to-fingertip mesh. The adult_a preset uses the pigment chart in head.npz. Two additional 700 × 576 facial charts in pigments.npz come from the same [CC0 system pack](https://files.makehumancommunity.org/asset_packs/makehuman_system_assets/makehuman_system_assets_cc0.zip). Each source is a 2048 × 2048 diffuse texture. The listed hashes identify the uncompressed source files.

| Preset | Source in the archive | SHA-256 |
| --- | --- | --- |
| adult_b | skins/young_caucasian_male/young_lightskinned_male_diffuse.png | 862a26e335e958b70534cb5f0d7c47ef30ab148a56c42b3e9da969cf76f12963 |
| mature | skins/middleage_caucasian_female/middleage_lightskinned_female_diffuse.png | bcb9c2c8ace23880bc4407602a249abbcf4608b6ba0894e423b031913012a363 |

To regenerate these two charts, run `python tools/prepare_pigments.py /path/to/young_lightskinned_male_diffuse.png /path/to/middleage_lightskinned_female_diffuse.png`. Higher-resolution maps combine resized base pigment with synthetic surface detail. Subject-specific pore and wrinkle patterns cannot be recovered from those templates.

## Skin relief

`skin_relief.npz` derives from the [Vitruvian 4K skin height field](https://github.com/Upliner/CharMorph-Vitruvian/blob/c252d1fc7f00ba59d87b66b3d32fa3471fc6ee44/textures/4K/Skin_Height.1001.exr). The [project metadata](https://github.com/Upliner/CharMorph-Vitruvian/blob/c252d1fc7f00ba59d87b66b3d32fa3471fc6ee44/config.yaml) credits Sean Buckley for textures and designates the work CC0. The source SHA-256 is `98ce6827bcb036b5a2d7d40957c40760e49745e3d988331e65fd1a46b1195660`. Its acquisition method is unverified.

The preparation script extracts a 512 × 512 cheek sample at (1150, 1700), removes broad shapes, corrects edge discontinuities and normalizes the relief. The generator blends two orientations of that sample with seeded pores. This represents relative height without physical calibration.

Rebuilding the sample requires the locked Python packages and `OpenEXR==3.4.8` in a separate build environment. Normal generation uses the bundled data directly.

```sh
python tools/prepare_skin_relief.py /path/to/Skin_Height.1001.exr src/img_sculptor/resources/skin_relief.npz
```

## Face shape

`face_identity.npz` contains a resampled, symmetric approximation to the first 32 principal components from [ICT Face Model Light](https://github.com/USC-ICT/ICT-FaceKit/tree/da5f95a607f5e6b37755b38d3385d7f2853732e5). The data is credited to USC Institute for Creative Technologies under the [MIT license](ICT-FaceKit-LICENSE.md). The original components derive from registered scans. The transfer fits a smooth neutral landmark map and averages both sides of the face. This changes the modes and does not preserve the statistical distribution of the original model. The resulting chart drives the existing hm08 mesh and its attachments.

To reproduce the transfer, collect `vertex_indices.json`, `generic_neutral_mesh.obj` and `identity000.obj` through `identity031.obj` from that revision in one local folder. The preparation script checks a digest over the ordered source file hashes before processing. Generation uses the packaged chart directly.

```sh
python tools/prepare_identity.py /path/to/inputs src/img_sculptor/resources/face_identity.npz
```

## Procedural body layers

The internal layers are generated from joint landmarks. The [OpenStax overview of the skeleton](https://openstax.org/books/biology/pages/38-1-types-of-skeletal-systems) and [thoracic cage description](https://openstax.org/books/anatomy-and-physiology/pages/7-chapter-review) inform the regional layout. The spine uses five lumbar, twelve thoracic and seven cervical guides. Each of the twelve rib pairs follows an arc. The jaw, pelvic wings, shoulder girdle, paired long bones and digits are simplified. The shapes are modeling guides and omit structures such as individual wrist bones, cartilage and ligaments.

The walk uses approximate mass fractions and limb center locations from [Winter, Table 4.1](https://www.kinovea.org/tools/references/2009%20-%20Winter%20-%20Table%204.1%20-%20Anthropometric%20data.pdf). The forearm and hand share a segment. The head, trunk and foot center locations are generator choices. Stature sets a reference mass. Neither the distribution nor the forces are measurements of a reference subject. The solver uses the resulting 14 point masses to correct lateral tracking during a prescribed stride. Net force estimates neglect segment spin, and the muscle responses are illustrative. This is an animation model with no clinical or diagnostic use.

## Atlas option

The optional atlas uses 15 [BoneHub CT meshes](https://huggingface.co/datasets/BoneHub/visible-human-3d-models) and 11 [Rajagopal muscle paths](https://github.com/keenon/nimblephysics/blob/c405b056fc35068027e03e0c384e84e12870b475/python/nimblephysics/models/rajagopal_data/Rajagopal2015.osim) per leg. See [source credits and adaptation terms](Atlas-NOTICE.md). The CT meshes come from one adult template. The generator scales the skull and jaw together, mirrors the paired bones and repeats C4, T6 and L3 along the three spinal regions. Ribs, hands, feet and remaining structures retain procedural guides. Atlas mode replaces the default wrist and hindfoot blocks with eight carpal and seven tarsal guides per side. Their individual shapes are schematic and they share the existing wrist and ankle joints.

Resting muscle paths use approximate joint frames. The guide sections stop near their owning joint and scale transverse offsets to fit the limb. Widths, volumes and contractions are authored estimates. Paths omit wrapping, sliding attachments and the underlying OpenSim model. The registration may intersect the oral cavity or other internal surfaces. It cannot establish an individual's anatomy.

To prepare the data again, use the pinned revisions in the notice and a separate build environment with the project's locked dependencies and `fast-simplification==0.1.13`. Normal generation needs no download or preparation tools.

```sh
python tools/prepare_bones.py /path/to/CT/Mesh/02_Female src/img_sculptor/resources/atlas_bones.npz
python tools/prepare_paths.py /path/to/Rajagopal2015.osim src/img_sculptor/anatomy/muscle_paths.py
```
