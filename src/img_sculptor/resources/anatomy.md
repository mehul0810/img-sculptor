# Anatomical data sources

The static data in head.npz and hand.npz derives from [MakeHuman core assets](https://github.com/makehumancommunity/makehuman/blob/master/LICENSE.md) under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The generator uses only data from those assets. No MakeHuman software is included or required.

* [hm08 base mesh](https://github.com/makehumancommunity/makehuman/blob/a8bc2d54ff0ac92e78ff71431b1023eda42bf482/makehuman/data/3dobjs/base.obj) by the MakeHuman team, Data Collection AB, Joel Palmius and Jonas Hauquier. Source SHA-256 is 8e761e6624b8f54536409135d1636da63b32486a90d4897f84e121d144f6fb4c.
* [System asset pack](https://www.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html) by makehuman_system. The source file is skins/young_caucasian_female/young_lightskinned_female_diffuse.png in makehuman_system_assets_cc0.zip. Source SHA-256 is b2a6ac8cd4f9febdb447368e29c76cd68410bb66e46d9dcfa2d5f75126eea8fc.

To rebuild the packaged extracts from these files using the project's Python dependencies, run the following from the repository root.

```sh
python tools/prepare_head.py /path/to/base.obj /path/to/young_lightskinned_female_diffuse.png
python tools/prepare_hand.py /path/to/base.obj src/img_sculptor/resources/hand.npz
```

The head extract contains a capped head and neck at two densities, remapped UVs, scalp support planes and the facial albedo region. The hand is a closed wrist-to-fingertip mesh. The same source pigmentation is tinted across characters. Texture variation is synthetic and can retain features of that shared template.
