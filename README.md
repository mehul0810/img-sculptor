# img-sculptor

A local CLI and Studio for turning prompts or full body reference views into editable procedural human assets. It fits an anatomical template to outlines and exports a skinned GLB, OBJ layers, textures, rig metadata and a quality report. The current generator approximates visible proportions, and its unobserved geometry, materials and facial detail come from procedural priors.

## Install and run

Use Python 3.11 for the locked development environment.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
img-sculptor setup --json
```

Default creation, preview and validation run in the Python process using the installed libraries. They require no external renderer, model service, Swift helper or Node.js. Leave `IMG_SCULPTOR_VALIDATOR_DIR` unset for this workflow. To opt in to an additional Khronos GLB conformance check, install Node.js, run `npm ci --prefix tools` and export `IMG_SCULPTOR_VALIDATOR_DIR="$PWD/tools"`. A configured validator that cannot run fails the check.

```sh
img-sculptor create --prompt "Fictional hiker, 176 cm, hazel eyes, olive jacket" \
  --quality draft --render-backend software --output ./outputs/hiker --json
img-sculptor validate ./outputs/hiker --json
img-sculptor serve
```

Studio runs at [localhost:8000](http://127.0.0.1:8000) and serves its viewer assets locally. It accepts one generation at a time and up to 50 MB per image, 100 MB combined, and 16 megapixels per image. Raw uploads are temporary and cleaned up after the request. The local output directory retains the generated asset, prompt, source hashes and derived silhouette masks until you delete the package. Treat that package as personal data if you supplied personal references. Set `IMG_SCULPTOR_DATA_DIR` to choose a different Studio output and native cache location.

`auto` and `software` use the built-in CPU renderer. It samples the same UVs, normal maps, base colors, roughness and metallic channels exported to GLB. High, ultra and production profiles include a portrait alongside four full-body views. The explicit `--render-backend blender` option and `doctor` command can run external programs. Check `render_backend_used` and `hardware.external_tools_probed` in the manifest.

## What the native generator builds

The current `auto` and `clothed` modes use one outdoor outfit with a fitted jacket, trousers, boots and tied-back hair. An optional backpack, named colors and body proportions vary with the prompt. The [CC0 anatomical data](src/img_sculptor/resources/anatomy.md) supplies the head, hand and facial pigment templates. The head, eyes, raised collar, pockets, zipper, fingertips, boot laces and folds are geometry. The two trouser legs share one continuous garment. Other pieces are closed, overlapping surfaces. `--mode mannequin` selects the simpler anatomy template.

The fitter estimates colors from a bounded upright front silhouette. Explicit garment color words take priority. The `reference_analysis.observed.upper_region_sample_rgb` field records the pixel sample. Look under `reference_analysis.inferred` for `skin_sample_found`, `sampled_skin_rgb` and `clothing_palette`. Earlier packages placed the first two fields under `observed`. Lighting, crop and pose affect estimates. For isolated upright subjects at least 380 pixels tall after thumbnailing, the front view can adjust eye spacing, eye height and mouth height. The side contour can adjust nose projection. These heuristic offsets are saved under `reference_analysis.inferred.face_template_offsets`. Absent or unreliable features keep template values. Side orientation is estimated from foot projection and defaults to right-facing when ambiguous.

High and above add tapered hair strands, upper and lower lashes, subdivided facial geometry and supersampled portraits. The head template includes slight asymmetry, eyelid folds and rounded inner eye corners. These details are priors shared across subjects. Four local expression targets are approximate. Clothing uses a bounded gravity and stretch adjustment against an inset proxy in the rest pose. The walk clip exercises joint weights. Animated cloth, collision-free motion, natural expressions, identity matching and photorealism remain unverified.

## Face materials and lighting

High uses dedicated 2048 × 2048 face maps for clothed characters. Ultra and Production use 4096 × 4096 and add three 768 × 640 close-ups under studio, sun and grazing light. These are fixed camera-space lighting presets in the native renderer. Draft and Balanced use the original atlas unless you choose a separate resolution, a named pigment template or a nondefault skin seed.

```sh
img-sculptor create --prompt "Fictional adult hiker, olive jacket, hazel eyes" \
  --quality ultra --skin-template adult_a --skin-seed 42 --pore-detail 0.65 \
  --output ./outputs/portrait-study --json
```

- Use `--face-resolution` with 1024, 2048, 4096 or 8192 to override the profile. The 8K option can use several GiB of RAM and generates large files.
- Choose `adult_a`, `adult_b` or `mature` with `--skin-template`. The default `auto` uses the mature chart from age 45, then adult B for a dimorphism parameter above 0.65 and adult A otherwise. This is a styling heuristic.
- `--skin-seed` accepts integers from 0 to 2147483647. `--pore-detail` ranges from 0 to 1 and scales relief and roughness. At zero, pigment variation and creases remain. Studio exposes template and pore strength. The local generation API also accepts `skin_seed` and `face_resolution`.
- The GLB uses a separate head material with embedded base color, tangent-space normals and packed roughness. Both skin primitives share one rig and four expression controls. The editable OBJ retains a lower-resolution combined atlas.
- The textures folder includes relative melanin, hemoglobin, pigment and height fields. Height drives normal detail. These fields have no measured concentrations or physical depth calibration. Each pigment chart contains 700 × 576 source samples. The generator combines seeded pores with a [512 × 512 cheek sample from a 4K height map](src/img_sculptor/resources/anatomy.md#skin-relief). Larger output maps cannot recover a subject's actual skin texture from a reference.
- The native renderer scatters diffuse light separately from surface reflections. The grazing sheen approximates fine hair. Eyebrow hairs are painted strokes. Native portraits use visible surface depth to shade folds and the eye shape to place lid shadows and a narrow lower reflection. The exported eye material includes a glossy texture band. Other GLB viewers supply their own lighting and may display these materials differently.

## Reference workflow

Use matching, full body, neutral-pose captures with a plain background or transparency. Label views accurately and use a separate three-quarter capture for evaluation.

```sh
img-sculptor create --prompt "Fictional hiker, 176 cm, olive jacket" \
  --front front.png --side side.png --back back.png --held-out three-quarter.png \
  --output ./outputs/reference-hiker --json
```

For an AI agent working from a prompt alone, an image tool can supply consistent front, side and rear concept references. Run the same command with `--reference-origin prompt_generated_external` to record their origin. With no files and the default origin, the built-in procedural renderer produces four concept views locally. Both generated reference paths report synthetic outline consistency.

An asset package stores bounded silhouette masks and hashes for revalidation after it moves. `validate` reports its current findings without altering the package. `refine` proposes a new sibling package only when it fixes a failed check or makes measurable progress on fitting without regressing checks that passed. The original package stays available. Older packages need a new `create` run with their original views to regain reference evidence.

## Quality and next benchmark

L0–L2 cover basic mesh, structure and export checks. Without the optional Khronos check, a successful local run stops at L1 and reports each completed L2 check separately. Reference outlines can be scored when four usable and distinct captures are supplied. The caller designates the held-out capture and the utility cannot verify how it was acquired. The held-out view never participates in fitting. Outline overlap measures silhouette shape and supplies no identity, interior anatomy or skin material ground truth. L3–L5 are unverified in this implementation.

The next reconstruction benchmark needs a consented or licensed adult clothed subject, independent front/side/back and three-quarter photos, and a scan or authored ground truth with documented scale. Compare the same subject across the current fitter and one candidate backend. Record held-out silhouette per view, face landmark error, visible surface error against the scan, visual review of face, hands and clothing, animation deformation, GLB conformance, time and peak memory on the target Mac. Record missing observations as inferred or unmeasurable. The included synthetic fixtures exercise the pipeline and are not evidence of photorealism.

See [AGENTS.md](AGENTS.md) for agent usage and [capabilities.json](registries/capabilities.json) for capability status.
