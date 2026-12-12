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

The current `auto` and `clothed` modes use one outdoor outfit with a fitted jacket, trousers, boots and tied-back hair. An optional backpack, named colors and body proportions vary with the prompt. The [CC0 anatomical data](src/img_sculptor/resources/anatomy.md) supplies the head, hand and facial pigment templates. The head, eyes, raised collar, pockets, zipper, fingertips, boot laces and folds are geometry. The two trouser legs share one continuous garment. The jacket shell and sleeves form a second closed mesh. Other pieces are closed, overlapping surfaces. `--mode mannequin` selects the simpler anatomy template.

The fitter estimates colors from a bounded upright front silhouette. Explicit garment color words take priority. The `reference_analysis.observed.upper_region_sample_rgb` field records the pixel sample. Look under `reference_analysis.inferred` for `skin_sample_found`, `sampled_skin_rgb` and `clothing_palette`. Earlier packages placed the first two fields under `observed`. Lighting, crop and pose affect estimates. For isolated upright subjects at least 380 pixels tall after thumbnailing, the front view can adjust eye spacing, eye height, mouth height, mouth width, nose width and jaw width. The new width estimates use local contrast and cheek or jaw contours. Expression and shadows can shift the inferred widths. The side contour can adjust nose projection and the relative depth of the chin. A bounded least-squares fit combines these cues and cheek width with the projected responses of nine hand-authored head controls. The solver accounts for overlapping deformations and favors the original template when evidence is weak. These heuristic offsets are saved under `reference_analysis.inferred.face_template_offsets`. Missing features contribute no constraints. Side orientation is estimated from foot projection and defaults to right-facing when ambiguous.

For an isolated upright front view, the fitter looks for a single color transition on both sides of the zipper. When the two sides agree, `reference_analysis.inferred.jacket_hem_from_top` records the estimated hem position as a fraction of the subject's height measured down from the crown. The fit limits movement around the hip to preserve overlap with the trousers. Low contrast, conflicting panels and missing evidence keep the default hem. Include `left chest pocket` or `right chest pocket` in the prompt to add one vertical zip pocket on the wearer's specified side. Its cut and placement are template choices.

For separate portrait inputs, pass `--face-front` and/or `--face-side` together with a full-body `--front` view. Use distinct, upright crown-to-chin crops of the same person, at least 192 pixels per side, with plain side margins and the entire head visible. A profile can face either way. The crop height sets an approximate scale. The local detector checks feature contrast and symmetry and falls back to available panel cues when a crop is unusable. See `reference_analysis.inferred.face_registration.closeup_used` and `provenance.face_view_hashes`. No portrait image is copied into the package. Keep any evaluation image out of the fitting inputs. The software checks byte-identical duplicates but cannot detect a recrop.

Smooth-head GLBs carry four gaze targets per eye in addition to skin expressions. In Studio the left and right horizontal sliders control each eye separately. The vertical gaze slider moves both eyes. Center eyes restores neutral gaze. The targets rotate positions and normals about fitted eye centers. Linear morph blending approximates intermediate rotations. It does not simulate vision or eye tracking.

When eye spacing, eye height, mouth height and at least one other cue are available, the solver projects those controls onto 32 [ICT Face Model Light components](src/img_sculptor/resources/anatomy.md#face-shape) and applies bounded corrections for the residuals. The fitted field can also alter nearby areas without direct measurements. The inferred `face_shape_model` records the choice. Fewer cues retain the original control-based fit. The basis runs locally. It supplies a shape prior and cannot establish identity.

When all seven front feature points are available, a second fit estimates image scale, translation and roll with a weak-perspective camera. It adjusts the frontal controls within bounds. Four pairs of cheek and jaw contour points add lower-weight constraints when the image supplies all four plausible pairs. If any pair fails, the fit uses the original seven points. At a subject height of at least 800 pixels, the fit can use independent mouth-corner rows to estimate a small difference between the eye heights. See `reference_analysis.inferred.face_registration`. These estimates cannot recover camera intrinsics or distinguish pose from anatomical asymmetry reliably.

High and above add tapered hair strands, upper and lower lashes, subdivided facial geometry and supersampled portraits. Ultra uses 1,152 scalp strands, 240 short hairline strands and 144 ponytail strands over a solid base. The head template includes slight asymmetry, age-dependent eyelid folds, a contoured upper lip and paired ridges under the nose. Four approximate expression targets control blinking, jaw opening, smiling and brow movement. Smiling also moves the cheeks, eyelids, brows and recessed mouth lining.

The sleeves, jacket panels and trouser legs use local compression folds and a bounded gravity and stretch adjustment against an inset proxy in the rest pose. The default walk clip exercises joint weights. Collision-free motion, natural expressions, identity matching and photorealism remain unverified.

## Optional walk simulation and ray-traced portrait

```sh
img-sculptor create --prompt "Fictional ranger, 166 cm, softshell jacket" \
  --quality high --simulate --trace-samples 8 --output ./outputs/ranger --json
img-sculptor validate ./outputs/ranger --json
```

Use `--simulate` with auto or clothed mode, or check **Add baked clothing and hair motion** in Studio. Choose **Walk with clothing and hair motion** and press **Play animation**. Studio selects that clip when available. The original walk remains available. To inspect the internal layers, hide **Skin** and **Eyes** and enable **Skeleton** and **Muscles**. Both layers follow the same 20 joints in either clip. The individual parts and vertex ranges are in `rig.json` under `anatomy_bindings`. Bone shapes follow individual joints rigidly. The detailed walk also drives eight contraction shapes in the arms and legs. These [internal guides](src/img_sculptor/resources/anatomy.md#procedural-body-layers) approximate skeletal and muscular structure. They can overlap, and they omit tendons, many small bones and deeper tissue.

Use `--atlas-anatomy` or select **Use CT bones and leg muscle paths** in Studio to substitute [adapted CT geometry and leg path guides](src/img_sculptor/resources/anatomy.md#atlas-option). In atlas mode, each side also has eight procedural wrist bones and seven procedural tarsal guides. They move as groups with the wrist and ankle. The default remains procedural. The optional data ship locally. Keep the [CC BY 4.0 and MIT credits](src/img_sculptor/resources/Atlas-NOTICE.md) with adapted exports. The GLB and both anatomy OBJs contain these notices.

- The optional `walk_with_dynamics` clip lasts 3.6 seconds. The pelvis shifts toward the supporting leg. A two-link inverse kinematics solver moves each boot along a level treadmill, pivoting on the heel and then the toe. A small expansion of the jacket and attached trim simulates one breath across three strides. A periodic inverted pendulum sets a sideways target from the shoe centers and a prescribed transfer of load. The solver measures the center of mass of 14 moving segments and adjusts the pelvis and leg angles to approach that target. It estimates ground and joint reactions from segment acceleration. Estimated joint moments drive delayed muscle contraction and contact surfaces inside the sleeves and trousers. Two radial masses approximate how subcutaneous tissue delays and damps motion before it reaches the garment. The body fat setting affects this response. The exported walk repeats unchanged.
- The separate Python helper `img_sculptor.pipeline.motion.disturbed_walk(bones, soles, force)` accepts a lateral force sequence at 60 Hz and returns joint tracks plus diagnostics. Throughout swing it estimates the lateral capture point from displacement and velocity. It shifts the swinging foot by up to 38 mm, then holds that landing through stance. The solver constrains pressure to the shifted support interval weighted by each foot’s load and rejects motion beyond the available joint range. Step timing stays fixed. The helper does not rebake clothing, change the looping GLB or control a character in real time.
- The fitter unrolls 11 coarse pieces from the shaped jacket, sleeves and legs. The file `rig.json` stores the two-dimensional coordinates in metres under `flat_panels_m`. Adjacent pieces have independent particle grids. The solver stitches matching rows at the cut boundaries on a fitted starting shape. Pins hold the shoulder, cuff and waist attachments. The jacket has folded edges at the hem and neck. Bridge triangles join each sleeve root to an opening in the curved shoulder patch. Those connections exist on the exported 3D mesh. The flat grids lack armhole cutouts and manufacturing allowances. Shoulder seams can stretch or fold through the jacket.
- The 60 Hz solver uses gravity of 9.81 m/s², inertia, damping, stretching, shear, bending, inset body contact and repulsion between nearby nonadjacent particles within each garment section. Softshell and stretch twill have separate parameter presets. The values under `dynamics.garments` in the rig are approximations. Contact counts include repeated projections and pre-roll. The solver checks nearby vertices against triangles and searches for sign-changing crossings between successive states of each coarse grid. This can miss edge contacts, repeated crossings, coplanar motion and contacts between separate sections.
- The ponytail core and each of up to 144 surface strands have a guide attached to the moving head. They respond to acceleration, gravity, rest curvature, segment constraints and an ellipsoid inside the scalp. Forward travel is limited near the neck. Each Ultra fiber has 24 stations along its curve, including 17 from tie to tip. Nearby free guide particles repel each other. Higher-detail hairlines add short fibers around the forehead and temples. The scalp stays rigid. This does not check whole hair segments, roots or collar contact.
- The GLB reuses 36 sampled displacement targets at 30 Hz across three strides, plus one breathing target and four facial controls on the body. The separate muscle layer has eight more targets. The extra targets can add about 50 MB at Ultra and increase playback memory. The simulation runs at creation time. A new animation needs a new bake. Validation reads the exported timelines, targets, breathing weights and loop closure. The `surface_materials.secondary_motion_mm` field reports the largest local change from the first stride key by region, excluding joint movement and breathing.
- The separate CLI option `--trace-samples` accepts 1–32 samples per pixel. Zero disables it. It adds `renders/portrait_traced.png`, a 384 × 480 CPU preview. Two rectangular lights, shadow rays, one indirect diffuse bounce and guided noise filtering use the mesh and texture maps. A six-Gaussian approximation spreads traced illumination across visible facial skin. The eyes have raised upper and lower tear ridges. A single refracting interface shifts the apparent iris on a shallow plane. The tracer also samples a single scattering event inside a skin boundary with a generic 1.25 mm mean free path. It omits multiple volume scattering, and low sample counts can look noisy. The rasterizer and external GLB viewers use their own shading.

## Face materials and lighting

High uses dedicated 2048 × 2048 face maps for clothed characters. Ultra and Production use 4096 × 4096 and add four 768 × 640 close-ups. Three show the eye and cheek under studio, sun and grazing light. The fourth, `face_mouth.png`, shows the lips under studio light. These are fixed camera-space lighting presets in the native renderer. Draft and Balanced use the original atlas unless you choose a separate resolution, a named pigment template or a nondefault skin seed.

```sh
img-sculptor create --prompt "Fictional adult hiker, olive jacket, hazel eyes" \
  --quality ultra --skin-template adult_a --skin-seed 42 --pore-detail 0.65 \
  --output ./outputs/portrait-study --json
```

- Use `--face-resolution` with 1024, 2048, 4096 or 8192 to override the profile. The 8K option can use several GiB of RAM and generates large files.
- Choose `adult_a`, `adult_b` or `mature` with `--skin-template`. The default `auto` uses the mature chart from age 45, then adult B for a dimorphism parameter above 0.65 and adult A otherwise. This is a styling heuristic.
- `--skin-seed` accepts integers from 0 to 2147483647. `--pore-detail` ranges from 0 to 1 and scales relief and roughness. At zero, pigment variation and creases remain. Studio exposes template and pore strength. The local generation API also accepts `skin_seed` and `face_resolution`.
- The GLB uses a separate head material with embedded base color, tangent-space normals and packed roughness. Both skin primitives share one rig and four expression controls. The editable OBJ retains a lower-resolution combined atlas.
- The textures folder includes relative melanin, hemoglobin, pigment and height fields. Height drives normal detail. With at least 2K face maps and pore detail enabled it also offsets existing facial vertices by up to 0.23 mm, tapering at the eyes and chart edges. The mesh cannot resolve each individual pore. These fields have no measured concentrations or physical depth calibration. Each pigment chart contains 700 × 576 source samples. The generator combines seeded pores with a [512 × 512 cheek sample from a 4K height map](src/img_sculptor/resources/anatomy.md#skin-relief). Larger output maps cannot recover a subject's actual skin texture from a reference.
- Native portraits approximate diffuse skin scattering with a [six-Gaussian profile from d'Eon and Luebke, figure 14-13](https://developer.nvidia.com/gpugems/gpugems3/part-iii-rendering/chapter-14-advanced-techniques-realistic-real-time-skin). The three narrower lobes supply the light for the three broader lobes. Each pass exchanges light along visible skin and stops at gaps and depth jumps. Surface reflections stay separate. The profile is shared across characters. The raster preview limits diffusion to the visible surface.
- The native renderer estimates directional hair highlights along the strands and scalp. Eyebrows are painted strokes. The lips have their own pigment, crease and roughness masks. Face maps add age-dependent folds around the eyes and mouth. The iris includes radial crypts and shallow furrows in its color map. Portraits use visible surface depth to shade folds and the eye shape to place lid shadows and a narrow lower reflection. The exported eye material includes a glossy texture band. Other GLB viewers supply their own lighting and may display these materials differently.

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
