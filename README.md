# img-sculptor

**Independent AI-Native 3D Human Anatomy & Asset Generation Engine**

`img-sculptor` transforms natural-language descriptions and/or reference images into layered, anatomically structured, physically plausible 3D human characters with procedural PBR skin/eye/hair materials, skeletal rigging, multi-angle renders, quantitative quality evaluation, and production-ready exports (`.glb`, `.obj`, `.blend` when Blender is available).

## Architecture

- **Anatomy-First Layered Pipeline**:
  1. **Skeletal Layer**: Cranium, jaw, spine, ribcage, clavicles, pelvis, upper/lower limbs, joint hierarchy.
  2. **Muscular Layer**: Superficial muscle groups (pectorals, deltoids, biceps/triceps, rectus abdominis, obliques, trapezius/latissimus, gluteals, quadriceps/hamstrings, gastrocnemius) scaled by biomechanical & body-composition parameters.
  3. **Dermal & Facial Layer**: Continuous human body & facial landmark envelope, multi-part eyes (sclera, iris, cornea), and procedural PBR skin textures (albedo with melanin/hemoglobin variation, micro-normal pore map, roughness map, thickness/SSS map).
  4. **Rigging & Pose**: Anatomical skeleton rig with joint limits and pose presets (`a_pose`, `t_pose`, `contrapposto`, `athletic`).
- **Closed-Loop Quality Evaluation (`L0`–`L5`)**: Quantitative mesh validity, watertightness, normal consistency, anatomical proportion checks, and multi-angle render verification.
- **Hardware-Adaptive**: First-class Apple Silicon support (arm64, unified memory budgeting, optional Metal/Blender Cycles) plus CPU and CUDA support.

## Quickstart

```bash
# 1. Create virtual environment & install
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

# 2. Inspect hardware & capabilities
img-sculptor doctor

# 3. Generate a 3D human character
img-sculptor create \
  --prompt "Athletic female sprinter, 175cm, warm olive skin, defined shoulders" \
  --quality high \
  --output ./outputs/sprinter

# 4. Validate the generated asset package
img-sculptor validate ./outputs/sprinter

# 5. Launch interactive 3D Studio Web UI
img-sculptor serve --port 8000
```

See [AGENTS.md](AGENTS.md) for AI-agent operational instructions and [registries/capabilities.json](registries/capabilities.json) for verified capability status.
