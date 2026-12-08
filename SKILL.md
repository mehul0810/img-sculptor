---
name: img-sculptor
description: Autonomous AI-native 3D human anatomy & asset generation engine. Use when asked to generate, reconstruct, validate, refine, or export anatomically accurate 3D human characters from natural-language prompts or reference images.
---

# img-sculptor Agent Skill

## Workflow

1. **Environment Check**: Run `img-sculptor doctor --json` to inspect CPU/GPU (Apple Silicon Metal/MPS, CUDA), available RAM, Python packages, and optional Blender binary.
2. **Select Quality Profile**: Choose `draft`, `balanced`, `high`, `ultra`, or `production` based on the user's request and available hardware memory.
3. **Execute Creation**:
   - Run `img-sculptor create --prompt "<description>" [--image <path>] --quality <profile> --output <dir> --json`.
   - Inspect the returned JSON `qualification_level`, `defect_report`, and `artifacts`.
4. **Closed-Loop Refinement**:
   - If `qualification_level` is below target or `defect_report.defects` is non-empty, run `img-sculptor refine <dir> --json`.
5. **Final Verification**:
   - Run `img-sculptor validate <dir> --json` and report the exact verified qualification level, resource measurements, and exported artifact paths.
