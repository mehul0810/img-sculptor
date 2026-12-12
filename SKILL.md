---
name: img-sculptor
description: Generate, fit, validate, refine, and export procedural human assets locally.
---

# img-sculptor Agent Skill

1. Run `img-sculptor setup --json` and inspect its readiness checks. Install from the README if the command is missing.
2. Use `create --prompt "<description>" --output <new-directory> --json`. Pass real references as `--front`, `--side`, `--back`, and `--held-out`. Label independently generated concept views with `--reference-origin prompt_generated_external`. Omitting images uses the built-in procedural reference renderer in auto mode.
3. Read `quality_report.passed_gates`, `failed_gates`, `skipped_gates`, and `metrics`. Report outline agreement separately from likeness. With the external validator disabled, qualification stops at L1 even if the local export checks pass. Default generation uses the built-in CPU renderer and outdoor clothing template.
4. If actionable checks fail, run `img-sculptor refine <directory> --json`. Inspect `refinement_status` and the returned artifact paths. A successful candidate has a new package directory and identifies the parent asset.
5. Run `img-sculptor validate <final-directory> --json`. Report which checks passed or were unavailable, the evidence origin, and the generated artifact paths.
