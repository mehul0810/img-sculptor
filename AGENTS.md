# AGENTS.md — Operational Interface for AI Agents

`img-sculptor` is an independent, AI-native 3D human anatomy and asset generation engine. Any AI agent can discover, inspect, execute, validate, and refine 3D human assets autonomously using the CLI and machine-readable registries in this repository.

## Quick Discovery

1. **Inspect capabilities & providers**:
   - [registries/capabilities.json](registries/capabilities.json) — verified vs. planned capabilities
   - [registries/providers.json](registries/providers.json) — local/optional backends and licenses
   - [registries/workflows.json](registries/workflows.json) — execution workflows
   - [registries/hardware.json](registries/hardware.json) — hardware compatibility matrix
2. **Check environment & hardware**:
   ```bash
   img-sculptor doctor --json
   ```
3. **Generate a 3D human character**:
   ```bash
   img-sculptor create \
     --prompt "Athletic female sprinter, 175cm, warm olive skin, defined shoulders" \
     --quality high \
     --output ./outputs/sprinter \
     --json
   ```
   Or with a reference image:
   ```bash
   img-sculptor create \
     --image ./reference.png \
     --prompt "Neutral A-pose full-body anatomy" \
     --quality ultra \
     --output ./outputs/character_01 \
     --json
   ```
4. **Validate & qualify an asset package**:
   ```bash
   img-sculptor validate ./outputs/character_01 --json
   ```
5. **Refine a deficient output**:
   ```bash
   img-sculptor refine ./outputs/character_01 --json
   ```
6. **Export to target format**:
   ```bash
   img-sculptor export ./outputs/character_01 --format glb --json
   ```

## Contracts & Guardrails

- **Observed vs. Inferred**: Reference image analysis strictly separates `observed` traits from `inferred` statistical priors. Never report inferred traits as verified reference matches.
- **Qualification Levels**: Do not claim a qualification level (`L0`–`L5`) unless `img-sculptor validate` passes all gates for that level with recorded evidence.
- **Security**: All input images and paths are validated against path traversal and size limits. Personal reference images are processed locally by default; external providers are disabled unless explicitly configured.
