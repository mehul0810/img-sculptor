"""CLI-first operational interface for img-sculptor."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from img_sculptor.core.hardware import inspect_hardware, readiness_checks
from img_sculptor.core.schemas import QualityProfile


def _print_output(data: dict, as_json: bool) -> None:
    if as_json:
        print(json.dumps(data, indent=2))
    else:
        for k, v in data.items():
            print(f"{k}: {v}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="img-sculptor",
        description="Independent AI-native 3D human anatomy & asset generation engine",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # doctor
    p_doc = sub.add_parser("doctor", help="Inspect hardware, runtimes, and capabilities")
    p_doc.add_argument("--json", action="store_true", help="Output structured JSON")

    # setup
    p_setup = sub.add_parser("setup", help="Verify environment & readiness")
    p_setup.add_argument("--json", action="store_true", help="Output structured JSON")

    # create
    p_create = sub.add_parser("create", help="Generate a 3D human character")
    p_create.add_argument("--prompt", default="Photorealistic athletic human character", help="Natural-language description")
    p_create.add_argument("--image", default=None, help="Optional front reference image path")
    p_create.add_argument("--front", default=None, help="Optional front reference image path")
    p_create.add_argument("--face-front", help="Optional upright front close-up cropped from crown to chin")
    p_create.add_argument("--face-side", help="Optional profile close-up cropped from crown to chin")
    p_create.add_argument("--side", default=None, help="Optional side reference image path")
    p_create.add_argument("--back", default=None, help="Optional back reference image path")
    p_create.add_argument("--held-out", default=None, help="Optional held-out three-quarter reference image for IoU")
    p_create.add_argument(
        "--reference-origin", choices=["user_supplied", "prompt_generated_external"],
        default="user_supplied", help="Mark references synthesized by the calling agent as generated evidence",
    )
    p_create.add_argument(
        "--render-backend",
        choices=["auto", "software", "blender"],
        default="auto",
        help="auto and software render in process. Only blender requests an external renderer.",
    )
    p_create.add_argument(
        "--mode",
        choices=["auto", "clothed", "mannequin"],
        default="auto",
        help="Auto and clothed use the outdoor jacket, trousers and boots template. Mannequin selects the basic anatomical model.",
    )
    p_create.add_argument(
        "--quality",
        choices=[q.value for q in QualityProfile],
        default=None,
        help="Quality profile (defaults to hardware-recommended)",
    )
    p_create.add_argument("--face-resolution", type=int, choices=[1024, 2048, 4096, 8192],
                          help="Dedicated facial map edge in pixels. 8K requires extra RAM and disk space.")
    p_create.add_argument("--skin-template", choices=["auto", "adult_a", "adult_b", "mature"],
                          help="Choose a packaged base pigment pattern for the clothed model")
    p_create.add_argument("--skin-seed", type=int, help="Reproducible variation in pores and pigment (0 through 2147483647)")
    p_create.add_argument("--pore-detail", type=float, help="Pore strength from 0 to 1")
    p_create.add_argument("--atlas-anatomy", action="store_true",
                          help="Use CT bone shapes and leg muscle paths. Retain CC BY and MIT credits.")
    p_create.add_argument("--simulate", action="store_true",
                          help="Bake a second walk with cloth and ponytail dynamics into the clothed GLB")
    p_create.add_argument("--trace-samples", type=int, default=0,
                          help="Add a CPU path-traced portrait with 1 to 32 samples per pixel (0 disables)")
    p_create.add_argument("--output", required=True, help="Output asset package directory")
    p_create.add_argument("--json", action="store_true", help="Output structured JSON")

    # validate
    p_val = sub.add_parser("validate", help="Validate and qualify an exported asset package")
    p_val.add_argument("package_dir", help="Path to asset package directory")
    p_val.add_argument("--json", action="store_true", help="Output structured JSON")

    # refine
    p_ref = sub.add_parser("refine", help="Refine defects in an existing asset package")
    p_ref.add_argument("package_dir", help="Path to asset package directory")
    p_ref.add_argument("--json", action="store_true", help="Output structured JSON")

    # export
    p_exp = sub.add_parser("export", help="Copy/export primary 3D model to target file")
    p_exp.add_argument("package_dir", help="Path to asset package directory")
    p_exp.add_argument("--format", choices=["glb", "obj"], default="glb")
    p_exp.add_argument("--dest", default=None, help="Destination file path")
    p_exp.add_argument("--json", action="store_true", help="Output structured JSON")

    # serve
    p_srv = sub.add_parser("serve", help="Launch FastAPI + Three.js AI Studio web server")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)

    if args.command in ("doctor", "setup"):
        hw = inspect_hardware(probe_tools=args.command == "doctor")
        data = hw.model_dump()
        if args.command == "setup":
            checks = readiness_checks()
            data["status"] = "ready" if all(checks.values()) else "not_ready"
            data["checks"] = checks
        _print_output(data, args.json)
        return 0 if args.command == "doctor" or data["status"] == "ready" else 1

    if args.command == "create":
        from img_sculptor.pipeline.harness import create_asset

        q = QualityProfile(args.quality) if args.quality else None
        overrides = {field: getattr(args, field) for field in
                     ("face_resolution", "skin_template", "skin_seed", "pore_detail")
                     if getattr(args, field) is not None}
        if args.mode == "mannequin" and overrides.keys() - {"pore_detail"}:
            p_create.error("Dedicated face options require auto or clothed mode.")
        if args.simulate and args.mode == "mannequin":
            p_create.error("--simulate needs a clothed character.")
        if not 0 <= args.trace_samples <= 32:
            p_create.error("--trace-samples must be between 0 and 32.")
        if args.pore_detail is not None and not 0 <= args.pore_detail <= 1:
            p_create.error("--pore-detail must be between 0 and 1.")
        if args.skin_seed is not None and not 0 <= args.skin_seed < 2**31:
            p_create.error("--skin-seed must be between 0 and 2147483647.")
        views = {
            k: v for k, v in {
                "front": args.front or args.image,
                "side": args.side,
                "back": args.back,
                "three_quarter": args.held_out,
            }.items() if v is not None
        }
        manifest = create_asset(
            prompt=args.prompt,
            output_dir=args.output,
            image_path=args.front or args.image,
            views=views or None,
            face_views={k: v for k, v in (("front", args.face_front), ("side", args.face_side)) if v},
            quality=q,
            explicit_overrides=overrides,
            render_backend=args.render_backend,
            mode=args.mode,
            reference_origin=args.reference_origin,
            atlas_anatomy=args.atlas_anatomy, simulate=args.simulate, trace_samples=args.trace_samples,
        )
        if args.json:
            print(manifest.model_dump_json(indent=2))
        else:
            print(f"Asset ID: {manifest.asset_id}")
            print(f"Qualification: {manifest.quality_report.qualification_level.value}")
            print(f"GLB: {manifest.artifacts.get('glb')}")
            print(f"Metrics: {manifest.quality_report.metrics}")
        return 0

    if args.command == "validate":
        from img_sculptor.pipeline.harness import validate_asset

        report = validate_asset(args.package_dir)
        if args.json:
            print(report.model_dump_json(indent=2))
        else:
            print(f"Qualification: {report.qualification_level.value}")
            print(f"Passed: {report.passed_gates}")
            print(f"Failed: {report.failed_gates}")
        return 0 if not report.failed_gates else 2

    if args.command == "refine":
        from img_sculptor.pipeline.harness import refine_asset

        manifest = refine_asset(args.package_dir)
        if args.json:
            print(manifest.model_dump_json(indent=2))
        else:
            print(f"Refinement: {manifest.refinement_status}. Asset {manifest.asset_id} ({manifest.quality_report.qualification_level.value}).")
        return 2 if manifest.quality_report.failed_gates else 0

    if args.command == "export":
        pkg = Path(args.package_dir).expanduser().resolve()
        src = pkg / ("model.glb" if args.format == "glb" else "skin.obj")
        if not src.exists():
            print(f"Export source not found: {src}", file=sys.stderr)
            return 1
        dest = Path(args.dest).expanduser().resolve() if args.dest else pkg / f"export.{args.format}"
        shutil.copy2(src, dest)
        _print_output({"exported": str(dest), "size_bytes": dest.stat().st_size}, args.json)
        return 0

    if args.command == "serve":
        import uvicorn
        if args.host not in ("127.0.0.1", "localhost"):
            p_srv.error("Studio only supports 127.0.0.1 and localhost.")
        uvicorn.run("img_sculptor.api.server:app", host=args.host, port=args.port,
                    workers=1, proxy_headers=False)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
