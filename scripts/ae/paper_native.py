"""Build the pinned native implementation recorded for a paper experiment."""
import json
import sys
import tarfile
import tempfile
from pathlib import Path

import reproduce as ae


def prepare_frozen(args):
    driver = ae.ROOT / "scripts/ae/reproduce_historical_claims.py"
    ae.command([sys.executable, driver, "prepare", "--output", args.output / "headlines"],
               args.output / "logs/frozen-prepare.log", env=ae.environment(args.output))


def build_native(args, data, spec, dest, program="gpu-cluster-sim"):
    base_archive = args.output / "headlines/inputs/legacy-parent-source.tar.gz"
    if not base_archive.is_file():
        prepare_frozen(args)
    dest.mkdir(parents=True, exist_ok=True)
    source = dest / "source"
    overlay = data / spec["overlay"]
    if ae.sha(overlay) != spec["sha256"] or ae.sha(base_archive) != spec["base_sha256"]:
        raise ValueError("Paper native source checksum mismatch")
    if not source.exists():
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            tree = Path(tmp) / "source"
            tree.mkdir()
            for path in (base_archive, overlay):
                with tarfile.open(path) as archive:
                    archive.extractall(tree, filter="data")
            ae.save_json(tree / ".paper-source.json", spec)
            tree.rename(source)
    if json.loads((source / ".paper-source.json").read_text()) != spec:
        raise ValueError(f"Different native source already present in {source}")
    cmake = dest / "cmake"
    ae.command(["cmake", "-S", source, "-B", cmake,
                f"-DNS3_OUTPUT_DIRECTORY={dest / 'build'}", "-DCMAKE_BUILD_TYPE=Release",
                "-DNS3_ENABLED_MODULES=core;network;point-to-point;gpu-cluster",
                "-DNS3_ASSERT=ON", "-DNS3_TESTS=OFF", "-DNS3_EXAMPLES=OFF",
                "-DNS3_WARNINGS_AS_ERRORS=OFF", "-DNS3_CCACHE=OFF"], dest / "configure.log")
    ae.command(["cmake", "--build", cmake, "--parallel", args.workers,
                "--target", f"scratch_{program}"], dest / f"build-{program}.log")
    return str(dest / "build/scratch" / f"ns3.47-{program}")
