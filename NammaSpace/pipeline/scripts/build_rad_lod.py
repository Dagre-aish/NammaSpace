import argparse, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
ap = argparse.ArgumentParser(); ap.add_argument("room")
room = ap.parse_args().room
vdir = ROOT / "viewer" / "public" / "venues" / room
sog, rad = vdir / "scene.sog", vdir / "scene.rad"
if not sog.exists():
    print(f"[ERR] Missing {sog}"); sys.exit(1)
cli = shutil.which("build-lod") or shutil.which("spark-lod")
if not cli:
    print("[INFO] Install Spark Rust CLI once: cargo install --git https://github.com/sparkjsdev/spark build-lod")
    sys.exit(0)
subprocess.run([cli, str(sog), "--chunked", "-o", str(rad)], check=True)
print(f"[OK] Built progressive .rad LoD -> {rad}")