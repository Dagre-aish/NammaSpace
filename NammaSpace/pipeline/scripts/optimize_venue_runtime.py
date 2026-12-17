import argparse, json, math, subprocess
from pathlib import Path
import numpy as np
from scipy import ndimage
import trimesh

ROOT = Path(__file__).resolve().parent.parent.parent
VENUES = ROOT / "viewer" / "public" / "venues"
WORK = ROOT / "pipeline" / "work"


def decimate_collision_glb(glb_path: Path, target_faces: int = 58000):
    mesh = trimesh.load(str(glb_path), force="mesh")
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    orig = len(mesh.faces)
    if orig <= target_faces:
        print(f"[OPT-GLB] Already lean ({orig:,} tris).")
        return mesh
    dec = None
    try:
        dec = mesh.simplify_quadric_decimation(face_count=target_faces)
    except Exception:
        try:
            dec = mesh.simplify_quadric_decimation(max(0.05, min(0.95, 1.0 - target_faces / orig)))
        except Exception as e:
            print(f"[OPT-GLB] Decimation skipped ({e}); keeping {orig:,} tris.")
            return mesh
    if dec is not None and len(dec.faces) > 2000:
        dec.export(str(glb_path))
        print(f"[OPT-GLB] Decimated {orig:,} -> {len(dec.faces):,} tris ({glb_path.stat().st_size/1e6:.2f} MB)")
        return dec
    return mesh


def bake_solid_navgrid(venue_dir: Path, mesh: trimesh.Trimesh):
    vj_p = venue_dir / "venue.json"
    vj = json.loads(vj_p.read_text(encoding="utf-8-sig")) if vj_p.exists() else {}
    ng_p = venue_dir / "nav_grid.json"
    old_ng = json.loads(ng_p.read_text(encoding="utf-8-sig")) if ng_p.exists() else {}
    floor_y = float(old_ng.get("floorY", vj.get("floor_height", 0.0)))

    ctrs, nrms = mesh.triangles_center, mesh.face_normals
    fl_idx = np.flatnonzero((ctrs[:, 1] >= floor_y - 0.45) & (ctrs[:, 1] <= floor_y + 0.65) & (np.abs(nrms[:, 1]) >= 0.55))
    wall_idx = np.flatnonzero((ctrs[:, 1] >= floor_y + 0.45) & (ctrs[:, 1] <= floor_y + 1.85) & (np.abs(nrms[:, 1]) < 0.55))

    lo_xz = np.min(mesh.vertices[:, [0, 2]], axis=0) - 0.5
    hi_xz = np.max(mesh.vertices[:, [0, 2]], axis=0) + 0.5
    cell = max(0.10, float(np.max(hi_xz - lo_xz) / 140.0))
    gw = int(math.ceil((hi_xz[0] - lo_xz[0]) / cell))
    gh = int(math.ceil((hi_xz[1] - lo_xz[1]) / cell))

    walk, wall = np.zeros((gh, gw), dtype=bool), np.zeros((gh, gw), dtype=bool)
    if len(fl_idx):
        pts, _ = trimesh.sample.sample_surface(mesh.submesh([fl_idx], append=True), 220000)
        walk[np.clip(((pts[:, 2] - lo_xz[1]) / cell).astype(int), 0, gh - 1),
             np.clip(((pts[:, 0] - lo_xz[0]) / cell).astype(int), 0, gw - 1)] = True
        walk = ndimage.binary_closing(walk, iterations=1)
    if len(wall_idx):
        pts, _ = trimesh.sample.sample_surface(mesh.submesh([wall_idx], append=True), 220000)
        wall[np.clip(((pts[:, 2] - lo_xz[1]) / cell).astype(int), 0, gh - 1),
             np.clip(((pts[:, 0] - lo_xz[0]) / cell).astype(int), 0, gw - 1)] = True

    grid = np.where(walk & (~wall), 0, 1).astype(np.uint8)
    for wz in vj.get("water_zones", []) or []:
        x0 = int(np.clip((wz["min_x"] - lo_xz[0]) / cell, 0, gw - 1))
        x1 = int(np.clip((wz["max_x"] - lo_xz[0]) / cell, 0, gw - 1))
        z0 = int(np.clip((wz["min_z"] - lo_xz[1]) / cell, 0, gh - 1))
        z1 = int(np.clip((wz["max_z"] - lo_xz[1]) / cell, 0, gh - 1))
        grid[min(z0, z1):max(z0, z1) + 1, min(x0, x1):max(x0, x1) + 1] = 1

    ng_p.write_text(json.dumps({
        "cellSize": round(cell, 4), "originX": round(float(lo_xz[0]), 4), "originZ": round(float(lo_xz[1]), 4),
        "floorY": round(floor_y, 4), "width": gw, "height": gh, "agentRadius": 0.16, "cells": grid.flatten().tolist(),
    }), encoding="utf-8")
    print(f"[OPT-NAV] Solid Floor Map: {gw}x{gh}, cell={cell:.3f}m, walkable={100.0*np.mean(grid==0):.1f}%")


def build_fast_sog_tier(room: str):
    venue_dir = VENUES / room
    vj_p = venue_dir / "venue.json"
    cleaned_ply = WORK / room / "out" / "cleaned.ply"
    if not (vj_p.exists() and cleaned_ply.exists()):
        return
    vj = json.loads(vj_p.read_text(encoding="utf-8-sig"))
    rot, scale, tr = vj.get("rotation"), vj.get("scale", 1.0), vj.get("translation")
    if rot is None or tr is None:
        return
    fast_sog = venue_dir / "scene.fast.sog"
    r_str, t_str = f"{rot[0]},{rot[1]},{rot[2]}", f"{tr[0]},{tr[1]},{tr[2]}"
    subprocess.run(
        f'splat-transform -w -g 0 --sog-version 2 "{cleaned_ply}" -N -r {r_str} -s {scale} -t {t_str} -H 2 -m "{fast_sog}"',
        shell=True, check=True,
    )
    vj["sog_fast_file"] = "scene.fast.sog"
    vj_p.write_text(json.dumps(vj, indent=2), encoding="utf-8")
    print(f"[OPT-SOG] Exported smooth SH2 tier: {fast_sog.name} ({fast_sog.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--room", required=True)
    ap.add_argument("--target-faces", type=int, default=58000)
    ap.add_argument("--fast-tier", action="store_true")
    args = ap.parse_args()
    vdir = VENUES / args.room
    mesh = decimate_collision_glb(vdir / "scene.collision.glb", args.target_faces)
    bake_solid_navgrid(vdir, mesh)
    if args.fast_tier:
        build_fast_sog_tier(args.room)