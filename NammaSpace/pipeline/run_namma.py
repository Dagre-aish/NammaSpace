import argparse
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "pipeline" / "scripts"
sys.path.insert(0, str(ROOT / "pipeline"))
_COLMAP_HELP_CACHE: dict[str, str] = {}


def setup_runtime_paths():
    extra_dirs = [
        str(ROOT / "tools" / "colmap" / "bin"),
        str(ROOT / "tools" / "brush"),
    ]
    qt_plugins = ROOT / "tools" / "colmap" / "plugins"
    if qt_plugins.exists() and "QT_PLUGIN_PATH" not in os.environ:
        os.environ["QT_PLUGIN_PATH"] = str(qt_plugins)
    try:
        res = subprocess.run("npm prefix -g", shell=True, capture_output=True, text=True)
        if res.stdout.strip():
            extra_dirs.append(res.stdout.strip())
    except Exception:
        pass

    try:
        import torch
        tlib = Path(torch.__file__).resolve().parent / "lib"
        if tlib.exists():
            extra_dirs.append(str(tlib))
        nvidia_dir = Path(torch.__file__).resolve().parent.parent / "nvidia"
        if nvidia_dir.exists():
            for b in nvidia_dir.glob("*/bin"):
                extra_dirs.append(str(b))
    except Exception:
        pass

    cuda_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
    if cuda_root.exists():
        for ver in sorted(cuda_root.glob("v12.*"), reverse=True):
            b = ver / "bin"
            if b.exists():
                extra_dirs.append(str(b))

    cur_path = os.environ.get("PATH", "")
    prepend = [d for d in extra_dirs if d and d not in cur_path]
    if prepend:
        os.environ["PATH"] = os.pathsep.join(prepend) + os.pathsep + cur_path


def colmap_help(subcmd: str) -> str:
    if subcmd not in _COLMAP_HELP_CACHE:
        try:
            r = subprocess.run(["colmap", subcmd, "--help"], capture_output=True, text=True, timeout=15)
            _COLMAP_HELP_CACHE[subcmd] = (r.stdout or "") + "\n" + (r.stderr or "")
        except Exception:
            _COLMAP_HELP_CACHE[subcmd] = ""
    return _COLMAP_HELP_CACHE[subcmd]


def add_colmap_flag(cmd: list[str], subcmd: str, candidates: list[str], value: str):
    h = colmap_help(subcmd)
    for opt in candidates:
        if f"--{opt}" in h:
            cmd += [f"--{opt}", value]
            return opt
    return None


def run_step(title: str, cmd, capture: bool = False, fatal: bool = True):
    print(f"\n==================== {title} ====================", flush=True)
    t0 = time.perf_counter()
    res = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=capture, text=True)
    dt = time.perf_counter() - t0
    if capture:
        if res.stdout:
            print(res.stdout)
        if res.stderr:
            print(res.stderr)
    if res.returncode != 0:
        print(f"[{'FAIL' if fatal else 'WARN'}] {title} exited with code {res.returncode} after {dt:.1f}s", flush=True)
        if fatal:
            sys.exit(res.returncode)
        return False, dt, (res.stdout if capture else "") + "\n" + (res.stderr if capture else "")
    print(f"[DONE] {title} completed in {dt:.1f}s", flush=True)
    return True, dt, (res.stdout if capture else "") + "\n" + (res.stderr if capture else "")


def parse_colmap_qa(text: str):
    def grab(pattern):
        m = re.search(pattern, text, re.IGNORECASE)
        return float(m.group(1)) if m else None
    return {
        "registered_images": int(grab(r"Registered images:\s*(\d+)") or 0),
        "points_3d": int(grab(r"Points:\s*(\d+)") or 0),
        "mean_reprojection_error_px": grab(r"Mean reprojection error:\s*([0-9.eE+-]+)px"),
        "mean_track_length": grab(r"Mean track length:\s*([0-9.]+)"),
    }


def pick_best_sparse_model(sparse_root: Path):
    best_dir, best_qa = None, None
    cands = []
    if (sparse_root / "cameras.bin").exists() or (sparse_root / "cameras.txt").exists():
        cands.append(sparse_root)
    for sub in sorted(sparse_root.iterdir()) if sparse_root.exists() else []:
        if sub.is_dir() and ((sub / "cameras.bin").exists() or (sub / "cameras.txt").exists()):
            cands.append(sub)
    for cand in cands:
        ok, _, txt = run_step(f"[QA] Inspecting {cand.name}", ["colmap", "model_analyzer", "--path", str(cand)], capture=True, fatal=False)
        if not ok:
            continue
        qa = parse_colmap_qa(txt)
        if best_qa is None or qa["registered_images"] > best_qa["registered_images"]:
            best_dir, best_qa = cand, qa
        elif qa["registered_images"] == best_qa["registered_images"]:
            if (qa["mean_reprojection_error_px"] or 99.0) < (best_qa["mean_reprojection_error_px"] or 99.0):
                best_dir, best_qa = cand, qa
    return best_dir, best_qa


def audit_sog_quantization(voxel_json: Path):
    if not voxel_json.exists():
        return None
    try:
        data = json.loads(voxel_json.read_text(encoding="utf-8"))
        gb, sb = data.get("gridBounds", {}), data.get("sceneBounds", {})
        if not gb or not sb:
            return None
        def log_span(lo, hi):
            return max(math.copysign(math.log(1.0 + abs(hi)), hi) - math.copysign(math.log(1.0 + abs(lo)), lo), 1e-6)
        lg, ls = log_span(gb["min"][1], gb["max"][1]), log_span(sb["min"][1], sb["max"][1])
        return {
            "room_y_span_m": round(gb["max"][1] - gb["min"][1], 2),
            "sog_y_span_m": round(sb["max"][1] - sb["min"][1], 2),
            "y_step_at_4m_mm": round((5.0 * (ls / 65535.0)) * 1000.0, 3),
            "ideal_room_y_step_at_4m_mm": round((5.0 * (lg / 65535.0)) * 1000.0, 3),
            "y_precision_ratio": round(ls / lg, 2),
        }
    except Exception:
        return None




def build_clean_mesh_source_ply(src_ply: Path, out_ply: Path, work_dir: Path, rot_deg: list, scale: float, trans: list):
    """Pre-filters solid architectural splats (opacity >= 0.52, kNN-denoised, doorway-haze cleared) BEFORE voxelizing so splat-transform produces a crisp, smooth, non-spaghetti multi-room mesh."""
    import numpy as np
    from plyfile import PlyData, PlyElement
    from scipy.spatial import cKDTree

    with open(src_ply, "rb") as f:
        ply = PlyData.read(f, mmap=False)
    v = ply["vertex"].data
    op = 1.0 / (1.0 + np.exp(-np.clip(np.asarray(v["opacity"], dtype=np.float64), -20, 20)))
    xyz = np.column_stack([v["x"], v["y"], v["z"]]).astype(np.float64)

    rx, ry, rz = map(math.radians, rot_deg)
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    Rx = np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
    Ry = np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])
    Rz = np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]])
    R_lvl = (Rz @ Ry @ Rx) @ np.diag([-1.0, -1.0, 1.0])
    t_arr = np.asarray(trans, dtype=np.float64)
    pts_v = scale * (xyz @ R_lvl.T) + t_arr

    # Load cameras in viewer space to bound interior rooms cleanly
    sparse = work_dir / "undist" / "sparse"
    if not (sparse / "images.bin").exists():
        sparse = work_dir / "sparse" / "0"
    cams = []
    if (sparse / "images.bin").exists():
        with open(sparse / "images.bin", "rb") as f:
            for _ in range(struct.unpack("<Q", f.read(8))[0]):
                struct.unpack("<I", f.read(4))
                qw, qx, qy, qz = struct.unpack("<4d", f.read(32))
                tx, ty, tz = struct.unpack("<3d", f.read(24))
                struct.unpack("<I", f.read(4))
                while f.read(1) not in (b"\x00", b""): pass
                f.seek(struct.unpack("<Q", f.read(8))[0] * 24, 1)
                R = np.array([
                    [1-2*qy*qy-2*qz*qz, 2*qx*qy-2*qw*qz, 2*qx*qz+2*qw*qy],
                    [2*qx*qy+2*qw*qz, 1-2*qx*qx-2*qz*qz, 2*qy*qz-2*qw*qx],
                    [2*qx*qz-2*qw*qy, 2*qy*qz+2*qw*qx, 1-2*qx*qx-2*qy*qy],
                ])
                cams.append(scale * (R_lvl @ (-R.T @ np.array([tx, ty, tz]))) + t_arr)
    cams_v = np.asarray(cams, dtype=np.float64) if cams else np.zeros((0, 3))

    keep = op >= min(0.52, float(np.percentile(op, 85)))
    if len(cams_v) >= 3:
        cmin = cams_v.min(axis=0) - np.array([3.2, 0.3, 3.2])
        cmax = cams_v.max(axis=0) + np.array([3.2, 2.2, 3.2])
        keep &= np.all((pts_v >= cmin) & (pts_v <= cmax), axis=1)
        keep &= (pts_v[:, 1] >= -0.20) & (pts_v[:, 1] <= 3.15)
        # Clear stray mid-air fog directly around walked camera positions (0.40m torso cylinder)
        cand_i = np.where(keep & (pts_v[:, 1] >= 0.25) & (pts_v[:, 1] <= 1.90))[0]
        if len(cand_i) > 0:
            ct = cKDTree(cams_v[:, [0, 2]])
            dc, _ = ct.query(pts_v[cand_i][:, [0, 2]], k=1)
            keep[cand_i[dc < 0.36]] = False

    # Drop isolated floating splats (require >= 6 solid neighbors within 0.18m)
    solid_i = np.where(keep)[0]
    if len(solid_i) > 2000:
        tree = cKDTree(pts_v[solid_i])
        dists, _ = tree.query(pts_v[solid_i], k=7, workers=-1)
        keep[solid_i[dists[:, 6] > 0.20]] = False

    if int(np.sum(keep)) < 1000:
        keep = op >= min(0.35, float(np.percentile(op, 75)))
    PlyData([PlyElement.describe(v[keep], "vertex")], text=False).write(str(out_ply))
    print(f"[MESH-SRC] Solid architectural surface splats: {int(np.sum(keep)):,}/{len(v):,} (floaters & camera haze removed)")


def prune_tiny_glb_islands(glb_path: Path):
    """Drops only tiny disconnected floating islands (<100 faces) WITHOUT modifying/stretching any remaining architectural triangles."""
    import trimesh
    if not glb_path.exists():
        return
    m = trimesh.load(str(glb_path), force="mesh")
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate([g for g in m.geometry.values() if isinstance(g, trimesh.Trimesh)])
    if not isinstance(m, trimesh.Trimesh) or len(m.faces) == 0:
        return
    try:
        comps = [c for c in m.split(only_watertight=False) if len(c.faces) >= 100]
        if comps:
            clean = trimesh.util.concatenate(comps)
            clean.export(str(glb_path))
            print(f"[MESH-CLEAN] Pruned floating islands: {len(m.faces):,} -> {len(clean.faces):,} crisp smooth tris ({glb_path.stat().st_size/(1024**2):.2f} MB)")
    except Exception as e:
        print(f"[MESH-CLEAN] Kept original mesh ({e})")


def verify_sog_glb_alignment(sog_path: Path, glb_path: Path):
    import zipfile
    import numpy as np
    import trimesh
    from PIL import Image
    from scipy.spatial import cKDTree

    if not sog_path.exists() or not glb_path.exists():
        return [0.0, 0.0, round(math.pi, 6)], None
    try:
        with zipfile.ZipFile(sog_path, "r") as zf:
            meta = json.loads(zf.read("meta.json"))
            im_l = np.asarray(Image.open(zf.open("means_l.webp")).convert("RGB"), dtype=np.uint16)
            im_u = np.asarray(Image.open(zf.open("means_u.webp")).convert("RGB"), dtype=np.uint16)
        q = ((im_u << 8) | im_l).reshape(-1, 3).astype(np.float64) / 65535.0
        mins = np.asarray(meta["means"]["mins"], dtype=np.float64)
        maxs = np.asarray(meta["means"]["maxs"], dtype=np.float64)
        n = mins + q * (maxs - mins)
        pts = np.sign(n) * (np.exp(np.abs(n)) - 1.0)
        step = max(1, len(pts) // 20000)
        pts = pts[::step]

        m = trimesh.load(str(glb_path), force="mesh")
        if isinstance(m, trimesh.Scene):
            m = trimesh.util.concatenate([g for g in m.geometry.values() if isinstance(g, trimesh.Trimesh)])
        verts = np.asarray(m.vertices, dtype=np.float64)
        if len(verts) < 50:
            return [0.0, 0.0, round(math.pi, 6)], None
        tree = cKDTree(verts)

        cands = [
            ("Rz(180)", [0.0, 0.0, round(math.pi, 6)], np.array([-1.0, -1.0,  1.0])),
            ("Identity", [0.0, 0.0, 0.0],              np.array([ 1.0,  1.0,  1.0])),
            ("Rx(180)", [round(math.pi, 6), 0.0, 0.0], np.array([ 1.0, -1.0, -1.0])),
            ("Ry(180)", [0.0, round(math.pi, 6), 0.0], np.array([-1.0,  1.0, -1.0])),
        ]
        bmin, bmax = verts.min(axis=0) - 0.5, verts.max(axis=0) + 0.5
        best = None
        for name, euler, signs in cands:
            p_c = pts * signs
            in_b = np.all((p_c >= bmin) & (p_c <= bmax), axis=1)
            sub = p_c[in_b] if int(np.sum(in_b)) >= 200 else p_c
            d, _ = tree.query(sub, k=1)
            med_d = float(np.median(d))
            cov = float(np.mean(in_b))
            score = med_d - 0.35 * cov
            if best is None or score < best[0]:
                best = (score, name, euler, med_d, cov)
        _, name, euler, med_d, cov = best
        print(f"[ALIGN-VERIFY] 1:1 SOG<->GLB match: {name} | median_err={med_d*100:.1f}cm | in_bounds={cov*100:.1f}%")
        return euler, round(med_d, 4)
    except Exception as e:
        print(f"[ALIGN-VERIFY] Skipped ({e})")
        return [0.0, 0.0, round(math.pi, 6)], None

def read_glb_min_y(glb_path: Path):
    try:
        import numpy as np
        import trimesh
        m = trimesh.load(str(glb_path), force="mesh")
        if isinstance(m, trimesh.Scene):
            m = trimesh.util.concatenate([g for g in m.geometry.values() if isinstance(g, trimesh.Trimesh)])
        if isinstance(m, trimesh.Trimesh) and len(m.faces) > 0:
            up_faces = m.face_normals[:, 1] > 0.82
            if np.any(up_faces):
                fy = m.triangles_center[up_faces, 1]
                near_zero = fy[(fy >= -0.45) & (fy <= 0.45)]
                if len(near_zero) >= 25:
                    return round(float(np.percentile(near_zero, 20)), 3)
    except Exception:
        pass
    return 0.0


def count_images(folder: Path):
    if not folder.exists():
        return 0
    return sum(1 for f in os.listdir(folder) if os.path.splitext(f)[1].lower() in {".jpg", ".jpeg", ".png"})


def find_lichtfeld_exe() -> str | None:
    for cand in (
        Path(r"C:\tools\lichtfeld\bin\LichtFeld-Studio.exe"),
        Path(r"C:\tools\lichtfeld\LichtFeld-Studio.exe"),
    ):
        if cand.exists():
            return str(cand)
    return shutil.which("LichtFeld-Studio.exe") or shutil.which("LichtFeld-Studio")


def get_brush_help():
    try:
        res = subprocess.run(["brush_app.exe", "--help"], capture_output=True, text=True, timeout=15)
        return (res.stdout or "") + (res.stderr or "")
    except Exception:
        return ""


def main():
    p = argparse.ArgumentParser(description="Namma Space v5 Ultra Photoreal Pipeline")
    p.add_argument("--room", required=True)
    p.add_argument("--video", default="", help="Path to raw video (.mp4/.mov/.mkv) or folder of photos")
    p.add_argument("--profile", choices=["smoke", "check", "fast", "finals", "max", "ultra"], default="ultra")
    p.add_argument("--max-splats", type=int, default=0, help="Override MCMC --max-cap (e.g. 8000000 for RTX 4090 max run)")
    p.add_argument("--steps", type=int, default=0, help="Override training iterations (e.g. 50000)")
    p.add_argument("--all-frames", action="store_true", help="Keep 100%% of undistorted DSLR frames (skip 950-frame cut & blur drop)")
    p.add_argument("--bilateral-grid", action="store_true", help="Enable LichtFeld bilateral grid appearance filtering")
    p.add_argument("--seed-planes", action="store_true", help="Inject dense floor & ceiling anchor points into points3D.bin before training")
    p.add_argument("--target-frames", type=int, default=0)
    p.add_argument("--max-res", type=int, default=3840)
    p.add_argument("--camera-model", choices=["SIMPLE_RADIAL", "OPENCV"], default="SIMPLE_RADIAL")
    p.add_argument("--people-mode", choices=["mask", "quarantine", "skip"], default="mask")
    p.add_argument("--no-blur-pii", action="store_true")
    p.add_argument("--tag-size", type=float, default=0.20)
    p.add_argument("--capsule", default="0.85,0.12")
    p.add_argument("--base-url", default="http://localhost:5173")
    p.add_argument("--auto-fallback", action="store_true")
    p.add_argument("--eval", action="store_true")
    p.add_argument("--skip-poi-auto", action="store_true")
    p.add_argument("--sam2", action="store_true")
    p.add_argument("--florence2", action="store_true")
    p.add_argument("--skip-viewer", action="store_true")
    p.add_argument("--rebuild-sfm", action="store_true")
    p.add_argument("--retrain", action="store_true")
    p.add_argument("--trainer", choices=["auto", "lichtfeld", "brush"], default="auto",
                   help="3DGS trainer: auto (LichtFeld PPISP+Mip+MCMC with Brush fallback), lichtfeld, or brush")
    p.add_argument("--export-only", action="store_true")
    args = p.parse_args()

    setup_runtime_paths()
    t_all = time.perf_counter()

    profiles = {
        "smoke":  {"max_splats": 350000,  "steps": 3500,  "sh": 2, "refine": 80,  "growth_grad": "0.00003",  "growth_frac": "0.22", "ssim": "0.20", "min_op": "0.008", "sift_feats": "8192",  "export_every": "3500"},
        "check":  {"max_splats": 600000,  "steps": 7000,  "sh": 2, "refine": 150, "growth_grad": "0.00004",  "growth_frac": "0.10", "ssim": "0.20", "min_op": "0.010", "sift_feats": "16384", "export_every": "7000"},
        "fast":   {"max_splats": 1800000, "steps": 25000, "sh": 2, "refine": 200, "growth_grad": "0.00004",  "growth_frac": "0.10", "ssim": "0.20", "min_op": "0.012", "sift_feats": "12288", "export_every": "12500"},
        "demo": {"max_splats": 1800000, "steps": 28000, "sh": 1, "refine": 200, "growth_grad": "0.000035", "growth_frac": "0.12", "ssim": "0.20", "min_op": "0.015", "sift_feats": "12288", "export_every": "14000"},
        "finals": {"max_splats": 2800000, "steps": 40000, "sh": 3, "refine": 200, "growth_grad": "0.00003",  "growth_frac": "0.12", "ssim": "0.20", "min_op": "0.006", "sift_feats": "16384", "export_every": "10000"},
        "max":    {"max_splats": 3800000, "steps": 50000, "sh": 3, "refine": 200, "growth_grad": "0.000028", "growth_frac": "0.13", "ssim": "0.20", "min_op": "0.005", "sift_feats": "16384", "export_every": "12500"},
        "ultra":  {"max_splats": 5000000, "steps": 60000, "sh": 3, "refine": 200, "growth_grad": "0.000025", "growth_frac": "0.14", "ssim": "0.20", "min_op": "0.004", "sift_feats": "16384", "export_every": "15000"},
    }
    cfg = profiles[args.profile]

    work = ROOT / "pipeline" / "work" / args.room
    img_dir = work / "images"
    colmap_masks = work / "colmap_masks"
    quarantine_dir = work / "removed_people"
    db_path = work / "db.db"
    sparse_dir = work / "sparse"
    undist_dir = work / "undist"
    out_dir = work / "out"
    venue_dir = ROOT / "viewer" / "public" / "venues" / args.room

    if not args.export_only:
        if args.rebuild_sfm:
            for stale in [db_path, work / "db_aliked.db"]:
                stale.unlink(missing_ok=True)
            for d in [sparse_dir, work / "sparse_glomap", work / "sparse_aliked", undist_dir, out_dir]:
                shutil.rmtree(d, ignore_errors=True)
        elif args.retrain:
            for d in [undist_dir, out_dir]:
                shutil.rmtree(d, ignore_errors=True)

    for d in [img_dir, sparse_dir, out_dir, venue_dir]:
        d.mkdir(parents=True, exist_ok=True)

    timings = {}

    # 1. Keyframe Extraction
    if (not args.export_only) and count_images(img_dir) == 0:
        vid = Path(args.video) if args.video else None
        if not vid or not vid.exists():
            for ext in ["mp4", "mov", "mkv", "MP4", "MOV"]:
                cand = ROOT / "pipeline" / "raw_videos" / f"{args.room}.{ext}"
                if cand.exists():
                    vid = cand
                    break
        if not vid or not vid.exists():
            print(f"[FAIL] Provide --video <path> or place video in {ROOT / 'pipeline' / 'raw_videos'}")
            sys.exit(1)
        _, timings["extract_s"], _ = run_step(
            "[1/9] 3x3 Sharpness Keyframe Extraction",
            [sys.executable, str(SCRIPTS / "smart_extract.py"), str(vid), str(img_dir),
             "--min-frames", str(120 if args.target_frames <= 0 else min(200, args.target_frames)), "--max-frames", str(args.target_frames), "--max-res", str(args.max_res)],
        )

    raw_frames = count_images(img_dir)

    # 2. Person Masking / Privacy
    use_colmap_masks = False
    if (not args.export_only) and args.people_mode != "skip" and not (work / ".privacy_done").exists():
        cmd = [sys.executable, str(SCRIPTS / "clean_people_and_privacy.py"), str(img_dir), "--mode", args.people_mode]
        if args.people_mode == "mask":
            cmd += ["--colmap-masks", str(colmap_masks)]
            use_colmap_masks = True
        else:
            cmd += ["--quarantine-dir", str(quarantine_dir)]
        if not args.no_blur_pii:
            cmd.append("--blur-pii")
        if args.sam2:
            cmd.append("--sam2")
        _, timings["privacy_s"], _ = run_step("[2/9] YOLO11m-seg / SAM2.1 Person Masking", cmd)
        (work / ".privacy_done").write_text(args.people_mode, encoding="utf-8")
    elif args.people_mode == "mask" and colmap_masks.exists():
        use_colmap_masks = True

    active_frames = count_images(img_dir)

    # 3. Pure CUDA COLMAP SfM (16K SIFT + Guided Matching + Locked Principal Point)
    has_sparse = any((sub / "cameras.bin").exists() or (sub / "cameras.txt").exists() for sub in sparse_dir.iterdir() if sub.is_dir())
    matcher_used = "exhaustive" if active_frames <= 550 else "sequential"
    if (not args.export_only) and (not has_sparse):
        db_path.unlink(missing_ok=True)
        feat_cmd = [
            "colmap", "feature_extractor",
            "--database_path", str(db_path),
            "--image_path", str(img_dir),
            "--ImageReader.single_camera", "1",
            "--ImageReader.camera_model", args.camera_model,
        ]
        add_colmap_flag(feat_cmd, "feature_extractor", ["FeatureExtraction.use_gpu", "SiftExtraction.use_gpu"], "1")
        add_colmap_flag(feat_cmd, "feature_extractor", ["SiftExtraction.max_num_features", "FeatureExtraction.max_num_features"], cfg["sift_feats"])
        if use_colmap_masks and colmap_masks.exists():
            feat_cmd += ["--ImageReader.mask_path", str(colmap_masks)]
        _, t1, _ = run_step(f"[3a/9] COLMAP CUDA Feature Extraction ({args.camera_model}, {cfg['sift_feats']} feats)", feat_cmd)

        if matcher_used == "exhaustive":
            m_cmd = ["colmap", "exhaustive_matcher", "--database_path", str(db_path)]
            add_colmap_flag(m_cmd, "exhaustive_matcher", ["FeatureMatching.use_gpu", "SiftMatching.use_gpu"], "1")
            add_colmap_flag(m_cmd, "exhaustive_matcher", ["FeatureMatching.guided_matching", "SiftMatching.guided_matching"], "1")
        else:
            m_cmd = ["colmap", "sequential_matcher", "--database_path", str(db_path), "--SequentialMatching.overlap", "25"]
            add_colmap_flag(m_cmd, "sequential_matcher", ["FeatureMatching.use_gpu", "SiftMatching.use_gpu"], "1")
            add_colmap_flag(m_cmd, "sequential_matcher", ["FeatureMatching.guided_matching", "SiftMatching.guided_matching"], "1")
        _, t2, _ = run_step(f"[3b/9] COLMAP CUDA Guided Matching ({matcher_used}, {active_frames} frames)", m_cmd)

        map_cmd = ["colmap", "mapper", "--database_path", str(db_path), "--image_path", str(img_dir), "--output_path", str(sparse_dir)]
        add_colmap_flag(map_cmd, "mapper", ["Mapper.ba_refine_extra_params"], "1")
        _, t3, _ = run_step("[3c/9] COLMAP Incremental Mapper", map_cmd)
        timings["sfm_s"] = round(t1 + t2 + t3, 1)

    # 4. QA Gate + Safe GLOMAP Fallback + Mandatory Sanitizer & Hard Pre-Training SFM Gate
    best_sparse_dir, qa = pick_best_sparse_model(sparse_dir)
    if best_sparse_dir is None and (undist_dir / "sparse").exists():
        best_sparse_dir, qa = pick_best_sparse_model(undist_dir / "sparse")
    if qa is None:
        qa = {"registered_images": 0, "points_3d": 0, "mean_reprojection_error_px": None, "mean_track_length": None}

    denom = active_frames or count_images(undist_dir / "images") or qa["registered_images"] or 1
    reg_pct = min(100.0, round((qa["registered_images"] / denom) * 100.0, 2))
    qa["registration_pct"] = reg_pct

    if (not args.export_only) and args.auto_fallback and (reg_pct < 90.0 or (qa["mean_reprojection_error_px"] or 0) > 1.15):
        if db_path.exists():
            glomap_dir = work / "sparse_glomap"
            shutil.rmtree(glomap_dir, ignore_errors=True)
            glomap_dir.mkdir(parents=True, exist_ok=True)
            ok_g, _, _ = run_step(
                "[4a/9] Fallback: COLMAP Global Mapper (GLOMAP)",
                ["colmap", "global_mapper", "--database_path", str(db_path), "--image_path", str(img_dir), "--output_path", str(glomap_dir)],
                fatal=False,
            )
            if ok_g:
                from scripts.sanitize_sparse import inspect_bin_metrics
                g_dir, g_qa = pick_best_sparse_model(glomap_dir)
                g_m = inspect_bin_metrics(g_dir) if g_dir else None
                g_sane = bool(g_m and g_m["max_span"] < max(220.0 * max(g_m["med_step"], 0.05), 100.0) and g_m["med_err"] < 1.35)
                if g_dir and g_qa and g_sane and g_qa["registered_images"] > qa["registered_images"]:
                    best_sparse_dir, qa = g_dir, g_qa
                    qa["registration_pct"] = min(100.0, round((qa["registered_images"] / denom) * 100.0, 2))
                    print(f"[OK] Adopted sane GLOMAP model: {qa['registered_images']}/{denom}")

    if (not args.export_only) and best_sparse_dir is not None and best_sparse_dir.resolve() != (sparse_dir / "0").resolve():
        target0 = sparse_dir / "0"
        shutil.rmtree(target0, ignore_errors=True)
        shutil.copytree(best_sparse_dir, target0)
        best_sparse_dir = target0

    if (not args.export_only) and best_sparse_dir is not None and not (best_sparse_dir / ".sanitized_ok").exists():
        run_step(
            "[4e/9] Sparse Outlier Sanitizer + Locked BA + Hard Pre-Training SFM Gate",
            [sys.executable, str(SCRIPTS / "sanitize_sparse.py"), str(best_sparse_dir), "2.5"],
            fatal=True,
        )
        _, qa = pick_best_sparse_model(best_sparse_dir)
        qa["registration_pct"] = min(100.0, round((qa["registered_images"] / denom) * 100.0, 2))
        (best_sparse_dir / ".sanitized_ok").write_text("ok", encoding="utf-8")

    # 5. Native-Res PINHOLE Undistortion + 1:1 Brush Masks (Exposure Equalization Permanently OFF)
    if (not args.export_only) and not (undist_dir / "sparse" / "cameras.bin").exists():
        undist_cmd = [
            "colmap", "image_undistorter",
            "--image_path", str(img_dir),
            "--input_path", str(best_sparse_dir),
            "--output_path", str(undist_dir),
            "--output_type", "COLMAP",
        ]
        add_colmap_flag(undist_cmd, "image_undistorter", ["max_image_size"], str(args.max_res))
        _sp0 = (sparse_dir / "0") if (sparse_dir / "0" / "images.bin").exists() else sparse_dir
        _scr = Path(__file__).resolve().parent / "scripts"
        _wdir = _sp0.parent.parent if _sp0.name == "0" else _sp0.parent
        if (_sp0 / "images.bin").exists() and (_scr / "pose_hygiene.py").exists():
            run_step(
                "[4f/9] Pose Hygiene & Visual SfM Floorplan Check",
                [sys.executable, str(_scr / "pose_hygiene.py"), str(_sp0), "--prune"],
            )
            if (_scr / "check_sfm_visual.py").exists():
                run_step(
                    "[4g/9] Rendering Top-Down SfM Floorplan (sfm_topdown.png)",
                    [sys.executable, str(_scr / "check_sfm_visual.py"), str(_sp0), str(_wdir / "sfm_topdown.png")],
                )

        _, timings["undist_s"], _ = run_step(
            "[5/9] COLMAP Native-Res PINHOLE Undistortion",
            undist_cmd,
        )

    if (not args.export_only) and args.people_mode == "mask" and not (undist_dir / "masks").exists():
        run_step(
            "[5b/9] Generating 1:1 PINHOLE Brush Masks",
            [sys.executable, str(SCRIPTS / "clean_people_and_privacy.py"), str(undist_dir / "images"),
             "--mode", "mask", "--brush-masks", str(undist_dir / "masks"), *(["--sam2"] if args.sam2 else [])],
        )

    # 6. Lighting-Proof 3DGS Training (LichtFeld-Studio CUDA MCMC + PPISP + Mip-Splatting, or Brush fallback)
    if not args.export_only:
        if args.seed_planes and (undist_dir / "sparse" / "points3D.bin").exists() and not (undist_dir / "sparse" / ".planes_seeded").exists():
            run_step(
                "[5a/9] Injecting Floor & Ceiling Anchor Points (prevents blank ceiling vortices)",
                [sys.executable, str(SCRIPTS / "seed_floor_ceiling.py"), str(undist_dir / "sparse")],
            )
            (undist_dir / "sparse" / ".planes_seeded").write_text("ok", encoding="utf-8")
        lf_exe = find_lichtfeld_exe()
        use_lf = (args.trainer == "lichtfeld") or (args.trainer == "auto" and lf_exe is not None)
        lf_ok = False
        if use_lf:
            if not lf_exe:
                raise RuntimeError("LichtFeld-Studio.exe not found in C:\\tools\\lichtfeld\\bin")
            for old_p in out_dir.rglob("*.ply"):
                if old_p.name not in ("edited.ply",):
                    try:
                        old_p.unlink()
                    except OSError:
                        pass
            n_undist_imgs = len(list((undist_dir / "images").rglob("*.*"))) if (undist_dir / "images").exists() else 0
            if n_undist_imgs == 0:
                raise RuntimeError(f"Stage 5 produced 0 undistorted images in {undist_dir / 'images'} (stale/mismatched sparse/0 vs work/images). Delete work/{args.room}/sparse and re-run.")
            # Auto-prepare MCMC-optimal dataset on mega-scans (>1,100 frames or >600K SfM pts) so MCMC has 85%+ growth headroom
            train_dir = undist_dir
            p3_size = (undist_dir / "sparse" / "points3D.bin").stat().st_size if (undist_dir / "sparse" / "points3D.bin").exists() else 0
            if (not args.all_frames) and (n_undist_imgs > 1100 or p3_size > 40_000_000):
                train_dir = work / "undist_lf"
                run_step(
                    "[5c/9] Preparing MCMC-Optimal Training View (~950 frames, 450K init pts)",
                    [sys.executable, str(SCRIPTS / "prep_lichtfeld_dataset.py"), str(undist_dir), str(train_dir), "950", "450000"],
                )
            n_train_imgs = len(list((train_dir / "images").glob("*"))) if (train_dir / "images").exists() else n_undist_imgs
            if not args.all_frames:
                sharp_dir = work / "undist_sharp"
                run_step(
                    "[5b/9] Pre-Training Severe-Blur Frame Filter",
                    [sys.executable, str(SCRIPTS / "filter_blurry_colmap.py"), str(train_dir), str(sharp_dir)],
                )
                if (sharp_dir / "sparse" / "images.bin").exists():
                    train_dir = sharp_dir
                    n_train_imgs = count_images(train_dir / "images")
            else:
                print(f"[ALL-FRAMES] Keeping 100% of {n_train_imgs} sharp DSLR frames (no frame subsampling or ceiling blur drop)")
            # Scene-adaptive MCMC splat budget (auto-scales to building size & SfM complexity; no rigid profile cap)
            import struct as _st
            _p3 = train_dir / "sparse" / "points3D.bin"
            _n_sfm = _st.unpack("<Q", _p3.read_bytes()[:8])[0] if _p3.exists() and _p3.stat().st_size >= 8 else 100_000
            _auto_raw = int(_n_sfm * 8 + n_train_imgs * 2400)
            if args.max_splats > 0:
                lf_cap = int(args.max_splats)
                print(f"[MAX-SPLATS] Manual uncapped MCMC budget: {lf_cap:,} splats (from {n_train_imgs} frames, {_n_sfm:,} SfM pts)")
            else:
                lf_cap = int(round(max(750_000, min(3_500_000, _auto_raw)) / 50_000) * 50_000)
                print(f"[AUTO-SPLATS] Scene-adaptive MCMC budget: {lf_cap:,} splats (from {n_train_imgs} sharp frames, {_n_sfm:,} SfM pts)")
            lf_iters = int(args.steps) if args.steps > 0 else (35000 if args.profile == "ultra" else (30000 if args.profile in ("max", "finals") else int(cfg["steps"])))
            lf_max_w = min(int(args.max_res), 2048) if n_train_imgs > 600 else min(int(args.max_res), 2560)
            tile_mode = "4" if lf_cap >= 2_500_000 else "2"
            lf_cmd = [
                lf_exe,
                "--data-path", str(train_dir),
                "--output-path", str(out_dir),
                "--iter", str(lf_iters),
                "--max-cap", str(lf_cap),
                "--strategy", "mcmc",
                "--sh-degree", str(cfg["sh"]),
                "--tile-mode", tile_mode,
                "--ppisp",
                "--min-opacity", "0.005",
                "--max-width", str(lf_max_w),
                "--use_cpu_cache", "0" if n_train_imgs > 500 else "1",
                "--use_fs_cache", "0" if n_train_imgs > 500 else "1",
            ]
            if getattr(args, "bilateral_grid", False):
                lf_cmd = [x for x in lf_cmd if x != "--ppisp"] + ["--bilateral-grid"]
            if args.people_mode == "mask" and (train_dir / "masks").exists() and any((train_dir / "masks").iterdir()):
                lf_cmd += ["--mask-mode", "ignore"]
            if args.eval:
                lf_cmd += ["--eval", "--test-every", "8"]
            if args.skip_viewer:
                lf_cmd.append("--headless")
            else:
                lf_cmd += ["--train", "--no-splash"]
            try:
                _, timings["train_s"], _ = run_step(
                    f"[6/9] LichtFeld CUDA MCMC + PPISP ({args.profile}: {lf_cap:,} splats, {lf_iters} steps, SH{cfg['sh']}, {lf_max_w}px, tile={tile_mode})",
                    lf_cmd,
                )
                lf_ok = any(p.name not in ("cleaned.ply", "edited.ply") for p in out_dir.rglob("*.ply"))
            except SystemExit:
                fallback_caps = [c for c in (6_000_000, 5_000_000, 4_000_000) if c < lf_cap]
                if fallback_caps:
                    lf_ok = False
                    ci = lf_cmd.index("--max-cap") + 1
                    for safe_cap in fallback_caps:
                        print(f"[AUTO-RECOVER] Previous cap hit CUDA/tile limit ? retrying cleanly at {safe_cap:,} splats (tile=4)...")
                        for stale in out_dir.glob("*.ply"):
                            stale.unlink(missing_ok=True)
                        lf_cmd[ci] = str(safe_cap)
                        try:
                            _, timings["train_s"], _ = run_step(
                                f"[6/9] LichtFeld CUDA MCMC + PPISP (auto-safe: {safe_cap:,} splats, {lf_iters} steps, SH{cfg['sh']}, {lf_max_w}px, tile={tile_mode})",
                                lf_cmd,
                            )
                            lf_ok = any(p.name not in ("cleaned.ply", "edited.ply") for p in out_dir.rglob("*.ply"))
                            if lf_ok:
                                break
                        except SystemExit:
                            continue
                    if not lf_ok and args.trainer == "lichtfeld":
                        raise
                elif args.trainer == "lichtfeld":
                    raise
                else:
                    print("[WARN] LichtFeld-Studio exited with error; falling back automatically to Brush MCMC...")
                    lf_ok = False

        if not lf_ok:
            b_splats = int(args.max_splats) if args.max_splats > 0 else int(cfg["max_splats"])
            b_steps = int(args.steps) if args.steps > 0 else int(cfg["steps"])
            growth_stop = int(round(b_steps * 0.62))
            brush_help = get_brush_help()
            brush_cmd = [
                "brush_app.exe", str(undist_dir),
                "--max-splats", str(b_splats),
                "--total-steps", str(b_steps),
                "--refine-every", str(cfg["refine"]),
                "--growth-stop-iter", str(growth_stop),
                "--growth-grad-threshold", cfg["growth_grad"],
                "--growth-select-fraction", cfg["growth_frac"],
                "--ssim-weight", cfg["ssim"],
                "--sh-degree", str(cfg["sh"]),
                "--export-every", str(min(int(cfg["export_every"]), b_steps)),
                "--export-path", str(out_dir),
                "--max-resolution", str(args.max_res),
            ]
            if args.eval and "--eval-every" in brush_help:
                brush_cmd += ["--eval-every", "10000"]
                if "--eval-split-every" in brush_help:
                    brush_cmd += ["--eval-split-every", "8"]
            if not args.skip_viewer:
                brush_cmd.append("--with-viewer")
            _, timings["train_s"], _ = run_step(
                f"[6/9] Brush MCMC Training ({args.profile}: {b_splats:,} splats, {b_steps} steps, SH{cfg['sh']})",
                brush_cmd,
            )

    # 7. Hole-Proof Clean + Metric Calibration
    edited = out_dir / "edited.ply"
    if edited.exists():
        src_ply = edited
    else:
        exports = sorted(
            [x for x in out_dir.rglob("*.ply") if x.name not in ("cleaned.ply", "edited.ply", "mesh_solid.ply")],
            key=lambda x: x.stat().st_mtime,
            reverse=True,
        )
        if not exports:
            print(f"[FAIL] No trained .ply found in {out_dir}")
            sys.exit(1)
        clean_ply = out_dir / "cleaned.ply"
        _, timings["clean_s"], _ = run_step(
            "[7a/9] Hole-Proof Anti-Fog Clean (SH3 & Interior Preserved)",
            [sys.executable, str(SCRIPTS / "clean_splats.py"), str(exports[0]), str(clean_ply), cfg["min_op"], str(work)],
        )
        src_ply = clean_ply

    _, _, def_out = run_step(
        "[7b/9] Metric Leveling & Eye-Height Calibration",
        [sys.executable, str(SCRIPTS / "compute_defaults.py"), str(work), str(src_ply), "--tag-size", str(args.tag_size)],
        capture=True,
    )
    defaults = json.loads(def_out.strip().splitlines()[-1])
    scale = float(defaults["auto_scale"])
    rot_str = ",".join(str(x) for x in defaults["rotation_deg"])
    trn_str = ",".join(str(x) for x in defaults["translation"])
    seed_str = ",".join(str(x) for x in defaults["seed_position"])

    # 8. Hole-Free Visual SOG v2 (NO --filter-cluster) + Collision GLB (WITH --filter-cluster) + NavGrid
    sog_out = venue_dir / "scene.sog"
    _, timings["sog_s"], _ = run_step(
        f"[8a/9] Exporting Hole-Free Photoreal SOG v2 (SH{cfg['sh']})",
        f'splat-transform -w -g 0 --sog-version 2 "{src_ply}" -N -r {rot_str} -s {scale} -t {trn_str} -H {cfg["sh"]} -m "{sog_out}"',
    )
    mob_sog = venue_dir / "scene.mobile.sog"
    run_step(
        "[8a-MOB/9] Exporting Mobile-Safe 650K SH0 SOG",
        f'splat-transform -w -g 0 "{src_ply}" -N -r {rot_str} -s {scale} -t {trn_str} -d 650000 --filter-harmonics 0 "{mob_sog}"',
        fatal=False,
    )

    voxel_out = work / "scene.voxel.json"
    glb_src = work / "scene.collision.glb"
    mesh_ply = out_dir / "mesh_solid.ply"
    build_clean_mesh_source_ply(src_ply, mesh_ply, work, defaults["rotation_deg"], scale, defaults["translation"])

    st_help = subprocess.run("splat-transform --help", shell=True, capture_output=True, text=True).stdout or ""
    res_flag = ""
    for cand_f in ("--voxel-resolution", "--voxel-size"):
        if cand_f in st_help:
            res_flag = f"{cand_f} 0.15 "
            break
    op_flag = "--voxel-opacity 0.40 " if "--voxel-opacity" in st_help else ""
    cmd_glb = f'splat-transform -w -g 0 "{mesh_ply}" -N -r {rot_str} -s {scale} -t {trn_str} {res_flag}{op_flag}--collision-mesh smooth "{voxel_out}"'
    _, timings["glb_s"], _ = run_step("[8b/9] Building Crisp Architectural Multi-Room Collision Mesh", cmd_glb)

    glb_dst = venue_dir / "scene.collision.glb"
    true_floor_y = 0.0
    if glb_src.exists():
        shutil.copy2(glb_src, glb_dst)
        prune_tiny_glb_islands(glb_dst)
        true_floor_y = read_glb_min_y(glb_dst)
    chosen_seed = (defaults.get("seed_candidates") or [defaults["seed_position"]])[0]

    sog_rot_euler, align_err_m = verify_sog_glb_alignment(sog_out, glb_dst)
    quant_audit = audit_sog_quantization(voxel_out)
    seed_arr = chosen_seed
    venue_json = {
        "id": args.room,
        "name": args.room.replace("_", " ").upper(),
        "scale": scale,
        "scale_source": defaults["scale_source"],
        "rotation": defaults["rotation_deg"],
        "translation": defaults["translation"],
        "sog_rotation_euler": sog_rot_euler,
        "sog_glb_align_err_m": align_err_m,
        "floor_height": true_floor_y,
        "seed_position": seed_arr,
        "start_pose": {"position": [seed_arr[0], round(true_floor_y + 1.50, 3), seed_arr[2]], "yaw": 0},
        "ar_origin": {"poi_id": None, "position": [seed_arr[0], true_floor_y, seed_arr[2]], "yaw": 0},
    }
    (venue_dir / "venue.json").write_text(json.dumps(venue_json, indent=2), encoding="utf-8")
    if not (venue_dir / "pois.json").exists():
        (venue_dir / "pois.json").write_text("[]", encoding="utf-8")

    venues_root = ROOT / "viewer" / "public" / "venues"
    manifest = []
    for d in sorted(venues_root.iterdir(), key=lambda x: x.name != args.room):
        if d.is_dir() and (d / "scene.sog").exists() and (d / "venue.json").exists():
            v = json.loads((d / "venue.json").read_text(encoding="utf-8-sig"))
            manifest.append({"id": d.name, "name": v.get("name", d.name.upper())})
    (venues_root / "venues.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    run_step(
        "[8b+/9] Architectural Collision Mesh Refinement & Floor Seal",
        [
            sys.executable, str(SCRIPTS / "rebuild_clean_mesh.py"),
            args.room, "--min-opacity", "0.08", "--flat-thick-cm", "2.4",
            "--voxel-opacity", "0.22", "--carve", "0.95,0.14",
        ],
        fatal=False,
    )
    _, timings["navgrid_s"], _ = run_step("[8c/9] Baking Camera-Carved NavGrid", [sys.executable, str(SCRIPTS / "build_navgrid.py"), args.room])

    # 9. Auto-POI + AR QR Cards
    if not args.skip_poi_auto:
        ok_p, t_p, _ = run_step(
            "[9a/9] Multi-View 3D Semantic POI Auto-Drafting",
            [sys.executable, str(SCRIPTS / "auto_detect_pois.py"), args.room, *(["--use-sam2"] if args.sam2 else []), *(["--use-florence2"] if args.florence2 else [])],
            fatal=False,
        )
        if ok_p:
            timings["poi_auto_s"] = round(t_p, 1)

    if not args.skip_poi_auto:
        run_step(
            "[9a+/9] Universal Open-Vocab YOLO-World + Florence-2 OCR POI Supplement",
            [
                sys.executable, str(SCRIPTS / "auto_detect_pois_extra.py"),
                args.room, *(["--use-florence2"] if args.florence2 else []),
            ],
            fatal=False,
        )
    run_step("[9b/9] Generating Printable AR QR Cards", [sys.executable, str(SCRIPTS / "generate_ar_qr_cards.py"), args.room, "--base-url", args.base_url], fatal=False)

    report = {
        "room": args.room,
        "profile": args.profile,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "frames_extracted": raw_frames,
        "camera_model": args.camera_model,
        "colmap_qa": qa,
        "metric_scale": scale,
        "sog_quantization_audit": quant_audit,
        "sog_size_mb": round(sog_out.stat().st_size / (1024**2), 2) if sog_out.exists() else 0.0,
        "collision_glb_size_mb": round(glb_dst.stat().st_size / (1024**2), 2) if glb_dst.exists() else 0.0,
        "total_turnaround_min": round((time.perf_counter() - t_all) / 60.0, 2),
        "stage_timings_s": timings,
    }
    (work / "benchmark_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n==================== NAMMA SPACE v5 ULTRA PIPELINE COMPLETE ====================")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
