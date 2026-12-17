import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
from plyfile import PlyData, PlyElement
from scipy import ndimage
import trimesh

ROOT = Path(__file__).resolve().parent.parent.parent


def ensure_npm_in_path():
    extra = []
    try:
        r = subprocess.run("npm prefix -g", shell=True, capture_output=True, text=True)
        if r.stdout.strip():
            extra.append(r.stdout.strip())
    except Exception:
        pass
    for cand in [r"C:\Users\install\AppData\Roaming\npm", os.path.expandvars(r"%APPDATA%\npm")]:
        if cand and Path(cand).exists():
            extra.append(cand)
    cur = os.environ.get("PATH", "")
    add = [d for d in extra if d not in cur]
    if add:
        os.environ["PATH"] = os.pathsep.join(add) + os.pathsep + cur


def get_splat_transform_help() -> str:
    r = subprocess.run("splat-transform --help", shell=True, capture_output=True, text=True)
    return (r.stdout or "") + "\n" + (r.stderr or "")


def run_cmd(label: str, cmd: str, fatal: bool = True) -> tuple[bool, str]:
    print(f"\n[MESH] {label}", flush=True)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    out = (r.stdout or "") + "\n" + (r.stderr or "")
    if r.stdout:
        print(r.stdout.strip(), flush=True)
    if r.returncode != 0:
        if r.stderr:
            print(r.stderr.strip(), flush=True)
        print(f"[{'FAIL' if fatal else 'WARN'}] {label} exited with code {r.returncode}")
        if fatal:
            sys.exit(r.returncode)
        return False, out
    return True, out


def prep_ply_preserve_walls(in_ply: Path, out_ply: Path, min_opacity: float = 0.08, flat_thick_m: float = 0.024):
    """Keeps 75-92% of real wall/floor splats (never starving PlayCanvas voxelizer!) while stripping pure air haze."""
    with open(in_ply, "rb") as f:
        v = PlyData.read(f, mmap=False)["vertex"].data
    names = set(v.dtype.names or ())
    n_total = len(v)
    xyz = np.column_stack([v["x"], v["y"], v["z"]]).astype(np.float64)
    s0, s1, s2 = v["scale_0"].astype(np.float64), v["scale_1"].astype(np.float64), v["scale_2"].astype(np.float64)
    if "opacity_linear" in names:
        op = np.clip(v["opacity_linear"].astype(np.float64), 0.0, 1.0)
    else:
        op = 1.0 / (1.0 + np.exp(-np.clip(v["opacity"].astype(np.float64), -30.0, 30.0)))

    finite = np.all(np.isfinite(xyz), axis=1) & np.isfinite(s0) & np.isfinite(s1) & np.isfinite(s2) & np.isfinite(op)
    scales_lin = np.exp(np.clip(np.column_stack([s0, s1, s2]), -15.0, 6.0))
    s_min = np.min(scales_lin, axis=1)
    s_max = np.max(scales_lin, axis=1)
    flat_ratio = s_min / np.maximum(s_max, 1e-6)

    # Adaptive floor so regularized phone scans never drop to 0 splats
    eff_min_op = min(min_opacity, float(np.percentile(op[finite], 35)))
    giant_air_blob = (flat_ratio > 0.35) & (s_max > 0.55) & (op < 0.45)
    keep = finite & (op >= eff_min_op) & (~giant_air_blob)
    if int(np.sum(keep)) < 5000:
        keep = finite & (op >= 0.02)

    v_out = v[keep].copy()
    xyz_k = xyz[keep]
    s_lin_k = scales_lin[keep]
    s_min_k = s_min[keep]
    s_max_k = s_max[keep]

    # Gently thicken ONLY the single thinnest axis of razor-thin wall/floor discs so 6cm voxels never get pinholes
    flat_thin = (s_min_k < flat_thick_m) & (s_max_k <= 2.0) & ((s_min_k / np.maximum(s_max_k, 1e-6)) < 0.25)
    min_axis = np.argmin(s_lin_k, axis=1)
    target_log = math.log(flat_thick_m)
    for ax_i, col in enumerate(("scale_0", "scale_1", "scale_2")):
        m = flat_thin & (min_axis == ax_i)
        if np.any(m):
            arr = v_out[col].astype(np.float64)
            arr[m] = np.maximum(arr[m], target_log)
            v_out[col] = arr.astype(v_out[col].dtype)

    PlyData([PlyElement.describe(v_out, "vertex")], text=False).write(str(out_ply))
    p5, p95 = np.percentile(xyz_k, 5, axis=0), np.percentile(xyz_k, 95, axis=0)
    print(f"[MESH] Preserved {len(v_out):,}/{n_total:,} splats ({100.0*len(v_out)/max(1,n_total):.1f}%) | Thin-axis sealed: {int(flat_thin.sum()):,}")
    return p5, p95


def greedy_merge_2d(mask: np.ndarray, max_run: int = 16):
    m = mask.copy()
    rows, cols = m.shape
    rects = []
    for r in range(rows):
        row = m[r]
        if not row.any():
            continue
        c = 0
        while c < cols:
            if not row[c]:
                c += 1
                continue
            w = 1
            while (c + w) < cols and w < max_run and row[c + w]:
                w += 1
            h = 1
            while (r + h) < rows and h < max_run and m[r + h, c:c + w].all():
                h += 1
            m[r:r + h, c:c + w] = False
            rects.append((r, c, r + h, c + w))
            c += w
    return rects


def build_clean_floor_slab(mesh: trimesh.Trimesh, floor_y: float, cell: float = 0.12):
    sample_n = min(180000, max(60000, len(mesh.faces) * 2))
    pts_s, _ = trimesh.sample.sample_surface(mesh, count=sample_n)
    all_pts = np.vstack([np.asarray(mesh.vertices, dtype=np.float64), np.asarray(pts_s, dtype=np.float64)])
    band = all_pts[(all_pts[:, 1] >= floor_y - 0.15) & (all_pts[:, 1] <= floor_y + 2.40)]
    if len(band) < 50:
        return None
    xz = band[:, [0, 2]]
    lo = np.percentile(xz, 0.5, axis=0) - cell * 2
    hi = np.percentile(xz, 99.5, axis=0) + cell * 2
    nx = max(4, int(math.ceil((hi[0] - lo[0]) / cell)) + 2)
    nz = max(4, int(math.ceil((hi[1] - lo[1]) / cell)) + 2)
    occ = np.zeros((nx, nz), dtype=bool)
    ix = np.clip(np.floor((xz[:, 0] - lo[0]) / cell).astype(np.int32), 0, nx - 1)
    iz = np.clip(np.floor((xz[:, 1] - lo[1]) / cell).astype(np.int32), 0, nz - 1)
    occ[ix, iz] = True

    def make_disk(r: int):
        yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
        return (xx * xx + yy * yy) <= (r * r)

    closed = ndimage.binary_closing(occ, structure=make_disk(4))
    filled = ndimage.binary_fill_holes(closed)
    if int(np.sum(filled)) < int(np.sum(occ)) * 1.15:
        filled = ndimage.binary_fill_holes(ndimage.binary_closing(occ, structure=make_disk(7)))
    filled = ndimage.binary_erosion(filled, structure=np.ones((3, 3), dtype=bool))
    lbl, n_comp = ndimage.label(filled)
    if n_comp == 0:
        return None
    sizes = np.bincount(lbl.ravel())[1:]
    min_cells = max(12, int(round(1.2 / (cell * cell))))
    keep_ids = np.flatnonzero(sizes >= min_cells) + 1
    if len(keep_ids) == 0:
        keep_ids = np.array([int(np.argmax(sizes)) + 1])
    rects = greedy_merge_2d(np.isin(lbl, keep_ids), max_run=16)
    if not rects:
        return None

    verts, faces = [], []
    for ix0, iz0, ix1, iz1 in rects:
        x0, x1 = float(lo[0] + ix0 * cell), float(lo[0] + ix1 * cell)
        z0, z1 = float(lo[1] + iz0 * cell), float(lo[1] + iz1 * cell)
        base = len(verts)
        verts.extend([(x0, floor_y, z0), (x0, floor_y, z1), (x1, floor_y, z1), (x1, floor_y, z0)])
        faces.extend([(base, base + 1, base + 2), (base, base + 2, base + 3)])
    slab = trimesh.Trimesh(vertices=np.asarray(verts, dtype=np.float32), faces=np.asarray(faces, dtype=np.int32), process=True)
    if slab.face_normals[:, 1].mean() < 0:
        slab.invert()
    return slab


def finalize_mesh(glb_in: Path, glb_out: Path, floor_y: float, max_faces: int = 58000):
    loaded = trimesh.load(str(glb_in), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        loaded = loaded.dump(concatenate=True)
    raw_faces = len(loaded.faces)
    comps = loaded.split(only_watertight=False)
    if len(comps) > 1:
        comps.sort(key=lambda c: len(c.faces), reverse=True)
        min_faces = max(120, int(0.004 * len(comps[0].faces)))
        kept = [c for c in comps if len(c.faces) >= min_faces] or [comps[0]]
        mesh = trimesh.util.concatenate(kept) if len(kept) > 1 else kept[0]
    else:
        mesh = loaded

    floor_slab = build_clean_floor_slab(mesh, floor_y=floor_y, cell=0.12)
    if floor_slab is not None and len(floor_slab.faces) > 0:
        tri_y = mesh.vertices[mesh.faces, 1]
        fn_y = mesh.face_normals[:, 1]
        is_scrap = (tri_y.max(axis=1) <= floor_y + 0.06) & (tri_y.min(axis=1) >= floor_y - 0.25) & (fn_y > 0.78)
        if np.any(~is_scrap):
            mesh.update_faces(~is_scrap)
            mesh.remove_unreferenced_vertices()
        mesh = trimesh.util.concatenate([mesh, floor_slab])

    # Keep collision GLB lean for fast browser BVH & Recast3D
    for grid_step in (0.04, 0.06, 0.08, 0.10, 0.12):
        if len(mesh.faces) <= max_faces:
            break
        qverts = np.round(mesh.vertices / grid_step) * grid_step
        uniq_v, inv = np.unique(qverts, axis=0, return_inverse=True)
        nf = inv[mesh.faces]
        ok = (nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])
        if int(np.sum(ok)) >= 2000:
            mesh = trimesh.Trimesh(vertices=uniq_v, faces=nf[ok], process=True)

    mesh.export(str(glb_out), file_type="glb")
    fn, fc = mesh.face_normals, mesh.triangles_center
    up_floor = (fn[:, 1] > 0.80) & (np.abs(fc[:, 1] - floor_y) <= 0.12)
    floor_area = float(mesh.area_faces[up_floor].sum()) if np.any(up_floor) else 0.0
    b = mesh.bounds
    print(f"[MESH-OK] Saved {glb_out.name} ({glb_out.stat().st_size / (1024**2):.2f} MB) | Faces: {raw_faces:,} -> {len(mesh.faces):,} | Floor: {floor_area:.1f} m^2 | Bounds: {np.round(b[0], 2)}..{np.round(b[1], 2)}")


def rebuild_mesh(room: str, min_opacity: float = 0.08, flat_thick_cm: float = 2.4, voxel_opacity: float = 0.12, carve: str = "1.6,0.18", voxel_size: float = 0.06):
    ensure_npm_in_path()
    venue_dir = ROOT / "viewer" / "public" / "venues" / room
    sog_path = venue_dir / "scene.sog"
    vjson_path = venue_dir / "venue.json"
    glb_dst = venue_dir / "scene.collision.glb"
    if not sog_path.exists():
        raise SystemExit(f"[FAIL] Missing {sog_path}")

    vjson = json.loads(vjson_path.read_text(encoding="utf-8-sig")) if vjson_path.exists() else {}
    floor_y = float(vjson.get("floor_height", 0.0))
    raw_seeds = list(vjson.get("seed_candidates") or [])
    if vjson.get("seed_position") and vjson["seed_position"] not in raw_seeds:
        raw_seeds.insert(0, vjson["seed_position"])
    if not raw_seeds:
        raw_seeds = [[0.0, floor_y + 1.2, 0.0]]
    # Add centroid of all seeds as extra backup seed
    ctr = np.mean(np.asarray(raw_seeds, dtype=np.float64), axis=0).tolist()
    raw_seeds.append([round(ctr[0], 3), round(floor_y + 1.2, 3), round(ctr[2], 3)])

    help_txt = get_splat_transform_help()
    res_flag = f"--voxel-size {voxel_size}" if "--voxel-size" in help_txt else (f"--voxel-resolution {voxel_size}" if "--voxel-resolution" in help_txt else "")
    op_flag = f"--voxel-opacity {voxel_opacity}" if "--voxel-opacity" in help_txt else ""
    fl_flag = "-F 0.05,0.18,0.008" if "--filter-floaters" in help_txt else ""
    opt_str = " ".join(x for x in (fl_flag, res_flag, op_flag) if x)

    with tempfile.TemporaryDirectory(prefix="namma_arch_mesh_") as td:
        tdir = Path(td)
        raw_ply = tdir / "from_sog.ply"
        prepped_ply = tdir / "prepped.ply"
        vox_json = tdir / "scene.voxel.json"
        raw_glb = tdir / "scene.collision.glb"

        run_cmd("Decoding scene.sog -> temp PLY", f'splat-transform -w -g 0 "{sog_path}" "{raw_ply}"')
        p5, p95 = prep_ply_preserve_walls(raw_ply, prepped_ply, min_opacity=min_opacity, flat_thick_m=flat_thick_cm / 100.0)
        ply_neg_y = (p95[1] < 0.4 and p5[1] < -0.8)

        best_glb = None
        for idx, sd in enumerate(raw_seeds[:7], 1):
            sx, sy, sz = float(sd[0]), max(floor_y + 0.95, float(sd[1])), float(sd[2])
            sp = (-sx, -sy, sz) if ply_neg_y else (sx, sy, sz)
            sc = [round(float(np.clip(sp[k], p5[k] + 0.25, p95[k] - 0.25)), 3) for k in range(3)]
            s_str = ",".join(str(x) for x in sc)
            cmd = f'splat-transform -w -g 0 "{prepped_ply}" -N {opt_str} --filter-cluster --seed-pos {s_str} --voxel-external-fill --voxel-carve {carve} --collision-mesh smooth "{vox_json}"'
            ok, out = run_cmd(f"GPU Collision Mesh (seed {idx}/{min(7, len(raw_seeds))}: {s_str})", cmd, fatal=False)
            if ok and raw_glb.exists() and "skipping carve" not in out.lower():
                m_chk = trimesh.load(str(raw_glb), force="mesh")
                if isinstance(m_chk, trimesh.Scene):
                    m_chk = m_chk.dump(concatenate=True)
                if len(m_chk.faces) >= 3000:
                    best_glb = raw_glb
                    print(f"[MESH-CARVE-OK] Seed {idx} succeeded ({len(m_chk.faces):,} faces).")
                    break

        if best_glb is None:
            sc = [round(float(np.clip(((-raw_seeds[0][0], -(floor_y + 1.15), raw_seeds[0][2]) if ply_neg_y else (raw_seeds[0][0], floor_y + 1.15, raw_seeds[0][2]))[k], p5[k] + 0.25, p95[k] - 0.25)), 3) for k in range(3)]
            s_str = ",".join(str(x) for x in sc)
            cmd_fb = f'splat-transform -w -g 0 "{prepped_ply}" -N {opt_str} --seed-pos {s_str} --voxel-carve {carve} --collision-mesh smooth "{vox_json}"'
            run_cmd("Fallback GPU Collision Mesh (without --voxel-external-fill)", cmd_fb, fatal=True)
            best_glb = raw_glb

        finalize_mesh(best_glb, glb_dst, floor_y=floor_y, max_faces=58000)
        work_dir = ROOT / "pipeline" / "work" / room
        if work_dir.exists():
            for fn in ("scene.voxel.json", "scene.voxel.bin"):
                if (tdir / fn).exists():
                    shutil.copy2(tdir / fn, work_dir / fn)
            shutil.copy2(glb_dst, work_dir / "scene.collision.glb")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("room")
    ap.add_argument("--min-opacity", type=float, default=0.08)
    ap.add_argument("--flat-thick-cm", type=float, default=2.4)
    ap.add_argument("--voxel-opacity", type=float, default=0.12)
    ap.add_argument("--voxel-size", type=float, default=0.06)
    ap.add_argument("--carve", default="1.6,0.18")
    a = ap.parse_args()
    rebuild_mesh(a.room, a.min_opacity, a.flat_thick_cm, a.voxel_opacity, a.carve, a.voxel_size)