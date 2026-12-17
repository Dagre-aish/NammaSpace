import math, struct, sys
from pathlib import Path
import numpy as np
from plyfile import PlyData, PlyElement


def read_colmap_camera_centers(images_bin: Path):
    if not images_bin.exists():
        return None
    centers = []
    with open(images_bin, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            f.seek(4, 1)
            qw, qx, qy, qz = struct.unpack("<4d", f.read(32))
            tx, ty, tz = struct.unpack("<3d", f.read(24))
            f.seek(4, 1)
            while f.read(1) not in (b"\x00", b""): pass
            f.seek(struct.unpack("<Q", f.read(8))[0] * 24, 1)
            R = np.array([
                [1-2*(qy*qy+qz*qz), 2*(qx*qy-qw*qz), 2*(qx*qz+qw*qy)],
                [2*(qx*qy+qw*qz), 1-2*(qx*qx+qz*qz), 2*(qy*qz-qw*qx)],
                [2*(qx*qz-qw*qy), 2*(qy*qz+qw*qx), 1-2*(qx*qx+qy*qy)],
            ], dtype=np.float64)
            centers.append(-R.T @ np.array([tx, ty, tz], dtype=np.float64))
    if len(centers) < 3:
        return None
    cams = np.asarray(centers, dtype=np.float64)
    dists = np.linalg.norm(cams - np.median(cams, axis=0), axis=1)
    thresh = max(float(np.median(dists)) * 4.0, float(np.percentile(dists, 92)) * 1.4, 1.0)
    inliers = cams[dists <= thresh]
    return inliers if len(inliers) >= 5 else cams


def clean_ply(in_path: Path, out_path: Path, min_opacity: float = 0.005, work_dir: Path | None = None, outdoor: bool = False):
    with open(in_path, "rb") as f:
        ply = PlyData.read(f, mmap=False)
    v = ply["vertex"].data
    n_total = len(v)
    xyz = np.column_stack([v["x"], v["y"], v["z"]]).astype(np.float64)
    op_logit = np.asarray(v["opacity"], dtype=np.float64)
    scales_log = np.column_stack([v["scale_0"], v["scale_1"], v["scale_2"]]).astype(np.float64)
    rots = np.column_stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]]).astype(np.float64)

    finite = (
        np.all(np.isfinite(xyz), axis=1) & np.isfinite(op_logit)
        & np.all(np.isfinite(scales_log), axis=1) & np.all(np.isfinite(rots), axis=1)
        & (np.linalg.norm(rots, axis=1) > 1e-6)
    )
    op_prob = 1.0 / (1.0 + np.exp(-np.clip(op_logit, -30.0, 30.0)))
    # Brush MCMC produces many ultra-faint 1-5% opacity fog splats; raise floor cleanly when median opacity is low
    eff_min_op = max(float(min_opacity), 0.006)
    if float(np.median(op_prob[finite])) < 0.15:
        eff_min_op = max(eff_min_op, 0.045)
    vis = op_prob >= eff_min_op

    cams = None
    if work_dir is not None:
        for cand in [work_dir / "undist" / "sparse" / "images.bin", work_dir / "sparse" / "0" / "images.bin"]:
            cams = read_colmap_camera_centers(cand)
            if cams is not None:
                break
    if cams is not None:
        cmin, cmax = np.percentile(cams, 1.0, axis=0), np.percentile(cams, 99.0, axis=0)
        cam_diag = max(float(np.linalg.norm(cmax - cmin)), 2.0)
        pad = float(np.clip(0.85 * cam_diag, 7.5, 11.5)) if outdoor else float(np.clip(0.32 * cam_diag, 2.5, 4.5))
        bmin, bmax = cmin - pad, cmax + pad
    else:
        valid_xyz = xyz[finite & vis]
        cmin, cmax = np.percentile(valid_xyz, 1, axis=0), np.percentile(valid_xyz, 99, axis=0)
        cam_diag = max(float(np.linalg.norm(cmax - cmin)), 2.0)
        bmin, bmax = cmin - 0.35 * cam_diag, cmax + 0.35 * cam_diag

    in_bounds = np.all((xyz >= bmin) & (xyz <= bmax), axis=1)
    scales_lin = np.sort(np.exp(np.clip(scales_log, -20.0, 10.0)), axis=1)
    s_min, s_mid, s_max = scales_lin[:, 0], np.maximum(scales_lin[:, 1], 1e-8), np.maximum(scales_lin[:, 2], 1e-8)

    valid_s = s_max[finite & vis & in_bounds]
    med_s = float(np.median(valid_s)) if len(valid_s) > 100 else 0.03

    is_flat_disc = (s_min / s_max) < 0.28
    max_plane_s = min(max(0.08 * cam_diag, 0.45), 0.70) if outdoor else min(max(0.08 * cam_diag, 0.40), 0.75)
    needle_ratio = 10.0 if outdoor else 6.5

    # 1. Kill stretched needle spikes regardless of opacity (strict 6.5:1 indoors!)
    drop_needle = (s_max / s_mid > needle_ratio) & (s_max > max(0.020, 1.6 * med_s))

    # 2. Kill giant translucent smudges & oversized splats
    drop_big = ((s_max > 0.42 * max_plane_s) & (op_prob < 0.65)) | (s_max > max_plane_s)

    # 3. Kill puffy mid-air volumetric blobs & wispy fog
    drop_blob = (~is_flat_disc) & (
        ((s_min > max(0.022, min(0.018 * cam_diag, 3.0 * med_s))) & (op_prob < 0.78))
        | (s_max > max(0.14, min(0.08 * cam_diag, 10.0 * med_s)))
    )
    drop_fog = (~is_flat_disc) & (op_prob < 0.14) & (s_max > max(0.022, 2.2 * med_s))
    drop_sheet = is_flat_disc & (op_prob < 0.20) & (s_max > max(0.055, 3.0 * med_s))

    # 4. Empty-air Camera-Corridor Clear: anything floating near a camera center is guaranteed mid-air ghost/haze!
    cam_haze = np.zeros(n_total, dtype=bool)
    if cams is not None and len(cams) > 0:
        from scipy.spatial import cKDTree
        tree = cKDTree(cams)
        idx_in = np.where(finite & vis & in_bounds)[0]
        dists_c, _ = tree.query(xyz[idx_in], k=1)
        cam_haze[idx_in[(dists_c < 0.30) | ((dists_c < 0.45) & (op_prob[idx_in] < 0.45))]] = True

    drop = drop_needle | drop_big | drop_blob | drop_fog | drop_sheet | cam_haze
    keep = finite & vis & in_bounds & (~drop)
    if int(np.sum(keep)) < 1000:
        keep = finite & vis

    v_out = v[keep].copy()
    hi_log = math.log(max_plane_s)
    for col in ("scale_0", "scale_1", "scale_2"):
        v_out[col] = np.clip(v_out[col], -11.0, hi_log).astype(v_out[col].dtype)

    raw_span, new_span = np.ptp(xyz[finite], axis=0), np.ptp(xyz[keep], axis=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(v_out, "vertex")], text=False).write(str(out_path))
    print(
        f"[CLEAN] Kept {int(np.sum(keep)):,}/{n_total:,} ({100.0*np.sum(keep)/n_total:.1f}%) | "
        f"Needles: {int(np.sum(finite & vis & in_bounds & drop_needle)):,} | "
        f"Oversized: {int(np.sum(finite & vis & in_bounds & drop_big)):,} | "
        f"Blobs/Fog: {int(np.sum(finite & vis & in_bounds & (drop_blob | drop_fog))):,} | "
        f"CamCorridor: {int(np.sum(cam_haze)):,} | "
        f"Bounds: [{raw_span[0]:.1f},{raw_span[1]:.1f},{raw_span[2]:.1f}] -> [{new_span[0]:.1f},{new_span[1]:.1f},{new_span[2]:.1f}]"
    )


if __name__ == "__main__":
    clean_ply(
        Path(sys.argv[1]), Path(sys.argv[2]),
        float(sys.argv[3]) if len(sys.argv) >= 4 else 0.006,
        Path(sys.argv[4]) if len(sys.argv) >= 5 else None,
        outdoor=(len(sys.argv) >= 6 and sys.argv[5].lower() == "outdoor"),
    )