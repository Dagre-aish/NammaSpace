"""Inject dense floor & ceiling anchor points into COLMAP points3D.bin before 3DGS training.
Eliminates blurry/floating ceiling & floor clouds on textureless indoor rooms.
Usage: python pipeline/scripts/seed_floor_ceiling.py <sparse_dir>
"""
import struct, sys
from pathlib import Path
import numpy as np


def read_cam_centers_and_up(images_bin: Path):
    centers, ups = [], []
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
            centers.append(-R.T @ np.array([tx, ty, tz]))
            ups.append(R.T @ np.array([0.0, -1.0, 0.0]))  # OpenCV -Y is world UP
    C = np.asarray(centers)
    up = np.mean(ups, axis=0)
    up /= max(np.linalg.norm(up), 1e-9)
    return C, up


def seed_planes(sparse_dir: Path, spacing_frac: float = 0.012, max_added: int = 60000):
    p3 = sparse_dir / "points3D.bin"
    ib = sparse_dir / "images.bin"
    if not (p3.exists() and ib.exists()):
        raise FileNotFoundError(f"Missing points3D.bin or images.bin in {sparse_dir}")

    C, up = read_cam_centers_and_up(ib)
    raw = p3.read_bytes()
    n_orig = struct.unpack_from("<Q", raw, 0)[0]

    # Parse existing 3D coordinates and max point ID
    off, max_id, coords = 8, 0, []
    for _ in range(n_orig):
        pid, x, y, z, r, g, b, err, tlen = struct.unpack_from("<Q3d3BdQ", raw, off)
        off += struct.calcsize('<Q3d3BdQ') + 8 * tlen
        if pid > max_id: max_id = pid
        coords.append((x, y, z))
    P = np.asarray(coords, dtype=np.float64)

    # Orthonormal basis with `up` as axis 2
    ref = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(up, ref); e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)

    h_pts = P @ up
    h_cam = C @ up
    cam_med_h = float(np.median(h_cam))
    below = h_pts[h_pts < cam_med_h - 0.1]
    above = h_pts[h_pts > cam_med_h + 0.1]
    if len(below) < 200 or len(above) < 200:
        print("[SEED-PLANES] Not enough vertical span; skipping.")
        return

    # Locate dominant floor and ceiling height peaks from sparse cloud
    fl_h = float(np.percentile(below, 12))
    ce_h = float(np.percentile(above, 88))
    span = float(np.linalg.norm(np.percentile(C, 98, axis=0) - np.percentile(C, 2, axis=0)))
    step = max(span * spacing_frac, 0.05)

    # Project cameras to horizontal plane and build a tight footprint mask around visited rooms
    cu, cv = C @ e1, C @ e2
    u_min, u_max = float(cu.min() - 1.8 * step * 10), float(cu.max() + 1.8 * step * 10)
    v_min, v_max = float(cv.min() - 1.8 * step * 10), float(cv.max() + 1.8 * step * 10)
    from scipy.spatial import cKDTree
    cam_2d = cKDTree(np.column_stack([cu, cv]))
    us = np.arange(u_min, u_max, step)
    vs = np.arange(v_min, v_max, step)
    uu, vv = np.meshgrid(us, vs)
    grid_uv = np.column_stack([uu.ravel(), vv.ravel()])
    dists, _ = cam_2d.query(grid_uv, k=1)
    inside = grid_uv[dists <= max(0.18 * span, step * 14)]

    if len(inside) * 2 > max_added:
        idx = np.linspace(0, len(inside) - 1, max_added // 2, dtype=int)
        inside = inside[idx]

    # Build new floor (warm grey) and ceiling (matte off-white) seed points
    fl_3d = inside[:, 0:1] * e1 + inside[:, 1:2] * e2 + fl_h * up
    ce_3d = inside[:, 0:1] * e1 + inside[:, 1:2] * e2 + ce_h * up

    chunks = [struct.pack("<Q", n_orig + len(fl_3d) + len(ce_3d)), raw[8:]]
    nid = max_id + 1
    for p in fl_3d:
        chunks.append(struct.pack("<Q3d3BdQ", nid, p[0], p[1], p[2], 145, 138, 130, 0.0, 0)); nid += 1
    for p in ce_3d:
        chunks.append(struct.pack("<Q3d3BdQ", nid, p[0], p[1], p[2], 228, 226, 222, 0.0, 0)); nid += 1
    p3.write_bytes(b"".join(chunks))
    print(f"[SEED-PLANES] Injected {len(fl_3d):,} floor + {len(ce_3d):,} ceiling anchor points into {p3} (total={n_orig+len(fl_3d)+len(ce_3d):,})")


if __name__ == "__main__":
    seed_planes(Path(sys.argv[1]))