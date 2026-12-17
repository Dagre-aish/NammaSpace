import argparse
import json
import math
import struct
from pathlib import Path
import cv2
import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree


def read_colmap(sparse_dir: Path):
    cams_intr = {}
    with open(sparse_dir / "cameras.bin", "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            cid = struct.unpack("<I", f.read(4))[0]
            mid = struct.unpack("<i", f.read(4))[0]
            w, h = struct.unpack("<QQ", f.read(16))
            np_cnt = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8}.get(mid, 4)
            params = struct.unpack(f"<{np_cnt}d", f.read(8 * np_cnt))
            fx, fy, cx, cy = (params[:4] if mid == 1 else (params[0], params[0], params[1], params[2]))
            cams_intr[cid] = (fx, fy, cx, cy)

    centers, ups, imgs = [], [], []
    with open(sparse_dir / "images.bin", "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            struct.unpack("<I", f.read(4))
            qw, qx, qy, qz = struct.unpack("<4d", f.read(32))
            tx, ty, tz = struct.unpack("<3d", f.read(24))
            cid = struct.unpack("<I", f.read(4))[0]
            nb = bytearray()
            while True:
                b = f.read(1)
                if b == b"\x00" or not b:
                    break
                nb.extend(b)
            f.seek(struct.unpack("<Q", f.read(8))[0] * 24, 1)
            R = np.array([
                [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
                [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
                [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)],
            ], dtype=np.float64)
            t = np.array([tx, ty, tz], dtype=np.float64)
            C = -R.T @ t
            centers.append(C)
            ups.append(-R[1, :])
            imgs.append((nb.decode("utf-8", errors="ignore"), cid, R, t, C))
    return cams_intr, imgs, np.asarray(centers, dtype=np.float64), np.asarray(ups, dtype=np.float64)


def load_splats_and_flat_normals(ply_path: Path, max_n: int = 120000):
    with open(ply_path, "rb") as f:
        ply = PlyData.read(f, mmap=False)
    v = ply["vertex"].data
    op = 1.0 / (1.0 + np.exp(-np.clip(np.asarray(v["opacity"], dtype=np.float64), -20, 20)))
    solid_idx = np.where(op > 0.35)[0]
    if len(solid_idx) < 500:
        solid_idx = np.arange(len(v))
    if len(solid_idx) > max_n:
        solid_idx = solid_idx[np.linspace(0, len(solid_idx) - 1, max_n, dtype=int)]

    sub = v[solid_idx]
    xyz = np.column_stack([sub["x"], sub["y"], sub["z"]]).astype(np.float64)
    sc = np.exp(np.clip(np.column_stack([sub["scale_0"], sub["scale_1"], sub["scale_2"]]).astype(np.float64), -20, 8))
    s_min_i = np.argmin(sc, axis=1)
    s_min = sc[np.arange(len(sc)), s_min_i]
    s_max = np.maximum(np.max(sc, axis=1), 1e-8)
    flat_mask = (s_min / s_max) < 0.24

    q = np.column_stack([sub["rot_0"], sub["rot_1"], sub["rot_2"], sub["rot_3"]]).astype(np.float64)
    qn = np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
    w, x, y, z = (q / qn).T
    c0 = np.column_stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])
    c1 = np.column_stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)])
    c2 = np.column_stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
    normals = np.where((s_min_i == 0)[:, None], c0, np.where((s_min_i == 1)[:, None], c1, c2))
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    return xyz, normals, flat_mask


def rot_matrix_a_to_b(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / max(np.linalg.norm(a), 1e-9)
    b = b / max(np.linalg.norm(b), 1e-9)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    s = float(np.linalg.norm(v))
    if s < 1e-8:
        if c > 0:
            return np.eye(3)
        axis = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
        axis -= np.dot(axis, a) * a
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=np.float64)
    return np.eye(3) + K + K @ K * ((1.0 - c) / (s * s))


def refine_vertical_from_flat_discs(xyz, normals, flat_mask, cams, u_rough):
    cmin = np.percentile(cams, 2, axis=0) - 2.5
    cmax = np.percentile(cams, 98, axis=0) + 2.5
    in_box = flat_mask & np.all((xyz >= cmin) & (xyz <= cmax), axis=1)
    fn = normals[in_box]
    if len(fn) < 200:
        return u_rough
    dots = fn @ u_rough
    fn = np.where(dots[:, None] < 0, -fn, fn)
    u = u_rough.copy()
    for deg in (8.0, 5.0, 2.5):
        sel = fn[(fn @ u) >= math.cos(math.radians(deg))]
        if len(sel) >= 80:
            cand = np.mean(sel, axis=0)
            cand /= max(np.linalg.norm(cand), 1e-9)
            if float(cand @ u_rough) >= math.cos(math.radians(8.0)):
                u = cand
    return u


def align_walls_yaw(normals_lvl, flat_mask):
    vn = normals_lvl[flat_mask & (np.abs(normals_lvl[:, 1]) < 0.14)]
    if len(vn) < 100:
        return np.eye(3)
    theta = np.arctan2(vn[:, 2], vn[:, 0])
    c4, s4 = float(np.mean(np.cos(4.0 * theta))), float(np.mean(np.sin(4.0 * theta)))
    if math.hypot(c4, s4) < 0.08:
        return np.eye(3)
    yaw = 0.25 * math.atan2(s4, c4)
    cy, sy = math.cos(-yaw), math.sin(-yaw)
    return np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)


def matrix_to_playcanvas_euler_deg(R_lvl):
    R = R_lvl @ np.diag([-1.0, -1.0, 1.0])
    sy = max(-1.0, min(1.0, float(-R[2, 0])))
    ry = math.asin(sy)
    cy = math.cos(ry)
    if abs(cy) > 1e-6:
        rx = math.atan2(R[2, 1], R[2, 2])
        rz = math.atan2(R[1, 0], R[0, 0])
    else:
        rx = math.atan2(-R[1, 2], R[1, 1])
        rz = 0.0
    return [round(math.degrees(rx), 2), round(math.degrees(ry), 2), round(math.degrees(rz), 2)]


def try_apriltag_scale(img_dir: Path, cams_intr, imgs, tag_size_m: float):
    if not img_dir.exists() or not hasattr(cv2, "aruco"):
        return None, None, []
    try:
        adict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        det = cv2.aruco.ArucoDetector(adict, params)
    except Exception:
        return None, None, []

    stride = max(1, len(imgs) // 80)
    obs_by_tag: dict[int, list] = {}
    for fname, cid, R, t, _ in imgs[::stride]:
        p = img_dir / fname
        if not p.exists() or cid not in cams_intr:
            continue
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        corners, ids, _ = det.detectMarkers(im)
        if ids is None:
            continue
        fx, fy, cx, cy = cams_intr[cid]
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        P = K @ np.hstack([R, t.reshape(3, 1)])
        for c_arr, tid_arr in zip(corners, ids):
            obs_by_tag.setdefault(int(tid_arr[0]), []).append((P, c_arr[0].astype(np.float64)))

    edges, tag_ids = [], []
    for tid, obs in obs_by_tag.items():
        if len(obs) < 3:
            continue
        pts3 = []
        for k in range(4):
            A = []
            for P, uv in obs:
                A.append(uv[k][0] * P[2] - P[0])
                A.append(uv[k][1] * P[2] - P[1])
            _, _, Vt = np.linalg.svd(np.asarray(A))
            X = Vt[-1]
            pts3.append(X[:3] / X[3])
        for k in range(4):
            edges.append(float(np.linalg.norm(pts3[k] - pts3[(k + 1) % 4])))
        tag_ids.append(tid)
    if len(edges) < 4:
        return None, None, []
    med = float(np.median(edges))
    if med <= 1e-4:
        return None, None, []
    return round(tag_size_m / med, 4), round(100.0 * float(np.std(edges)) / med, 2), sorted(tag_ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work_dir")
    ap.add_argument("ply_path")
    ap.add_argument("--tag-size", type=float, default=0.20, help="Outer black square width of AprilTag 36h11 in meters")
    ap.add_argument("--preserve-metric", action="store_true", help="Keep scale=1.0 for pre-calibrated metric rigs")
    a = ap.parse_args()

    work = Path(a.work_dir)
    sparse = work / "undist" / "sparse"
    img_dir = work / "undist" / "images"
    if not (sparse / "images.bin").exists():
        sparse = work / "sparse" / "0"
        img_dir = work / "images"

    san_file = work / "sparse" / "0" / ".sanitized_ok"
    is_gt_metric = a.preserve_metric or (san_file.exists() and "meta_eyeful_gt" in san_file.read_text(encoding="utf-8", errors="ignore"))

    cams_intr, imgs, cams, ups = read_colmap(sparse)
    u_rough = np.mean(ups, axis=0)
    u_rough /= max(np.linalg.norm(u_rough), 1e-9)

    xyz, normals, flat_mask = load_splats_and_flat_normals(Path(a.ply_path), max_n=120000)
    u_true = refine_vertical_from_flat_discs(xyz, normals, flat_mask, cams, u_rough)
    R_grav = rot_matrix_a_to_b(u_true, np.array([0.0, 1.0, 0.0]))
    normals_g = (R_grav @ normals.T).T
    R_yaw = align_walls_yaw(normals_g, flat_mask)
    R_lvl = R_yaw @ R_grav
    rot_deg = matrix_to_playcanvas_euler_deg(R_lvl)

    cams_r = (R_lvl @ cams.T).T
    pts_r = (R_lvl @ xyz.T).T
    cam_y = float(np.median(cams_r[:, 1]))

    # Fast under-camera floor RANSAC (subsampled <= 120K splats)
    xz_tree = cKDTree(pts_r[:, [0, 2]])
    cam_span = max(float(np.linalg.norm(np.ptp(cams_r[:, [0, 2]], axis=0))), 1.5)
    col_r = max(0.35, min(0.75, 0.06 * cam_span))
    floor_samples = []
    cam_step = max(1, len(cams_r) // 400)
    for c in cams_r[::cam_step]:
        idxs = xz_tree.query_ball_point([c[0], c[2]], r=col_r)
        if not idxs:
            continue
        col_pts = pts_r[idxs]
        below_c = col_pts[col_pts[:, 1] < c[1] - 0.30]
        if len(below_c) >= 12:
            y_cut = float(np.percentile(below_c[:, 1], 18))
            low_pts = below_c[below_c[:, 1] <= y_cut + 0.08]
            floor_samples.append(np.median(low_pts, axis=0))

    if len(floor_samples) >= 15:
        fs = np.asarray(floor_samples, dtype=np.float64)
        rng = np.random.default_rng(7)
        best_n, best_in = np.array([0.0, 1.0, 0.0]), -1
        for _ in range(200):
            p0, p1, p2 = fs[rng.choice(len(fs), 3, replace=False)]
            nv = np.cross(p1 - p0, p2 - p0)
            nl = np.linalg.norm(nv)
            if nl < 1e-6:
                continue
            nv /= nl
            if nv[1] < 0:
                nv = -nv
            if nv[1] < 0.985:
                continue
            cnt = int(np.sum(np.abs((fs - p0) @ nv) < 0.08))
            if cnt > best_in:
                best_in, best_n = cnt, nv
        R_fine = rot_matrix_a_to_b(best_n, np.array([0.0, 1.0, 0.0]))
        R_lvl = R_fine @ R_lvl
        rot_deg = matrix_to_playcanvas_euler_deg(R_lvl)
        cams_r = (R_lvl @ cams.T).T
        pts_r = (R_lvl @ xyz.T).T
        cam_y = float(np.median(cams_r[:, 1]))
        floor_y_raw = float(np.median((R_fine @ fs.T).T[:, 1]))
        if (cam_y - floor_y_raw) < 0.65:
            floor_y_raw = cam_y - 1.50
    else:
        below = pts_r[pts_r[:, 1] < cam_y - 0.35, 1]
        floor_y_raw = float(np.percentile(below, 10)) if len(below) >= 40 else (cam_y - 1.50)

    tag_scale, tag_err, tag_ids = try_apriltag_scale(img_dir, cams_intr, imgs, a.tag_size)
    if is_gt_metric:
        auto_scale = 1.0
        scale_src = "ground_truth_metric_rig"
    elif tag_scale is not None:
        auto_scale = tag_scale
        scale_src = f"apriltag_36h11_{int(round(a.tag_size * 1000))}mm"
    else:
        eye_h = max(0.30, cam_y - floor_y_raw)
        auto_scale = round(1.50 / eye_h, 4)
        scale_src = "eye_height_1.50m_flatdisc_floor"

    ty = round(-floor_y_raw * auto_scale, 3)

    # Driveway Seed Trap Fix: prioritize ROOFED interior cameras (solid ceiling 0.4-3.5m above camera)
    pts_m = pts_r * auto_scale + np.array([0.0, ty, 0.0])
    cams_m = cams_r * auto_scale + np.array([0.0, ty, 0.0])
    seed_pts = cams_m.copy()
    seed_pts[:, 1] = np.clip(cams_m[:, 1], 0.95, 1.45)

    pts_xz_tree = cKDTree(pts_m[:, [0, 2]])
    is_roofed = np.zeros(len(cams_m), dtype=bool)
    for idx_c, cm in enumerate(cams_m):
        nb = pts_xz_tree.query_ball_point([cm[0], cm[2]], r=0.80)
        if nb:
            ys = pts_m[nb, 1]
            if int(np.sum((ys >= cm[1] + 0.40) & (ys <= cm[1] + 3.50))) >= 8:
                is_roofed[idx_c] = True

    tree = cKDTree(pts_m)
    clearances, _ = tree.query(seed_pts, k=1)
    # Sort roofed interior cameras first, then by safe interior clearance (capped at 2.2m to avoid outdoor voids)
    rank_score = (is_roofed.astype(np.float64) * 100.0) + np.minimum(clearances, 2.2)
    order = np.argsort(-rank_score)

    seed_candidates = []
    for idx in order:
        cand = seed_pts[idx]
        if all(np.linalg.norm(cand - np.asarray(s)) > 0.65 for s in seed_candidates):
            seed_candidates.append([round(float(cand[0]), 3), round(float(cand[1]), 3), round(float(cand[2]), 3)])
        if len(seed_candidates) >= 6:
            break
    if not seed_candidates:
        c0 = seed_pts[0]
        seed_candidates = [[round(float(c0[0]), 3), round(float(c0[1]), 3), round(float(c0[2]), 3)]]

    print(json.dumps({
        "rotation_deg": rot_deg,
        "auto_scale": auto_scale,
        "scale_source": scale_src,
        "tag_error_pct": tag_err,
        "tag_ids": tag_ids,
        "floor_y_raw": round(floor_y_raw, 4),
        "translation": [0.0, ty, 0.0],
        "floor_height": 0.0,
        "floor_levels": [0.0],
        "roofed_cams": int(np.sum(is_roofed)),
        "seed_position": seed_candidates[0],
        "seed_candidates": seed_candidates,
        "max_seed_clearance_m": round(float(clearances[order[0]]), 3),
    }))


if __name__ == "__main__":
    main()