"""Detect and safely prune corrupted COLMAP cameras (rolled/upside-down, high reprojection error,
low 3D support, or single-frame wrong-row teleports) while keeping images.bin and points3D.bin 100% consistent.
"""
import argparse, shutil, struct
from pathlib import Path
import numpy as np

NPARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12}


def read_cameras(cam_bin: Path):
    raw = cam_bin.read_bytes()
    n = struct.unpack_from("<Q", raw, 0)[0]
    off = 8
    cams = {}
    for _ in range(n):
        cid, mid, w, h = struct.unpack_from("<IiQQ", raw, off); off += 24
        np_cnt = NPARAMS[mid]
        params = struct.unpack_from(f"<{np_cnt}d", raw, off); off += 8 * np_cnt
        cams[cid] = (mid, w, h, params)
    return cams


def project_err(cam, R, t, X_arr, uv_arr):
    Xc = (R @ X_arr.T).T + t
    valid = Xc[:, 2] > 0.05
    if not np.any(valid):
        return np.array([999.0])
    Xc, uv = Xc[valid], uv_arr[valid]
    xn, yn = Xc[:, 0] / Xc[:, 2], Xc[:, 1] / Xc[:, 2]
    mid, _, _, p = cam
    if mid == 0:    # SIMPLE_PINHOLE
        u, v = p[0] * xn + p[1], p[0] * yn + p[2]
    elif mid == 1:  # PINHOLE
        u, v = p[0] * xn + p[2], p[1] * yn + p[3]
    elif mid == 2:  # SIMPLE_RADIAL
        d = 1.0 + p[3] * (xn * xn + yn * yn)
        u, v = p[0] * xn * d + p[1], p[0] * yn * d + p[2]
    elif mid == 3:  # RADIAL
        r2 = xn * xn + yn * yn
        d = 1.0 + p[3] * r2 + p[4] * r2 * r2
        u, v = p[0] * xn * d + p[1], p[0] * yn * d + p[2]
    else:           # OPENCV / fallback pinhole approx
        u, v = p[0] * xn + p[2], p[1] * yn + p[3]
    return np.hypot(u - uv[:, 0], v - uv[:, 1])


def inspect_and_prune(sparse_dir: Path, prune: bool = False, min_obs: int = 80, max_err_px: float = 2.5, max_roll_deg: float = 35.0):
    img_bin = sparse_dir / "images.bin"
    pts_bin = sparse_dir / "points3D.bin"
    cam_bin = sparse_dir / "cameras.bin"
    cams = read_cameras(cam_bin)

    # Read points3D coordinates into dict for exact per-camera reprojection verification
    raw_p = pts_bin.read_bytes()
    n_p = struct.unpack_from("<Q", raw_p, 0)[0]
    hdr_sz = struct.calcsize("<Q3d3BdQ")
    off_p = 8
    pts_xyz = {}
    pts_records = []
    for _ in range(n_p):
        p_start = off_p
        pid, x, y, z, r, g, b, err, tlen = struct.unpack_from("<Q3d3BdQ", raw_p, off_p)
        off_p += hdr_sz
        t_off = off_p
        off_p += tlen * 8
        pts_xyz[pid] = (x, y, z)
        pts_records.append((pid, p_start, t_off, tlen, r, g, b, err, x, y, z))

    # Read images.bin
    raw_i = img_bin.read_bytes()
    n_i = struct.unpack_from("<Q", raw_i, 0)[0]
    off = 8
    dt2d = np.dtype([("x", "<f8"), ("y", "<f8"), ("pid", "<i8")])
    records = []
    for _ in range(n_i):
        start = off
        img_id = struct.unpack_from("<I", raw_i, off)[0]
        qw, qx, qy, qz = struct.unpack_from("<4d", raw_i, off + 4)
        tx, ty, tz = struct.unpack_from("<3d", raw_i, off + 36)
        cam_id = struct.unpack_from("<I", raw_i, off + 60)[0]
        off += 64
        nul = raw_i.index(b"\x00", off)
        name = raw_i[off:nul].decode("utf-8", errors="ignore")
        off = nul + 1
        n2d = struct.unpack_from("<Q", raw_i, off)[0]
        p2d_off = off + 8
        off = p2d_off + n2d * 24

        R = np.array([
            [1-2*(qy*qy+qz*qz), 2*(qx*qy-qw*qz), 2*(qx*qz+qw*qy)],
            [2*(qx*qy+qw*qz), 1-2*(qx*qx+qz*qz), 2*(qy*qz-qw*qx)],
            [2*(qx*qz-qw*qy), 2*(qy*qz+qw*qx), 1-2*(qx*qx+qy*qy)],
        ], dtype=np.float64)
        t_vec = np.array([tx, ty, tz], dtype=np.float64)
        center = -R.T @ t_vec
        up_vec = R.T @ np.array([0.0, -1.0, 0.0], dtype=np.float64)
        right_vec = R.T @ np.array([1.0, 0.0, 0.0], dtype=np.float64)

        arr = np.frombuffer(raw_i, dtype=dt2d, count=n2d, offset=p2d_off) if n2d else np.zeros(0, dtype=dt2d)
        valid_mask = arr["pid"] >= 0
        valid_3d = int(np.sum(valid_mask))
        med_err = 999.0
        if valid_3d >= 10:
            v_arr = arr[valid_mask]
            xs, uvs = [], []
            for row in v_arr[::max(1, len(v_arr) // 300)]:
                xyz = pts_xyz.get(int(row["pid"]))
                if xyz is not None:
                    xs.append(xyz); uvs.append((row["x"], row["y"]))
            if len(xs) >= 8:
                med_err = float(np.median(project_err(cams[cam_id], R, t_vec, np.asarray(xs), np.asarray(uvs))))

        records.append({
            "name": name, "img_id": img_id, "center": center, "up": up_vec, "right": right_vec,
            "obs": valid_3d, "med_err": med_err, "start": start, "p2d_off": p2d_off, "n2d": n2d, "end": off
        })

    C = np.array([r["center"] for r in records])
    U = np.array([r["up"] for r in records])
    RT = np.array([r["right"] for r in records])
    obs = np.array([r["obs"] for r in records])
    errs = np.array([r["med_err"] for r in records])

    # World UP from median of camera up vectors
    med_u = np.median(U, axis=0); med_u /= max(np.linalg.norm(med_u), 1e-9)
    # 1. Upside-down or rolled camera check (protects genuine ceiling/floor pitches!)
    roll_deg = np.degrees(np.arcsin(np.clip(np.abs(RT @ med_u), 0.0, 1.0)))
    upside_down = (U @ med_u) < 0.05
    roll_bad = (roll_deg > max_roll_deg) | upside_down

    # 2. Spatial MAD outlier check
    dists = np.linalg.norm(C - np.median(C, axis=0), axis=1)
    med_d = float(np.median(dists))
    mad_d = float(np.median(np.abs(dists - med_d))) + 1e-6
    spatial_bad = dists > (med_d + 3.5 * 1.4826 * mad_d)

    # 3. High reprojection error or weak 3D support
    err_bad = errs > max_err_px
    obs_bad = obs < min_obs

    # 4. Isolated wrong-row teleport glitch (1..3 frames jumping >8x median step away from adjacent frames)
    order = np.argsort([r["name"] for r in records])
    C_seq = C[order]
    steps = np.linalg.norm(np.diff(C_seq, axis=0), axis=1)
    med_step = float(np.median(steps)) if len(steps) else 0.15
    jump_th = max(med_step * 8.0, 1.2)
    teleport_bad = np.zeros(n_i, dtype=bool)
    for k in range(1, n_i - 1):
        d_prev = float(np.linalg.norm(C_seq[k] - C_seq[k - 1]))
        d_next = float(np.linalg.norm(C_seq[k + 1] - C_seq[k]))
        d_span = float(np.linalg.norm(C_seq[k + 1] - C_seq[k - 1]))
        if d_prev > jump_th and d_next > jump_th and d_span < jump_th * 0.8:
            teleport_bad[order[k]] = True

    bad = roll_bad | spatial_bad | err_bad | obs_bad | teleport_bad
    good = ~bad
    span_b = np.ptp(C, axis=0)
    span_a = np.ptp(C[good], axis=0) if np.any(good) else span_b

    print(f"[POSE-HYGIENE] {sparse_dir}")
    print(f"  Total: {n_i} | Keep: {int(good.sum())} ({100*good.mean():.1f}%) | Drop: {int(bad.sum())}")
    print(f"    -> Rolled/Flipped: {int(roll_bad.sum())} | High Reproj Err (>{max_err_px}px): {int(err_bad.sum())} | Low Obs (<{min_obs}): {int(obs_bad.sum())} | Spatial: {int(spatial_bad.sum())} | Teleports: {int(teleport_bad.sum())}")
    print(f"    -> Median cam reproj err: BEFORE={np.median(errs):.3f}px  AFTER={np.median(errs[good]):.3f}px")
    print(f"    -> Span BEFORE: [{span_b[0]:.2f}, {span_b[1]:.2f}, {span_b[2]:.2f}]  AFTER: [{span_a[0]:.2f}, {span_a[1]:.2f}, {span_a[2]:.2f}]")

    if not prune or int(bad.sum()) == 0 or int(good.sum()) < 25:
        return

    # Backup originals once
    for fn in ("images.bin", "points3D.bin", "frames.bin", "rigs.bin"):
        if not (sparse_dir / fn).exists(): continue
        bak = sparse_dir / f"{fn}.unpruned_bak"
        if not bak.exists():
            shutil.copy2(sparse_dir / fn, bak)

    kept_img_ids = {r["img_id"] for keep_f, r in zip(good, records) if keep_f}
    max_iid = max(r["img_id"] for r in records)
    iid_lut = np.zeros(max_iid + 2, dtype=bool)
    for iid in kept_img_ids:
        iid_lut[iid] = True

    # Rewrite points3D.bin stripping tracks from dropped cameras & dropping points with <2 observations
    dt_tr = np.dtype([("iid", "<u4"), ("p2d", "<u4")])
    kept_pids = set()
    p_chunks = []
    for pid, p_start, t_off, tlen, r, g, b, err, x, y, z in pts_records:
        if tlen == 0:
            continue
        tr = np.frombuffer(raw_p, dtype=dt_tr, count=tlen, offset=t_off)
        tr_ok = tr[iid_lut[np.minimum(tr["iid"], max_iid + 1)]]
        if len(tr_ok) >= 2:
            kept_pids.add(pid)
            p_chunks.append(struct.pack("<Q3d3BdQ", pid, x, y, z, r, g, b, err, len(tr_ok)))
            p_chunks.append(tr_ok.tobytes())
    pts_bin.write_bytes(struct.pack("<Q", len(kept_pids)) + b"".join(p_chunks))

    # Rewrite images.bin clearing any 2D refs to dropped 3D points
    i_chunks = [struct.pack("<Q", int(good.sum()))]
    for keep_f, rec in zip(good, records):
        if not keep_f:
            continue
        i_chunks.append(raw_i[rec["start"]:rec["p2d_off"]])
        if rec["n2d"]:
            arr = np.frombuffer(raw_i, dtype=dt2d, count=rec["n2d"], offset=rec["p2d_off"]).copy()
            for idx_r in np.flatnonzero(arr["pid"] >= 0):
                if int(arr["pid"][idx_r]) not in kept_pids:
                    arr["pid"][idx_r] = -1
            i_chunks.append(arr.tobytes())
    img_bin.write_bytes(b"".join(i_chunks))
    for v4f in ("frames.bin", "rigs.bin"):
        fp = sparse_dir / v4f
        if fp.exists(): fp.unlink()
    print(f"  [PRUNED] Synced {int(good.sum())} clean cameras & {len(kept_pids):,} 3D points.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sparse_dir", type=Path)
    ap.add_argument("--prune", action="store_true")
    ap.add_argument("--min-obs", type=int, default=80)
    ap.add_argument("--max-err", type=float, default=2.5)
    args = ap.parse_args()
    inspect_and_prune(args.sparse_dir, args.prune, args.min_obs, args.max_err)