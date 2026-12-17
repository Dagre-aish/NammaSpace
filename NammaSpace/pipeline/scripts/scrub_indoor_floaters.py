import argparse, shutil, struct
from pathlib import Path
import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree


def load_cam_centers(images_bin: Path) -> np.ndarray:
    raw = images_bin.read_bytes()
    n = struct.unpack_from("<Q", raw, 0)[0]
    off, cams = 8, []
    for _ in range(n):
        _, qw, qx, qy, qz, tx, ty, tz, _ = struct.unpack_from("<idddddddi", raw, off)
        off += 64
        nul = raw.index(b"\x00", off)
        off = nul + 1
        n2d = struct.unpack_from("<Q", raw, off)[0]
        off += 8 + n2d * 24
        nrm = max(float(np.sqrt(qw*qw + qx*qx + qy*qy + qz*qz)), 1e-12)
        qw, qx, qy, qz = qw/nrm, qx/nrm, qy/nrm, qz/nrm
        R = np.array([
            [1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qw*qz), 2*(qx*qz + qw*qy)],
            [2*(qx*qy + qw*qz), 1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qw*qx)],
            [2*(qx*qz - qw*qy), 2*(qy*qz + qw*qx), 1 - 2*(qx*qx + qy*qy)],
        ], dtype=np.float64)
        cams.append(-R.T @ np.array([tx, ty, tz], dtype=np.float64))
    return np.asarray(cams, dtype=np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("room")
    args = ap.parse_args()

    work = Path(__file__).resolve().parent.parent / "work" / args.room
    out_dir = work / "out"
    img_bins = [
        work / "undist" / "sparse" / "images.bin",
        work / "undist" / "sparse" / "0" / "images.bin",
        work / "sparse" / "0" / "images.bin",
    ]
    img_bin = next((p for p in img_bins if p.exists()), None)
    assert img_bin is not None, f"No images.bin found under {work}"

    cands = [
        p for p in out_dir.rglob("*.ply")
        if p.name.lower() not in ("cleaned.ply", "edited.ply", "mesh_src.ply")
        and p.stat().st_size > 1_000_000
    ]
    assert cands, f"No trained >1MB PLY found in {out_dir}"
    ply_path = max(cands, key=lambda p: (p.stat().st_mtime, p.stat().st_size))

    cams = load_cam_centers(img_bin)
    cmin = np.percentile(cams, 2, axis=0)
    cmax = np.percentile(cams, 98, axis=0)
    room_diag = float(np.linalg.norm(cmax - cmin))
    assert room_diag > 0.1, f"Degenerate camera span: {room_diag}"

    with open(ply_path, "rb") as f:
        v = PlyData.read(f, mmap=False)["vertex"].data.copy()

    n_total = len(v)
    xyz = np.column_stack([v["x"], v["y"], v["z"]]).astype(np.float64)
    op = 1.0 / (1.0 + np.exp(-np.clip(np.asarray(v["opacity"], dtype=np.float64), -30.0, 30.0)))
    sc = np.sort(
        np.exp(np.clip(np.column_stack([v["scale_0"], v["scale_1"], v["scale_2"]]).astype(np.float64), -20.0, 10.0)),
        axis=1,
    )
    s_mid, s_max = sc[:, 1], sc[:, 2]
    elong = s_max / np.maximum(s_mid, 1e-7)

    keep = np.isfinite(xyz).all(axis=1) & np.isfinite(op) & np.isfinite(s_max)

    # 1. Strip near-invisible haze wisps (<3% opacity)
    m_fog = keep & (op < 0.03)
    keep &= ~m_fog

    # 2. Kill giant blurry halos & mid-air billboard clouds (scale-invariant)
    m_halo = keep & ((s_max > 0.042 * room_diag) | ((s_max > 0.022 * room_diag) & (op < 0.60)))
    keep &= ~m_halo

    # 3. Kill spiky needles/streaks (checks s_max/s_mid so flat wall discs stay untouched)
    m_spike = keep & ((elong > 6.5) | ((elong > 4.0) & (op < 0.45)))
    keep &= ~m_spike

    # 4. Kill & damp view-dependent SH glare explosions
    f_rest_cols = [c for c in v.dtype.names if c.startswith("f_rest_")]
    m_sh = np.zeros(n_total, dtype=bool)
    if f_rest_cols:
        fr = np.column_stack([v[c] for c in f_rest_cols]).astype(np.float32)
        sh_rms = np.sqrt(np.mean(fr * fr, axis=1))
        sh_cut = max(0.32, float(np.percentile(sh_rms[keep], 98.5)))
        m_sh = keep & (sh_rms > sh_cut) & (op < 0.65)
        keep &= ~m_sh
        semi = keep & (op < 0.45)
        for c in f_rest_cols:
            v[c][semi] = np.clip(v[c][semi], -0.45, 0.45)

    # 5. Clear air bubble right around walked cameras + far outside-room junk
    cam_tree = cKDTree(cams)
    d_cam, _ = cam_tree.query(xyz, k=1, workers=-1)
    pad = 0.55 * room_diag
    in_box = np.all((xyz >= (cmin - pad)) & (xyz <= (cmax + pad)), axis=1)
    m_air = keep & ((d_cam < 0.042 * room_diag) | (~in_box))
    keep &= ~m_air

    # 6. Drop isolated floating blobs far from real solid surfaces
    idx_k = np.where(keep)[0]
    n_iso = 0
    if len(idx_k) > 2000:
        pt_tree = cKDTree(xyz[idx_k])
        dists, _ = pt_tree.query(xyz[idx_k], k=9, workers=-1)
        d8 = dists[:, 8]
        iso = (d8 > 0.038 * room_diag) | ((d8 > 0.022 * room_diag) & (op[idx_k] < 0.65))
        n_iso = int(np.sum(iso))
        keep[idx_k[iso]] = False

    n_keep = int(np.sum(keep))
    assert n_keep > int(0.25 * n_total), f"Safety abort: filter kept only {n_keep}/{n_total} splats."

    bak = ply_path.with_suffix(".raw_bak")
    if not bak.exists():
        shutil.copy2(ply_path, bak)
    PlyData([PlyElement.describe(v[keep], "vertex")], text=False).write(str(ply_path))

    # Remove stale cleaned/tiny PLYs so --export-only re-exports from scrubbed PLY
    for stale in out_dir.rglob("*.ply"):
        if stale != ply_path and (stale.name.lower() == "cleaned.ply" or stale.stat().st_size < 1_000_000):
            stale.unlink(missing_ok=True)

    print(
        f"[SCRUB-OK] {ply_path.name}: kept {n_keep:,}/{n_total:,} ({100*n_keep/n_total:.1f}%) | "
        f"Fog={int(m_fog.sum()):,} | Halos={int(m_halo.sum()):,} | Spikes={int(m_spike.sum()):,} | "
        f"SH-Glare={int(m_sh.sum()):,} | Air/OOB={int(m_air.sum()):,} | Isolated={n_iso:,} | diag={room_diag:.2f}"
    )


if __name__ == "__main__":
    main()