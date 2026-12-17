"""2-second top-down visual sanity check for COLMAP sparse/0 BEFORE spending GPU time on 3DGS.
Shows walls/desks (sparse 3D points), camera walking path (Blue->Green->Red), and red dashed jump lines.
Usage: python pipeline/scripts/check_sfm_visual.py <sparse_dir> <out_png>
"""
import struct, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw


def render_topdown(sparse_dir: Path, out_png: Path):
    img_bin, pts_bin = sparse_dir / "images.bin", sparse_dir / "points3D.bin"
    raw_i = img_bin.read_bytes()
    n_i = struct.unpack_from("<Q", raw_i, 0)[0]
    off = 8
    cams, ups, names = [], [], []
    for _ in range(n_i):
        qw, qx, qy, qz = struct.unpack_from("<4d", raw_i, off + 4)
        tx, ty, tz = struct.unpack_from("<3d", raw_i, off + 36)
        off += 64
        nul = raw_i.index(b"\x00", off)
        names.append(raw_i[off:nul].decode("utf-8", errors="ignore"))
        off = nul + 1
        n2d = struct.unpack_from("<Q", raw_i, off)[0]
        off += 8 + n2d * 24
        R = np.array([
            [1-2*(qy*qy+qz*qz), 2*(qx*qy-qw*qz), 2*(qx*qz+qw*qy)],
            [2*(qx*qy+qw*qz), 1-2*(qx*qx+qz*qz), 2*(qy*qz-qw*qx)],
            [2*(qx*qz-qw*qy), 2*(qy*qz+qw*qx), 1-2*(qx*qx+qy*qy)],
        ], dtype=np.float64)
        cams.append(-R.T @ np.array([tx, ty, tz]))
        ups.append(R.T @ np.array([0.0, -1.0, 0.0]))

    order = np.argsort(names)
    C = np.asarray(cams)[order]
    U = np.asarray(ups)[order]
    up = np.median(U, axis=0); up /= max(np.linalg.norm(up), 1e-9)
    ref = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(up, ref); e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)

    # Read up to 60K sparse 3D points for wall/desk outlines
    raw_p = pts_bin.read_bytes()
    n_p = struct.unpack_from("<Q", raw_p, 0)[0]
    hdr_sz = struct.calcsize("<Q3d3BdQ")
    off_p, stride = 8, max(1, n_p // 60000)
    pts = []
    for k in range(n_p):
        _, x, y, z, _, _, _, _, tlen = struct.unpack_from("<Q3d3BdQ", raw_p, off_p)
        off_p += hdr_sz + tlen * 8
        if k % stride == 0:
            pts.append((x, y, z))
    P = np.asarray(pts, dtype=np.float64)

    cu, cv = C @ e1, C @ e2
    pu, pv = P @ e1, P @ e2
    # Tight bounds around cameras + nearby walls
    u_lo, u_hi = np.percentile(cu, 1) - 3.0, np.percentile(cu, 99) + 3.0
    v_lo, v_hi = np.percentile(cv, 1) - 3.0, np.percentile(cv, 99) + 3.0
    span = max(u_hi - u_lo, v_hi - v_lo, 2.0)

    W, H = 1000, 900
    pad = 70
    scale = (min(W, H) - 2 * pad) / span
    u_mid, v_mid = 0.5 * (u_lo + u_hi), 0.5 * (v_lo + v_hi)

    def to_px(u, v):
        return (int(W * 0.5 + (u - u_mid) * scale), int(H * 0.5 - (v - v_mid) * scale))

    im = Image.new("RGB", (W, H), (10, 12, 18))
    px = im.load()
    # Plot 3D wall/desk points in soft steel-blue
    for u, v in zip(pu, pv):
        x, y = to_px(u, v)
        if 0 <= x < W and 0 <= y < H:
            px[x, y] = (110, 130, 165)

    draw = ImageDraw.Draw(im)
    steps = np.linalg.norm(np.diff(C, axis=0), axis=1)
    med_s = float(np.median(steps)) if len(steps) else 0.1
    jump_th = max(med_s * 7.0, 1.2)
    jumps = 0

    # Draw camera trajectory (Cyan -> Lime -> Gold) + bright RED lines on jumps/cuts
    for i in range(len(C) - 1):
        p0, p1 = to_px(cu[i], cv[i]), to_px(cu[i + 1], cv[i + 1])
        if steps[i] > jump_th:
            jumps += 1
            draw.line([p0, p1], fill=(255, 55, 75), width=2)
        else:
            t = i / max(len(C) - 1, 1)
            col = (int(40 + 215 * t), int(230 - 60 * t), int(255 - 210 * t))
            draw.line([p0, p1], fill=col, width=3)
    for i in range(len(C)):
        x, y = to_px(cu[i], cv[i])
        draw.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(255, 255, 255))

    verdict = "CLEAN CONTINUOUS LOOP — SAFE TO TRAIN" if jumps <= 2 else f"WARNING: {jumps} PAUSE JUMPS / POSSIBLE DOUBLE-WALL FOLD"
    v_col = (80, 240, 150) if (n_i >= 150 and jumps <= 2) else (255, 95, 95)
    draw.rectangle([16, 14, W - 16, 72], fill=(16, 20, 30), outline=(60, 75, 100))
    draw.text((28, 22), f"{sparse_dir}  |  Cams: {n_i}  |  3D Pts: {n_p:,}  |  Jumps: {jumps}", fill=(230, 238, 250))
    draw.text((28, 44), f"VERDICT: {verdict}", fill=v_col)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_png)
    print(f"[SFM-MAP] {out_png} | Cams={n_i} | Jumps={jumps} | {verdict}")


if __name__ == "__main__":
    render_topdown(Path(sys.argv[1]), Path(sys.argv[2]))