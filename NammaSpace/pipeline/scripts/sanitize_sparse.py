import math
import shutil
import struct
import subprocess
import sys
from pathlib import Path
import numpy as np


def inspect_bin_metrics(folder: Path):
    img_bin = folder / "images.bin"
    pts_bin = folder / "points3D.bin"
    if not img_bin.exists() or not pts_bin.exists():
        return None
    cams = []
    with open(img_bin, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            struct.unpack("<I", f.read(4))
            qw, qx, qy, qz = struct.unpack("<4d", f.read(32))
            tx, ty, tz = struct.unpack("<3d", f.read(24))
            struct.unpack("<I", f.read(4))
            name_b = bytearray()
            while True:
                b = f.read(1)
                if b == b"\x00" or not b:
                    break
                name_b.extend(b)
            n2d = struct.unpack("<Q", f.read(8))[0]
            f.seek(n2d * 24, 1)
            R = np.array([
                [1 - 2*qy*qy - 2*qz*qz, 2*qx*qy - 2*qw*qz, 2*qx*qz + 2*qw*qy],
                [2*qx*qy + 2*qw*qz, 1 - 2*qx*qx - 2*qz*qz, 2*qy*qz - 2*qw*qx],
                [2*qx*qz - 2*qw*qy, 2*qy*qz + 2*qw*qx, 1 - 2*qx*qx - 2*qy*qy],
            ], dtype=np.float64)
            C = -R.T @ np.array([tx, ty, tz], dtype=np.float64)
            cams.append((name_b.decode("utf-8", errors="ignore"), C))
    if len(cams) < 3:
        return None
    cams.sort(key=lambda x: x[0])
    pos = np.array([c[1] for c in cams], dtype=np.float64)
    steps = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    med_step = float(np.median(steps)) if len(steps) else 0.1
    span = np.ptp(pos, axis=0)

    xyzs, errs = [], []
    with open(pts_bin, "rb") as f:
        np3 = struct.unpack("<Q", f.read(8))[0]
        for _ in range(np3):
            f.seek(8, 1)
            x, y, z = struct.unpack("<3d", f.read(24))
            f.seek(3, 1)
            err = struct.unpack("<d", f.read(8))[0]
            tl = struct.unpack("<Q", f.read(8))[0]
            f.seek(tl * 8, 1)
            xyzs.append((x, y, z))
            errs.append(err)
    xyz_a = np.asarray(xyzs, dtype=np.float64) if xyzs else np.zeros((1, 3))
    err_a = np.asarray(errs, dtype=np.float64) if errs else np.array([999.0])
    finite_err = err_a[np.isfinite(err_a)]
    med_err = float(np.median(finite_err)) if len(finite_err) else 999.0
    p95_err = float(np.percentile(finite_err, 95)) if len(finite_err) else 999.0
    med_c = np.median(pos, axis=0)
    max_pt_dist = float(np.max(np.linalg.norm(xyz_a - med_c, axis=1)))
    return {
        "imgs": len(cams),
        "pts": len(xyzs),
        "span": span,
        "max_span": float(np.max(span)),
        "med_step": med_step,
        "max_step": float(np.max(steps)) if len(steps) else 0.0,
        "med_err": med_err,
        "p95_err": p95_err,
        "max_pt_dist": max_pt_dist,
    }


def filter_txt_model(in_txt: Path, out_txt: Path, max_reproj_err: float = 2.5):
    out_txt.mkdir(parents=True, exist_ok=True)
    shutil.copy2(in_txt / "cameras.txt", out_txt / "cameras.txt")

    raw_img = (in_txt / "images.txt").read_text(encoding="utf-8").splitlines()
    img_hdr = [ln for ln in raw_img if ln.lstrip().startswith("#")]
    img_data = [ln for ln in raw_img if not ln.lstrip().startswith("#")]
    if len(img_data) % 2 == 1 and img_data[-1].strip() == "":
        img_data = img_data[:-1]

    records, centers = [], []
    for i in range(0, len(img_data), 2):
        meta = img_data[i].strip()
        pts_line = img_data[i + 1].strip() if i + 1 < len(img_data) else ""
        if not meta:
            continue
        toks = meta.split()
        iid = int(toks[0])
        qw, qx, qy, qz = map(float, toks[1:5])
        tx, ty, tz = map(float, toks[5:8])
        R = np.array([
            [1 - 2*qy*qy - 2*qz*qz, 2*qx*qy - 2*qw*qz, 2*qx*qz + 2*qw*qy],
            [2*qx*qy + 2*qw*qz, 1 - 2*qx*qx - 2*qz*qz, 2*qy*qz - 2*qw*qx],
            [2*qx*qz - 2*qw*qy, 2*qy*qz + 2*qw*qx, 1 - 2*qx*qx - 2*qy*qy],
        ], dtype=np.float64)
        C = -R.T @ np.array([tx, ty, tz], dtype=np.float64)
        if np.all(np.isfinite(C)):
            records.append((iid, meta, pts_line, C))
            centers.append(C)

    if len(records) < 10:
        raise RuntimeError(f"Too few valid cameras ({len(records)}) in sparse model.")

    pos = np.asarray(centers, dtype=np.float64)
    med_c = np.median(pos, axis=0)
    dists = np.linalg.norm(pos - med_c, axis=1)
    med_d = float(np.median(dists))
    mad_d = float(np.median(np.abs(dists - med_d)))
    p75_d = float(np.percentile(dists, 75))
    cam_thresh = max(med_d + 6.0 * max(mad_d, 0.4), p75_d * 2.8, 4.0)

    kept_records = [r for r, d in zip(records, dists) if d <= cam_thresh]
    kept_img_ids = {r[0] for r in kept_records}
    dropped_cams = len(records) - len(kept_records)

    kept_pos = np.asarray([r[3] for r in kept_records], dtype=np.float64)
    cam_diag = max(float(np.linalg.norm(np.ptp(kept_pos, axis=0))), 2.0)
    pt_dist_thresh = max(cam_diag * 4.0, 25.0)
    kept_med_c = np.median(kept_pos, axis=0)

    raw_pts = (in_txt / "points3D.txt").read_text(encoding="utf-8").splitlines()
    pts_comments = [ln for ln in raw_pts if ln.lstrip().startswith("#")]
    kept_pts_lines = []
    kept_pt_ids = set()
    total_pts = 0
    for ln in raw_pts:
        if ln.lstrip().startswith("#") or not ln.strip():
            continue
        total_pts += 1
        toks = ln.split()
        if len(toks) < 10:
            continue
        pid = int(toks[0])
        x, y, z, err = float(toks[1]), float(toks[2]), float(toks[3]), float(toks[7])
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z) and math.isfinite(err)):
            continue
        if err > max_reproj_err or float(np.linalg.norm(np.array([x, y, z]) - kept_med_c)) > pt_dist_thresh:
            continue
        track_toks = toks[8:]
        new_track = []
        for j in range(0, len(track_toks) - 1, 2):
            if int(track_toks[j]) in kept_img_ids:
                new_track.extend([track_toks[j], track_toks[j + 1]])
        if len(new_track) < 4:
            continue
        kept_pt_ids.add(pid)
        kept_pts_lines.append(" ".join(toks[:8] + new_track))

    out_img_lines = list(img_hdr)
    for iid, meta, pts_line, _ in kept_records:
        out_img_lines.append(meta)
        if not pts_line:
            out_img_lines.append("")
        else:
            t = pts_line.split()
            rebuilt = []
            for j in range(0, len(t) - 2, 3):
                rebuilt.extend([t[j], t[j + 1], t[j + 2] if int(t[j + 2]) in kept_pt_ids else "-1"])
            out_img_lines.append(" ".join(rebuilt))

    (out_txt / "images.txt").write_text("\n".join(out_img_lines) + "\n", encoding="utf-8")
    (out_txt / "points3D.txt").write_text("\n".join(pts_comments + kept_pts_lines) + "\n", encoding="utf-8")
    print(f"[SANITIZE] Cameras: {len(kept_records)}/{len(records)} (dropped {dropped_cams}) | Points3D: {len(kept_pt_ids):,}/{total_pts:,}")


def sanitize_and_verify(sparse_dir: Path, max_reproj_err: float = 2.5):
    before = inspect_bin_metrics(sparse_dir)
    if before is None:
        print(f"[SFM-GATE FAIL] Missing binary COLMAP files in {sparse_dir}")
        sys.exit(1)

    tmp_root = sparse_dir.parent / "_sanitize_tmp"
    shutil.rmtree(tmp_root, ignore_errors=True)
    raw_txt, clean_txt, clean_bin, ba_bin = [tmp_root / n for n in ("raw_txt", "clean_txt", "clean_bin", "ba_bin")]
    for d in [raw_txt, clean_txt, clean_bin, ba_bin]:
        d.mkdir(parents=True, exist_ok=True)

    subprocess.run(["colmap", "model_converter", "--input_path", str(sparse_dir), "--output_path", str(raw_txt), "--output_type", "TXT"], check=True)
    filter_txt_model(raw_txt, clean_txt, max_reproj_err=max_reproj_err)
    subprocess.run(["colmap", "model_converter", "--input_path", str(clean_txt), "--output_path", str(clean_bin), "--output_type", "BIN"], check=True)

    mid = inspect_bin_metrics(clean_bin)
    chosen = clean_bin
    skip_ba = (
        mid is not None
        and mid["imgs"] >= 400
        and math.isfinite(mid["med_err"])
        and mid["med_err"] <= 0.75
        and mid["p95_err"] <= 2.2
    )
    if skip_ba:
        print(f"[SANITIZE] Model already sub-pixel calibrated (imgs={mid['imgs']}, med_err={mid['med_err']:.3f}px, p95={mid['p95_err']:.3f}px); skipping redundant CPU BA.")
        res_ba = type("R", (), {"returncode": 1})()
    else:
        ba_help = subprocess.run(["colmap", "bundle_adjuster", "--help"], capture_output=True, text=True)
        bh = (ba_help.stdout or "") + (ba_help.stderr or "")
        ba_cmd = ["colmap", "bundle_adjuster", "--input_path", str(clean_bin), "--output_path", str(ba_bin)]
        for opt, val in [
            ("BundleAdjustment.refine_focal_length", "1"),
            ("BundleAdjustment.refine_principal_point", "0"),
            ("BundleAdjustment.refine_extra_params", "1"),
        ]:
            if f"--{opt}" in bh:
                ba_cmd += [f"--{opt}", val]
        for iter_opt in ("BundleAdjustment.solver_options.max_num_iterations", "BundleAdjustment.max_num_iterations"):
            if f"--{iter_opt}" in bh:
                ba_cmd += [f"--{iter_opt}", "50"]
                break
        try:
            res_ba = subprocess.run(ba_cmd, timeout=300)
        except subprocess.TimeoutExpired:
            print("[SANITIZE] CPU BA hit 300s timeout; keeping verified pre-BA inlier model.")
            res_ba = type("R", (), {"returncode": 1})()
    if res_ba.returncode == 0:
        after_ba = inspect_bin_metrics(ba_bin)
        if (
            after_ba is not None
            and after_ba["imgs"] >= mid["imgs"]
            and math.isfinite(after_ba["med_err"])
            and after_ba["med_err"] <= max(mid["med_err"] * 1.05, 1.15)
            and after_ba["max_span"] <= max(mid["max_span"] * 1.35, 30.0)
        ):
            ba_txt, ba_clean_txt, ba_clean_bin = [tmp_root / n for n in ("ba_txt", "ba_clean_txt", "ba_clean_bin")]
            for d in [ba_txt, ba_clean_txt, ba_clean_bin]:
                d.mkdir(parents=True, exist_ok=True)
            subprocess.run(["colmap", "model_converter", "--input_path", str(ba_bin), "--output_path", str(ba_txt), "--output_type", "TXT"], check=True)
            filter_txt_model(ba_txt, ba_clean_txt, max_reproj_err=max_reproj_err)
            subprocess.run(["colmap", "model_converter", "--input_path", str(ba_clean_txt), "--output_path", str(ba_clean_bin), "--output_type", "BIN"], check=True)
            chosen = ba_clean_bin
            print("[SANITIZE] Adopted post-BA refined inlier model.")

    final = inspect_bin_metrics(chosen)
    for stale in ["rigs.bin", "frames.bin", "rigs.txt", "frames.txt"]:
        sp_stale = sparse_dir / stale
        if sp_stale.exists():
            sp_stale.unlink()
    for fn in ["cameras.bin", "images.bin", "points3D.bin", "rigs.bin", "frames.bin"]:
        if (chosen / fn).exists():
            shutil.copy2(chosen / fn, sparse_dir / fn)
    shutil.rmtree(tmp_root, ignore_errors=True)

    print(
        f"[SANITIZE-FINAL] imgs={final['imgs']} | pts={final['pts']:,} | "
        f"span=[{final['span'][0]:.1f},{final['span'][1]:.1f},{final['span'][2]:.1f}] | "
        f"step_med={final['med_step']:.3f} max={final['max_step']:.2f} | "
        f"med_err={final['med_err']:.3f}px p95={final['p95_err']:.3f}px"
    )
    span_limit = max(220.0 * max(final["med_step"], 0.05), 100.0)
    if final["imgs"] < 20 or final["max_span"] > span_limit or not math.isfinite(final["med_err"]) or final["med_err"] > 1.35 or final["max_pt_dist"] > 1000.0:
        print(f"[SFM-GATE FAIL] Corrupted SfM blocked before Brush (max_span={final['max_span']:.1f}, med_err={final['med_err']:.3f}px)")
        sys.exit(2)
    print("[SFM-GATE PASS] Clean sub-pixel geometry verified.")


if __name__ == "__main__":
    sanitize_and_verify(Path(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) >= 3 else 2.5)