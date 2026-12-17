import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

WORK = Path(__file__).resolve().parent.parent / "work" / "eyeful_apartment_4k_ultra"
CAM_JSON = WORK / "cameras.json"
META_SPARSE = WORK / "meta_colmap_raw" / "sparse" / "0"
IMG_DIR = WORK / "images"
SPARSE0 = WORK / "sparse" / "0"
UNDIST = WORK / "undist"
OUT_DIR = WORK / "out"


def main():
    if not CAM_JSON.exists() or not META_SPARSE.exists():
        print("[FAIL] Missing cameras.json or meta_colmap_raw/sparse/0")
        sys.exit(1)

    # 1. Load exact sensor intrinsics & distortion from Meta cameras.json
    krt_list = json.loads(CAM_JSON.read_text(encoding="utf-8"))["KRT"]
    by_stem = {}
    for entry in krt_list:
        stem = Path(str(entry["cameraId"]).replace("\\", "/")).stem.lower()
        K = entry["K"]
        fx = float(K[0][0])
        fy = float(K[1][1])
        # Handle row-vector K (cx, cy in row 2) or standard K (cx, cy in col 2)
        if abs(float(K[2][0])) > 10.0 or abs(float(K[2][1])) > 10.0:
            cx, cy = float(K[2][0]), float(K[2][1])
        else:
            cx, cy = float(K[0][2]), float(K[1][2])
        dist = [float(x) for x in entry.get("distortion", [])]
        while len(dist) < 5:
            dist.append(0.0)
        by_stem[stem] = {
            "w0": float(entry["width"]),
            "h0": float(entry["height"]),
            "fx": fx, "fy": fy, "cx": cx, "cy": cy,
            "k1": dist[0], "k2": dist[1], "p1": dist[2], "p2": dist[3], "k3": dist[4],
        }

    # Index untouched 4K JPEGs
    imgs_by_stem = {}
    target_w = target_h = 0
    for p in sorted(IMG_DIR.glob("*.jpg")):
        imgs_by_stem[p.stem.lower()] = p.name
        if target_w == 0:
            im = cv2.imread(str(p))
            if im is not None:
                target_h, target_w = im.shape[:2]
    print(f"[CALIB] Untouched 4K images: {len(imgs_by_stem):,} @ {target_w}x{target_h}")

    # 2. Convert Meta's official sparse/0 to TXT
    tmp_raw = WORK / "_fix_txt_raw"
    tmp_new = WORK / "_fix_txt_new"
    for d in (tmp_raw, tmp_new):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        ["colmap", "model_converter", "--input_path", str(META_SPARSE), "--output_path", str(tmp_raw), "--output_type", "TXT"],
        check=True,
    )

    # Read original PINHOLE cameras for before/after comparison
    old_cams = {}
    for ln in (tmp_raw / "cameras.txt").read_text(encoding="utf-8").splitlines():
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        t = ln.split()
        cid = int(t[0])
        w0, h0 = float(t[2]), float(t[3])
        old_cams[cid] = (float(t[4]) * target_w / w0, float(t[5]) * target_h / h0, float(t[6]) * target_w / w0, float(t[7]) * target_h / h0)

    # 3. Map each COLMAP camera_id to its EXACT FULL_OPENCV model from cameras.json & rewrite images.txt filenames
    raw_img = (tmp_raw / "images.txt").read_text(encoding="utf-8").splitlines()
    img_hdr = [ln for ln in raw_img if ln.lstrip().startswith("#")]
    img_data = [ln for ln in raw_img if not ln.lstrip().startswith("#")]
    if len(img_data) % 2 == 1 and img_data[-1].strip() == "":
        img_data = img_data[:-1]

    new_cams = {}
    out_img_lines = list(img_hdr)
    sample_poses = []
    matched = 0

    for i in range(0, len(img_data), 2):
        meta = img_data[i].strip()
        pts_ln = img_data[i + 1].strip() if i + 1 < len(img_data) else ""
        if not meta:
            continue
        toks = meta.split()
        cid = int(toks[8])
        orig_name = " ".join(toks[9:])
        stem = Path(orig_name.replace("\\", "/")).stem.lower()
        jpg_name = imgs_by_stem.get(stem)
        cj = by_stem.get(stem)
        if not jpg_name or not cj:
            continue

        sx = target_w / cj["w0"]
        sy = target_h / cj["h0"]
        if cid not in new_cams:
            new_cams[cid] = (
                cj["fx"] * sx, cj["fy"] * sy, cj["cx"] * sx, cj["cy"] * sy,
                cj["k1"], cj["k2"], cj["p1"], cj["p2"], cj["k3"],
            )
        matched += 1
        out_img_lines.append(" ".join(toks[:9] + [jpg_name]))
        out_img_lines.append(pts_ln)

        if len(sample_poses) < 5:
            qw, qx, qy, qz = map(float, toks[1:5])
            tx, ty, tz = map(float, toks[5:8])
            R = np.array([
                [1 - 2*qy*qy - 2*qz*qz, 2*qx*qy - 2*qw*qz, 2*qx*qz + 2*qw*qy],
                [2*qx*qy + 2*qw*qz, 1 - 2*qx*qx - 2*qz*qz, 2*qy*qz - 2*qw*qx],
                [2*qx*qz - 2*qw*qy, 2*qy*qz + 2*qw*qx, 1 - 2*qx*qx - 2*qy*qy],
            ], dtype=np.float64)
            sample_poses.append((jpg_name, cid, R, np.array([tx, ty, tz], dtype=np.float64)))

    cam_lines = ["# Camera list with one line of data per camera:", "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]"]
    for cid in sorted(new_cams):
        fx, fy, cx, cy, k1, k2, p1, p2, k3 = new_cams[cid]
        cam_lines.append(
            f"{cid} FULL_OPENCV {target_w} {target_h} "
            f"{fx:.8f} {fy:.8f} {cx:.8f} {cy:.8f} {k1:.10f} {k2:.10f} {p1:.10f} {p2:.10f} {k3:.10f} 0 0 0"
        )

    (tmp_new / "cameras.txt").write_text("\n".join(cam_lines) + "\n", encoding="utf-8")
    (tmp_new / "images.txt").write_text("\n".join(out_img_lines) + "\n", encoding="utf-8")
    shutil.copy2(tmp_raw / "points3D.txt", tmp_new / "points3D.txt")
    print(f"[CALIB] Built {len(new_cams)} exact FULL_OPENCV cameras for {matched:,} frames.")
    print(f"  Sample cam 0: OLD PINHOLE={tuple(round(x,2) for x in old_cams[0])}")
    print(f"                NEW OPENCV ={tuple(round(x,2) for x in new_cams[0][:4])} + k1={new_cams[0][4]:.5f}, k2={new_cams[0][5]:.5f}")

    # 4. Corner-Pixel RGB Accuracy Proof (OLD broken PINHOLE vs NEW exact FULL_OPENCV)
    pts_xyz, pts_rgb = [], []
    with open(tmp_raw / "points3D.txt", "r", encoding="utf-8") as f:
        for idx, ln in enumerate(f):
            if ln.startswith("#") or not ln.strip():
                continue
            if idx % 20 == 0:
                t = ln.split()
                pts_xyz.append((float(t[1]), float(t[2]), float(t[3])))
                pts_rgb.append((int(t[4]), int(t[5]), int(t[6])))
    P3 = np.asarray(pts_xyz, dtype=np.float64)
    C3 = np.asarray(pts_rgb, dtype=np.float32)

    old_corner_errs, new_corner_errs = [], []
    for jpg_name, cid, R, t in sample_poses:
        im = cv2.imread(str(IMG_DIR / jpg_name))
        if im is None:
            continue
        im_rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32)
        Pc = (P3 @ R.T) + t
        front = Pc[:, 2] > 0.4
        Pc, Cc = Pc[front], C3[front]
        xn, yn = Pc[:, 0] / Pc[:, 2], Pc[:, 1] / Pc[:, 2]
        r2 = xn * xn + yn * yn
        outer = (r2 > 0.35) & (r2 < 1.2)
        xn, yn, r2, Cc = xn[outer], yn[outer], r2[outer], Cc[outer]

        # OLD broken PINHOLE
        ofx, ofy, ocx, ocy = old_cams[cid]
        ou = np.round(ofx * xn + ocx).astype(int)
        ov = np.round(ofy * yn + ocy).astype(int)
        ok_o = (ou >= 0) & (ou < target_w) & (ov >= 0) & (ov < target_h)
        if np.any(ok_o):
            old_corner_errs.append(float(np.median(np.abs(im_rgb[ov[ok_o], ou[ok_o]] - Cc[ok_o]).mean(axis=1))))

        # NEW exact FULL_OPENCV
        fx, fy, cx, cy, k1, k2, p1, p2, k3 = new_cams[cid]
        rad = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        xd = xn * rad + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
        yd = yn * rad + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
        nu = np.round(fx * xd + cx).astype(int)
        nv = np.round(fy * yd + cy).astype(int)
        ok_n = (nu >= 0) & (nu < target_w) & (nv >= 0) & (nv < target_h)
        if np.any(ok_n):
            new_corner_errs.append(float(np.median(np.abs(im_rgb[nv[ok_n], nu[ok_n]] - Cc[ok_n]).mean(axis=1))))

    print(f"\n[CORNER RGB PROOF] Outer-edge 3D-to-2D RGB L1 error (lower is sharper):")
    print(f"  OLD broken PINHOLE : {np.mean(old_corner_errs):.2f} / 255")
    print(f"  NEW exact OPENCV   : {np.mean(new_corner_errs):.2f} / 255")

    # 5. Write binary sparse/0 and wipe old gain-corrupted undist/ + blurry out/
    shutil.rmtree(SPARSE0, ignore_errors=True)
    SPARSE0.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["colmap", "model_converter", "--input_path", str(tmp_new), "--output_path", str(SPARSE0), "--output_type", "BIN"],
        check=True,
    )
    (SPARSE0 / ".sanitized_ok").write_text("meta_cameras_json_full_opencv", encoding="utf-8")
    shutil.rmtree(tmp_raw, ignore_errors=True)
    shutil.rmtree(tmp_new, ignore_errors=True)

    print("\n[CLEANUP] Removing gain-corrupted undist/ and blurry out/ checkpoints (keeping all 3,924 raw 4K images/)...")
    shutil.rmtree(UNDIST, ignore_errors=True)
    shutil.rmtree(OUT_DIR, ignore_errors=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 6. Fresh distortion-free PINHOLE undistortion from UNTOUCHED 4K images/
    print("\n[UNDISTORT] Running COLMAP image_undistorter on untouched 4K frames with exact FULL_OPENCV...")
    subprocess.run(
        [
            "colmap", "image_undistorter",
            "--image_path", str(IMG_DIR),
            "--input_path", str(SPARSE0),
            "--output_path", str(UNDIST),
            "--output_type", "COLMAP",
            "--max_image_size", "4096",
        ],
        check=True,
    )
    print("\n[DONE] Clean, distortion-free, true-exposure 4K dataset ready in undist/!")


if __name__ == "__main__":
    main()