import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS = ROOT / "pipeline" / "scripts"
S3_BASE = "https://fb-baas-f32eacb9-8abb-11eb-b2b8-4857dd089e15.s3.amazonaws.com"
S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


def s3_list_objects(prefix: str) -> list[tuple[str, int]]:
    """Lists all (key, size) entries under an S3 prefix using public ListObjectsV2 XML."""
    items: list[tuple[str, int]] = []
    token = None
    while True:
        params = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            params["continuation-token"] = token
        url = f"{S3_BASE}/?{urllib.parse.urlencode(params)}"
        with urllib.request.urlopen(url, timeout=60) as resp:
            xml_bytes = resp.read()
        root = ET.fromstring(xml_bytes)
        for content in root.findall("s3:Contents", S3_NS):
            key = content.findtext("s3:Key", default="", namespaces=S3_NS)
            size = int(content.findtext("s3:Size", default="0", namespaces=S3_NS))
            if key and not key.endswith("/"):
                items.append((key, size))
        is_trunc = root.findtext("s3:IsTruncated", default="false", namespaces=S3_NS)
        if is_trunc.lower() != "true":
            break
        token = root.findtext("s3:NextContinuationToken", default="", namespaces=S3_NS)
        if not token:
            break
    return items


def download_one(key: str, expected_size: int, dst: Path) -> tuple[bool, str]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and expected_size > 0 and dst.stat().st_size == expected_size:
        return True, "cached"

    url = f"{S3_BASE}/{urllib.parse.quote(key, safe='/')}"
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(1, 5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "NammaSpace-Downloader/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, length=1024 * 256)
            if expected_size > 0 and tmp.stat().st_size != expected_size:
                raise IOError(f"Size mismatch: got {tmp.stat().st_size}, expected {expected_size}")
            tmp.replace(dst)
            return True, "downloaded"
        except Exception as e:
            tmp.unlink(missing_ok=True)
            if attempt == 4:
                return False, f"{key}: {e}"
            time.sleep(1.5 * attempt)
    return False, f"{key}: unknown error"


def download_batch(jobs: list[tuple[str, int, Path]], label: str, workers: int = 24):
    total = len(jobs)
    total_mb = sum(s for _, s, _ in jobs) / (1024 * 1024)
    print(f"\n[S3] {label}: {total:,} files ({total_mb:.1f} MB) with {workers} threads...", flush=True)
    done = cached = failed = 0
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(download_one, k, sz, dst) for k, sz, dst in jobs]
        for fut in concurrent.futures.as_completed(futs):
            ok, status = fut.result()
            done += 1
            if not ok:
                failed += 1
                print(f"  [ERR] {status}", flush=True)
            elif status == "cached":
                cached += 1
            if done % 100 == 0 or done == total:
                dt = max(0.1, time.perf_counter() - t0)
                print(f"  [{done}/{total}] cached={cached} failed={failed} ({dt:.1f}s)", flush=True)
    if failed > 0:
        raise RuntimeError(f"{failed} file(s) failed to download for {label}. Re-run to resume.")


def scale_camera_line(line: str, target_w: int, target_h: int) -> str:
    toks = line.strip().split()
    cid = toks[0]
    model = toks[1].upper()
    w0, h0 = float(toks[2]), float(toks[3])
    params = [float(x) for x in toks[4:]]

    sx = target_w / max(1.0, w0)
    sy = target_h / max(1.0, h0)
    sf = 0.5 * (sx + sy)

    if model in {"SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"}:
        params[0] *= sf
        params[1] *= sx
        params[2] *= sy
    elif model in {"PINHOLE", "OPENCV", "FULL_OPENCV", "OPENCV_FISHEYE", "FOV", "THIN_PRISM_FISHEYE"}:
        params[0] *= sx
        params[1] *= sy
        params[2] *= sx
        params[3] *= sy
    else:
        params[0] *= sx
        if len(params) >= 4:
            params[1] *= sy
            params[2] *= sx
            params[3] *= sy

    p_str = " ".join(f"{v:.10g}" for v in params)
    return f"{cid} {model} {target_w} {target_h} {p_str}"


def prepare_meta_colmap(raw_colmap_dir: Path, img_dir: Path, out_sparse_dir: Path) -> bool:
    """Finds Meta's downloaded sparse model, flattens filenames to match img_dir, scales intrinsics to exact JPEG size."""
    src_sparse = None
    for cand in [raw_colmap_dir, raw_colmap_dir / "sparse", raw_colmap_dir / "sparse" / "0"]:
        if (cand / "cameras.bin").exists() or (cand / "cameras.txt").exists():
            src_sparse = cand
            break
    if src_sparse is None:
        for hit in raw_colmap_dir.rglob("cameras.bin"):
            src_sparse = hit.parent
            break
    if src_sparse is None:
        for hit in raw_colmap_dir.rglob("cameras.txt"):
            src_sparse = hit.parent
            break
    if src_sparse is None:
        print("[COLMAP] No prebuilt Meta COLMAP sparse model found on S3; run_namma.py will run CUDA SfM.")
        return False

    print(f"[COLMAP] Found official Meta sparse model at {src_sparse}", flush=True)

    # Index downloaded flat images by exact filename and by stem (handles .exr -> .jpg and subfolder stripping)
    by_name: dict[str, str] = {}
    by_stem: dict[str, str] = {}
    sample_wh = None
    for p in sorted(img_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            by_name[p.name.lower()] = p.name
            by_stem[p.stem.lower()] = p.name
            if sample_wh is None:
                im = cv2.imread(str(p))
                if im is not None:
                    sample_wh = (im.shape[1], im.shape[0])

    if not by_name or sample_wh is None:
        raise RuntimeError(f"No readable images found in {img_dir}")
    target_w, target_h = sample_wh
    print(f"[COLMAP] Downloaded frame resolution: {target_w}x{target_h} ({len(by_name):,} frames)", flush=True)

    tmp_txt = out_sparse_dir.parent / "_meta_txt_raw"
    tmp_fix = out_sparse_dir.parent / "_meta_txt_fixed"
    for d in (tmp_txt, tmp_fix):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)

    if (src_sparse / "cameras.bin").exists():
        subprocess.run(
            ["colmap", "model_converter", "--input_path", str(src_sparse), "--output_path", str(tmp_txt), "--output_type", "TXT"],
            check=True,
        )
    else:
        for fn in ("cameras.txt", "images.txt", "points3D.txt"):
            if (src_sparse / fn).exists():
                shutil.copy2(src_sparse / fn, tmp_txt / fn)

    # 1. Scale cameras.txt intrinsics to exact downloaded JPEG size
    cam_lines_out = []
    for ln in (tmp_txt / "cameras.txt").read_text(encoding="utf-8").splitlines():
        if not ln.strip() or ln.lstrip().startswith("#"):
            cam_lines_out.append(ln)
        else:
            cam_lines_out.append(scale_camera_line(ln, target_w, target_h))
    (tmp_fix / "cameras.txt").write_text("\n".join(cam_lines_out) + "\n", encoding="utf-8")

    # 2. Rewrite images.txt filenames to match flat img_dir + scale 2D keypoint coordinates if present
    # First read original camera sizes so 2D keypoints stay consistent
    orig_cam_sizes: dict[int, tuple[float, float]] = {}
    for ln in (tmp_txt / "cameras.txt").read_text(encoding="utf-8").splitlines():
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        t = ln.split()
        orig_cam_sizes[int(t[0])] = (float(t[2]), float(t[3]))

    raw_img_lines = (tmp_txt / "images.txt").read_text(encoding="utf-8").splitlines()
    img_hdr = [ln for ln in raw_img_lines if ln.lstrip().startswith("#")]
    img_data = [ln for ln in raw_img_lines if not ln.lstrip().startswith("#")]
    if len(img_data) % 2 == 1 and img_data[-1].strip() == "":
        img_data = img_data[:-1]

    matched = skipped = 0
    kept_img_ids: set[int] = set()
    out_img_lines = list(img_hdr)

    for i in range(0, len(img_data), 2):
        meta = img_data[i].strip()
        pts_ln = img_data[i + 1].strip() if i + 1 < len(img_data) else ""
        if not meta:
            continue
        toks = meta.split()
        iid = int(toks[0])
        cid = int(toks[8])
        orig_name = " ".join(toks[9:])
        base = Path(orig_name.replace("\\", "/")).name
        stem = Path(base).stem

        resolved = by_name.get(base.lower()) or by_stem.get(stem.lower())
        if not resolved:
            skipped += 1
            continue

        matched += 1
        kept_img_ids.add(iid)
        out_img_lines.append(" ".join(toks[:9] + [resolved]))

        if pts_ln:
            w0, h0 = orig_cam_sizes.get(cid, (float(target_w), float(target_h)))
            sx, sy = target_w / max(1.0, w0), target_h / max(1.0, h0)
            if abs(sx - 1.0) > 1e-4 or abs(sy - 1.0) > 1e-4:
                pt_toks = pts_ln.split()
                for j in range(0, len(pt_toks) - 2, 3):
                    pt_toks[j] = f"{float(pt_toks[j]) * sx:.4f}"
                    pt_toks[j + 1] = f"{float(pt_toks[j + 1]) * sy:.4f}"
                out_img_lines.append(" ".join(pt_toks))
            else:
                out_img_lines.append(pts_ln)
        else:
            out_img_lines.append("")

    (tmp_fix / "images.txt").write_text("\n".join(out_img_lines) + "\n", encoding="utf-8")

    # 3. Copy/filter points3D.txt
    pts_path = tmp_txt / "points3D.txt"
    pts_kept = 0
    if pts_path.exists():
        pts_out = []
        for ln in pts_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip() or ln.lstrip().startswith("#"):
                pts_out.append(ln)
                continue
            toks = ln.split()
            if len(toks) < 10:
                continue
            tr = toks[8:]
            new_tr = []
            for j in range(0, len(tr) - 1, 2):
                if int(tr[j]) in kept_img_ids:
                    new_tr.extend([tr[j], tr[j + 1]])
            if len(new_tr) >= 4:
                pts_out.append(" ".join(toks[:8] + new_tr))
                pts_kept += 1
        (tmp_fix / "points3D.txt").write_text("\n".join(pts_out) + "\n", encoding="utf-8")
    else:
        (tmp_fix / "points3D.txt").write_text("# 3D point list\n", encoding="utf-8")

    print(f"[COLMAP] Matched {matched:,} posed images (skipped {skipped:,}) | 3D points: {pts_kept:,}", flush=True)
    if matched < max(30, int(0.5 * len(by_name))):
        print("[WARN] Too few images matched Meta COLMAP model; falling back to fresh CUDA SfM.")
        shutil.rmtree(tmp_txt, ignore_errors=True)
        shutil.rmtree(tmp_fix, ignore_errors=True)
        return False

    shutil.rmtree(out_sparse_dir, ignore_errors=True)
    out_sparse_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["colmap", "model_converter", "--input_path", str(tmp_fix), "--output_path", str(out_sparse_dir), "--output_type", "BIN"],
        check=True,
    )
    shutil.rmtree(tmp_txt, ignore_errors=True)
    shutil.rmtree(tmp_fix, ignore_errors=True)

    # Mark sanitized so run_namma.py preserves Meta's exact ground-truth poses
    (out_sparse_dir / ".sanitized_ok").write_text("meta_eyeful_gt", encoding="utf-8")
    return True


def run_step(title: str, cmd: list[str]):
    print(f"\n==================== {title} ====================", flush=True)
    r = subprocess.run(cmd)
    if r.returncode != 0:
        print(f"[FAIL] {title} exited with code {r.returncode}")
        sys.exit(r.returncode)


def main():
    ap = argparse.ArgumentParser(description="Download full Meta Eyeful Tower scene + run Namma Space Ultra max settings")
    ap.add_argument("--scene", default="apartment", help="Eyeful Tower scene name (e.g. apartment, riverview, kitchen, office1a)")
    ap.add_argument("--room", default="", help="Output venue slug (default: eyeful_<scene>_ultra)")
    ap.add_argument("--res", choices=["1k", "2k", "4k"], default="2k", help="JPEG tier: 2k (1368x2048, best speed/sharpness) or 4k (2736x4096)")
    ap.add_argument("--profile", choices=["check", "fast", "finals", "max", "ultra"], default="ultra")
    ap.add_argument("--workers", type=int, default=24, help="Parallel S3 download threads")
    ap.add_argument("--skip-download", action="store_true", help="Reuse already downloaded frames in work/<room>/images")
    args = ap.parse_args()

    scene = args.scene.strip()
    room = args.room.strip() or f"eyeful_{scene}_ultra"
    work = ROOT / "pipeline" / "work" / room
    img_dir = work / "images"
    meta_colmap_dir = work / "meta_colmap_raw"
    sparse0 = work / "sparse" / "0"
    venue_dir = ROOT / "viewer" / "public" / "venues" / room

    for d in (img_dir, meta_colmap_dir, venue_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Download ALL frames + official COLMAP files from Meta's public S3 bucket
    if not args.skip_download:
        img_prefix = f"EyefulTower/{scene}/images-jpeg-{args.res}/"
        img_objs = [
            (k, sz) for k, sz in s3_list_objects(img_prefix)
            if Path(k).suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]
        if not img_objs:
            raise RuntimeError(f"No images found at s3://.../{img_prefix}. Check scene name '{scene}'.")

        img_jobs = [(k, sz, img_dir / Path(k).name) for k, sz in img_objs]
        download_batch(img_jobs, f"EyefulTower/{scene} ({args.res.upper()} ALL FRAMES)", workers=args.workers)

        colmap_prefix = f"EyefulTower/{scene}/colmap/"
        all_colmap = s3_list_objects(colmap_prefix)
        sparse_names = {"cameras.bin", "cameras.txt", "images.bin", "images.txt", "points3d.bin", "points3d.txt"}
        colmap_objs = [
            (k, sz) for k, sz in all_colmap
            if Path(k).name.lower() in sparse_names and "dense" not in k.lower() and "stereo" not in k.lower()
        ]
        if not colmap_objs:
            colmap_objs = [(k, sz) for k, sz in all_colmap if Path(k).name.lower() in sparse_names]
        if colmap_objs:
            colmap_jobs = [
                (k, sz, meta_colmap_dir / k[len(colmap_prefix):])
                for k, sz in colmap_objs
            ]
            download_batch(colmap_jobs, f"EyefulTower/{scene} (Sparse COLMAP Poses ONLY)", workers=6)
        else:
            print(f"[WARN] No sparse cameras/images/points3D found under {colmap_prefix}. Sample keys:", [k for k, _ in all_colmap[:12]])

    # 2. Prepare ground-truth COLMAP poses scaled to exact downloaded JPEG resolution
    if not (sparse0 / "cameras.bin").exists():
        prepare_meta_colmap(meta_colmap_dir, img_dir, sparse0)

    # 3. Run full Namma Space v5 Ultra pipeline (Undistort -> Brush 5M/60k/SH3 -> Clean -> SOG v2)
    #    Skip auto-POI inside run_namma so we run it AFTER rebuilding the floor-sealed architectural mesh.
    max_res_px = {"1k": "1200", "2k": "2200", "4k": "4096"}[args.res]
    run_step(
        f"Stage A: Namma Space {args.profile.upper()} Training & Photoreal SOG v2 ({room})",
        [
            sys.executable, str(ROOT / "pipeline" / "run_namma.py"),
            "--room", room,
            "--profile", args.profile,
            "--max-res", max_res_px,
            "--people-mode", "skip",
            "--no-blur-pii",
            "--florence2",
            "--skip-viewer",
        ],
    )

    # Summary
    pois = json.loads((venue_dir / "pois.json").read_text(encoding="utf-8-sig"))
    sog_mb = (venue_dir / "scene.sog").stat().st_size / (1024 * 1024)
    glb_mb = (venue_dir / "scene.collision.glb").stat().st_size / (1024 * 1024)
    print("\n==================== FULL EYEFUL ULTRA COMPLETE ====================")
    print(f"  Venue ID   : {room}")
    print(f"  Frames     : {len(list(img_dir.glob('*.jpg'))):,} ({args.res.upper()} native)")
    print(f"  Visual SOG : {sog_mb:.2f} MB (SH3)")
    print(f"  Collision  : {glb_mb:.2f} MB (floor-sealed multi-room GLB)")
    print(f"  POIs ({len(pois):2d})  : {[p['name'] for p in pois]}")
    print("====================================================================")


if __name__ == "__main__":
    main()