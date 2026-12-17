import os
import shutil
import struct
import sys
from pathlib import Path
import cv2
import numpy as np


def score_sharpness(img_path: Path) -> float:
    im = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if im is None or im.size == 0:
        return 0.0
    s = 320.0 / max(im.shape) if max(im.shape) > 320 else 1.0
    sm = cv2.resize(im, (int(round(im.shape[1] * s)), int(round(im.shape[0] * s))), interpolation=cv2.INTER_AREA) if s < 1.0 else im
    return float(cv2.Laplacian(sm, cv2.CV_64F).var())


def link_or_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def filter_blurry_dataset(src_dir: Path, dst_dir: Path, rel_thresh: float = 0.35, max_drop_frac: float = 0.12):
    sp_in = src_dir / "sparse"
    if not (sp_in / "images.bin").exists() and (sp_in / "0" / "images.bin").exists():
        sp_in = sp_in / "0"
    img_in = src_dir / "images"
    if not (sp_in / "images.bin").exists() or not img_in.exists():
        print(f"[BLUR-FILTER] Missing COLMAP images.bin or images dir in {src_dir}; skipping.")
        return

    raw = (sp_in / "images.bin").read_bytes()
    n_imgs = struct.unpack_from("<Q", raw, 0)[0]
    records = []
    off = 8
    for _ in range(n_imgs):
        rec_start = off
        off += 4 + 32 + 24 + 4  # image_id, qvec, tvec, camera_id
        name_end = raw.index(b"\x00", off)
        name = raw[off:name_end].decode("utf-8", errors="ignore")
        off = name_end + 1
        n2d = struct.unpack_from("<Q", raw, off)[0]
        off += 8 + n2d * 24
        records.append((name, raw[rec_start:off]))

    if len(records) < 30:
        print(f"[BLUR-FILTER] Small dataset ({len(records)} frames); keeping all.")
        return

    scored = []
    for idx, (name, _) in enumerate(records):
        p = img_in / name.replace("\\", "/")
        scored.append((score_sharpness(p) if p.exists() else 0.0, idx, name))

    vals = np.array([s for s, _, _ in scored], dtype=np.float64)
    med = float(np.median(vals[vals > 0])) if np.any(vals > 0) else 0.0
    cutoff = rel_thresh * med

    # Drop only genuinely blurry frames (< 35% of median sharpness), capped at max_drop_frac
    blur_candidates = sorted([(s, idx, name) for s, idx, name in scored if s < cutoff], key=lambda x: x[0])
    max_drop = int(len(records) * max_drop_frac)
    drop_set = {idx for _, idx, _ in blur_candidates[:max_drop]}

    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    sp_out = dst_dir / "sparse"
    img_out = dst_dir / "images"
    sp_out.mkdir(parents=True, exist_ok=True)
    img_out.mkdir(parents=True, exist_ok=True)

    # Copy ONLY cameras.bin, filtered images.bin, and points3D.bin (never stale rigs.bin/frames.bin)
    for fn in ("cameras.bin", "points3D.bin"):
        if (sp_in / fn).exists():
            shutil.copy2(sp_in / fn, sp_out / fn)

    kept_recs = [rec for idx, rec in enumerate(records) if idx not in drop_set]
    out_bytes = bytearray(struct.pack("<Q", len(kept_recs)))
    for name, chunk in kept_recs:
        out_bytes += chunk
        rel = name.replace("\\", "/")
        src_img = img_in / rel
        if src_img.exists():
            link_or_copy(src_img, img_out / rel)
        src_mask = src_dir / "masks" / (rel + ".png")
        if src_mask.exists():
            link_or_copy(src_mask, dst_dir / "masks" / (rel + ".png"))
        src_mask2 = src_dir / "masks" / rel
        if src_mask2.exists():
            link_or_copy(src_mask2, dst_dir / "masks" / rel)

    (sp_out / "images.bin").write_bytes(bytes(out_bytes))
    print(f"[BLUR-FILTER] Kept {len(kept_recs)}/{len(records)} sharp frames (dropped {len(drop_set)} blurry < {cutoff:.1f}, median={med:.1f}) -> {dst_dir.name}")


if __name__ == "__main__":
    filter_blurry_dataset(Path(sys.argv[1]), Path(sys.argv[2]))
