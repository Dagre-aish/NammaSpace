import os
import shutil
import struct
import sys
from pathlib import Path
import numpy as np


def prep_dataset(src_dir: Path, dst_dir: Path, max_images: int = 950, max_init_pts: int = 450000):
    sp_src = src_dir / "sparse"
    if not (sp_src / "images.bin").exists() and (sp_src / "0" / "images.bin").exists():
        sp_src = sp_src / "0"
    if not (sp_src / "images.bin").exists():
        raise FileNotFoundError(f"Missing COLMAP images.bin in {src_dir}")

    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    (dst_dir / "sparse").mkdir(parents=True, exist_ok=True)
    (dst_dir / "images").mkdir(parents=True, exist_ok=True)

    # 1. Copy cameras.bin verbatim (preserves all physical cameras for PPISP)
    shutil.copy2(sp_src / "cameras.bin", dst_dir / "sparse" / "cameras.bin")

    # 2. Subsample images.bin uniformly to <= max_images (~950 frames -> 63+ passes/photo at 60K steps)
    raw_img = (sp_src / "images.bin").read_bytes()
    n_imgs = struct.unpack_from("<Q", raw_img, 0)[0]
    off = 8
    img_records = []
    for _ in range(n_imgs):
        start = off
        off += 4 + 32 + 24 + 4  # id + qvec + tvec + cam_id
        end_name = raw_img.index(b"\x00", off)
        name = raw_img[off:end_name].decode("utf-8", errors="ignore")
        off = end_name + 1
        n_p2d = struct.unpack_from("<Q", raw_img, off)[0]
        off += 8 + n_p2d * 24
        img_records.append((name, raw_img[start:off]))

    if n_imgs > max_images:
        keep_idx = np.linspace(0, n_imgs - 1, max_images, dtype=int)
        kept_imgs = [img_records[i] for i in keep_idx]
    else:
        kept_imgs = img_records

    with open(dst_dir / "sparse" / "images.bin", "wb") as f:
        f.write(struct.pack("<Q", len(kept_imgs)))
        for _, rec in kept_imgs:
            f.write(rec)

    # Hardlink only the kept frames (0 extra disk space) + masks if present
    src_imgs = src_dir / "images"
    src_masks = src_dir / "masks"
    has_masks = src_masks.exists() and any(src_masks.iterdir())
    if has_masks:
        (dst_dir / "masks").mkdir(parents=True, exist_ok=True)

    linked = 0
    for name, _ in kept_imgs:
        s_img = src_imgs / name
        d_img = dst_dir / "images" / name
        d_img.parent.mkdir(parents=True, exist_ok=True)
        if s_img.exists() and not d_img.exists():
            try:
                os.link(s_img, d_img)
            except OSError:
                shutil.copy2(s_img, d_img)
            linked += 1
        if has_masks:
            for m_cand in (src_masks / f"{name}.png", src_masks / f"{Path(name).stem}.png", src_masks / name):
                if m_cand.exists():
                    d_m = dst_dir / "masks" / m_cand.name
                    if not d_m.exists():
                        try:
                            os.link(m_cand, d_m)
                        except OSError:
                            shutil.copy2(m_cand, d_m)
                    break

    # 3. Downsample points3D.bin to <= max_init_pts (~450K) so MCMC has 90%+ growth capacity to refine walls & edges
    p3_src = sp_src / "points3D.bin"
    raw_p3 = p3_src.read_bytes()
    n_pts = struct.unpack_from("<Q", raw_p3, 0)[0]
    if n_pts <= max_init_pts:
        shutil.copy2(p3_src, dst_dir / "sparse" / "points3D.bin")
        kept_pts = n_pts
    else:
        keep_set = set(np.linspace(0, n_pts - 1, max_init_pts, dtype=int).tolist())
        off = 8
        out_chunks = [struct.pack("<Q", len(keep_set))]
        for idx in range(n_pts):
            start = off
            off += 8 + 24 + 3 + 8  # id + xyz + rgb + err
            tlen = struct.unpack_from("<Q", raw_p3, off)[0]
            off += 8 + tlen * 8
            if idx in keep_set:
                out_chunks.append(raw_p3[start:off])
        (dst_dir / "sparse" / "points3D.bin").write_bytes(b"".join(out_chunks))
        kept_pts = len(keep_set)

    print(
        f"[LF-PREP] Prepared {dst_dir.name}: {len(kept_imgs):,}/{n_imgs:,} images ({linked:,} linked) | "
        f"{kept_pts:,}/{n_pts:,} init SfM points (MCMC has full growth headroom)"
    )


if __name__ == "__main__":
    prep_dataset(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        int(sys.argv[3]) if len(sys.argv) >= 4 else 950,
        int(sys.argv[4]) if len(sys.argv) >= 5 else 450000,
    )