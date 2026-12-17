import argparse, os, shutil, struct
from pathlib import Path
import numpy as np
from PIL import Image
from huggingface_hub import HfApi, hf_hub_download

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
ROOT = Path(__file__).resolve().parent.parent.parent
REPO = "DL3DV/DL3DV-Benchmark"


def resolve_hash(api: HfApi, prefix: str) -> str:
    prefix = prefix.strip().lower()
    if len(prefix) == 64:
        return prefix
    entries = api.list_repo_tree(REPO, repo_type="dataset", recursive=False)
    matches = [e.path for e in entries if e.path.lower().startswith(prefix)]
    if not matches:
        raise SystemExit(f"[ERR] No scene starting with '{prefix}' found in {REPO}.")
    if len(matches) > 1:
        raise SystemExit(f"[ERR] Prefix '{prefix}' matched multiple scenes: {matches[:5]}.")
    return matches[0]


def rescale_sparse_model(sparse_dir: Path, actual_wh: tuple[int, int]):
    cam_bin = sparse_dir / "cameras.bin"
    img_bin = sparse_dir / "images.bin"
    pts_bin = sparse_dir / "points3D.bin"
    if not cam_bin.exists():
        return

    raw_c = cam_bin.read_bytes()
    n_c = struct.unpack_from("<Q", raw_c, 0)[0]
    _cid, _mid, w0, h0 = struct.unpack_from("<IiQQ", raw_c, 8)
    if (w0, h0) == actual_wh:
        print(f"  COLMAP model already matches images 1:1 ({w0}x{h0})")
        return

    NPARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12}
    sx, sy = actual_wh[0] / w0, actual_wh[1] / h0
    print(f"  Rescaling cameras.bin + images.bin + points3D.bin: {w0}x{h0} -> {actual_wh[0]}x{actual_wh[1]} (sx={sx:.4f}, sy={sy:.4f})")

    # 1. Rescale cameras.bin (upgrade SIMPLE_PINHOLE -> PINHOLE if aspect differs slightly)
    out_c = bytearray(struct.pack("<Q", n_c))
    off = 8
    for _ in range(n_c):
        cid, mid, w, h = struct.unpack_from("<IiQQ", raw_c, off); off += 24
        np_cnt = NPARAMS[mid]
        params = list(struct.unpack_from(f"<{np_cnt}d", raw_c, off)); off += 8 * np_cnt
        nw, nh = actual_wh[0], actual_wh[1]
        if mid == 0 and abs(sx - sy) > 1e-4:
            mid = 1
            params = [params[0] * sx, params[0] * sy, params[1] * sx, params[2] * sy]
        elif mid in (0, 2, 3, 7, 8, 9):
            params[0] *= 0.5 * (sx + sy); params[1] *= sx; params[2] *= sy
        else:
            params[0] *= sx; params[1] *= sy; params[2] *= sx; params[3] *= sy
        out_c += struct.pack("<IiQQ", cid, mid, nw, nh) + struct.pack(f"<{len(params)}d", *params)
    cam_bin.write_bytes(bytes(out_c))

    # 2. Rescale 2D keypoints inside images.bin so bundle adjustment matches 1:1!
    if img_bin.exists():
        raw_i = img_bin.read_bytes()
        n_i = struct.unpack_from("<Q", raw_i, 0)[0]
        off = 8
        chunks = [raw_i[:8]]
        dt2d = np.dtype([("x", "<f8"), ("y", "<f8"), ("pid", "<i8")])
        for _ in range(n_i):
            hdr_start = off
            off += 64  # image_id, qvec(4), tvec(3), camera_id
            nul = raw_i.index(b"\x00", off)
            off = nul + 1
            n2d = struct.unpack_from("<Q", raw_i, off)[0]
            off += 8
            chunks.append(raw_i[hdr_start:off])
            if n2d:
                arr = np.frombuffer(raw_i, dtype=dt2d, count=n2d, offset=off).copy()
                arr["x"] *= sx
                arr["y"] *= sy
                chunks.append(arr.tobytes())
                off += n2d * 24
        img_bin.write_bytes(b"".join(chunks))

    # 3. Rescale stored per-point reprojection error in points3D.bin
    if pts_bin.exists():
        raw_p = pts_bin.read_bytes()
        n_p = struct.unpack_from("<Q", raw_p, 0)[0]
        off = 8
        es = 0.5 * (sx + sy)
        hdr_sz = struct.calcsize("<Q3d3BdQ")
        chunks = [raw_p[:8]]
        for _ in range(n_p):
            pid, x, y, z, r, g, b, err, tlen = struct.unpack_from("<Q3d3BdQ", raw_p, off)
            off += hdr_sz
            chunks.append(struct.pack("<Q3d3BdQ", pid, x, y, z, r, g, b, err * es, tlen))
            tbytes = tlen * 8
            chunks.append(raw_p[off:off + tbytes])
            off += tbytes
        pts_bin.write_bytes(b"".join(chunks))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hash", required=True)
    ap.add_argument("--room", required=True)
    ap.add_argument("--res", choices=["images_2", "images_4", "images"], default="images_2")
    ap.add_argument("--sparse-only", action="store_true", help="Re-download ONLY sparse/0/*.bin (keep existing images)")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise SystemExit('[ERR] HF_TOKEN is empty. Set it with quotes: $env:HF_TOKEN = "hf_..."')

    api = HfApi(token=token)
    scene_hash = resolve_hash(api, args.hash)
    print(f"[1/3] Resolved scene: {scene_hash} -> room '{args.room}'")

    tree = list(api.list_repo_tree(REPO, repo_type="dataset", path_in_repo=f"{scene_hash}/gaussian_splat", recursive=True))
    files = [e.path for e in tree if getattr(e, "size", None) is not None]

    sparse_files = [p for p in files if "/distorted/" not in p and "/sparse/0/" in p and p.endswith(".bin")]
    if not sparse_files:
        sparse_files = [p for p in files if "/distorted/" not in p and "/sparse/" in p and p.endswith((".bin", ".txt"))]
    assert sparse_files, f"No clean COLMAP sparse files found under {scene_hash}/gaussian_splat"

    work = ROOT / "pipeline" / "work" / args.room
    if not args.sparse_only and work.exists():
        shutil.rmtree(work)
    (work / "images").mkdir(parents=True, exist_ok=True)
    (work / "sparse" / "0").mkdir(parents=True, exist_ok=True)

    print(f"[2/3] Downloading {len(sparse_files)} clean COLMAP sparse files...")
    for rp in sparse_files:
        local = Path(hf_hub_download(REPO, rp, repo_type="dataset", token=token))
        shutil.copy2(local, work / "sparse" / "0" / Path(rp).name)

    sample_wh = None
    if args.sparse_only:
        first_img = next((work / "images").glob("*"), None)
        assert first_img, f"No existing images in {work / 'images'}"
        with Image.open(first_img) as im:
            sample_wh = im.size
        n_imgs = len(list((work / "images").glob("*")))
    else:
        order = [args.res] + [r for r in ("images_2", "images_4", "images") if r != args.res]
        img_files, chosen_res = [], ""
        for cand in order:
            hits = sorted(p for p in files if "/distorted/" not in p and f"/{cand}/" in p and p.lower().endswith((".png", ".jpg", ".jpeg")))
            if hits:
                img_files, chosen_res = hits, cand
                break
        assert img_files, f"No image frames found under {scene_hash}/gaussian_splat"
        print(f"      Downloading ONLY {len(img_files)} frames ({chosen_res})...")
        for i, rp in enumerate(img_files, 1):
            local = Path(hf_hub_download(REPO, rp, repo_type="dataset", token=token))
            dst = work / "images" / Path(rp).name
            shutil.copy2(local, dst)
            if sample_wh is None:
                with Image.open(dst) as im:
                    sample_wh = im.size
            if i == 1 or i % 50 == 0 or i == len(img_files):
                print(f"  {i}/{len(img_files)} frames staged ({sample_wh[0]}x{sample_wh[1]})", flush=True)
        n_imgs = len(img_files)

    print("[3/3] Rescaling intrinsics + 2D observations & cleaning HF cache...")
    rescale_sparse_model(work / "sparse" / "0", sample_wh)
    for d in Path(os.path.expanduser(r"~\.cache\huggingface\hub")).glob("datasets--DL3DV--*"):
        shutil.rmtree(d, ignore_errors=True)
    print(f"[OK] Ready to train -> {work} ({n_imgs} frames @ {sample_wh[0]}x{sample_wh[1]})")


if __name__ == "__main__":
    main()