import argparse
from pathlib import Path
import cv2
import numpy as np


def score_frame(img: np.ndarray) -> float:
    h, w = img.shape[:2]
    scale = 720.0 / max(h, w) if max(h, w) > 720 else 1.0
    small = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else img
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    c_hi = float(np.mean(gray > 248))
    c_lo = float(np.mean(gray < 8))
    p_exp = max(0.25, 1.0 - 2.0 * max(0.0, c_hi - 0.08) - 1.5 * max(0.0, c_lo - 0.15))

    gh, gw = max(1, gray.shape[0] // 3), max(1, gray.shape[1] // 3)
    tile_scores = []
    for r in range(3):
        for c in range(3):
            tile = gray[r * gh:(r + 1) * gh, c * gw:(c + 1) * gw]
            if tile.size == 0:
                continue
            gx = cv2.Sobel(tile, cv2.CV_64F, 1, 0, ksize=3)
            gy = cv2.Sobel(tile, cv2.CV_64F, 0, 1, ksize=3)
            tile_scores.append(0.65 * float(np.mean(gx * gx + gy * gy)) + 0.35 * float(cv2.Laplacian(tile, cv2.CV_64F).var()))
    return float(np.median(tile_scores)) * p_exp if tile_scores else 0.0


def resize_cap(img: np.ndarray, max_res: int) -> np.ndarray:
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_res:
        return img
    s = max_res / float(longest)
    return cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)


def extract_frames(src: Path, out_dir: Path, min_frames: int, max_frames: int, max_res: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        imgs = sorted([p for p in src.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        if not imgs:
            raise RuntimeError(f"No images found in {src}")
        step = max(1, len(imgs) // max_frames) if (max_frames > 0 and len(imgs) > max_frames) else 1
        sel_imgs = imgs[::step][:max_frames] if max_frames > 0 else imgs
        for idx, p in enumerate(sel_imgs):
            im = cv2.imread(str(p))
            if im is not None:
                cv2.imwrite(str(out_dir / f"{idx:04d}.jpg"), resize_cap(im, max_res), [cv2.IMWRITE_JPEG_QUALITY, 97])
        print(f"[EXTRACT] Staged images from folder -> {out_dir}")
        return

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {src}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    stride = max(1, int(round(fps / 15.0)))
    print(f"[EXTRACT] Optical-Flow + 3x3 Sharpness: {src.name} | total={total} @ {fps:.1f}fps | stride={stride}")

    indices, travels, scores = [], [], []
    prev_proxy = None
    cum_travel = 0.0
    fidx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if fidx % stride == 0:
            h, w = frame.shape[:2]
            ps = 480.0 / max(h, w) if max(h, w) > 480 else 1.0
            proxy = cv2.cvtColor(cv2.resize(frame, (int(round(w * ps)), int(round(h * ps))), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            diag = float(np.hypot(proxy.shape[1], proxy.shape[0]))
            if prev_proxy is not None:
                flow = cv2.calcOpticalFlowFarneback(prev_proxy, proxy, None, 0.5, 2, 13, 2, 5, 1.1, 0)
                mag = float(np.median(np.hypot(flow[..., 0], flow[..., 1]))) / max(diag, 1.0)
                if mag >= 0.002:
                    cum_travel += min(mag, 0.25)
            prev_proxy = proxy
            indices.append(fidx)
            travels.append(cum_travel)
            scores.append(score_frame(frame))
        fidx += 1

    if not indices:
        cap.release()
        raise RuntimeError(f"No readable frames in {src}")

    total_travel = travels[-1]
    ideal_n = int(round(total_travel / 0.068)) + 1 if total_travel > 0.1 else max(min_frames, len(indices))
    if max_frames > 0:
        target = max(min_frames, min(max_frames, ideal_n, len(indices)))
    else:
        target = max(min_frames, min(ideal_n, len(indices)))
    blur_floor = float(np.percentile(scores, 25))
    edges = np.linspace(0.0, max(total_travel, 1e-6), target + 1)

    chosen = set()
    for b in range(target):
        lo, hi = edges[b], edges[b + 1]
        in_bin = [i for i, t in enumerate(travels) if (lo <= t <= hi if b == target - 1 else lo <= t < hi)]
        if not in_bin:
            continue
        above = [i for i in in_bin if scores[i] >= blur_floor]
        pool = above if above else in_bin
        chosen.add(indices[max(pool, key=lambda i: scores[i])])

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    saved = 0
    fidx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if fidx in chosen:
            cv2.imwrite(str(out_dir / f"{saved:04d}.jpg"), resize_cap(frame, max_res), [cv2.IMWRITE_JPEG_QUALITY, 97])
            saved += 1
        fidx += 1
    cap.release()
    print(f"[EXTRACT] Saved {saved} motion-spaced sharp keyframes (travel={total_travel:.2f}) -> {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("out_dir")
    ap.add_argument("--min-frames", type=int, default=200)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--max-res", type=int, default=3840)
    a = ap.parse_args()
    extract_frames(Path(a.src), Path(a.out_dir), a.min_frames, a.max_frames, a.max_res)