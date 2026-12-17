import argparse, json, subprocess, tempfile
from pathlib import Path
import cv2
import numpy as np


def probe(vpath: Path) -> dict:
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,codec_name,r_frame_rate,duration,color_transfer",
        "-of", "json", str(vpath),
    ]
    return json.loads(subprocess.check_output(cmd, text=True))["streams"][0]


def extract_motion_adaptive(vpath: Path, trim_start: float, trim_end: float, target: int, max_width: int, tmp_dir: Path) -> list[Path]:
    info = probe(vpath)
    dur = float(info.get("duration") or 0.0)
    xfer = (info.get("color_transfer") or "").lower()
    is_hdr = xfer in ("arib-std-b67", "smpte2084")

    ts = min(trim_start, dur * 0.12)
    te = min(trim_end, dur * 0.12)
    usable = max(1.0, dur - ts - te)
    sample_fps = max(1.8, min(4.5, (target * 2.2) / usable))

    print(
        f"[PART] {vpath.name}: {info.get('width')}x{info.get('height')} ({info.get('codec_name')}, {dur:.1f}s / {dur/60:.1f}m) "
        f"| trim [{ts:.1f}s .. {dur-te:.1f}s] ({usable:.1f}s usable) -> scan @ {sample_fps:.2f} fps, target={target}",
        flush=True,
    )

    vf_base = [f"fps={sample_fps:.3f}", f"scale='min({max_width},iw)':-2:flags=lanczos"]
    vf_hdr = [
        f"fps={sample_fps:.3f}",
        "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0:peak=10,zscale=t=bt709:m=bt709:r=full,format=rgb24",
        f"scale='min({max_width},iw)':-2:flags=lanczos",
    ]
    base_cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{ts:.2f}", "-t", f"{usable:.2f}", "-i", str(vpath)]
    rc = subprocess.run(base_cmd + ["-vf", ",".join(vf_hdr if is_hdr else vf_base), "-q:v", "2", str(tmp_dir / "raw_%05d.jpg")]).returncode
    if rc != 0:
        subprocess.run(base_cmd + ["-vf", ",".join(vf_base), "-q:v", "2", str(tmp_dir / "raw_%05d.jpg")], check=True)

    raws = sorted(tmp_dir.glob("raw_*.jpg"))
    if not raws:
        raise RuntimeError(f"0 frames extracted from {vpath}")

    laps, mots, prev_g = [], [], None
    for p in raws:
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        small = cv2.resize(g, (360, max(120, int(360 * g.shape[0] / max(1, g.shape[1])))))
        laps.append(float(cv2.Laplacian(small, cv2.CV_64F).var()))
        if prev_g is not None:
            flow = cv2.calcOpticalFlowFarneback(prev_g, small, None, 0.5, 2, 11, 2, 5, 1.1, 0)
            mots.append(float(np.median(np.hypot(flow[..., 0], flow[..., 1]))))
        else:
            mots.append(0.0)
        prev_g = small

    laps = np.asarray(laps, dtype=np.float64)
    mots = np.asarray(mots, dtype=np.float64)
    lap_norm = laps / max(float(np.percentile(laps, 90)), 1.0)
    qual = (0.65 * np.minimum(lap_norm, 1.5)) + (1.0 / (1.0 + 0.45 * mots))

    cap_mot = max(12.0, float(np.percentile(mots, 95)))
    step = np.where(mots < 0.35, 0.0, np.minimum(mots, cap_mot))
    cum = np.cumsum(step)
    n_pick = min(target, len(raws))

    chosen = []
    if cum[-1] > 1.0:
        edges = np.linspace(0.0, cum[-1], n_pick + 1)
        for b0, b1 in zip(edges[:-1], edges[1:]):
            idx = np.where((cum >= b0) & (cum <= b1))[0]
            if len(idx) == 0:
                continue
            best = int(idx[int(np.argmax(qual[idx]))])
            if not chosen or best != chosen[-1]:
                chosen.append(best)
    else:
        for b in np.array_split(np.arange(len(raws)), n_pick):
            chosen.append(int(b[int(np.argmax(qual[b]))]))

    print(f"       -> kept {len(chosen)}/{len(raws)} crisp frames (pauses skipped)", flush=True)
    return [raws[i] for i in chosen]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video1", type=Path)
    ap.add_argument("video2", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--total-target", type=int, default=1200)
    ap.add_argument("--max-width", type=int, default=1920)
    args = ap.parse_args()

    d1 = max(1.0, float(probe(args.video1).get("duration") or 1.0))
    d2 = max(1.0, float(probe(args.video2).get("duration") or 1.0))
    t2 = max(180, min(args.total_target - 300, int(round(args.total_target * (d2 / (d1 + d2))))))
    t1 = args.total_target - t2

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for old in args.out_dir.glob("*"):
        if old.is_file():
            old.unlink()

    with tempfile.TemporaryDirectory() as td:
        td1, td2 = Path(td) / "p1", Path(td) / "p2"
        td1.mkdir(); td2.mkdir()
        # Trim 3s start & 4s storage-full cutoff on Part 1; 3s start & 3s stop on Part 2
        f1 = extract_motion_adaptive(args.video1, 3.0, 4.0, t1, args.max_width, td1)
        f2 = extract_motion_adaptive(args.video2, 3.0, 3.0, t2, args.max_width, td2)

        idx = 0
        for src in f1:
            idx += 1
            (args.out_dir / f"frame_{idx:05d}.jpg").write_bytes(src.read_bytes())
        seam_frame = idx
        for src in f2:
            idx += 1
            (args.out_dir / f"frame_{idx:05d}.jpg").write_bytes(src.read_bytes())

    meta = {"part1_frames": len(f1), "part2_frames": len(f2), "seam_frame": seam_frame, "total_frames": idx}
    (args.out_dir.parent / "seam_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[INGEST-2PART] Saved {idx} continuous frames (Part 1: 1..{seam_frame} | Part 2: {seam_frame+1}..{idx}) -> {args.out_dir}")


if __name__ == "__main__":
    main()