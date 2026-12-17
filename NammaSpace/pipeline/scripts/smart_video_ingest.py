import argparse, json, subprocess, tempfile
from pathlib import Path
import cv2
import numpy as np


def probe_video(vpath: Path) -> dict:
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,color_transfer,duration",
        "-of", "json", str(vpath),
    ]
    return json.loads(subprocess.check_output(cmd, text=True))["streams"][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--target", type=int, default=700)
    ap.add_argument("--max-width", type=int, default=1920)
    ap.add_argument("--no-autorotate", action="store_true", help="Ignore container displaymatrix rotation metadata")
    ap.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270], help="Clockwise rotation in degrees")
    args = ap.parse_args()

    info = probe_video(args.video)
    xfer = (info.get("color_transfer") or "").lower()
    is_hdr = xfer in ("arib-std-b67", "smpte2084")
    dur = float(info.get("duration") or 120.0)
    # Scan at 2.5-5.0 fps so sharp frames exist through every doorway turn
    sample_fps = max(2.0, min(5.0, (args.target * 2.5) / max(dur, 1.0)))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for old in args.out_dir.glob("*"):
        if old.is_file():
            old.unlink()

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        rot_filters = {0: [], 90: ["transpose=1"], 180: ["transpose=1", "transpose=1"], 270: ["transpose=2"]}[args.rotate]
        vf_base = [f"fps={sample_fps:.3f}", *rot_filters, f"scale='min({args.max_width},iw)':-2:flags=lanczos"]
        vf_hdr = [
            f"fps={sample_fps:.3f}",
            *rot_filters,
            "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0:peak=10,zscale=t=bt709:m=bt709:r=full,format=rgb24",
            f"scale='min({args.max_width},iw)':-2:flags=lanczos",
        ]
        print(f"[INGEST] {args.video.name}: {info.get('width')}x{info.get('height')}, {dur:.1f}s -> scanning @ {sample_fps:.2f} fps...", flush=True)
        in_opts = ["-noautorotate"] if args.no_autorotate else []
        rc = subprocess.run(["ffmpeg", "-y", "-v", "error", *in_opts, "-i", str(args.video), "-vf", ",".join(vf_hdr if is_hdr else vf_base), "-q:v", "2", str(tmp / "raw_%05d.jpg")]).returncode
        if rc != 0:
            subprocess.run(["ffmpeg", "-y", "-v", "error", *in_opts, "-i", str(args.video), "-vf", ",".join(vf_base), "-q:v", "2", str(tmp / "raw_%05d.jpg")], check=True)

        raws = sorted(tmp.glob("raw_*.jpg"))
        if not raws:
            raise SystemExit("FFmpeg extracted 0 frames.")

        laps, mots, prev_g = [], [], None
        for p in raws:
            g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            small = cv2.resize(g, (360, max(120, int(360 * g.shape[0] / max(1, g.shape[1])))))
            laps.append(float(cv2.Laplacian(small, cv2.CV_64F).var()))
            if prev_g is not None:
                flow = cv2.calcOpticalFlowFarneback(prev_g, small, None, 0.5, 2, 11, 2, 5, 1.1, 0)
                mots.append(float(np.percentile(np.hypot(flow[..., 0], flow[..., 1]), 85)))
            else:
                mots.append(0.0)
            prev_g = small

        laps = np.asarray(laps, dtype=np.float64)
        mots = np.asarray(mots, dtype=np.float64)
        lap_norm = laps / max(float(np.percentile(laps, 90)), 1.0)
        qual = (0.65 * np.minimum(lap_norm, 1.5)) + (1.0 / (1.0 + 0.45 * mots))

        cap_mot = max(12.0, float(np.percentile(mots, 95)))
        base_step = 0.15 * max(float(np.median(mots)), 0.5)
        step = np.maximum(np.where(mots < 0.35, 0.0, np.minimum(mots, cap_mot)), base_step)
        cum = np.cumsum(step)
        n_pick = min(args.target, len(raws))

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

        for out_i, src_i in enumerate(chosen, 1):
            (args.out_dir / f"frame_{out_i:05d}.jpg").write_bytes(raws[src_i].read_bytes())
        print(f"[INGEST] Motion-adaptive kept {len(chosen)}/{len(raws)} crisp frames -> {args.out_dir}")


if __name__ == "__main__":
    main()