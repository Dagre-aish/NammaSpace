import json, math, zipfile
from pathlib import Path
import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent.parent
VENUES, WORK = ROOT / "viewer" / "public" / "venues", ROOT / "pipeline" / "work"


def real_sog_tilt_and_overlap(vdir: Path):
    v = json.loads((vdir / "venue.json").read_text(encoding="utf-8-sig"))
    sr = v.get("sog_rotation_euler", [0.0, 0.0, math.pi])
    signs = np.array([
        -1.0 if abs(sr[1]) > 1.5 or abs(sr[2]) > 1.5 else 1.0,
        -1.0 if abs(sr[0]) > 1.5 or abs(sr[2]) > 1.5 else 1.0,
        -1.0 if abs(sr[0]) > 1.5 or abs(sr[1]) > 1.5 else 1.0,
    ])
    with zipfile.ZipFile(vdir / "scene.sog", "r") as zf:
        meta = json.loads(zf.read("meta.json"))
        im_l = np.asarray(Image.open(zf.open("means_l.webp")).convert("RGB"), dtype=np.uint16)
        im_u = np.asarray(Image.open(zf.open("means_u.webp")).convert("RGB"), dtype=np.uint16)
        q = ((im_u << 8) | im_l).reshape(-1, 3).astype(np.float64) / 65535.0
        mins, maxs = np.asarray(meta["means"]["mins"]), np.asarray(meta["means"]["maxs"])
        n = mins + q * (maxs - mins)
        pts = (np.sign(n) * (np.exp(np.abs(n)) - 1.0))[::max(1, len(q) // 25000)] * signs

    m = trimesh.load(str(vdir / "scene.collision.glb"), force="mesh")
    if isinstance(m, trimesh.Scene):
        m = m.dump(concatenate=True)
    verts = np.asarray(m.vertices, dtype=np.float64)
    in_b = np.all((pts >= verts.min(axis=0) - 0.3) & (pts <= verts.max(axis=0) + 0.3), axis=1)
    sub = pts[in_b] if int(np.sum(in_b)) >= 200 else pts
    d, _ = cKDTree(verts).query(sub, k=1)
    overlap_cm = float(np.median(d)) * 100.0

    fy = float(v.get("floor_height", 0.0))
    fl = sub[(sub[:, 1] >= fy - 0.25) & (sub[:, 1] <= fy + 0.25)]
    tilt = 99.0
    if len(fl) >= 80:
        rng = np.random.default_rng(7)
        s = fl[rng.choice(len(fl), min(len(fl), 3000), replace=False)]
        best_n, best_c = np.array([0.0, 1.0, 0.0]), -1
        for _ in range(250):
            p0, p1, p2 = s[rng.choice(len(s), 3, replace=False)]
            nv = np.cross(p1 - p0, p2 - p0)
            nl = np.linalg.norm(nv)
            if nl < 1e-6:
                continue
            nv /= nl
            if nv[1] < 0:
                nv = -nv
            if nv[1] < 0.85:
                continue
            cnt = int(np.sum(np.abs((s - p0) @ nv) < 0.03))
            if cnt > best_c:
                best_c, best_n = cnt, nv
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(best_n[1])))))
    return tilt, overlap_cm, len(m.faces), v.get("scale_source", "unknown")


print(f"{'VENUE':<24} {'REG%':>6} {'ERR':>6} {'TILT':>6} {'OVLP':>7} {'TRIS':>7} {'WALK%':>6} {'SOG/MOB':>11} {'POIS':>4} STATUS")
print("-" * 112)
for vdir in sorted(VENUES.iterdir()):
    if not vdir.is_dir() or not (vdir / "scene.sog").exists() or not (vdir / "venue.json").exists():
        continue
    name = vdir.name
    rep_p = WORK / name / "benchmark_report.json"
    rep = json.loads(rep_p.read_text(encoding="utf-8")) if rep_p.exists() else {}
    qa = rep.get("colmap_qa", {})
    reg = float(qa.get("registration_pct", 0.0))
    raw_err = qa.get("mean_reprojection_error_px")
    err = 99.0 if raw_err is None else float(raw_err)
    tilt, ovlp_cm, tris, scale_src = real_sog_tilt_and_overlap(vdir)

    cells = json.loads((vdir / "nav_grid.json").read_text(encoding="utf-8-sig")).get("cells", []) if (vdir / "nav_grid.json").exists() else []
    walk_pct = (100.0 * sum(1 for c in cells if c == 0) / len(cells)) if cells else 0.0
    pois = json.loads((vdir / "pois.json").read_text(encoding="utf-8-sig")) if (vdir / "pois.json").exists() else []
    sog_mb = (vdir / "scene.sog").stat().st_size / (1024**2)
    mob_p = vdir / "scene.mobile.sog"
    mob_str = f"{mob_p.stat().st_size / (1024**2):.1f}M" if mob_p.exists() else "none"

    poi_st_p = WORK / name / "poi_extra_status.json"
    poi_extra_fail = False
    if poi_st_p.exists():
        poi_extra_fail = json.loads(poi_st_p.read_text(encoding="utf-8")).get("status") != "OK"

    flags = [f for cond, f in [
        (reg < 85.0, "LOW-REG"),
        (err > 1.25, "HIGH-ERR"),
        (tilt > 2.5, "TILTED"),
        (ovlp_cm > 10.0, "MISALIGNED"),
        (tris > 120000, "HEAVY-MESH"),
        (walk_pct < 12.0, "LOW-WALK"),
        (len(pois) == 0, "0-POIS"),
        (str(scale_src).startswith("eye_height_"), "UNCALIBRATED-SCALE"),
        (poi_extra_fail, "POI-EXTRA-FAIL"),
    ] if cond]
    print(f"{name:<24} {reg:>5.1f}% {err:>6.3f} {tilt:>5.2f}° {ovlp_cm:>5.1f}cm {tris:>7,d} {walk_pct:>5.1f}% {sog_mb:>4.1f}/{mob_str:<5} {len(pois):>4d} {'PASS' if not flags else 'WARN: ' + ','.join(flags)}")