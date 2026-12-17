import argparse
import json
import math
import re
import shutil
import struct
from pathlib import Path
import cv2
import numpy as np
import torch
import trimesh

ROOT = Path(__file__).resolve().parent.parent.parent
MODELS = ROOT / "pipeline" / "models"

# COCO class -> (Display Name, Category, priority, max_count, min_conf, h_min_m, h_max_m, min_aspect_h_over_w, max_aspect_h_over_w)
COCO_SPECS = {
    "bed":          ("Bed",          "Seating",    10, 2, 0.36, 0.15, 1.25, 0.20, 2.80),
    "couch":        ("Sofa",         "Seating",     9, 2, 0.36, 0.15, 1.20, 0.20, 2.50),
    "tv":           ("TV / Monitor", "Facilities",  8, 3, 0.40, 0.45, 2.00, 0.30, 2.00),
    "refrigerator": ("Refrigerator", "Storage",     8, 1, 0.40, 0.45, 2.15, 0.90, 3.80),
    "oven":         ("Kitchen Oven", "Facilities",  7, 1, 0.38, 0.35, 1.45, 0.40, 2.20),
    "microwave":    ("Microwave",    "Facilities",  6, 1, 0.40, 0.65, 1.90, 0.30, 1.60),
    "sink":         ("Kitchen Sink", "Facilities",  7, 2, 0.36, 0.55, 1.35, 0.25, 2.00),
    "toilet":       ("Bathroom",     "Facilities",  8, 1, 0.38, 0.15, 1.15, 0.35, 2.60),
    "dining table": ("Desk / Table", "Academic",    7, 3, 0.35, 0.35, 1.25, 0.20, 2.00),
    "laptop":       ("Workstation",  "Academic",    6, 2, 0.42, 0.50, 1.35, 0.30, 2.00),
    "potted plant": ("Plant",        "Landmark",    4, 2, 0.38, 0.15, 1.60, 0.35, 3.20),
    "chair":        ("Desk Chair",   "Seating",     3, 3, 0.38, 0.20, 1.15, 0.45, 3.00),
}


def euler_playcanvas_to_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = map(math.radians, (rx_deg, ry_deg, rz_deg))
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return (Rz @ Ry @ Rx) @ np.diag([-1.0, -1.0, 1.0])


def read_pinhole(sparse_dir: Path):
    cams = {}
    with open(sparse_dir / "cameras.bin", "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            cid = struct.unpack("<I", f.read(4))[0]
            mid = struct.unpack("<i", f.read(4))[0]
            w, h = struct.unpack("<QQ", f.read(16))
            np_cnt = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8}.get(mid, 4)
            params = struct.unpack(f"<{np_cnt}d", f.read(8 * np_cnt))
            fx, fy, cx, cy = (params[:4] if mid == 1 else (params[0], params[0], params[1], params[2]))
            cams[cid] = (w, h, fx, fy, cx, cy)
    imgs = []
    with open(sparse_dir / "images.bin", "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            struct.unpack("<I", f.read(4))
            qw, qx, qy, qz = struct.unpack("<4d", f.read(32))
            tx, ty, tz = struct.unpack("<3d", f.read(24))
            cid = struct.unpack("<I", f.read(4))[0]
            nb = bytearray()
            while True:
                b = f.read(1)
                if b == b"\x00" or not b:
                    break
                nb.extend(b)
            f.seek(struct.unpack("<Q", f.read(8))[0] * 24, 1)
            R = np.array([
                [1 - 2*qy*qy - 2*qz*qz, 2*qx*qy - 2*qw*qz, 2*qx*qz + 2*qw*qy],
                [2*qx*qy + 2*qw*qz, 1 - 2*qx*qx - 2*qz*qz, 2*qy*qz - 2*qw*qx],
                [2*qx*qz - 2*qw*qy, 2*qy*qz + 2*qw*qx, 1 - 2*qx*qx - 2*qy*qy],
            ], dtype=np.float64)
            C = -R.T @ np.array([tx, ty, tz], dtype=np.float64)
            imgs.append((nb.decode("utf-8", errors="ignore"), cid, R, C))
    imgs.sort(key=lambda x: x[0])
    return cams, imgs


def cuda_raycast(origin: torch.Tensor, direction: torch.Tensor, v0: torch.Tensor, e1: torch.Tensor, e2: torch.Tensor):
    h = torch.cross(direction.unsqueeze(0).expand_as(e2), e2, dim=1)
    a = (e1 * h).sum(dim=1)
    valid = a.abs() > 1e-6
    f = torch.where(valid, 1.0 / torch.where(valid, a, torch.ones_like(a)), torch.zeros_like(a))
    s = origin.unsqueeze(0) - v0
    u = f * (s * h).sum(dim=1)
    q = torch.cross(s, e1, dim=1)
    v = f * (direction.unsqueeze(0) * q).sum(dim=1)
    t = f * (e2 * q).sum(dim=1)
    hit = valid & (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & ((u + v) <= 1.0) & (t > 0.45) & (t < 9.5)
    if not torch.any(hit):
        return None, None
    t_min = float(t[hit].min().item())
    return (origin + direction * t_min).detach().cpu().numpy(), t_min


def nearest_walkable_approach(pos: np.ndarray, nav_grid: dict | None, floor_y: float):
    if not nav_grid or not nav_grid.get("cells"):
        return [round(float(pos[0]), 3), round(float(floor_y), 3), round(float(pos[2]), 3)]
    w, h, cs = int(nav_grid["width"]), int(nav_grid["height"]), float(nav_grid["cellSize"])
    ox, oz = float(nav_grid["originX"]), float(nav_grid["originZ"])
    cells = np.asarray(nav_grid["cells"], dtype=np.uint8).reshape(h, w)
    free = np.argwhere(cells == 0)
    if len(free) == 0:
        return [round(float(pos[0]), 3), round(float(floor_y), 3), round(float(pos[2]), 3)]
    wx = ox + (free[:, 1] + 0.5) * cs
    wz = oz + (free[:, 0] + 0.5) * cs
    idx = int(np.argmin((wx - pos[0]) ** 2 + (wz - pos[2]) ** 2))
    return [round(float(wx[idx]), 3), round(float(nav_grid.get("floorY", floor_y)), 3), round(float(wz[idx]), 3)]


def yaw_facing_quat(from_pt: list[float], to_pt: list[float]) -> list[float]:
    dx, dz = to_pt[0] - from_pt[0], to_pt[2] - from_pt[2]
    yaw = math.atan2(-dx, -dz) if (dx * dx + dz * dz) > 1e-4 else 0.0
    return [0.0, round(math.sin(yaw * 0.5), 4), 0.0, round(math.cos(yaw * 0.5), 4)]


def run_auto_pois(room: str, conf: float, max_frames: int, use_sam2: bool, use_florence2: bool):
    work = ROOT / "pipeline" / "work" / room
    venue_dir = ROOT / "viewer" / "public" / "venues" / room
    vjson = json.loads((venue_dir / "venue.json").read_text(encoding="utf-8-sig"))
    glb_path = venue_dir / "scene.collision.glb"
    undist_imgs = work / "undist" / "images"
    sparse_dir = work / "undist" / "sparse"
    nav_grid = json.loads((venue_dir / "nav_grid.json").read_text(encoding="utf-8-sig")) if (venue_dir / "nav_grid.json").exists() else None
    if not glb_path.exists() or not (sparse_dir / "images.bin").exists():
        return

    R_lvl = euler_playcanvas_to_matrix(*vjson["rotation"])
    scale = float(vjson["scale"])
    trans = np.asarray(vjson["translation"], dtype=np.float64)
    floor_y = float(vjson.get("floor_height", 0.0))

    mesh = trimesh.load(str(glb_path), force="mesh")
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate([g for g in mesh.geometry.values() if isinstance(g, trimesh.Trimesh)])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tris = torch.tensor(mesh.triangles, dtype=torch.float32, device=device)
    v0, e1, e2 = tris[:, 0, :], tris[:, 1, :] - tris[:, 0, :], tris[:, 2, :] - tris[:, 0, :]

    from ultralytics import YOLO
    MODELS.mkdir(parents=True, exist_ok=True)
    yw = MODELS / "yolo11m.pt"
    detector = YOLO(str(yw) if yw.exists() else "yolo11m.pt")
    if not yw.exists() and Path("yolo11m.pt").exists():
        shutil.move("yolo11m.pt", str(yw))
    print(f"[POI-3D] High-precision COCO YOLO11m + 9-ray median lifting | {len(tris):,} GLB tris on {device.type}")

    cams, imgs = read_pinhole(sparse_dir)
    sample = imgs[::max(1, len(imgs) // max_frames)][:max_frames]

    hits = []
    for fname, cid, R_cw, C_w in sample:
        img_p = undist_imgs / fname
        if not img_p.exists() or cid not in cams:
            continue
        im = cv2.imread(str(img_p))
        if im is None:
            continue
        im_h, im_w = im.shape[:2]
        im_area = float(im_h * im_w)
        w, h, fx, fy, cx, cy = cams[cid]
        res = detector.predict(im, conf=0.40, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            continue
        orig_t = torch.tensor(scale * (R_lvl @ C_w) + trans, dtype=torch.float32, device=device)

        for b in res.boxes:
            cls_name = str(detector.names[int(b.cls.item())]).lower()
            if cls_name not in COCO_SPECS:
                continue
            score = float(b.conf.item())
            _, _, _, _, min_c, h_min, h_max, a_min, a_max = COCO_SPECS[cls_name]
            if score < min_c:
                continue
            x1, y1, x2, y2 = b.xyxy[0].cpu().numpy().tolist()
            bw, bh = x2 - x1, y2 - y1
            if (bw * bh) / im_area < 0.012:
                continue
            aspect = bh / max(bw, 1.0)
            if not (a_min <= aspect <= a_max):
                continue

            pts9, depths9 = [], []
            for fx_off in (0.36, 0.50, 0.64):
                for fy_off in (0.36, 0.50, 0.64):
                    u_px, v_px = x1 + fx_off * bw, y1 + fy_off * bh
                    ray_v = R_lvl @ (R_cw.T @ np.array([(u_px - cx) / fx, (v_px - cy) / fy, 1.0], dtype=np.float64))
                    ray_v /= max(np.linalg.norm(ray_v), 1e-8)
                    pt3, t_d = cuda_raycast(orig_t, torch.tensor(ray_v, dtype=torch.float32, device=device), v0, e1, e2)
                    if pt3 is not None:
                        pts9.append(pt3); depths9.append(t_d)
            if len(pts9) < 5 or float(np.std(depths9)) > 0.38:
                continue
            med_pt = np.median(pts9, axis=0)
            rel_y = float(med_pt[1]) - floor_y
            if h_min <= rel_y <= h_max:
                hits.append((cls_name, score, med_pt))

    # Same-class 3D clustering
    clusters = []
    for cls_name, score, pt3 in hits:
        matched = False
        for cl in clusters:
            if cl["cls"] == cls_name and np.linalg.norm(cl["mean"] - pt3) < 0.90:
                cl["pts"].append(pt3); cl["scores"].append(score)
                cl["mean"] = np.median(cl["pts"], axis=0)
                matched = True
                break
        if not matched:
            clusters.append({"cls": cls_name, "pts": [pt3], "scores": [score], "mean": pt3.copy()})

    print(f"[POI-3D] High-precision 9-ray hits: {len(hits)} | Multi-view clusters: {len(clusters)}")
    min_views = 3 if sum(1 for c in clusters if len(c["pts"]) >= 3) >= 4 else 2
    clusters = [c for c in clusters if len(c["pts"]) >= min_views]
    # Rank by (class semantic priority, multi-view support * mean confidence)
    clusters.sort(key=lambda c: (COCO_SPECS[c["cls"]][2], len(c["pts"]) * float(np.mean(c["scores"]))), reverse=True)

    # Cross-class 3D NMS (prevents Chair stacking on top of Sofa/Bed or duplicate labels on one object!)
    selected_clusters = []
    counts: dict[str, int] = {}
    for cl in clusters:
        raw_cls = cl["cls"]
        disp_name, cat, prio, cap, *_ = COCO_SPECS[raw_cls]
        if counts.get(disp_name, 0) >= cap:
            continue
        # Suppress if within 1.10m XZ of an already accepted higher-priority landmark
        too_close = False
        for prev in selected_clusters:
            d_xz = float(np.linalg.norm(cl["mean"][[0, 2]] - prev["mean"][[0, 2]]))
            if d_xz < 1.05:
                too_close = True
                break
        if too_close:
            continue
        counts[disp_name] = counts.get(disp_name, 0) + 1
        selected_clusters.append(cl)
        if len(selected_clusters) >= 12:
            break

    final_counts: dict[str, int] = {}
    pois = []
    for cl in selected_clusters:
        raw_cls = cl["cls"]
        disp_name, cat, *_ = COCO_SPECS[raw_cls]
        n_idx = final_counts.get(disp_name, 0) + 1
        final_counts[disp_name] = n_idx
        label = disp_name if n_idx == 1 else f"{disp_name} {n_idx}"
        pos = [round(float(x), 3) for x in cl["mean"]]
        approach = nearest_walkable_approach(cl["mean"], nav_grid, floor_y)
        pois.append({
            "id": re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_"),
            "name": label,
            "category": cat,
            "aliases": [raw_cls, disp_name.lower(), cat.lower()],
            "position": pos,
            "approach_point": approach,
            "facing": yaw_facing_quat(approach, pos),
            "confidence": round(float(np.mean(cl["scores"])), 2),
            "views": len(cl["pts"]),
        })

    (venue_dir / "pois_auto_draft.json").write_text(json.dumps(pois, indent=2), encoding="utf-8")
    pois_path = venue_dir / "pois.json"
    existing = json.loads(pois_path.read_text(encoding="utf-8-sig")) if pois_path.exists() else []
    if len(existing) == 0 and len(pois) > 0:
        pois_path.write_text(json.dumps(pois, indent=2), encoding="utf-8")
        print(f"[OK] Populated pois.json with {len(pois)} high-precision POIs: {[p['name'] for p in pois]}")
    else:
        print(f"[OK] Saved {len(pois)} auto-draft POIs -> pois_auto_draft.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("room")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--max-frames", type=int, default=120)
    ap.add_argument("--use-sam2", action="store_true")
    ap.add_argument("--use-florence2", action="store_true")
    a = ap.parse_args()
    run_auto_pois(a.room, a.conf, a.max_frames, a.use_sam2, a.use_florence2)