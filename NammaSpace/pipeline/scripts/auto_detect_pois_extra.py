import argparse
import json
import re
import shutil
import sys
import traceback
from pathlib import Path
import cv2
import numpy as np
import torch
import trimesh

ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS = ROOT / "pipeline" / "scripts"
MODELS = ROOT / "pipeline" / "models"
sys.path.insert(0, str(SCRIPTS))
import auto_detect_pois as adp

# prompt -> (Display Name, Category, priority, max_count, min_conf, h_min_m, h_max_m)
OPEN_VOCAB_SPECS = {
    "whiteboard":        ("Whiteboard",       "Academic",   9, 2, 0.28, 0.55, 2.40),
    "projector screen":  ("Projector Screen", "Academic",   9, 1, 0.28, 0.70, 2.90),
    "door":              ("Door / Entrance",  "Access",     8, 3, 0.30, 0.35, 2.20),
    "exit sign":         ("Exit",             "Access",     9, 2, 0.26, 1.45, 3.30),
    "elevator":          ("Elevator",         "Access",     9, 1, 0.30, 0.45, 2.25),
    "stairs":            ("Stairs",           "Access",     9, 1, 0.30, 0.10, 2.25),
    "bookshelf":         ("Bookshelf",        "Storage",    5, 2, 0.30, 0.30, 2.30),
    "cabinet":           ("Cabinet",          "Storage",    5, 2, 0.30, 0.30, 2.15),
    "wardrobe":          ("Wardrobe",         "Storage",    5, 1, 0.30, 0.40, 2.30),
    "air conditioner":   ("AC Unit",          "Facilities", 4, 2, 0.32, 1.60, 3.30),
    "fire extinguisher": ("Fire Safety",      "Safety",     7, 1, 0.32, 0.20, 1.65),
    "podium":            ("Podium",           "Academic",   7, 1, 0.30, 0.45, 1.55),
}

SIGN_KEYWORDS = re.compile(
    r"(\b(EXIT|ENTRANCE|ENTRY|ROOM|HALL|LAB|LHC|OFFICE|LIFT|ELEVATOR|STAIRS|STAIRCASE|"
    r"RESTROOM|WASHROOM|TOILET|LIBRARY|RECEPTION|SEMINAR|AUDITORIUM|CAFETERIA|CANTEEN|"
    r"PANTRY|KITCHEN|BEDROOM|BATHROOM|EMERGENCY|DEPT|FLOOR|CLASSROOM|LECTURE|CONFERENCE|"
    r"STAGE|REGISTRATION|PROJECTOR|CORRIDOR|NOTICE|BOARD|MAIN|GATE|FIRE)\b|"
    r"\b[A-Z]{1,4}[-]?\d{2,4}[A-Z]?\b)",
    re.IGNORECASE,
)


def pick_aligned_rotation(vjson: dict, cams_list: list, glb_bounds: np.ndarray) -> np.ndarray:
    scale = float(vjson["scale"])
    trans = np.asarray(vjson["translation"], dtype=np.float64)
    R_adp = adp.euler_playcanvas_to_matrix(*vjson["rotation"])
    flip = np.diag([-1.0, -1.0, 1.0])
    cands = [R_adp, R_adp @ flip, flip @ R_adp]
    C_arr = np.asarray([c[3] for c in cams_list], dtype=np.float64)
    if len(C_arr) == 0:
        return R_adp
    lo = glb_bounds[0] - 1.5
    hi = glb_bounds[1] + 1.5
    best_R, best_in = R_adp, -1
    for R in cands:
        pts = (scale * (R @ C_arr.T)).T + trans
        inside = int(np.sum(np.all((pts >= lo) & (pts <= hi), axis=1)))
        if inside > best_in:
            best_in, best_R = inside, R
    return best_R


def cuda_raycast_batch_9(orig_t, dirs_t, v0, e1, e2):
    hits = []
    for k in range(dirs_t.shape[0]):
        d = dirs_t[k]
        h = torch.cross(d.unsqueeze(0).expand_as(e2), e2, dim=1)
        a = (e1 * h).sum(dim=1)
        valid = a.abs() > 1e-6
        f = torch.where(valid, 1.0 / torch.where(valid, a, torch.ones_like(a)), torch.zeros_like(a))
        s = orig_t.unsqueeze(0) - v0
        u = f * (s * h).sum(dim=1)
        q = torch.cross(s, e1, dim=1)
        v = f * (d.unsqueeze(0) * q).sum(dim=1)
        t = f * (e2 * q).sum(dim=1)
        hit = valid & (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & ((u + v) <= 1.0) & (t > 0.35) & (t < 20.0)
        if torch.any(hit):
            t_min = float(t[hit].min().item())
            hits.append((orig_t + d * t_min).detach().cpu().numpy())
    if len(hits) < 3:
        return None
    return np.median(np.asarray(hits, dtype=np.float64), axis=0)


def lift_box_9ray(x1, y1, x2, y2, cam_tuple, R_cw, R_lvl, orig_t, v0, e1, e2, device):
    # Safe for both (w, h, fx, fy, cx, cy) and (fx, fy, cx, cy)
    fx, fy, cx, cy = cam_tuple[-4:]
    uc, vc = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    dx, dy = max(2.0, 0.18 * (x2 - x1)), max(2.0, 0.18 * (y2 - y1))
    dirs = []
    for oy in (-dy, 0.0, dy):
        for ox in (-dx, 0.0, dx):
            ray_c = np.array([((uc + ox) - cx) / fx, ((vc + oy) - cy) / fy, 1.0], dtype=np.float64)
            ray_v = R_lvl @ (R_cw.T @ ray_c)
            ray_v /= max(np.linalg.norm(ray_v), 1e-8)
            dirs.append(ray_v)
    dirs_t = torch.tensor(np.asarray(dirs, dtype=np.float32), device=device)
    return cuda_raycast_batch_9(orig_t, dirs_t, v0, e1, e2)


def load_rapidocr():
    try:
        from rapidocr_onnxruntime import RapidOCR
        eng = RapidOCR()
        print("[OCR] RapidOCR ONNX native-resolution engine active.", flush=True)
        return eng
    except Exception as e:
        print(f"[OCR] RapidOCR unavailable ({e}); will try Florence-2 tiled crops.", flush=True)
        return None


def run_rapidocr_native(eng, im_bgr: np.ndarray, offset_xy=(0, 0)):
    res, _ = eng(im_bgr)
    out = []
    if not res:
        return out
    ox, oy = offset_xy
    for box, txt, score in res:
        cleaned = re.sub(r"\s+", " ", str(txt)).strip()
        if float(score) < 0.55 or len(cleaned) < 2 or len(cleaned) > 32:
            continue
        if not SIGN_KEYWORDS.search(cleaned):
            continue
        pts = np.asarray(box, dtype=np.float64)
        out.append((
            cleaned,
            float(pts[:, 0].min()) + ox,
            float(pts[:, 1].min()) + oy,
            float(pts[:, 0].max()) + ox,
            float(pts[:, 1].max()) + oy,
            float(score),
        ))
    return out


def load_florence2():
    try:
        from transformers import AutoProcessor
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if dev == "cuda" else torch.float32
        print(f"[FLORENCE-2] Loading microsoft/Florence-2-base on {dev} ({dtype})...", flush=True)
        try:
            from transformers import Florence2ForConditionalGeneration
            model = Florence2ForConditionalGeneration.from_pretrained("microsoft/Florence-2-base", torch_dtype=dtype).to(dev)
            proc = AutoProcessor.from_pretrained("microsoft/Florence-2-base")
        except Exception:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained("microsoft/Florence-2-base", torch_dtype=dtype, trust_remote_code=True).to(dev)
            proc = AutoProcessor.from_pretrained("microsoft/Florence-2-base", trust_remote_code=True)
        model.eval()
        return {"model": model, "processor": proc, "dev": dev, "dtype": dtype}
    except Exception as e:
        print(f"[FLORENCE-2] Unavailable ({e}); skipping Florence-2 fallback.", flush=True)
        return None


def run_florence2_crop(fl2, crop_bgr: np.ndarray, offset_xy=(0, 0)):
    from PIL import Image
    ch, cw = crop_bgr.shape[:2]
    if cw < 32 or ch < 32:
        return []
    target = 768
    scale = min(1.0, target / float(max(cw, ch)))
    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    resized = cv2.resize(crop_bgr, (nw, nh), interpolation=cv2.INTER_AREA) if scale < 1.0 else crop_bgr
    pil_im = Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
    prompt = "<OCR_WITH_REGION>"
    inputs = fl2["processor"](text=prompt, images=pil_im, return_tensors="pt").to(fl2["dev"], fl2["dtype"])
    with torch.no_grad():
        gen_ids = fl2["model"].generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=256,
            num_beams=1,
            use_cache=False,
        )
    gen_text = fl2["processor"].batch_decode(gen_ids, skip_special_tokens=False)[0]
    parsed = fl2["processor"].post_process_generation(gen_text, task=prompt, image_size=(nw, nh))
    ocr_dict = parsed.get(prompt, {})
    ox, oy = offset_xy
    out = []
    for quad, label in zip(ocr_dict.get("quad_boxes", []), ocr_dict.get("labels", [])):
        cleaned = re.sub(r"\s+", " ", str(label).replace("</s>", "")).strip()
        if len(cleaned) < 2 or len(cleaned) > 32 or not SIGN_KEYWORDS.search(cleaned):
            continue
        xs = np.clip(np.array(quad[0::2], dtype=np.float64) / scale, 0, cw - 1) + ox
        ys = np.clip(np.array(quad[1::2], dtype=np.float64) / scale, 0, ch - 1) + oy
        out.append((cleaned, float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()), 0.90))
    return out


def run_florence2_tiled(fl2, im_bgr: np.ndarray):
    """2x2 overlapping native-res tiles so small 3.5cm door plaques stay >=16px tall."""
    oh, ow = im_bgr.shape[:2]
    if max(ow, oh) <= 900:
        return run_florence2_crop(fl2, im_bgr, (0, 0))
    mx, my = int(ow * 0.56), int(oh * 0.56)
    sx, sy = int(ow * 0.44), int(oh * 0.44)
    tiles = [(0, 0, mx, my), (sx, 0, ow, my), (0, sy, mx, oh), (sx, sy, ow, oh)]
    hits = []
    for x0, y0, x1, y1 in tiles:
        hits.extend(run_florence2_crop(fl2, im_bgr[y0:y1, x0:x1], (x0, y0)))
    return hits


def run_supplement(room: str, max_frames: int = 80, use_florence2: bool = False):
    work = ROOT / "pipeline" / "work" / room
    venue_dir = ROOT / "viewer" / "public" / "venues" / room
    status_path = work / "poi_extra_status.json"
    vjson_p = venue_dir / "venue.json"
    glb_p = venue_dir / "scene.collision.glb"
    sparse_dir = work / "undist" / "sparse"
    undist_imgs = work / "undist" / "images"

    if not vjson_p.exists() or not glb_p.exists() or not (sparse_dir / "images.bin").exists():
        msg = "Missing venue.json, scene.collision.glb, or undist/sparse/images.bin"
        status_path.write_text(json.dumps({"status": "FAIL", "error": msg}, indent=2), encoding="utf-8")
        raise RuntimeError(f"[POI-EXTRA] {msg}")

    vjson = json.loads(vjson_p.read_text(encoding="utf-8-sig"))
    floor_y = float(vjson.get("floor_height", 0.0))
    scale = float(vjson["scale"])
    trans = np.asarray(vjson["translation"], dtype=np.float64)

    mesh = trimesh.load(str(glb_p), force="mesh")
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tris = torch.tensor(mesh.triangles, dtype=torch.float32, device=device)
    v0 = tris[:, 0, :]
    e1 = tris[:, 1, :] - v0
    e2 = tris[:, 2, :] - v0

    cams, imgs = adp.read_pinhole(sparse_dir)
    R_lvl = pick_aligned_rotation(vjson, imgs, mesh.bounds)

    stride = max(1, len(imgs) // max_frames)
    sample = imgs[::stride][:max_frames]

    yw_model = None
    prompts = list(OPEN_VOCAB_SPECS.keys())
    from ultralytics import YOLOWorld
    MODELS.mkdir(parents=True, exist_ok=True)
    w_path = MODELS / "yolov8s-worldv2.pt"
    yw_model = YOLOWorld(str(w_path) if w_path.exists() else "yolov8s-worldv2.pt")
    if not w_path.exists() and Path("yolov8s-worldv2.pt").exists():
        shutil.move("yolov8s-worldv2.pt", str(w_path))
    yw_model.set_classes(prompts)
    print(f"[POI-EXTRA] YOLO-World active ({len(prompts)} architectural classes) on {len(sample)} frames.", flush=True)

    rapid_eng = load_rapidocr()
    fl2 = load_florence2() if (use_florence2 and rapid_eng is None) else None
    ocr_engine = "rapidocr_native" if rapid_eng is not None else ("florence2_tiled" if fl2 is not None else "none")
    ocr_stride = max(1, len(sample) // 40)

    ov_hits, ocr_hits = [], []
    for idx, (fname, cid, R_cw, C_w) in enumerate(sample, 1):
        img_p = undist_imgs / fname
        if not img_p.exists() or cid not in cams:
            continue
        im = cv2.imread(str(img_p))
        if im is None:
            continue
        oh, ow = im.shape[:2]
        orig_v = scale * (R_lvl @ C_w) + trans
        orig_t = torch.tensor(orig_v, dtype=torch.float32, device=device)
        cam_t = cams[cid]

        sign_crop_boxes = []
        res = yw_model.predict(im, conf=0.24, verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            for b in res.boxes:
                cls_idx = int(b.cls.item())
                if cls_idx < 0 or cls_idx >= len(prompts):
                    continue
                key = prompts[cls_idx]
                _, _, _, _, min_c, h_lo, h_hi = OPEN_VOCAB_SPECS[key]
                score = float(b.conf.item())
                if score < min_c:
                    continue
                x1, y1, x2, y2 = b.xyxy[0].cpu().numpy().tolist()
                if key in ("door", "exit sign", "whiteboard"):
                    bh = y2 - y1
                    cx0 = max(0, int(x1 - 0.15 * (x2 - x1)))
                    cy0 = max(0, int(y1 - 0.30 * bh))  # +25-30% top margin catches door plaques!
                    cx1 = min(ow, int(x2 + 0.15 * (x2 - x1)))
                    cy1 = min(oh, int(y2 + 0.10 * bh))
                    sign_crop_boxes.append((cx0, cy0, cx1, cy1))
                pt3 = lift_box_9ray(x1, y1, x2, y2, cam_t, R_cw, R_lvl, orig_t, v0, e1, e2, device)
                if pt3 is not None and (floor_y + h_lo) <= pt3[1] <= (floor_y + h_hi):
                    ov_hits.append((key, score, pt3))

        # Native-res OCR pass on sampled frames + targeted doorframe/sign crops
        if (rapid_eng is not None or fl2 is not None) and ((idx - 1) % ocr_stride == 0 or sign_crop_boxes):
            frame_ocr = []
            if (idx - 1) % ocr_stride == 0:
                if rapid_eng is not None:
                    frame_ocr.extend(run_rapidocr_native(rapid_eng, im))
                elif fl2 is not None:
                    frame_ocr.extend(run_florence2_tiled(fl2, im))
            for cx0, cy0, cx1, cy1 in sign_crop_boxes[:3]:
                crop = im[cy0:cy1, cx0:cx1]
                if rapid_eng is not None:
                    frame_ocr.extend(run_rapidocr_native(rapid_eng, crop, (cx0, cy0)))
                elif fl2 is not None:
                    frame_ocr.extend(run_florence2_crop(fl2, crop, (cx0, cy0)))
            for txt, x1, y1, x2, y2, sc in frame_ocr:
                pt3 = lift_box_9ray(x1, y1, x2, y2, cam_t, R_cw, R_lvl, orig_t, v0, e1, e2, device)
                if pt3 is not None and (floor_y + 0.40) <= pt3[1] <= (floor_y + 3.40):
                    ocr_hits.append((txt, sc, pt3))

    ov_clusters = []
    for key, score, pt3 in ov_hits:
        matched = False
        for cl in ov_clusters:
            if cl["key"] == key and np.linalg.norm(cl["mean"] - pt3) < 1.15:
                cl["pts"].append(pt3)
                cl["scores"].append(score)
                cl["mean"] = np.median(cl["pts"], axis=0)
                matched = True
                break
        if not matched:
            ov_clusters.append({"key": key, "pts": [pt3], "scores": [score], "mean": pt3.copy()})
    ov_clusters = [c for c in ov_clusters if len(c["pts"]) >= 3]
    ov_clusters.sort(key=lambda c: OPEN_VOCAB_SPECS[c["key"]][2] * len(c["pts"]) * float(np.mean(c["scores"])), reverse=True)

    ocr_clusters = []
    for txt, score, pt3 in ocr_hits:
        norm = re.sub(r"[^A-Z0-9]+", "", txt.upper())
        if len(norm) < 2:
            continue
        matched = False
        for cl in ocr_clusters:
            if cl["norm"] == norm and np.linalg.norm(cl["mean"] - pt3) < 1.40:
                cl["pts"].append(pt3)
                cl["mean"] = np.median(cl["pts"], axis=0)
                matched = True
                break
        if not matched:
            ocr_clusters.append({"norm": norm, "label": txt.upper(), "pts": [pt3], "mean": pt3.copy()})
    ocr_clusters = [c for c in ocr_clusters if len(c["pts"]) >= 2]

    pois_p = venue_dir / "pois.json"
    existing = json.loads(pois_p.read_text(encoding="utf-8-sig")) if pois_p.exists() else []
    used_ids = {p.get("id", "") for p in existing}
    existing_pts = [np.asarray(p["position"], dtype=np.float64) for p in existing if "position" in p]
    name_counts: dict[str, int] = {}
    for p in existing:
        base = re.sub(r"\s+\d+$", "", str(p.get("name", ""))).strip()
        name_counts[base] = name_counts.get(base, 0) + 1

    added = []
    def try_add(base_name, category, aliases, pt3, conf, views, cap):
        if len(existing) + len(added) >= 18:
            return
        if name_counts.get(base_name, 0) >= cap:
            return
        for ep in existing_pts:
            if np.linalg.norm(ep - pt3) < 0.85:
                return
        cnt = name_counts.get(base_name, 0) + 1
        name_counts[base_name] = cnt
        disp = base_name if cnt == 1 else f"{base_name} {cnt}"
        pid = re.sub(r"[^a-z0-9]+", "_", disp.lower()).strip("_")
        if pid in used_ids:
            pid = f"{pid}_{cnt}"
        used_ids.add(pid)
        existing_pts.append(pt3)
        added.append({
            "id": pid,
            "name": disp,
            "category": category,
            "aliases": aliases,
            "position": [round(float(x), 3) for x in pt3],
            "approach_point": [round(float(pt3[0]), 3), round(floor_y, 3), round(float(pt3[2]), 3)],
            "confidence": round(conf, 2),
            "views": views,
        })

    for cl in ocr_clusters:
        try_add(cl["label"], "Signage", ["sign", "plaque", cl["label"].lower()], cl["mean"], 0.92, len(cl["pts"]), cap=1)
    for cl in ov_clusters:
        key = cl["key"]
        disp, cat, _, cap, _, _, _ = OPEN_VOCAB_SPECS[key]
        try_add(disp, cat, [key, cat.lower()], cl["mean"], float(np.mean(cl["scores"])), len(cl["pts"]), cap=cap)

    merged = existing + added
    if added:
        pois_p.write_text(json.dumps(merged, indent=2), encoding="utf-8")
        (venue_dir / "pois_auto_draft.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
        print(f"[POI-EXTRA] Added {len(added)} POIs ({len(ocr_clusters)} OCR signs): {[p['name'] for p in added]} (total={len(merged)})")
    else:
        print(f"[POI-EXTRA] 0 extra POIs added (OCR hits={len(ocr_hits)}, kept {len(existing)} POIs).")

    status_path.write_text(json.dumps({
        "status": "OK",
        "ocr_engine": ocr_engine,
        "ocr_hits": len(ocr_hits),
        "ocr_signs": [c["label"] for c in ocr_clusters],
        "added": [p["name"] for p in added],
        "total_pois": len(merged),
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Universal YOLO-World + Native-Res RapidOCR / Tiled Florence-2 POI supplement")
    ap.add_argument("room")
    ap.add_argument("--max-frames", type=int, default=80)
    ap.add_argument("--use-florence2", action="store_true")
    a = ap.parse_args()
    try:
        run_supplement(a.room, a.max_frames, a.use_florence2)
    except Exception as exc:
        traceback.print_exc()
        sp = ROOT / "pipeline" / "work" / a.room / "poi_extra_status.json"
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps({"status": "FAIL", "error": str(exc)}, indent=2), encoding="utf-8")
        sys.exit(1)